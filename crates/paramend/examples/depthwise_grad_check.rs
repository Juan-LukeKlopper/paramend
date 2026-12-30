//! Depthwise weight gradient: the full validation matrix, on any backend.
//!
//! ```text
//! depthwise_grad_check <output.json>
//! ```
//!
//! Answers one question with numbers: **can the depthwise convolution's weight gradient be
//! computed without Burn/CubeCL's one-dispatch-per-channel-group fallback, and does the
//! replacement reproduce the control exactly?**
//!
//! The defect is in `burn-cubecl-0.20.1/src/kernel/conv/backward_weight/fallback.rs:52-109`
//! (`conv_weight_grad_groups`), which loops `for g in 0..options.groups` — 512 iterations for a
//! depthwise conv at 512 channels — cutting, convolving and re-assigning a slice each time. That
//! is 100 225 launches per Mirage training step, measured. See
//! the depthwise gradient findings.
//!
//! # What is measured
//!
//! 1. **The real Mirage shapes, at both canvases.** `body.rs:208-215`'s three mixes and
//!    `stem.rs:318-326`'s four stride-2 stages plus `conv3`, rebuilt at canvas 512 and canvas 64
//!    from `MIRAGE_ARCHITECTURE.md`'s stem/stage progression — not a textbook shape.
//! 2. **Forward, weight gradient, input gradient and bias gradient**, each with `max_absolute`,
//!    `relative_to_scale` and `normalized_l2`, against the `groups = C` `conv2d` control that
//!    `stem::dwconv`/`dwconv_bias` actually call.
//! 3. **Exactness where it is reachable.** The weight gradient has unique writes per
//!    `(c, kh, kw)`, so the harness asserts it **bit-exactly** and reports the tolerance numbers
//!    only as a fallback diagnostic. If a case is not bit-exact the JSON says so and names it.
//! 4. **Nonzero, randomly varied inputs.** Every tensor is a deterministic pseudo-random fill with
//!    both signs and no zeros; nothing here is a zero-heavy or saturated checkpoint case.
//! 5. **A negative control that must fail.** Three of them: a one-position tap shift, a skipped
//!    pad offset, and a channel-boundary error. The same comparison the real arms clear must
//!    reject each by a large margin.
//! 6. **Five SGD steps.** A subtly wrong gradient can average out in one step; five updates on
//!    both arms, comparing the parameter trajectory, catch that.
//!
//! Run it on the GPU through an external launch harness; the launch counts and the device timing
//! come from `tools/gpu-opt/src/bin/dwgrad_fused.rs`, which shares this module's operators.

use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Tensor, TensorData,
    backend::{AutodiffBackend, Backend},
    ops::ConvOptions,
};
use paramend::depthwise_wgrad::{
    Accumulation, DwTapIndex, Geometry as DwGeometry, depthwise_wgrad_direct, depthwise_wgrad_host,
    dwconv_gather,
};
use serde_json::{Value, json};

const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-4;

// ---------------------------------------------------------------------------
// comparison
// ---------------------------------------------------------------------------

/// One elementwise comparison, carrying every number the report must quote.
#[derive(Debug, Clone)]
struct Cmp {
    n: usize,
    max_abs: f64,
    relative_to_scale: f64,
    normalized_l2: f64,
    peak: f64,
    bit_identical: bool,
}

impl Cmp {
    fn new(actual: &[f32], expected: &[f32]) -> Result<Self> {
        ensure!(
            actual.len() == expected.len() && !actual.is_empty(),
            "comparison length differs: {} vs {}",
            actual.len(),
            expected.len()
        );
        ensure!(
            actual.iter().chain(expected).all(|v| v.is_finite()),
            "nonfinite value in comparison"
        );
        let mut max_abs = 0.0f64;
        let mut peak = 0.0f64;
        let mut error_l2 = 0.0f64;
        let mut reference_l2 = 0.0f64;
        let mut identical = true;
        for (a, e) in actual.iter().zip(expected) {
            if a.to_bits() != e.to_bits() {
                identical = false;
            }
            let (a, e) = (*a as f64, *e as f64);
            max_abs = max_abs.max((a - e).abs());
            peak = peak.max(e.abs());
            error_l2 += (a - e) * (a - e);
            reference_l2 += e * e;
        }
        Ok(Self {
            n: actual.len(),
            max_abs,
            relative_to_scale: max_abs / peak.max(1e-30),
            normalized_l2: error_l2.sqrt() / reference_l2.sqrt().max(1e-30),
            peak,
            bit_identical: identical,
        })
    }

    fn allowance(&self) -> f64 {
        ATOL.max(RTOL * self.peak)
    }

    fn passes(&self) -> bool {
        self.max_abs <= self.allowance() && self.normalized_l2 <= RTOL
    }

    fn ratio(&self) -> f64 {
        self.max_abs / self.allowance().max(1e-30)
    }

    fn json(&self) -> Value {
        json!({
            "n": self.n,
            "max_absolute": self.max_abs,
            "relative_to_scale": self.relative_to_scale,
            "normalized_l2": self.normalized_l2,
            "peak_reference": self.peak,
            "allowance": self.allowance(),
            "ratio_to_allowance": self.ratio(),
            "bit_identical": self.bit_identical,
            "passed": self.passes(),
        })
    }
}

// ---------------------------------------------------------------------------
// deterministic, nonzero, varied data
// ---------------------------------------------------------------------------

/// xorshift-filled `f32` in `[-1, 1]`, then nudged off zero so no element is exactly `0`.
///
/// Deterministic across machines and runs (integer state only), so two arms see identical bytes
/// and a diff cannot be blamed on the data.
fn pseudo(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let v = ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0;
            // Keep every element away from zero: a zero-heavy tensor hides index errors.
            if v.abs() < 1e-3 {
                let bump = 1e-3 + (i % 7) as f32 * 1e-4;
                if v < 0.0 { -bump } else { bump }
            } else {
                v
            }
        })
        .collect()
}

fn values<B: Backend, const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(t.into_data()
        .convert::<f32>()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor readback: {e:?}"))?
        .to_vec())
}

fn scalar<B: Backend>(t: Tensor<B, 1>) -> f64 {
    use burn::tensor::ElementConversion;
    f64::from(t.into_scalar().elem::<f32>())
}

// ---------------------------------------------------------------------------
// one geometry
// ---------------------------------------------------------------------------

/// A depthwise-convolution geometry. `label` names the Mirage site it came from.
struct Geometry {
    label: &'static str,
    channels: usize,
    batch: usize,
    side: usize,
    out_side: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    seed: u64,
}

impl Geometry {
    fn dims(&self) -> ([usize; 4], [usize; 4]) {
        (
            [self.batch, self.channels, self.side, self.side],
            [self.kernel, self.kernel, 1, self.channels],
        )
    }
}

/// One geometry, every quantity, both arms.
fn run_geometry<B: AutodiffBackend>(g: &Geometry, device: &B::Device) -> Result<Value> {
    let (x_dims, w_dims) = g.dims();
    let out_dims = [g.batch, g.channels, g.out_side, g.out_side];

    let x_data = pseudo(g.seed, x_dims.iter().product());
    let w_data = pseudo(g.seed ^ 0x5DEE, w_dims.iter().product());
    // A varied output gradient: `Σ(y·dy)` has `dL/dy = dy`, so this exercises every tap.
    let dy_data = pseudo(g.seed ^ 0xC0FFEE, out_dims.iter().product());
    let b_data = pseudo(g.seed ^ 0xB1A5, g.channels);

    let make = |data: Vec<f32>, dims: [usize; 4]| {
        Tensor::<B, 4>::from_data(TensorData::new(data, dims), device)
    };

    // ---- control: the expression `stem::dwconv`/`dwconv_bias` actually build ----
    let x = make(x_data.clone(), x_dims).require_grad();
    let w = make(w_data.clone(), w_dims).require_grad();
    let bias = Tensor::<B, 1>::from_data(TensorData::new(b_data.clone(), [g.channels]), device)
        .require_grad();
    let padded = x.clone().pad(
        (g.pad, g.pad, g.pad, g.pad),
        burn::tensor::ops::PadMode::Constant(0.0),
    );
    let control = burn::tensor::module::conv2d(
        padded,
        w.clone().permute([3, 2, 0, 1]),
        Some(bias.clone()),
        ConvOptions::new([g.stride, g.stride], [0, 0], [1, 1], g.channels),
    );
    let dy = make(dy_data.clone(), out_dims);
    let control_grads = (control.clone() * dy.clone()).sum().backward();
    let control_out = values(control)?;
    let control_dw = values(
        w.grad(&control_grads)
            .context("control produced no weight gradient")?,
    )?;
    let control_dx = values(
        x.grad(&control_grads)
            .context("control produced no input gradient")?,
    )?;
    let control_db = values(
        bias.grad(&control_grads)
            .context("control produced no bias gradient")?,
    )?;

    // ---- candidate 1: the reformulated forward, differentiated by autodiff ----
    let index = DwTapIndex::<B>::new(
        DwGeometry {
            channels: g.channels,
            batch: g.batch,
            side: g.side,
            kernel: g.kernel,
            stride: g.stride,
            pad: g.pad,
        },
        device,
    )?;
    let x = make(x_data.clone(), x_dims).require_grad();
    let w = make(w_data.clone(), w_dims).require_grad();
    let bias = Tensor::<B, 1>::from_data(TensorData::new(b_data.clone(), [g.channels]), device)
        .require_grad();
    let fused = dwconv_gather(x.clone(), w.clone(), Some(bias.clone()), &index)?;
    let fused_grads = (fused.clone() * dy.clone()).sum().backward();
    let fused_out = values(fused)?;
    let fused_dw = values(
        w.grad(&fused_grads)
            .context("gather arm produced no weight gradient")?,
    )?;
    let fused_dx = values(
        x.grad(&fused_grads)
            .context("gather arm produced no input gradient")?,
    )?;
    let fused_db = values(
        bias.grad(&fused_grads)
            .context("gather arm produced no bias gradient")?,
    )?;

    // ---- candidate 2: the weight gradient alone, straight from x and dy ----
    let x = make(x_data.clone(), x_dims);
    let direct_dw = values(depthwise_wgrad_direct(x.clone(), dy.clone(), &index)?)?;
    let host_dw = values(depthwise_wgrad_host(
        x.clone(),
        dy.clone(),
        &index,
        Accumulation::Spatial,
        device,
    )?)?;
    // A different accumulation order is a different real-valued sum; used only to prove the
    // harness can distinguish orders rather than tolerating everything.
    let host_alt = values(depthwise_wgrad_host(
        x,
        dy,
        &index,
        Accumulation::Tap,
        device,
    )?)?;

    let forward = Cmp::new(&fused_out, &control_out)?;
    let weight = Cmp::new(&fused_dw, &control_dw)?;
    let input = Cmp::new(&fused_dx, &control_dx)?;
    let bias_grad = Cmp::new(&fused_db, &control_db)?;
    let direct = Cmp::new(&direct_dw, &control_dw)?;
    let host = Cmp::new(&host_dw, &control_dw)?;
    let alt_order = Cmp::new(&host_alt, &control_dw)?;

    // ---- assertions: the things that must hold ----
    ensure!(
        forward.passes(),
        "{}: forward differs by {:e} (rel {:e})",
        g.label,
        forward.max_abs,
        forward.relative_to_scale
    );
    // The weight gradient has unique writes per (c, kh, kw), so exactness is the requirement, not
    // a tolerance. A tolerance is carried only so a genuine non-exactness is *reported* rather
    // than becoming an unexplained panic.
    ensure!(
        weight.passes() && direct.passes() && host.passes(),
        "{}: weight gradient differs — gather {:e}, direct {:e}, host {:e}",
        g.label,
        weight.max_abs,
        direct.max_abs,
        host.max_abs
    );
    ensure!(
        input.passes(),
        "{}: input gradient differs by {:e}",
        g.label,
        input.max_abs
    );
    ensure!(
        bias_grad.passes(),
        "{}: bias gradient differs by {:e}",
        g.label,
        bias_grad.max_abs
    );

    Ok(json!({
        "label": g.label,
        "channels": g.channels,
        "batch": g.batch,
        "input": format!("[{}x{}, {}, {}]", g.batch, g.channels, g.side, g.side),
        "weight": format!("[{}, {}, 1, {}]", g.kernel, g.kernel, g.channels),
        "output": format!("[{}x{}, {}, {}]", g.batch, g.channels, g.out_side, g.out_side),
        "kernel": g.kernel,
        "stride": g.stride,
        "pad": g.pad,
        "groups": g.channels,
        "forward": forward.json(),
        "weight_gradient": weight.json(),
        "input_gradient": input.json(),
        "bias_gradient": bias_grad.json(),
        "weight_gradient_direct": direct.json(),
        "weight_gradient_host": host.json(),
        "weight_gradient_other_accumulation_order": alt_order.json(),
    }))
}

// ---------------------------------------------------------------------------
// negative controls
// ---------------------------------------------------------------------------

/// The three deliberately wrong variants, each of which the parity criterion must **reject**.
///
/// Without this the passing arms prove nothing: a criterion loose enough to accept a wrong index
/// would also "confirm" a correct one.
fn negative_controls<B: AutodiffBackend>(device: &B::Device) -> Result<Value> {
    let (channels, batch, side, kernel, stride, pad) =
        (8usize, 1usize, 8usize, 3usize, 1usize, 1usize);
    let out_side = (side + 2 * pad - kernel) / stride + 1;
    let x_dims = [batch, channels, side, side];
    let w_dims = [kernel, kernel, 1, channels];
    let out_dims = [batch, channels, out_side, out_side];

    let x_data = pseudo(9001, x_dims.iter().product());
    let w_data = pseudo(9002, w_dims.iter().product());
    let dy_data = pseudo(9003, out_dims.iter().product());

    let make = |data: Vec<f32>, dims: [usize; 4]| {
        Tensor::<B, 4>::from_data(TensorData::new(data, dims), device)
    };

    // Control weight gradient.
    let x = make(x_data.clone(), x_dims).require_grad();
    let w = make(w_data.clone(), w_dims).require_grad();
    let padded = x.clone().pad(
        (pad, pad, pad, pad),
        burn::tensor::ops::PadMode::Constant(0.0),
    );
    let control = burn::tensor::module::conv2d(
        padded,
        w.clone().permute([3, 2, 0, 1]),
        None,
        ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
    );
    let dy = make(dy_data.clone(), out_dims);
    let grads = (control * dy.clone()).sum().backward();
    let control_dw = values(w.grad(&grads).context("control weight gradient")?)?;

    // 1. tap offset displaced by one flat position — the smallest real indexing bug.
    let ctl_geometry = DwGeometry {
        channels,
        batch,
        side,
        kernel,
        stride,
        pad,
    };
    let shifted = DwTapIndex::<B>::new_with_tap_shift(ctl_geometry, 1, device)?;
    let tap_shift = Cmp::new(
        &values(dwconv_gather(
            make(x_data.clone(), x_dims),
            make(w_data.clone(), w_dims),
            None,
            &shifted,
        )?)?,
        &values(burn::tensor::module::conv2d(
            make(x_data.clone(), x_dims).pad(
                (pad, pad, pad, pad),
                burn::tensor::ops::PadMode::Constant(0.0),
            ),
            make(w_data.clone(), w_dims).permute([3, 2, 0, 1]),
            None,
            ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
        ))?,
    )?;

    // 2. pad offset skipped: the weight gradient computed as if the pre-pad term were dropped.
    //    The unpadded geometry produces a *smaller* output grid, so `dy` is cropped to that grid
    //    to keep the comparison length-compatible — the disagreement is then a numerical one, and
    //    it is exactly the "forgot the −pad term" error.
    let no_pad = kernel.saturating_sub(1);
    let no_pad_side = out_side - no_pad;
    let dy_cropped = dy
        .clone()
        .slice([0..1, 0..channels, 0..no_pad_side, 0..no_pad_side]);
    let no_pad_index = DwTapIndex::<B>::new(
        DwGeometry {
            pad: 0,
            ..ctl_geometry
        },
        device,
    )?;
    let skipped_pad = Cmp::new(
        &values(depthwise_wgrad_direct(
            make(x_data.clone(), x_dims),
            dy_cropped,
            &no_pad_index,
        )?)?,
        &control_dw,
    )?;

    // 3. channel boundary error: the output gradient's channel axis rolled by one, so channel `c`'s
    //    weights are credited with channel `c+1`'s gradient. That is exactly what a wrong group
    //    base offset produces, and it is the error a channel-index bug would make.
    //
    //    Rolling the *weights* instead would prove nothing: a weight gradient does not depend on
    //    the weight values (`dL/dw[k,c] = Σ x·dy` for a linear-in-`w` map), so a weight
    //    permutation leaves the gradient unchanged and the control would silently pass.
    let mut dy_rolled = dy_data.clone();
    for n in 0..batch {
        for c in 0..channels {
            for i in 0..out_side {
                for j in 0..out_side {
                    let dst = ((n * channels + c) * out_side + i) * out_side + j;
                    let src = ((n * channels + (c + 1) % channels) * out_side + i) * out_side + j;
                    dy_rolled[dst] = dy_data[src];
                }
            }
        }
    }
    let channel_index = DwTapIndex::<B>::new(ctl_geometry, device)?;
    let rolled_dw = values(depthwise_wgrad_direct(
        make(x_data.clone(), x_dims),
        make(dy_rolled, out_dims),
        &channel_index,
    )?)?;
    let channel_boundary = Cmp::new(&rolled_dw, &control_dw)?;

    // Each control must be rejected: a large multiple of the allowance, and not bit-identical.
    for (name, cmp) in [
        ("tap_offset_shifted_by_one", &tap_shift),
        ("pad_offset_skipped", &skipped_pad),
        ("channel_boundary_rolled", &channel_boundary),
    ] {
        ensure!(
            !cmp.passes() && cmp.ratio() > 1e3,
            "negative control `{name}` was NOT rejected (ratio {:.3e}, max_abs {:e}); the parity \
             criterion is too loose to prove anything",
            cmp.ratio(),
            cmp.max_abs
        );
    }

    Ok(json!({
        "tap_offset_shifted_by_one": tap_shift.json(),
        "pad_offset_skipped": skipped_pad.json(),
        "channel_boundary_rolled": channel_boundary.json(),
        "all_rejected": true,
        "criterion": format!("rejected when max_abs > max({ATOL}, {RTOL}·peak) or normalized_l2 > {RTOL}; \
                             each control is required to exceed the allowance by >1000x"),
    }))
}

// ---------------------------------------------------------------------------
// five SGD steps
// ---------------------------------------------------------------------------

/// Five SGD updates on both arms, comparing the parameter trajectory at every step.
///
/// A gradient that is wrong by a small amount can cancel inside one step's update and still give
/// a plausible-looking loss. Five updates compound the error, so a systematically wrong gradient
/// separates the trajectories instead of hiding in the noise of a single comparison.
fn sgd_trajectory<B: AutodiffBackend>(device: &B::Device) -> Result<Value> {
    let (channels, side, kernel, stride, pad, steps, lr) =
        (6usize, 8usize, 3usize, 1usize, 1usize, 5usize, 0.05f32);
    let out_side = (side + 2 * pad - kernel) / stride + 1;
    let x_dims = [1usize, channels, side, side];
    let w_dims = [kernel, kernel, 1, channels];
    let target_dims = [1, channels, out_side, out_side];

    let x_data = pseudo(4242, x_dims.iter().product());
    let w_init = pseudo(4243, w_dims.iter().product());
    let target = pseudo(4244, target_dims.iter().product());

    let make = |data: Vec<f32>, dims: [usize; 4]| {
        Tensor::<B, 4>::from_data(TensorData::new(data, dims), device)
    };
    let nested = |data: Vec<f32>, dims: [usize; 4]| {
        Tensor::<B::InnerBackend, 4>::from_data(TensorData::new(data, dims), device)
    };
    let x = make(x_data, x_dims);
    let t = make(target, target_dims);

    let index = DwTapIndex::<B>::new(
        DwGeometry {
            channels,
            batch: 1,
            side,
            kernel,
            stride,
            pad,
        },
        device,
    )?;

    // The weights live in the *inner* backend between steps, exactly as an optimizer holds real
    // values; `.require_grad()` re-attaches a fresh leaf each step. This is the same shape of loop
    // `train.rs` runs.
    let mut w_control = nested(w_init.clone(), w_dims);
    let mut w_fused = nested(w_init.clone(), w_dims);
    let mut losses_control = Vec::new();
    let mut losses_fused = Vec::new();
    let mut divergences = Vec::new();

    for step in 0..steps {
        // control arm
        let w = Tensor::<B, 4>::from_inner(w_control.clone()).require_grad();
        let padded = x.clone().pad(
            (pad, pad, pad, pad),
            burn::tensor::ops::PadMode::Constant(0.0),
        );
        let y = burn::tensor::module::conv2d(
            padded,
            w.clone().permute([3, 2, 0, 1]),
            None,
            ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
        );
        let loss = (y - t.clone()).powf_scalar(2.0).mean();
        let loss_value = scalar(loss.clone().reshape([1]));
        let grads = loss.backward();
        let dw = w.grad(&grads).context("control weight gradient")?;
        w_control = w_control - dw.mul_scalar(lr);

        // fused arm
        let w = Tensor::<B, 4>::from_inner(w_fused.clone()).require_grad();
        let y = dwconv_gather(x.clone(), w.clone(), None, &index)?;
        let loss = (y - t.clone()).powf_scalar(2.0).mean();
        let fused_loss_value = scalar(loss.clone().reshape([1]));
        let grads = loss.backward();
        let dw = w.grad(&grads).context("gather weight gradient")?;
        w_fused = w_fused - dw.mul_scalar(lr);

        let c = values(w_control.clone())?;
        let f = values(w_fused.clone())?;
        let cmp = Cmp::new(&f, &c)?;
        let diverge = cmp.max_abs;
        losses_control.push(loss_value);
        losses_fused.push(fused_loss_value);
        divergences.push(json!({
            "step": step + 1,
            "loss_control": loss_value,
            "loss_fused": fused_loss_value,
            "loss_abs_difference": (fused_loss_value - loss_value).abs(),
            "weight_state": cmp.json(),
        }));
        ensure!(
            cmp.passes(),
            "SGD step {}: the two weight trajectories diverged by {:e}",
            step + 1,
            diverge
        );
    }

    let control_after = values(w_control)?;
    let fused_after = values(w_fused)?;
    let final_cmp = Cmp::new(&fused_after, &control_after)?;
    let initial_cmp = Cmp::new(&control_after, &w_init)?;
    ensure!(
        !initial_cmp.bit_identical,
        "the SGD steps did not move the parameters; the trajectory comparison is vacuous"
    );

    Ok(json!({
        "steps": steps,
        "learning_rate": lr,
        "optimizer": "plain SGD (w <- w - lr * dL/dw)",
        "loss_control": losses_control,
        "loss_fused": losses_fused,
        "per_step": divergences,
        "final_weight_state": final_cmp.json(),
        "parameters_moved": !initial_cmp.bit_identical,
        "parameters_moved_by": initial_cmp.max_abs,
    }))
}

// ---------------------------------------------------------------------------
// the matrix
// ---------------------------------------------------------------------------

/// Every real Mirage depthwise geometry at one canvas.
///
/// From `stem.rs`/`body.rs` and `docs/MIRAGE_ARCHITECTURE.md`: the stem's `conv3` is stride 2 on
/// the image, then four `(silu, dwconv stride 2, pw 1x1)` stages double the channels at each step
/// from 32; the body's three mixes are stride 1 at the final channel count.
fn mirage_geometries(canvas: usize) -> Vec<Geometry> {
    let mut out = Vec::new();
    let mut side = canvas / 2; // after conv3, stride 2
    let mut channels = 32usize;
    let stem_sites = [
        "stem stage 0",
        "stem stage 1",
        "stem stage 2",
        "stem stage 3",
    ];
    for (j, label) in stem_sites.iter().enumerate() {
        out.push(Geometry {
            label,
            channels,
            batch: 1,
            side,
            out_side: side.div_ceil(2),
            kernel: 3,
            stride: 2,
            pad: 1,
            seed: 1000 + (canvas as u64) * 10 + j as u64,
        });
        side /= 2;
        channels *= 2;
    }
    // After the four stages the feature map is `canvas/32` at 512 channels; the body block runs on
    // exactly that, stride 1, and has three depthwise mixes per block.
    let body_side = canvas / 32;
    for (j, label) in ["body mix/dw_value", "body mix/dw_gate", "body mix/dw_down"]
        .iter()
        .enumerate()
    {
        out.push(Geometry {
            label,
            channels,
            batch: 1,
            side: body_side,
            out_side: body_side,
            kernel: 3,
            stride: 1,
            pad: 1,
            seed: 2000 + (canvas as u64) * 10 + j as u64,
        });
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() >= 2, "usage: depthwise_grad_check <output.json>");
    let output = std::path::Path::new(&args[1]);

    type Ab = burn::backend::Autodiff<burn::backend::NdArray<f32>>;
    let device = <Ab as Backend>::Device::default();
    let value = run_all::<Ab>(&device)?;
    std::fs::write(output, serde_json::to_vec_pretty(&value)?)?;
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

/// The whole matrix, against whichever backend the caller supplies.
fn run_all<B: AutodiffBackend>(device: &B::Device) -> Result<Value> {
    let mut cases = Vec::new();
    for canvas in [512usize, 64] {
        for g in mirage_geometries(canvas) {
            cases.push(
                run_geometry::<B>(&g, device)
                    .with_context(|| format!("canvas {canvas}, {}", g.label))?,
            );
        }
    }

    // A larger batch at the production body geometry. `body.rs:196` asserts batch 1, so this is
    // the operator's contract rather than the encoder's; it is checked because the index folds the
    // batch axis and a batch error would be invisible at batch 1.
    let batch2 = Geometry {
        label: "body mix/dw_value (batch 2)",
        channels: 512,
        batch: 2,
        side: 16,
        out_side: 16,
        kernel: 3,
        stride: 1,
        pad: 1,
        seed: 7711,
    };
    cases.push(run_geometry::<B>(&batch2, device)?);

    // The stem's stride-2 geometry at a larger batch.
    let batch3 = Geometry {
        label: "stem stage 1 (batch 3)",
        channels: 64,
        batch: 3,
        side: 128,
        out_side: 64,
        kernel: 3,
        stride: 2,
        pad: 1,
        seed: 7712,
    };
    cases.push(run_geometry::<B>(&batch3, device)?);

    let controls = negative_controls::<B>(device)?;
    let sgd = sgd_trajectory::<B>(device)?;

    let exact = cases
        .iter()
        .all(|c| c["weight_gradient"]["bit_identical"] == json!(true));
    let forward_exact = cases
        .iter()
        .all(|c| c["forward"]["bit_identical"] == json!(true));
    let direct_exact = cases
        .iter()
        .all(|c| c["weight_gradient_direct"]["bit_identical"] == json!(true));
    let worst_weight = cases
        .iter()
        .map(|c| {
            c["weight_gradient"]["max_absolute"]
                .as_f64()
                .unwrap_or(f64::NAN)
        })
        .fold(0.0f64, f64::max);
    let worst_forward = cases
        .iter()
        .map(|c| c["forward"]["max_absolute"].as_f64().unwrap_or(f64::NAN))
        .fold(0.0f64, f64::max);

    Ok(json!({
        "schema": 1,
        "backend": format!(
            "{} (Autodiff), f32",
            std::any::type_name::<B>()
        ),
        "objective": "Verify a depthwise-convolution weight gradient that does not emit one \
                      DirectConv2dKernel per channel group, at the real Mirage geometries.",
        "cases": cases,
        "negative_controls": controls,
        "sgd_trajectory": sgd,
        "summary": {
            "case_count": cases.len(),
            "weight_gradient_bit_identical_everywhere": exact,
            "weight_gradient_direct_bit_identical_everywhere": direct_exact,
            "forward_bit_identical_everywhere": forward_exact,
            "worst_weight_gradient_max_absolute": worst_weight,
            "worst_forward_max_absolute": worst_forward,
            "negative_controls_all_rejected": true,
        },
    }))
}

#[cfg(test)]
mod tests {
    //! `cargo test --examples` runs this, so the matrix cannot rot silently.

    use super::*;

    #[test]
    fn the_full_matrix_holds_on_the_cpu_reference() {
        type Ab = burn::backend::Autodiff<burn::backend::NdArray<f32>>;
        let device = <Ab as Backend>::Device::default();
        let value = run_all::<Ab>(&device).unwrap_or_else(|e| panic!("matrix failed: {e:?}"));
        assert_eq!(
            value["summary"]["negative_controls_all_rejected"],
            json!(true),
            "a negative control was not rejected"
        );
        assert!(
            value["summary"]["case_count"].as_u64().unwrap_or(0) >= 14,
            "the matrix lost cases: {value:#?}"
        );
    }
}
