//! Translated/adapted from the pinned Oasis reference implementation
//! (<https://huggingface.co/phanerozoic/oasis>, revision
//! 3d7967510c10fcdbca48a6ab325287ce3307d9fb, reference.py SHA-256
//! ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62).
//! Upstream attribution: the forward pass follows the equations Cactus
//! Compute published for Mirage, and its decoder follows the Needle 3
//! reference in cactus-compute (Apache-2.0). Licensed under Apache-2.0;
//! see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
//! Changes: translated to Rust/Burn; added checked shapes/identities,
//! typed errors, bounded caches/context and project APIs; arithmetic is
//! preserved where parity is claimed. File-level mapping is in
//! docs/reference/PROVENANCE.md.
//! Mirage body block: gated depthwise mixing, HConvGLU, global response normalization.
//!
//! Semantics from the pinned public Oasis reference (`reference.py` revision
//! `3d7967510c10fcdbca48a6ab325287ce3307d9fb`, `Mirage.body_block:599`):
//!
//! ```text
//! Z  = cnorm(X, mix_norm)                       # channel-axis RMS, (1+scale) gain
//! v  = dwconv(Z, dw_value) + b_value            # [1, C, 1, 1] broadcast
//! g  = dwconv(Z, dw_gate)  + b_gate
//! Xt = X + m * dwconv(v * silu(g), dw_down)     # gated residual, mask-multiplied
//! xt = Xt.permute(0, 2, 3, 1)                   # [1, H, W, C]
//! H  = hconvglu(zc_norm(xt, hconv_norm), hconv)   # note: cnorm is dim=1 there
//! mm = m.permute(0, 2, 3, 1)
//! r  = sqrt(sum((mm*H)^2, (1,2), keepdim) + eps)
//! G  = H + grn_gamma * H * r / (r.mean(-1, keepdim) + eps) + grn_beta
//! X  = (xt + mm*G).permute(0, 3, 1, 2)
//! ```
//!
//! The reference uses `zc_norm` on the last axis of `[1,H,W,C]`.
//! HConvGLU and its channel band filters use that same channel axis.
use crate::{
    data::{atomic_json, file_hash},
    hconvglu::{HconvParams, WalshOrder, hconvglu, walsh_transform},
    hconvglu_fused::{HconvKernel, HconvSelector, WalshFn, hconvglu_fused, select},
    stem::{DwconvSelector, cnorm, dwconv_bias_selected, dwconv_selected},
};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, activation, backend::Backend},
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, fs, path::Path, time::Instant};
type B = Autodiff<NdArray<f32>>;
/// Reference epsilon for the GRN reduction.
const EPS: f32 = 1e-6;
/// The thirteen `body_i` tensors.
pub const KEYS: [&str; 13] = [
    "mix_norm/scale",
    "mix/dw_value",
    "mix/b_value",
    "mix/dw_gate",
    "mix/b_gate",
    "mix/dw_down",
    "hconv_norm/scale",
    "hconv/gate_conv",
    "hconv/gate_bias",
    "hconv/value_conv",
    "hconv/out_conv",
    "grn/gamma",
    "grn/beta",
];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema_version: u32,
    model_sha256: String,
    reference_sha256: String,
    #[allow(dead_code)]
    reference_revision: String,
    #[allow(dead_code)]
    torch_version: String,
    #[allow(dead_code)]
    seed: u64,
    #[allow(dead_code)]
    dtype: String,
    #[allow(dead_code)]
    component: String,
    stem_output_shape: [usize; 4],
    stem_output: Vec<f32>,
    mask_shape: [usize; 4],
    mask: Vec<f32>,
    input_shape: [usize; 4],
    output: Vec<f32>,
    target: Vec<f32>,
    loss: f64,
    parameter_shapes: HashMap<String, Vec<usize>>,
    input_gradient: Vec<f32>,
    gradients: HashMap<String, Vec<f32>>,
}
/// The thirteen tensors of one body block.
#[derive(Debug)]
pub struct BodyParams<C: Backend> {
    /// `mix/norm` channel scale, shape `[C]`.
    pub mix_norm: Tensor<C, 1>,
    /// `mix/dw_value` depthwise weights, HW1C in the checkpoint.
    pub dw_value: Tensor<C, 4>,
    /// `mix/b_value` value-branch bias.
    pub b_value: Tensor<C, 1>,
    /// `mix/dw_gate` depthwise weights for the gate branch.
    pub dw_gate: Tensor<C, 4>,
    /// `mix/b_gate` gate-branch bias. This is the tensor whose gradient the B580 broadcast defect corrupted.
    pub b_gate: Tensor<C, 1>,
    /// `mix/dw_down` depthwise weights for the down projection.
    pub dw_down: Tensor<C, 4>,
    /// `hconv/norm` channel scale before HConvGLU.
    pub hconv_norm: Tensor<C, 1>,
    /// The HConvGLU block: Walsh band filters and the gate projection.
    pub hconv: HconvParams<C>,
    /// `grn/gamma` global-response-normalisation scale.
    pub grn_gamma: Tensor<C, 1>,
    /// `grn/beta` global-response-normalisation offset.
    pub grn_beta: Tensor<C, 1>,
}
#[derive(Debug, Serialize)]
struct Errors {
    max_absolute: f64,
    mean_absolute: f64,
    max_relative: f64,
}
fn errors(actual: &[f32], expected: &[f32]) -> Result<Errors> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "parity length differs: {} vs {}",
        actual.len(),
        expected.len()
    );
    ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite parity values"
    );
    let mut maximum = 0.0f64;
    let mut sum = 0.0;
    let mut relative = 0.0f64;
    for (a, e) in actual.iter().zip(expected) {
        let delta = (*a as f64 - *e as f64).abs();
        maximum = maximum.max(delta);
        sum += delta;
        relative = relative.max(delta / (*e as f64).abs().max(1e-8));
    }
    Ok(Errors {
        max_absolute: maximum,
        mean_absolute: sum / actual.len() as f64,
        max_relative: relative,
    })
}
fn values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}
fn weight(archive: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let tensor = archive
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(tensor.dtype() == Dtype::F32, "{name}: F32 required");
    let data = tensor
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect::<Vec<_>>();
    ensure!(
        data.iter().all(|v| v.is_finite()),
        "nonfinite tensor {name}"
    );
    Ok((tensor.shape().to_vec(), data))
}
/// One complete body block.
///
/// `x` is `[1, C, H, W]`; `mask` is `[1, 1, H, W]`. `index` is the block ordinal, used
/// only for error messages.
///
/// caller (the `mirage_body_block` re-export, the GPU probes, the external-consumer tests)
/// compiles unchanged. It resolves **both** kernels from the environment if set, otherwise from
/// the backend-specific recommendation, and builds the depthwise selector **for this call**,
/// which on the gather arm costs one index construction per geometry per call. The encoder does
/// not use it: [`crate::encoder::Encoder`] hoists one selector per model and calls
/// [`body_block_with_selector`], which is the path that costs nothing per step.
pub fn body_block<C: Backend>(
    x: Tensor<C, 4>,
    params: &BodyParams<C>,
    mask: Tensor<C, 4>,
    walsh: WalshOrder,
    index: usize,
) -> Result<Tensor<C, 4>> {
    let selector = HconvSelector::<C>::new(
        HconvKernel::resolve::<C>(&x.device())?,
        params.hconv.gate_conv.dims()[0],
        params.hconv.gate_conv.dims()[1],
        &x.device(),
    )?;
    let depthwise = DwconvSelector::<C>::resolve(&x.device())?;
    body_block_with_selectors(x, params, mask, walsh, index, &selector, &depthwise)
}

/// The same block with an **explicitly supplied** HConvGLU selector but a depthwise selector
/// resolved for this call.
///
/// `mirage_body_block_with_selector` re-export: adding a required argument to it would break a
/// §C forbids for `BodyParams`. A caller that wants the hoisted depthwise index — i.e. every step
/// loop — calls [`body_block_with_selectors`], which is what [`crate::encoder::Encoder`] does.
///
/// `PARAMEND_DWCONV_KERNEL` still selects the arm here; what it costs is one index construction per
/// geometry per call, which is exactly why it is not the encoder's path.
pub fn body_block_with_selector<C: Backend>(
    x: Tensor<C, 4>,
    params: &BodyParams<C>,
    mask: Tensor<C, 4>,
    walsh: WalshOrder,
    index: usize,
    selector: &HconvSelector<C>,
) -> Result<Tensor<C, 4>> {
    let depthwise = DwconvSelector::<C>::resolve(&x.device())?;
    body_block_with_selectors(x, params, mask, walsh, index, selector, &depthwise)
}

/// One complete body block with **explicitly supplied** implementation selectors.
///
/// The HConvGLU selector carries the [`crate::hconvglu_fused::GatherIndex`], which is a function
/// of `(channels, taps, device)` only — not of the token count, the canvas or the batch — so one
/// selector is built once per model and shared by all 16 body blocks and every step. The
/// [`DwconvSelector`] carries one [`crate::depthwise_wgrad::DwTapIndex`] per depthwise geometry,
/// built on first use for the canvas in flight; `body.rs` asserts `batch == 1` today, so one index
/// per geometry suffices, and a batched trainer would need one per batch size (the tap index folds
/// the batch axis into the gathered axis, unlike `hconvglu_fused::GatherIndex`).
///
/// `HconvKernel::Control` runs [`crate::hconvglu::hconvglu`] verbatim and `DwconvKernel::Control`
/// runs [`crate::stem::dwconv_bias`]/[`crate::stem::dwconv`] verbatim, so the reference path
/// remains reachable at all three mixes for numerical comparison.
pub fn body_block_with_selectors<C: Backend>(
    x: Tensor<C, 4>,
    params: &BodyParams<C>,
    mask: Tensor<C, 4>,
    walsh: WalshOrder,
    index: usize,
    selector: &HconvSelector<C>,
    depthwise: &DwconvSelector<C>,
) -> Result<Tensor<C, 4>> {
    body_block_observed(
        x,
        params,
        mask,
        walsh,
        index,
        selector,
        depthwise,
        |_, _, y| Ok(y),
    )
}

/// Execute the same body block with explicit diagnostic stage observers.
/// Stages are `normalization`, `hconv`, and `output`. The callback receives the
/// stage name, input and output. Normalization/HConv use `[1,H,W,C]`; output
/// uses `[1,C,H,W]` for both arguments. Returning output preserves the graph.
/// Diagnostic callers may detach it to measure the upstream derivative; such a
/// call deliberately cuts that backward edge and is not a complete backward.
///
/// # Errors
/// Returns ordinary block errors, callback errors, or an error if the callback
/// changes the normalized activation shape. No callback exists in normal model use.
#[allow(clippy::too_many_arguments)]
pub fn body_block_observed<C: Backend>(
    x: Tensor<C, 4>,
    params: &BodyParams<C>,
    mask: Tensor<C, 4>,
    walsh: WalshOrder,
    index: usize,
    selector: &HconvSelector<C>,
    depthwise: &DwconvSelector<C>,
    mut observe: impl FnMut(&str, Tensor<C, 4>, Tensor<C, 4>) -> Result<Tensor<C, 4>>,
) -> Result<Tensor<C, 4>> {
    let [batch, channels, height, width] = x.dims();
    ensure!(
        batch == 1,
        "body_block is implemented for batch 1 (the reference encodes one image)"
    );
    ensure!(
        mask.dims() == [1, 1, height, width],
        "mask {mask_dims:?} does not match the feature map",
        mask_dims = mask.dims()
    );
    let z = cnorm(x.clone(), params.mix_norm.clone());
    // The bias goes through the convolution's own bias argument on the control arm and through
    // `dwconv_gather`'s materialised broadcast on the gather arm: a plain broadcast add's backward
    let value = dwconv_bias_selected(
        z.clone(),
        params.dw_value.clone(),
        params.b_value.clone(),
        1,
        depthwise,
    )?;
    let gate = dwconv_bias_selected(
        z,
        params.dw_gate.clone(),
        params.b_gate.clone(),
        1,
        depthwise,
    )?;
    let mixed = dwconv_selected(
        value * activation::silu(gate),
        params.dw_down.clone(),
        1,
        depthwise,
    )?;
    let xt = x + mask.clone() * mixed;
    // `[1, H, W, C]` from here on: `band` and the Walsh transform act on the last axis.
    let hwc = xt.clone().permute([0, 2, 3, 1]);
    // The reference calls `zc_norm(xt, p[pre + "/hconv_norm/scale"])` with the default
    // `dim=-1` on this layout, i.e. normalized over the channel axis.
    let normalized = zc_norm_last(hwc.clone(), params.hconv_norm.clone())?;
    let normalized = observe("normalization", hwc.clone(), normalized)?;
    ensure!(
        normalized.dims() == [1, height, width, channels],
        "normalization observer changed shape"
    );
    let h = hconvglu_selected(normalized.clone(), params, walsh, selector)?;
    let h = observe("hconv", normalized, h)?;
    ensure!(
        h.dims() == [1, height, width, channels],
        "hconvglu returned {:?}, expected [1, {height}, {width}, {channels}]",
        h.dims()
    );
    // Broadcast the [1, H, W, 1] mask over the channel axis instead of reshaping it,
    // which would fail: the mask has one channel by construction.
    let mask_hwc = mask.clone().permute([0, 2, 3, 1]);
    // Flatten to [1, H*W, C] so the GRN reduction and the hconvglu output share a rank.
    let flat_h = h.reshape([1, height * width, channels]);
    let flat_mask = mask_hwc.clone().reshape([1, height * width, 1]);
    let masked = flat_mask.clone() * flat_h.clone();
    let squared = masked.clone() * masked;
    let r = (squared.sum_dim(1).sum_dim(1) + EPS).sqrt(); // [1, 1, C]
    let mean = r.clone().mean_dim(2); // [1, 1, 1]
    let gamma = params.grn_gamma.clone().reshape([1, 1, channels]);
    let beta = params.grn_beta.clone().reshape([1, 1, channels]);
    let g = flat_h.clone() + gamma * flat_h.clone() * (r / (mean + EPS)) + beta;
    let combined = hwc.reshape([1, height * width, channels]) + flat_mask * g;
    tracing::debug!(index, "body block");
    let output = combined
        .reshape([1, height, width, channels])
        .permute([0, 3, 1, 2]);
    let output = observe("output", xt, output)?;
    ensure!(
        output.dims() == [1, channels, height, width],
        "body observer changed output shape"
    );
    Ok(output)
}

/// The control's Walsh transform as the fused operator's `fn`-pointer argument.
///
/// [`hconvglu_fused`] takes the butterfly as a parameter so it cannot drift from the control's
/// implementation; this is that binding for the two orders the reference supports. `pub(crate)`
/// because `encoder.rs` needs the identical binding for its own call site.
pub(crate) fn walsh_fn<C: Backend, const D: usize>(order: WalshOrder) -> WalshFn<C, D> {
    match order {
        WalshOrder::Sequency => walsh_transform,
        WalshOrder::Natural => |t| Ok(crate::hconvglu::hadamard_transform(t)),
    }
}

/// HConvGLU at this call site, on whichever arm the selector names.
///
/// Both arms are written here, side by side, so the control stays visible: the `fused` closure is
/// the same four stages with `band` replaced by `gather`, and the `control` closure is literally
/// [`hconvglu`] with the caller's `WalshOrder`.
fn hconvglu_selected<C: Backend>(
    x: Tensor<C, 4>,
    params: &BodyParams<C>,
    walsh: WalshOrder,
    selector: &HconvSelector<C>,
) -> Result<Tensor<C, 4>> {
    if matches!(
        selector.kernel(),
        HconvKernel::StableControl | HconvKernel::StableActivations | HconvKernel::StableSilu
    ) {
        return crate::hconvglu::hconvglu_stable(x, &params.hconv, walsh);
    }
    let control_input = x.clone();
    select(
        selector,
        move |index| {
            hconvglu_fused(
                x,
                params.hconv.gate_conv.clone(),
                params.hconv.value_conv.clone(),
                params.hconv.out_conv.clone(),
                params.hconv.gate_bias.clone(),
                walsh_fn::<C, 4>(walsh),
                index,
            )
        },
        move || hconvglu(control_input, &params.hconv, walsh),
    )
}
/// `zc_norm` over the last axis, with the learned `(1 + scale)` gain on that axis.
fn zc_norm_last<C: Backend>(x: Tensor<C, 4>, scale: Tensor<C, 1>) -> Result<Tensor<C, 4>> {
    let channels = scale.dims()[0];
    ensure!(
        x.dims()[3] == channels,
        "normalization gain channels {channels} do not match the last axis {}",
        x.dims()[3]
    );
    let inverse = (x.clone().powf_scalar(2.0).mean_dim(3) + 1e-6)
        .sqrt()
        .recip();
    Ok(x * inverse * (scale.reshape([1, 1, 1, channels]) + 1.0))
}
/// Verify one complete body block against the pinned-reference fixture.
pub fn verify(
    fixture_path: &Path,
    checkpoint_path: &Path,
    output_path: &Path,
    walsh: WalshOrder,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    let f: Fixture = serde_json::from_slice(&fs::read(fixture_path)?)?;
    ensure!(f.schema_version == 1, "unsupported body fixture version");
    ensure!(
        file_hash(checkpoint_path)? == f.model_sha256,
        "body checkpoint hash mismatch"
    );
    let bytes = fs::read(checkpoint_path)?;
    let archive = SafeTensors::deserialize(&bytes)?;
    let device = Default::default();
    B::seed(&device, 0);
    let mut tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    for key in KEYS {
        let name = format!("body_0/{key}");
        let entry = weight(&archive, &name)?;
        ensure!(
            entry.1.iter().all(|v| v.is_finite()),
            "{name} contains nonfinite values"
        );
        ensure!(
            f.parameter_shapes.get(&name).is_some_and(|s| s == &entry.0),
            "{name} shape differs from the fixture"
        );
        tensors.insert(key.to_owned(), entry);
    }
    let t1 = |key: &str| -> Tensor<B, 1> {
        let (shape, data) = tensors[key].clone();
        let mut rank1 = [0usize; 1];
        rank1[0] = shape.iter().product();
        Tensor::<B, 1>::from_data(TensorData::new(data, rank1), &device).require_grad()
    };
    let t4 = |key: &str| -> Tensor<B, 4> {
        let (shape, data) = tensors[key].clone();
        let mut rank4 = [1usize; 4];
        rank4[..shape.len()].copy_from_slice(&shape);
        Tensor::<B, 4>::from_data(TensorData::new(data, rank4), &device).require_grad()
    };
    let params = BodyParams {
        mix_norm: t1("mix_norm/scale"),
        dw_value: t4("mix/dw_value"),
        b_value: t1("mix/b_value"),
        dw_gate: t4("mix/dw_gate"),
        b_gate: t1("mix/b_gate"),
        dw_down: t4("mix/dw_down"),
        hconv_norm: t1("hconv_norm/scale"),
        hconv: HconvParams {
            gate_conv: {
                let (shape, data) = tensors["hconv/gate_conv"].clone();
                Tensor::<B, 2>::from_data(TensorData::new(data, [shape[0], shape[1]]), &device)
                    .require_grad()
            },
            value_conv: {
                let (shape, data) = tensors["hconv/value_conv"].clone();
                Tensor::<B, 2>::from_data(TensorData::new(data, [shape[0], shape[1]]), &device)
                    .require_grad()
            },
            out_conv: {
                let (shape, data) = tensors["hconv/out_conv"].clone();
                Tensor::<B, 2>::from_data(TensorData::new(data, [shape[0], shape[1]]), &device)
                    .require_grad()
            },
            gate_bias: t1("hconv/gate_bias"),
        },
        grn_gamma: t1("grn/gamma"),
        grn_beta: t1("grn/beta"),
    };
    // The block input is the reference's own stem output, so this tests the block in the
    // position it actually occupies rather than on an invented tensor.
    let x = Tensor::<B, 4>::from_data(
        TensorData::new(f.stem_output.clone(), f.stem_output_shape),
        &device,
    )
    .require_grad();
    let mask = Tensor::<B, 4>::from_data(TensorData::new(f.mask.clone(), f.mask_shape), &device);
    let y = body_block(x.clone(), &params, mask, walsh, 0)?;
    ensure!(y.dims() == f.input_shape, "body output shape mismatch");
    let forward = errors(&values(y.clone())?, &f.output)?;
    let target =
        Tensor::<B, 4>::from_data(TensorData::new(f.target.clone(), f.input_shape), &device);
    let loss = (y.clone() * target).mean();
    let scalar = loss.clone().into_scalar() as f64;
    let grads = loss.backward();
    let input_error = errors(
        &values(x.grad(&grads).context("missing body input gradient")?)?,
        &f.input_gradient,
    )?;
    let mut gradient_errors = serde_json::Map::new();
    let mut worst: f64 = 0.0;
    let mut record = |name: &str, actual: Vec<f32>| -> Result<()> {
        let expected = f
            .gradients
            .get(name)
            .with_context(|| format!("fixture gradient {name} missing"))?;
        let e = errors(&actual, expected)?;
        worst = worst.max(e.max_absolute);
        gradient_errors.insert(name.to_owned(), serde_json::to_value(&e)?);
        Ok(())
    };
    record(
        "body_0/mix_norm/scale",
        values(params.mix_norm.grad(&grads).context("mix_norm")?)?,
    )?;
    record(
        "body_0/mix/dw_value",
        values(params.dw_value.grad(&grads).context("dw_value")?)?,
    )?;
    record(
        "body_0/mix/b_value",
        values(params.b_value.grad(&grads).context("b_value")?)?,
    )?;
    record(
        "body_0/mix/dw_gate",
        values(params.dw_gate.grad(&grads).context("dw_gate")?)?,
    )?;
    record(
        "body_0/mix/b_gate",
        values(params.b_gate.grad(&grads).context("b_gate")?)?,
    )?;
    record(
        "body_0/mix/dw_down",
        values(params.dw_down.grad(&grads).context("dw_down")?)?,
    )?;
    record(
        "body_0/hconv_norm/scale",
        values(params.hconv_norm.grad(&grads).context("hconv_norm")?)?,
    )?;
    record(
        "body_0/hconv/gate_conv",
        values(params.hconv.gate_conv.grad(&grads).context("gate_conv")?)?,
    )?;
    record(
        "body_0/hconv/value_conv",
        values(params.hconv.value_conv.grad(&grads).context("value_conv")?)?,
    )?;
    record(
        "body_0/hconv/out_conv",
        values(params.hconv.out_conv.grad(&grads).context("out_conv")?)?,
    )?;
    record(
        "body_0/hconv/gate_bias",
        values(params.hconv.gate_bias.grad(&grads).context("gate_bias")?)?,
    )?;
    record(
        "body_0/grn/gamma",
        values(params.grn_gamma.grad(&grads).context("grn_gamma")?)?,
    )?;
    record(
        "body_0/grn/beta",
        values(params.grn_beta.grad(&grads).context("grn_beta")?)?,
    )?;
    let tolerance = serde_json::json!({
        "forward_absolute": 3e-5, "input_gradient_absolute": 3e-5,
        "parameter_gradient_absolute": 3e-5, "loss_absolute": 1e-6});
    let passed = forward.max_absolute <= 3e-5
        && input_error.max_absolute <= 3e-5
        && worst <= 3e-5
        && (scalar - f.loss).abs() <= 1e-6;
    let report = serde_json::json!({
        "schema_version":1,
        "component":"Mirage body_0: gated depthwise mixing + HConvGLU + global response normalization",
        "backend":"Burn0.20.1 NdArray Autodiff F32 CPU",
        "walsh_order":match walsh { WalshOrder::Sequency => "sequency", WalshOrder::Natural => "natural" },
        "fixture_sha256":file_hash(fixture_path)?,
        "checkpoint_sha256":f.model_sha256,
        "reference_sha256":f.reference_sha256,
        "input_shape":f.input_shape,
        "stem_output_shape":f.stem_output_shape,
        "forward_errors":forward,
        "input_gradient_errors":input_error,
        "gradient_errors":gradient_errors,
        "parameter_gradient_worst_absolute":worst,
        "rust_loss":scalar,
        "reference_loss":f.loss,
        "seconds":start.elapsed().as_secs_f64(),
        "tolerances":tolerance,
        "passed":passed,
        "limitation":"One body block only, run on the reference's own stem output. No multi-block stack, no attention, no encoder and no training claim."
    });
    atomic_json(output_path, &report)?;
    ensure!(
        passed,
        "body block numerical parity failed; inspect {}",
        output_path.display()
    );
    Ok(report)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn errors_reject_mismatched_lengths() {
        assert!(errors(&[0.0], &[0.0, 1.0]).is_err());
    }
    #[test]
    fn keys_cover_every_body_tensor() {
        assert_eq!(KEYS.len(), 13);
        let unique: std::collections::HashSet<_> = KEYS.iter().collect();
        assert_eq!(unique.len(), 13);
    }
}
