//! Depthwise convolution weight gradient: reformulations that avoid Burn/CubeCL's
//! one-dispatch-per-channel-group fallback.
//!
//! # The defect this module exists to remove
//!
//! `burn-cubecl-0.20.1/src/kernel/conv/backward_weight/fallback.rs:52-109`
//! (`conv_weight_grad_groups`) contains
//!
//! ```text
//! for g in 0..options.groups {              // groups == channels for a depthwise conv
//!     let input = slice(input_swapped.clone(), &[start_idx_ci..end_idx_ci]);
//!     let grad  = slice(output_grad_swapped.clone(), &[start_idx_co..end_idx_co]);
//!     let weight_grad_tmp = conv_forward_nhwc(input, grad, None, …)?;
//!     weight_grad = slice_assign(weight_grad, &slices, weight_grad_tmp);
//! }
//! ```
//!
//! so a depthwise conv emits **four dispatches per channel** (two `Slice`, one
//! `DirectConv2dKernel`, one `SliceAssign`) to produce **nine floats**. Measured on the Arc
//! B580 at canvas 512 / batch 1 that is `16·3·512 + (32+64+128+256) = 25 056` group
//! iterations, `25 057` `DirectConv2dKernel` launches and `100 225` launches in total per
//! training step — 26.6 % of the step and 89.2 % of what remains after HConvGLU fusion.
//!
//! # Why this is a *reformulation* module and not a kernel
//!
//! the depthwise gradient findings §3 establishes, from the pinned sources, that:
//!
//! 1. **No `ConvStrategy` avoids the loop.** `conv_weight_backward`
//!    (`burn-cubecl-0.20.1/src/kernel/conv/base.rs:120-143`) sends `Direct` to the fallback,
//!    sends `ImplicitGemm` to the fallback whenever `groups != 1`, and `Autotune`'s GEMM
//!    candidates reject grouped work outright (`…/backward_weight/implicit_gemm/launch.rs:105`,
//!    `ConvSetupError::Groups`), leaving `wgrad_fallback` as the only runnable variant.
//! 2. **Paramend has no seam on the weight-gradient edge.** Burn 0.20.1 exposes no per-op
//!    gradient hook and no backend-delegation macro; the only way to change what autodiff
//!    computes for `conv2d`'s weight is to change the *forward expression* it differentiates.
//!
//! Both facts point the same way: the cheapest correct intervention is to compute the same
//! gradient from a **different, differentiable expression** built only from Burn's public
//! tensor API. That is what [`dwconv_gather`] is.
//!
//! # The two forms here
//!
//! * [`DwTapIndex`] + [`dwconv_gather`] — the depthwise convolution re-expressed as
//!   `gather` + broadcast-multiply + reduce over the nine taps. It is **differentiable and
//!   drop-in**: same signature as `stem::dwconv`/`stem::dwconv_bias`, so a call site swaps one
//!   name. Its backward needs no per-channel loop, and `gather`'s backward is a single
//!   `scatter_add` (`burn-autodiff-0.20.1/src/ops/tensor.rs:958`) rather than 512 iterations.
//! * [`depthwise_wgrad_direct`] / [`depthwise_wgrad_host`] — the weight gradient alone,
//!   computed straight from `x` and `dy` with no autodiff node. These are the "if only the edge
//!   were interceptable" arms: they exist to give the report a measured floor for each route,
//!   not because they can be wired in today.
//!
//! # Indexing, derived from the pinned source and not from a textbook
//!
//! `crate::stem::dwconv_bias` (`crates/paramend/src/stem.rs:258-282`) does
//!
//! ```text
//! padded = x.pad((kw/2, kw/2, kh/2, kh/2), Constant(0.0))       // 3×3 ⇒ (1,1,1,1)
//! conv2d(padded, hw1c.permute([3,2,0,1]), Some(bias),
//!        ConvOptions::new([stride, stride], [0, 0], [1, 1], channels))
//! ```
//!
//! so the convolution's **own** padding is zero and every tap offset is already baked into the
//! padded buffer. Writing `s` for the stride and `p = k/2` for the pre-pad, the output extent is
//! `out = (H + 2p − k)/s + 1`, and, per channel `c`,
//!
//! ```text
//! y[c, oy, ox]      = Σ_{kh,kw} w[c, kh, kw] · x_pad[c, oy·s + kh, ox·s + kw]
//! dW[c, kh, kw]     = Σ_n Σ_{oy,ox} dy[n, c, oy, ox] · x_pad[n, c, oy·s + kh, ox·s + kw]
//! db[c]             = Σ_n Σ_{oy,ox} dy[n, c, oy, ox]
//! dx_pad[n,c,i,j]   = Σ_{kh,kw} dy[n, c, (i−kh)/s, (j−kw)/s] · w[c, kh, kw]   (s | i−kh)
//! ```
//!
//! The `dW` writes are **unique per `(c, kh, kw)`** — no two work items collide, so the
//! reduction needs no atomics and its order is a property of the reduce tree, not of the
//! scheduler. That is the structural advantage over `band`, whose `scatter_add` is
//! order-dependent at one ulp.
#![allow(dead_code)]

use anyhow::{Result, ensure};
use burn::tensor::{Int, Tensor, TensorData, backend::Backend};

/// One depthwise-convolution geometry: everything the tap pattern depends on except the device.
///
/// Grouped into a struct rather than passed as eight positional arguments, because six of the
/// eight are bare `usize` and a transposed pair would compile silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// Channel count; also the group count, since the convolution is depthwise.
    pub channels: usize,
    /// Batch extent. Part of the geometry because the index folds the batch axis into the gathered
    /// axis so one reduction can span it.
    pub batch: usize,
    /// Input height and width (square).
    pub side: usize,
    /// Square kernel extent.
    pub kernel: usize,
    /// Stride on both spatial axes.
    pub stride: usize,
    /// Symmetric pre-pad on both spatial axes.
    pub pad: usize,
}

impl Geometry {
    /// Output spatial extent this geometry produces.
    pub fn out_side(&self) -> usize {
        (self.side + 2 * self.pad - self.kernel) / self.stride + 1
    }
}

/// A depthwise-convolution tap index, hoisted out of the step.
///
/// The pattern depends on `(channels, batch, in_h, in_w, kernel, stride, pad)` and on nothing
/// else, so it is built once per model geometry per device — exactly like
/// `crate::hconvglu_fused::GatherIndex`. Note the difference from that type: the depthwise index
/// **does** depend on the batch size (the batch axis is folded into the gathered axis so the
/// reduction can span it), so a second batch size needs a second index.
#[derive(Debug, Clone)]
pub struct DwTapIndex<B: Backend> {
    /// `[channels, batch·out_h·out_w·taps, 1]` flat offsets into `[channels, batch·padded_h·padded_w]`.
    indices: Tensor<B, 3, Int>,
    channels: usize,
    batch: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
}

impl<B: Backend> DwTapIndex<B> {
    /// Build the tap pattern for one depthwise convolution geometry.
    pub fn new(geometry: Geometry, device: &B::Device) -> Result<Self> {
        Self::new_with_tap_shift(geometry, 0, device)
    }

    /// Build the same pattern with `tap.d[0]` displaced by `shift` flat positions, clamped into
    /// the padded extent.
    ///
    /// `shift == 0` is identical to [`DwTapIndex::new`]. **Any other value is a deliberately
    /// wrong tap offset**, and the only reason it exists is the negative control: the parity
    /// harness must show that a one-position shift is *rejected* by the same comparison the
    /// real candidates pass. It lives here, rather than in a private copy inside the harness, so
    /// the control mutates the shipped construction and cannot drift from it.
    ///
    /// Clamping rather than erroring is deliberate: the gate has to fail on the numbers, not on
    /// an index-out-of-range panic.
    pub fn new_with_tap_shift(geometry: Geometry, shift: i64, device: &B::Device) -> Result<Self> {
        let Geometry {
            channels,
            batch,
            side,
            kernel,
            stride,
            pad,
        } = geometry;
        let (in_h, in_w) = (side, side);
        ensure!(channels >= 1, "depthwise conv needs at least one channel");
        ensure!(batch >= 1, "depthwise conv needs at least one batch item");
        ensure!(kernel >= 1, "depthwise conv needs a positive kernel");
        ensure!(stride >= 1, "depthwise conv needs a positive stride");
        ensure!(
            in_h + 2 * pad >= kernel && in_w + 2 * pad >= kernel,
            "padded input {in_h}x{in_w} (pad {pad}) is smaller than the {kernel}x{kernel} kernel"
        );
        let out_h = (in_h + 2 * pad - kernel) / stride + 1;
        let out_w = (in_w + 2 * pad - kernel) / stride + 1;
        let padded_h = in_h + 2 * pad;
        let padded_w = in_w + 2 * pad;
        let plane = padded_h * padded_w;
        let taps = kernel * kernel;
        let rows = batch * out_h * out_w * taps;

        let mut data = Vec::with_capacity(channels * rows);
        let last = (batch * plane - 1) as i64;
        for _c in 0..channels {
            for n in 0..batch {
                for oy in 0..out_h {
                    for ox in 0..out_w {
                        for kh in 0..kernel {
                            for kw in 0..kernel {
                                let i = oy * stride + kh;
                                let j = ox * stride + kw;
                                let flat = n * plane + i * padded_w + j;
                                data.push((flat as i64 + shift).clamp(0, last));
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            indices: Tensor::<B, 3, Int>::from_data(
                TensorData::new(data, [channels, rows, 1]),
                device,
            ),
            channels,
            batch,
            kernel,
            stride,
            pad,
            in_h,
            in_w,
            out_h,
            out_w,
        })
    }

    /// Channels this pattern applies to.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Batch extent this pattern applies to.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Output spatial extent `(out_h, out_w)`.
    pub fn out_extent(&self) -> (usize, usize) {
        (self.out_h, self.out_w)
    }

    /// `(kernel, stride, pad)` this pattern was built for.
    pub fn geometry(&self) -> (usize, usize, usize) {
        (self.kernel, self.stride, self.pad)
    }

    /// Input spatial extent `(in_h, in_w)`.
    pub fn in_extent(&self) -> (usize, usize) {
        (self.in_h, self.in_w)
    }
}

/// Depthwise convolution as `gather` + broadcast-multiply + reduce over the nine taps.
///
/// Drop-in for [`crate::stem::dwconv_bias`]: same argument order, same `HW1C` weight layout, same
/// symmetric pad, same `groups = channels` semantics, same result shape `[N, C, out_h, out_w]`.
///
/// The point of the form is its **backward**. Differentiating this expression instead of
/// `conv2d(.., groups = C)` replaces the per-channel-group loop with:
///
/// * `dW[c, k] = Σ_{n, oy, ox} gathered[c, n·out·9 + q·9 + k] · dy[c, n·out + q]` — one broadcast
///   multiply and one reduce, no loop;
/// * `dx_pad` — one `scatter_add`, Burn's `Gather` backward, which is a single dispatch.
pub fn dwconv_gather<B: Backend>(
    x: Tensor<B, 4>,
    hw1c: Tensor<B, 4>,
    bias: Option<Tensor<B, 1>>,
    index: &DwTapIndex<B>,
) -> Result<Tensor<B, 4>> {
    let [batch, channels, in_h, in_w] = x.dims();
    let [kernel_h, kernel_w, one, weight_channels] = hw1c.dims();
    ensure!(
        kernel_h == kernel_w,
        "depthwise tap index is square; got a {kernel_h}x{kernel_w} kernel"
    );
    ensure!(
        one == 1,
        "depthwise weights must be HW1C (got a middle extent of {one})"
    );
    ensure!(
        weight_channels == channels && index.channels == channels,
        "channel mismatch: input {channels}, weights {weight_channels}, index {}",
        index.channels
    );
    ensure!(
        (batch, in_h, in_w) == (index.batch, index.in_h, index.in_w),
        "input {:?} does not match the index geometry (batch {}, {}x{})",
        (batch, in_h, in_w),
        index.batch,
        index.in_h,
        index.in_w
    );
    let (kernel, _stride, pad) = index.geometry();
    ensure!(
        kernel == kernel_h && kernel == kernel_w,
        "index kernel {kernel} does not match the weights {kernel_h}x{kernel_w}"
    );

    let padded = x.pad(
        (pad, pad, pad, pad),
        burn::tensor::ops::PadMode::Constant(0.0),
    );

    // [C, N·P, 1] so a single `gather` along dim 1 can address every (batch, spatial) position of
    // every channel. The permutation is materialised once; the gather then reads it directly.
    let plane = (in_h + 2 * pad) * (in_w + 2 * pad);
    let flat = padded
        .permute([1, 0, 2, 3])
        .reshape([channels, batch * plane, 1]);

    let taps = kernel * kernel;
    let rows = batch * index.out_h * index.out_w;
    let gathered = flat
        .gather(1, index.indices.clone())
        .reshape([channels, rows, taps]);

    // [C, 1, taps] broadcasts over the row axis. The weights are HW1C, i.e. the channel axis is
    // *fastest*, so they must be permuted to `[C, kh, kw]` before the tap reshape — reshaping
    // `[kh, kw, 1, c]` straight to `[C, taps]` would read c as the tap axis.
    let w = hw1c
        .permute([3, 0, 1, 2])
        .reshape([channels, taps])
        .reshape([channels, 1, taps]);
    let mixed = gathered * w;
    let summed = mixed.sum_dim(2);

    let mut out = summed
        .reshape([channels, batch, index.out_h, index.out_w])
        .permute([1, 0, 2, 3]);

    if let Some(bias) = bias {
        ensure!(
            bias.dims() == [channels],
            "depthwise bias must be [{channels}], got {:?}",
            bias.dims()
        );
        // gpu-numerical.md` §4 shows that a broadcast add whose left operand is uniquely owned
        // lets `burn-cubecl` write in place, and that the resulting buffer makes the bias reduce
        // read the wrong strides on this device. `mul_scalar(1.0)` forces a distinct, contiguous
        // buffer first, which is one of the three documented ways to deny the in-place write.
        out = out.mul_scalar(1.0) + bias.reshape([1, channels, 1, 1]);
    }

    Ok(out)
}

/// The depthwise weight gradient alone, as a graph of Burn ops.
///
/// `dW[c, kh, kw] = Σ_n Σ_{oy,ox} dy[n,c,oy,ox] · x_pad[n,c,oy·s+kh, ox·s+kw]`, in the `HW1C`
/// layout the call sites use. Because the writes are unique per `(c, kh, kw)` the reduce needs no
/// atomics; its order is the reduce tree's, so it is reproducible run to run.
///
/// This is the arm that would be used **if** the weight-gradient edge were interceptable. It
/// costs one gather, one broadcast multiply and one reduce — no per-channel loop. The tensor API
/// offers no such interception point in Burn 0.20.1 (see the module docs), so this function is
/// measured and validated but not wired into `stem.rs`/`body.rs`; [`dwconv_gather`] is the
/// integrable route to the same launch reduction.
pub fn depthwise_wgrad_direct<B: Backend>(
    x: Tensor<B, 4>,
    dy: Tensor<B, 4>,
    index: &DwTapIndex<B>,
) -> Result<Tensor<B, 4>> {
    let [batch, channels, in_h, in_w] = x.dims();
    let (kernel, stride, pad) = index.geometry();
    ensure!(
        dy.dims() == [batch, channels, index.out_h, index.out_w],
        "output gradient {:?} does not match [{batch}, {channels}, {}, {}]",
        dy.dims(),
        index.out_h,
        index.out_w
    );
    ensure!(
        index.channels == channels && index.batch == batch,
        "index geometry does not match the input"
    );
    let _ = stride;

    let padded = x.pad(
        (pad, pad, pad, pad),
        burn::tensor::ops::PadMode::Constant(0.0),
    );
    let plane = (in_h + 2 * pad) * (in_w + 2 * pad);
    let flat = padded
        .permute([1, 0, 2, 3])
        .reshape([channels, batch * plane, 1]);
    let taps = kernel * kernel;
    let rows = batch * index.out_h * index.out_w;
    let gathered = flat
        .gather(1, index.indices.clone())
        .reshape([channels, rows, taps]);

    // dy as [C, rows, 1] so the product broadcasts over the tap axis.
    let dy_rows = dy.permute([1, 0, 2, 3]).reshape([channels, rows, 1]);

    let products = gathered * dy_rows;
    // Sum over the row axis (batch and both output spatial axes). One reduce, unique writes.
    let reduced = products.sum_dim(1);

    // `reduced` is `[C, 1, taps]`; the call sites want HW1C, i.e. `[kh, kw, 1, c]`. A flat reshape
    // from `[C, kh, kw]` to `[kh, kw, 1, C]` would preserve the *linear* index while the axes mean
    // different things, so the channel axis has to be permuted into place first.
    Ok(reduced
        .reshape([channels, kernel, kernel])
        .permute([1, 2, 0])
        .reshape([kernel, kernel, 1, channels]))
}

/// The same weight gradient computed in plain `f32` loops on the host.
///
/// Included because option 2 of the design decision ("host-side fused wgrad") has to be judged on
/// a measurement rather than on intuition. It is the honest form of that option: both operands are
/// pulled to the host (`into_data`, which forces a device drain) and the result is pushed back, so
/// the round trip that a real integration would pay is inside the timed region.
///
/// `reduction` selects the accumulation order so the determinism claim can be tested rather than
/// asserted:
///
/// * [`Accumulation::Spatial`] — the reference order, `Σ_n Σ_{oy} Σ_{ox}`. Deterministic.
/// * [`Accumulation::Tap`] — `Σ_{kh} Σ_{kw}` outermost, which is a *different* real-valued sum
///   and therefore differs from the reference in the last f32 bits. Used only to show the harness
///   can tell two orders apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accumulation {
    /// `Σ_n Σ_{oy} Σ_{ox}` — the order a per-channel reduce uses.
    Spatial,
    /// `Σ_{kh} Σ_{kw}` outermost.
    Tap,
}

/// Host implementation of [`depthwise_wgrad_direct`]; see [`Accumulation`] for the order argument.
pub fn depthwise_wgrad_host<B: Backend>(
    x: Tensor<B, 4>,
    dy: Tensor<B, 4>,
    index: &DwTapIndex<B>,
    order: Accumulation,
    device: &B::Device,
) -> Result<Tensor<B, 4>> {
    let [batch, channels, in_h, in_w] = x.dims();
    // The geometry comes from the index, never from separately-passed scalars: two sources for the
    // same constant is how a "pad offset skipped" inconsistency reaches a harness as a passing case.
    let (kernel, stride, pad) = index.geometry();
    let out_h = (in_h + 2 * pad - kernel) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel) / stride + 1;
    ensure!(
        dy.dims() == [batch, channels, out_h, out_w],
        "output gradient {:?} does not match [{batch}, {channels}, {out_h}, {out_w}]",
        dy.dims()
    );

    // The round trip is part of the measurement.
    let xs = to_host(x)?;
    let dys = to_host(dy)?;

    let padded_h = in_h + 2 * pad;
    let padded_w = in_w + 2 * pad;
    let mut padded = vec![0.0f32; batch * channels * padded_h * padded_w];
    for n in 0..batch {
        for c in 0..channels {
            for i in 0..in_h {
                for j in 0..in_w {
                    let src = ((n * channels + c) * in_h + i) * in_w + j;
                    let dst = ((n * channels + c) * padded_h + i + pad) * padded_w + j + pad;
                    padded[dst] = xs[src];
                }
            }
        }
    }

    let mut out = vec![0.0f32; kernel * kernel * channels];
    match order {
        Accumulation::Spatial => {
            for c in 0..channels {
                for kh in 0..kernel {
                    for kw in 0..kernel {
                        let mut acc = 0.0f32;
                        for n in 0..batch {
                            for oy in 0..out_h {
                                for ox in 0..out_w {
                                    let i = oy * stride + kh;
                                    let j = ox * stride + kw;
                                    let p = ((n * channels + c) * padded_h + i) * padded_w + j;
                                    let g = ((n * channels + c) * out_h + oy) * out_w + ox;
                                    acc += dys[g] * padded[p];
                                }
                            }
                        }
                        out[(kh * kernel + kw) * channels + c] = acc;
                    }
                }
            }
        }
        Accumulation::Tap => {
            for c in 0..channels {
                for n in 0..batch {
                    for oy in 0..out_h {
                        for ox in 0..out_w {
                            let g = ((n * channels + c) * out_h + oy) * out_w + ox;
                            let d = dys[g];
                            for kh in 0..kernel {
                                for kw in 0..kernel {
                                    let i = oy * stride + kh;
                                    let j = ox * stride + kw;
                                    let p = ((n * channels + c) * padded_h + i) * padded_w + j;
                                    out[(kh * kernel + kw) * channels + c] += d * padded[p];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(Tensor::<B, 4>::from_data(
        TensorData::new(out, [kernel, kernel, 1, channels]),
        device,
    ))
}

/// Read a tensor back to the host as `f32`.
pub fn to_host<B: Backend, const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| anyhow::anyhow!("tensor is not readable as f32: {error}"))
}

#[cfg(test)]
mod tests {
    //! The unit-level statements. The full matrix (production shapes, batch, canvas, SGD steps,
    //! honest on a plain `cargo test` and are fast enough to run on every gate.

    use super::*;
    use burn::backend::{Autodiff, NdArray};

    type Cpu = NdArray<f32>;
    type Ad = Autodiff<Cpu>;

    fn ramp(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32) * 0.017 + seed).sin() * 0.7 + 0.3 * ((i % 7) as f32) / 7.0)
            .collect()
    }

    fn worst(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
        assert_eq!(a.len(), b.len(), "length mismatch");
        let mut max_abs = 0.0f64;
        let mut peak = 0.0f64;
        let mut sq = 0.0f64;
        let mut norm = 0.0f64;
        for (x, y) in a.iter().zip(b) {
            let d = (*x as f64 - *y as f64).abs();
            max_abs = max_abs.max(d);
            peak = peak.max((*y as f64).abs());
            sq += d * d;
            norm += (*y as f64) * (*y as f64);
        }
        (
            max_abs,
            max_abs / peak.max(1e-30),
            sq.sqrt() / norm.sqrt().max(1e-30),
        )
    }

    /// `dwconv_gather` must reproduce `conv2d(.., groups = C)` — forward, input gradient and
    /// weight gradient — with **non-zero, varied** data, at a stride-1 and a stride-2 geometry.
    #[test]
    fn gather_depthwise_matches_grouped_conv2d() {
        for (channels, side, kernel, stride, pad) in
            [(3usize, 6usize, 3usize, 1usize, 1usize), (4, 8, 3, 2, 1)]
        {
            let dev = <Ad as Backend>::Device::default();
            let x = Tensor::<Ad, 4>::from_data(
                TensorData::new(
                    ramp(channels * side * side, 0.11),
                    [1, channels, side, side],
                ),
                &dev,
            )
            .require_grad();
            let w = Tensor::<Ad, 4>::from_data(
                TensorData::new(
                    ramp(kernel * kernel * channels, 0.73),
                    [kernel, kernel, 1, channels],
                ),
                &dev,
            )
            .require_grad();

            let index = DwTapIndex::<Ad>::new(
                Geometry {
                    channels,
                    batch: 1,
                    side,
                    kernel,
                    stride,
                    pad,
                },
                &dev,
            )
            .unwrap_or_else(|e| panic!("index: {e}"));
            let fast = dwconv_gather(x.clone(), w.clone(), None, &index)
                .unwrap_or_else(|e| panic!("gather: {e}"));

            let padded = x.clone().pad(
                (pad, pad, pad, pad),
                burn::tensor::ops::PadMode::Constant(0.0),
            );
            let reference = burn::tensor::module::conv2d(
                padded,
                w.clone().permute([3, 2, 0, 1]),
                None,
                burn::tensor::ops::ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
            );

            assert_eq!(fast.dims(), reference.dims(), "forward shape");
            let (fwd_max, fwd_rel, _) = worst(
                &to_host(fast.clone()).unwrap_or_else(|e| panic!("{e}")),
                &to_host(reference.clone()).unwrap_or_else(|e| panic!("{e}")),
            );
            assert!(
                fwd_rel < 1e-5,
                "{channels}c {side}^2 k{kernel} s{stride}: forward max_abs {fwd_max:e} \
                 rel {fwd_rel:e}"
            );

            // Weight gradient, both arms in the same graph shape so only the expression differs.
            let loss_fast = fast.sum();
            let grads_fast = loss_fast.backward();
            let dw_fast = w
                .grad(&grads_fast)
                .unwrap_or_else(|| panic!("no gather weight gradient"));
            let gx_fast = x
                .grad(&grads_fast)
                .unwrap_or_else(|| panic!("no gather input gradient"));

            let loss_ref = reference.sum();
            let grads_ref = loss_ref.backward();
            // `w` is the leaf, so its gradient is in the leaf's own HW1C layout — the same layout
            // `dwconv_gather`'s backward produces. No permutation on either side.
            let dw_ref = w
                .grad(&grads_ref)
                .map(|g| to_host(g).unwrap_or_else(|e| panic!("{e}")))
                .unwrap_or_else(|| panic!("no reference weight gradient"));
            let gx_ref = x
                .grad(&grads_ref)
                .unwrap_or_else(|| panic!("no reference input gradient"));

            assert_eq!(
                dw_fast.dims(),
                [kernel, kernel, 1, channels],
                "weight gradient shape"
            );
            let (dw_max, dw_rel, dw_l2) =
                worst(&to_host(dw_fast).unwrap_or_else(|e| panic!("{e}")), &dw_ref);
            assert!(
                dw_rel < 1e-5,
                "{channels}c {side}^2 s{stride}: weight grad max_abs {dw_max:e} rel {dw_rel:e} \
                 l2 {dw_l2:e}"
            );

            assert_eq!(gx_fast.dims(), gx_ref.dims(), "input gradient shape");
            let (gx_max, gx_rel, gx_l2) = worst(
                &to_host(gx_fast).unwrap_or_else(|e| panic!("{e}")),
                &to_host(gx_ref).unwrap_or_else(|e| panic!("{e}")),
            );
            assert!(
                gx_rel < 1e-5,
                "{channels}c {side}^2 s{stride}: input grad max_abs {gx_max:e} rel {gx_rel:e} \
                 l2 {gx_l2:e}"
            );
        }
    }

    /// The negative control: a one-position tap shift must be rejected by the *same* comparison
    /// the passing case clears. Without this the passing result proves nothing.
    #[test]
    fn a_one_position_tap_shift_is_rejected() {
        let dev = <Cpu as Backend>::Device::default();
        let (channels, side, kernel, stride, pad) = (3usize, 6usize, 3usize, 1usize, 1usize);
        let x = Tensor::<Cpu, 4>::from_data(
            TensorData::new(
                ramp(channels * side * side, 0.11),
                [1, channels, side, side],
            ),
            &dev,
        );
        let w = Tensor::<Cpu, 4>::from_data(
            TensorData::new(
                ramp(kernel * kernel * channels, 0.73),
                [kernel, kernel, 1, channels],
            ),
            &dev,
        );
        let geometry = Geometry {
            channels,
            batch: 1,
            side,
            kernel,
            stride,
            pad,
        };
        let good = DwTapIndex::<Cpu>::new(geometry, &dev).unwrap_or_else(|e| panic!("index: {e}"));
        let bad = DwTapIndex::<Cpu>::new_with_tap_shift(geometry, 1, &dev)
            .unwrap_or_else(|e| panic!("index: {e}"));

        let a = to_host(
            dwconv_gather(x.clone(), w.clone(), None, &good).unwrap_or_else(|e| panic!("{e}")),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let b = to_host(
            dwconv_gather(x.clone(), w.clone(), None, &bad).unwrap_or_else(|e| panic!("{e}")),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let (max_abs, rel, _) = worst(&b, &a);
        assert!(
            rel > 1e-3,
            "a one-position tap shift produced rel {rel:e} (max_abs {max_abs:e}); the negative \
             control did not fail, so the parity criterion is too loose to prove anything"
        );
    }

    /// The direct weight-gradient operator must equal the grouped-conv autodiff gradient, and must
    /// be bit-reproducible run to run (unique writes, no atomics).
    #[test]
    fn direct_wgrad_matches_autodiff_and_is_reproducible() {
        let dev = <Ad as Backend>::Device::default();
        let (channels, side, kernel, stride, pad) = (4usize, 8usize, 3usize, 2usize, 1usize);
        let x_plain = Tensor::<Ad, 4>::from_data(
            TensorData::new(
                ramp(channels * side * side, 0.29),
                [1, channels, side, side],
            ),
            &dev,
        );
        let w = Tensor::<Ad, 4>::from_data(
            TensorData::new(
                ramp(kernel * kernel * channels, 0.51),
                [kernel, kernel, 1, channels],
            ),
            &dev,
        )
        .require_grad();
        let padded = x_plain.clone().pad(
            (pad, pad, pad, pad),
            burn::tensor::ops::PadMode::Constant(0.0),
        );
        let y = burn::tensor::module::conv2d(
            padded,
            w.clone().permute([3, 2, 0, 1]),
            None,
            burn::tensor::ops::ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
        );
        // A *varied* output gradient, not the all-ones one a bare `.sum()` would produce: the
        // weight gradient is only meaningfully exercised when each `dy` element differs.
        let dy_host: Vec<f32> = (0..channels * 4 * 4)
            .map(|i| ((i as f32) * 0.043 + 0.5).cos() * 0.9 + 0.1)
            .collect();
        let dy =
            Tensor::<Ad, 4>::from_data(TensorData::new(dy_host.clone(), [1, channels, 4, 4]), &dev);
        // `Σ(y · dy)` has `dL/dy = dy`, so this is exactly the weight gradient for that `dy`.
        let grads = (y.clone() * dy.clone()).sum().backward();
        // `w` is the leaf, so its gradient is already in the leaf's HW1C layout — the same layout
        // `depthwise_wgrad_direct` returns. No permutation on either side.
        let dw_ref = w
            .grad(&grads)
            .map(|g| to_host(g).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|| panic!("no weight gradient"));

        let index = DwTapIndex::<Ad>::new(
            Geometry {
                channels,
                batch: 1,
                side,
                kernel,
                stride,
                pad,
            },
            &dev,
        )
        .unwrap_or_else(|e| panic!("index: {e}"));

        let first = depthwise_wgrad_direct(x_plain.clone(), dy.clone(), &index)
            .map(|t| to_host(t).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|e| panic!("{e}"));
        let second = depthwise_wgrad_direct(x_plain.clone(), dy.clone(), &index)
            .map(|t| to_host(t).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|e| panic!("{e}"));

        let (max_abs, rel, l2) = worst(&first, &dw_ref);
        assert!(
            rel < 1e-5,
            "direct wgrad rel {rel:e} (max_abs {max_abs:e} l2 {l2:e})"
        );
        assert_eq!(first, second, "the direct operator is not bit-reproducible");

        // The host form, in the reference order, must agree to f32 rounding as well.
        let host = depthwise_wgrad_host(
            x_plain.clone(),
            dy.clone(),
            &index,
            Accumulation::Spatial,
            &dev,
        )
        .map(|t| to_host(t).unwrap_or_else(|e| panic!("{e}")))
        .unwrap_or_else(|e| panic!("{e}"));
        let (h_max, h_rel, h_l2) = worst(&host, &dw_ref);
        assert!(
            h_rel < 1e-5,
            "host wgrad rel {h_rel:e} (max_abs {h_max:e} l2 {h_l2:e})"
        );
    }

    /// The bias must survive the reformulated path. the recorded GPU numerical findings records
    /// that a broadcast add over a uniquely-owned convolution output returns a wrong bias gradient
    /// on this device, so the bias arm is asserted here rather than assumed.
    #[test]
    fn bias_gradient_survives_the_gather_path() {
        let dev = <Ad as Backend>::Device::default();
        let (channels, side, kernel, stride, pad) = (3usize, 6usize, 3usize, 1usize, 1usize);
        let x = Tensor::<Ad, 4>::from_data(
            TensorData::new(
                ramp(channels * side * side, 0.37),
                [1, channels, side, side],
            ),
            &dev,
        )
        .require_grad();
        let w = Tensor::<Ad, 4>::from_data(
            TensorData::new(
                ramp(kernel * kernel * channels, 0.83),
                [kernel, kernel, 1, channels],
            ),
            &dev,
        )
        .require_grad();
        let b = Tensor::<Ad, 1>::from_data(TensorData::new(ramp(channels, 0.19), [channels]), &dev)
            .require_grad();

        let index = DwTapIndex::<Ad>::new(
            Geometry {
                channels,
                batch: 1,
                side,
                kernel,
                stride,
                pad,
            },
            &dev,
        )
        .unwrap_or_else(|e| panic!("index: {e}"));
        let fast = dwconv_gather(x.clone(), w.clone(), Some(b.clone()), &index)
            .unwrap_or_else(|e| panic!("gather: {e}"));
        let grads = fast.sum().backward();
        let db_fast = b
            .grad(&grads)
            .map(|g| to_host(g).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|| panic!("no bias gradient on the gather path"));

        let padded = x.clone().pad(
            (pad, pad, pad, pad),
            burn::tensor::ops::PadMode::Constant(0.0),
        );
        let reference = burn::tensor::module::conv2d(
            padded,
            w.clone().permute([3, 2, 0, 1]),
            Some(b.clone()),
            burn::tensor::ops::ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
        );
        let grads_ref = reference.sum().backward();
        let db_ref = b
            .grad(&grads_ref)
            .map(|g| to_host(g).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|| panic!("no reference bias gradient"));

        let (max_abs, rel, _) = worst(&db_fast, &db_ref);
        assert!(rel < 1e-5, "bias grad rel {rel:e} (max_abs {max_abs:e})");
    }
}
