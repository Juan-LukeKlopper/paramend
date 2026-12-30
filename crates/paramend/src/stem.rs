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
//! Mirage stem: the stride-2 convolution plus four depthwise/pointwise stages.
//!
//! Semantics from the pinned public Oasis reference (`reference.py` revision
//! `3d7967510c10fcdbca48a6ab325287ce3307d9fb`, `Mirage.encode:565`):
//!
//! ```text
//! f = ms[2]     * cnorm(conv3(x, w0, stride 2),    norm_0)
//! for j in 1..=4:
//!     y = dwconv(silu(f), dw_j, stride 2)
//!     f = ms[2^(j+1)] * cnorm(pw(y, pw_j), norm_j)
//! ```
//!
//! Layout conventions that must not drift (all verified against the reference):
//!
//! * `conv3` weights are HWIO and are permuted to OIHW before `conv2d`.
//! * `dwconv` weights are HW1C and are permuted to O1HW; groups = channels.
//! * `pw` is a channel-axis matmul, `(x.permute(0,2,3,1) @ k).permute(0,3,1,2)`.
//! * With `OPTS["pad_mode"] == "sym"` (the pinned default) every convolution pads one
//!   on both sides regardless of stride.
//! * `cnorm` is `zc_norm(..., dim=1)`: channel RMS with a learned `(1 + scale)` gain.
use crate::{
    data::{atomic_json, file_hash},
    depthwise_wgrad::{DwTapIndex, Geometry, dwconv_gather},
};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, activation, backend::Backend, module::conv2d, ops::ConvOptions},
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};
type B = Autodiff<NdArray<f32>>;
/// Reference epsilon for both `zc_norm` and `rms_unit`.
pub const EPS: f64 = 1e-6;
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
    input_shape: [usize; 4],
    input: Vec<f32>,
    stages: Vec<Stage>,
    output_shape: [usize; 4],
    output: Vec<f32>,
    target: Vec<f32>,
    loss: f64,
    parameter_shapes: ParameterShapes,
    input_gradient: Vec<f32>,
    gradients: std::collections::HashMap<String, Vec<f32>>,
    masks: std::collections::HashMap<String, Vec<f32>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stage {
    name: String,
    shape: [usize; 4],
    /// Present in the fixture; the per-stage values are only recorded for the last stage,
    /// which is also the top-level `output` field.
    #[allow(dead_code)]
    values: Vec<f32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ParameterShapes {
    #[serde(rename = "stem/w0")]
    w0: [usize; 4],
    #[serde(rename = "stem/dw_1")]
    dw_1: [usize; 4],
    #[serde(rename = "stem/dw_2")]
    dw_2: [usize; 4],
    #[serde(rename = "stem/dw_3")]
    dw_3: [usize; 4],
    #[serde(rename = "stem/dw_4")]
    dw_4: [usize; 4],
    #[serde(rename = "stem/pw_1/kernel")]
    pw_1: [usize; 2],
    #[serde(rename = "stem/pw_2/kernel")]
    pw_2: [usize; 2],
    #[serde(rename = "stem/pw_3/kernel")]
    pw_3: [usize; 2],
    #[serde(rename = "stem/pw_4/kernel")]
    pw_4: [usize; 2],
    #[serde(rename = "stem/norm_0/scale")]
    norm_0: [usize; 1],
    #[serde(rename = "stem/norm_1/scale")]
    norm_1: [usize; 1],
    #[serde(rename = "stem/norm_2/scale")]
    norm_2: [usize; 1],
    #[serde(rename = "stem/norm_3/scale")]
    norm_3: [usize; 1],
    #[serde(rename = "stem/norm_4/scale")]
    norm_4: [usize; 1],
}
/// All fourteen stem tensors, loaded from the public checkpoint.
#[derive(Debug)]
pub struct StemParams<C: Backend> {
    /// Stride-2 convolution weights, HWIO in the checkpoint and permuted to OIHW before use.
    pub w0: Tensor<C, 4>,
    /// Depthwise weights for the four stages, HW1C in the checkpoint and permuted to O1HW
    /// with groups set to channels.
    pub dw: [Tensor<C, 4>; 4],
    /// Pointwise kernels for the four stages.
    pub pw: [Tensor<C, 2>; 4],
    /// Channel scales: one for the input, then one per stage.
    pub norm: [Tensor<C, 1>; 5],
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
/// Channel RMS normalization with the reference's learned `(1 + scale)` gain.
///
/// `x * rsqrt(mean(x^2, dim) + 1e-6) * (1 + scale)`, exactly `Mirage.zc_norm`.
pub fn zc_norm<C: Backend, const D: usize>(
    x: Tensor<C, D>,
    scale: Tensor<C, 1>,
    dim: usize,
) -> Tensor<C, D> {
    let channels = scale.dims()[0];
    let mut gain = [1usize; D];
    gain[dim] = channels;
    let inverse = (x.clone().powf_scalar(2.0).mean_dim(dim) + EPS)
        .sqrt()
        .recip();
    x * inverse * (scale.reshape(gain) + 1.0)
}
/// Channel-axis normalization, `zc_norm(..., dim=1)`.
pub fn cnorm<C: Backend>(x: Tensor<C, 4>, scale: Tensor<C, 1>) -> Tensor<C, 4> {
    zc_norm(x, scale, 1)
}
/// `rms_unit`: `zc_norm` without the learned gain, along the last axis.
pub fn rms_unit<C: Backend, const D: usize>(x: Tensor<C, D>) -> Tensor<C, D> {
    let inverse = (x.clone().powf_scalar(2.0).mean_dim(D - 1) + EPS)
        .sqrt()
        .recip();
    x * inverse
}
/// `Mirage.valid_mask`, generalised to the actual feature extent.
///
/// The reference writes `n = CANVAS // stride` and marks the top-left
/// `ceil(h/stride) x ceil(w/stride)` block of an `n x n` tensor. This port takes the
/// produced feature extent explicitly, so the same rule works on a smaller canvas.
pub fn valid_mask<C: Backend>(
    rows: usize,
    cols: usize,
    height: usize,
    width: usize,
    device: &C::Device,
) -> Tensor<C, 4> {
    let valid_rows = height.div_ceil(rows);
    let valid_cols = width.div_ceil(cols);
    let mut data = vec![0.0f32; rows * cols];
    for r in 0..valid_rows.min(rows) {
        for c in 0..valid_cols.min(cols) {
            data[r * cols + c] = 1.0;
        }
    }
    Tensor::<C, 2>::from_data(TensorData::new(data, [rows, cols]), device)
        .reshape([1, 1, rows, cols])
}
/// The reference's symmetric pad: one on both sides of both spatial axes.
fn symmetric_pad<C: Backend>(x: Tensor<C, 4>) -> Tensor<C, 4> {
    x.pad((1, 1, 1, 1), burn::tensor::ops::PadMode::Constant(0.0))
}
/// `conv3`: HWIO weights, symmetric pad, explicit stride.
pub fn conv3<C: Backend>(x: Tensor<C, 4>, hwio: Tensor<C, 4>, stride: usize) -> Tensor<C, 4> {
    conv2d(
        symmetric_pad(x),
        hwio.permute([3, 2, 0, 1]),
        None,
        ConvOptions::new([stride, stride], [0, 0], [1, 1], 1),
    )
}
/// `dwconv`: HW1C weights, depthwise (`groups = channels`), symmetric pad.
pub fn dwconv<C: Backend>(x: Tensor<C, 4>, hw1c: Tensor<C, 4>, stride: usize) -> Tensor<C, 4> {
    let channels = x.dims()[1];
    let (kernel_h, kernel_w) = (hw1c.dims()[0], hw1c.dims()[1]);
    let padded = if (kernel_h, kernel_w) == (3, 3) {
        symmetric_pad(x)
    } else {
        let pad_h = kernel_h / 2;
        let pad_w = kernel_w / 2;
        x.pad(
            (pad_w, pad_w, pad_h, pad_h),
            burn::tensor::ops::PadMode::Constant(0.0),
        )
    };
    conv2d(
        padded,
        hw1c.permute([3, 2, 0, 1]),
        None,
        ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
    )
}
/// `dwconv` with the reference's bias folded into the convolution's own bias argument.
///
/// `dwconv(x, w, s) + b` and `dwconv_bias(x, w, b, s)` compute the same quantity, but
/// the gradient reaches the bias by a different path: the first through a broadcast
/// add, whose backward is a `sum_dim` reduce over the broadcast axes, the second
/// through `conv2d_bias_backward`. On the Arc B580 (burn-wgpu 0.20.1) the first form
/// returns a wrong bias gradient at every feature map of 2x2 or larger; see
/// the recorded GPU numerical findings.
pub fn dwconv_bias<C: Backend>(
    x: Tensor<C, 4>,
    hw1c: Tensor<C, 4>,
    bias: Tensor<C, 1>,
    stride: usize,
) -> Tensor<C, 4> {
    let channels = x.dims()[1];
    let (kernel_h, kernel_w) = (hw1c.dims()[0], hw1c.dims()[1]);
    let padded = if (kernel_h, kernel_w) == (3, 3) {
        symmetric_pad(x)
    } else {
        let pad_h = kernel_h / 2;
        let pad_w = kernel_w / 2;
        x.pad(
            (pad_w, pad_w, pad_h, pad_h),
            burn::tensor::ops::PadMode::Constant(0.0),
        )
    };
    conv2d(
        padded,
        hw1c.permute([3, 2, 0, 1]),
        Some(bias),
        ConvOptions::new([stride, stride], [0, 0], [1, 1], channels),
    )
}
// ---------------------------------------------------------------------------
// The depthwise implementation selector
// ---------------------------------------------------------------------------
//
// Modelled on `hconvglu_fused::{HconvKernel, HconvSelector}` — the precedent in this tree — with
// two deliberate differences, both of which are consequences of the operator and not of taste:
//
// 1. **The tap index depends on the spatial extent**, so it cannot be built in `Encoder::
//    from_checkpoint` (which does not know the canvas). It is built on the first call that asks
//    for a given `Geometry` and then reused for the model's whole lifetime, which is the hoist —
//    one construction per geometry per device per canvas, then zero. `DwconvSelector::builds`
//    makes that countable, and the depthwise step example records it.
// 2. **`Default` is `Control`, not the optimised arm.** `HconvKernel::Fused` is the type-level
//    default because its forward is bit-identical to the control, so defaulting to it costs
//    nothing. This arm's forward is *not* bit-identical (9.5e-07 relative on CPU, 7.15e-07 on the
//    B580 — the depthwise gradient findings §8), so the type-level default stays the
//    reference and only `recommended`/`resolve` may select the gather arm.

/// Environment variable that overrides the depthwise-convolution kernel a call site executes.
///
/// Read only where a caller asks for it ([`DwconvKernel::from_env`] / [`DwconvKernel::resolve`]).
/// It exists for the same reason `PARAMEND_HCONV_KERNEL` does: so four arms of one prebuilt binary
/// — control, HConvGLU-only, depthwise-only, both — can be measured in one session against the
/// same weights, which is the only A/B that is not confounded by GPU state.
pub const DWCONV_KERNEL_ENV: &str = "PARAMEND_DWCONV_KERNEL";

/// Which depthwise-convolution implementation a call site executes.
///
/// Both arms are permanently reachable. [`DwconvKernel::Control`] runs [`dwconv`]/[`dwconv_bias`]
/// verbatim — `symmetric_pad` + `conv2d(groups = channels)` — and is the correctness reference;
/// [`DwconvKernel::Gather`] runs [`crate::depthwise_wgrad::dwconv_gather`], the same arithmetic as
/// `pad → gather → broadcast-multiply → reduce`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DwconvKernel {
    /// The untouched reference: `conv2d(.., groups = channels)`.
    #[default]
    Control,
    /// `pad → gather → mul → sum_dim`, whose backward needs no per-channel-group loop.
    Gather,
}

impl DwconvKernel {
    /// Parse `"control"`, `"gather"` or `"auto"`; anything else is an error, never a silent
    /// default — a typo that quietly ran the other arm would invalidate any benchmark written from
    /// it.
    pub fn parse(value: &str) -> Result<Option<Self>> {
        match value {
            "control" => Ok(Some(Self::Control)),
            "gather" => Ok(Some(Self::Gather)),
            "auto" => Ok(None),
            other => anyhow::bail!(
                "unknown depthwise kernel {other:?}; expected \"control\", \"gather\" or \"auto\""
            ),
        }
    }

    /// The arm's name, as written in a benchmark artifact.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Gather => "gather",
        }
    }

    /// [`DWCONV_KERNEL_ENV`] if set and not `"auto"`, otherwise `None`.
    pub fn from_env() -> Result<Option<Self>> {
        match std::env::var(DWCONV_KERNEL_ENV) {
            Ok(value) => Self::parse(value.trim()),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(error) => anyhow::bail!("{DWCONV_KERNEL_ENV}: {error}"),
        }
    }

    /// The kernel this module recommends for a backend, from a **measurement**.
    ///
    /// The gather arm exists to remove *kernel dispatches*. On the B580 the depthwise family is
    /// 25 057 `DirectConv2dKernel` launches and 100 225 launches in total per step — 26.6 % of the
    /// step and 89.2 % of what remains after HConvGLU fusion — and the operator measurement is
    /// 101 056 → 768 launches (131.6×) and 1 860.5 → 15.7 ms of backward wall (118.2×)
    /// (the depthwise gradient findings §9). So a `cubecl`-backed device gets `Gather`.
    ///
    /// operator matrix already showed the shape of the trade: the forward gathers 9× the output
    /// elements where the control's `DirectConv2dKernel` streams them. Measured end to end by
    /// the depthwise step example on the whole encoder (both arms, interleaved, same
    /// checkpoint, medians, 5 measured steps after 1 warm-up), the verdict at **canvas 512 — the
    /// production canvas — is `control / gather` between 0.708 and 0.771 across two independent
    /// runs**, i.e. the gather arm is **1.30–1.41× slower** on `NdArray`. At canvas 64 the two are
    /// a tie (1.003 / 1.021), inside the harness's own spread. So a CPU backend gets `Control`, and
    /// that is a measurement rather than a preference. Evidence:
    /// the depthwise integration record → `cpu_step`; narrative in
    /// the depthwise integration findings §8. Returning the other arm would put a measured
    /// regression into the library's own default.
    ///
    /// A backend name this cannot classify gets `Gather`, the default target.
    pub fn recommended_for_name(backend_name: &str) -> Self {
        if backend_name.contains("ndarray") || backend_name.contains("cpu") {
            DWCONV_CPU_DEFAULT
        } else {
            Self::Gather
        }
    }

    /// [`DwconvKernel::recommended_for_name`] for a concrete backend's device.
    pub fn recommended<C: Backend>(device: &C::Device) -> Self {
        Self::recommended_for_name(&C::name(device))
    }

    /// [`DWCONV_KERNEL_ENV`] if set, otherwise [`DwconvKernel::recommended`] for `device`.
    pub fn resolve<C: Backend>(device: &C::Device) -> Result<Self> {
        Ok(Self::from_env()?.unwrap_or_else(|| Self::recommended::<C>(device)))
    }
}

/// The CPU recommendation, as its own constant so the measured number and the default cannot
/// drift apart: the depthwise step example asserts that
/// `recommended_for_name("autodiff<ndarray>")` equals the arm the whole-encoder CPU measurement
/// selected, and fails if it does not.
///
/// `Control` because on `NdArray` the gather form is a measured **1.30–1.41× slower** at canvas
/// 512 (`control / gather` 0.708 and 0.771 in two independent runs, 5 measured steps after 1
/// warm-up, both arms interleaved on the same checkpoint) and a tie at canvas 64. The numbers are
/// in the depthwise integration record under `cpu_step`. This is the same verdict shape as
/// `HconvKernel::recommended` returning `Control` on CPU, where the fused form is 1.68–2.40× slower:
/// a reformulation that removes dispatches has nothing to remove on a backend that has none.
pub const DWCONV_CPU_DEFAULT: DwconvKernel = DwconvKernel::Control;

/// One cached `(geometry, tap index)` pair, as stored by [`DwconvSelector`].
type Hoisted<C> = (Geometry, Arc<DwTapIndex<C>>);

/// A kernel choice plus the tap indices hoisted for it.
///
/// # Why the index is cached, and what its lifetime is
///
/// `DwTapIndex` depends on `(channels, batch, side, kernel, stride, pad)` — six numbers, of which
/// `side` is the canvas divided by the stride accumulated so far. The canvas is **not** known when
/// an [`crate::encoder::Encoder`] is built (`from_checkpoint` takes a path and a device), so unlike
/// `HconvSelector` this index cannot be built eagerly in the constructor. It is therefore built on
/// the first call for each geometry and cached here, keyed by the geometry itself: one
/// construction per geometry per device for the model's whole lifetime, zero on every later step.
///
/// The alternative — transmitting the canvas into the constructor, or storing an `Option<Geometry>`
/// on `StemParams`/`BodyParams` and rebuilding per call — was rejected: the former breaks every
/// existing caller, and the latter silently restores per-call index construction, which at canvas
/// 512 costs a 4.7 M-element index build per stem stage per step.
///
/// [`DwconvSelector::builds`] counts constructions so the hoist is a *measurement* rather than a
/// claim; the depthwise step example records `first_forward` and `second_forward`.
///
/// It is deliberately not a global static cache, for the reason `hconvglu_fused.rs:298` gives: a
/// process can hold two models on two devices or at two channel counts, and a global would hand
/// one of them the wrong index. The selector travels with the model that owns it.
#[derive(Debug)]
pub struct DwconvSelector<C: Backend> {
    kernel: DwconvKernel,
    /// Tap displacement applied when building an index. `0` everywhere except the negative control.
    tap_shift: i64,
    /// One entry per distinct geometry, in first-use order. At most five in this model (four stem
    /// stages plus the body's single stride-1 geometry) per canvas, so a linear scan is free.
    indices: Mutex<Vec<Hoisted<C>>>,
    builds: AtomicUsize,
}

impl<C: Backend> DwconvSelector<C> {
    /// The untouched control path. Allocates no index.
    pub fn control() -> Self {
        Self::new(DwconvKernel::Control)
    }

    /// The gather path with no index built yet.
    pub fn gather() -> Self {
        Self::new(DwconvKernel::Gather)
    }

    /// The selected kernel with no index built yet.
    pub fn new(kernel: DwconvKernel) -> Self {
        Self {
            kernel,
            tap_shift: 0,
            indices: Mutex::new(Vec::new()),
            builds: AtomicUsize::new(0),
        }
    }

    /// The selected kernel, resolved from [`DWCONV_KERNEL_ENV`] and then the backend recommendation.
    pub fn resolve(device: &C::Device) -> Result<Self> {
        Ok(Self::new(DwconvKernel::resolve::<C>(device)?))
    }

    /// **Negative control only.** The gather path with every tap index displaced by `shift` flat
    /// positions inside the padded plane — the smallest real indexing bug this integration can
    /// have. `shift == 0` is identical to [`DwconvSelector::gather`].
    ///
    /// It lives here, rather than as a private copy inside a harness, so the control mutates the
    /// shipped construction ([`DwTapIndex::new_with_tap_shift`]) and cannot drift from it.
    #[doc(hidden)]
    pub fn gather_shifted(shift: i64) -> Self {
        Self {
            kernel: DwconvKernel::Gather,
            tap_shift: shift,
            indices: Mutex::new(Vec::new()),
            builds: AtomicUsize::new(0),
        }
    }

    /// Which kernel this selector runs.
    pub fn kernel(&self) -> DwconvKernel {
        self.kernel
    }

    /// How many index constructions this selector has performed. `0` on the control arm and after
    /// the first step at a given canvas; equal to the number of distinct geometries otherwise.
    pub fn builds(&self) -> usize {
        self.builds.load(Ordering::Relaxed)
    }

    /// The geometries whose index is currently hoisted, in first-use order.
    pub fn hoisted(&self) -> Result<Vec<Geometry>> {
        Ok(self
            .cache()?
            .iter()
            .map(|(geometry, _)| *geometry)
            .collect())
    }

    /// The hoisted index for `geometry`, building and caching it on first use.
    ///
    /// The control arm errors: it has no index, and a caller that reaches this on the control arm
    /// has dispatched on the wrong arm.
    pub fn index(&self, geometry: Geometry, device: &C::Device) -> Result<Arc<DwTapIndex<C>>> {
        ensure!(
            self.kernel == DwconvKernel::Gather,
            "the depthwise control arm has no tap index; this caller reached `DwconvSelector::index` \
             with kernel={}",
            self.kernel.as_str()
        );
        let mut cache = self.cache()?;
        if let Some((_, index)) = cache.iter().find(|(cached, _)| *cached == geometry) {
            return Ok(Arc::clone(index));
        }
        let index = Arc::new(DwTapIndex::new_with_tap_shift(
            geometry,
            self.tap_shift,
            device,
        )?);
        cache.push((geometry, Arc::clone(&index)));
        self.builds.fetch_add(1, Ordering::Relaxed);
        Ok(index)
    }

    fn cache(&self) -> Result<std::sync::MutexGuard<'_, Vec<Hoisted<C>>>> {
        self.indices
            .lock()
            .map_err(|_| anyhow::anyhow!("depthwise index cache was poisoned by a panic"))
    }
}

/// The [`Geometry`] of a depthwise convolution on `x` with `HW1C` weights at `stride`.
///
/// Derived from the tensors, never from separately-passed scalars: two sources for the same
/// constant is how a "pad offset skipped" inconsistency reaches a harness as a passing case. The
/// pad is `kernel / 2`, which is what [`dwconv`]/[`dwconv_bias`] apply on both branches — the 3×3
/// special case (`symmetric_pad`) is the same pad as `3 / 2`, so the branches agree by value and
/// the gather arm cannot disagree with either.
fn depthwise_geometry<C: Backend>(
    x: &Tensor<C, 4>,
    hw1c: &Tensor<C, 4>,
    stride: usize,
) -> Result<Geometry> {
    let [batch, channels, in_h, in_w] = x.dims();
    let [kernel_h, kernel_w, one, weight_channels] = hw1c.dims();
    ensure!(
        kernel_h == kernel_w,
        "the gather arm needs a square kernel; got {kernel_h}x{kernel_w}"
    );
    ensure!(
        one == 1,
        "depthwise weights must be HW1C (got a middle extent of {one})"
    );
    ensure!(
        weight_channels == channels,
        "depthwise weight has {weight_channels} channels but the input has {channels}"
    );
    ensure!(
        in_h == in_w,
        "the tap index is built for square inputs; got {in_h}x{in_w}"
    );
    ensure!(stride >= 1, "depthwise convolution needs a positive stride");
    Ok(Geometry {
        channels,
        batch,
        side: in_h,
        kernel: kernel_h,
        stride,
        pad: kernel_h / 2,
    })
}

/// [`dwconv`] on whichever arm `selector` names.
///
/// Both arms are written here, side by side, so the control stays visible at the call site: the
/// `Gather` arm is [`dwconv_gather`] with the hoisted index, and the `Control` arm is literally
/// [`dwconv`] with the caller's arguments. The control path is therefore not a re-implementation
/// and cannot drift from it.
pub fn dwconv_selected<C: Backend>(
    x: Tensor<C, 4>,
    hw1c: Tensor<C, 4>,
    stride: usize,
    selector: &DwconvSelector<C>,
) -> Result<Tensor<C, 4>> {
    match selector.kernel() {
        DwconvKernel::Control => Ok(dwconv(x, hw1c, stride)),
        DwconvKernel::Gather => {
            let geometry = depthwise_geometry(&x, &hw1c, stride)?;
            let device = x.device();
            let index = selector.index(geometry, &device)?;
            dwconv_gather(x, hw1c, None, index.as_ref())
        }
    }
}

/// [`dwconv_bias`] on whichever arm `selector` names.
///
/// The bias keeps the routing the recorded GPU numerical findings requires: the control arm passes
/// it to `conv2d`'s own bias argument, and the gather arm passes it to `dwconv_gather`, which adds
/// it through a **materialised** broadcast (`out.mul_scalar(1.0) + bias.reshape(..)`) rather than
/// same place; the bias gradient is asserted against the control rather than assumed, because this
pub fn dwconv_bias_selected<C: Backend>(
    x: Tensor<C, 4>,
    hw1c: Tensor<C, 4>,
    bias: Tensor<C, 1>,
    stride: usize,
    selector: &DwconvSelector<C>,
) -> Result<Tensor<C, 4>> {
    match selector.kernel() {
        DwconvKernel::Control => Ok(dwconv_bias(x, hw1c, bias, stride)),
        DwconvKernel::Gather => {
            let geometry = depthwise_geometry(&x, &hw1c, stride)?;
            let device = x.device();
            let index = selector.index(geometry, &device)?;
            dwconv_gather(x, hw1c, Some(bias), index.as_ref())
        }
    }
}

/// `pw`: pointwise mixing along the channel axis, `(x.permute(0,2,3,1) @ k)`.
///
/// The reference applies the same `[C, out]` matrix at every spatial position of every
/// batch item, so this is a `[B*H*W, C] @ [C, out]` product.
pub fn pw<C: Backend>(x: Tensor<C, 4>, kernel: Tensor<C, 2>) -> Result<Tensor<C, 4>> {
    let [batch, channels, height, width] = x.dims();
    let [kernel_in, output] = kernel.dims();
    ensure!(
        channels == kernel_in,
        "pointwise kernel expects {kernel_in} channels, got {channels}"
    );
    let rows = batch * height * width;
    let mixed = x.permute([0, 2, 3, 1]).reshape([rows, channels]);
    let projected = mixed.matmul(kernel);
    Ok(projected
        .reshape([batch, height, width, output])
        .permute([0, 3, 1, 2]))
}
/// The five masked stem stage outputs, PRE-silu, in stride order `[2, 4, 8, 16, 32]`.
///
/// `feats[0..5]` are exactly the reference's `feats[2^(j+1)]` (`Mirage.encode:565`): each is
/// the stage output *before* the `silu` that the encoder applies when it uses the skip. The
/// caller applies `silu` where the reference does, which keeps one arithmetic path for every
/// consumer: [`stem`] is exactly `stem_stages(..)?`'s last element, and the dense-neck skips
/// are `silu(feats[3])` (S16) and `silu(feats[2])` (S8).
///
/// `masks[j]` must be the `ms[2^(j+1)]` mask of the same extent as the stage it masks.
///
/// caller compiles unchanged, and it resolves the depthwise kernel from [`DWCONV_KERNEL_ENV`] /
/// [`DwconvKernel::recommended`] **for this call**, which on the gather arm costs one index
/// construction per geometry per call. The encoder does not use it: [`crate::encoder::Encoder`]
/// hoists one [`DwconvSelector`] per model and calls `stem_stages_with_selector`.
pub fn stem_stages<C: Backend>(
    x: Tensor<C, 4>,
    params: &StemParams<C>,
    masks: &[Tensor<C, 4>; 5],
) -> Result<[Tensor<C, 4>; 5]> {
    let selector = DwconvSelector::<C>::resolve(&x.device())?;
    stem_stages_with_selector(x, params, masks, &selector)
}

/// [`stem_stages`] with an **explicitly supplied** depthwise selector.
///
/// `DwconvKernel::Control` runs [`dwconv`] verbatim at the one depthwise call site, so the
/// reference path remains reachable and bit-identical here. `conv3` is **not** depthwise
/// (`groups = 1`), so it is not on the selector at all and must not be converted.
pub fn stem_stages_with_selector<C: Backend>(
    x: Tensor<C, 4>,
    params: &StemParams<C>,
    masks: &[Tensor<C, 4>; 5],
    selector: &DwconvSelector<C>,
) -> Result<[Tensor<C, 4>; 5]> {
    stem_stages_observed(x, params, masks, selector, |_, _, _, y| Ok(y))
}

/// Original stem with a fallible observation point at each convolution output.
///
/// The callback receives the stage (`0` for the input convolution, `1..=4`
/// for depthwise stages), operation name, input and output. Return the output
/// unchanged for observation. A detached replacement is a diagnostic backward
/// cut, not the full original gradient. Callback errors propagate to the caller.
/// A callback that changes the convolution output shape returns an error.
/// The ordinary selector path uses this same implementation with an identity
/// callback, so observation does not maintain a second stem graph.
pub fn stem_stages_observed<C: Backend>(
    x: Tensor<C, 4>,
    params: &StemParams<C>,
    masks: &[Tensor<C, 4>; 5],
    selector: &DwconvSelector<C>,
    mut observe: impl FnMut(usize, &str, Tensor<C, 4>, Tensor<C, 4>) -> Result<Tensor<C, 4>>,
) -> Result<[Tensor<C, 4>; 5]> {
    stem_stages_observed_policy(x, params, masks, selector, false, |j, op, x, y| {
        if op == "conv3" || op == "depthwise" {
            observe(j, op, x, y)
        } else {
            Ok(y)
        }
    })
}

/// Original stem with observations after SiLU, convolution, pointwise and norm.
///
/// `stable_silu` selects `x * sigmoid_stable(x)` without changing the activation
/// mathematically. False retains the canonical backend SiLU. The callback must
/// preserve each output shape; its errors propagate. A detached replacement is
/// a diagnostic cut. It is not full original backward computation.
pub fn stem_stages_observed_policy<C: Backend>(
    x: Tensor<C, 4>,
    params: &StemParams<C>,
    masks: &[Tensor<C, 4>; 5],
    selector: &DwconvSelector<C>,
    stable_silu: bool,
    mut observe: impl FnMut(usize, &str, Tensor<C, 4>, Tensor<C, 4>) -> Result<Tensor<C, 4>>,
) -> Result<[Tensor<C, 4>; 5]> {
    let mut checked = |j, op, input, output: Tensor<C, 4>| -> Result<Tensor<C, 4>> {
        let shape = output.dims();
        let result = observe(j, op, input, output)?;
        ensure!(result.dims() == shape, "stem observer changed {op} shape");
        Ok(result)
    };
    // One stage, exactly `reference.py:573-574`: `ms[s] * cnorm(pw(dwconv(silu(f), dw_j,
    // stride 2), pw_j), norm_j)`. The four later stages are the same call on the previous
    // one, so there is no second arithmetic path to keep in sync.
    let convolution = conv3(x.clone(), params.w0.clone(), 2);
    let convolution_shape = convolution.dims();
    let convolution = checked(0, "conv3", x, convolution)?;
    ensure!(
        convolution.dims() == convolution_shape,
        "stem observer changed conv3 shape"
    );
    let norm = cnorm(convolution.clone(), params.norm[0].clone());
    let stride2 = checked(0, "normalization", convolution, norm)? * masks[0].clone();
    let mut stage = |f: Tensor<C, 4>, j: usize| -> Result<Tensor<C, 4>> {
        let x = if stable_silu {
            f.clone() * crate::hconvglu::sigmoid_stable(f.clone())
        } else {
            activation::silu(f.clone())
        };
        let x = checked(j + 1, "silu", f, x)?;
        let y = dwconv_selected(x.clone(), params.dw[j].clone(), 2, selector)?;
        let output_shape = y.dims();
        let y = checked(j + 1, "depthwise", x, y)?;
        ensure!(
            y.dims() == output_shape,
            "stem observer changed depthwise shape"
        );
        let pointwise = pw(y.clone(), params.pw[j].clone())?;
        let pointwise = checked(j + 1, "pointwise", y, pointwise)?;
        let norm = cnorm(pointwise.clone(), params.norm[j + 1].clone());
        Ok(checked(j + 1, "normalization", pointwise, norm)? * masks[j + 1].clone())
    };
    let stride4 = stage(stride2.clone(), 0)?;
    let stride8 = stage(stride4.clone(), 1)?;
    let stride16 = stage(stride8.clone(), 2)?;
    let stride32 = stage(stride16.clone(), 3)?;
    Ok([stride2, stride4, stride8, stride16, stride32])
}
/// Complete stem forward: the stride-32 stage output (`feats[32]`, PRE-silu).
///
/// Signature and observable output are unchanged; the arithmetic is [`stem_stages`]'s, so
/// there is exactly one implementation of the stem in the workspace.
pub fn stem<C: Backend>(
    x: Tensor<C, 4>,
    params: &StemParams<C>,
    masks: &[Tensor<C, 4>; 5],
) -> Result<Tensor<C, 4>> {
    let [_, _, _, _, top] = stem_stages(x, params, masks)?;
    Ok(top)
}
/// Verify the complete stem against the pinned-reference fixture.
pub fn verify(
    fixture_path: &Path,
    checkpoint_path: &Path,
    output_path: &Path,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    let f: Fixture = serde_json::from_slice(&fs::read(fixture_path)?)?;
    ensure!(f.schema_version == 1, "unsupported stem fixture version");
    ensure!(
        file_hash(checkpoint_path)? == f.model_sha256,
        "stem checkpoint hash mismatch"
    );
    ensure!(
        f.input
            .iter()
            .chain(&f.target)
            .chain(&f.output)
            .all(|v| v.is_finite())
            && f.loss.is_finite(),
        "nonfinite stem fixture"
    );
    let bytes = fs::read(checkpoint_path)?;
    let archive = SafeTensors::deserialize(&bytes)?;
    let device = Default::default();
    B::seed(&device, 0);
    let mut names: Vec<String> = vec!["stem/w0".to_owned()];
    names.extend((1..=4).map(|j| format!("stem/dw_{j}")));
    names.extend((1..=4).map(|j| format!("stem/pw_{j}/kernel")));
    names.extend((0..=4).map(|j| format!("stem/norm_{j}/scale")));
    let mut loaded = Vec::new();
    for name in &names {
        let (shape, data) = weight(&archive, name)?;
        ensure!(
            data.iter().all(|v| v.is_finite()) && !data.is_empty(),
            "stem tensor {name} invalid"
        );
        loaded.push((name.clone(), shape, data));
    }
    let expected = &f.parameter_shapes;
    let shapes: Vec<[usize; 4]> = vec![
        expected.w0.for_rank::<4>(),
        expected.dw_1.for_rank::<4>(),
        expected.dw_2.for_rank::<4>(),
        expected.dw_3.for_rank::<4>(),
        expected.dw_4.for_rank::<4>(),
    ];
    for (index, (name, shape, _)) in loaded.iter().enumerate() {
        if index < 5 {
            ensure!(
                shape == &shapes[index],
                "{name} shape {shape:?} differs from the fixture"
            );
        } else if index < 9 {
            let want = [expected.pw_1, expected.pw_2, expected.pw_3, expected.pw_4][index - 5];
            ensure!(
                shape == &want.to_vec(),
                "{name} shape {shape:?} differs from the fixture"
            );
        } else {
            let want = [
                expected.norm_0,
                expected.norm_1,
                expected.norm_2,
                expected.norm_3,
                expected.norm_4,
            ][index - 9];
            ensure!(
                shape == &want.to_vec(),
                "{name} shape {shape:?} differs from the fixture"
            );
        }
    }
    let tensor4 = |data: &[f32], shape: [usize; 4]| {
        Tensor::<B, 4>::from_data(TensorData::new(data.to_vec(), shape), &device).require_grad()
    };
    let tensor2 = |data: &[f32], shape: [usize; 2]| {
        Tensor::<B, 2>::from_data(TensorData::new(data.to_vec(), shape), &device).require_grad()
    };
    let tensor1 = |data: &[f32], shape: [usize; 1]| {
        Tensor::<B, 1>::from_data(TensorData::new(data.to_vec(), shape), &device).require_grad()
    };
    let params = StemParams {
        w0: tensor4(&loaded[0].2, shapes[0]),
        dw: [
            tensor4(&loaded[1].2, shapes[1]),
            tensor4(&loaded[2].2, shapes[2]),
            tensor4(&loaded[3].2, shapes[3]),
            tensor4(&loaded[4].2, shapes[4]),
        ],
        pw: [
            tensor2(&loaded[5].2, expected.pw_1),
            tensor2(&loaded[6].2, expected.pw_2),
            tensor2(&loaded[7].2, expected.pw_3),
            tensor2(&loaded[8].2, expected.pw_4),
        ],
        norm: [
            tensor1(&loaded[9].2, expected.norm_0),
            tensor1(&loaded[10].2, expected.norm_1),
            tensor1(&loaded[11].2, expected.norm_2),
            tensor1(&loaded[12].2, expected.norm_3),
            tensor1(&loaded[13].2, expected.norm_4),
        ],
    };
    let masks = |stride: usize| -> Result<Tensor<B, 4>> {
        let key = stride.to_string();
        let stored = f
            .masks
            .get(&key)
            .with_context(|| format!("fixture mask {key} missing"))?;
        let rows = f.input_shape[2] / stride;
        let cols = f.input_shape[3] / stride;
        ensure!(
            stored.len() == rows * cols,
            "fixture mask {key} has {} values, expected {rows}x{cols}",
            stored.len()
        );
        Ok(Tensor::<B, 4>::from_data(
            TensorData::new(stored.clone(), [1, 1, rows, cols]),
            &device,
        ))
    };
    let mask_array = [masks(2)?, masks(4)?, masks(8)?, masks(16)?, masks(32)?];
    let x = Tensor::<B, 4>::from_data(TensorData::new(f.input.clone(), f.input_shape), &device)
        .require_grad();
    let y = stem(x.clone(), &params, &mask_array)?;
    ensure!(y.dims() == f.output_shape, "stem output shape mismatch");
    let forward = errors(&values(y.clone())?, &f.output)?;
    let target =
        Tensor::<B, 4>::from_data(TensorData::new(f.target.clone(), f.output_shape), &device);
    let loss = (y * target).mean();
    let scalar = loss.clone().into_scalar() as f64;
    let grads = loss.backward();
    let input_error = errors(
        &values(x.grad(&grads).context("missing stem input gradient")?)?,
        &f.input_gradient,
    )?;
    let mut gradient_errors = serde_json::Map::new();
    let mut worst: f64 = 0.0;
    let tensors: Vec<(&str, &Tensor<B, 4>)> = vec![
        ("stem/w0", &params.w0),
        ("stem/dw_1", &params.dw[0]),
        ("stem/dw_2", &params.dw[1]),
        ("stem/dw_3", &params.dw[2]),
        ("stem/dw_4", &params.dw[3]),
    ];
    for (name, tensor) in tensors {
        let actual = values(
            tensor
                .grad(&grads)
                .with_context(|| format!("missing {name}"))?,
        )?;
        let expected_values = f
            .gradients
            .get(name)
            .with_context(|| format!("fixture gradient {name} missing"))?;
        let e = errors(&actual, expected_values)?;
        worst = worst.max(e.max_absolute);
        gradient_errors.insert(name.to_string(), serde_json::to_value(&e)?);
    }
    for (index, tensor) in params.pw.iter().enumerate() {
        let name = format!("stem/pw_{}/kernel", index + 1);
        let actual = values(
            tensor
                .grad(&grads)
                .with_context(|| format!("missing {name}"))?,
        )?;
        let expected_values = f
            .gradients
            .get(&name)
            .with_context(|| format!("fixture gradient {name} missing"))?;
        let e = errors(&actual, expected_values)?;
        worst = worst.max(e.max_absolute);
        gradient_errors.insert(name, serde_json::to_value(&e)?);
    }
    for (index, tensor) in params.norm.iter().enumerate() {
        let name = format!("stem/norm_{index}/scale");
        let actual = values(
            tensor
                .grad(&grads)
                .with_context(|| format!("missing {name}"))?,
        )?;
        let expected_values = f
            .gradients
            .get(&name)
            .with_context(|| format!("fixture gradient {name} missing"))?;
        let e = errors(&actual, expected_values)?;
        worst = worst.max(e.max_absolute);
        gradient_errors.insert(name, serde_json::to_value(&e)?);
    }
    let tolerance = serde_json::json!({
        "forward_absolute": 3e-5, "input_gradient_absolute": 3e-5,
        "parameter_gradient_absolute": 2e-5, "loss_absolute": 1e-6});
    let passed = forward.max_absolute <= 3e-5
        && input_error.max_absolute <= 3e-5
        && worst <= 2e-5
        && (scalar - f.loss).abs() <= 1e-6;
    let report = serde_json::json!({
        "schema_version":1,
        "component":"Mirage stem: conv3 + 4 x (silu, dwconv, pw, cnorm)",
        "backend":"Burn0.20.1 NdArray Autodiff F32 CPU",
        "fixture_sha256":file_hash(fixture_path)?,
        "checkpoint_sha256":f.model_sha256,
        "reference_sha256":f.reference_sha256,
        "input_shape":f.input_shape,
        "output_shape":f.output_shape,
        "stage_shapes":f.stages.iter().map(|s| serde_json::json!({"name":s.name,"shape":s.shape})).collect::<Vec<_>>(),
        "forward_errors":forward,
        "input_gradient_errors":input_error,
        "gradient_errors":gradient_errors,
        "parameter_gradient_worst_absolute":worst,
        "rust_loss":scalar,
        "reference_loss":f.loss,
        "seconds":start.elapsed().as_secs_f64(),
        "tolerances":tolerance,
        "passed":passed,
        "limitation":"Stem only. No body block, no attention, no encoder, no training claim."
    });
    atomic_json(output_path, &report)?;
    ensure!(
        passed,
        "stem numerical parity failed; inspect {}",
        output_path.display()
    );
    Ok(report)
}
/// Small helper so a fixture may declare a shape at a different rank than it is used.
trait RankExt<const N: usize> {
    fn for_rank<const M: usize>(&self) -> [usize; M];
}
impl RankExt<4> for [usize; 4] {
    fn for_rank<const M: usize>(&self) -> [usize; M] {
        let mut out = [0usize; M];
        for (slot, value) in out.iter_mut().zip(self.iter()) {
            *slot = *value;
        }
        out
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    type Device = <B as Backend>::Device;
    #[test]
    fn valid_mask_marks_the_origin_corner() -> Result<()> {
        // A 4x4 feature map holding an 8x8 source marks ceil(8/4)=2 cells per axis.
        let device = Default::default();
        let mask = values(valid_mask::<B>(4, 4, 8, 8, &device))?;
        assert_eq!(mask.len(), 16);
        let expected = [
            1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(mask, expected);

        // A fully valid map is all ones, and a 512 canvas at stride 32 gives exactly one
        // valid cell, which is the reference's own behaviour at the top of the pyramid.
        let full = values(valid_mask::<B>(2, 2, 4, 4, &device))?;
        assert_eq!(full, vec![1.0; 4]);
        let top = values(valid_mask::<B>(1, 1, 512, 512, &device))?;
        assert_eq!(top, vec![1.0]);
        Ok(())
    }
    #[test]
    fn cnorm_is_scale_shifted_rms() -> Result<()> {
        let device = Default::default();
        let x =
            Tensor::<B, 4>::from_data(TensorData::new(vec![3.0f32, 4.0], [1, 2, 1, 1]), &device);
        let scale = Tensor::<B, 1>::from_data(TensorData::new(vec![0.0f32, 0.0], [2]), &device);
        let y = values(cnorm(x, scale))?;
        // mean of squares over both channels is (9+16)/2 = 12.5, so rms = sqrt(12.5+1e-6).
        let rms = (12.5f64 + 1e-6).sqrt() as f32;
        assert!((y[0] - 3.0 / rms).abs() < 1e-6);
        assert!((y[1] - 4.0 / rms).abs() < 1e-6);
        Ok(())
    }
    #[test]
    fn rms_unit_matches_zc_norm_without_gain() -> Result<()> {
        let device = Default::default();
        let x =
            Tensor::<B, 3>::from_data(TensorData::new(vec![1.0f32, 2.0, 2.0], [1, 1, 3]), &device);
        let y = values(rms_unit(x))?;
        let norm = (3.0f64 + 1e-6).sqrt() as f32;
        assert!((y[0] - 1.0 / norm).abs() < 1e-6);
        Ok(())
    }
    #[test]
    fn pw_is_channel_mixing_only() -> Result<()> {
        let device = Default::default();
        let x =
            Tensor::<B, 4>::from_data(TensorData::new(vec![1.0f32, 2.0], [1, 2, 1, 1]), &device);
        let k = Tensor::<B, 2>::from_data(
            TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0], [2, 2]),
            &device,
        );
        assert_eq!(values(pw(x, k)?)?, vec![1.0, 2.0]);
        Ok(())
    }
    /// A deterministic small-valued stream, so the test needs no checkpoint and no RNG crate.
    fn stream() -> impl FnMut() -> f32 {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1
        }
    }
    /// `stem()` must be bit-identical to the pre-refactor loop, which is reproduced here
    /// verbatim. `stem` is now `stem_stages(..)?[4]`, so this pins the claim that the single
    /// arithmetic path did not change the observable output by even one ULP.
    #[test]
    fn stem_matches_the_original_loop_bitwise() -> Result<()> {
        let device = Default::default();
        let mut next = stream();
        // Plain functions over one shared generator: no closure borrows it twice.
        fn draw(next: &mut impl FnMut() -> f32, n: usize) -> Vec<f32> {
            (0..n).map(|_| next()).collect()
        }
        fn t4<F: FnMut() -> f32>(next: &mut F, shape: [usize; 4], d: &Device) -> Tensor<B, 4> {
            let n = shape.iter().product::<usize>();
            Tensor::<B, 4>::from_data(TensorData::new(draw(next, n), shape), d)
        }
        fn t2<F: FnMut() -> f32>(next: &mut F, shape: [usize; 2], d: &Device) -> Tensor<B, 2> {
            let n = shape.iter().product::<usize>();
            Tensor::<B, 2>::from_data(TensorData::new(draw(next, n), shape), d)
        }
        fn t1<F: FnMut() -> f32>(next: &mut F, channels: usize, d: &Device) -> Tensor<B, 1> {
            Tensor::<B, 1>::from_data(TensorData::new(draw(next, channels), [channels]), d)
        }
        let params = StemParams {
            w0: t4(&mut next, [3, 3, 3, 32], &device),
            dw: [
                t4(&mut next, [3, 3, 1, 32], &device),
                t4(&mut next, [3, 3, 1, 64], &device),
                t4(&mut next, [3, 3, 1, 128], &device),
                t4(&mut next, [3, 3, 1, 256], &device),
            ],
            pw: [
                t2(&mut next, [32, 64], &device),
                t2(&mut next, [64, 128], &device),
                t2(&mut next, [128, 256], &device),
                t2(&mut next, [256, 512], &device),
            ],
            norm: [
                t1(&mut next, 32, &device),
                t1(&mut next, 64, &device),
                t1(&mut next, 128, &device),
                t1(&mut next, 256, &device),
                t1(&mut next, 512, &device),
            ],
        };
        let input: Vec<f32> = draw(&mut next, 3 * 32 * 32)
            .into_iter()
            .map(|v| v * 10.0)
            .collect();
        let x = Tensor::<B, 4>::from_data(TensorData::new(input, [1, 3, 32, 32]), &device);
        // A mask pattern with zeros, so the multiplication order is exercised too.
        let masks: [Tensor<B, 4>; 5] = std::array::from_fn(|i| {
            let side = 32 / 2usize.pow(i as u32 + 1);
            let mut m = vec![0.0f32; side * side];
            for r in 0..side.div_ceil(2) {
                for c in 0..side.div_ceil(2) {
                    m[r * side + c] = 1.0;
                }
            }
            Tensor::<B, 4>::from_data(TensorData::new(m, [1, 1, side, side]), &device)
        });

        // The original body, unchanged: this is the arithmetic `stem` performed before the
        // `stem_stages` refactor.
        let original = {
            let mut f = cnorm(
                conv3(x.clone(), params.w0.clone(), 2),
                params.norm[0].clone(),
            ) * masks[0].clone();
            for (mask, (dw, (projection, gain))) in masks[1..].iter().zip(
                params
                    .dw
                    .iter()
                    .zip(params.pw.iter().zip(params.norm[1..].iter())),
            ) {
                let y = dwconv(activation::silu(f), dw.clone(), 2);
                f = cnorm(pw(y, projection.clone())?, gain.clone()) * mask.clone();
            }
            f
        };

        let refactored = stem(x.clone(), &params, &masks)?;
        let stages = stem_stages(x.clone(), &params, &masks)?;
        let mut visits = Vec::new();
        let observed = stem_stages_observed(
            x.clone(),
            &params,
            &masks,
            &DwconvSelector::control(),
            |j, name, _, y| {
                visits.push((j, name.to_string()));
                Ok(y)
            },
        )?;
        assert_eq!(
            visits,
            vec![
                (0, "conv3".into()),
                (1, "depthwise".into()),
                (2, "depthwise".into()),
                (3, "depthwise".into()),
                (4, "depthwise".into())
            ]
        );
        for (a, b) in observed.iter().zip(&stages) {
            assert_eq!(values(a.clone())?, values(b.clone())?);
        }
        let shape_error = stem_stages_observed(
            x.clone(),
            &params,
            &masks,
            &DwconvSelector::control(),
            |_, _, _, y| {
                let n = y.dims().iter().product();
                Ok(y.reshape([1, 1, 1, n]))
            },
        )
        .err()
        .context("shape-changing observation must fail")?;
        assert!(shape_error.to_string().contains("changed conv3 shape"));
        assert!(
            stem_stages_observed(
                x,
                &params,
                &masks,
                &DwconvSelector::control(),
                |_, _, _, _| anyhow::bail!("deliberate observation failure"),
            )
            .is_err()
        );
        let a = values(original)?;
        let b = values(refactored.clone())?;
        let top = values(stages[4].clone())?;
        ensure!(
            a.len() == b.len() && a.len() == top.len(),
            "stem lengths differ"
        );
        let differing = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(differing, 0, "stem() moved after the stem_stages refactor");
        let top_differing = b
            .iter()
            .zip(&top)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(
            top_differing, 0,
            "stem() is not stem_stages(..)[4] bit for bit"
        );
        // The earlier stages are genuinely different values, i.e. this is a real five-stage
        // pyramid and not five copies of the same tensor.
        for (index, stage) in stages.iter().enumerate().take(4) {
            let stage_values = values(stage.clone())?;
            ensure!(
                stage_values.len() != top.len() || stage_values != top,
                "stage {index} equals the stride-32 stage"
            );
        }
        Ok(())
    }
}
