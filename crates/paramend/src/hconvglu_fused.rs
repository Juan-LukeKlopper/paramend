//! Fused HConvGLU: the same arithmetic as `crate::hconvglu`, computed so that a training step
//! emits a handful of kernel dispatches instead of ~195 per instance.
//!
//! # Why this file exists, and what it may not do
//!
//! the GPU profiling findings §9 measures the bottleneck: 97.3 % of GPU backward time is
//! host-side kernel dispatch, and `hconvglu_top`/`hconvglu_body` are the worst offenders at
//! 420.7× and 343.5× dispatch-to-device (§9.2). `crates/paramend/src/hconvglu.rs` is therefore
//! kept **untouched as the control**; this module is a candidate replacement whose forward output
//! and *every* gradient must match it within a declared float32 bound.
//!
//! # Where the ~195 dispatches come from
//!
//! The control's backward is dominated by one operator: `band`. `band` is
//! `pad → unfold → broadcast-mul → sum_dim`, and `unfold`'s autodiff backward
//! (`burn-autodiff-0.20.1/src/ops/tensor.rs:3360`) is a **Rust loop over every window**:
//!
//! ```text
//! for window_idx in 0..windows {                                        // == channels == 512
//!     let window_grad = B::float_slice(grad, &slices_out);              // one kernel
//!     grad_input = B::float_slice_assign(grad_input, ..., window_grad); // one kernel
//! }
//! ```
//!
//! so one `band` backward is ~2 × 512 = ~1 024 kernels; there are three `band`s per HConvGLU and
//! 28 HConvGLUs per step. That is the measured 111 061 backward launches.
//!
//! # The two candidate implementations here
//!
//! * [`GatherIndex`] + [`band_gather`] — a GPU-graph form that replaces `unfold` with `gather`,
//!   whose autodiff backward is a *single* `scatter_add`
//!   (`burn-autodiff-0.20.1/src/ops/tensor.rs:958`, no loop). It stays inside Burn's
//!   differentiable API, so it composes with the rest of the encoder with no integration seam.
//! * [`HconvHost`] — the same arithmetic in plain `Vec<f32>` loops. It **emits no kernels at
//!   all** for the operator, so the dispatch pathology cannot exist; what it costs instead is
//!   host CPU time and one device→host→device round trip per instance.
//!
//! Both are validated against the control by `tools/gpu-opt/src/bin/hconv_fused_parity.rs`, which
//! also carries the negative control (a deliberately wrong derivative that must be *rejected*).
//!
//! # What is *not* changed, deliberately
//!
//! The Walsh butterfly and the tanh-GELU are exonerated by §3.6 of the profiling report
//! (`walsh_transform` backward 0.7× its forward) and the dispatch says not to touch them.
//! [`hconvglu_fused`] therefore takes the Walsh transform as a **closure argument** so the caller
//! passes the control's own `crate::hconvglu::walsh_transform` and this module cannot drift from
//! it. The host form reproduces the butterfly's exact operation schedule
//! (see [`hadamard_forward`]) rather than using a dense matrix.
//!
//! # Module independence
//!
//! This file depends only on `burn` and `anyhow`, never on a sibling module of the crate it is
//! compiled into. That is deliberate: it is compiled **twice**, once through
//! `#[path]` from `tools/gpu-opt` (where it is measured and parity-tested) and, on integration,
//! once as `pub mod hconvglu_fused;` from `crates/paramend/src/lib.rs`. Both must build.
//!
//! # Why `dead_code` is allowed here
//!
//! The module deliberately ships **two** validated implementations plus the full host-side
//! pre/post-processing surface, because which parts are reachable depends on the integration
//! decision: the gather form is what `body.rs`/`encoder.rs` would call, the host form is only
//! worth calling at canvas ≤ 64, and the parity harness reaches every part. Registering the
//! module without adopting it yet therefore leaves most of this API unused, and
//! `cargo clippy -- -D warnings` (the gate in the frozen contract §9) would fail on
//! items that are intentionally public and intentionally tested. This suppresses that one lint
//! for this module only; it does not suppress `clippy::correctness` or anything else.
#![allow(dead_code)]

use anyhow::{Result, ensure};
use burn::tensor::{Int, Tensor, TensorData, backend::Backend};

/// The Walsh transform used by [`hconvglu_fused`], supplied by the caller.
///
/// For `WalshOrder::Sequency` pass the control's own `hconvglu::walsh_transform`; for
/// `WalshOrder::Natural` pass `Ok` over `hconvglu::hadamard_transform`.
pub type WalshFn<C, const D: usize> = fn(Tensor<C, D>) -> Result<Tensor<C, D>>;

// ---------------------------------------------------------------------------
// Candidate 1: GPU graph with `gather` instead of `unfold`
// ---------------------------------------------------------------------------

/// A `[channels, taps]` band index pattern, built once per shape and shared by all three mixes.
///
/// Index `[c, k] = c + k` addresses the **zero-padded** channel axis, so
/// `out[c] = Σ_k w[c, k] · padded[c + k]` holds for the control's symmetric pad of
/// `radius = (taps - 1) / 2` on each side.
#[derive(Debug, Clone)]
pub struct GatherIndex<B: Backend> {
    /// `[channels, taps]` gather indices into the padded channel axis.
    indices: Tensor<B, 2, Int>,
    /// Padding radius applied on each side of the channel axis.
    radius: usize,
    channels: usize,
    taps: usize,
}

impl<B: Backend> GatherIndex<B> {
    /// Build the index pattern for a `[channels, taps]` band kernel.
    pub fn new(channels: usize, taps: usize, device: &B::Device) -> Result<Self> {
        ensure!(taps % 2 == 1 && taps >= 1, "band kernel must have odd taps");
        ensure!(channels >= 1, "band kernel needs at least one channel");
        let radius = (taps - 1) / 2;
        let mut indices = Vec::with_capacity(channels * taps);
        for c in 0..channels {
            for k in 0..taps {
                indices.push((c + k) as i64);
            }
        }
        Ok(Self {
            indices: Tensor::<B, 2, Int>::from_data(
                TensorData::new(indices, [channels, taps]),
                device,
            ),
            radius,
            channels,
            taps,
        })
    }

    /// Build the same `[channels, taps]` pattern displaced by `shift` positions along the padded
    /// channel axis, clamped into the padded extent so the caller always gets a runnable tensor.
    ///
    /// `shift == 0` is identical to [`GatherIndex::new`]. **Any other value is a deliberately
    /// wrong window boundary**, and the only reason this exists is the negative control: the
    /// parity harness must demonstrate that a single off-by-one index shift is *rejected* by the
    /// same comparison the real candidates pass. It lives here, rather than in a private copy in
    /// the harness, so the control mutates the shipped construction and cannot drift from it.
    ///
    /// Clamping (rather than panicking on an out-of-range gather) is deliberate: the gate has to
    /// fail on the numbers, not on an index error.
    pub fn new_with_shift(
        channels: usize,
        taps: usize,
        shift: i64,
        device: &B::Device,
    ) -> Result<Self> {
        let mut index = Self::new(channels, taps, device)?;
        if shift != 0 {
            let last = (channels + taps - 2) as i64;
            let mut indices = Vec::with_capacity(channels * taps);
            for c in 0..channels {
                for k in 0..taps {
                    indices.push(((c + k) as i64 + shift).clamp(0, last));
                }
            }
            index.indices =
                Tensor::<B, 2, Int>::from_data(TensorData::new(indices, [channels, taps]), device);
        }
        Ok(index)
    }

    /// Number of output channels this pattern applies to.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Kernel width in taps.
    pub fn taps(&self) -> usize {
        self.taps
    }
}

// ---------------------------------------------------------------------------
// The integration selector: which HConvGLU a call site executes
// ---------------------------------------------------------------------------

/// Environment variable that overrides the HConvGLU kernel the encoder selects.
///
/// Read only where a caller asks for it (`HconvKernel::from_env`); the library default is
/// [`HconvKernel::Fused`] and does not depend on the environment. It exists so two arms of the
/// same binary, with the same weights and the same inputs, can be measured in one session
pub const KERNEL_ENV: &str = "PARAMEND_HCONV_KERNEL";

/// Which HConvGLU implementation a call site executes.
///
/// Both arms are permanently reachable: `hconvglu.rs` is never deleted or bypassed, because it is
/// the numerical control every claim in this module is measured against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HconvKernel {
    /// `pad → gather → mul → sum_dim` ([`hconvglu_fused`]), the dispatch-optimised path.
    ///
    /// Forward and all four parameter gradients are bit-identical to the control, the input
    /// gradient agrees to one f32 ulp, and the operator emits 369 launches instead of 8 045 at the
    /// production shape. See [`HconvKernel::recommended`] for where it is selected by default.
    #[default]
    Fused,
    /// The untouched reference in `crate::hconvglu`, reached through the caller's own
    /// `hconvglu` import. Kept selectable for correctness comparison and wherever the fused form
    /// is measured slower.
    Control,
    /// Control band kernels with bounded exponential original tanh-GELU.
    /// An explicit numerical intervention; historical defaults stay unchanged.
    StableControl,
    /// Stable GELU plus dtype-preserving sigmoid in original visual attention.
    /// Uses the control band kernels; no default policy is changed.
    StableActivations,
    /// Stable activations plus dtype-preserving stem and skip SiLU. Opt-in only.
    StableSilu,
}

impl HconvKernel {
    /// Parse `"fused"`, `"control"`, `"stable"`, `"stable-activations"` or `"auto"`.
    /// Unknown values fail instead of silently selecting a different numerical policy.
    ///
    /// `"auto"` means [`HconvKernel::recommended`], resolved once the device is known.
    pub fn parse(value: &str) -> Result<Option<Self>> {
        match value {
            "fused" => Ok(Some(Self::Fused)),
            "control" => Ok(Some(Self::Control)),
            "stable" => Ok(Some(Self::StableControl)),
            "stable-activations" => Ok(Some(Self::StableActivations)),
            "stable-silu" => Ok(Some(Self::StableSilu)),
            "auto" => Ok(None),
            other => anyhow::bail!(
                "unknown HConvGLU kernel {other:?}; expected fused, control, stable, stable-activations or auto"
            ),
        }
    }

    /// The selector's name, as written in a benchmark artifact.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fused => "fused",
            Self::Control => "control",
            Self::StableControl => "stable",
            Self::StableActivations => "stable-activations",
            Self::StableSilu => "stable-silu",
        }
    }

    /// The kernel this module recommends for a backend, from a **measurement**, not a preference.
    ///
    /// The fused form wins by removing kernel *dispatches*: at the production shape it emits 369
    /// per operator on `Wgpu`. It pays for that by materialising `rows × channels × taps` window
    /// elements where `unfold` returned a zero-copy view, which is why its *forward* regresses
    /// ~3.9× on that backend — a net win only because the backward win is ~31×.
    ///
    /// On `NdArray` there are no dispatches to remove, so only the materialisation is left and the
    /// trade becomes a pure loss. Measured by the HConvGLU step example at canvas 64,
    /// whole encoder step, both arms from the same checkpoint, interleaved, median of 5:
    /// **control 10.03 s, fused 16.87 s — 1.68× slower.** Returning `Fused` there would put a
    /// measured regression into the library's own default, so a CPU backend gets `Control`.
    ///
    /// The test is on the backend's own name, which every `Backend` provides
    /// (`Backend::name`): `Autodiff<NdArray<_>>` reports `"autodiff<ndarray>"`, a `cubecl`-backed
    /// device reports `"autodiff<cubecl<…>>"`. A backend this cannot classify gets `Fused` — the
    /// selected target. `PARAMEND_HCONV_KERNEL` overrides either way.
    pub fn recommended_for_name(backend_name: &str) -> Self {
        if backend_name.contains("ndarray") || backend_name.contains("cpu") {
            Self::Control
        } else {
            Self::Fused
        }
    }

    /// [`HconvKernel::recommended_for_name`] for a concrete backend's device.
    pub fn recommended<B: Backend>(device: &B::Device) -> Self {
        Self::recommended_for_name(&B::name(device))
    }

    /// [`KERNEL_ENV`] if set, otherwise [`HconvKernel::recommended`] for `device`.
    ///
    /// An unset variable and `"auto"` are the same thing. A malformed value is an error, because a
    /// typo that silently ran the other arm would invalidate any benchmark written from it.
    pub fn resolve<B: Backend>(device: &B::Device) -> Result<Self> {
        match std::env::var(KERNEL_ENV) {
            Ok(value) => {
                Ok(Self::parse(value.trim())?.unwrap_or_else(|| Self::recommended::<B>(device)))
            }
            Err(std::env::VarError::NotPresent) => Ok(Self::recommended::<B>(device)),
            Err(error) => anyhow::bail!("{KERNEL_ENV}: {error}"),
        }
    }
}

/// Run the selected HConvGLU arm: `fused` receives the hoisted index, `control` receives nothing.
///
/// The two arms are supplied by the **call site** rather than by this module, because the control
/// lives in [`crate::hconvglu`] and this file is deliberately free of sibling-module imports (it is
/// compiled twice, once through `#[path]` from `tools/gpu-opt`). Making the choice explicit at the
/// call site also means the control path can never be "forgotten" in a branch: both closures are
/// written where the operator is used, so a reader sees exactly what each arm computes.
pub fn select<B: Backend, const D: usize>(
    selector: &HconvSelector<B>,
    fused: impl FnOnce(&GatherIndex<B>) -> Result<Tensor<B, D>>,
    control: impl FnOnce() -> Result<Tensor<B, D>>,
) -> Result<Tensor<B, D>> {
    match selector.kernel {
        HconvKernel::Fused => fused(selector.gather_index()?),
        HconvKernel::Control
        | HconvKernel::StableControl
        | HconvKernel::StableActivations
        | HconvKernel::StableSilu => control(),
    }
}

/// A kernel choice plus the [`GatherIndex`] hoisted for it.
///
/// # Why the index is hoisted, and what its lifetime is
///
/// `GatherIndex` depends on exactly three things: the channel count, the tap count and the device
/// the index tensor lives on. It does **not** depend on
///
/// * the token/row count — [`band_gather`] expands the `[1, channels*taps]` pattern over however
///   many leading rows the input has, so one index serves every canvas, every attention token
///   count and every batch size;
/// * the batch size, for the same reason;
/// * the float element type — the pattern is an `i64` index tensor, not a float one.
///
/// So the correct lifetime is **one per model geometry per device**: build it once where the model
/// is built and share it across every step. Building it per call instead costs one dispatch per
/// HConvGLU instance (28 per step here) for a tensor that never changes.
///
/// It is deliberately *not* a global static cache: a process can hold two models on two devices
/// or at two channel counts, and a global would hand one of them the wrong index. The selector
/// travels with the model that owns it.
#[derive(Debug, Clone)]
pub struct HconvSelector<C: Backend> {
    kernel: HconvKernel,
    index: Option<GatherIndex<C>>,
}

impl<C: Backend> HconvSelector<C> {
    /// The untouched control path, with no index allocated.
    pub fn control() -> Self {
        Self {
            kernel: HconvKernel::Control,
            index: None,
        }
    }

    /// The fused path with the index for a `[channels, taps]` band kernel built now.
    pub fn fused(channels: usize, taps: usize, device: &C::Device) -> Result<Self> {
        Ok(Self {
            kernel: HconvKernel::Fused,
            index: Some(GatherIndex::new(channels, taps, device)?),
        })
    }

    /// The selected kernel with the index for `[channels, taps]` built now.
    ///
    /// [`HconvKernel::Control`] allocates nothing.
    pub fn new(
        kernel: HconvKernel,
        channels: usize,
        taps: usize,
        device: &C::Device,
    ) -> Result<Self> {
        match kernel {
            HconvKernel::Fused => Self::fused(channels, taps, device),
            HconvKernel::Control => Ok(Self::control()),
            HconvKernel::StableControl
            | HconvKernel::StableActivations
            | HconvKernel::StableSilu => Ok(Self {
                kernel,
                index: None,
            }),
        }
    }

    /// **Negative control only.** The fused path with the index shifted by `shift` positions, so
    /// the band window boundary is wrong in a way the parity harness must detect. `shift == 0` is
    /// harmless and identical to [`HconvSelector::fused`].
    #[doc(hidden)]
    pub fn fused_shifted(
        channels: usize,
        taps: usize,
        shift: i64,
        device: &C::Device,
    ) -> Result<Self> {
        Ok(Self {
            kernel: HconvKernel::Fused,
            index: Some(GatherIndex::new_with_shift(channels, taps, shift, device)?),
        })
    }

    /// Which kernel this selector runs.
    pub fn kernel(&self) -> HconvKernel {
        self.kernel
    }

    /// The hoisted index, or `None` on the control path.
    pub fn index(&self) -> Option<&GatherIndex<C>> {
        self.index.as_ref()
    }

    /// The hoisted index, or an error naming the selector state.
    ///
    /// A `Fused` selector always carries an index (`new`/`fused`/`fused_shifted` cannot build one
    /// without it), so this can only fail if the two are constructed inconsistently inside this
    /// module — an internal invariant, not a caller error.
    pub fn gather_index(&self) -> Result<&GatherIndex<C>> {
        self.index
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("fused selector has no gather index"))
    }
}

/// Banded channel mix with identical arithmetic to `hconvglu::band`, but a `gather` whose
/// backward is one `scatter_add` rather than a 512-iteration slice loop.
///
/// `u` is `[.., channels]`, `kernel` is `[channels, taps]`, the result is `[.., channels]`.
pub fn band_gather<B: Backend, const D: usize>(
    u: Tensor<B, D>,
    kernel: Tensor<B, 2>,
    index: &GatherIndex<B>,
) -> Result<Tensor<B, D>> {
    let shape = u.dims();
    let channels = shape[D - 1];
    let [kernel_channels, taps] = kernel.dims();
    ensure!(
        channels == kernel_channels,
        "band kernel rows ({kernel_channels}) must match the channel axis ({channels})"
    );
    ensure!(
        channels == index.channels && taps == index.taps,
        "band index pattern is {nc}x{nt}, this call is {channels}x{taps}",
        nc = index.channels,
        nt = index.taps
    );
    let rows = shape[..D - 1].iter().product::<usize>();

    // Flatten the leading axes exactly as the control does, so the later ops see a rank-2
    // `[rows, channels]` tensor.
    let flat = u.reshape([rows, channels]);
    let padded = flat.pad(
        (index.radius, index.radius, 0, 0),
        burn::tensor::ops::PadMode::Constant(0.0),
    );

    // `gather`'s shape check (`burn-tensor-0.20.1/src/tensor/api/check.rs:998`) requires the index
    // tensor to match the input on every axis except the gathered one, so the pattern is
    // `[rows, channels*taps]`. `expand` is a virtual broadcast (stride 0), not a copy.
    let indices = index.indices.clone().reshape([1, channels * taps]);
    let indices = if rows == 1 {
        indices
    } else {
        indices.expand([rows, channels * taps])
    };
    let windows = padded.gather(1, indices).reshape([rows, channels, taps]);
    let kernel = kernel.reshape([1, channels, taps]);
    let mixed = (windows * kernel).sum_dim(2);
    Ok(mixed.reshape(shape))
}

/// Broadcast a `[C]` bias over the leading axes of `[.., C]`, keeping it on the autodiff graph.
fn broadcast_bias<B: Backend, const D: usize>(
    bias: &Tensor<B, 1>,
    channels: usize,
) -> Result<Tensor<B, D>> {
    ensure!(bias.dims()[0] == channels, "bias width mismatch");
    ensure!(bias.shape().num_dims() == 1, "bias must be rank 1");
    let mut leading = [1usize; D];
    leading[D - 1] = channels;
    Ok(bias.clone().reshape(leading))
}

/// Apply **two** `[channels, taps]` band kernels to the same input with **one** gather.
///
/// `band(u, gate_conv)` and `band(u, value_conv)` in the control read the same windows of `u`;
/// only the kernel differs. Materialising the windows twice is the dominant *forward* cost of
/// [`band_gather`], so this shares them. The arithmetic per kernel is identical to
/// [`band_gather`] — same windows, same `sum_dim(2)` over `k` — so the result is bit-identical,
/// and autodiff accumulates the two paths' gradients into the single shared gather automatically.
///
/// Returns `(gate_mix, value_mix)`, each `[.., channels]`.
pub fn band_gather_pair<B: Backend, const D: usize>(
    u: Tensor<B, D>,
    kernel_a: Tensor<B, 2>,
    kernel_b: Tensor<B, 2>,
    index: &GatherIndex<B>,
) -> Result<(Tensor<B, D>, Tensor<B, D>)> {
    let shape = u.dims();
    let channels = shape[D - 1];
    let [rows_a, taps_a] = kernel_a.dims();
    let [rows_b, taps_b] = kernel_b.dims();
    ensure!(
        channels == rows_a && channels == rows_b,
        "band kernel rows must match the channel axis"
    );
    ensure!(
        taps_a == taps_b && channels == index.channels && taps_a == index.taps,
        "band_gather_pair needs two kernels of the indexed shape"
    );
    let taps = taps_a;
    let rows = shape[..D - 1].iter().product::<usize>();

    let flat = u.reshape([rows, channels]);
    let padded = flat.pad(
        (index.radius, index.radius, 0, 0),
        burn::tensor::ops::PadMode::Constant(0.0),
    );
    let indices = index.indices.clone().reshape([1, channels * taps]);
    let indices = if rows == 1 {
        indices
    } else {
        indices.expand([rows, channels * taps])
    };
    // ONE gather, shared by both kernels.
    let windows = padded.gather(1, indices).reshape([rows, channels, taps]);
    let a = (windows.clone() * kernel_a.reshape([1, channels, taps])).sum_dim(2);
    let b = (windows * kernel_b.reshape([1, channels, taps])).sum_dim(2);
    Ok((a.reshape(shape), b.reshape(shape)))
}

/// tanh-GELU, matching `hconvglu.rs::tanh_gelu` (`F.gelu(x, approximate="tanh")`).
pub fn tanh_gelu<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    use burn::tensor::activation::tanh;
    const COEFFICIENT: f32 = 0.797_884_6; // sqrt(2 / pi)
    let cubic = x.clone() * x.clone() * x.clone();
    let inner = (x.clone() + cubic.mul_scalar(0.044_715)).mul_scalar(COEFFICIENT);
    (tanh(inner).add_scalar(1.0) * x).mul_scalar(0.5)
}

/// Forward HConvGLU with the gather-based banded mix.
///
/// Same four stages, in the same order, as the control:
///
/// ```text
/// u = walsh(x)
/// g = tanh_gelu(band(u, gate_conv) + gate_bias)
/// v = band(u, value_conv)
/// y = walsh(band(g * v, out_conv))
/// ```
///
/// `walsh` is the caller's transform (the control's own function), and `band` parameters are
/// taken as three separate `[channels, taps]` tensors plus a `[channels]` bias, so this function
/// needs no struct from a sibling module.
pub fn hconvglu_fused<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    gate_conv: Tensor<B, 2>,
    value_conv: Tensor<B, 2>,
    out_conv: Tensor<B, 2>,
    gate_bias: Tensor<B, 1>,
    walsh: WalshFn<B, D>,
    index: &GatherIndex<B>,
) -> Result<Tensor<B, D>> {
    let channels = x.dims()[D - 1];
    ensure!(
        channels == gate_conv.dims()[0] && channels == gate_bias.dims()[0],
        "hconvglu parameter width does not match the input"
    );
    let u = walsh(x)?;
    // `gate_conv` and `value_conv` both read the same windows of `u`, so they share one gather.
    let (gate_mix, value) = band_gather_pair(u, gate_conv, value_conv, index)?;
    let gate_input = gate_mix + broadcast_bias(&gate_bias, channels)?;
    let gate = tanh_gelu(gate_input);
    walsh(band_gather(gate * value, out_conv, index)?)
}

// ---------------------------------------------------------------------------
// Candidate 2: explicit host loops, zero dispatches for the operator
// ---------------------------------------------------------------------------

/// tanh-GELU coefficient `sqrt(2/pi)`, matching `hconvglu.rs::tanh_gelu`.
pub const GELU_A: f32 = 0.797_884_6;
/// tanh-GELU cubic coefficient, matching `hconvglu.rs::tanh_gelu`.
pub const GELU_C: f32 = 0.044_715;

/// `0.5 x (1 + tanh(a (x + c x^3)))`, elementwise.
#[inline]
pub fn tanh_gelu_scalar(x: f32) -> f32 {
    let inner = GELU_A * (x + GELU_C * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Exact derivative of [`tanh_gelu_scalar`].
///
/// `d/dx [0.5 x (1 + T)] = 0.5 (1 + T) + 0.5 x (1 - T^2) a (1 + 3 c x^2)`.
#[inline]
pub fn tanh_gelu_derivative(x: f32) -> f32 {
    let inner = GELU_A * (x + GELU_C * x * x * x);
    let t = inner.tanh();
    let ds = GELU_A * (1.0 + 3.0 * GELU_C * x * x);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * ds
}

/// Natural-order normalised Walsh-Hadamard butterfly over a row-major `[rows, width]` buffer.
///
/// Reproduces `hconvglu.rs::hadamard_transform`'s radix-2 schedule (stage `h = 1, 2, 4, ...`,
/// `(a+b, a−b)` per block, then one `1/√n` scale) rather than a dense matmul, so the float
/// operations are the same ones in the same order.
pub fn hadamard_forward(rows: usize, width: usize, data: &mut [f32]) {
    butterfly(rows, width, data);
    let scale = 1.0 / (width as f32).sqrt();
    for v in data.iter_mut() {
        *v *= scale;
    }
}

/// The butterfly alone, without the `1/√n` normalisation.
fn butterfly(rows: usize, width: usize, data: &mut [f32]) {
    let mut half = 1usize;
    while half < width {
        let block = 2 * half;
        for r in 0..rows {
            let row = &mut data[r * width..(r + 1) * width];
            let mut start = 0;
            while start < width {
                for i in 0..half {
                    let a = row[start + i];
                    let b = row[start + half + i];
                    row[start + i] = a + b;
                    row[start + half + i] = a - b;
                }
                start += block;
            }
        }
        half *= 2;
    }
}

/// `walsh_sequency(n)`'s row permutation: `W = H[perm, :]`.
///
/// Bit-reversal of the Gray code, identical to `hconvglu.rs::sequency_permutation`.
pub fn sequency_permutation(n: usize) -> Vec<usize> {
    let bits = n.trailing_zeros();
    (0..n)
        .map(|j| {
            let gray = j ^ (j >> 1);
            let mut reversed = 0usize;
            for bit in 0..bits {
                reversed = (reversed << 1) | ((gray >> bit) & 1);
            }
            reversed
        })
        .collect()
}

/// Forward sequency Walsh transform in place over a `[rows, width]` buffer.
///
/// `out[r, j] = (Σ_i in[r, i] H[i, perm[j]])` — the butterfly then an output gather, exactly the
/// control's `hadamard_transform(x).select(-1, perm)`.
pub fn walsh_forward(
    rows: usize,
    width: usize,
    data: &mut [f32],
    perm: &[usize],
    scratch: &mut [f32],
) {
    hadamard_forward(rows, width, data);
    gather_by(rows, width, data, perm, scratch);
    data.copy_from_slice(scratch);
}

/// Backward of [`walsh_forward`], **accumulating** `dy M^T` into `dx`.
///
/// The forward map is orthogonal with matrix `M = H P` (`P` the output permutation), so
/// `dx = dy M^T = dy P^T H`. Concretely: scatter `dy` by the inverse of `perm`, then apply the
/// butterfly — `H` is symmetric, so the same butterfly computes `dy H`.
pub fn walsh_backward_accumulate(
    rows: usize,
    width: usize,
    dy: &[f32],
    dx: &mut [f32],
    perm: &[usize],
    scratch: &mut [f32],
) {
    for r in 0..rows {
        let src = &dy[r * width..(r + 1) * width];
        let dst = &mut scratch[r * width..(r + 1) * width];
        // Inverse of the forward gather: forward wrote source `perm[j]` to position `j`.
        for j in 0..width {
            dst[perm[j]] = src[j];
        }
    }
    butterfly(rows, width, scratch);
    let scale = 1.0 / (width as f32).sqrt();
    for (d, s) in dx.iter_mut().zip(scratch.iter()) {
        *d += s * scale;
    }
}

/// `dst[r, j] = src[r, perm[j]]`.
fn gather_by(rows: usize, width: usize, src: &[f32], perm: &[usize], dst: &mut [f32]) {
    for r in 0..rows {
        let s = &src[r * width..(r + 1) * width];
        let d = &mut dst[r * width..(r + 1) * width];
        for j in 0..width {
            d[j] = s[perm[j]];
        }
    }
}

/// A `[channels, taps]` band kernel as host data, row-major.
#[derive(Debug, Clone)]
pub struct BandKernel {
    /// Output channel count.
    pub channels: usize,
    /// Kernel width, odd.
    pub taps: usize,
    /// `[channels, taps]` row-major weights.
    pub weight: Vec<f32>,
}

impl BandKernel {
    /// Radius of the symmetric zero pad.
    pub fn radius(&self) -> usize {
        (self.taps - 1) / 2
    }
    /// Row `c` of the kernel.
    pub fn row(&self, c: usize) -> &[f32] {
        &self.weight[c * self.taps..(c + 1) * self.taps]
    }
    /// Validate the shape against a channel count.
    pub fn check(&self, channels: usize) -> Result<()> {
        ensure!(
            self.taps % 2 == 1 && self.taps >= 1,
            "band kernel must have odd taps"
        );
        ensure!(
            self.channels == channels,
            "band kernel has {} rows, expected {channels}",
            self.channels
        );
        ensure!(
            self.weight.len() == self.channels * self.taps,
            "band kernel weight length {} != {}x{}",
            self.weight.len(),
            self.channels,
            self.taps
        );
        Ok(())
    }
}

/// Host parameters for one HConvGLU instance.
#[derive(Debug, Clone)]
pub struct HostParams {
    /// Gate path band kernel.
    pub gate_conv: BandKernel,
    /// Value path band kernel.
    pub value_conv: BandKernel,
    /// Output band kernel.
    pub out_conv: BandKernel,
    /// `[channels]` gate bias.
    pub gate_bias: Vec<f32>,
}

impl HostParams {
    /// Zeroed gradients with the same layout as the parameters.
    pub fn zero_grads(&self) -> HostGrads {
        HostGrads {
            gate_conv: vec![0.0; self.gate_conv.weight.len()],
            value_conv: vec![0.0; self.value_conv.weight.len()],
            out_conv: vec![0.0; self.out_conv.weight.len()],
            gate_bias: vec![0.0; self.gate_bias.len()],
        }
    }
}

/// Gradients for [`HostParams`].
#[derive(Debug, Clone)]
pub struct HostGrads {
    /// `[channels, taps]` gradient for [`HostParams::gate_conv`].
    pub gate_conv: Vec<f32>,
    /// `[channels, taps]` gradient for [`HostParams::value_conv`].
    pub value_conv: Vec<f32>,
    /// `[channels, taps]` gradient for [`HostParams::out_conv`].
    pub out_conv: Vec<f32>,
    /// `[channels]` gradient for [`HostParams::gate_bias`].
    pub gate_bias: Vec<f32>,
}

/// Banded channel mix `out[t, c] = Σ_k w[c, k] · u_pad[t, c + k − r]` on host buffers.
///
/// Also writes the zero-padded input into `padded`, because the parameter gradient needs it and
/// recomputing it would double the work.
fn band_forward(
    tokens: usize,
    kernel: &BandKernel,
    u: &[f32],
    out: &mut [f32],
    padded: &mut [f32],
) {
    let c = kernel.channels;
    let t = kernel.taps;
    let r = kernel.radius();
    let width = c + 2 * r;
    padded.fill(0.0);
    for token in 0..tokens {
        let src = &u[token * c..(token + 1) * c];
        let dst = &mut padded[token * width..(token + 1) * width];
        dst[r..r + c].copy_from_slice(src);
    }
    for token in 0..tokens {
        let p = &padded[token * width..(token + 1) * width];
        let o = &mut out[token * c..(token + 1) * c];
        for ch in 0..c {
            let w = kernel.row(ch);
            let mut acc = 0.0f32;
            for k in 0..t {
                acc += w[k] * p[ch + k];
            }
            o[ch] = acc;
        }
    }
}

/// Backward of [`band_forward`] with respect to both arguments.
///
/// `du_pad` is scratch: the padded-input gradient is accumulated there and then unpadded into
/// `du`. `d_weight` is accumulated, so it may be called repeatedly for gradient accumulation.
#[allow(clippy::too_many_arguments)]
fn band_backward(
    tokens: usize,
    kernel: &BandKernel,
    padded: &[f32],
    d_out: &[f32],
    du: &mut [f32],
    d_weight: &mut [f32],
    du_pad: &mut [f32],
) {
    let c = kernel.channels;
    let t = kernel.taps;
    let r = kernel.radius();
    let width = c + 2 * r;
    du_pad.fill(0.0);
    for token in 0..tokens {
        let dz = &d_out[token * c..(token + 1) * c];
        let p = &padded[token * width..(token + 1) * width];
        let dp = &mut du_pad[token * width..(token + 1) * width];
        for ch in 0..c {
            let g = dz[ch];
            let w = kernel.row(ch);
            for k in 0..t {
                // d/d u_pad[ch + k] += g · w[k]  and  d/d w[k] += g · u_pad[ch + k]
                dp[ch + k] += g * w[k];
                d_weight[ch * t + k] += g * p[ch + k];
            }
        }
    }
    for token in 0..tokens {
        let src = &du_pad[token * width + r..token * width + r + c];
        du[token * c..(token + 1) * c].copy_from_slice(src);
    }
}

/// One HConvGLU instance computed entirely on the host: zero kernels, zero autodiff nodes.
///
/// Saves the forward state, so [`backward`](Self::backward) recomputes only `v` and `g` (two
/// band mixes and one elementwise pass) instead of the whole operator.
#[derive(Debug)]
pub struct HconvHost {
    tokens: usize,
    channels: usize,
    perm: Vec<usize>,
    sequency: bool,
    params: HostParams,
    /// Post-Walsh input `u`.
    u: Vec<f32>,
    /// Gate pre-activation, after the bias add.
    gate_input: Vec<f32>,
    /// `g · v`, the input to the output band.
    gv: Vec<f32>,
    /// Zero-padded `u`, needed by both input-side band backwards.
    padded_u: Vec<f32>,
    /// Zero-padded `g · v`, needed by the output band's backward.
    padded_gv: Vec<f32>,
    /// `v = band(u, value_conv)`, saved to avoid recomputation in the backward.
    value: Vec<f32>,
    /// `g = tanh_gelu(gate_input)`, saved likewise.
    gate: Vec<f32>,
    forward_out: Vec<f32>,
}

impl HconvHost {
    /// Number of tokens (leading rows) this instance processes.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Number of channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forward pass. `x` is row-major `[tokens, channels]`; the result is [`output`](Self::output).
    ///
    /// `sequency` selects the Walsh order: `true` for `WalshOrder::Sequency` (the pinned default),
    /// `false` for `WalshOrder::Natural`.
    pub fn forward(
        tokens: usize,
        channels: usize,
        params: HostParams,
        sequency: bool,
        x: &[f32],
    ) -> Result<Self> {
        ensure!(
            x.len() == tokens * channels,
            "input has {} values, expected {tokens}x{channels}",
            x.len()
        );
        ensure!(tokens >= 1 && channels >= 1, "empty hconvglu shape");
        ensure!(
            params.gate_bias.len() == channels,
            "gate bias has {} values, expected {channels}",
            params.gate_bias.len()
        );
        params.gate_conv.check(channels)?;
        params.value_conv.check(channels)?;
        params.out_conv.check(channels)?;

        let perm = if sequency {
            sequency_permutation(channels)
        } else {
            (0..channels).collect()
        };
        let mut scratch = vec![0f32; tokens * channels];

        // u = walsh(x)
        let mut u = x.to_vec();
        if sequency {
            walsh_forward(tokens, channels, &mut u, &perm, &mut scratch);
        } else {
            hadamard_forward(tokens, channels, &mut u);
        }

        // gate_input = band(u, gate_conv) + gate_bias
        let mut gate_input = vec![0f32; tokens * channels];
        let mut padded_u = vec![0f32; tokens * (channels + params.gate_conv.taps - 1)];
        band_forward(
            tokens,
            &params.gate_conv,
            &u,
            &mut gate_input,
            &mut padded_u,
        );
        for token in 0..tokens {
            let row = &mut gate_input[token * channels..(token + 1) * channels];
            for (v, b) in row.iter_mut().zip(params.gate_bias.iter()) {
                *v += b;
            }
        }

        // g = tanh_gelu(gate_input); v = band(u, value_conv); gv = g · v
        let gate: Vec<f32> = gate_input.iter().map(|v| tanh_gelu_scalar(*v)).collect();
        let mut value = vec![0f32; tokens * channels];
        let mut scratch_pad = vec![0f32; tokens * (channels + params.value_conv.taps - 1)];
        band_forward(tokens, &params.value_conv, &u, &mut value, &mut scratch_pad);
        let gv: Vec<f32> = gate.iter().zip(&value).map(|(g, v)| g * v).collect();

        // y = walsh(band(gv, out_conv))
        let mut mixed = vec![0f32; tokens * channels];
        let mut padded_gv = vec![0f32; tokens * (channels + params.out_conv.taps - 1)];
        band_forward(tokens, &params.out_conv, &gv, &mut mixed, &mut padded_gv);
        if sequency {
            walsh_forward(tokens, channels, &mut mixed, &perm, &mut scratch);
        } else {
            hadamard_forward(tokens, channels, &mut mixed);
        }

        Ok(Self {
            tokens,
            channels,
            perm,
            sequency,
            params,
            u,
            gate_input,
            gv,
            padded_u,
            padded_gv,
            value,
            gate,
            forward_out: mixed,
        })
    }

    /// The forward output, row-major `[tokens, channels]`.
    pub fn output(&self) -> &[f32] {
        &self.forward_out
    }

    /// Backward given `dy`: the gradient of the loss with respect to [`output`](Self::output).
    ///
    /// Returns `(dx, d_params)` where `dx` is the gradient with respect to the `forward` input.
    pub fn backward(&self, dy: &[f32]) -> Result<(Vec<f32>, HostGrads)> {
        let (tokens, channels) = (self.tokens, self.channels);
        ensure!(
            dy.len() == tokens * channels,
            "dy has {} values, expected {tokens}x{channels}",
            dy.len()
        );
        let mut grads = self.params.zero_grads();
        let mut scratch = vec![0f32; tokens * channels];

        // y = walsh(mixed) -> dmixed = walsh^T(dy)
        let mut dmixed = vec![0f32; tokens * channels];
        if self.sequency {
            walsh_backward_accumulate(tokens, channels, dy, &mut dmixed, &self.perm, &mut scratch);
        } else {
            walsh_backward_accumulate(
                tokens,
                channels,
                dy,
                &mut dmixed,
                &(0..channels).collect::<Vec<_>>(),
                &mut scratch,
            );
        }

        // dgv, d_out_conv = band_backward(gv, out_conv, dmixed)
        let mut dgv = vec![0f32; tokens * channels];
        let mut du_pad = vec![0f32; tokens * (channels + self.params.out_conv.taps - 1)];
        band_backward(
            tokens,
            &self.params.out_conv,
            &self.padded_gv,
            &dmixed,
            &mut dgv,
            &mut grads.out_conv,
            &mut du_pad,
        );

        // gv = g · v -> dg = dgv · v, dv = dgv · g
        let dg: Vec<f32> = dgv.iter().zip(&self.value).map(|(dz, v)| dz * v).collect();
        let dvalue: Vec<f32> = dgv.iter().zip(&self.gate).map(|(dz, g)| dz * g).collect();

        // g = tanh_gelu(gate_input) -> d_gate_input = dg · gelu'(gate_input)
        let d_gate_input: Vec<f32> = dg
            .iter()
            .zip(&self.gate_input)
            .map(|(d, x)| d * tanh_gelu_derivative(*x))
            .collect();

        // gate_input = band(u, gate_conv) + gate_bias
        let mut du_gate = vec![0f32; tokens * channels];
        let mut du_pad_gate = vec![0f32; tokens * (channels + self.params.gate_conv.taps - 1)];
        band_backward(
            tokens,
            &self.params.gate_conv,
            &self.padded_u,
            &d_gate_input,
            &mut du_gate,
            &mut grads.gate_conv,
            &mut du_pad_gate,
        );
        grads.gate_bias.fill(0.0);
        for token in 0..tokens {
            let row = &d_gate_input[token * channels..(token + 1) * channels];
            for (acc, v) in grads.gate_bias.iter_mut().zip(row.iter()) {
                *acc += v;
            }
        }

        // value = band(u, value_conv)
        let mut du_value = vec![0f32; tokens * channels];
        let mut du_pad_value = vec![0f32; tokens * (channels + self.params.value_conv.taps - 1)];
        band_backward(
            tokens,
            &self.params.value_conv,
            &self.padded_u,
            &dvalue,
            &mut du_value,
            &mut grads.value_conv,
            &mut du_pad_value,
        );

        // u = walsh(x) -> dx = walsh^T(du_gate + du_value)
        let du: Vec<f32> = du_gate.iter().zip(&du_value).map(|(a, b)| a + b).collect();
        let mut dx = vec![0f32; tokens * channels];
        if self.sequency {
            walsh_backward_accumulate(tokens, channels, &du, &mut dx, &self.perm, &mut scratch);
        } else {
            walsh_backward_accumulate(
                tokens,
                channels,
                &du,
                &mut dx,
                &(0..channels).collect::<Vec<_>>(),
                &mut scratch,
            );
        }
        Ok((dx, grads))
    }
}

// ---------------------------------------------------------------------------
// Tensor <-> host bridges
// ---------------------------------------------------------------------------

/// Read a Burn tensor back to a host `Vec<f32>`.
pub fn tensor_to_host<B: Backend, const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(t.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor readback: {e:?}"))?
        .to_vec())
}

/// Copy a host `[..]` buffer into a Burn tensor on `device`.
pub fn host_to_tensor<B: Backend, const D: usize>(
    data: Vec<f32>,
    shape: [usize; D],
    device: &B::Device,
) -> Tensor<B, D> {
    Tensor::from_data(TensorData::new(data, shape), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use burn::tensor::backend::Backend;

    type Cpu = NdArray<f32>;

    fn values<const D: usize>(t: Tensor<Cpu, D>) -> Vec<f32> {
        match t.into_data().as_slice::<f32>() {
            Ok(v) => v.to_vec(),
            Err(e) => panic!("tensor data: {e:?}"),
        }
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length mismatch");
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn gather_index_addresses_the_padded_axis() {
        let idx = GatherIndex::<Cpu>::new(5, 3, &Default::default())
            .unwrap_or_else(|e| panic!("test unwrap: {e}"));
        let raw = idx.indices.clone().into_data();
        let raw = match raw.as_slice::<i64>() {
            Ok(v) => v,
            Err(e) => panic!("i64 data: {e:?}"),
        };
        for c in 0..5 {
            for k in 0..3 {
                assert_eq!(raw[c * 3 + k], (c + k) as i64);
            }
        }
    }

    #[test]
    fn gather_index_rejects_even_taps() {
        assert!(GatherIndex::<Cpu>::new(4, 2, &Default::default()).is_err());
    }

    #[test]
    fn kernel_selector_parses_strictly() {
        assert_eq!(
            HconvKernel::parse("fused").ok().flatten(),
            Some(HconvKernel::Fused)
        );
        assert_eq!(
            HconvKernel::parse("control").ok().flatten(),
            Some(HconvKernel::Control)
        );
        assert_eq!(HconvKernel::parse("auto").ok().flatten(), None);
        assert!(HconvKernel::parse("unfold").is_err());
        assert!(HconvKernel::parse("").is_err());
    }

    #[test]
    fn cpu_backends_are_recommended_the_control_and_gpu_backends_the_fused_form() {
        // The real strings, taken from the backends themselves rather than guessed:
        // `burn-ndarray-0.20.1/src/backend.rs:82` returns "ndarray", and
        // `burn-autodiff-0.20.1/src/backend.rs:43` prefixes it with "autodiff<...>".
        assert_eq!(
            HconvKernel::recommended_for_name("autodiff<ndarray>"),
            HconvKernel::Control
        );
        assert_eq!(
            HconvKernel::recommended_for_name("ndarray"),
            HconvKernel::Control
        );
        // `burn-cubecl-0.20.1/src/backend.rs:43` formats "cubecl<{runtime}>".
        assert_eq!(
            HconvKernel::recommended_for_name("autodiff<cubecl<wgpu>>"),
            HconvKernel::Fused
        );
        // An unclassifiable backend gets the default target, not the fallback.
        assert_eq!(
            HconvKernel::recommended_for_name("something-else"),
            HconvKernel::Fused
        );
    }

    #[test]
    fn the_recommendation_for_this_test_backend_is_the_control() {
        let device = <Cpu as Backend>::Device::default();
        assert_eq!(
            HconvKernel::recommended::<Cpu>(&device),
            HconvKernel::Control
        );
        assert_eq!(Cpu::name(&device), "ndarray");
    }

    #[test]
    fn host_band_matches_control_band() {
        for (tokens, channels, taps) in [
            (3usize, 8usize, 3usize),
            (2, 16, 5),
            (1, 64, 65),
            (4, 32, 65),
        ] {
            let dev = <Cpu as Backend>::Device::default();
            let u: Vec<f32> = (0..tokens * channels)
                .map(|i| ((i as f32) * 0.017).sin() * 1.5)
                .collect();
            let w: Vec<f32> = (0..channels * taps)
                .map(|i| ((i as f32) * 0.011).cos() * 0.1)
                .collect();
            let kernel = BandKernel {
                channels,
                taps,
                weight: w.clone(),
            };
            let mut out = vec![0f32; tokens * channels];
            let mut padded = vec![0f32; tokens * (channels + taps - 1)];
            band_forward(tokens, &kernel, &u, &mut out, &mut padded);

            let ut =
                Tensor::<Cpu, 2>::from_data(TensorData::new(u.clone(), [tokens, channels]), &dev);
            let kt = Tensor::<Cpu, 2>::from_data(TensorData::new(w, [channels, taps]), &dev);
            let control = values(band_ref(ut, kt));
            let e = worst(&out, &control);
            assert!(e <= 1e-5, "tokens={tokens} ch={channels} taps={taps}: {e}");
        }
    }

    #[test]
    fn gather_band_matches_control_band() {
        for (rows, channels, taps) in [
            (3usize, 8usize, 3usize),
            (2, 16, 5),
            (1, 512, 65),
            (5, 32, 65),
        ] {
            let dev = <Cpu as Backend>::Device::default();
            let idx = GatherIndex::<Cpu>::new(channels, taps, &dev)
                .unwrap_or_else(|e| panic!("index: {e}"));
            let u: Vec<f32> = (0..rows * channels)
                .map(|i| ((i as f32) * 0.017).sin() * 1.5)
                .collect();
            let w: Vec<f32> = (0..channels * taps)
                .map(|i| ((i as f32) * 0.011).cos() * 0.1)
                .collect();
            let ut = Tensor::<Cpu, 2>::from_data(TensorData::new(u, [rows, channels]), &dev);
            let kt = Tensor::<Cpu, 2>::from_data(TensorData::new(w, [channels, taps]), &dev);
            let fused = values(
                band_gather(ut.clone(), kt.clone(), &idx)
                    .unwrap_or_else(|e| panic!("test unwrap: {e}")),
            );
            let control = values(band_ref(ut, kt));
            let e = worst(&fused, &control);
            assert!(e <= 1e-5, "rows={rows} ch={channels} taps={taps}: {e}");
        }
    }

    #[test]
    fn host_walsh_matches_control_hadamard() {
        let dev = <Cpu as Backend>::Device::default();
        for width in [2usize, 4, 16, 512] {
            let rows = 3usize;
            let data: Vec<f32> = (0..rows * width)
                .map(|i| ((i as f32) * 0.31).sin())
                .collect();
            let mut host = data.clone();
            hadamard_forward(rows, width, &mut host);
            let t = Tensor::<Cpu, 2>::from_data(TensorData::new(data.clone(), [rows, width]), &dev);
            let control = values(hadamard_ref(t));
            let e = worst(&host, &control);
            assert!(e <= 1e-5, "width={width}: {e}");
        }
    }

    #[test]
    fn host_walsh_backward_matches_finite_difference() {
        // The transform is linear, so `sum(w · walsh(x))` has an exact analytic gradient that a
        // centred directional difference of the same scalar checks directly.
        let width = 8usize;
        let rows = 2usize;
        let x: Vec<f32> = (0..rows * width)
            .map(|i| ((i as f32) * 0.7).cos() * 0.9)
            .collect();
        let w: Vec<f32> = (0..rows * width)
            .map(|i| ((i as f32) * 1.3).sin() + 0.4)
            .collect();
        let perm = sequency_permutation(width);

        let mut dx = vec![0f32; rows * width];
        let mut scratch = vec![0f32; rows * width];
        walsh_backward_accumulate(rows, width, &w, &mut dx, &perm, &mut scratch);

        let d: Vec<f32> = (0..rows * width)
            .map(|i| ((i as f32) * 0.29).sin() * 0.5)
            .collect();
        let h = 1e-2f32;
        let mut plus = x.clone();
        let mut minus = x.clone();
        for i in 0..x.len() {
            plus[i] += h * d[i];
            minus[i] -= h * d[i];
        }
        let evaluate = |v: &[f32]| -> f32 {
            let mut y = v.to_vec();
            let mut s = vec![0f32; rows * width];
            walsh_forward(rows, width, &mut y, &perm, &mut s);
            y.iter().zip(&w).map(|(a, b)| a * b).sum()
        };
        let numeric = (evaluate(&plus) - evaluate(&minus)) / (2.0 * h);
        let analytic: f32 = dx.iter().zip(&d).map(|(a, b)| a * b).sum();
        assert!(
            (analytic - numeric).abs() <= 5e-2,
            "analytic {analytic} numeric {numeric}"
        );
    }

    #[test]
    fn tanh_gelu_derivative_matches_finite_difference() {
        for x in [-3.0f32, -1.0, -0.25, 0.0, 0.25, 1.0, 3.0] {
            let h = 1e-3f32;
            let numeric = (tanh_gelu_scalar(x + h) - tanh_gelu_scalar(x - h)) / (2.0 * h);
            let analytic = tanh_gelu_derivative(x);
            assert!(
                (analytic - numeric).abs() <= 1e-3,
                "x={x}: analytic {analytic} numeric {numeric}"
            );
        }
    }

    #[test]
    fn one_tap_band_is_a_scaled_identity() {
        let dev = <Cpu as Backend>::Device::default();
        let channels = 4usize;
        let idx =
            GatherIndex::<Cpu>::new(channels, 1, &dev).unwrap_or_else(|e| panic!("index: {e}"));
        let u =
            Tensor::<Cpu, 2>::from_data(TensorData::new(vec![1.0, 2.0, 3.0, 4.0], [1, 4]), &dev);
        let k =
            Tensor::<Cpu, 2>::from_data(TensorData::new(vec![2.0, 3.0, 4.0, 5.0], [4, 1]), &dev);
        assert_eq!(
            values(band_gather(u, k, &idx).unwrap_or_else(|e| panic!("test unwrap: {e}"))),
            vec![2.0, 6.0, 12.0, 20.0]
        );
    }

    #[test]
    fn band_pads_with_zeros() {
        let dev = <Cpu as Backend>::Device::default();
        let idx = GatherIndex::<Cpu>::new(3, 3, &dev).unwrap_or_else(|e| panic!("index: {e}"));
        let u = Tensor::<Cpu, 2>::from_data(TensorData::new(vec![1.0, 2.0, 3.0], [1, 3]), &dev);
        let k = Tensor::<Cpu, 2>::from_data(TensorData::new(vec![1.0; 9], [3, 3]), &dev);
        assert_eq!(
            values(band_gather(u, k, &idx).unwrap_or_else(|e| panic!("test unwrap: {e}"))),
            vec![3.0, 6.0, 5.0]
        );
    }

    /// The hoisted-index assumption, asserted at the level of the operator: one `[channels, taps]`
    /// index serves every leading extent, including `rows > 1` from a batch dimension, and the
    /// input gradient survives the `expand → gather → reshape` chain.
    #[test]
    fn one_index_serves_every_leading_extent() {
        use burn::backend::Autodiff;
        type Ad = Autodiff<Cpu>;
        let dev = <Ad as Backend>::Device::default();
        for (channels, taps) in [(8usize, 3usize), (512, 65)] {
            let idx = GatherIndex::<Ad>::new(channels, taps, &dev)
                .unwrap_or_else(|e| panic!("index: {e}"));
            for (batch, tokens) in [(1usize, 1usize), (1, 4), (4, 3), (2, 7), (1, 64)] {
                let n = batch * tokens * channels;
                let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
                let x = Tensor::<Ad, 3>::from_data(
                    TensorData::new(data, [batch, tokens, channels]),
                    &dev,
                )
                .require_grad();
                let kernel: Vec<f32> = (0..channels * taps)
                    .map(|i| ((i as f32) * 0.29).cos())
                    .collect();
                let w = Tensor::<Ad, 2>::from_data(TensorData::new(kernel, [channels, taps]), &dev)
                    .require_grad();
                let y =
                    band_gather(x.clone(), w.clone(), &idx).unwrap_or_else(|e| panic!("band: {e}"));
                assert_eq!(y.dims(), [batch, tokens, channels]);
                let grads = y.clone().sum().backward();
                let gx = x.grad(&grads);
                assert!(
                    gx.is_some(),
                    "no input gradient at batch={batch} tokens={tokens} channels={channels}"
                );
                assert_eq!(
                    gx.map(|t| t.dims()),
                    Some([batch, tokens, channels]),
                    "input gradient shape"
                );
                // The band weight gradient must exist too, and be the sum over every row.
                let gw = w.grad(&grads);
                assert!(
                    gw.is_some(),
                    "no weight gradient at batch={batch} tokens={tokens} channels={channels}"
                );
                assert_eq!(gw.map(|t| t.dims()), Some([channels, taps]));
            }
        }
    }

    /// The full operator, at the production geometry, for every leading extent: forward parity
    /// against the control's arithmetic (`band_ref` + `hadamard_ref`) and a live input gradient.
    ///
    /// This is the unit-level statement of what the HConvGLU step example asserts
    /// against the real checkpoint: one index, any batch, and the gradient reaches the input.
    #[test]
    fn fused_operator_keeps_the_input_gradient_at_every_leading_extent() {
        use burn::backend::Autodiff;
        type Ad = Autodiff<Cpu>;
        let dev = <Ad as Backend>::Device::default();
        let channels = 512usize;
        let taps = 65usize;
        let idx =
            GatherIndex::<Ad>::new(channels, taps, &dev).unwrap_or_else(|e| panic!("index: {e}"));
        for (batch, tokens) in [(1usize, 8usize), (4, 8), (2, 24)] {
            let n = batch * tokens * channels;
            let x_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.011).sin() * 0.5).collect();
            let x = Tensor::<Ad, 3>::from_data(
                TensorData::new(x_data, [batch, tokens, channels]),
                &dev,
            )
            .require_grad();
            let mk = |seed: f32| {
                Tensor::<Ad, 2>::from_data(
                    TensorData::new(
                        (0..channels * taps)
                            .map(|i| ((i as f32) * 0.0031 + seed).cos() * 0.02)
                            .collect(),
                        [channels, taps],
                    ),
                    &dev,
                )
                .require_grad()
            };
            let (gate, value, out) = (mk(0.0), mk(1.0), mk(2.0));
            let bias = Tensor::<Ad, 1>::from_data(
                TensorData::new(
                    (0..channels)
                        .map(|i| (i as f32 * 0.017).sin() * 0.1)
                        .collect(),
                    [channels],
                ),
                &dev,
            )
            .require_grad();
            let y = hconvglu_fused(
                x.clone(),
                gate.clone(),
                value.clone(),
                out.clone(),
                bias.clone(),
                |t| Ok(walsh_ref(t)),
                &idx,
            )
            .unwrap_or_else(|e| panic!("fused: {e}"));
            assert_eq!(y.dims(), [batch, tokens, channels]);
            let grads = y.clone().powf_scalar(2.0).mean().backward();
            assert!(
                x.grad(&grads).is_some(),
                "no input gradient at batch={batch} tokens={tokens}"
            );
            for (name, present) in [
                ("gate_conv", gate.grad(&grads).is_some()),
                ("value_conv", value.grad(&grads).is_some()),
                ("out_conv", out.grad(&grads).is_some()),
                ("gate_bias", bias.grad(&grads).is_some()),
            ] {
                assert!(
                    present,
                    "no {name} gradient at batch={batch} tokens={tokens}"
                );
            }
        }
    }

    /// The control's sequency Walsh transform, restated for the operator test above.
    fn walsh_ref<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
        let width = x.dims()[D - 1];
        let perm = sequency_permutation(width);
        let device = x.device();
        let indices = Tensor::<B, 1, Int>::from_data(
            TensorData::new(perm.iter().map(|v| *v as i64).collect::<Vec<_>>(), [width]),
            &device,
        );
        hadamard_ref(x).select(D - 1, indices)
    }

    // -- references that do not depend on any sibling module -------------------------------
    //
    // These restate the control's `band` and `hadamard_transform` verbatim so this module's
    // unit tests are meaningful even where the crate's own `hconvglu` module is not in scope.
    // The *real* control is exercised by `tools/gpu-opt/src/bin/hconv_fused_parity.rs`.

    /// Verbatim restatement of `hconvglu.rs::band`.
    fn band_ref<B: Backend, const D: usize>(u: Tensor<B, D>, kernel: Tensor<B, 2>) -> Tensor<B, D> {
        let [channels, taps] = kernel.dims();
        let shape = u.dims();
        let rows = shape[..D - 1].iter().product::<usize>();
        let radius = (taps - 1) / 2;
        let flat = u.reshape([rows, channels]);
        let padded = flat.pad(
            (radius, radius, 0, 0),
            burn::tensor::ops::PadMode::Constant(0.0),
        );
        let windows = padded.unfold(1, taps, 1);
        let kernel = kernel.reshape([1, channels, taps]);
        let mixed = (windows * kernel).sum_dim(2);
        mixed.reshape(shape)
    }

    /// Verbatim restatement of `hconvglu.rs::hadamard_transform`.
    fn hadamard_ref<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
        let width = x.dims()[D - 1];
        if width <= 1 {
            return x;
        }
        let shape = x.dims();
        let rows = shape[..D - 1].iter().product::<usize>();
        let mut current = x.reshape([rows, width]);
        let mut half = 1;
        while half < width {
            let blocks = width / (2 * half);
            let view = current.reshape([rows, blocks, 2, half]);
            let a = view.clone().narrow(2, 0, 1).reshape([rows, blocks, half]);
            let b = view.narrow(2, 1, 1).reshape([rows, blocks, half]);
            let sum = a.clone() + b.clone();
            let difference = a - b;
            let paired = Tensor::cat(
                vec![sum.unsqueeze_dim::<4>(2), difference.unsqueeze_dim::<4>(2)],
                2,
            );
            current = paired.reshape([rows, width]);
            half *= 2;
        }
        (current / (width as f32).sqrt()).reshape(shape)
    }
}
