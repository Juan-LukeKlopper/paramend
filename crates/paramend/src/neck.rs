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
//!
//! Semantics come from the pinned public Oasis reference (`reference.py` revision
//! `3d7967510c10fcdbca48a6ab325287ce3307d9fb`), `Mirage.neck:648` and the output
//! projection at the top of `Mirage.detect:661`:
//!
//! ```text
//! Eg = E.transpose(1, 2).reshape(1, 512, side, side)     # side = canvas / 32
//! t  = nearest2(pw(Eg, dense/coarse/kernel))             # [1,128,2*side,2*side]
//! t  = ms[16] * (t + pw(S16, dense/mid/kernel))
//! t  = ms[16] * (t + pw(dwconv(silu(cnorm(t, dense/neck_norm/scale)), dense/neck_dw),
//!                       dense/neck_pw/kernel))
//! d  = ms[8]  * (nearest2(t) + pw(S8, dense/fine/kernel))
//! for i in 0..3:
//!     d = ms[8] * (d + pw(dwconv(silu(cnorm(d, dense/block_norm_i/scale)), dense/dw_i),
//!                         dense/pw_i/kernel))
//! D  = ms[8] * silu(cnorm(d, dense/final_norm/scale))     # [1,128,4*side,4*side]
//! out = einsum("bchw,cd->bhwd", D, dense/out/kernel)[0] + dense/bias   # [H,W,10]
//! ```
//!
//! Weight layouts are the ones frozen by the architecture document: `dense/*_dw_*` are
//! HW1C and depthwise, `dense/*/kernel` are `[in, out]` channel-axis matrices, the norm
//! scales are `[C]` and mean `(1 + scale)`.
//!
//! Adaptations, all forced and all recorded in the fixture:
//!
//! * The reference hardcodes `reshape(1, D_MODEL, 16, 16)` because the stride-32 grid is
//!   16x16 at the original 512 canvas. This port takes `side` from the S16 skip feature,
//!   which is the only change to the arithmetic; at 512 canvas it degenerates to 16.
//! * `ms[16]` and `ms[8]` are inputs, never recomputed here, so a smaller canvas can use
//!   the reference's own masks.
//!
//! This module is an operator slice: neck + raw logits. It contains no target assignment,
//! no focal/smooth-L1 loss, no sigmoid/argmax/NMS selection and no quality claim.
//!
//! [`verify_parity`] checks autodiff. The neck shares the stem primitives below.
use crate::stem::{cnorm as stem_cnorm, dwconv as stem_dwconv, pw as stem_pw};
use burn::tensor::{
    Tensor, TensorData, activation,
    backend::{AutodiffBackend, Backend},
    f16,
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// Encoder channel width (`D_MODEL`).
pub const MODEL_CHANNELS: usize = 512;
/// S16 skip width.
pub const MID_CHANNELS: usize = 256;
/// Neck width and S8 skip width.
pub const NECK_CHANNELS: usize = 128;
/// Raw output channels: object/text centre, size, size, offset, offset.
pub const HEAD_CHANNELS: usize = 10;
/// Depthwise kernel extent.
pub const DEPTHWISE_KERNEL: usize = 3;

/// Tolerances, frozen before measurement and never relaxed afterwards.
///
/// Every quantity here is an F32 contract between PyTorch kernels and Burn's NdArray
/// kernels; neither side is exact, so a bound has to exist. The bounds are the ones the
/// encoder slice already uses for a far deeper graph (`2e-4` forward, `3e-5` gradients),
/// tightened where the neck is shallower:
///
/// * `FORWARD_ABSOLUTE = 3e-5`: four residual stages and one 128x10 projection, versus
///   29 stages for the encoder that passed at 2.31e-5. One decade below the encoder's.
/// * `INPUT_GRADIENT_ABSOLUTE = 3e-5`: gradients of E, S16, S8 pass through the same
///   graph, so the same bound applies.
/// * `PARAMETER_GRADIENT_ABSOLUTE = 2e-5`: parameter gradients are per-element sums of
///   4 (masked) to 64 (full) cell contributions, which cancels rather than accumulates.
/// * `RELATIVE = 2e-3`: the encoder slice's relative bound on the full tensor L2 norm and
///   max magnitude, used as the second, aggregate criterion. Both the absolute and the
///   relative criterion must hold, so neither can compensate for the other.
/// * `LOSS_ABSOLUTE = 3e-6`: a scalar mean of 8192 + 640 bounded products.
/// * `CONTROL_MINIMUM = 1e-2`: a deliberately wrong operator must exceed the forward
///   bound by at least three orders of magnitude, otherwise the parity test has no
///   discriminating power.
pub const FORWARD_ABSOLUTE: f64 = 3e-5;
/// Absolute bound on the input-gradient error against the fixture.
pub const INPUT_GRADIENT_ABSOLUTE: f64 = 3e-5;
/// Absolute bound on each parameter-gradient error.
pub const PARAMETER_GRADIENT_ABSOLUTE: f64 = 2e-5;
/// Relative bound applied alongside the absolute bounds for full arrays.
pub const RELATIVE: f64 = 2e-3;
/// Absolute bound on the scalar loss.
pub const LOSS_ABSOLUTE: f64 = 3e-6;
/// Minimum ratio a deliberately wrong arm must exceed, so a passing control is visibly
/// wrong rather than accidentally close.
pub const CONTROL_MINIMUM: f64 = 1e-2;
/// Floor for relative comparisons against a near-zero reference magnitude.
const NORM_FLOOR: f64 = 1e-7;
/// Floor for the per-element relative diagnostic.
const RELATIVE_FLOOR: f64 = 1e-8;

/// Semantic errors of the neck operator itself.
#[derive(Debug, thiserror::Error)]
pub enum NeckError {
    #[error("neck parameter `{name}`: {problem}")]
    /// A required checkpoint tensor is missing, or has a shape the model cannot use.
    /// A required checkpoint tensor is missing, or has a shape the model cannot use.
    /// A required checkpoint tensor is missing, or has a shape the model cannot use.
    Parameter {
        /// The checkpoint or parameter name involved.
        name: String,
        /// A human-readable statement of what is wrong.
        problem: String,
    },
    #[error("neck tensor {context}: expected {expected:?}, found {found:?}")]
    /// A tensor has a shape the neck or head contract does not allow.
    Shape {
        /// What was being checked when the failure occurred.
        context: String,
        /// The shape or extent the contract requires.
        expected: Vec<usize>,
        /// The shape or extent that was supplied.
        found: Vec<usize>,
    },
    #[error("neck pointwise projection: {0}")]
    /// The checkpoint or parameter name involved.
    Projection(#[from] anyhow::Error),
    #[error("neck checkpoint: {0}")]
    /// The checkpoint file could not be opened or read as safetensors.
    Checkpoint(String),
    #[error("neck checkpoint {path}: {source}")]
    /// A file could not be read or written.
    Io {
        /// The filesystem path involved.
        path: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: std::io::Error,
    },
    #[error("neck fixture: {0}")]
    /// A reference fixture is missing a field or has an unexpected shape.
    Fixture(String),
}

/// Result of a neck operator.
pub type NeckResult<T> = std::result::Result<T, NeckError>;

/// Checkpoint names of the three skip/encoder projections, in application order.
pub const PROJECT_NAMES: [&str; 3] = [
    "dense/coarse/kernel",
    "dense/mid/kernel",
    "dense/fine/kernel",
];
/// Checkpoint names of the five channel-norm scales.
pub const NORM_NAMES: [&str; 5] = [
    "dense/neck_norm/scale",
    "dense/block_norm_0/scale",
    "dense/block_norm_1/scale",
    "dense/block_norm_2/scale",
    "dense/final_norm/scale",
];
/// Checkpoint names of the four depthwise kernels.
pub const DW_NAMES: [&str; 4] = ["dense/neck_dw", "dense/dw_0", "dense/dw_1", "dense/dw_2"];
/// Checkpoint names of the four pointwise kernels that follow them.
pub const PW_NAMES: [&str; 4] = [
    "dense/neck_pw/kernel",
    "dense/pw_0/kernel",
    "dense/pw_1/kernel",
    "dense/pw_2/kernel",
];
/// Checkpoint names of the raw head.
pub const HEAD_NAMES: [&str; 2] = ["dense/out/kernel", "dense/bias"];
/// Exact projection shapes, `[in, out]`.
pub const PROJECT_SHAPES: [[usize; 2]; 3] = [[512, 128], [256, 128], [128, 128]];
/// Exact channel-norm scale shapes.
pub const NORM_SHAPES: [[usize; 1]; 5] = [[128]; 5];
/// Exact depthwise shapes, HW1C.
pub const DW_SHAPES: [[usize; 4]; 4] = [[3, 3, 1, 128]; 4];
/// Exact pointwise kernel shapes.
pub const PW_SHAPES: [[usize; 2]; 4] = [[128, 128]; 4];
/// Exact raw-head projection shape.
pub const HEAD_OUT_SHAPE: [usize; 2] = [128, 10];
/// Exact raw-head bias shape.
pub const HEAD_BIAS_SHAPE: [usize; 1] = [10];

// The named widths and the exact checkpoint shapes are one fact; a mismatch is a compile error.
const _: () = {
    assert!(MODEL_CHANNELS == PROJECT_SHAPES[0][0] && PROJECT_SHAPES[0][0] == 512);
    assert!(MID_CHANNELS == PROJECT_SHAPES[1][0]);
    assert!(NECK_CHANNELS == PROJECT_SHAPES[2][0] && PROJECT_SHAPES[2][1] == NECK_CHANNELS);
    assert!(NECK_CHANNELS == HEAD_OUT_SHAPE[0]);
    assert!(HEAD_CHANNELS == HEAD_OUT_SHAPE[1] && HEAD_BIAS_SHAPE[0] == HEAD_CHANNELS);
    assert!(DEPTHWISE_KERNEL == DW_SHAPES[0][0] && DEPTHWISE_KERNEL == DW_SHAPES[0][1]);
    assert!(DW_SHAPES[0][2] == 1 && DW_SHAPES[0][3] == NECK_CHANNELS);
    assert!(PW_SHAPES[0][0] == NECK_CHANNELS && PW_SHAPES[0][1] == NECK_CHANNELS);
};

/// Every neck and head tensor with its exact checkpoint shape.
pub fn parameter_shapes() -> Vec<(&'static str, Vec<usize>)> {
    let mut out: Vec<(&'static str, Vec<usize>)> = Vec::new();
    for (name, shape) in PROJECT_NAMES.iter().zip(PROJECT_SHAPES) {
        out.push((name, shape.to_vec()));
    }
    for (name, shape) in NORM_NAMES.iter().zip(NORM_SHAPES) {
        out.push((name, shape.to_vec()));
    }
    for (name, shape) in DW_NAMES.iter().zip(DW_SHAPES) {
        out.push((name, shape.to_vec()));
    }
    for (name, shape) in PW_NAMES.iter().zip(PW_SHAPES) {
        out.push((name, shape.to_vec()));
    }
    out.push((HEAD_NAMES[0], HEAD_OUT_SHAPE.to_vec()));
    out.push((HEAD_NAMES[1], HEAD_BIAS_SHAPE.to_vec()));
    out
}

/// The eighteen neck and raw-head tensors of the public checkpoint.
///
/// Arrays follow application order: `project` is coarse, mid, fine; `norm` is the neck
/// norm followed by the three block norms and the final norm; `dw`/`pw` are the neck
/// residual pair followed by the three block residual pairs.
#[derive(Debug)]
pub struct NeckParams<C: Backend> {
    /// The three projection stages, each HWIO in the checkpoint and permuted before use.
    pub project: [Tensor<C, 2>; 3],
    /// The five channel scales, one per stage boundary.
    pub norm: [Tensor<C, 1>; 5],
    /// Depthwise weights for the four stages.
    pub dw: [Tensor<C, 4>; 4],
    /// Pointwise kernels for the four stages.
    pub pw: [Tensor<C, 2>; 4],
    /// Raw detection head output projection.
    pub head_out: Tensor<C, 2>,
    /// Raw detection head bias.
    pub head_bias: Tensor<C, 1>,
}

/// Decode one stored safetensors tensor into little-endian `f32` weights.
///
/// This is the narrow optional FP16 storage boundary shared by the encoder and
/// neck loaders. `F32` bytes are read verbatim. `F16` bytes are decoded as
/// IEEE-754 binary16 and widened exactly to `f32`: signed zeros, subnormals,
/// normals and the maximum finite magnitude (`65504`) are preserved, while
/// non-finite encodings (Inf/NaN) fail instead of entering arithmetic. Any
/// other dtype, or a byte count that is not a whole number of values, is
/// refused. Arithmetic remains `f32`; this is storage width only.
pub(crate) fn decode_stored_f32(
    dtype: Dtype,
    bytes: &[u8],
) -> std::result::Result<Vec<f32>, String> {
    let width = match dtype {
        Dtype::F32 => 4,
        Dtype::F16 => 2,
        other => {
            return Err(format!(
                "unsupported stored dtype {other:?}; expected F32 or F16"
            ));
        }
    };
    if !bytes.len().is_multiple_of(width) {
        return Err(format!(
            "stored {} bytes are not a multiple of {width} bytes per {dtype:?} value",
            bytes.len()
        ));
    }
    if dtype == Dtype::F32 {
        return Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect());
    }
    let mut values = Vec::with_capacity(bytes.len() / 2);
    for (index, b) in bytes.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([b[0], b[1]]);
        let half = f16::from_bits(bits);
        if !half.is_finite() {
            return Err(format!(
                "stored F16 value at index {index} is nonfinite (bits 0x{bits:04x})"
            ));
        }
        values.push(half.to_f32());
    }
    Ok(values)
}

fn load<C: Backend, const D: usize>(
    archive: &SafeTensors<'_>,
    name: &str,
    expected: [usize; D],
    device: &C::Device,
) -> NeckResult<Tensor<C, D>> {
    let view = archive.tensor(name).map_err(|e| NeckError::Parameter {
        name: name.to_owned(),
        problem: format!("absent from checkpoint ({e:?})"),
    })?;
    if !matches!(view.dtype(), Dtype::F32 | Dtype::F16) {
        return Err(NeckError::Parameter {
            name: name.to_owned(),
            problem: format!("dtype {:?}, expected F32 or F16", view.dtype()),
        });
    }
    if view.shape() != expected.as_slice() {
        return Err(NeckError::Shape {
            context: name.to_owned(),
            expected: expected.to_vec(),
            found: view.shape().to_vec(),
        });
    }
    let data =
        decode_stored_f32(view.dtype(), view.data()).map_err(|problem| NeckError::Parameter {
            name: name.to_owned(),
            problem,
        })?;
    let want = expected.iter().product::<usize>();
    if data.len() != want {
        return Err(NeckError::Parameter {
            name: name.to_owned(),
            problem: format!("{} values, {want} expected", data.len()),
        });
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err(NeckError::Parameter {
            name: name.to_owned(),
            problem: "nonfinite weights".to_owned(),
        });
    }
    Ok(Tensor::from_data(TensorData::new(data, expected), device).require_grad())
}

impl<C: Backend> NeckParams<C> {
    /// Load the eighteen tensors by exact name and exact shape.
    ///
    /// Stored weights may be `F32` (read verbatim) or IEEE binary16 `F16`
    /// (widened to `f32` at load); arithmetic stays `f32`. Fails closed on a
    /// missing tensor, any other stored dtype, a wrong shape, a wrong element
    /// count or a non-finite weight. Every parameter is marked for gradients.
    pub fn from_bytes(bytes: &[u8], device: &C::Device) -> NeckResult<Self> {
        let archive =
            SafeTensors::deserialize(bytes).map_err(|e| NeckError::Checkpoint(format!("{e:?}")))?;
        let project = [
            load::<C, 2>(&archive, PROJECT_NAMES[0], PROJECT_SHAPES[0], device)?,
            load::<C, 2>(&archive, PROJECT_NAMES[1], PROJECT_SHAPES[1], device)?,
            load::<C, 2>(&archive, PROJECT_NAMES[2], PROJECT_SHAPES[2], device)?,
        ];
        let norm = [
            load::<C, 1>(&archive, NORM_NAMES[0], NORM_SHAPES[0], device)?,
            load::<C, 1>(&archive, NORM_NAMES[1], NORM_SHAPES[1], device)?,
            load::<C, 1>(&archive, NORM_NAMES[2], NORM_SHAPES[2], device)?,
            load::<C, 1>(&archive, NORM_NAMES[3], NORM_SHAPES[3], device)?,
            load::<C, 1>(&archive, NORM_NAMES[4], NORM_SHAPES[4], device)?,
        ];
        let dw = [
            load::<C, 4>(&archive, DW_NAMES[0], DW_SHAPES[0], device)?,
            load::<C, 4>(&archive, DW_NAMES[1], DW_SHAPES[1], device)?,
            load::<C, 4>(&archive, DW_NAMES[2], DW_SHAPES[2], device)?,
            load::<C, 4>(&archive, DW_NAMES[3], DW_SHAPES[3], device)?,
        ];
        let pw = [
            load::<C, 2>(&archive, PW_NAMES[0], PW_SHAPES[0], device)?,
            load::<C, 2>(&archive, PW_NAMES[1], PW_SHAPES[1], device)?,
            load::<C, 2>(&archive, PW_NAMES[2], PW_SHAPES[2], device)?,
            load::<C, 2>(&archive, PW_NAMES[3], PW_SHAPES[3], device)?,
        ];
        let head_out = load::<C, 2>(&archive, HEAD_NAMES[0], HEAD_OUT_SHAPE, device)?;
        let head_bias = load::<C, 1>(&archive, HEAD_NAMES[1], HEAD_BIAS_SHAPE, device)?;
        Ok(Self {
            project,
            norm,
            dw,
            pw,
            head_out,
            head_bias,
        })
    }

    /// Load from a safetensors checkpoint on disk.
    pub fn from_checkpoint(path: &Path, device: &C::Device) -> NeckResult<Self> {
        let bytes = std::fs::read(path).map_err(|source| NeckError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::from_bytes(&bytes, device)
    }

    /// Every parameter element count, for reporting.
    pub fn elements(&self) -> usize {
        parameter_shapes()
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum()
    }

    /// Channel width the neck operates on, taken from the loaded weights.
    pub fn channels(&self) -> usize {
        self.dw[0].dims()[3]
    }
}

impl<C: AutodiffBackend> NeckParams<C> {
    /// One plain SGD step over all eighteen neck and raw-head tensors.
    ///
    /// Each parameter is renewed as `(t - grad * lr).detach().require_grad()`, the same explicit
    /// leaf renewal [`crate::encoder::Encoder::step_sgd`] performs. Subtracting from a tracked
    /// tensor yields a *non-leaf* node, and a non-leaf node has no gradient of its own, so a
    /// second `backward()` after an un-renewed update would silently find nothing. Renewing the
    /// leaf is what keeps every parameter in the graph across repeated steps; the test
    /// `sgd_steps_renew_all_eighteen_leaves_across_three_steps` asserts exactly that.
    ///
    /// Returns the per-tensor gradient L2 norm **before** the step, keyed by checkpoint name in
    /// [`parameter_shapes`] order, so a caller can clip the step, log the norms or assert gradient
    /// presence without touching gradients twice. Nothing here selects a learning rate, clips or
    /// accumulates: the caller owns all of those decisions.
    ///
    /// Fails closed. A missing gradient, a non-finite gradient norm or a non-positive learning
    /// rate is a typed [`NeckError::Parameter`] and no parameter is written, so a partially
    /// updated state cannot escape.
    // The operator probe (the neck probe example) compiles this file with `#[path]` as
    // a *private* module, where a `pub` item that nothing there calls is dead code. The training
    // driver reaches this through the library instead.
    #[allow(dead_code)]
    pub fn step_sgd(&mut self, grads: &C::Gradients, lr: f64) -> NeckResult<BTreeMap<String, f64>> {
        /// `(t - grad * lr).detach().require_grad()` and the gradient L2 norm, for one parameter.
        fn renew<B: AutodiffBackend, const D: usize>(
            tensor: &Tensor<B, D>,
            grads: &B::Gradients,
            lr: f64,
            name: &str,
        ) -> NeckResult<(Tensor<B, D>, f64)> {
            use burn::tensor::ElementConversion;
            let grad = tensor.grad(grads).ok_or_else(|| NeckError::Parameter {
                name: name.to_owned(),
                problem: "gradient absent from the backward pass".to_owned(),
            })?;
            let norm = grad
                .clone()
                .powf_scalar(2.)
                .sum()
                .sqrt()
                .into_scalar()
                .elem::<f64>();
            if !norm.is_finite() {
                return Err(NeckError::Parameter {
                    name: name.to_owned(),
                    problem: format!("non-finite gradient norm {norm}"),
                });
            }
            let next = (tensor.clone() - Tensor::<B, D>::from_inner(grad) * lr)
                .detach()
                .require_grad();
            Ok((next, norm))
        }

        /// [`renew`] over one parameter array, collecting the norms into `norms`.
        fn renew_all<B: AutodiffBackend, const D: usize, const N: usize>(
            tensors: &[Tensor<B, D>; N],
            grads: &B::Gradients,
            lr: f64,
            names: &[&str; N],
            norms: &mut BTreeMap<String, f64>,
        ) -> NeckResult<[Tensor<B, D>; N]> {
            let mut updated: Vec<Tensor<B, D>> = Vec::with_capacity(N);
            for (tensor, name) in tensors.iter().zip(names.iter()) {
                let (next, norm) = renew::<B, D>(tensor, grads, lr, name)?;
                norms.insert((*name).to_owned(), norm);
                updated.push(next);
            }
            updated.try_into().map_err(|_| NeckError::Parameter {
                name: names[0].to_owned(),
                problem: "neck parameter array length changed".to_owned(),
            })
        }

        if !lr.is_finite() || lr <= 0.0 {
            return Err(NeckError::Parameter {
                name: "learning rate".to_owned(),
                problem: format!("{lr} must be finite and positive"),
            });
        }
        let mut norms: BTreeMap<String, f64> = BTreeMap::new();
        let project = renew_all::<C, 2, 3>(&self.project, grads, lr, &PROJECT_NAMES, &mut norms)?;
        let norm = renew_all::<C, 1, 5>(&self.norm, grads, lr, &NORM_NAMES, &mut norms)?;
        let dw = renew_all::<C, 4, 4>(&self.dw, grads, lr, &DW_NAMES, &mut norms)?;
        let pw = renew_all::<C, 2, 4>(&self.pw, grads, lr, &PW_NAMES, &mut norms)?;
        let (head_out, head_out_norm) = renew::<C, 2>(&self.head_out, grads, lr, HEAD_NAMES[0])?;
        norms.insert(HEAD_NAMES[0].to_owned(), head_out_norm);
        let (head_bias, head_bias_norm) = renew::<C, 1>(&self.head_bias, grads, lr, HEAD_NAMES[1])?;
        norms.insert(HEAD_NAMES[1].to_owned(), head_bias_norm);
        self.project = project;
        self.norm = norm;
        self.dw = dw;
        self.pw = pw;
        self.head_out = head_out;
        self.head_bias = head_bias;
        Ok(norms)
    }
}

/// `pw`: pointwise channel mixing, the reference's `(x.permute(0,2,3,1) @ k).permute(0,3,1,2)`.
///
/// Delegates to the verified stem primitive so there is exactly one implementation of this
/// operator in the workspace.
pub fn pw<C: Backend>(x: Tensor<C, 4>, kernel: Tensor<C, 2>) -> NeckResult<Tensor<C, 4>> {
    stem_pw(x, kernel).map_err(NeckError::Projection)
}

/// Nearest-neighbour upsample by an integer factor.
///
/// `F.interpolate(..., scale_factor=f, mode="nearest")` maps output index `o` to input
/// index `o / f` (floor), so replicating each input element `f` times along each spatial
/// axis is the same function. Implemented as reshape to unit axes, `repeat_dim`, reshape
/// back: `[b,c,h,1,w,1] -> [b,c,h,f,w,f] -> [b,c,h*f,w*f]`, which is row-major exact.
pub fn nearest_upsample<C: Backend>(x: Tensor<C, 4>, factor: usize) -> NeckResult<Tensor<C, 4>> {
    if factor == 0 {
        return Err(NeckError::Shape {
            context: "nearest upsample factor".to_owned(),
            expected: vec![1],
            found: vec![0],
        });
    }
    let [batch, channels, height, width] = x.dims();
    let unit: Tensor<C, 6> = x.reshape([batch, channels, height, 1, width, 1]);
    let repeated = unit.repeat_dim(3, factor).repeat_dim(5, factor);
    Ok(repeated.reshape([batch, channels, height * factor, width * factor]))
}

/// `Mirage.res_block`: `m * (F + pw(dwconv(silu(cnorm(F, norm)), dw), pwk))`.
pub fn res_block<C: Backend>(
    input: Tensor<C, 4>,
    norm_scale: Tensor<C, 1>,
    dw: Tensor<C, 4>,
    pw_kernel: Tensor<C, 2>,
    mask: Tensor<C, 4>,
) -> NeckResult<Tensor<C, 4>> {
    // The residual blocks run at stride 1: only the stem downsamples.
    let inner = stem_dwconv(
        activation::silu(stem_cnorm(input.clone(), norm_scale)),
        dw,
        1,
    );
    let projected = pw(inner, pw_kernel)?;
    Ok(mask * (input + projected))
}

/// The dense neck: encoder output plus the two skip features and their masks.
///
/// `e` is `[1, side*side, 512]` (the reference's `[1,256,512]` at the 512 canvas), `s16` is
/// `[1,256,2*side,2*side]` (stride 16), `s8` is `[1,128,4*side,4*side]` (stride 8), and the
/// output is `[1,128,4*side,4*side]` — `[1,128,64,64]` at the original canvas.
///
/// `side` is read from `s16`, so the reference's hardcoded 16 becomes whatever the actual
/// stride-32 grid is. This is the only deviation from the pinned source.
pub fn neck<C: Backend>(
    e: Tensor<C, 3>,
    s16: Tensor<C, 4>,
    s8: Tensor<C, 4>,
    mask16: Tensor<C, 4>,
    mask8: Tensor<C, 4>,
    params: &NeckParams<C>,
) -> NeckResult<Tensor<C, 4>> {
    let [e_batch, e_tokens, e_channels] = e.dims();
    let [s16_batch, s16_channels, s16_h, s16_w] = s16.dims();
    let [s8_batch, s8_channels, s8_h, s8_w] = s8.dims();
    let mask16_dims = mask16.dims();
    let mask8_dims = mask8.dims();
    if e_batch != 1 || s16_batch != 1 || s8_batch != 1 {
        return Err(NeckError::Shape {
            context: "neck batch".to_owned(),
            expected: vec![1],
            found: vec![e_batch, s16_batch, s8_batch],
        });
    }
    // s16 is the stride-16 map, so the stride-32 grid is half of it.
    if s16_h != s16_w || s16_h % 2 != 0 {
        return Err(NeckError::Shape {
            context: "neck stride-16 extent".to_owned(),
            expected: vec![s16_h, s16_h],
            found: vec![s16_h, s16_w],
        });
    }
    let side = s16_h / 2;
    if e_tokens != side * side {
        return Err(NeckError::Shape {
            context: "neck stride-32 grid".to_owned(),
            expected: vec![side * side, side, side],
            found: vec![e_tokens, side, side],
        });
    }
    if s8_h != 2 * s16_h || s8_w != 2 * s16_w {
        return Err(NeckError::Shape {
            context: "neck S8 extent".to_owned(),
            expected: vec![2 * s16_h, 2 * s16_w],
            found: vec![s8_h, s8_w],
        });
    }
    if mask16_dims != [1, 1, s16_h, s16_w] || mask8_dims != [1, 1, 2 * s16_h, 2 * s16_w] {
        return Err(NeckError::Shape {
            context: "neck masks".to_owned(),
            expected: vec![1, 1, s16_h, s16_w, 1, 1, 2 * s16_h, 2 * s16_w],
            found: mask16_dims
                .iter()
                .chain(mask8_dims.iter())
                .copied()
                .collect(),
        });
    }
    let [coarse_in, coarse_out] = params.project[0].dims();
    let [mid_in, mid_out] = params.project[1].dims();
    let [fine_in, fine_out] = params.project[2].dims();
    if e_channels != coarse_in || s16_channels != mid_in || s8_channels != fine_in {
        return Err(NeckError::Shape {
            context: "neck skip channels".to_owned(),
            expected: vec![coarse_in, mid_in, fine_in],
            found: vec![e_channels, s16_channels, s8_channels],
        });
    }
    if coarse_out != mid_out || coarse_out != fine_out || coarse_out != params.dw[0].dims()[3] {
        return Err(NeckError::Shape {
            context: "neck width".to_owned(),
            expected: vec![coarse_out],
            found: vec![mid_out, fine_out, params.dw[0].dims()[3]],
        });
    }
    // Eg: [1, tokens, 512] -> [1, 512, side, side]. The reference writes 16 here.
    let eg = e.swap_dims(1, 2).reshape([1, e_channels, side, side]);
    let upsampled = nearest_upsample(pw(eg, params.project[0].clone())?, 2)?;
    let t = mask16.clone() * (upsampled + pw(s16, params.project[1].clone())?);
    let t = res_block(
        t,
        params.norm[0].clone(),
        params.dw[0].clone(),
        params.pw[0].clone(),
        mask16,
    )?;
    let upsampled = nearest_upsample(t, 2)?;
    let mut d = mask8.clone() * (upsampled + pw(s8, params.project[2].clone())?);
    for i in 0..3 {
        d = res_block(
            d,
            params.norm[i + 1].clone(),
            params.dw[i + 1].clone(),
            params.pw[i + 1].clone(),
            mask8.clone(),
        )?;
    }
    Ok(mask8 * activation::silu(stem_cnorm(d, params.norm[4].clone())))
}

/// The raw output projection at the top of `Mirage.detect`.
///
/// `einsum("bchw,cd->bhwd", D, kernel)[0] + bias`, returned as `[1,H,W,10]`: the leading
/// axis is the batch axis the reference discards with `[0]`, and element order is
/// identical, so a flat comparison against the reference's `[H,W,10]` is exact.
///
/// Nothing here selects: sigmoid, 3x3 local maxima, thresholds, NMS and the 64/32 caps are
/// inference steps outside this slice.
pub fn raw_head<C: Backend>(
    d: Tensor<C, 4>,
    kernel: Tensor<C, 2>,
    bias: Tensor<C, 1>,
) -> NeckResult<Tensor<C, 4>> {
    let [batch, channels, height, width] = d.dims();
    let [kernel_in, out_channels] = kernel.dims();
    let bias_dims = bias.dims();
    if batch != 1 {
        return Err(NeckError::Shape {
            context: "raw head batch".to_owned(),
            expected: vec![1],
            found: vec![batch],
        });
    }
    if channels != kernel_in {
        return Err(NeckError::Shape {
            context: "raw head input channels".to_owned(),
            expected: vec![kernel_in],
            found: vec![channels],
        });
    }
    if bias_dims != [out_channels] {
        return Err(NeckError::Shape {
            context: "raw head bias".to_owned(),
            expected: vec![out_channels],
            found: bias_dims.to_vec(),
        });
    }
    let flat: Tensor<C, 2> = d.reshape([channels, height * width]);
    let mixed = flat.transpose().matmul(kernel);
    Ok(mixed.reshape([1, height, width, out_channels]) + bias.reshape([1, 1, 1, out_channels]))
}

/// Raw detection head bound to loaded parameters.
pub fn head<C: Backend>(d: Tensor<C, 4>, params: &NeckParams<C>) -> NeckResult<Tensor<C, 4>> {
    raw_head(d, params.head_out.clone(), params.head_bias.clone())
}

/// Deterministic gradient summary: six sampled entries plus the full norm and magnitude.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    /// A recorded statistic for one tensor.
    pub indices: Vec<usize>,
    /// A recorded statistic for one tensor.
    pub values: Vec<f32>,
    /// L2 distance between the two arrays.
    pub l2: f64,
    /// A recorded statistic for one tensor.
    pub max_abs: f64,
}

/// One fixture case: masks, inputs, outputs, loss and complete input gradients.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Non-padded height of the canvas.
    pub valid_height: usize,
    /// Non-padded width of the canvas.
    pub valid_width: usize,
    /// Declared shape of the encoder output.
    pub e_shape: Vec<usize>,
    /// Recorded encoder output E.
    pub e: Vec<f32>,
    /// Declared shape of the stride-16 feature.
    pub s16_shape: Vec<usize>,
    /// Recorded stride-16 dense feature.
    pub s16: Vec<f32>,
    /// Declared shape of the stride-8 feature.
    pub s8_shape: Vec<usize>,
    /// Recorded stride-8 dense feature.
    pub s8: Vec<f32>,
    #[allow(dead_code)]
    /// Declared shape of the stride-4 feature.
    pub s4_shape: Vec<usize>,
    /// Recorded stride-16 mask feature.
    pub mask16: Vec<f32>,
    /// Recorded stride-8 mask feature values.
    pub mask8: Vec<f32>,
    /// Declared shape of the stride-16 mask feature.
    pub mask16_shape: Vec<usize>,
    /// Declared shape of the stride-8 mask feature.
    pub mask8_shape: Vec<usize>,
    /// Declared shape of the recorded dense feature `d`.
    pub d_shape: Vec<usize>,
    /// Recorded dense encoder feature values.
    pub d: Vec<f32>,
    /// Declared shape of the raw head output.
    pub raw_shape: Vec<usize>,
    /// Recorded raw head output.
    pub raw: Vec<f32>,
    /// Recorded integer sequence `indices`.
    pub loss_d: f64,
    /// Recorded values for `values`.
    pub loss_raw: f64,
    /// L2 distance between the two arrays.
    pub loss: f64,
    /// Gradient of the loss with respect to the encoder output.
    pub input_gradient_e: Vec<f32>,
    /// Gradient with respect to the stride-16 feature.
    pub input_gradient_s16: Vec<f32>,
    /// Gradient with respect to the stride-8 feature.
    pub input_gradient_s8: Vec<f32>,
    /// Gradient summaries by parameter name.
    pub gradients: BTreeMap<String, Summary>,
}

impl Case {
    /// Mask tensor data, validated against the declared shape.
    pub fn mask(&self, eight: bool) -> NeckResult<(&[f32], [usize; 4])> {
        let (values, shape) = if eight {
            (&self.mask8, &self.mask8_shape)
        } else {
            (&self.mask16, &self.mask16_shape)
        };
        let dims: [usize; 4] = shape
            .as_slice()
            .try_into()
            .map_err(|_| NeckError::Fixture(format!("mask rank {} is not 4", shape.len())))?;
        if dims.iter().product::<usize>() != values.len() {
            return Err(NeckError::Fixture(format!(
                "mask holds {} values for shape {dims:?}",
                values.len()
            )));
        }
        Ok((values, dims))
    }
}

/// The pinned-reference fixture consumed by [`verify_parity`].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    /// Document schema version. A value this build does not know is refused rather than guessed at.
    pub schema_version: u32,
    #[allow(dead_code)]
    /// Which component this fixture covers, so a fixture cannot be used against the wrong module.
    pub component: String,
    /// Hash of the pinned reference source the expected values came from.
    pub reference_sha256: String,
    /// Pinned reference revision, recorded so the expectation is attributable to one version of the code.
    pub reference_revision: String,
    /// Hash of the checkpoint these expectations were computed against.
    pub model_sha256: String,
    #[allow(dead_code)]
    /// Framework and version that produced the expected values. A different version is a failure, not a warning, because the point is that the reference is pinned.
    pub torch_version: String,
    #[allow(dead_code)]
    /// Seed used to generate the case inputs.
    pub seed: u64,
    #[allow(dead_code)]
    /// Numeric type the expectations were recorded at.
    pub dtype: String,
    /// Canvas side in pixels.
    pub canvas: usize,
    /// The canvas side this fixture was generated at.
    pub side: usize,
    /// A recorded expectation from the pinned reference.
    pub target_d_shape: Vec<usize>,
    /// A recorded expectation from the pinned reference.
    pub target_d: Vec<f32>,
    /// A recorded expectation from the pinned reference.
    pub target_raw_shape: Vec<usize>,
    /// A recorded expectation from the pinned reference.
    pub target_raw: Vec<f32>,
    /// Declared shape of every checkpoint tensor the component uses.
    pub parameter_shapes: BTreeMap<String, Vec<usize>>,
    /// The cases, keyed by name.
    pub cases: BTreeMap<String, Case>,
    /// Why the all-ones-mask-over-masked-input configuration is not a fixture case:
    /// float32/float64 disagreement of the reference's own graph.
    pub rejected_configuration: BTreeMap<String, serde_json::Value>,
    #[allow(dead_code)]
    /// A recorded expectation from the pinned reference.
    pub adaptations: Vec<String>,
    #[allow(dead_code)]
    /// The loss definition the expected value follows, recorded because two reasonable definitions disagree in the fourth decimal.
    pub loss_definition: String,
    #[allow(dead_code)]
    /// Free-text note recorded with the fixture.
    pub note: String,
}

impl Fixture {
    /// Read and structurally validate a fixture.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let fixture: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        anyhow::ensure!(
            fixture.schema_version == 1,
            "unsupported neck fixture version"
        );
        anyhow::ensure!(
            fixture.reference_revision == "3d7967510c10fcdbca48a6ab325287ce3307d9fb"
                && fixture.reference_sha256
                    == "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62",
            "neck fixture does not come from the pinned reference revision"
        );
        anyhow::ensure!(!fixture.cases.is_empty(), "neck fixture has no cases");
        anyhow::ensure!(
            fixture.target_d_shape.iter().product::<usize>() == fixture.target_d.len()
                && fixture.target_raw_shape.iter().product::<usize>() == fixture.target_raw.len(),
            "neck fixture targets disagree with their declared shapes"
        );
        for (name, case) in &fixture.cases {
            anyhow::ensure!(
                case.e_shape.iter().product::<usize>() == case.e.len()
                    && case.s16_shape.iter().product::<usize>() == case.s16.len()
                    && case.s8_shape.iter().product::<usize>() == case.s8.len()
                    && case.d_shape.iter().product::<usize>() == case.d.len()
                    && case.raw_shape.iter().product::<usize>() == case.raw.len(),
                "case {name}: arrays disagree with their declared shapes"
            );
            anyhow::ensure!(
                case.input_gradient_e.len() == case.e.len()
                    && case.input_gradient_s16.len() == case.s16.len()
                    && case.input_gradient_s8.len() == case.s8.len(),
                "case {name}: input gradients disagree with the inputs"
            );
        }
        anyhow::ensure!(
            fixture.side == fixture.canvas / 32,
            "neck fixture side is not canvas/32"
        );
        Ok(fixture)
    }
}

/// Full-array parity evidence.
#[derive(Debug, Serialize)]
pub struct Comparison {
    /// Worst absolute difference, the binding criterion.
    pub max_absolute: f64,
    /// Mean absolute difference.
    pub mean_absolute: f64,
    /// Worst per-element `|Δ| / max(|reference|, 1e-8)`; diagnostic, unbounded near zero.
    pub max_relative: f64,
    /// L2 distance between the two arrays.
    pub l2_delta: f64,
    /// L2 norm of the reference array, used as the relative denominator.
    pub reference_l2: f64,
    /// Largest absolute value in the reference, used as the relative denominator.
    pub reference_max_absolute: f64,
    /// `max|Δ| / (RELATIVE * reference_max_absolute)`: relative-criterion headroom.
    pub relative_ratio: f64,
    /// Absolute tolerance this comparison was judged against.
    pub absolute_tolerance: f64,
    /// Observed absolute error divided by the allowed absolute error. Above 1.0 is a failure.
    pub absolute_ratio: f64,
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub passed: bool,
}

fn compare(actual: &[f32], expected: &[f32], absolute: f64) -> anyhow::Result<Comparison> {
    anyhow::ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "parity lengths differ: {} vs {}",
        actual.len(),
        expected.len()
    );
    anyhow::ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite parity values"
    );
    let mut max_absolute = 0.0f64;
    let mut sum = 0.0f64;
    let mut max_relative = 0.0f64;
    let mut delta_squares = 0.0f64;
    let mut reference_squares = 0.0f64;
    let mut reference_max = 0.0f64;
    for (a, e) in actual.iter().zip(expected) {
        let delta = (*a as f64 - *e as f64).abs();
        max_absolute = max_absolute.max(delta);
        sum += delta;
        delta_squares += delta * delta;
        max_relative = max_relative.max(delta / (*e as f64).abs().max(RELATIVE_FLOOR));
        reference_squares += (*e as f64) * (*e as f64);
        reference_max = reference_max.max((*e as f64).abs());
    }
    let l2_delta = delta_squares.sqrt();
    let reference_l2 = reference_squares.sqrt();
    let relative_ok = l2_delta <= RELATIVE * reference_l2 + NORM_FLOOR;
    let absolute_ok = max_absolute <= absolute;
    Ok(Comparison {
        max_absolute,
        mean_absolute: sum / actual.len() as f64,
        max_relative,
        l2_delta,
        reference_l2,
        reference_max_absolute: reference_max,
        relative_ratio: max_absolute / (RELATIVE * reference_max).max(f64::MIN_POSITIVE),
        absolute_tolerance: absolute,
        absolute_ratio: max_absolute / absolute,
        passed: absolute_ok && relative_ok,
    })
}

/// Parameter-gradient parity evidence: a six-entry sample plus full-tensor magnitudes.
#[derive(Debug, Serialize)]
pub struct GradientComparison {
    /// Largest absolute difference over the sampled entries.
    pub sample_max_absolute: f64,
    /// Mean absolute difference over the sampled entries.
    pub sample_mean_absolute: f64,
    /// L2 distance between the two arrays.
    pub l2: f64,
    /// L2 norm of the reference array, used as the relative denominator.
    pub reference_l2: f64,
    /// L2 distance between the two arrays.
    pub l2_absolute_error: f64,
    /// Largest absolute difference.
    pub max_absolute: f64,
    /// Largest absolute value in the reference, used as the relative denominator.
    pub reference_max_absolute: f64,
    /// Absolute tolerance this comparison was judged against.
    pub absolute_tolerance: f64,
    /// Observed absolute error divided by the allowed absolute error. Above 1.0 is a failure.
    pub absolute_ratio: f64,
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub passed: bool,
}

fn compare_gradient(actual: &[f32], expected: &Summary) -> anyhow::Result<GradientComparison> {
    anyhow::ensure!(
        expected.indices.len() == expected.values.len()
            && expected.indices.iter().all(|i| *i < actual.len()),
        "gradient sample indices are invalid"
    );
    anyhow::ensure!(
        actual.iter().all(|v| v.is_finite()) && expected.l2.is_finite(),
        "nonfinite gradient values"
    );
    let sample: Vec<f32> = expected.indices.iter().map(|i| actual[*i]).collect();
    let sample_compare = compare(&sample, &expected.values, PARAMETER_GRADIENT_ABSOLUTE)?;
    let l2 = actual
        .iter()
        .map(|v| (*v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let max_absolute = actual
        .iter()
        .map(|v| (*v as f64).abs())
        .fold(0.0f64, f64::max);
    if !l2.is_finite() || !max_absolute.is_finite() {
        anyhow::bail!("nonfinite gradient norm");
    }
    let l2_absolute_error = (l2 - expected.l2).abs();
    let norms_ok = l2_absolute_error <= RELATIVE * expected.l2 + NORM_FLOOR
        && (max_absolute - expected.max_abs).abs() <= RELATIVE * expected.max_abs + NORM_FLOOR;
    Ok(GradientComparison {
        sample_max_absolute: sample_compare.max_absolute,
        sample_mean_absolute: sample_compare.mean_absolute,
        l2,
        reference_l2: expected.l2,
        l2_absolute_error,
        max_absolute,
        reference_max_absolute: expected.max_abs,
        absolute_tolerance: PARAMETER_GRADIENT_ABSOLUTE,
        absolute_ratio: sample_compare.max_absolute / PARAMETER_GRADIENT_ABSOLUTE,
        passed: sample_compare.passed && norms_ok,
    })
}

fn values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> anyhow::Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}

fn from_rank<const M: usize>(shape: &[usize]) -> anyhow::Result<[usize; M]> {
    shape.try_into().map_err(|_| {
        anyhow::anyhow!(
            "fixture shape {shape:?} has rank {}, expected {M}",
            shape.len()
        )
    })
}

/// Forward and backward parity of the neck and the raw head against the fixture.
///
/// Every full output array (D, raw logits, the three input gradients, the scalar loss) is
/// compared element-wise, and every one of the eighteen parameters is compared on a
/// deterministic six-entry sample plus its complete L2 norm and max magnitude. Returns the
/// machine-readable evidence; the caller decides what to do with `passed`.
pub fn verify_parity(
    fixture_path: &Path,
    checkpoint_path: &Path,
) -> anyhow::Result<serde_json::Value> {
    use burn::backend::{Autodiff, NdArray};
    type B = Autodiff<NdArray<f32>>;
    let started = std::time::Instant::now();
    let fixture = Fixture::load(fixture_path)?;
    anyhow::ensure!(
        paramend_sha256(&std::fs::read(checkpoint_path)?) == fixture.model_sha256,
        "neck checkpoint hash differs from the fixture"
    );
    let declared: BTreeMap<String, Vec<usize>> = parameter_shapes()
        .into_iter()
        .map(|(name, shape)| (name.to_owned(), shape))
        .collect();
    anyhow::ensure!(
        declared == fixture.parameter_shapes,
        "fixture parameter shapes differ from the module's exact shapes"
    );
    let device = Default::default();
    let params = NeckParams::<B>::from_checkpoint(checkpoint_path, &device)?;
    anyhow::ensure!(
        params.channels() == NECK_CHANNELS,
        "loaded neck width is not {NECK_CHANNELS}"
    );
    let target_d_shape = from_rank::<4>(&fixture.target_d_shape)?;
    let target_raw_shape = from_rank::<4>(&fixture.target_raw_shape)?;
    let target_d = Tensor::<B, 4>::from_data(
        TensorData::new(fixture.target_d.clone(), target_d_shape),
        &device,
    );
    let target_raw = Tensor::<B, 4>::from_data(
        TensorData::new(fixture.target_raw.clone(), target_raw_shape),
        &device,
    );
    let mut cases = serde_json::Map::new();
    let mut passed = true;
    for (name, case) in &fixture.cases {
        let (mask16_values, mask16_shape) = case.mask(false)?;
        let (mask8_values, mask8_shape) = case.mask(true)?;
        let e = Tensor::<B, 3>::from_data(
            TensorData::new(case.e.clone(), from_rank::<3>(&case.e_shape)?),
            &device,
        )
        .require_grad();
        let s16 = Tensor::<B, 4>::from_data(
            TensorData::new(case.s16.clone(), from_rank::<4>(&case.s16_shape)?),
            &device,
        )
        .require_grad();
        let s8 = Tensor::<B, 4>::from_data(
            TensorData::new(case.s8.clone(), from_rank::<4>(&case.s8_shape)?),
            &device,
        )
        .require_grad();
        let mask16 = Tensor::<B, 4>::from_data(
            TensorData::new(mask16_values.to_vec(), mask16_shape),
            &device,
        );
        let mask8 =
            Tensor::<B, 4>::from_data(TensorData::new(mask8_values.to_vec(), mask8_shape), &device);
        let d = neck(
            e.clone(),
            s16.clone(),
            s8.clone(),
            mask16,
            mask8.clone(),
            &params,
        )?;
        let raw = head(d.clone(), &params)?;
        anyhow::ensure!(
            d.dims().as_slice() == case.d_shape.as_slice(),
            "case {name}: D shape {:?} differs from the fixture {:?}",
            d.dims(),
            case.d_shape
        );
        anyhow::ensure!(
            raw.dims().as_slice() == case.raw_shape.as_slice(),
            "case {name}: raw shape {:?} differs from the fixture {:?}",
            raw.dims(),
            case.raw_shape
        );
        let forward = compare(&values(d.clone())?, &case.d, FORWARD_ABSOLUTE)?;
        let head_comparison = compare(&values(raw.clone())?, &case.raw, FORWARD_ABSOLUTE)?;
        let loss =
            (d.clone() * target_d.clone()).mean() + (raw.clone() * target_raw.clone()).mean();
        let loss_d = (d.clone() * target_d.clone()).mean();
        let loss_raw = (raw.clone() * target_raw.clone()).mean();
        let scalar = loss.clone().into_scalar() as f64;
        let scalar_d = loss_d.clone().into_scalar() as f64;
        let scalar_raw = loss_raw.clone().into_scalar() as f64;
        let loss_error = (scalar - case.loss).abs();
        let loss_d_error = (scalar_d - case.loss_d).abs();
        let loss_raw_error = (scalar_raw - case.loss_raw).abs();
        let grads = loss.backward();
        let input_e = compare(
            &values(
                e.grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("missing dE"))?,
            )?,
            &case.input_gradient_e,
            INPUT_GRADIENT_ABSOLUTE,
        )?;
        let input_s16 = compare(
            &values(
                s16.grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("missing dS16"))?,
            )?,
            &case.input_gradient_s16,
            INPUT_GRADIENT_ABSOLUTE,
        )?;
        let input_s8 = compare(
            &values(
                s8.grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("missing dS8"))?,
            )?,
            &case.input_gradient_s8,
            INPUT_GRADIENT_ABSOLUTE,
        )?;
        let mut parameter_gradients = serde_json::Map::new();
        let mut worst: f64 = 0.0;
        let mut record =
            |label: &str, actual: Vec<f32>, expected: &Summary| -> anyhow::Result<()> {
                let comparison = compare_gradient(&actual, expected)?;
                worst = worst.max(comparison.sample_max_absolute);
                passed &= comparison.passed;
                parameter_gradients.insert(label.to_owned(), serde_json::to_value(comparison)?);
                Ok(())
            };
        for (index, label) in PROJECT_NAMES.iter().enumerate() {
            let gradient = params.project[index]
                .grad(&grads)
                .ok_or_else(|| anyhow::anyhow!("missing gradient {label}"))?;
            let expected = case
                .gradients
                .get(*label)
                .ok_or_else(|| anyhow::anyhow!("fixture gradient {label} missing"))?;
            record(label, values(gradient)?, expected)?;
        }
        for (index, label) in NORM_NAMES.iter().enumerate() {
            let gradient = params.norm[index]
                .grad(&grads)
                .ok_or_else(|| anyhow::anyhow!("missing gradient {label}"))?;
            let expected = case
                .gradients
                .get(*label)
                .ok_or_else(|| anyhow::anyhow!("fixture gradient {label} missing"))?;
            record(label, values(gradient)?, expected)?;
        }
        for (index, label) in DW_NAMES.iter().enumerate() {
            let gradient = params.dw[index]
                .grad(&grads)
                .ok_or_else(|| anyhow::anyhow!("missing gradient {label}"))?;
            let expected = case
                .gradients
                .get(*label)
                .ok_or_else(|| anyhow::anyhow!("fixture gradient {label} missing"))?;
            record(label, values(gradient)?, expected)?;
        }
        for (index, label) in PW_NAMES.iter().enumerate() {
            let gradient = params.pw[index]
                .grad(&grads)
                .ok_or_else(|| anyhow::anyhow!("missing gradient {label}"))?;
            let expected = case
                .gradients
                .get(*label)
                .ok_or_else(|| anyhow::anyhow!("fixture gradient {label} missing"))?;
            record(label, values(gradient)?, expected)?;
        }
        let head_out = params
            .head_out
            .grad(&grads)
            .ok_or_else(|| anyhow::anyhow!("missing gradient {}", HEAD_NAMES[0]))?;
        let expected_out = case
            .gradients
            .get(HEAD_NAMES[0])
            .ok_or_else(|| anyhow::anyhow!("fixture gradient {} missing", HEAD_NAMES[0]))?;
        record(HEAD_NAMES[0], values(head_out)?, expected_out)?;
        let head_bias = params
            .head_bias
            .grad(&grads)
            .ok_or_else(|| anyhow::anyhow!("missing gradient {}", HEAD_NAMES[1]))?;
        let expected_bias = case
            .gradients
            .get(HEAD_NAMES[1])
            .ok_or_else(|| anyhow::anyhow!("fixture gradient {} missing", HEAD_NAMES[1]))?;
        record(HEAD_NAMES[1], values(head_bias)?, expected_bias)?;
        anyhow::ensure!(
            case.gradients.len() == parameter_shapes().len(),
            "case {name}: fixture covers {} of {} parameters",
            case.gradients.len(),
            parameter_shapes().len()
        );
        let case_passed = forward.passed
            && head_comparison.passed
            && input_e.passed
            && input_s16.passed
            && input_s8.passed
            && loss_error <= LOSS_ABSOLUTE
            && loss_d_error <= LOSS_ABSOLUTE
            && loss_raw_error <= LOSS_ABSOLUTE
            && parameter_gradients
                .values()
                .all(|v| v["passed"].as_bool() == Some(true));
        passed &= case_passed;
        cases.insert(
            name.clone(),
            serde_json::json!({
                "valid_extent": [case.valid_height, case.valid_width],
                "e_shape": case.e_shape,
                "s16_shape": case.s16_shape,
                "s8_shape": case.s8_shape,
                "d_shape": case.d_shape,
                "raw_shape": case.raw_shape,
                "forward": forward,
                "raw_head": head_comparison,
                "loss": {
                    "rust": scalar, "reference": case.loss, "absolute_error": loss_error,
                    "rust_d_term": scalar_d, "reference_d_term": case.loss_d,
                    "d_term_absolute_error": loss_d_error,
                    "rust_raw_term": scalar_raw, "reference_raw_term": case.loss_raw,
                    "raw_term_absolute_error": loss_raw_error,
                    "absolute_tolerance": LOSS_ABSOLUTE,
                },
                "input_gradients": {"e": input_e, "s16": input_s16, "s8": input_s8},
                "parameter_gradients": parameter_gradients,
                "worst_parameter_sample_absolute": worst,
                "passed": case_passed,
            }),
        );
    }
    Ok(serde_json::json!({
        "component": "Mirage dense neck + raw detection head",
        "backend": "Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU",
        "fixture_sha256": paramend_sha256(&std::fs::read(fixture_path)?),
        "checkpoint_sha256": fixture.model_sha256,
        "reference_sha256": fixture.reference_sha256,
        "reference_revision": fixture.reference_revision,
        "canvas": fixture.canvas,
        "side": fixture.side,
        "rejected_configuration": fixture.rejected_configuration,
        "parameter_count": parameter_shapes().len(),
        "parameter_elements": params.elements(),
        "gradient_coverage": "complete input gradients; six deterministic entries plus full L2 norm and max magnitude for each of the 18 parameters",
        "tolerances": {
            "forward_absolute": FORWARD_ABSOLUTE,
            "input_gradient_absolute": INPUT_GRADIENT_ABSOLUTE,
            "parameter_gradient_absolute": PARAMETER_GRADIENT_ABSOLUTE,
            "relative": RELATIVE,
            "norm_floor": NORM_FLOOR,
            "loss_absolute": LOSS_ABSOLUTE,
        },
        "cases": cases,
        "seconds": started.elapsed().as_secs_f64(),
        "passed": passed,
    }))
}

/// SHA-256 of a byte slice, lowercase hex.
pub fn paramend_sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, NdArray};

    type B = NdArray<f32>;
    /// Gradients only exist on an autodiff backend.
    type A = Autodiff<NdArray<f32>>;

    fn values_nd<const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
        tensor
            .into_data()
            .as_slice::<f32>()
            .map(<[f32]>::to_vec)
            .unwrap_or_default()
    }

    #[test]
    fn nearest_upsample_replicates_each_cell() {
        let device = Default::default();
        let x = Tensor::<B, 4>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]),
            &device,
        );
        let y = values_nd(nearest_upsample(x, 2).unwrap_or_else(|_| panic!("upsample failed")));
        assert_eq!(
            y,
            vec![
                1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0
            ]
        );
    }

    #[test]
    fn nearest_upsample_rejects_zero_factor() {
        let device = Default::default();
        let x = Tensor::<B, 4>::ones([1, 1, 2, 2], &device);
        assert!(nearest_upsample(x, 0).is_err());
    }

    #[test]
    fn parameter_table_has_eighteen_exact_entries() {
        let shapes = parameter_shapes();
        assert_eq!(shapes.len(), 18);
        assert_eq!(
            shapes
                .iter()
                .map(|(_, s)| s.iter().product::<usize>())
                .sum::<usize>(),
            186_762
        );
        assert_eq!(shapes[0].1, vec![512, 128]);
        assert_eq!(shapes[9].1, vec![3, 3, 1, 128]);
        assert_eq!(shapes[16].1, vec![128, 10]);
        assert_eq!(shapes[17].1, vec![10]);
    }

    #[test]
    fn zero_masks_produce_zero_dense_features() {
        let device = Default::default();
        let params = NeckParams::<B> {
            project: [
                Tensor::zeros([512, 128], &device),
                Tensor::zeros([256, 128], &device),
                Tensor::zeros([128, 128], &device),
            ],
            norm: std::array::from_fn(|_| Tensor::zeros([128], &device)),
            dw: std::array::from_fn(|_| Tensor::zeros([3, 3, 1, 128], &device)),
            pw: std::array::from_fn(|_| Tensor::zeros([128, 128], &device)),
            head_out: Tensor::zeros([128, 10], &device),
            head_bias: Tensor::zeros([10], &device),
        };
        let e = Tensor::<B, 3>::ones([1, 4, 512], &device);
        let s16 = Tensor::<B, 4>::ones([1, 256, 4, 4], &device);
        let s8 = Tensor::<B, 4>::ones([1, 128, 8, 8], &device);
        let mask16 = Tensor::<B, 4>::zeros([1, 1, 4, 4], &device);
        let mask8 = Tensor::<B, 4>::zeros([1, 1, 8, 8], &device);
        let d = neck(e, s16, s8, mask16, mask8, &params).unwrap_or_else(|_| panic!("neck failed"));
        assert_eq!(values_nd(d.clone()), vec![0.0f32; 128 * 8 * 8]);
        let raw = head(d, &params).unwrap_or_else(|_| panic!("head failed"));
        assert_eq!(values_nd(raw), vec![0.0f32; 8 * 8 * 10]);
    }

    #[test]
    fn raw_head_adds_the_bias_and_rejects_a_bad_bias() {
        let device = Default::default();
        let d = Tensor::<B, 4>::zeros([1, 128, 2, 2], &device);
        let kernel = Tensor::<B, 2>::zeros([128, 10], &device);
        let bias = Tensor::<B, 1>::ones([10], &device);
        let raw = raw_head(d.clone(), kernel, bias).unwrap_or_else(|_| panic!("head failed"));
        assert_eq!(values_nd(raw), vec![1.0f32; 2 * 2 * 10]);
        let wrong = Tensor::<B, 1>::ones([9], &device);
        assert!(raw_head(d, Tensor::<B, 2>::zeros([128, 10], &device), wrong).is_err());
    }

    #[test]
    fn inconsistent_skip_extent_is_rejected() {
        let device = Default::default();
        let params = NeckParams::<B> {
            project: [
                Tensor::zeros([512, 128], &device),
                Tensor::zeros([256, 128], &device),
                Tensor::zeros([128, 128], &device),
            ],
            norm: std::array::from_fn(|_| Tensor::zeros([128], &device)),
            dw: std::array::from_fn(|_| Tensor::zeros([3, 3, 1, 128], &device)),
            pw: std::array::from_fn(|_| Tensor::zeros([128, 128], &device)),
            head_out: Tensor::zeros([128, 10], &device),
            head_bias: Tensor::zeros([10], &device),
        };
        let e = Tensor::<B, 3>::ones([1, 4, 512], &device);
        let s16 = Tensor::<B, 4>::ones([1, 256, 4, 4], &device);
        // S8 must be twice the stride-16 extent; hand it the stride-16 extent instead.
        let s8 = Tensor::<B, 4>::ones([1, 128, 4, 4], &device);
        let mask16 = Tensor::<B, 4>::ones([1, 1, 4, 4], &device);
        let mask8 = Tensor::<B, 4>::ones([1, 1, 8, 8], &device);
        assert!(neck(e, s16, s8, mask16, mask8, &params).is_err());
    }

    /// `flat` for the leaf format `step_sgd` reads: element order of the underlying storage.
    fn flat<const D: usize>(tensor: &Tensor<A, D>) -> Vec<f32> {
        tensor
            .clone()
            .into_data()
            .as_slice::<f32>()
            .map(<[f32]>::to_vec)
            .unwrap_or_default()
    }

    /// The eighteen tensors flattened in [`parameter_shapes`] order, with their checkpoint names.
    fn snapshot(params: &NeckParams<A>) -> Vec<(&'static str, Vec<f32>)> {
        parameter_shapes()
            .into_iter()
            .enumerate()
            .map(|(index, (name, _))| {
                let values = match index {
                    0..=2 => flat(&params.project[index]),
                    3..=7 => flat(&params.norm[index - 3]),
                    8..=11 => flat(&params.dw[index - 8]),
                    12..=15 => flat(&params.pw[index - 12]),
                    16 => flat(&params.head_out),
                    _ => flat(&params.head_bias),
                };
                (name, values)
            })
            .collect()
    }

    /// A deterministic, non-zero leaf: the same values on every run and every platform.
    fn seeded<const D: usize>(shape: [usize; D], device: &<A as Backend>::Device) -> Tensor<A, D> {
        let elements = shape.iter().product::<usize>();
        let values = (0..elements)
            .map(|index| ((index as f32 + 1.0) * 0.618_034).sin() * 0.08)
            .collect::<Vec<f32>>();
        Tensor::from_data(TensorData::new(values, shape), device).require_grad()
    }

    /// The same deterministic stream as a plain input, without a gradient of its own.
    fn input<const D: usize>(shape: [usize; D], device: &<A as Backend>::Device) -> Tensor<A, D> {
        let elements = shape.iter().product::<usize>();
        let values = (0..elements)
            .map(|index| ((index as f32 + 1.0) * 1.234_567).cos())
            .collect::<Vec<f32>>();
        Tensor::from_data(TensorData::new(values, shape), device)
    }

    /// `step_sgd` must renew every leaf, not just compute a new value: after each step the updated
    /// parameter has to be a graph root again, or the next `backward()` returns no gradient for it.
    /// All eighteen tensors move (there are no frozen neck parameters) and a fourth forward pass
    /// still finds a gradient on every one of them.
    #[test]
    fn sgd_steps_renew_all_eighteen_leaves_across_three_steps() {
        use burn::tensor::ElementConversion;
        let device = Default::default();
        let mut params = NeckParams::<A> {
            project: [
                seeded([512, 128], &device),
                seeded([256, 128], &device),
                seeded([128, 128], &device),
            ],
            norm: std::array::from_fn(|_| seeded([128], &device)),
            dw: std::array::from_fn(|_| seeded([3, 3, 1, 128], &device)),
            pw: std::array::from_fn(|_| seeded([128, 128], &device)),
            head_out: seeded([128, 10], &device),
            head_bias: seeded([10], &device),
        };
        let e = input([1, 4, 512], &device);
        let s16 = input([1, 256, 4, 4], &device);
        let s8 = input([1, 128, 8, 8], &device);
        let mask16 = Tensor::<A, 4>::ones([1, 1, 4, 4], &device);
        let mask8 = Tensor::<A, 4>::ones([1, 1, 8, 8], &device);
        let forward = |params: &NeckParams<A>| -> Tensor<A, 1> {
            let d = neck(
                e.clone(),
                s16.clone(),
                s8.clone(),
                mask16.clone(),
                mask8.clone(),
                params,
            )
            .unwrap_or_else(|error| panic!("neck forward: {error}"));
            assert_eq!(d.dims(), [1, 128, 8, 8], "neck output extent");
            let raw = head(d, params).unwrap_or_else(|error| panic!("raw head: {error}"));
            assert_eq!(raw.dims(), [1, 8, 8, 10], "raw head extent");
            raw.powf_scalar(2.0).sum()
        };
        let before = snapshot(&params);
        assert_eq!(before.len(), 18, "eighteen neck and head tensors");
        for step in 1..=3 {
            let loss = forward(&params);
            let value: f32 = loss.clone().into_scalar().elem();
            assert!(
                value.is_finite() && value > 0.0,
                "step {step}: loss {value}"
            );
            let grads = loss.backward();
            let norms = params
                .step_sgd(&grads, 0.05)
                .unwrap_or_else(|error| panic!("step {step}: {error}"));
            assert_eq!(norms.len(), 18, "step {step}: updated tensor count");
            for (name, norm) in &norms {
                assert!(
                    norm.is_finite() && *norm > 0.0,
                    "step {step}: {name} gradient norm {norm}"
                );
            }
        }
        let after = snapshot(&params);
        for ((name, start), (_, end)) in before.iter().zip(after.iter()) {
            let moved = start
                .iter()
                .zip(end)
                .map(|(a, b)| f64::from((a - b).abs()))
                .fold(0f64, f64::max);
            assert!(moved > 0.0, "{name} did not move across three steps");
        }
        // The renewal is the point: a fresh backward after three updates must still see every
        // parameter as a graph root with its own gradient.
        let loss = forward(&params);
        let grads = loss.backward();
        assert!(
            params.project.iter().all(|t| t.grad(&grads).is_some()),
            "project gradient lost after the updates"
        );
        assert!(
            params.norm.iter().all(|t| t.grad(&grads).is_some()),
            "norm gradient lost after the updates"
        );
        assert!(
            params.dw.iter().all(|t| t.grad(&grads).is_some()),
            "depthwise gradient lost after the updates"
        );
        assert!(
            params.pw.iter().all(|t| t.grad(&grads).is_some()),
            "pointwise gradient lost after the updates"
        );
        assert!(params.head_out.grad(&grads).is_some(), "head kernel");
        assert!(params.head_bias.grad(&grads).is_some(), "head bias");
    }

    fn widen_half_reference(bits: u16) -> f32 {
        let sign = (bits >> 15) & 1;
        let exponent = i32::from((bits >> 10) & 0x1f);
        let fraction = f64::from(bits & 0x03ff);
        let magnitude = if exponent == 0 {
            fraction * 2f64.powi(-24)
        } else {
            (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15)
        };
        let value = magnitude as f32;
        if sign == 1 { -value } else { value }
    }

    fn deterministic_neck_storage(
        shapes: &[(&'static str, Vec<usize>)],
    ) -> BTreeMap<String, (Vec<f32>, Vec<u16>)> {
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        shapes
            .iter()
            .map(|(name, shape)| {
                let count = shape.iter().product::<usize>();
                let mut bits = Vec::with_capacity(count);
                for _ in 0..count {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let sign = ((state >> 63) as u16) << 15;
                    let selector = (state >> 56) & 0x3f;
                    let mantissa = ((state >> 32) as u16) & 0x03ff;
                    let raw = if selector < 2 {
                        sign
                    } else if selector < 4 {
                        sign | 1 | (mantissa & 0x0003)
                    } else {
                        let exponent = 7 + (((state >> 48) as u16) % 4);
                        sign | (exponent << 10) | mantissa
                    };
                    bits.push(raw);
                }
                let values = bits
                    .iter()
                    .map(|&raw| widen_half_reference(raw))
                    .collect::<Vec<f32>>();
                assert!(
                    values.iter().all(|v| v.is_finite()),
                    "{name}: nonfinite reference"
                );
                ((*name).to_owned(), (values, bits))
            })
            .collect()
    }

    type StoredTensor = (Dtype, Vec<usize>, Vec<u8>);

    fn serialize_tensors(tensors: &BTreeMap<String, StoredTensor>) -> anyhow::Result<Vec<u8>> {
        let views = tensors
            .iter()
            .map(|(name, (dtype, shape, bytes))| {
                Ok((
                    name.as_str(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes)?,
                ))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(safetensors::serialize(views, &None)?)
    }

    fn neck_maps(
        shapes: &[(&'static str, Vec<usize>)],
        storage: &BTreeMap<String, (Vec<f32>, Vec<u16>)>,
    ) -> (
        BTreeMap<String, StoredTensor>,
        BTreeMap<String, StoredTensor>,
    ) {
        let mut f32_tensors = BTreeMap::new();
        let mut f16_tensors = BTreeMap::new();
        for (name, shape) in shapes {
            let (values, bits) = &storage[*name];
            let f32_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let f16_bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            f32_tensors.insert((*name).to_owned(), (Dtype::F32, shape.clone(), f32_bytes));
            f16_tensors.insert((*name).to_owned(), (Dtype::F16, shape.clone(), f16_bytes));
        }
        (f32_tensors, f16_tensors)
    }

    fn flatten<const D: usize>(tensor: Tensor<B, D>) -> anyhow::Result<Vec<f32>> {
        tensor
            .into_data()
            .as_slice::<f32>()
            .map(<[f32]>::to_vec)
            .map_err(|error| anyhow::anyhow!("tensor data {error:?}"))
    }

    fn snapshot_params(params: &NeckParams<B>) -> anyhow::Result<Vec<(&'static str, Vec<f32>)>> {
        Ok(vec![
            (PROJECT_NAMES[0], flatten(params.project[0].clone())?),
            (PROJECT_NAMES[1], flatten(params.project[1].clone())?),
            (PROJECT_NAMES[2], flatten(params.project[2].clone())?),
            (NORM_NAMES[0], flatten(params.norm[0].clone())?),
            (NORM_NAMES[1], flatten(params.norm[1].clone())?),
            (NORM_NAMES[2], flatten(params.norm[2].clone())?),
            (NORM_NAMES[3], flatten(params.norm[3].clone())?),
            (NORM_NAMES[4], flatten(params.norm[4].clone())?),
            (DW_NAMES[0], flatten(params.dw[0].clone())?),
            (DW_NAMES[1], flatten(params.dw[1].clone())?),
            (DW_NAMES[2], flatten(params.dw[2].clone())?),
            (DW_NAMES[3], flatten(params.dw[3].clone())?),
            (PW_NAMES[0], flatten(params.pw[0].clone())?),
            (PW_NAMES[1], flatten(params.pw[1].clone())?),
            (PW_NAMES[2], flatten(params.pw[2].clone())?),
            (PW_NAMES[3], flatten(params.pw[3].clone())?),
            (HEAD_NAMES[0], flatten(params.head_out.clone())?),
            (HEAD_NAMES[1], flatten(params.head_bias.clone())?),
        ])
    }

    #[test]
    fn neck_accepts_f16_storage_equivalent_to_widened_f32() -> anyhow::Result<()> {
        let scratch = crate::test_support::scratch_root("fp16-neck")?;
        let shapes = parameter_shapes();
        let storage = deterministic_neck_storage(&shapes);
        let (f32_tensors, f16_tensors) = neck_maps(&shapes, &storage);
        let f32_path = scratch.join("neck-f32.safetensors");
        let f16_path = scratch.join("neck-f16.safetensors");
        std::fs::write(&f32_path, serialize_tensors(&f32_tensors)?)?;
        std::fs::write(&f16_path, serialize_tensors(&f16_tensors)?)?;
        let device = Default::default();
        let from_f16 = NeckParams::<B>::from_checkpoint(&f16_path, &device)?;
        let from_f32 = NeckParams::<B>::from_checkpoint(&f32_path, &device)?;
        let f16_snapshot = snapshot_params(&from_f16)?;
        let f32_snapshot = snapshot_params(&from_f32)?;
        assert_eq!(f16_snapshot.len(), 18);
        for ((name, actual), (_, expected)) in f16_snapshot.iter().zip(&f32_snapshot) {
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{name}"
            );
        }
        let e_values: Vec<f32> = (0..4 * 512)
            .map(|i| ((i as f32 + 1.0) * 0.37).sin() * 0.2)
            .collect();
        let s16_values: Vec<f32> = (0..256 * 4 * 4)
            .map(|i| ((i as f32 + 1.0) * 0.23).cos() * 0.2)
            .collect();
        let s8_values: Vec<f32> = (0..128 * 8 * 8)
            .map(|i| ((i as f32 + 1.0) * 0.31).sin() * 0.2)
            .collect();
        let e = Tensor::<B, 3>::from_data(TensorData::new(e_values, [1, 4, 512]), &device);
        let s16 = Tensor::<B, 4>::from_data(TensorData::new(s16_values, [1, 256, 4, 4]), &device);
        let s8 = Tensor::<B, 4>::from_data(TensorData::new(s8_values, [1, 128, 8, 8]), &device);
        let mask16 = Tensor::<B, 4>::ones([1, 1, 4, 4], &device);
        let mask8 = Tensor::<B, 4>::ones([1, 1, 8, 8], &device);
        let raw_f16 = head(
            neck(
                e.clone(),
                s16.clone(),
                s8.clone(),
                mask16.clone(),
                mask8.clone(),
                &from_f16,
            )?,
            &from_f16,
        )?;
        let raw_f32 = head(neck(e, s16, s8, mask16, mask8, &from_f32)?, &from_f32)?;
        let a = flatten(raw_f16)?;
        let b = flatten(raw_f32)?;
        assert!(
            a.iter().chain(&b).all(|v| v.is_finite()),
            "nonfinite raw head"
        );
        assert!(a.iter().any(|v| *v != 0.0), "raw head is identically zero");
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn neck_loader_refuses_invalid_f16_and_other_storage() -> anyhow::Result<()> {
        let shapes = parameter_shapes();
        let storage = deterministic_neck_storage(&shapes);
        let (_, f16_tensors) = neck_maps(&shapes, &storage);
        let device: <B as Backend>::Device = Default::default();
        let load_error = |tensors: &BTreeMap<String, StoredTensor>| -> String {
            let bytes = match serialize_tensors(tensors) {
                Ok(bytes) => bytes,
                Err(error) => panic!("serialize control: {error:#}"),
            };
            match NeckParams::<B>::from_bytes(&bytes, &device) {
                Ok(_) => panic!("invalid neck checkpoint loaded"),
                Err(error) => error.to_string(),
            }
        };
        let target = "dense/out/kernel";
        let bias = HEAD_NAMES[1];
        let bytes = serialize_tensors(&f16_tensors)?;
        assert!(NeckParams::<B>::from_bytes(&bytes, &device).is_ok());

        let mut bad = f16_tensors.clone();
        let (_, shape, data) = bad[target].clone();
        bad.insert(target.into(), (Dtype::BF16, shape, data));
        let error = load_error(&bad);
        assert!(
            error.contains(target)
                && error.contains("BF16")
                && error.contains("expected F32 or F16"),
            "BF16 control: {error}"
        );

        let mut bad = f16_tensors.clone();
        let (_, shape, _) = bad[bias].clone();
        bad.insert(bias.into(), (Dtype::F64, shape, vec![0u8; 10 * 8]));
        let error = load_error(&bad);
        assert!(
            error.contains(bias) && error.contains("F64") && error.contains("expected F32 or F16"),
            "F64 control: {error}"
        );

        let mut bad = f16_tensors.clone();
        let (dtype, _, data) = bad[target].clone();
        bad.insert(target.into(), (dtype, vec![10, 128], data));
        let error = load_error(&bad);
        assert!(
            error.contains(target) && error.contains("expected"),
            "shape control: {error}"
        );

        let mut bad = f16_tensors.clone();
        bad.remove(target);
        let error = load_error(&bad);
        assert!(
            error.contains(target) && error.contains("absent from checkpoint"),
            "missing control: {error}"
        );

        for (name, bits) in [(target, 0x7c00u16), (bias, 0x7e00u16)] {
            let mut bad = f16_tensors.clone();
            let (dtype, shape, mut data) = bad[name].clone();
            data[0..2].copy_from_slice(&bits.to_le_bytes());
            bad.insert(name.into(), (dtype, shape, data));
            let error = load_error(&bad);
            assert!(
                error.contains(name)
                    && error.contains("nonfinite")
                    && error.contains(&format!("0x{bits:04x}")),
                "{name} {bits:#06x}: {error}"
            );
        }
        Ok(())
    }
}
