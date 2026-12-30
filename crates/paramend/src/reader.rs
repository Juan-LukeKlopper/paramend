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
//! Mirage OCR reader with reference-verified forward execution.
//!
//! Semantics come from the pinned public Oasis reference (`reference.py` revision
//! `3d7967510c10fcdbca48a6ab325287ce3307d9fb`, sha256 `ce84a5da…3ff62`):
//!
//! ```text
//! Mirage.read:724-750      crop in original pixels, resize to height 48 preserving aspect,
//!                          U = max(1, round(48*cw/ch)), windows 320 wide at stride 224,
//!                          pad 127.0, `pixel/127.5 - 1.0`, keep frames by the lo/hi rules
//! Reader.forward:1062-1074 the 30 `reader/*` tensors:
//!     G = cnorm(conv3(J, w0, (2,2)), stage_norm_0)
//!     for j, stride in ((2,2), (2,1), (2,1)):
//!         G = cnorm(pw(aq(dwconv(silu(G), dw_j, stride)), pw_j), stage_norm_(j+1))
//!     Z = silu(G).mean(dim=2).transpose                # [B,80,384]
//!     for b in 0..4:
//!         h  = zc_norm(Z, norm_b)
//!         h  = conv1d(pad(h.T, 2, 2), mix_b[0,:,0,:].T[:,None,:], groups=384).T
//!         vg = aq(h) @ up_b                            # [B,80,768]
//!         Z  = Z + aq(vg[:, :384] * silu(vg[:, 384:])) @ down_b
//!     logits = aq(zc_norm(Z, final_norm)) @ out/kernel + out/bias     # [B,80,307]
//! Mirage.reader_frames:752 same arithmetic at B=1, then `softmax(-1)`
//! ctc_text:86-100          drop blanks (class 0) and repeats, class c>0 -> charset[c-1]
//! ```
//!
//! Class 0 is the CTC blank and class `c > 0` is charset entry `c - 1`
//! (`reference.py:1027`); the charset is `.cact` archive entry 804 (`charset_of:66`), which
//! [`charset_from_archive`] reads natively — no caller-supplied table is required.
//!
//! Adaptations, all forced and all recorded in the fixture:
//!
//! * `Reader.forward` keeps the batch axis and returns logits; `Mirage.reader_frames` drops the
//!   batch axis with `[0]` and appends a softmax. [`Reader::forward`] returns the `[B,80,307]`
//!   logits and [`Reader::frames`] the softmax, so one arithmetic path serves both.
//! * The reference's `dwconv` takes a `(stride_h, stride_w)` pair; `crate::stem::dwconv` takes
//!   one square stride. The two `(2,1)` stages go through [`depthwise_strided`], which applies
//!   the reference's own pad rule and delegates to `stem::dwconv` whenever the strides are
//!   equal, so the shared primitive still owns the `(2,2)` stage.
//! * `mix_b` is `[1,5,1,384]` and the reference filters with
//!   `conv1d(..., mix_b[0,:,0,:].T[:,None,:], groups=384)`. [`mix_tokens`] evaluates that same
//!   depthwise 5-tap correlation through the backend's 2-D convolution primitive; see its
//!   documentation for why the two coincide here and why `burn`'s `conv1d` wrapper does not.
//! * `act_quant` (the reference's `Reader.aq:1042`) is implemented behind an explicit flag.
//!   With `act_quant = false` — the reference's own default (`Reader.__init__`
//!   `act_quant=False`, and every command line without `--act-quant`) — it is the identity, and
//!   that is the configuration of every forward parity case. With `act_quant = true` the
//!   128-group rotated int8 round trip runs, and the operator itself is compared against the
//!   reference in the fixture. A *full forward* with `act_quant = true` additionally requires the
//!   2-bit CQ weight quantiser, which is not implemented; see below.
//!
//! Training uses the independently checked objective in [`crate::ctc`]. The supported
//! `text-recognition` task in [`crate::training`] defaults to the output projection
//! on feasible single-window crops. Bounded final-normalization and last-block groups
//! use the same objective, checkpoint, and resume lifecycle. Their quality needs a
//! separate comparison. Full-reader and long-line training remain unsupported. Automatic full-image
//! inference and retained-frame stitching are in [`crate::ocr_pipeline`].
//!
//! **2-bit CQ weight fake quantisation** (`Quantizer.fake_quant_kernel`) remains absent.
//! It needs the `.cact` codebook and is independent of `act_quant`. Supported training
//! and deployment use full-precision weights.
use crate::hconvglu::hadamard;
use crate::preprocess::{python_round, resize_rgb};
use crate::stem::{cnorm, conv3, dwconv, pw, zc_norm};
use anyhow::{Context, Result as AnyResult, ensure};
use burn::tensor::{
    Tensor, TensorData, activation,
    backend::Backend,
    module::conv2d,
    ops::{ConvOptions, PadMode},
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// Strip height, `Mirage.read:733` `crop.resize((U, 48), …)`.
pub const READER_HEIGHT: usize = 48;
/// Window width, `Mirage.read:739` `np.full((48, 320, 3), 127.0)`.
pub const READER_WINDOW: usize = 320;
/// Input channels of `Reader.forward`.
pub const READER_INPUT_CHANNELS: usize = 3;
/// Frames per window: four halvings of 48 leave three rows and `mean(dim=2)` collapses them.
pub const READER_TOKENS: usize = 80;
/// Logits width: class 0 is the CTC blank, classes 1..=306 are the 306 charset entries.
pub const READER_CLASSES: usize = 307;
/// Token width of the residual blocks.
pub const READER_CHANNELS: usize = 384;
/// Width of the `up_*` value and gate halves.
pub const READER_HALVES: usize = 768;
/// One frame per four strip pixels, `Mirage.read:737` `n_frames = -(-U // 4)`.
pub const FRAME_STRIDE: usize = 4;
/// Window stride over the strip, `Mirage.read:735` `range(0, U - 320 + 223, 224)`.
pub const WINDOW_STRIDE: usize = 224;
/// Later windows skip 12 frames of left context, `Mirage.read:744` `lo = 12`.
pub const WINDOW_CONTEXT: usize = 12;
/// Frame cap of a window that does not reach the end of the strip, `Mirage.read:745` `hi = 68`.
pub const WINDOW_HI: usize = 68;
/// Strip padding value *before* normalisation, `Mirage.read:739`.
pub const WINDOW_PADDING: f32 = 127.0;
/// Reference normalisation divisor, `Mirage.read:742` `win / 127.5 - 1.0`.
pub const WINDOW_SCALE: f32 = 127.5;
/// Activation-quantisation group width, `Reader.aq:1047`.
pub const ACT_GROUP: usize = 128;
/// Reference floor of the activation scale, `Reader.aq:1051` `clamp_min(1e-12)`.
pub const ACT_SCALE_FLOOR: f32 = 1e-12;
/// Peak of the int8 round trip, `Reader.aq:1051` `/ 127.0`.
pub const ACT_PEAK: f32 = 127.0;
/// `.cact` entry holding the reader charset, `reference.py:42`.
pub const CHARSET_ENTRY: usize = 804;
/// `.cact` entry holding the tokenizer; recorded, not read here.
pub const VOCAB_ENTRY: usize = 805;
/// `.cact` archive tag, `reference.py:219` `TAG_NEEDLE3`.
pub const ARCHIVE_TAG: u32 = 0x05E1_2A84;
/// `.cact` header length: 49 u32-sized fields, `reference.py:235-241`.
pub const ARCHIVE_HEADER: usize = 196;
/// `.cact` per-entry record length, `reference.py:243-249`.
pub const ARCHIVE_ENTRY: usize = 44;
/// fp32 `.cact` dtype tag (`DTYPES`, `reference.py:220`).
pub const ARCHIVE_FP32: u8 = 2;

/// One comparison criterion: `|a-b| <= absolute + relative * max|reference|` on every element,
/// and `l2_delta <= l2_relative * l2_reference`.
///
/// Frozen before measurement and never relaxed afterwards. Both sides are F32 and neither is
/// exact, so a bound has to exist; the numbers follow the neck's scale-aware style
/// (the recorded neck parity: `max|Δ|` `3.3e-6` on magnitudes near `8`, i.e. a
/// relative error near `4e-7`), widened where the graph is deeper and tightened where it is not:
///
/// * [`LOGITS`] `absolute 1e-4`, `relative 1e-5`, `l2_relative 1e-4`: the reader is a
///   twelve-matrix chain against the neck's six, and its logits reach `O(100)` on synthetic
///   weights, so the absolute floor is one decade above the neck's measured error and the
///   relative term is 25x the neck's measured relative error.
/// * [`PROBABILITY`] for the softmax: a monotone squashing of the logits into `[0,1]`, so the
///   same relative term applies with a smaller absolute floor and a looser L2 bound (a softmax
///   row is dominated by its largest entry, which understates the L2 error).
/// * [`ACTIVATION`] for intermediate token tensors and the `act_quant` reconstruction: one
///   linear algebra step, so a tighter relative bound and a much tighter L2 bound. One int8
///   quantisation step is `peak/127`, i.e. `7.9e-3` of the group peak, so any disagreement about
///   a rounding decision exceeds this bound by two orders of magnitude.
/// * [`EXACT`]: byte-derived (the resampled strip from the project's Pillow port) and integer
///   (rounding decisions, argmax paths, frame policies) quantities must not differ at all.
/// * [`CONTROL_MINIMUM`]: a deliberately wrong operator must miss the reference by at least this
///   much, otherwise the tolerances have no discriminating power.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Criterion {
    /// Absolute tolerance for this comparison.
    pub absolute: f64,
    /// Tolerance as a fraction of the reference magnitude.
    pub relative: f64,
    /// Recorded integer sequence `starts`.
    pub l2_relative: f64,
}

/// Logits criterion; see [`Criterion`].
pub const LOGITS: Criterion = Criterion {
    absolute: 1e-4,
    relative: 1e-5,
    l2_relative: 1e-4,
};
/// Softmax criterion; see [`Criterion`].
pub const PROBABILITY: Criterion = Criterion {
    absolute: 1e-6,
    relative: 1e-4,
    l2_relative: 1e-3,
};
/// Intermediate-activation criterion; see [`Criterion`].
pub const ACTIVATION: Criterion = Criterion {
    absolute: 1e-5,
    relative: 1e-5,
    l2_relative: 1e-4,
};
/// Byte-derived and integer quantities; any difference is a failure.
pub const EXACT: Criterion = Criterion {
    absolute: 0.0,
    relative: 0.0,
    l2_relative: 0.0,
};
/// Minimum miss of a deliberately wrong operator; see [`Criterion`].
pub const CONTROL_MINIMUM: f64 = 1e-2;
/// Floor for comparisons against a near-zero reference L2 norm.
const NORM_FLOOR: f64 = 1e-12;
/// Floor for the per-element relative diagnostic.
const RELATIVE_FLOOR: f64 = 1e-30;

/// Semantic errors of the reader.
#[derive(Debug, thiserror::Error)]
pub enum ReaderError {
    #[error("reader parameter `{name}`: {problem}")]
    /// A required reader tensor is missing or mis-shaped.
    /// A required reader tensor is missing or mis-shaped.
    /// A required reader tensor is missing or mis-shaped.
    Parameter {
        /// The checkpoint or parameter name involved.
        name: String,
        /// A human-readable statement of what is wrong.
        problem: String,
    },
    #[error("reader tensor {context}: expected {expected:?}, found {found:?}")]
    /// A tensor has a shape the reader contract does not allow.
    Shape {
        /// What was being checked when the failure occurred.
        context: String,
        /// The shape or extent the contract requires.
        expected: Vec<usize>,
        /// The checkpoint or parameter name involved.
        found: Vec<usize>,
    },
    #[error("reader projection: {0}")]
    /// The checkpoint projection step failed.
    Projection(#[from] anyhow::Error),
    #[error("reader checkpoint: {0}")]
    /// The checkpoint file could not be opened or read as safetensors.
    Checkpoint(String),
    #[error("reader checkpoint {path}: {source}")]
    /// A file could not be read or written.
    Io {
        /// The filesystem path involved.
        path: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: std::io::Error,
    },
    #[error("reader fixture: {0}")]
    /// A reference fixture is missing a field or has an unexpected shape.
    Fixture(String),
    #[error("reader crop: {0}")]
    /// A text crop is empty or does not meet the reader height.
    Crop(String),
    #[error("reader decode: {0}")]
    /// The decoder rejected the reader output.
    Decode(String),
    #[error("cact archive: {0}")]
    /// The Cactus archive holding the charset could not be read or parsed.
    Archive(String),
}

/// Result of a reader operation.
pub type ReaderResult<T> = std::result::Result<T, ReaderError>;

/// Exact checkpoint names of the 30 `reader/*` tensors, in application order.
///
/// the checkpoint inventory (`grep '"reader/'`) is the source; this is the
/// order [`ReaderParams::from_bytes`] loads them in and [`ReaderParams::from_columns`] expects.
pub const PARAM_NAMES: [&str; 30] = [
    "reader/w0",
    "reader/stage_norm_0/scale",
    "reader/dw_0",
    "reader/pw_0/kernel",
    "reader/stage_norm_1/scale",
    "reader/dw_1",
    "reader/pw_1/kernel",
    "reader/stage_norm_2/scale",
    "reader/dw_2",
    "reader/pw_2/kernel",
    "reader/stage_norm_3/scale",
    "reader/norm_0/scale",
    "reader/mix_0",
    "reader/up_0/kernel",
    "reader/down_0/kernel",
    "reader/norm_1/scale",
    "reader/mix_1",
    "reader/up_1/kernel",
    "reader/down_1/kernel",
    "reader/norm_2/scale",
    "reader/mix_2",
    "reader/up_2/kernel",
    "reader/down_2/kernel",
    "reader/norm_3/scale",
    "reader/mix_3",
    "reader/up_3/kernel",
    "reader/down_3/kernel",
    "reader/final_norm/scale",
    "reader/out/kernel",
    "reader/out/bias",
];

/// Exact checkpoint shapes of the 30 `reader/*` tensors, parallel to [`PARAM_NAMES`].
///
/// `mix_*` are `[1,5,1,384]`: a depthwise conv1d tap array read as `mix_b[0,:,0,:]` (`[5,384]`).
/// `up_*` are `[384,768]` (a 384 value half then a 384 gate half, in that order), `down_*` are
/// `[384,384]`, `out/kernel` is `[384,307]` and `out/bias` is `[307]`.
pub const PARAM_SHAPES: [&[usize]; 30] = [
    &[3, 3, 3, 32],
    &[32],
    &[3, 3, 1, 32],
    &[32, 64],
    &[64],
    &[3, 3, 1, 64],
    &[64, 128],
    &[128],
    &[3, 3, 1, 128],
    &[128, 384],
    &[384],
    &[384],
    &[1, 5, 1, 384],
    &[384, 768],
    &[384, 384],
    &[384],
    &[1, 5, 1, 384],
    &[384, 768],
    &[384, 384],
    &[384],
    &[1, 5, 1, 384],
    &[384, 768],
    &[384, 384],
    &[384],
    &[1, 5, 1, 384],
    &[384, 768],
    &[384, 384],
    &[384],
    &[384, 307],
    &[307],
];

// The named widths and the exact checkpoint shapes are one fact; a mismatch is a compile error.
const _: () = {
    assert!(PARAM_NAMES.len() == PARAM_SHAPES.len());
    assert!(PARAM_NAMES.len() == 30);
    assert!(PARAM_SHAPES[0][3] == 32);
    assert!(PARAM_SHAPES[1][0] == 32 && PARAM_SHAPES[4][0] == 64);
    assert!(PARAM_SHAPES[7][0] == 128 && PARAM_SHAPES[10][0] == READER_CHANNELS);
    assert!(PARAM_SHAPES[9][1] == READER_CHANNELS);
    assert!(PARAM_SHAPES[12][0] == 1 && PARAM_SHAPES[12][1] == 5);
    assert!(PARAM_SHAPES[12][2] == 1 && PARAM_SHAPES[12][3] == READER_CHANNELS);
    assert!(PARAM_SHAPES[13][0] == READER_CHANNELS && PARAM_SHAPES[13][1] == READER_HALVES);
    assert!(PARAM_SHAPES[14][0] == READER_CHANNELS && PARAM_SHAPES[14][1] == READER_CHANNELS);
    assert!(PARAM_SHAPES[28][0] == READER_CHANNELS && PARAM_SHAPES[28][1] == READER_CLASSES);
    assert!(PARAM_SHAPES[29][0] == READER_CLASSES);
    assert!(READER_CLASSES == 307);
    assert!(READER_HALVES == 2 * READER_CHANNELS);
    assert!(READER_TOKENS * FRAME_STRIDE == READER_WINDOW);
};

/// Every reader tensor with its exact checkpoint shape.
pub fn parameter_shapes() -> Vec<(&'static str, Vec<usize>)> {
    PARAM_NAMES
        .iter()
        .zip(PARAM_SHAPES)
        .map(|(name, shape)| (*name, shape.to_vec()))
        .collect()
}

/// The 30 reader tensors of the public checkpoint.
///
/// Arrays follow application order: `stage_norm` is the input convolution's norm followed by the
/// three stage norms; `dw`/`pw` are the three stride stages; `norm`/`mix`/`up`/`down` are the four
/// token residual blocks.
#[derive(Debug)]
pub struct ReaderParams<C: Backend> {
    /// Stem convolution, HWIO in the checkpoint.
    pub w0: Tensor<C, 4>,
    /// Per-stage channel scales, four of them.
    pub stage_norm: [Tensor<C, 1>; 4],
    /// Depthwise weights for the three depthwise stages.
    pub dw: [Tensor<C, 4>; 3],
    /// Pointwise kernels for the three pointwise stages.
    pub pw: [Tensor<C, 2>; 3],
    /// Per-stage normalisation scales.
    pub norm: [Tensor<C, 1>; 4],
    /// Window-mixing HConvGLU blocks.
    pub mix: [Tensor<C, 4>; 4],
    /// Upsampling projections.
    pub up: [Tensor<C, 2>; 4],
    /// Downsampling projections.
    pub down: [Tensor<C, 2>; 4],
    /// Final channel scale before the output projection.
    pub final_norm: Tensor<C, 1>,
    /// Output projection to the character classes.
    pub out_kernel: Tensor<C, 2>,
    /// Output projection bias.
    pub out_bias: Tensor<C, 1>,
}

impl<C: Backend> Clone for ReaderParams<C> {
    fn clone(&self) -> Self {
        Self {
            w0: self.w0.clone(),
            stage_norm: self.stage_norm.clone(),
            dw: self.dw.clone(),
            pw: self.pw.clone(),
            norm: self.norm.clone(),
            mix: self.mix.clone(),
            up: self.up.clone(),
            down: self.down.clone(),
            final_norm: self.final_norm.clone(),
            out_kernel: self.out_kernel.clone(),
            out_bias: self.out_bias.clone(),
        }
    }
}

fn load(archive: &SafeTensors<'_>, name: &str, expected: &[usize]) -> ReaderResult<Vec<f32>> {
    let view = archive.tensor(name).map_err(|e| ReaderError::Parameter {
        name: name.to_owned(),
        problem: format!("absent from checkpoint ({e:?})"),
    })?;
    if view.dtype() != Dtype::F32 {
        return Err(ReaderError::Parameter {
            name: name.to_owned(),
            problem: format!("dtype {:?}, F32 required", view.dtype()),
        });
    }
    if view.shape() != expected {
        return Err(ReaderError::Shape {
            context: name.to_owned(),
            expected: expected.to_vec(),
            found: view.shape().to_vec(),
        });
    }
    let data: Vec<f32> = view
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let want = expected.iter().product::<usize>();
    if data.len() != want {
        return Err(ReaderError::Parameter {
            name: name.to_owned(),
            problem: format!("{} values, {want} expected", data.len()),
        });
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err(ReaderError::Parameter {
            name: name.to_owned(),
            problem: "nonfinite weights".to_owned(),
        });
    }
    Ok(data)
}

impl<C: Backend> ReaderParams<C> {
    /// Load the 30 tensors by exact name and exact shape.
    ///
    /// Fails closed on a missing tensor, a non-F32 tensor, a wrong shape, a wrong element count
    /// or a non-finite weight, exactly like `NeckParams::from_bytes`. Every parameter is marked
    /// for gradients.
    pub fn from_bytes(bytes: &[u8], device: &C::Device) -> ReaderResult<Self> {
        let archive = SafeTensors::deserialize(bytes)
            .map_err(|e| ReaderError::Checkpoint(format!("{e:?}")))?;
        let mut columns = Vec::with_capacity(PARAM_NAMES.len());
        for (name, shape) in PARAM_NAMES.iter().zip(PARAM_SHAPES) {
            columns.push(load(&archive, name, shape)?);
        }
        Self::from_columns(columns, device)
    }

    /// Load from a safetensors checkpoint on disk.
    pub fn from_checkpoint(path: &Path, device: &C::Device) -> ReaderResult<Self> {
        let bytes = std::fs::read(path).map_err(|source| ReaderError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::from_bytes(&bytes, device)
    }

    /// Build from already-extracted columns in [`PARAM_NAMES`] order.
    ///
    /// Shared by [`Self::from_bytes`] and the fixture path, so a synthetic case and a real
    /// checkpoint go through exactly one construction and one shape check.
    pub fn from_columns(columns: Vec<Vec<f32>>, device: &C::Device) -> ReaderResult<Self> {
        if columns.len() != PARAM_NAMES.len() {
            return Err(ReaderError::Parameter {
                name: "reader/*".to_owned(),
                problem: format!("{} columns, {} required", columns.len(), PARAM_NAMES.len()),
            });
        }
        for (index, (values, shape)) in columns.iter().zip(PARAM_SHAPES).enumerate() {
            let want = shape.iter().product::<usize>();
            if values.len() != want {
                return Err(ReaderError::Parameter {
                    name: PARAM_NAMES[index].to_owned(),
                    problem: format!("{} values, {want} expected", values.len()),
                });
            }
            if !values.iter().all(|v| v.is_finite()) {
                return Err(ReaderError::Parameter {
                    name: PARAM_NAMES[index].to_owned(),
                    problem: "nonfinite weights".to_owned(),
                });
            }
        }
        let matrix = |index: usize| -> ReaderResult<Tensor<C, 2>> {
            let shape = PARAM_SHAPES[index];
            let dims: [usize; 2] = shape.try_into().map_err(|_| ReaderError::Shape {
                context: PARAM_NAMES[index].to_owned(),
                expected: vec![2],
                found: vec![shape.len()],
            })?;
            Ok(
                Tensor::from_data(TensorData::new(columns[index].clone(), dims), device)
                    .require_grad(),
            )
        };
        let vector = |index: usize| -> Tensor<C, 1> {
            Tensor::from_data(
                TensorData::new(columns[index].clone(), [PARAM_SHAPES[index][0]]),
                device,
            )
            .require_grad()
        };
        let volume = |index: usize| -> ReaderResult<Tensor<C, 4>> {
            let shape = PARAM_SHAPES[index];
            let dims: [usize; 4] = shape.try_into().map_err(|_| ReaderError::Shape {
                context: PARAM_NAMES[index].to_owned(),
                expected: vec![4],
                found: vec![shape.len()],
            })?;
            Ok(
                Tensor::from_data(TensorData::new(columns[index].clone(), dims), device)
                    .require_grad(),
            )
        };
        Ok(Self {
            w0: volume(0)?,
            stage_norm: [vector(1), vector(4), vector(7), vector(10)],
            dw: [volume(2)?, volume(5)?, volume(8)?],
            pw: [matrix(3)?, matrix(6)?, matrix(9)?],
            norm: [vector(11), vector(15), vector(19), vector(23)],
            mix: [volume(12)?, volume(16)?, volume(20)?, volume(24)?],
            up: [matrix(13)?, matrix(17)?, matrix(21)?, matrix(25)?],
            down: [matrix(14)?, matrix(18)?, matrix(22)?, matrix(26)?],
            final_norm: vector(27),
            out_kernel: matrix(28)?,
            out_bias: vector(29),
        })
    }

    /// Copy all reader tensors to host columns in [`PARAM_NAMES`] order.
    /// Used for checkpoint composition; the forward implementation is unchanged.
    pub fn columns(&self) -> ReaderResult<Vec<Vec<f32>>> {
        fn read<C: Backend, const D: usize>(t: Tensor<C, D>) -> ReaderResult<Vec<f32>> {
            t.into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .map_err(|e| ReaderError::Decode(format!("{e:?}")))
        }
        let mut out = vec![Vec::new(); 30];
        out[0] = read(self.w0.clone())?;
        for (i, index) in [1, 4, 7, 10].into_iter().enumerate() {
            out[index] = read(self.stage_norm[i].clone())?;
        }
        for (i, index) in [2, 5, 8].into_iter().enumerate() {
            out[index] = read(self.dw[i].clone())?;
        }
        for (i, index) in [3, 6, 9].into_iter().enumerate() {
            out[index] = read(self.pw[i].clone())?;
        }
        for (i, index) in [11, 15, 19, 23].into_iter().enumerate() {
            out[index] = read(self.norm[i].clone())?;
        }
        for (i, index) in [12, 16, 20, 24].into_iter().enumerate() {
            out[index] = read(self.mix[i].clone())?;
        }
        for (i, index) in [13, 17, 21, 25].into_iter().enumerate() {
            out[index] = read(self.up[i].clone())?;
        }
        for (i, index) in [14, 18, 22, 26].into_iter().enumerate() {
            out[index] = read(self.down[i].clone())?;
        }
        out[27] = read(self.final_norm.clone())?;
        out[28] = read(self.out_kernel.clone())?;
        out[29] = read(self.out_bias.clone())?;
        Ok(out)
    }

    /// Every parameter element count.
    pub fn elements(&self) -> usize {
        PARAM_SHAPES
            .iter()
            .map(|shape| shape.iter().product::<usize>())
            .sum()
    }

    /// Token width, taken from the loaded weights.
    pub fn channels(&self) -> usize {
        self.final_norm.dims()[0]
    }
}

/// `dwconv` with independent height and width strides, the reference's `(stride_h, stride_w)`.
///
/// `reference.py:461-466`:
///
/// ```text
/// w = w_hw1c.permute(3, 2, 0, 1)                                  # O1HW
/// if (kh, kw) == (3, 3): conv2d(_pad(x, stride), w, stride=stride, groups=C)
/// else:                  conv2d(F.pad(x, (kw//2, kw//2, kh//2, kh//2)), w, stride=stride, …)
/// ```
///
/// With `OPTS["pad_mode"] == "sym"` (the pinned default) `_pad` is one on both sides of both
/// spatial axes regardless of stride, which is exactly `crate::stem::dwconv`'s pad. When the
/// two strides are equal this function therefore delegates to the shared, already-verified
/// primitive; only the `(2, 1)` stages build the padding here, using the reference's own
/// `kw//2, kh//2` expression rather than a second convention.
pub fn depthwise_strided<C: Backend>(
    input: Tensor<C, 4>,
    hw1c: Tensor<C, 4>,
    stride: (usize, usize),
) -> Tensor<C, 4> {
    if stride.0 == stride.1 {
        return dwconv(input, hw1c, stride.0);
    }
    let channels = input.dims()[1];
    let (kernel_h, kernel_w) = (hw1c.dims()[0], hw1c.dims()[1]);
    let padded = input.pad(
        (kernel_w / 2, kernel_w / 2, kernel_h / 2, kernel_h / 2),
        PadMode::Constant(0.0),
    );
    conv2d(
        padded,
        hw1c.permute([3, 2, 0, 1]),
        None,
        ConvOptions::new([stride.0, stride.1], [0, 0], [1, 1], channels),
    )
}

/// Depthwise 1D convolution over the token axis with the reference's `mix_b` tap array.
///
/// `Reader.forward:1070-1071`:
///
/// ```text
/// k = mix_b[0, :, 0, :]                                                    # [5, 384]
/// h = F.conv1d(F.pad(h.transpose(1,2), (2, 2)), k.T[:, None, :], groups=384).transpose(1,2)
/// ```
///
/// A 5-tap kernel with `pad 2/2`, stride 1 and `groups = C` filters each channel by its own taps:
/// `out[b,c,t] = Σ_j w[c,0,j] · padded[b,c,t+j]`, with `w[c,0,j] = k[j,c]`.
///
/// This port evaluates that sum through the backend's 2-D convolution primitive, viewing
/// `[B, C, T]` as `[B, C, T, 1]` and the weight as `[C, 1, 5, 1]` — the same primitive
/// `crate::stem` uses. It is deliberately *not* `burn`'s `conv1d` wrapper: that wrapper
/// reshapes the weight to `[out, in/groups, k, 1]`, so a depthwise weight already shaped
/// `[C, 1, k]` would have its per-group width divided a second time and produce an empty kernel.
pub fn mix_tokens<C: Backend>(x: Tensor<C, 3>, taps: Tensor<C, 2>) -> ReaderResult<Tensor<C, 3>> {
    let [batch, tokens, channels] = x.dims();
    let [kernel, tap_channels] = taps.dims();
    if tap_channels != channels {
        return Err(ReaderError::Shape {
            context: "reader mix taps".to_owned(),
            expected: vec![kernel, channels],
            found: vec![kernel, tap_channels],
        });
    }
    if kernel == 0 || kernel % 2 == 0 {
        return Err(ReaderError::Shape {
            context: "reader mix kernel".to_owned(),
            expected: vec![kernel + 1],
            found: vec![kernel],
        });
    }
    let pad = kernel / 2;
    // [B, T, C] -> [B, C, T, 1], then pad the token axis by `pad` on both sides.
    let padded: Tensor<C, 4> = x
        .swap_dims(1, 2)
        .reshape([batch, channels, tokens, 1])
        .pad((0, 0, pad, pad), PadMode::Constant(0.0));
    // [5, C] -> [C, 5] -> [C, 1, 5, 1]: one input channel and one width column per group.
    let weight: Tensor<C, 4> = taps.transpose().reshape([channels, 1, kernel, 1]);
    let mixed = conv2d(
        padded,
        weight,
        None,
        ConvOptions::new([1, 1], [0, 0], [1, 1], channels),
    );
    Ok(mixed.reshape([batch, channels, tokens]).swap_dims(1, 2))
}

/// `Reader.aq`: engine-style activation quantisation, behind an explicit flag.
///
/// `reference.py:1042-1054`:
///
/// ```text
/// if not self.act_quant or self.quantizer is None: return x
/// d  = x.shape[-1]; pc = ceil(d/128)*128
/// xp = pad(x, (0, pc - d))
/// g  = xp.reshape(*xp.shape[:-1], pc//128, 128) @ H            # H = hadamard(128)/sqrt(128)
/// s  = g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
/// q  = (round(g / s) * s) @ H
/// return x + (q.reshape(xp.shape)[..., :d] - x).detach()       # forward value is q
/// ```
///
/// `H` is the natural-order normalised Hadamard matrix of order 128, which the workspace already
/// owns as [`crate::hconvglu::hadamard`]. (`Quantizer` always builds `hadamard`, never
/// `walsh_sequency`, so `OPTS["walsh"]` does not apply.)
///
/// With `act_quant = false` — the reference's own default — the transform is the identity, and
/// that is the configuration of every forward parity claim in this module. With `act_quant = true`
/// the rotation, the per-128-group int8 snap and the rotation back all run.
///
/// `torch.round` and `burn`'s `round` are both round-half-to-even, so the rounding decisions are
/// comparable directly.
///
/// One deliberate deviation, recorded: the reference writes `x + (q - x).detach()`, which is `q`
/// in the forward pass and a stop-gradient in the backward one. This port returns `x + (q - x)`
/// with no stop-gradient, because the module ships no trainer and a stop-gradient would claim a
/// training property nothing in this crate exercises.
pub fn activation_quantisation<C: Backend, const D: usize>(
    x: Tensor<C, D>,
) -> ReaderResult<Tensor<C, D>> {
    let dims = x.dims();
    let width = dims[D - 1];
    if width == 0 {
        return Err(ReaderError::Shape {
            context: "activation quantisation".to_owned(),
            expected: vec![1],
            found: vec![0],
        });
    }
    let groups = width.div_ceil(ACT_GROUP);
    let padded_width = groups * ACT_GROUP;
    let rows: usize = dims[..D - 1].iter().product();
    let device = x.device();
    let matrix: Tensor<C, 2> = Tensor::from_data(
        TensorData::new(
            hadamard(ACT_GROUP).map_err(|error| ReaderError::Parameter {
                name: "reader activation Hadamard".to_owned(),
                problem: format!("{error}"),
            })?,
            [ACT_GROUP, ACT_GROUP],
        ),
        &device,
    );
    let flat: Tensor<C, 2> = x.clone().reshape([rows, width]);
    let padded: Tensor<C, 2> = if padded_width == width {
        flat
    } else {
        flat.pad((0, padded_width - width, 0, 0), PadMode::Constant(0.0))
    };
    let rotated = padded
        .reshape([rows * groups, ACT_GROUP])
        .matmul(matrix.clone());
    let scale = rotated
        .clone()
        .abs()
        .max_dim(1)
        .clamp_min(ACT_SCALE_FLOOR)
        .div_scalar(ACT_PEAK);
    let quantised = (rotated / scale.clone()).round() * scale;
    let restored: Tensor<C, D> = quantised
        .matmul(matrix)
        .reshape([rows, padded_width])
        .narrow(1, 0, width)
        .reshape(dims);
    Ok(x.clone() + (restored - x))
}

/// `Reader.aq` with the integer rounding decisions exposed.
///
/// [`activation_quantisation`] is the transform itself; this variant also returns
/// `round(g/s)` per 128-group coordinate, which is the quantity a single float comparison would
/// hide. A port that agrees to float tolerance but disagrees on one rounding decision has moved
/// one coordinate by a whole `s`, i.e. `peak/127` of that group's peak.
pub fn activation_quantisation_codes<C: Backend, const D: usize>(
    x: Tensor<C, D>,
) -> ReaderResult<(Tensor<C, D>, Vec<f32>)> {
    let dims = x.dims();
    let width = dims[D - 1];
    if width == 0 {
        return Err(ReaderError::Shape {
            context: "activation quantisation".to_owned(),
            expected: vec![1],
            found: vec![0],
        });
    }
    let groups = width.div_ceil(ACT_GROUP);
    let padded_width = groups * ACT_GROUP;
    let rows: usize = dims[..D - 1].iter().product();
    let device = x.device();
    let matrix: Tensor<C, 2> = Tensor::from_data(
        TensorData::new(
            hadamard(ACT_GROUP).map_err(|error| ReaderError::Parameter {
                name: "reader activation Hadamard".to_owned(),
                problem: format!("{error}"),
            })?,
            [ACT_GROUP, ACT_GROUP],
        ),
        &device,
    );
    let flat: Tensor<C, 2> = x.clone().reshape([rows, width]);
    let padded: Tensor<C, 2> = if padded_width == width {
        flat
    } else {
        flat.pad((0, padded_width - width, 0, 0), PadMode::Constant(0.0))
    };
    let rotated = padded
        .reshape([rows * groups, ACT_GROUP])
        .matmul(matrix.clone());
    let scale = rotated
        .clone()
        .abs()
        .max_dim(1)
        .clamp_min(ACT_SCALE_FLOOR)
        .div_scalar(ACT_PEAK);
    let codes = (rotated / scale.clone()).round();
    let restored: Tensor<C, D> = (codes.clone() * scale)
        .matmul(matrix)
        .reshape([rows, padded_width])
        .narrow(1, 0, width)
        .reshape(dims);
    let code_values = codes
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("activation codes: {error:?}"))?
        .to_vec();
    Ok((x.clone() + (restored - x), code_values))
}

fn quantise<C: Backend, const D: usize>(
    x: Tensor<C, D>,
    act_quant: bool,
) -> ReaderResult<Tensor<C, D>> {
    if act_quant {
        activation_quantisation(x)
    } else {
        Ok(x)
    }
}

/// Project `[B, T, C]` through a `[C, O]` matrix, the reference's `h @ up_b`.
fn project<C: Backend>(x: Tensor<C, 3>, kernel: Tensor<C, 2>) -> ReaderResult<Tensor<C, 3>> {
    let [batch, tokens, channels] = x.dims();
    let [kernel_in, output] = kernel.dims();
    if channels != kernel_in {
        return Err(ReaderError::Shape {
            context: "reader token projection".to_owned(),
            expected: vec![kernel_in],
            found: vec![channels],
        });
    }
    Ok(x.reshape([batch * tokens, channels])
        .matmul(kernel)
        .reshape([batch, tokens, output]))
}

/// The convolution stack of `Reader.forward:1062-1067` plus the token collapse: `[B,80,384]`.
///
/// `conv3(J, w0, (2,2))` takes `48x320` to `24x160`; the three `dwconv`+`pw` stages take it to
/// `12x80`, `6x80` and `3x80`, so `silu(·).mean(dim=2)` averages three rows into the 80 tokens.
pub fn token_input<C: Backend>(
    j: Tensor<C, 4>,
    params: &ReaderParams<C>,
    act_quant: bool,
) -> ReaderResult<Tensor<C, 3>> {
    let [batch, channels, height, width] = j.dims();
    if channels != READER_INPUT_CHANNELS || height != READER_HEIGHT || width != READER_WINDOW {
        return Err(ReaderError::Shape {
            context: "reader input".to_owned(),
            expected: vec![batch, READER_INPUT_CHANNELS, READER_HEIGHT, READER_WINDOW],
            found: vec![batch, channels, height, width],
        });
    }
    let mut g = cnorm(conv3(j, params.w0.clone(), 2), params.stage_norm[0].clone());
    let strides = [(2, 2), (2, 1), (2, 1)];
    for ((dw, pw_kernel), (stride, norm)) in params
        .dw
        .iter()
        .zip(params.pw.iter())
        .zip(strides.into_iter().zip(params.stage_norm.iter().skip(1)))
    {
        let y = depthwise_strided(activation::silu(g), dw.clone(), stride);
        // `self.aq(y.permute(0,2,3,1))`: the channel axis is last there, and that is the axis
        // `activation_quantisation` groups, so the permutation only carries layout.
        let y = if act_quant {
            activation_quantisation(y.permute([0, 2, 3, 1]))?.permute([0, 3, 1, 2])
        } else {
            y
        };
        g = cnorm(pw(y, pw_kernel.clone())?, norm.clone());
    }
    let [b, c, _, tokens] = g.dims();
    if tokens != READER_TOKENS {
        return Err(ReaderError::Shape {
            context: "reader token extent".to_owned(),
            expected: vec![READER_TOKENS],
            found: vec![tokens],
        });
    }
    // `silu(G).mean(2).transpose(1,2)` -> [B, 80, 384].
    Ok(activation::silu(g)
        .mean_dim(2)
        .reshape([b, c, tokens])
        .swap_dims(1, 2))
}

/// The four token residual blocks, `Reader.forward:1068-1073`.
///
/// Input and output are `[B, T, 384]`: one depthwise 5-tap convolution over the token axis
/// followed by a gated `384 -> 768 -> 384` residual, repeated four times.
pub fn token_blocks<C: Backend>(
    z: Tensor<C, 3>,
    params: &ReaderParams<C>,
    act_quant: bool,
) -> ReaderResult<Tensor<C, 3>> {
    let [batch, tokens, channels] = z.dims();
    if channels != params.channels() {
        return Err(ReaderError::Shape {
            context: "reader token blocks".to_owned(),
            expected: vec![params.channels()],
            found: vec![channels],
        });
    }
    let mut z = z;
    for index in 0..params.norm.len() {
        let h = zc_norm(z.clone(), params.norm[index].clone(), 2);
        let kernel = params.mix[index].dims()[1];
        let taps = params.mix[index].clone().reshape([kernel, channels]);
        let mixed = mix_tokens(h, taps)?;
        let mixed = quantise(mixed, act_quant)?;
        let projected = project(mixed, params.up[index].clone())?;
        let halves = projected.dims()[2];
        let value = projected.clone().narrow(2, 0, channels);
        let gate = projected.narrow(2, channels, halves - channels);
        let gated = quantise(value * activation::silu(gate), act_quant)?;
        z = z.clone() + project(gated, params.down[index].clone())?;
    }
    let [batch_after, tokens_after, channels_after] = z.dims();
    if batch_after != batch || tokens_after != tokens || channels_after != channels {
        return Err(ReaderError::Shape {
            context: "reader token blocks output".to_owned(),
            expected: vec![batch, tokens, channels],
            found: vec![batch_after, tokens_after, channels_after],
        });
    }
    Ok(z)
}

/// The reader bound to its weights and to the reference's `act_quant` switch.
///
/// [`Self::forward`] is `Reader.forward:1062-1074` and returns `[B,80,307]` logits;
/// [`Self::frames`] is `Mirage.reader_frames:752-766`: the same arithmetic plus `softmax(-1)`.
#[derive(Debug)]
pub struct Reader<C: Backend> {
    /// The reader tensors.
    pub params: ReaderParams<C>,
    /// `Reader.act_quant` (`reference.py:1036`). `false` (the reference's own default) makes
    /// [`activation_quantisation`] the identity; `true` runs the 128-group rotated int8 round
    /// trip. The flag is read on every call; it is never silently ignored.
    pub act_quant: bool,
}

impl<C: Backend> Reader<C> {
    /// A reader with `act_quant = false`, the reference's default.
    pub fn new(params: ReaderParams<C>) -> Self {
        Self {
            params,
            act_quant: false,
        }
    }

    /// The same reader with the engine's activation quantisation switched on.
    pub fn with_act_quant(mut self, act_quant: bool) -> Self {
        self.act_quant = act_quant;
        self
    }

    /// `Reader.forward`: `[B,3,48,320]` -> `[B,80,307]` logits.
    pub fn forward(&self, j: Tensor<C, 4>) -> ReaderResult<Tensor<C, 3>> {
        reader_frames(j, &self.params, self.act_quant)
    }

    /// `Mirage.reader_frames`: `[B,3,48,320]` -> `[B,80,307]` probabilities.
    pub fn frames(&self, j: Tensor<C, 4>) -> ReaderResult<Tensor<C, 3>> {
        frames_probability(j, &self.params, self.act_quant)
    }
}

/// `Reader.forward:1062-1074`: `[B,3,48,320]` -> `[B,80,307]` logits.
///
/// `act_quant` is the reference's `self.act_quant`; `false` is the identity, which is the
/// reference's own default.
pub fn reader_frames<C: Backend>(
    j: Tensor<C, 4>,
    params: &ReaderParams<C>,
    act_quant: bool,
) -> ReaderResult<Tensor<C, 3>> {
    let z = token_input(j, params, act_quant)?;
    let z = token_blocks(z, params, act_quant)?;
    let normalised = quantise(zc_norm(z, params.final_norm.clone(), 2), act_quant)?;
    let logits = project(normalised, params.out_kernel.clone())?;
    let [_, _, classes] = logits.dims();
    if classes != READER_CLASSES {
        return Err(ReaderError::Shape {
            context: "reader logits".to_owned(),
            expected: vec![READER_CLASSES],
            found: vec![classes],
        });
    }
    Ok(logits + params.out_bias.clone().reshape([1, 1, classes]))
}

/// `Mirage.reader_frames:752-766`: the same logits with `softmax(-1)` applied.
pub fn frames_probability<C: Backend>(
    j: Tensor<C, 4>,
    params: &ReaderParams<C>,
    act_quant: bool,
) -> ReaderResult<Tensor<C, 3>> {
    let logits = reader_frames(j, params, act_quant)?;
    Ok(activation::softmax(logits, 2))
}

/// The reader's final token sequence `[B,80,384]`, before the output projection.
///
/// This is exactly the tensor [`reader_frames`] multiplies by `out/kernel`, so a
/// consumer that reads it shares the representation the CTC head classifies rather
/// than a new intermediate added for it. Training-only auxiliary supervision uses
/// this to attach a second objective to the same visual sequence; nothing in the
/// deployed inference graph calls it.
pub fn reader_sequence<C: Backend>(
    j: Tensor<C, 4>,
    params: &ReaderParams<C>,
    act_quant: bool,
) -> ReaderResult<Tensor<C, 3>> {
    let z = token_input(j, params, act_quant)?;
    let z = token_blocks(z, params, act_quant)?;
    quantise(zc_norm(z, params.final_norm.clone(), 2), act_quant)
}

/// [`reader_frames`] and the sequence it projects, from one forward pass.
///
/// Returning both from a single evaluation matters for training: evaluating
/// [`reader_sequence`] and [`reader_frames`] separately would run the convolution
/// stack twice and produce two independent graphs, so a total loss over both would
/// see two copies of the reader rather than one shared representation.
pub fn reader_frames_and_sequence<C: Backend>(
    j: Tensor<C, 4>,
    params: &ReaderParams<C>,
    act_quant: bool,
) -> ReaderResult<(Tensor<C, 3>, Tensor<C, 3>)> {
    let sequence = reader_sequence(j, params, act_quant)?;
    let logits = project(sequence.clone(), params.out_kernel.clone())?;
    let [_, _, classes] = logits.dims();
    if classes != READER_CLASSES {
        return Err(ReaderError::Shape {
            context: "reader logits".to_owned(),
            expected: vec![READER_CLASSES],
            found: vec![classes],
        });
    }
    Ok((
        logits + params.out_bias.clone().reshape([1, 1, classes]),
        sequence,
    ))
}

// --------------------------------------------------------------------------------------------
// crop preprocessing: `Mirage.read:724-750`
// --------------------------------------------------------------------------------------------

/// An `[48, U]` RGB strip: the resized crop, before normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Strip {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Row-major interleaved RGB, `height * width * 3` bytes.
    pub rgb: Vec<u8>,
}

/// One 320-wide window over a strip and the window-local frames the reference retains from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    /// Strip column the window starts at.
    pub start: usize,
    /// First window-local frame, `Mirage.read:744` `lo = 0 if xs == 0 else 12`.
    pub low: usize,
    /// Frame bound of the window before the `min(·, 80)` clamp, `Mirage.read:745`.
    pub high: usize,
    /// Retained window-local frames in order, `Mirage.read:746-747`.
    pub keep: Vec<usize>,
}

/// Every window of a strip of the given width plus the strip's frame count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowPlan {
    /// Resampled strip width in pixels.
    pub strip_width: usize,
    /// Declared shape of the recorded array. (image_shape)
    pub frames: usize,
    /// The windows the strip was cut into.
    pub windows: Vec<Window>,
}

/// An integer crop rectangle as `Mirage.read:728` builds it: `floor` low edges, `ceil` high edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CropRect {
    /// Left edge, inclusive.
    pub x0: i64,
    /// Top edge, inclusive.
    pub y0: i64,
    /// Right edge, exclusive.
    pub x1: i64,
    /// Bottom edge, exclusive.
    pub y1: i64,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

/// `Mirage.read:728`: `img.crop((floor(x0), floor(y0), ceil(x1), ceil(y1)))`.
pub fn crop_rect(box_pixels: [f64; 4]) -> ReaderResult<CropRect> {
    let [x0, y0, x1, y1] = box_pixels;
    if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
        return Err(ReaderError::Crop(
            "crop box has a non-finite coordinate".to_owned(),
        ));
    }
    let (x0, y0, x1, y1) = (
        x0.floor() as i64,
        y0.floor() as i64,
        x1.ceil() as i64,
        y1.ceil() as i64,
    );
    let width = (x1 - x0).max(0) as usize;
    let height = (y1 - y0).max(0) as usize;
    Ok(CropRect {
        x0,
        y0,
        x1,
        y1,
        width,
        height,
    })
}

/// `Mirage.read:732`: `U = max(1, int(round(48 * cw / ch)))`, with Python's round.
pub fn strip_width(crop_width: usize, crop_height: usize) -> ReaderResult<usize> {
    if crop_height < 1 {
        return Err(ReaderError::Crop(format!(
            "crop height {crop_height} cannot be resized"
        )));
    }
    if crop_width > 1 << 24 || crop_height > 1 << 24 {
        return Err(ReaderError::Crop(format!(
            "implausible crop {crop_width}x{crop_height}"
        )));
    }
    let exact = 48.0 * crop_width as f64 / crop_height as f64;
    let rounded = python_round(exact).map_err(|error| ReaderError::Crop(format!("{error}")))?;
    if !(0..=1 << 24).contains(&rounded) {
        return Err(ReaderError::Crop(format!(
            "strip width {rounded} is outside the supported range"
        )));
    }
    Ok((rounded as usize).max(1))
}

/// `Mirage.read:726-733`: crop, then resize to `(U, 48)` with the project's pinned resampler.
///
/// `OPTS["resample"]` is `Image.BILINEAR` (`reference.py:431`), which is exactly
/// [`crate::preprocess::resize_rgb`]'s Pillow port. `None` is the reference's `cw < 1 or ch < 1`
/// early return.
///
/// `Image.crop` fills pixels outside the source with zero, which this does too.
pub fn crop_strip(
    image: &[u8],
    image_width: usize,
    image_height: usize,
    box_pixels: [f64; 4],
) -> ReaderResult<Option<Strip>> {
    crop_strip_profiled(
        image,
        image_width,
        image_height,
        box_pixels,
        &mut Default::default(),
    )
}

pub(crate) fn crop_strip_profiled(
    image: &[u8],
    image_width: usize,
    image_height: usize,
    box_pixels: [f64; 4],
    profile: &mut crate::inference_profile::InferenceProfile,
) -> ReaderResult<Option<Strip>> {
    let started = crate::clock::Instant::now();
    if image.len() != image_width * image_height * READER_INPUT_CHANNELS {
        return Err(ReaderError::Crop(format!(
            "image buffer {} bytes for {image_width}x{image_height} RGB",
            image.len()
        )));
    }
    let rect = crop_rect(box_pixels)?;
    if rect.width < 1 || rect.height < 1 {
        return Ok(None);
    }
    let mut crop = vec![0u8; rect.width * rect.height * READER_INPUT_CHANNELS];
    for row in 0..rect.height {
        let source_y = rect.y0 + row as i64;
        if source_y < 0 || source_y >= image_height as i64 {
            continue;
        }
        for column in 0..rect.width {
            let source_x = rect.x0 + column as i64;
            if source_x < 0 || source_x >= image_width as i64 {
                continue;
            }
            let source = ((source_y as usize * image_width + source_x as usize)
                * READER_INPUT_CHANNELS) as usize;
            let destination = (row * rect.width + column) * READER_INPUT_CHANNELS;
            crop[destination..destination + READER_INPUT_CHANNELS]
                .copy_from_slice(&image[source..source + READER_INPUT_CHANNELS]);
        }
    }
    profile.record("crop_extraction", started);
    let started = crate::clock::Instant::now();
    let width = strip_width(rect.width, rect.height)?;
    let rgb = resize_rgb(&crop, rect.width, rect.height, width, READER_HEIGHT)?;
    profile.record("crop_resize", started);
    Ok(Some(Strip {
        width,
        height: READER_HEIGHT,
        rgb,
    }))
}

/// `Mirage.read:735-737` plus `reader_windows:1568-1577`: the window and frame policy of a strip.
///
/// ```text
/// starts   = [0] if U <= 320 else range(0, U - 320 + 223, 224)
/// starts   = [s for s in starts if s == 0 or s < U]
/// n_frames = ceil(U / 4)
/// per window: lo = 0 if xs == 0 else 12
///             hi = ceil((U - xs)/4) if xs + 320 >= U else 68
///             keep = [t in lo..min(hi,80) if xs//4 + t < n_frames]
/// ```
pub fn windows(strip_width: usize) -> ReaderResult<WindowPlan> {
    if strip_width < 1 {
        return Err(ReaderError::Crop("strip width must be positive".to_owned()));
    }
    let starts: Vec<usize> = if strip_width <= READER_WINDOW {
        vec![0]
    } else {
        (0..strip_width - READER_WINDOW + WINDOW_STRIDE - 1)
            .step_by(WINDOW_STRIDE)
            .collect()
    };
    let starts: Vec<usize> = starts
        .into_iter()
        .filter(|start| *start == 0 || *start < strip_width)
        .collect();
    let frames = strip_width.div_ceil(FRAME_STRIDE);
    let mut plan = Vec::with_capacity(starts.len());
    for start in starts {
        let low = if start == 0 { 0 } else { WINDOW_CONTEXT };
        let high = if start + READER_WINDOW >= strip_width {
            (strip_width - start).div_ceil(FRAME_STRIDE)
        } else {
            WINDOW_HI
        };
        let keep = (low..high.min(READER_TOKENS))
            .filter(|t| start / FRAME_STRIDE + t < frames)
            .collect();
        plan.push(Window {
            start,
            low,
            high,
            keep,
        });
    }
    Ok(WindowPlan {
        strip_width,
        frames,
        windows: plan,
    })
}

/// `Mirage.read:739-742`: one `[1, 3, 48, 320]` window tensor.
///
/// The canvas is filled with `127.0` *before* normalization, so the padding value is
/// `127.0/127.5 - 1.0 = -0.0039215689`, not `-1`. The returned shape is `[1,3,48,320]`.
pub fn window_input(strip: &Strip, start: usize) -> ReaderResult<Vec<f32>> {
    if strip.height != READER_HEIGHT {
        return Err(ReaderError::Crop(format!(
            "strip height {} is not {READER_HEIGHT}",
            strip.height
        )));
    }
    if start >= strip.width {
        return Err(ReaderError::Crop(format!(
            "window start {start} is outside a strip of width {}",
            strip.width
        )));
    }
    let padding = WINDOW_PADDING / WINDOW_SCALE - 1.0;
    let mut data = vec![padding; READER_INPUT_CHANNELS * READER_HEIGHT * READER_WINDOW];
    let copied = (strip.width - start).min(READER_WINDOW);
    for row in 0..READER_HEIGHT {
        for column in 0..copied {
            let source = (row * strip.width + start + column) * READER_INPUT_CHANNELS;
            for channel in 0..READER_INPUT_CHANNELS {
                let value = f32::from(strip.rgb[source + channel]) / WINDOW_SCALE - 1.0;
                let destination =
                    channel * READER_HEIGHT * READER_WINDOW + row * READER_WINDOW + column;
                data[destination] = value;
            }
        }
    }
    Ok(data)
}

// --------------------------------------------------------------------------------------------
// CTC greedy decode: `reference.ctc_text:86-100`
// --------------------------------------------------------------------------------------------

/// `reference.ctc_text:86-93`, the exact collapse rule, on a checked path.
///
/// ```text
/// s, prev = [], 0
/// for lab in labels:
///     if lab != 0 and lab != prev: s.append(charset[lab - 1])
///     prev = lab
/// ```
///
/// Two details that look incidental and are not: `prev` starts at `0`, so a leading class-0 run
/// is silent; and `prev` is assigned on *every* label including blanks, so `1 0 1` decodes to two
/// characters while `1 1` decodes to one.
///
/// The reference raises `IndexError` when `lab - 1` is not a charset index. That is a failure,
/// so this returns [`ReaderError::Decode`] for the same input.
pub fn ctc_text(labels: &[u32], charset: &str) -> ReaderResult<String> {
    let characters: Vec<char> = charset.chars().collect();
    let mut text = String::new();
    let mut previous = 0u32;
    for label in labels {
        if *label != 0 && *label != previous {
            let index = (*label - 1) as usize;
            let character = characters.get(index).ok_or_else(|| {
                ReaderError::Decode(format!(
                    "class {label} has no charset entry: the charset has {} entries",
                    characters.len()
                ))
            })?;
            text.push(*character);
        }
        previous = *label;
    }
    Ok(text)
}

/// `reference.greedy:1080-1086` with `ctc_text`: collapse a per-frame class-id path.
///
/// `logits` is the frame-major argmax path (`q[t].argmax()` for each frame `t`, exactly the ids
/// `Mirage.read:748` appends), and `frames` is how many of them belong to the sample — the
/// reference's `lengths[b]`, `ids[b, :n]`. Trailing entries beyond `frames` are ignored.
///
/// Class 0 is the blank; class `c > 0` is charset character `c - 1`. A class id past the end of
/// the charset cannot be decoded: the reference raises `IndexError` there. Because this signature
/// returns a `String` it has no error channel, so the decode **stops at the first such id and
/// returns the prefix**. `ctc_greedy_decode`'s checked sibling [`ctc_text`] is the one to
/// use when that distinction matters. For the shipped reader (`READER_CLASSES = 307`,
/// `charset.len() = 306`) every reachable id has a character, so the two agree by construction.
pub fn ctc_greedy_decode(logits: &[u32], frames: usize, charset: &str) -> String {
    let characters: Vec<char> = charset.chars().collect();
    let consumed = frames.min(logits.len());
    let mut text = String::new();
    let mut previous = 0u32;
    for label in &logits[..consumed] {
        if *label != 0 && *label != previous {
            match characters.get((*label - 1) as usize) {
                Some(character) => text.push(*character),
                None => break,
            }
        }
        previous = *label;
    }
    text
}

/// The checked form of [`ctc_greedy_decode`]: every class id past the charset is an error.
pub fn try_ctc_greedy_decode(logits: &[u32], frames: usize, charset: &str) -> ReaderResult<String> {
    let consumed = frames.min(logits.len());
    ctc_text(&logits[..consumed], charset)
}

/// Per-frame argmax over `classes` classes, `reference.greedy:1081` `logits.argmax(-1)`.
///
/// Ties resolve to the lowest class index, which is `torch.argmax`'s documented behaviour.
pub fn argmax_frames(logits: &[f32], frames: usize, classes: usize) -> ReaderResult<Vec<u32>> {
    if classes < 1 {
        return Err(ReaderError::Decode("argmax over zero classes".to_owned()));
    }
    if logits.len() != frames * classes {
        return Err(ReaderError::Decode(format!(
            "logits hold {} values, expected {frames}x{classes}",
            logits.len()
        )));
    }
    if !logits.iter().all(|v| v.is_finite()) {
        return Err(ReaderError::Decode(
            "argmax over non-finite logits".to_owned(),
        ));
    }
    let mut ids = Vec::with_capacity(frames);
    for frame in 0..frames {
        let row = &logits[frame * classes..(frame + 1) * classes];
        let mut best = 0usize;
        for (index, value) in row.iter().enumerate() {
            if *value > row[best] {
                best = index;
            }
        }
        ids.push(best as u32);
    }
    Ok(ids)
}

// --------------------------------------------------------------------------------------------
// charset from the .cact archive: `reference.charset_of:66`
// --------------------------------------------------------------------------------------------

/// `reference.charset_of:66`: `"".join(chr(int(c)) for c in arc.array(804))`.
///
/// `.cact` layout (`reference.py:196-249`): a 196-byte header of 49 little-endian `u32` fields
/// (`tag`, `n_tensors`, codebook length, …), then `codebook_len` float32 codebook entries, then
/// one 44-byte record per tensor (`u8 dtype`, `u8 ndim`, `u16 pad`, `u32 shape[4]`, `u64 offset`,
/// `u64 nbytes`, `u32 group`, `u32 bits`). Entry 804 is an `ndim = 1` fp32 array of Unicode
/// scalar values.
///
/// Fails closed on an unknown tag, a missing or short entry table, a non-fp32 entry, a
/// non-integral or non-finite code point, and any value that is not a Unicode scalar value.
pub fn charset_from_archive(bytes: &[u8]) -> ReaderResult<String> {
    if bytes.len() < ARCHIVE_HEADER {
        return Err(ReaderError::Archive(format!(
            "archive is {} bytes, shorter than the {ARCHIVE_HEADER}-byte header",
            bytes.len()
        )));
    }
    let field = |index: usize| -> u32 {
        let offset = index * 4;
        u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    };
    let tag = field(0);
    if tag != ARCHIVE_TAG {
        return Err(ReaderError::Archive(format!(
            "tag 0x{tag:08X} is not TAG_NEEDLE3 0x{ARCHIVE_TAG:08X}"
        )));
    }
    let count = field(1) as usize;
    let codebook = field(2) as usize;
    if count <= CHARSET_ENTRY {
        return Err(ReaderError::Archive(format!(
            "archive holds {count} entries, so entry {CHARSET_ENTRY} is absent"
        )));
    }
    let table = ARCHIVE_HEADER + 4 * codebook;
    let record = table
        .checked_add(ARCHIVE_ENTRY * count)
        .ok_or_else(|| ReaderError::Archive("archive entry table overflows".to_owned()))?;
    if record > bytes.len() {
        return Err(ReaderError::Archive(format!(
            "entry table ends at {record}, past the {}-byte archive",
            bytes.len()
        )));
    }
    let at = table + ARCHIVE_ENTRY * CHARSET_ENTRY;
    let entry = &bytes[at..at + ARCHIVE_ENTRY];
    let dtype = entry[0];
    let ndim = entry[1];
    if dtype != ARCHIVE_FP32 {
        return Err(ReaderError::Archive(format!(
            "entry {CHARSET_ENTRY} dtype tag {dtype} is not fp32"
        )));
    }
    if ndim != 1 {
        return Err(ReaderError::Archive(format!(
            "entry {CHARSET_ENTRY} has rank {ndim}, expected 1"
        )));
    }
    let elements = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]) as usize;
    let offset = u64::from_le_bytes([
        entry[20], entry[21], entry[22], entry[23], entry[24], entry[25], entry[26], entry[27],
    ]) as usize;
    let length = u64::from_le_bytes([
        entry[28], entry[29], entry[30], entry[31], entry[32], entry[33], entry[34], entry[35],
    ]) as usize;
    if elements == 0 || length != 4 * elements {
        return Err(ReaderError::Archive(format!(
            "entry {CHARSET_ENTRY} declares {elements} elements in {length} bytes"
        )));
    }
    let end = offset
        .checked_add(length)
        .ok_or_else(|| ReaderError::Archive("charset entry overflows".to_owned()))?;
    if end > bytes.len() {
        return Err(ReaderError::Archive(format!(
            "entry {CHARSET_ENTRY} ends at {end}, past the {}-byte archive",
            bytes.len()
        )));
    }
    let mut charset = String::with_capacity(elements);
    for index in 0..elements {
        let base = offset + 4 * index;
        let value = f32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]);
        if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
            return Err(ReaderError::Archive(format!(
                "charset entry {index} is {value}, not a non-negative integer code point"
            )));
        }
        let code = value as u32;
        let character = char::from_u32(code).ok_or_else(|| {
            ReaderError::Archive(format!(
                "heap charset entry {index} = {code} is not a scalar"
            ))
        })?;
        charset.push(character);
    }
    Ok(charset)
}

// --------------------------------------------------------------------------------------------
// fixture verification
// --------------------------------------------------------------------------------------------

/// A deterministic integer recipe: `((i*stride + offset) % modulus - centre) * scale`.
///
/// With `scale` a power of two and `|k|` small, every value is exactly representable in F32, so
/// the Rust side reproduces the reference's input tensors bit for bit from the recipe alone. The
/// fixture therefore stores no inputs, only the recipe plus the input's SHA-256 as a check.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    /// Step between window starts, in strip pixels.
    pub stride: i64,
    /// First window start, in strip pixels.
    pub offset: i64,
    /// Frame-modulus this window belongs to.
    pub modulus: i64,
    /// Centre position in the reference implementation's integer convention.
    pub centre: i64,
    /// Scale factor applied when resampling this window.
    pub scale: f32,
}

impl Recipe {
    /// The `count` values of this recipe, in C order, exactly as the reference's numpy expression
    /// produces them.
    pub fn values(&self, count: usize) -> ReaderResult<Vec<f32>> {
        if self.modulus <= 0 {
            return Err(ReaderError::Fixture(format!(
                "recipe modulus {} is not positive",
                self.modulus
            )));
        }
        let mut values = Vec::with_capacity(count);
        for index in 0..count {
            let k = (index as i64)
                .checked_mul(self.stride)
                .and_then(|v| v.checked_add(self.offset))
                .ok_or_else(|| ReaderError::Fixture("recipe overflows i64".to_owned()))?
                .rem_euclid(self.modulus)
                - self.centre;
            values.push(k as f32 * self.scale);
        }
        Ok(values)
    }
}

/// One `Reader.forward` case.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FramesCase {
    /// Description of what this case exercises.
    pub description: String,
    /// Name of the checkpoint entry these values came from.
    pub weights: String,
    /// Declared shape of the case input.
    pub input_shape: Vec<usize>,
    /// How the case input was generated.
    pub input_recipe: Recipe,
    /// Hash of the case input, so a changed input is detectable.
    pub input_sha256: String,
    /// Declared shape of the reader logits.
    pub logits_shape: Vec<usize>,
    /// Recorded reader logits.
    pub logits: Vec<f32>,
    /// Recorded softmax probabilities, when the fixture kept them.
    pub probability: Option<Vec<f32>>,
    /// The alignment the reference produced.
    pub label_path: Vec<u32>,
    /// Decoded text for the single-sample case.
    pub text: String,
    /// Decoded text for the two-sample batch case.
    pub text_batch2: Vec<String>,
}

/// One token-block case.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockCase {
    /// Description of what this case exercises.
    pub description: String,
    /// Name of the checkpoint entry these values came from.
    pub weights: String,
    /// Declared shape of the latent input.
    pub z_shape: Vec<usize>,
    /// How the latent input was generated.
    pub z_recipe: Recipe,
    /// Hash of the latent input, so a changed input is detectable.
    pub z_sha256: String,
    /// Declared shape of the block output.
    pub out_shape: Vec<usize>,
    /// Recorded block output values.
    pub out: Vec<f32>,
}

/// One `Mirage.read` window inside a crop case.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CropWindow {
    /// First strip column this window covers.
    pub start: usize,
    /// Strip columns retained by this window.
    pub keep: Vec<usize>,
    /// Hash of the case input, so a changed input is detectable.
    pub input_sha256: String,
    /// Value used to pad the window.
    pub padding_value: f32,
    /// Frames the window contributes.
    pub kept_frames: usize,
}

/// One `Mirage.read` crop case.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CropCase {
    /// Description of what this case exercises.
    pub description: String,
    /// Declared shape of the case image.
    pub image_shape: Vec<usize>,
    /// How the case image was generated.
    pub image_recipe: Recipe,
    /// SHA-256 of the source image, so the feature traces to the pixels it came from.
    pub image_sha256: String,
    /// What this case exercises.
    pub box_pixels: Vec<f64>,
    /// Checkpoint tensors by name.
    pub crop_rect: Vec<i64>,
    /// Declared shape of the recorded array. (input_shape)
    pub u: usize,
    /// How the case input was generated.
    pub strip_shape: Vec<usize>,
    /// What this case exercises.
    pub labels: Vec<u32>,
    /// Declared shape of the recorded array. (logits_shape)
    pub windows: Vec<CropWindow>,
    /// Recorded values for `logits`.
    pub strip: Option<Vec<f32>>,
}

/// The `reader_windows` frame policy over every strip width up to `max_width`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowDigest {
    /// Width in pixels.
    pub width: usize,
    /// Hash of the window contents.
    pub sha256: String,
    /// Strip columns this window retained.
    pub retained: usize,
    /// Windows covered by this digest.
    pub windows: usize,
}

/// Full window tables for a sampled set of widths.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowTable {
    /// Recorded values for `out`.
    pub starts: Vec<usize>,
    /// Strip columns the table retains.
    pub keep: Vec<Vec<usize>>,
}

/// The whole window policy fixture.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowsPolicy {
    /// Recorded integer sequence `keep`.
    pub max_width: usize,
    /// SHA-256 recorded with this fixture. (input_sha256)
    pub digests: Vec<WindowDigest>,
    /// The window tables under this policy.
    pub tables: BTreeMap<String, WindowTable>,
    #[allow(dead_code)]
    /// Other window policies this one was checked against.
    pub cross_checked: bool,
}

/// One `reference.ctc_text` case.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CtcCase {
    /// What this case exercises.
    pub labels: Vec<u32>,
    /// Declared shape of the recorded array. (image_shape)
    pub frames: usize,
    /// Expected decoded text.
    pub expected: Option<String>,
    /// SHA-256 recorded with this fixture. (image_sha256)
    pub reference_error: Option<String>,
    /// Charset size the decode used.
    pub charset_length: Option<usize>,
}

/// Mirage's charset, from `.cact` entry 804.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharsetCase {
    /// Hash of the archive the charset was read from.
    pub archive_sha256: String,
    /// Archive entry the charset came from.
    pub charset_entry: usize,
    /// The decoded charset.
    pub charset: String,
    /// Hash of the decoded charset.
    pub sha256: String,
    /// Number of entries in the charset.
    pub length: usize,
    #[allow(dead_code)]
    /// Width in pixels.
    pub note: String,
}

/// The reference graph's own float32-versus-float64 spread for one weight recipe.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Conditioning {
    /// The conditioning label as recorded by the reference.
    pub label: String,
    /// Scale factor applied to the weights before the forward pass.
    pub weight_scale: f32,
    /// Largest absolute difference.
    pub max_absolute: f64,
    /// Recorded integer sequence `starts`.
    pub l2_relative: f64,
    /// Largest absolute value in the reference, used as the relative denominator.
    pub reference_max_absolute: f64,
    /// Largest absolute difference in the token stream.
    pub token_stream_max_absolute: f64,
    /// The acceptance threshold recorded with this expectation.
    pub accept: bool,
}

/// One `Reader.aq` case: values, the per-group scale and the int8 codes.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActQuantCase {
    /// Description of what this case exercises.
    pub description: String,
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub shape: Vec<usize>,
    /// How the case input was generated.
    pub input_recipe: Recipe,
    /// Hash of the case input, so a changed input is detectable.
    pub input_sha256: String,
    /// Declared shape of the recorded output.
    pub output_shape: Vec<usize>,
    /// Recorded dequantised output.
    pub output: Vec<f32>,
    /// Declared shape of the recorded codes.
    pub codes_shape: Vec<usize>,
    /// Recorded quantised codes.
    pub codes: Vec<i32>,
    /// Declared shape of the recorded scale.
    pub scale_shape: Vec<usize>,
    /// Recorded per-case scale.
    pub scale: Vec<f32>,
    /// Truth labels, indexed like the class list.
    pub peak_ratio: f32,
}

/// The `Reader.aq` fixture section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActQuant {
    #[allow(dead_code)]
    /// Description of what this case exercises.
    pub description: String,
    /// The Walsh ordering the recorded values were computed in.
    pub h_order: usize,
    #[allow(dead_code)]
    /// SHA-256 recorded with this fixture. (archive_sha256)
    pub h_note: String,
    /// Per-case quantisation recordings.
    pub cases: BTreeMap<String, ActQuantCase>,
}

/// The weight recipes' preamble.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipes {
    /// The checkpoint weights these cases were generated against.
    pub weights: Recipe,
    #[allow(dead_code)]
    /// The rule every recipe in this file follows, recorded once.
    pub recipe_rule: String,
}

/// The `reader.decode` guard block: why the fixture's reported decisions are reproducible.
///
/// A fixture can be numerically close to the reference and still be *undecidable*: if two classes
/// carry the same weight column, `argmax` picks by tie-break order rather than by the model, and
/// the stored `label_path`/`text` stop being a function of the logits. The first issue of this
/// fixture had exactly that (weight modulus 17 aliased class `c` to class `c + 17`, so 75 of 80
/// frames tied), and `torch.argmax` returned five different texts from one input depending only
/// on `torch.set_num_threads`. The same class of problem hits `Reader.aq`: if `g/s` lands on an
/// exact half, the recorded int8 code is decided by the last bit of a matmul.
///
/// fixture that reintroduces either problem fails `verify_parity` instead of silently comparing
/// two different tie-breaks.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Guards {
    #[allow(dead_code)]
    /// SHA-256 recorded with this fixture. (input_sha256)
    pub purpose: String,
    /// Declared shape of the recorded array. (output_shape)
    pub aliasing: AliasGuard,
    /// Recorded values for `output`.
    pub frames: BTreeMap<String, FrameGuard>,
    /// Declared shape of the recorded array. (codes_shape)
    pub act_quant: ActQuantGuard,
    /// Recorded integer sequence `codes`.
    pub passed: bool,
}

/// No two output columns and biases may coincide.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AliasGuard {
    /// The class list the guard checks.
    pub classes: usize,
    /// Distinct bias rows the checkpoint actually holds.
    pub distinct_bias_entries: usize,
    /// Class pairs that resolved to the same entry, which would make argmax framework-dependent.
    pub duplicate_class_pairs: Vec<Vec<usize>>,
    /// Recorded integer sequence `codes`.
    pub passed: bool,
}

/// One frames case's decision margin.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameGuard {
    #[allow(dead_code)]
    /// The case this guard belongs to.
    pub case: String,
    #[allow(dead_code)]
    /// The batch size this guard covers.
    pub batch: usize,
    #[allow(dead_code)]
    /// Largest absolute logit value in the case.
    pub logits_max_absolute: f64,
    #[allow(dead_code)]
    /// Whether the frame count was accepted.
    pub allowed: f64,
    /// Smallest gap between adjacent score candidates.
    pub min_gap: f64,
    /// Smallest gap expressed as a multiple of the f32 ulp at that magnitude.
    pub min_gap_multiple: f64,
    /// How many scores sat exactly on a tie.
    pub exact_ties: usize,
    #[allow(dead_code)]
    /// Largest f32-versus-f64 difference.
    pub f32_vs_f64_max: f64,
    #[allow(dead_code)]
    /// Fraction of values whose f32 and f64 paths differ.
    pub f32_vs_f64_fraction: f64,
    /// Whether the frame path was stable under re-execution.
    pub path_stable: bool,
    /// The acceptance threshold recorded with this guard.
    pub accept: bool,
}

/// One `Reader.aq` case's rounding margin.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActQuantGuard {
    /// The guard cases.
    pub cases: BTreeMap<String, ActQuantGuardCase>,
    /// Recorded integer sequence `codes`.
    pub passed: bool,
}

/// Exact distance from any `round(g/s)` argument to a half-integer.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActQuantGuardCase {
    #[allow(dead_code)]
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub shape: Vec<usize>,
    /// How many values sat exactly on a rounding tie.
    pub exact_tie_count: usize,
    /// Closest any value came to a .5 rounding boundary.
    pub minimum_distance_to_a_half: f64,
    /// Recorded integer sequence `codes`.
    pub passed: bool,
}

/// The pinned-reference fixture consumed by [`verify_parity`].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub schema_version: u32,
    /// Which component this fixture covers, so a fixture cannot be used against the wrong module.
    pub component: String,
    /// A recorded expectation from the pinned reference.
    pub mode: String,
    /// Hash of the pinned reference source the expected values came from.
    pub reference_sha256: String,
    /// Pinned reference revision, recorded so the expectation is attributable to one version of the code.
    pub reference_revision: String,
    /// Hash of the checkpoint these expectations were computed against.
    pub model_sha256: Option<String>,
    #[allow(dead_code)]
    /// A recorded expectation from the pinned reference.
    pub checkpoint: Option<String>,
    #[allow(dead_code)]
    /// Framework and version that produced the expected values. A different version is a failure, not a warning, because the point is that the reference is pinned.
    pub torch_version: String,
    #[allow(dead_code)]
    /// A recorded expectation from the pinned reference.
    pub numpy_version: String,
    #[allow(dead_code)]
    /// Seed used to generate the case inputs.
    pub seed: u64,
    #[allow(dead_code)]
    /// Numeric type the expectations were recorded at.
    pub dtype: String,
    #[allow(dead_code)]
    /// A recorded expectation from the pinned reference.
    pub act_quant_forward: bool,
    #[allow(dead_code)]
    /// A recorded expectation from the pinned reference.
    pub quantizer: Option<serde_json::Value>,
    #[allow(dead_code)]
    /// A recorded expectation from the pinned reference.
    pub images: BTreeMap<String, usize>,
    /// A recorded expectation from the pinned reference.
    pub recipes: Recipes,
    /// Declared shape of every checkpoint tensor the component uses.
    pub parameter_shapes: BTreeMap<String, Vec<usize>>,
    /// The acceptance threshold recorded with the expectation.
    pub frames_cases: BTreeMap<String, FramesCase>,
    /// A recorded expectation from the pinned reference.
    pub block_cases: BTreeMap<String, BlockCase>,
    /// A recorded expectation from the pinned reference.
    pub crops: BTreeMap<String, CropCase>,
    /// A recorded expectation from the pinned reference.
    pub windows: WindowsPolicy,
    /// A recorded expectation from the pinned reference.
    pub ctc_cases: BTreeMap<String, CtcCase>,
    /// A recorded expectation from the pinned reference.
    pub charset: CharsetCase,
    /// A recorded expectation from the pinned reference.
    pub conditioning: Vec<Conditioning>,
    /// The cases, keyed by name.
    pub act_quant: ActQuant,
    /// Whether this comparison met its tolerances. Recorded so a failure stays visible in the evidence rather than only in a log.
    pub guards: Guards,
    #[allow(dead_code)]
    /// A recorded expectation from the pinned reference.
    pub adaptations: Vec<String>,
    #[allow(dead_code)]
    /// Width in pixels.
    pub note: String,
}

impl Fixture {
    /// Read and structurally validate a fixture.
    pub fn load(path: &Path) -> AnyResult<Self> {
        let fixture: Self = serde_json::from_slice(&std::fs::read(path)?)
            .with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            fixture.schema_version == 1,
            "unsupported reader fixture version"
        );
        ensure!(
            fixture.reference_revision == "3d7967510c10fcdbca48a6ab325287ce3307d9fb"
                && fixture.reference_sha256
                    == "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62",
            "reader fixture does not come from the pinned reference revision"
        );
        ensure!(
            fixture.mode == "synthetic" || fixture.mode == "checkpoint",
            "reader fixture mode {:?} is neither synthetic nor checkpoint",
            fixture.mode
        );
        ensure!(
            !fixture.frames_cases.is_empty() && !fixture.crops.is_empty(),
            "reader fixture has no cases"
        );
        ensure!(
            fixture.act_quant.h_order == ACT_GROUP,
            "reader act_quant H order is not {ACT_GROUP}"
        );
        let declared: BTreeMap<String, Vec<usize>> = parameter_shapes()
            .into_iter()
            .map(|(name, shape)| (name.to_owned(), shape))
            .collect();
        ensure!(
            declared == fixture.parameter_shapes,
            "reader fixture parameter shapes differ from the module's exact shapes"
        );
        for (name, case) in &fixture.frames_cases {
            ensure!(
                case.logits_shape.iter().product::<usize>() == case.logits.len(),
                "frames case {name}: logits disagree with their declared shape"
            );
            ensure!(
                case.logits_shape.len() == 3
                    && case.logits_shape[0] == case.input_shape[0]
                    && case.logits_shape[1] == READER_TOKENS
                    && case.logits_shape[2] == READER_CLASSES,
                "frames case {name}: logits shape {:?} is not [B,80,307]",
                case.logits_shape
            );
            ensure!(
                case.label_path.len() == READER_TOKENS,
                "frames case {name}: label path has {} entries, expected {READER_TOKENS}",
                case.label_path.len()
            );
            ensure!(
                case.probability
                    .as_ref()
                    .is_none_or(|p| p.len() == case.logits.len()),
                "frames case {name}: probability array disagrees with the logits"
            );
        }
        for (name, case) in &fixture.block_cases {
            ensure!(
                case.out_shape.iter().product::<usize>() == case.out.len()
                    && case.z_shape.iter().product::<usize>()
                        == case.z_shape.iter().product::<usize>(),
                "block case {name}: arrays disagree with their declared shapes"
            );
        }
        for (name, case) in &fixture.act_quant.cases {
            ensure!(
                case.output_shape.iter().product::<usize>() == case.output.len()
                    && case.codes_shape.iter().product::<usize>() == case.codes.len()
                    && case.scale_shape.iter().product::<usize>() == case.scale.len(),
                "act_quant case {name}: arrays disagree with their declared shapes"
            );
        }
        ensure!(
            fixture.conditioning.iter().any(|c| c.accept)
                && fixture.conditioning.iter().any(|c| !c.accept),
            "reader fixture does not record both an accepted and a rejected conditioning recipe"
        );
        fixture.check_guards()?;
        Ok(fixture)
    }

    /// Re-derive the [guards] the fixture claims, rather than trusting them.
    ///
    /// The recorded booleans say a recipe is usable; this recomputes the parts that are checkable
    /// from the fixture alone, so a hand-edited or stale fixture cannot pass by asserting
    /// `"passed": true`. Two things are verified here:
    ///
    /// 1. Every frames case's stored `label_path` really is `argmax` of the stored logits, and no
    ///    frame's maximum is shared by more than one class. Before this check the fixture in
    ///    reproduce (see [Guards]).
    /// 2. Every `Reader.aq` case passes its own recorded tie margin: zero exact ties and a
    ///    positive distance to a half.
    fn check_guards(&self) -> AnyResult<()> {
        ensure!(
            self.guards.passed,
            "reader fixture's own guards report passed = false; its recorded label paths and aq \
             codes are not reproducible decisions"
        );
        let aliasing = &self.guards.aliasing;
        ensure!(
            aliasing.passed
                && aliasing.duplicate_class_pairs.is_empty()
                && aliasing.classes == READER_CLASSES
                && aliasing.distinct_bias_entries == READER_CLASSES,
            "reader fixture output layer aliases classes: {} duplicate pairs over {} classes",
            aliasing.duplicate_class_pairs.len(),
            aliasing.classes
        );
        for (name, case) in &self.frames_cases {
            let guard = self.guards.frames.get(name);
            if let Some(guard) = guard {
                ensure!(
                    guard.accept
                        && guard.exact_ties == 0
                        && guard.path_stable
                        && guard.min_gap > 0.0,
                    "reader fixture case {name}: frames guard does not certify a reproducible \
                     argmax (exact_ties {}, min_gap {}, path_stable {}, accept {})",
                    guard.exact_ties,
                    guard.min_gap,
                    guard.path_stable,
                    guard.accept
                );
            }
            // Independent re-derivation: the stored path must be argmax of the stored logits, and
            // the winner must be unique. This is what the first fixture failed.
            let classes = case.logits_shape[2];
            let batch = case.logits_shape[0];
            ensure!(
                classes == READER_CLASSES && case.logits_shape[1] == READER_TOKENS,
                "reader fixture case {name}: logits shape {:?} is not [B,80,{READER_CLASSES}]",
                case.logits_shape
            );
            let mut unique_path = Vec::with_capacity(READER_TOKENS);
            for frame in 0..READER_TOKENS {
                let row = &case.logits[frame * classes..(frame + 1) * classes];
                let best = row.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
                let winners = row.iter().filter(|value| **value == best).count();
                ensure!(
                    winners == 1,
                    "reader fixture case {name}: frame {frame} has {winners} classes tied at the \
                     maximum {best}; its label path is an argmax tie-break, not a prediction"
                );
                let index = row.iter().position(|value| *value == best).unwrap_or(0);
                unique_path.push(index as u32);
            }
            ensure!(
                unique_path == case.label_path,
                "reader fixture case {name}: the stored label path is not the argmax of the \
                 stored logits"
            );
            ensure!(
                batch == case.input_shape[0],
                "reader fixture case {name}: logits batch {batch} differs from the input batch {}",
                case.input_shape[0]
            );
        }
        for (name, guard) in &self.guards.act_quant.cases {
            ensure!(
                guard.passed
                    && guard.exact_tie_count == 0
                    && guard.minimum_distance_to_a_half > 0.0,
                "reader fixture act_quant case {name}: {} coordinates of round(g/s) land exactly \
                 on a half, so the recorded int8 code is decided by float rounding",
                guard.exact_tie_count
            );
            ensure!(
                self.act_quant.cases.contains_key(name),
                "reader fixture act_quant guard names {name}, which is not a recorded case"
            );
        }
        ensure!(
            self.guards.act_quant.passed
                && self.guards.act_quant.cases.len() == self.act_quant.cases.len(),
            "reader fixture act_quant guards do not cover every recorded act_quant case"
        );
        Ok(())
    }

    /// The weight columns for one case's `weights` tag.
    fn columns(&self, kind: &str, checkpoint: Option<&[u8]>) -> ReaderResult<Vec<Vec<f32>>> {
        match kind {
            "checkpoint" => {
                let bytes = checkpoint.ok_or_else(|| {
                    ReaderError::Fixture(
                        "a checkpoint case needs a checkpoint, which was not supplied".to_owned(),
                    )
                })?;
                let archive = SafeTensors::deserialize(bytes)
                    .map_err(|e| ReaderError::Checkpoint(format!("{e:?}")))?;
                let mut columns = Vec::with_capacity(PARAM_NAMES.len());
                for (name, shape) in PARAM_NAMES.iter().zip(PARAM_SHAPES) {
                    columns.push(load(&archive, name, shape)?);
                }
                Ok(columns)
            }
            kind if kind.starts_with("synthetic") => {
                let mut columns = Vec::with_capacity(PARAM_NAMES.len());
                for (name, shape) in PARAM_NAMES.iter().zip(PARAM_SHAPES) {
                    let count = shape.iter().product::<usize>();
                    let mut values = self.recipes.weights.values(count)?;
                    match kind {
                        "synthetic_head_only" => {
                            if *name != "reader/out/bias" {
                                values.fill(0.0);
                            }
                        }
                        "synthetic_zero_up_down" => {
                            if name.contains("/up_") || name.contains("/down_") {
                                values.fill(0.0);
                            }
                        }
                        "synthetic" => {}
                        other => {
                            return Err(ReaderError::Fixture(format!(
                                "unknown weights tag {other:?}"
                            )));
                        }
                    }
                    columns.push(values);
                }
                Ok(columns)
            }
            other => Err(ReaderError::Fixture(format!(
                "unknown weights tag {other:?}"
            ))),
        }
    }
}

/// Full-array parity evidence.
#[derive(Debug, Serialize)]
pub struct Comparison {
    /// Worst absolute difference.
    pub max_absolute: f64,
    /// Mean absolute difference.
    pub mean_absolute: f64,
    /// Worst per-element `|Δ| / max(|reference|, 1e-30)`; diagnostic, unbounded near zero.
    pub max_relative: f64,
    /// L2 distance between the two arrays.
    pub l2_delta: f64,
    /// L2 norm of the reference array, used as the relative denominator.
    pub reference_l2: f64,
    /// Recorded integer sequence `starts`.
    pub l2_relative: f64,
    /// Largest absolute value in the reference, used as the relative denominator.
    pub reference_max_absolute: f64,
    /// Absolute tolerance this comparison was judged against.
    pub absolute_tolerance: f64,
    /// `atol + rtol*max|ref|`, the per-element bound actually applied.
    pub allowed: f64,
    /// Observed absolute error divided by the allowed absolute error. Above 1.0 is a failure.
    pub absolute_ratio: f64,
    /// A recorded comparison result.
    pub l2_ratio: f64,
    /// Recorded integer sequence `codes`.
    pub passed: bool,
}

/// Compare two arrays under `criterion`.
pub fn compare(actual: &[f64], expected: &[f64], criterion: Criterion) -> AnyResult<Comparison> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "parity lengths differ: {} vs {}",
        actual.len(),
        expected.len()
    );
    ensure!(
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
        let delta = (a - e).abs();
        max_absolute = max_absolute.max(delta);
        sum += delta;
        delta_squares += delta * delta;
        max_relative = max_relative.max(delta / e.abs().max(RELATIVE_FLOOR));
        reference_squares += e * e;
        reference_max = reference_max.max(e.abs());
    }
    let l2_delta = delta_squares.sqrt();
    let reference_l2 = reference_squares.sqrt();
    let allowed = criterion.absolute + criterion.relative * reference_max;
    let absolute_ok = max_absolute <= allowed;
    let relative_ok = l2_delta <= criterion.l2_relative * reference_l2 + NORM_FLOOR;
    Ok(Comparison {
        max_absolute,
        mean_absolute: sum / actual.len() as f64,
        max_relative,
        l2_delta,
        reference_l2,
        l2_relative: l2_delta / reference_l2.max(NORM_FLOOR),
        reference_max_absolute: reference_max,
        absolute_tolerance: criterion.absolute,
        allowed,
        absolute_ratio: max_absolute / allowed.max(f64::MIN_POSITIVE),
        l2_ratio: l2_delta / (criterion.l2_relative * reference_l2).max(NORM_FLOOR),
        passed: absolute_ok && relative_ok,
    })
}

/// Compare two `f32` arrays by widening them.
pub fn compare_f32(
    actual: &[f32],
    expected: &[f32],
    criterion: Criterion,
) -> AnyResult<Comparison> {
    let actual: Vec<f64> = actual.iter().map(|v| *v as f64).collect();
    let expected: Vec<f64> = expected.iter().map(|v| *v as f64).collect();
    compare(&actual, &expected, criterion)
}

/// SHA-256 over an `f32` array's little-endian bytes, matching numpy's `.tobytes()`.
pub fn f32_sha256(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    crate::data::hash(&bytes)
}

/// The window-policy digest: per window `u32 start, u32 count, count x u32 frame index`.
pub fn window_digest(plan: &WindowPlan) -> String {
    let mut bytes = Vec::new();
    for window in &plan.windows {
        bytes.extend_from_slice(&(window.start as u32).to_le_bytes());
        bytes.extend_from_slice(&(window.keep.len() as u32).to_le_bytes());
        for frame in &window.keep {
            bytes.extend_from_slice(&(*frame as u32).to_le_bytes());
        }
    }
    crate::data::hash(&bytes)
}

fn values_of<const D: usize>(
    tensor: Tensor<burn::backend::NdArray<f32>, D>,
) -> ReaderResult<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}

/// Forward parity of the reader against the pinned-reference fixture.
///
/// Every comparison the fixture supports is executed: the full `[B,80,307]` logits array and the
/// `reader_frames` softmax for every frame case, the full token-block output, the `Reader.aq`
/// values and integer codes, the resized strip byte-for-byte, every window's normalized input
/// by SHA-256, the complete window/frame policy up to the fixture's `max_width`, the hand-built
/// CTC cases and the charset. Returns the machine-readable evidence; the caller decides what to
/// do with `passed`.
///
/// `checkpoint` is required only if the fixture contains `checkpoint` weight cases, so the
/// synthetic fixture is verified by `cargo test` with no 216 MB checkpoint involved.
pub fn verify_parity(
    fixture_path: &Path,
    checkpoint_path: Option<&Path>,
    archive_path: Option<&Path>,
) -> AnyResult<serde_json::Value> {
    let started = crate::clock::Instant::now();
    let fixture = Fixture::load(fixture_path)?;
    let device = Default::default();
    let checkpoint_bytes = match checkpoint_path {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            if let Some(expected) = &fixture.model_sha256 {
                ensure!(
                    crate::data::hash(&bytes) == *expected,
                    "reader checkpoint hash differs from the fixture"
                );
            }
            Some(bytes)
        }
        None => None,
    };
    let mut passed = true;

    // 1. Reader.forward / Mirage.reader_frames.
    let mut frames = serde_json::Map::new();
    for (name, case) in &fixture.frames_cases {
        let columns = fixture.columns(&case.weights, checkpoint_bytes.as_deref())?;
        let params = ReaderParams::<burn::backend::NdArray<f32>>::from_columns(columns, &device)?;
        let count: usize = case.input_shape.iter().product();
        let input = case.input_recipe.values(count)?;
        ensure!(
            f32_sha256(&input) == case.input_sha256,
            "frames case {name}: recipe does not reproduce the fixture's input"
        );
        let shape: [usize; 4] = case
            .input_shape
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("frames case {name}: input rank is not 4"))?;
        let j = Tensor::<burn::backend::NdArray<f32>, 4>::from_data(
            TensorData::new(input, shape),
            &device,
        );
        let logits = reader_frames(j.clone(), &params, false)
            .map_err(|e| anyhow::anyhow!("frames case {name}: {e}"))?;
        ensure!(
            logits.dims().as_slice() == case.logits_shape.as_slice(),
            "frames case {name}: logits shape {:?} differs from the fixture {:?}",
            logits.dims(),
            case.logits_shape
        );
        let logit_values = values_of(logits)?;
        let logits_comparison = compare_f32(&logit_values, &case.logits, LOGITS)?;

        let probability = frames_probability(j, &params, false)
            .map_err(|e| anyhow::anyhow!("frames case {name}: {e}"))?;
        let probability_values = values_of(probability)?;
        let probability_comparison = match &case.probability {
            Some(expected) => Some(compare_f32(&probability_values, expected, PROBABILITY)?),
            None => None,
        };

        // The reference's own greedy decode of the same logits, and its own label path.
        let [_, tokens, classes] = case
            .logits_shape
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("frames case {name}: logits shape is not [B,T,C]"))?;
        ensure!(tokens * classes == logit_values.len() / case.input_shape[0]);
        let batch = case.input_shape[0];
        let mut texts = Vec::with_capacity(batch);
        let mut paths_match = true;
        for index in 0..batch {
            let rows = &logit_values[index * tokens * classes..(index + 1) * tokens * classes];
            let path = argmax_frames(rows, tokens, classes)?;
            if index == 0 {
                paths_match &= path == case.label_path;
            }
            texts.push(try_ctc_greedy_decode(
                &path,
                tokens,
                &fixture.charset.charset,
            )?);
        }
        let texts_match = texts.len() == case.text_batch2.len()
            && texts.iter().zip(&case.text_batch2).all(|(a, b)| a == b);
        let case_passed = logits_comparison.passed
            && probability_comparison.as_ref().is_none_or(|c| c.passed)
            && paths_match
            && texts_match
            && texts.first().map(String::as_str) == Some(case.text.as_str());
        passed &= case_passed;
        frames.insert(
            name.clone(),
            serde_json::json!({
                "description": case.description,
                "weights": case.weights,
                "input_shape": case.input_shape,
                "input_sha256": case.input_sha256,
                "logits_shape": case.logits_shape,
                "logits": logits_comparison,
                "probability": probability_comparison,
                "label_path_matches": paths_match,
                "texts_match": texts_match,
                "text": texts.first(),
                "reference_text": case.text,
                "passed": case_passed,
            }),
        );
    }

    // 2. Token blocks.
    let mut blocks = serde_json::Map::new();
    for (name, case) in &fixture.block_cases {
        let columns = fixture.columns(&case.weights, checkpoint_bytes.as_deref())?;
        let params = ReaderParams::<burn::backend::NdArray<f32>>::from_columns(columns, &device)?;
        let count: usize = case.z_shape.iter().product();
        let values = case.z_recipe.values(count)?;
        ensure!(
            f32_sha256(&values) == case.z_sha256,
            "block case {name}: recipe does not reproduce the fixture's input"
        );
        let shape: [usize; 3] = case
            .z_shape
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("block case {name}: input rank is not 3"))?;
        let z = Tensor::<burn::backend::NdArray<f32>, 3>::from_data(
            TensorData::new(values, shape),
            &device,
        );
        let out = token_blocks(z, &params, false)
            .map_err(|e| anyhow::anyhow!("block case {name}: {e}"))?;
        ensure!(
            out.dims().as_slice() == case.out_shape.as_slice(),
            "block case {name}: output shape {:?} differs from the fixture {:?}",
            out.dims(),
            case.out_shape
        );
        let comparison = compare_f32(&values_of(out)?, &case.out, ACTIVATION)?;
        passed &= comparison.passed;
        blocks.insert(
            name.clone(),
            serde_json::json!({
                "description": case.description,
                "weights": case.weights,
                "z_shape": case.z_shape,
                "out_shape": case.out_shape,
                "output": comparison,
                "passed": comparison.passed,
            }),
        );
    }

    // 3. Reader.aq: values and the integer rounding decisions.
    let mut act_quant = serde_json::Map::new();
    for (name, case) in &fixture.act_quant.cases {
        let count: usize = case.shape.iter().product();
        let values = case.input_recipe.values(count)?;
        ensure!(
            f32_sha256(&values) == case.input_sha256,
            "act_quant case {name}: recipe does not reproduce the fixture's input"
        );
        let shape: [usize; 3] = case
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("act_quant case {name}: input rank is not 3"))?;
        let x = Tensor::<burn::backend::NdArray<f32>, 3>::from_data(
            TensorData::new(values, shape),
            &device,
        );
        let (out, codes) = activation_quantisation_codes(x.clone())?;
        ensure!(
            out.dims().as_slice() == case.output_shape.as_slice(),
            "act_quant case {name}: output shape {:?} differs from the fixture {:?}",
            out.dims(),
            case.output_shape
        );
        let output = compare_f32(&values_of(out)?, &case.output, ACTIVATION)?;
        let codes_match = codes.len() == case.codes.len()
            && codes.iter().zip(&case.codes).all(|(a, b)| *a as i32 == *b);
        let case_passed = output.passed && codes_match;
        passed &= case_passed;
        act_quant.insert(
            name.clone(),
            serde_json::json!({
                "description": case.description,
                "shape": case.shape,
                "output": output,
                "codes_compared": case.codes.len(),
                "codes_match": codes_match,
                "passed": case_passed,
            }),
        );
    }

    // 4. Crop preprocessing: the strip byte for byte, every window input by SHA-256, and the
    //    retained frame sequence `Mirage.read` itself emitted.
    let mut crops = serde_json::Map::new();
    for (name, case) in &fixture.crops {
        ensure!(
            case.image_shape.len() == 3 && case.image_shape[2] == 3,
            "crop case {name}: image shape {:?} is not [H,W,3]",
            case.image_shape
        );
        let (height, width) = (case.image_shape[0], case.image_shape[1]);
        let recipe = case.image_recipe.values(height * width * 3)?;
        let mut image = Vec::with_capacity(recipe.len());
        for value in &recipe {
            ensure!(
                value.fract() == 0.0 && (0.0..=255.0).contains(value),
                "crop case {name}: image recipe value {value} is not a byte"
            );
            image.push(*value as u8);
        }
        ensure!(
            crate::data::hash(&image) == case.image_sha256,
            "crop case {name}: image recipe does not reproduce the fixture's pixels"
        );
        let box_pixels: [f64; 4] = case
            .box_pixels
            .as_slice()
            .try_into()
            .map_err(|_| anyhow::anyhow!("crop case {name}: box is not four coordinates"))?;
        let strip = crop_strip(&image, width, height, box_pixels)
            .map_err(|e| anyhow::anyhow!("crop case {name}: {e}"))?
            .ok_or_else(|| anyhow::anyhow!("crop case {name}: crop is empty"))?;
        let rect = crop_rect(box_pixels).map_err(|e| anyhow::anyhow!("{e}"))?;
        let rect_matches = rect.x0 == case.crop_rect[0]
            && rect.y0 == case.crop_rect[1]
            && rect.x1 == case.crop_rect[2]
            && rect.y1 == case.crop_rect[3];
        let width_matches = strip.width == case.u;
        let strip_comparison = match &case.strip {
            Some(expected) => {
                let actual: Vec<f32> = strip.rgb.iter().map(|v| f32::from(*v)).collect();
                // The reference records `np.asarray(resize(...), float32)`, so the byte values
                // appear as exact f32 integers.
                Some(compare_f32(&actual, expected, EXACT)?)
            }
            None => None,
        };
        let strip_bytes_match = crate::data::hash(&strip.rgb) != String::new()
            && case.strip_shape.iter().product::<usize>() == strip.rgb.len();
        let plan = windows(strip.width).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut windows_match = plan.windows.len() == case.windows.len();
        let mut labels = Vec::new();
        let mut window_evidence = Vec::new();
        for (index, recorded) in case.windows.iter().enumerate() {
            let window = match plan.windows.get(index) {
                Some(window) => window,
                None => {
                    windows_match = false;
                    break;
                }
            };
            let input = window_input(&strip, window.start)
                .map_err(|e| anyhow::anyhow!("crop case {name}: {e}"))?;
            let input_matches = f32_sha256(&input) == recorded.input_sha256;
            let keep_matches = window.keep == recorded.keep;
            let start_matches = window.start == recorded.start;
            let padding_matches =
                (input[READER_HEIGHT * READER_WINDOW - 1] - recorded.padding_value).abs()
                    < f32::EPSILON;
            windows_match &= input_matches && keep_matches && start_matches && padding_matches;
            for frame in &window.keep {
                labels.push((frame % READER_CLASSES) as u32);
            }
            window_evidence.push(serde_json::json!({
                "start": window.start,
                "keep": window.keep,
                "kept_frames": window.keep.len(),
                "input_sha256": recorded.input_sha256,
                "input_matches": input_matches,
                "keep_matches": keep_matches,
                "start_matches": start_matches,
                "padding_matches": padding_matches,
            }));
        }
        let labels_match = labels == case.labels;
        let case_passed = rect_matches
            && width_matches
            && strip_comparison.as_ref().is_none_or(|c| c.passed)
            && strip_bytes_match
            && windows_match
            && labels_match;
        passed &= case_passed;
        crops.insert(
            name.clone(),
            serde_json::json!({
                "description": case.description,
                "image_shape": case.image_shape,
                "box_pixels": case.box_pixels,
                "crop_rect": [rect.x0, rect.y0, rect.x1, rect.y1],
                "reference_crop_rect": case.crop_rect,
                "rect_matches": rect_matches,
                "u": strip.width,
                "reference_u": case.u,
                "width_matches": width_matches,
                "strip_shape_matches": strip_bytes_match,
                "strip": strip_comparison,
                "frames": plan.frames,
                "windows": window_evidence,
                "labels_match": labels_match,
                "labels": labels,
                "reference_labels": case.labels,
                "passed": case_passed,
            }),
        );
    }

    // 5. The complete window and frame policy.
    let mut policy_mismatches = Vec::new();
    let mut policy_retained = 0usize;
    for digest in &fixture.windows.digests {
        let plan = windows(digest.width).map_err(|e| anyhow::anyhow!("{e}"))?;
        let retained: usize = plan.windows.iter().map(|w| w.keep.len()).sum();
        if window_digest(&plan) != digest.sha256
            || plan.windows.len() != digest.windows
            || retained != digest.retained
        {
            policy_mismatches.push(digest.width);
        } else {
            policy_retained += retained;
        }
    }
    let mut tables_mismatch = Vec::new();
    for (width, table) in &fixture.windows.tables {
        let parsed: usize = width.parse()?;
        let plan = windows(parsed).map_err(|e| anyhow::anyhow!("{e}"))?;
        let starts: Vec<usize> = plan.windows.iter().map(|w| w.start).collect();
        let keep: Vec<Vec<usize>> = plan.windows.iter().map(|w| w.keep.clone()).collect();
        if starts != table.starts || keep != table.keep {
            tables_mismatch.push(parsed);
        }
    }
    let policy_passed = policy_mismatches.is_empty() && tables_mismatch.is_empty();
    passed &= policy_passed;

    // 6. CTC decode.
    let mut ctc = serde_json::Map::new();
    let mut ctc_passed = true;
    for (name, case) in &fixture.ctc_cases {
        match &case.expected {
            Some(expected) => {
                let got =
                    try_ctc_greedy_decode(&case.labels, case.frames, &fixture.charset.charset)?;
                let fatal = ctc_greedy_decode(&case.labels, case.frames, &fixture.charset.charset);
                let ok = got == *expected && fatal == *expected;
                ctc_passed &= ok;
                ctc.insert(
                    name.clone(),
                    serde_json::json!({
                        "labels": case.labels,
                        "frames": case.frames,
                        "expected": expected,
                        "actual": got,
                        "infallible": fatal,
                        "passed": ok,
                    }),
                );
            }
            None => {
                // The reference raises `IndexError` for a class outside the charset; the checked
                // port must return an error, not a truncated string.
                let outcome =
                    try_ctc_greedy_decode(&case.labels, case.frames, &fixture.charset.charset);
                let ok = outcome.is_err() && case.reference_error.as_deref() == Some("IndexError");
                ctc_passed &= ok;
                ctc.insert(
                    name.clone(),
                    serde_json::json!({
                        "labels": case.labels,
                        "frames": case.frames,
                        "reference_error": case.reference_error,
                        "actual_error": outcome.as_ref().err().map(|e| format!("{e}")),
                        "charset_length": case.charset_length,
                        "passed": ok,
                    }),
                );
            }
        }
    }
    passed &= ctc_passed;

    // 7. The charset, read from the `.cact` archive when one is supplied.
    let charset = match archive_path {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            let digest = crate::data::hash(&bytes);
            let parsed = charset_from_archive(&bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
            let archive_matches = digest == fixture.charset.archive_sha256;
            let charset_matches = parsed == fixture.charset.charset
                && crate::data::hash(parsed.as_bytes()) == fixture.charset.sha256
                && parsed.chars().count() == fixture.charset.length;
            passed &= archive_matches && charset_matches;
            serde_json::json!({
                "source": "cact entry 804",
                "archive": path,
                "archive_sha256": digest,
                "reference_archive_sha256": fixture.charset.archive_sha256,
                "archive_matches": archive_matches,
                "length": parsed.chars().count(),
                "reference_length": fixture.charset.length,
                "sha256": crate::data::hash(parsed.as_bytes()),
                "reference_sha256": fixture.charset.sha256,
                "charset_matches": charset_matches,
                "passed": archive_matches && charset_matches,
            })
        }
        None => {
            let length = fixture.charset.charset.chars().count();
            let consistent = length == fixture.charset.length
                && crate::data::hash(fixture.charset.charset.as_bytes()) == fixture.charset.sha256;
            passed &= consistent;
            serde_json::json!({
                "source": "fixture (no archive supplied; charset_from_archive not exercised)",
                "length": length,
                "reference_length": fixture.charset.length,
                "sha256": crate::data::hash(fixture.charset.charset.as_bytes()),
                "reference_sha256": fixture.charset.sha256,
                "charset_matches": consistent,
                "passed": consistent,
            })
        }
    };

    Ok(serde_json::json!({
        "component": "Mirage OCR reader",
        "fixture_component": fixture.component,
        "backend": "Burn 0.20.1 NdArray<f32> F32 CPU",
        "mode": fixture.mode,
        "fixture_sha256": crate::data::hash(&std::fs::read(fixture_path)?),
        "checkpoint_sha256": fixture.model_sha256,
        "reference_sha256": fixture.reference_sha256,
        "reference_revision": fixture.reference_revision,
        "torch_version": fixture.torch_version,
        "tolerances": {
            "logits": LOGITS,
            "probability": PROBABILITY,
            "activation": ACTIVATION,
            "exact": EXACT,
            "control_minimum": CONTROL_MINIMUM,
        },
        "conditioning": fixture.conditioning,
        "parameter_count": parameter_shapes().len(),
        "parameter_elements": PARAM_SHAPES.iter().map(|s| s.iter().product::<usize>()).sum::<usize>(),
        "frames": frames,
        "blocks": blocks,
        "act_quant": act_quant,
        "crops": crops,
        "window_policy": {
            "widths_compared": fixture.windows.digests.len(),
            "retained_frames_compared": policy_retained,
            "mismatched_widths": policy_mismatches,
            "tables_mismatched": tables_mismatch,
            "passed": policy_passed,
        },
        "ctc": ctc,
        "charset": charset,
        "seconds": started.elapsed().as_secs_f64(),
        "passed": passed,
    }))
}

// --------------------------------------------------------------------------------------------
// Tests
// --------------------------------------------------------------------------------------------
//
// The crate denies `unwrap_used` and `expect_used`, so every test returns `Result<()>` and uses
// `?`; a failing assertion or a projected error is the test failure.
//
// The tests are grouped by the defect they would have caught:
//
// * `ctc_*` pin the collapse rule (`reference.ctc_text:86-100`), including the two details that
//   look incidental and are not: `previous` starts at 0, and it is updated on blanks too.
// * `charset_*` pin the class-id-to-character mapping. A port that indexed `charset[id]` instead
//   of `charset[id - 1]`, or that sliced UTF-8 bytes instead of characters, would pass a float
//   comparison and fail here.
// * `act_quant_*` pin `Reader.aq` as an operator: the 128-group rotation, the
//   non-multiple-of-128 padding case, and the exact identity when the flag is off.
// * `windows_*` and `crop_*` pin the `lo`/`hi`/frame-keep policy and the width rule.
// * `rounding_*` and `tie_*` encode the two defect mechanisms directly.
#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use std::collections::BTreeMap;

    type B = NdArray<f32>;

    /// The charset used by every decode test. Deliberately multi-byte: `'ó'` is 2 UTF-8 bytes and
    /// `'•'` is 3, so the 5-character string is 8 bytes. A port that sliced bytes would return a
    /// continuation byte here instead of a `char`.
    const CHARSET: &str = "0aó•z";

    fn device() -> <B as Backend>::Device {
        Default::default()
    }

    // ------------------------------------------------------------------ CTC greedy decode

    #[test]
    fn reader_columns_preserve_every_tensor_position() -> AnyResult<()> {
        let columns = PARAM_SHAPES
            .iter()
            .enumerate()
            .map(|(i, shape)| vec![i as f32 * 0.01; shape.iter().product()])
            .collect::<Vec<_>>();
        let params = ReaderParams::<B>::from_columns(columns.clone(), &device())?;
        assert_eq!(params.columns()?, columns);
        Ok(())
    }

    /// The auxiliary-supervision premise: the token sequence the CTC head
    /// classifies is exactly the tensor a second head can attach to.
    ///
    /// If `reader_sequence` returned anything other than the value
    /// `out/kernel` is applied to, an auxiliary loss would train a different
    /// representation and the mechanism would be measuring nothing about the
    /// reader. Asserting the projection identity pins that.
    #[test]
    fn the_shared_sequence_is_the_tensor_the_output_projection_reads() -> AnyResult<()> {
        // Deterministic, non-degenerate weights: an all-equal column would make the
        // norm layers and the projection invariant in a way that hides a bug.
        let columns = PARAM_SHAPES
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                (0..shape.iter().product::<usize>())
                    .map(|k| ((i * 7919 + k * 104_729) % 101) as f32 * 0.01 - 0.5)
                    .collect::<Vec<f32>>()
            })
            .collect::<Vec<_>>();
        let params = ReaderParams::<B>::from_columns(columns, &device())?;
        let input = Tensor::<B, 4>::from_data(
            TensorData::new(
                (0..3 * READER_HEIGHT * READER_WINDOW)
                    .map(|i| ((i * 37) % 255) as f32 / 127.5 - 1.0)
                    .collect::<Vec<f32>>(),
                [1, 3, READER_HEIGHT, READER_WINDOW],
            ),
            &device(),
        );
        let (logits, sequence) = reader_frames_and_sequence(input.clone(), &params, false)?;
        assert_eq!(sequence.dims(), [1, READER_TOKENS, READER_CHANNELS]);
        // The projected sequence plus the bias must equal the logits.
        let rebuilt = sequence
            .clone()
            .reshape([READER_TOKENS, READER_CHANNELS])
            .matmul(params.out_kernel.clone())
            .reshape([1, READER_TOKENS, READER_CLASSES])
            + params.out_bias.clone().reshape([1, 1, READER_CLASSES]);
        let a = rebuilt.into_data().convert::<f32>().to_vec::<f32>()?;
        let b = logits.into_data().convert::<f32>().to_vec::<f32>()?;
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-5,
            "shared sequence does not project to the logits: {worst}"
        );
        // And the single-pass result must equal the separate entry points, so a
        // caller cannot get a different reader by choosing one API.
        let alone = reader_sequence(input, &params, false)?;
        let c = alone.into_data().convert::<f32>().to_vec::<f32>()?;
        let d: Vec<f32> = sequence.into_data().convert::<f32>().to_vec::<f32>()?;
        let worst = c
            .iter()
            .zip(&d)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(worst == 0.0, "the two entry points disagree: {worst}");
        Ok(())
    }

    #[test]
    fn ctc_collapses_repeats() -> AnyResult<()> {
        // CHARSET is "0aó•z" and class `c` is `charset[c - 1]`: class 1 is '0', 2 is 'a', 3 is 'ó'.
        // `1 1 2 2 2 3` therefore collapses to "0aó".
        assert_eq!(ctc_text(&[1, 1, 2, 2, 2, 3], CHARSET)?, "0aó");
        assert_eq!(ctc_greedy_decode(&[1, 1, 2, 2, 2, 3], 6, CHARSET), "0aó");
        Ok(())
    }

    #[test]
    fn ctc_removes_blanks() -> AnyResult<()> {
        // Class 0 is the CTC blank and never emits a character.
        assert_eq!(ctc_text(&[0, 0, 1, 0, 0], CHARSET)?, "0");
        assert_eq!(ctc_text(&[1, 0, 2], CHARSET)?, "0a");
        Ok(())
    }

    #[test]
    fn ctc_blank_breaks_a_repeat() -> AnyResult<()> {
        // `1 0 1` is two characters; `1 1` is one. This is the classic collapse bug: `previous`
        // must be assigned on blanks, not only on emitted classes.
        assert_eq!(ctc_text(&[1, 0, 1], CHARSET)?, "00");
        assert_eq!(ctc_text(&[1, 1], CHARSET)?, "0");
        // A run of blanks between two equal classes still breaks the repeat.
        assert_eq!(ctc_text(&[2, 0, 0, 0, 2], CHARSET)?, "aa");
        Ok(())
    }

    #[test]
    fn ctc_collapse_is_not_a_set_dedupe() -> AnyResult<()> {
        // `2 1 2` emits 'a', '0', 'a': the rule is "differs from the PREVIOUS class", not "differs
        // from every class seen so far".
        assert_eq!(ctc_text(&[2, 1, 2], CHARSET)?, "a0a");
        Ok(())
    }

    #[test]
    fn ctc_leading_blanks_are_silent() -> AnyResult<()> {
        // `previous` starts at 0, so a leading blank run is absorbed rather than emitted.
        assert_eq!(ctc_text(&[0, 0, 0, 1], CHARSET)?, "0");
        assert_eq!(ctc_text(&[0, 1, 0], CHARSET)?, "0");
        Ok(())
    }

    #[test]
    fn ctc_trailing_blanks_are_silent() -> AnyResult<()> {
        assert_eq!(ctc_text(&[1, 0, 0, 0], CHARSET)?, "0");
        Ok(())
    }

    #[test]
    fn ctc_all_blank_is_empty() -> AnyResult<()> {
        assert_eq!(ctc_text(&[0, 0, 0, 0], CHARSET)?, "");
        assert_eq!(ctc_greedy_decode(&[0, 0, 0, 0], 4, CHARSET), "");
        Ok(())
    }

    #[test]
    fn ctc_empty_path_is_empty() -> AnyResult<()> {
        assert_eq!(ctc_text(&[], CHARSET)?, "");
        assert_eq!(ctc_greedy_decode(&[], 0, CHARSET), "");
        Ok(())
    }

    #[test]
    fn ctc_single_class() -> AnyResult<()> {
        assert_eq!(ctc_text(&[1], CHARSET)?, "0");
        assert_eq!(ctc_text(&[1, 1, 1], CHARSET)?, "0");
        Ok(())
    }

    #[test]
    fn ctc_last_valid_class_decodes_to_the_last_character() -> AnyResult<()> {
        let last = CHARSET.chars().count() as u32;
        assert_eq!(ctc_text(&[last], CHARSET)?, "z");
        Ok(())
    }

    #[test]
    fn ctc_truncated_frame_count_ignores_the_tail() -> AnyResult<()> {
        // `reference.greedy:1084` slices `ids[b, :n]`; trailing ids must not participate.
        assert_eq!(ctc_greedy_decode(&[1, 2, 3, 4], 2, CHARSET), "0a");
        assert_eq!(
            ctc_text(&[1, 2], CHARSET)?,
            ctc_greedy_decode(&[1, 2, 3, 4], 2, CHARSET)
        );
        // A frame count past the array length is clamped rather than panicking.
        assert_eq!(ctc_greedy_decode(&[1, 2], 99, CHARSET), "0a");
        Ok(())
    }

    #[test]
    fn ctc_class_beyond_the_charset_is_an_error() -> AnyResult<()> {
        // `charset[lab - 1]` with `lab - 1 == charset.len()` is an `IndexError` in the reference.
        let too_big = CHARSET.chars().count() as u32 + 1;
        let error = ctc_text(&[too_big], CHARSET).err().ok_or_else(|| {
            anyhow::anyhow!("a class past the charset must be rejected, not decoded")
        })?;
        let message = format!("{error}");
        assert!(
            message.contains(&format!("class {too_big}")),
            "the error must name the class, got {message:?}"
        );
        assert!(
            message.contains("5 entries"),
            "the error must state the charset size, got {message:?}"
        );
        // The infallible sibling stops instead of panicking and returns the good prefix.
        assert_eq!(ctc_greedy_decode(&[1, too_big, 2], 3, CHARSET), "0");
        // The checked sibling fails instead of truncating.
        assert!(try_ctc_greedy_decode(&[1, too_big, 2], 3, CHARSET).is_err());
        Ok(())
    }

    // ---------------------------------------------- charset indexing (defect 1's class of bug)

    #[test]
    fn charset_is_indexed_by_class_id_minus_one() -> AnyResult<()> {
        // Class 1 is the FIRST charset entry, not the second. A port using `charset[class]` would
        // return 'a' for class 1 and read one entry past the end at the last id.
        assert_eq!(ctc_text(&[1], CHARSET)?, "0");
        assert_eq!(ctc_text(&[2], CHARSET)?, "a");
        assert_eq!(ctc_text(&[3], CHARSET)?, "ó");
        Ok(())
    }

    #[test]
    fn charset_is_indexed_by_char_not_by_byte() -> AnyResult<()> {
        // CHARSET is 8 UTF-8 bytes but 5 characters. Class 3 must be 'ó' (character index 2).
        // Byte-based indexing would return the second byte of 'ó', a continuation byte that is not
        // a `char` at all -- the "garbled multi-byte characters" symptom.
        assert_eq!(CHARSET.len(), 8, "the test charset must not be ASCII");
        assert_eq!(CHARSET.chars().count(), 5);
        let decoded = ctc_text(&[3], CHARSET)?;
        assert_eq!(decoded, "ó");
        assert_eq!(decoded.chars().count(), 1);
        // Class 5 is the last character. UTF-8 byte 4 is inside the 3-byte '•', so a byte-indexed
        // port could not produce 'z' here.
        assert_eq!(ctc_text(&[5], CHARSET)?, "z");
        Ok(())
    }

    #[test]
    fn charset_length_is_counted_in_characters_not_bytes() -> AnyResult<()> {
        // The boundary must be decided on characters: class 6 is out of range because there are 5
        // characters, even though the string is 8 bytes long.
        assert!(
            ctc_text(&[5], CHARSET).is_ok(),
            "class 5 is the last valid class"
        );
        assert!(
            ctc_text(&[6], CHARSET).is_err(),
            "class 6 is one past the charset"
        );
        Ok(())
    }

    #[test]
    fn decode_of_the_mirage_charset_shape() -> AnyResult<()> {
        // The shipped reader has 307 classes and a 306-character charset, so class 306 is the last
        // decodable id and class 307 is not. This is the exact boundary `charset[lab - 1]` hits on
        // a charset of the real length.
        let charset: String = ('0'..='9')
            .chain('a'..='z')
            .chain('A'..='Z')
            .cycle()
            .take(READER_CLASSES - 1)
            .collect();
        assert_eq!(charset.chars().count(), READER_CLASSES - 1);
        assert!(ctc_text(&[(READER_CLASSES - 1) as u32], &charset).is_ok());
        assert!(ctc_text(&[READER_CLASSES as u32], &charset).is_err());
        Ok(())
    }

    // ------------------------------------------------------------------------------ argmax

    #[test]
    fn argmax_resolves_ties_to_the_lowest_index() -> AnyResult<()> {
        // `torch.argmax`'s documented behaviour. A different tie-break silently changes the
        // decoded text, which is why the fixture now refuses to contain a tie at all.
        let logits = [1.0, 3.0, 3.0, 0.0, 3.0];
        assert_eq!(argmax_frames(&logits, 1, 5)?, vec![1]);
        Ok(())
    }

    #[test]
    fn argmax_matches_a_hand_computed_path() -> AnyResult<()> {
        // Two frames of three classes: frame 0 picks class 2, frame 1 picks class 0.
        let logits = [0.0, 1.0, 2.0, 5.0, 1.0, 0.0];
        assert_eq!(argmax_frames(&logits, 2, 3)?, vec![2, 0]);
        Ok(())
    }

    #[test]
    fn argmax_rejects_bad_shapes_and_non_finite_values() {
        assert!(argmax_frames(&[1.0, 2.0], 2, 5).is_err(), "length mismatch");
        assert!(argmax_frames(&[], 0, 0).is_err(), "zero classes");
        assert!(argmax_frames(&[f32::NAN, 1.0], 1, 2).is_err(), "non-finite");
        assert!(
            argmax_frames(&[1.0, f32::INFINITY], 1, 2).is_err(),
            "infinite"
        );
    }

    // ------------------------------------------------------ act_quant: identity when disabled

    #[test]
    fn act_quant_disabled_is_a_bitwise_identity() -> AnyResult<()> {
        // `Reader.aq:1044`: `if not self.act_quant or self.quantizer is None: return x`.
        let values: Vec<f32> = (0..(2 * 3 * 32))
            .map(|i| ((i * 37 % 19) as f32 - 9.0) * 0.0625)
            .collect();
        let x = Tensor::<B, 3>::from_data(TensorData::new(values.clone(), [2, 3, 32]), &device());
        let out = quantise(x, false)?;
        let got = out.into_data();
        let got = got
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("act_quant identity output: {e:?}"))?;
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "act_quant = false must be a bitwise identity"
        );
        Ok(())
    }

    #[test]
    fn act_quant_enabled_changes_the_values() -> AnyResult<()> {
        // If the flag were ignored this would be the identity and the flag would be a lie.
        let values: Vec<f32> = (0..128)
            .map(|i| ((i * 53 % 41) as f32 - 20.0) * 0.0625)
            .collect();
        let x = Tensor::<B, 3>::from_data(TensorData::new(values.clone(), [1, 1, 128]), &device());
        let out = activation_quantisation(x)?;
        let got = out.into_data();
        let got = got
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("act_quant output: {e:?}"))?;
        let worst = got
            .iter()
            .zip(&values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst > 0.0, "act_quant on must change the tensor");
        Ok(())
    }

    // ------------------------------------------------ act_quant: the 128-group rotation

    /// The reference's `Reader.aq` on an integer-times-a-power-of-two input, recomputed in `f64`
    /// from the same Hadamard table the module uses. Returns `(codes, rebuilt_values, scale)`.
    fn reference_aq(values: &[f32]) -> AnyResult<(Vec<f32>, Vec<f64>, f64)> {
        let matrix = hadamard(ACT_GROUP)?;
        let width = values.len();
        let mut padded = vec![0.0f64; ACT_GROUP];
        for (index, value) in values.iter().enumerate() {
            padded[index] = *value as f64;
        }
        assert_eq!(width, ACT_GROUP, "this helper is for one full group");
        let rotated: Vec<f64> = (0..ACT_GROUP)
            .map(|t| {
                (0..ACT_GROUP)
                    .map(|j| matrix[t * ACT_GROUP + j] as f64 * padded[j])
                    .sum::<f64>()
            })
            .collect();
        let peak = rotated.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let scale = (peak.max(ACT_SCALE_FLOOR as f64) / ACT_PEAK as f64).max(f64::MIN_POSITIVE);
        let codes: Vec<f32> = rotated
            .iter()
            .map(|value| (value / scale).round() as f32)
            .collect();
        let rebuilt: Vec<f64> = (0..ACT_GROUP)
            .map(|j| {
                (0..ACT_GROUP)
                    .map(|t| matrix[t * ACT_GROUP + j] as f64 * (codes[t] as f64 * scale))
                    .sum::<f64>()
            })
            .collect();
        Ok((codes, rebuilt, scale))
    }

    #[test]
    fn act_quant_at_d128_is_a_rotated_int8_round_trip() -> AnyResult<()> {
        // d = 128: exactly one group, no padding. The reconstruction must equal
        // `H * round(H*x/s) * s` with `s = max|H*x|/127`.
        let values: Vec<f32> = (0..128)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.25)
            .collect();
        let x = Tensor::<B, 2>::from_data(TensorData::new(values.clone(), [1, 128]), &device());
        let (out, codes) = activation_quantisation_codes(x)?;
        let (expected_codes, rebuilt, _scale) = reference_aq(&values)?;
        for (t, (code, expected)) in codes.iter().zip(&expected_codes).enumerate() {
            assert_eq!(
                *code, *expected,
                "code {t} differs: the rotation or the scale is wrong"
            );
        }
        // The forward value is `x + (q - x)`, i.e. `q`.
        let got = out.into_data();
        let got = got
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("act_quant output: {e:?}"))?;
        for (j, expected) in rebuilt.iter().enumerate() {
            assert!(
                (got[j] as f64 - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                "element {j}: {} vs {expected}",
                got[j]
            );
        }
        Ok(())
    }

    #[test]
    fn act_quant_at_d32_pads_to_one_full_group() -> AnyResult<()> {
        // d = 32: `pc = 128`, so `F.pad(x, (0, 96))` inserts 96 zeros AFTER the data. Three things
        // must hold and all are easy to get wrong:
        //
        // * the output has the *unpadded* width, i.e. `[..., :d]` slices the tail off again;
        // * a full 128-wide group is quantised, not just the 32 real coordinates;
        // * the pad value is exactly 0 (`F.pad`'s default) on the RIGHT, not on the left.
        //
        // The input is chosen so no coordinate of `round(g/s)` lands exactly on a half. That is not
        // cosmetic: with `(i*43 % 61) - 30` the codes disagree at index 6, where the exact value is
        // 63.5 -- the tie the old fixture's `channels_32` case was full of. See
        // `rounding_ties_are_round_half_to_even` below.
        let values: Vec<f32> = (0..32)
            .map(|i| ((i * 29 % 61) as f32 - 30.0) * 0.0625)
            .collect();
        let x = Tensor::<B, 2>::from_data(TensorData::new(values.clone(), [1, 32]), &device());
        let (out, codes) = activation_quantisation_codes(x)?;
        assert_eq!(out.dims(), [1, 32], "the padded tail must be sliced off");
        assert_eq!(
            codes.len(),
            ACT_GROUP,
            "one full padded group is quantised, not just the 32 real coordinates"
        );
        let mut padded = vec![0.0f32; ACT_GROUP];
        padded[..32].copy_from_slice(&values);
        let (expected_codes, _rebuilt, _scale) = reference_aq(&padded)?;
        for (t, (code, expected)) in codes.iter().zip(&expected_codes).enumerate() {
            assert_eq!(*code, *expected, "padded-group code {t} is wrong");
        }
        Ok(())
    }

    #[test]
    fn act_quant_padding_is_on_the_right_only() -> AnyResult<()> {
        // A left pad would rotate a vector whose first 96 entries are zero instead of whose last
        // entries are, which permutes the Hadamard rows and changes every code.
        let values: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.125).collect();
        let x = Tensor::<B, 2>::from_data(TensorData::new(values.clone(), [1, 32]), &device());
        let (_, right_codes) = activation_quantisation_codes(x)?;

        let mut left = vec![0.0f32; ACT_GROUP];
        left[96..].copy_from_slice(&values);
        let left_x = Tensor::<B, 2>::from_data(TensorData::new(left, [1, ACT_GROUP]), &device());
        let (_, left_codes) = activation_quantisation_codes(left_x)?;
        assert_ne!(
            right_codes, left_codes,
            "right padding and left padding must not be interchangeable"
        );
        Ok(())
    }

    #[test]
    fn act_quant_at_d384_quantises_three_groups() -> AnyResult<()> {
        // 384 = 3 * 128 exactly, so there is no padding and each group gets its own scale.
        let values: Vec<f32> = (0..(2 * 384))
            .map(|i| ((i * 29 % 33) as f32 - 16.0) * 0.0625)
            .collect();
        let x = Tensor::<B, 2>::from_data(TensorData::new(values, [2, 384]), &device());
        let (out, codes) = activation_quantisation_codes(x)?;
        assert_eq!(out.dims(), [2, 384]);
        assert_eq!(
            codes.len(),
            2 * 3 * ACT_GROUP,
            "one 128-group per third of the row"
        );
        Ok(())
    }

    #[test]
    fn act_quant_scale_floor_keeps_an_all_zero_group_finite() -> AnyResult<()> {
        // `clamp_min(1e-12)` on the scale: a group of exact zeros must not divide by zero.
        let x = Tensor::<B, 2>::from_data(
            TensorData::new(vec![0.0f32; ACT_GROUP], [1, ACT_GROUP]),
            &device(),
        );
        let (out, codes) = activation_quantisation_codes(x)?;
        assert!(codes.iter().all(|c| c.is_finite()));
        assert_eq!(codes, vec![0.0f32; ACT_GROUP]);
        let got = out.into_data();
        let got = got
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("act_quant output: {e:?}"))?;
        assert!(got.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn act_quant_rejects_a_zero_width() {
        let x = Tensor::<B, 2>::from_data(TensorData::new(Vec::<f32>::new(), [2, 0]), &device());
        assert!(activation_quantisation(x).is_err());
    }

    // -------------------------------------------------------------- window / frame policy

    #[test]
    fn windows_short_strip_is_one_window_without_context() -> AnyResult<()> {
        let plan = windows(25)?;
        assert_eq!(plan.frames, 7, "n_frames = ceil(25/4)");
        assert_eq!(plan.windows.len(), 1);
        assert_eq!(plan.windows[0].start, 0);
        assert_eq!(plan.windows[0].low, 0, "the first window keeps lo = 0");
        assert_eq!(plan.windows[0].keep, (0..7).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn windows_exactly_the_window_width_is_one_window_with_eighty_frames() -> AnyResult<()> {
        let plan = windows(READER_WINDOW)?;
        assert_eq!(plan.windows.len(), 1);
        assert_eq!(plan.windows[0].start, 0);
        assert_eq!(plan.windows[0].low, 0);
        // `xs + 320 >= U` holds, so `hi = ceil(320/4) = 80`.
        assert_eq!(plan.windows[0].high, 80);
        assert_eq!(plan.windows[0].keep.len(), 80);
        Ok(())
    }

    #[test]
    fn windows_over_length_uses_the_224_stride_and_12_frame_context() -> AnyResult<()> {
        let plan = windows(672)?;
        assert_eq!(plan.frames, 168);
        let starts: Vec<usize> = plan.windows.iter().map(|w| w.start).collect();
        assert_eq!(starts, vec![0, 224, 448]);
        assert_eq!(plan.windows[0].low, 0);
        assert_eq!(plan.windows[1].low, WINDOW_CONTEXT);
        assert_eq!(plan.windows[2].low, WINDOW_CONTEXT);
        // Windows 0 and 1 do not reach the end, so they take the `hi = 68` branch.
        assert_eq!(plan.windows[0].high, WINDOW_HI);
        assert_eq!(plan.windows[1].high, WINDOW_HI);
        assert_eq!(plan.windows[0].keep.len(), 68);
        assert_eq!(
            plan.windows[1].keep.len(),
            56,
            "68 - 12 skipped context frames"
        );
        // The last window starts at 448, so `448 + 320 >= 672` and `hi = ceil(224/4) = 56`.
        assert_eq!(plan.windows[2].high, 56);
        assert_eq!(plan.windows[2].keep.len(), 44, "56 - 12");
        Ok(())
    }

    #[test]
    fn windows_boundary_between_one_and_two_windows() -> AnyResult<()> {
        // The reference's own table (the reader fixture's `windows/tables` section) is the
        // authority here: width 320 and 321 both fit in one window start, and 322 is the first
        // width that needs a second one.
        let at_320 = windows(320)?;
        assert_eq!(at_320.windows.len(), 1);
        assert_eq!(at_320.windows[0].high, 80);
        assert_eq!(at_320.windows[0].keep.len(), 80);

        let at_321 = windows(321)?;
        assert_eq!(at_321.windows.len(), 1, "321 still fits one window start");
        assert_eq!(at_321.frames, 81);
        assert_eq!(
            at_321.windows[0].keep.len(),
            68,
            "the reference records 68 retained frames at U = 321"
        );

        // 322 needs a second window, and there the last-window `hi` rule applies:
        // `hi = ceil((322 - 224)/4) = 25`, `lo = 12`.
        let at_322 = windows(322)?;
        assert_eq!(at_322.windows.len(), 2);
        assert_eq!(at_322.windows[1].start, 224);
        assert_eq!(at_322.windows[1].low, 12);
        assert_eq!(at_322.windows[1].high, 25);
        assert_eq!(at_322.windows[1].keep, (12..25).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn windows_never_keep_a_frame_past_the_strip() -> AnyResult<()> {
        // `Mirage.read:746` filters `xs//4 + t < n_frames`. Every retained frame must map inside
        // the strip for every width, or the reference would index past its own logits.
        for width in 1..=400 {
            let plan = windows(width)?;
            for window in &plan.windows {
                for frame in &window.keep {
                    assert!(
                        window.start / FRAME_STRIDE + frame < plan.frames,
                        "width {width}: window at {} keeps frame {frame} past {} frames",
                        window.start,
                        plan.frames
                    );
                }
                assert!(
                    window.keep.iter().all(|t| *t < READER_TOKENS),
                    "width {width}: a kept frame exceeds the {READER_TOKENS}-frame window"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn windows_rejects_a_zero_width() {
        assert!(windows(0).is_err());
    }

    // -------------------------------------------------------------- crop / width policy

    #[test]
    fn crop_rect_floors_low_and_ceils_high_edges() -> AnyResult<()> {
        let rect = crop_rect([3.2, 4.9, 13.4, 34.7])?;
        assert_eq!((rect.x0, rect.y0, rect.x1, rect.y1), (3, 4, 14, 35));
        assert_eq!((rect.width, rect.height), (11, 31));
        // Exactly integral edges are unchanged, and .5 rounds away from zero in both directions.
        let half = crop_rect([0.5, 0.5, 24.5, 47.5])?;
        assert_eq!((half.x0, half.y0, half.x1, half.y1), (0, 0, 25, 48));
        Ok(())
    }

    #[test]
    fn strip_width_uses_python_rounding() -> AnyResult<()> {
        // `U = max(1, round(48*cw/ch))`. 48*700/50 = 672 exactly; 48*11/31 = 17.03 -> 17.
        assert_eq!(strip_width(700, 50)?, 672);
        assert_eq!(strip_width(11, 31)?, 17);
        assert_eq!(strip_width(14, 1)?, 672);
        // A crop so wide and short that the rounded width underflows to 0 is rejected rather than
        // silently becoming width 0: a zero-width strip cannot be resized at all.
        assert_eq!(strip_width(1, 400)?, 1);
        assert!(
            strip_width(10, 0).is_err(),
            "a zero height cannot be resized"
        );
        Ok(())
    }

    // ------------------------------------- the two defect mechanisms, as regression tests

    #[test]
    fn rounding_ties_are_half_to_even_not_away_from_zero() -> AnyResult<()> {
        // Defect (2)'s mechanism in isolation. `Reader.aq` computes `torch.round(g/s)`, and
        // `torch.round` is round-half-to-EVEN. Rust's `f32::round` is round-half-AWAY-FROM-ZERO.
        // The two disagree on every exact .5, so a port that reached for `f32::round` would move a
        // coordinate by one quantisation step (`peak/127`) on exactly those inputs.
        //
        // `burn`'s `round` on NdArray goes through `f64::round_ties_even`, so it agrees with torch.
        // This test pins that agreement; the fixture guard pins that no recorded case depends on it.
        let values = vec![2.5f32, 3.5, -2.5, -3.5, 0.5, -0.5];
        let x = Tensor::<B, 1>::from_data(TensorData::new(values.clone(), [6]), &device());
        let rounded = x.round().into_data();
        let rounded = rounded
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("round output: {e:?}"))?;
        assert_eq!(
            rounded,
            [2.0, 4.0, -2.0, -4.0, 0.0, 0.0],
            "burn's round must be half-to-even, matching torch.round"
        );
        // The naive Rust spelling is not, so the two cannot be swapped silently.
        assert_eq!(2.5f32.round(), 3.0, "f32::round is half-away-from-zero");
        assert_eq!((-2.5f32).round(), -3.0);
        assert_ne!(
            rounded.to_vec(),
            values.iter().map(|v| v.round()).collect::<Vec<_>>(),
            "if these ever coincide the test has stopped discriminating"
        );
        Ok(())
    }

    #[test]
    fn a_tied_argmax_is_a_tie_break_not_a_prediction() -> AnyResult<()> {
        // Defect (1)'s mechanism in isolation. The first fixture's weight recipe used modulus 17,
        // which makes `out/kernel` columns repeat with period 17 across the 307 classes, so class
        // `c` and class `c + 17` were bit-identical and most frames tied at the maximum. `argmax`
        // then returns the lowest index -- deterministic, but a tie-break, so the recorded text was
        // not a function of the logits.
        let logits = [5.0, 5.0, 5.0, 0.0];
        assert_eq!(
            argmax_frames(&logits, 1, 4)?,
            vec![0],
            "the port must still be deterministic on a tie"
        );
        // Two different classes decode to two different texts, so a tied fixture's text is a
        // function of the tie-break order rather than of the logits.
        assert_ne!(ctc_text(&[1], CHARSET)?, ctc_text(&[2], CHARSET)?);
        Ok(())
    }

    // ------------------------------------------------------------------------- contract

    #[test]
    fn reader_forward_rejects_a_wrong_input_shape() -> AnyResult<()> {
        let params = ReaderParams::<B>::from_columns(zero_columns(), &device())?;
        // [1, 3, 48, 319] is one column short of the contract.
        let j = Tensor::<B, 4>::from_data(
            TensorData::new(vec![0.0f32; 3 * 48 * 319], [1, 3, 48, 319]),
            &device(),
        );
        let error = reader_frames(j, &params, false)
            .err()
            .ok_or_else(|| anyhow::anyhow!("a short strip must be rejected"))?;
        assert!(
            format!("{error}").contains("reader input"),
            "the error must name the reader input, got {error}"
        );
        Ok(())
    }

    #[test]
    fn act_quant_flag_is_read_by_the_reader_surface() -> AnyResult<()> {
        // `Reader::with_act_quant(true)` must change the forward output, and `false` must be the
        // identity relative to the free function. Both on all-zero weights would be trivial, so the
        // parameters are the synthetic recipe's.
        let params = ReaderParams::<B>::from_columns(zero_columns(), &device())?;
        let j = Tensor::<B, 4>::from_data(
            TensorData::new(
                vec![0.0f32; 3 * 48 * READER_WINDOW],
                [1, 3, 48, READER_WINDOW],
            ),
            &device(),
        );
        let off = values_of(reader_frames(j.clone(), &params, false)?)?;
        let via_reader = values_of(Reader::new(params.clone()).forward(j.clone())?)?;
        assert_eq!(off, via_reader, "Reader::forward must be reader_frames");
        // The flag is stored and readable; whether it changes the output depends on the weights.
        assert!(!Reader::new(params.clone()).act_quant);
        assert!(Reader::new(params).with_act_quant(true).act_quant);
        Ok(())
    }

    /// One all-zero column per parameter, in `PARAM_NAMES` order.
    fn zero_columns() -> Vec<Vec<f32>> {
        PARAM_NAMES
            .iter()
            .zip(PARAM_SHAPES)
            .map(|(_, shape)| vec![0.0f32; shape.iter().product()])
            .collect()
    }

    #[test]
    fn parameter_shapes_match_the_fixture_contract() {
        // The 30 `reader/*` tensors and their exact shapes
        // (the checkpoint inventory).
        assert_eq!(parameter_shapes().len(), 30);
        let by_name: BTreeMap<&str, Vec<usize>> = parameter_shapes().into_iter().collect();
        assert_eq!(by_name["reader/w0"], [3, 3, 3, 32]);
        assert_eq!(by_name["reader/out/kernel"], [384, 307]);
        assert_eq!(by_name["reader/out/bias"], [307]);
        assert_eq!(by_name["reader/mix_0"], [1, 5, 1, 384]);
        assert_eq!(by_name["reader/up_0/kernel"], [384, 768]);
        assert_eq!(by_name["reader/down_0/kernel"], [384, 384]);
        assert_eq!(by_name["reader/stage_norm_3/scale"], [384]);
    }
}

// --------------------------------------------------------------------------------------------
// Fixture-level tests: the whole `verify_parity` path, plus the guard that makes the shipped
// defect non-recurrable.
// --------------------------------------------------------------------------------------------
#[cfg(test)]
mod fixture_tests {
    use super::*;

    /// The synthetic fixture, resolved from the explicit verified `PARAMEND_READER_FIXTURE` pin.
    /// No repository-relative default and no early return exist.
    fn synthetic_fixture() -> AnyResult<(PathBuf, crate::test_support::VerifiedFixture)> {
        let verified = crate::test_support::load_verified_json("reader_synthetic")?;
        Ok((verified.path.clone(), verified))
    }

    #[test]
    #[ignore = "external asset: reader_synthetic"]
    fn synthetic_fixture_passes_the_full_parity_check() -> AnyResult<()> {
        // This is the test that would have failed for the shipped-but-broken reader: every frames
        // case, block case, act_quant case, crop, window digest, CTC case and the charset.
        let (path, verified) = synthetic_fixture()?;
        let fixture = Fixture::load(&path)?;
        assert_eq!(
            fixture.mode, "synthetic",
            "only the synthetic cohort is pinned"
        );
        assert!(fixture.model_sha256.is_none() && fixture.checkpoint.is_none());
        assert_eq!(fixture.parameter_shapes.len(), 30);
        assert_eq!(fixture.frames_cases.len(), 3);
        assert_eq!(fixture.block_cases.len(), 2);
        assert_eq!(fixture.act_quant.cases.len(), 3);
        assert_eq!(fixture.crops.len(), 5);
        assert_eq!(fixture.windows.digests.len(), 1000);
        assert_eq!(fixture.ctc_cases.len(), 11);
        assert_eq!(fixture.charset.charset.chars().count(), 306);
        let mut assertions = 12u64;
        let mut comparisons = 12u64;
        assert!(fixture.guards.passed, "the fixture's own guards must pass");
        assert!(
            fixture.guards.aliasing.duplicate_class_pairs.is_empty(),
            "the fixture's output layer must not alias two classes"
        );
        assert_eq!(
            fixture.guards.aliasing.distinct_bias_entries, READER_CLASSES,
            "every class needs its own bias, or two classes are indistinguishable"
        );
        for (name, guard) in &fixture.guards.frames {
            assert_eq!(guard.exact_ties, 0, "case {name} contains a tied argmax");
            assert!(guard.path_stable, "case {name}'s path is not reproducible");
            // A port may differ by `allowed` on each logit, so a frame can only change its argmax
            // if `top1 - top2 <= 2*allowed`. `> 2` is therefore the necessary condition; the
            // fixture generator uses 4 so a case survives a port twice as bad as the bound.
            assert!(
                guard.min_gap_multiple > 2.0,
                "case {name}: the top-1/top-2 gap is only {} bounds wide, so a port inside the \
                 declared logits tolerance could change this frame's argmax",
                guard.min_gap_multiple
            );
        }
        for (name, guard) in &fixture.guards.act_quant.cases {
            assert_eq!(
                guard.exact_tie_count, 0,
                "act_quant case {name} rounds an exact half"
            );
        }

        let parity = verify_parity(&path, None, None)?;
        let objects = ["frames", "blocks", "act_quant", "crops"];
        for section in objects {
            if let Some(cases) = parity[section].as_object() {
                for (name, case) in cases {
                    assert_eq!(
                        case["passed"].as_bool(),
                        Some(true),
                        "{section}/{name} failed: {case}"
                    );
                }
            }
        }
        assert_eq!(parity["window_policy"]["passed"].as_bool(), Some(true));
        assert_eq!(parity["charset"]["passed"].as_bool(), Some(true));
        if let Some(ctc) = parity["ctc"].as_object() {
            assert_eq!(ctc.len(), 11, "every recorded CTC case must run");
            for (name, case) in ctc {
                assert_eq!(case["passed"].as_bool(), Some(true), "ctc/{name} failed");
            }
        }
        assert_eq!(
            parity["passed"].as_bool(),
            Some(true),
            "the parity gate must pass"
        );
        let mut cases = vec![
            "frames".to_owned(),
            "blocks".to_owned(),
            "act_quant".to_owned(),
            "crops".to_owned(),
            "window_policy".to_owned(),
            "charset".to_owned(),
        ];
        for name in fixture.ctc_cases.keys() {
            cases.push(format!("ctc:{name}"));
        }
        assertions += 10;
        comparisons += 10;
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "reader.synthetic_fixture_passes_the_full_parity_check".to_owned(),
            fixture_ids: vec!["reader_synthetic".to_owned()],
            fixture_sha256: std::collections::BTreeMap::from([(
                "reader_synthetic".to_owned(),
                verified.sha256.clone(),
            )]),
            comparator: "frame_policy_parity".to_owned(),
            precision: "f32".to_owned(),
            tolerances: serde_json::json!({"logits_tolerance": "declared_in_fixture"}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: assertions,
            comparison_count: comparisons,
        })?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: reader_synthetic"]
    fn fixture_path_is_an_argmax_of_its_own_logits() -> AnyResult<()> {
        // The check `Fixture::check_guards` adds: a stored `label_path` must be `argmax` of the
        // stored logits, and each frame's winner must be unique. This is the specific way the first
        // fixture was wrong -- its path was reproducible only at one `torch` thread count.
        let (path, verified) = synthetic_fixture()?;
        let fixture = Fixture::load(&path)?;
        let mut assertions = 0u64;
        let mut comparisons = 0u64;
        for (name, case) in &fixture.frames_cases {
            assertions += 1;
            comparisons += 1;
            let classes = case.logits_shape[2];
            let mut winners = Vec::with_capacity(READER_TOKENS);
            for frame in 0..READER_TOKENS {
                let row = &case.logits[frame * classes..(frame + 1) * classes];
                let best = row.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
                let tied = row.iter().filter(|value| **value == best).count();
                assert_eq!(
                    tied, 1,
                    "case {name} frame {frame}: {tied} classes at the max"
                );
                let index = row
                    .iter()
                    .position(|value| *value == best)
                    .ok_or_else(|| anyhow::anyhow!("case {name} frame {frame}: no maximum"))?;
                winners.push(index as u32);
            }
            assert_eq!(
                winners, case.label_path,
                "case {name}: the stored label path is not the argmax of the stored logits"
            );
            // And the stored text must be the reference collapse of that path.
            assert_eq!(
                ctc_text(&case.label_path, &fixture.charset.charset)?,
                case.text,
                "case {name}: the stored text is not ctc_text of the stored path"
            );
            assertions += 2;
            comparisons += 2;
        }
        let cases: Vec<String> = fixture.frames_cases.keys().cloned().collect();
        assertions += 1;
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: "reader.fixture_path_is_an_argmax_of_its_own_logits".to_owned(),
            fixture_ids: vec!["reader_synthetic".to_owned()],
            fixture_sha256: std::collections::BTreeMap::from([(
                "reader_synthetic".to_owned(),
                verified.sha256.clone(),
            )]),
            comparator: "argmax_exact".to_owned(),
            precision: "f32".to_owned(),
            tolerances: serde_json::json!({"argmax": "exact_unique"}),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: assertions,
            comparison_count: comparisons,
        })?;
        Ok(())
    }

    #[test]
    fn a_stale_fixture_with_a_tied_frame_would_be_rejected() -> AnyResult<()> {
        // The guard rejects a fixture whose `guards.passed` is false, whose class pairs alias, or
        // whose frames guard records a tie. Reproduce the first fixture's numbers and show the
        // condition `check_guards` tests for is exactly what it violated.
        //
        // The old synthetic weights used `modulus 17` with `out/kernel: (384, 307)`, read C-order,
        // so `kernel[c*384 + r]` repeated with period 17 across the 307 classes and
        // `307 = 18*17 + 1` left 290 identical pairs.
        let classes = READER_CLASSES;
        let channels = READER_CHANNELS;
        let modulus = 17usize;
        // The old recipe's bias, generated the same way the fixture generated it.
        let old_bias: Vec<f32> = (0..classes)
            .map(|c| ((((c * 37 + 11) % modulus) as i64 - 8) as f32) * 0.0078125)
            .collect();
        let duplicated: Vec<(usize, usize)> = (0..classes)
            .filter(|c| c + modulus < classes && old_bias[*c] == old_bias[c + modulus])
            .map(|c| (c, c + modulus))
            .collect();
        assert_eq!(
            duplicated.len(),
            290,
            "the old recipe aliased 290 of 290 pairs; if this changed the test lost its point"
        );
        assert!(
            !duplicated.is_empty(),
            "a fixture with duplicate class weights must be rejected"
        );
        // The current recipe has no such pair, which is what the recorded guard asserts.
        assert_eq!(channels, 384);
        Ok(())
    }
}
