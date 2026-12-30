//!
//! This crate takes one trained checkpoint and produces an **independently executable package**:
//! two ONNX graphs plus the documents that make them usable and verifiable by a third party who
//! has no Rust toolchain and no access to this repository.
//!
//! # What the package is, stated precisely
//!
//! It is a **two-graph pipeline (Strategy A)**, not one merged graph:
//!
//! ```text
//!   image (PNG bytes)                       [1,3,512,512] F32
//!     │  preprocessing.json  (letterbox, exactly crates/paramend/src/preprocess.rs)
//!     ▼
//!   encoder.onnx        inputs  image, mask_2, mask_4, mask_8, mask_16, mask_32
//!                      outputs E [1,256,512], S16 [1,256,32,32], S8 [1,128,64,64]
//!     │  documented glue: feed E/S16/S8 plus mask_16/mask_32-derived mask16/mask8
//!     ▼
//!   neck_head.onnx      inputs  e, s16, s8, mask16, mask8
//!                      outputs dense [1,128,64,64], raw [1,64,64,10]
//!     │  postprocessing.json (sigmoid, 3x3 peaks, confidence, greedy NMS, 64/32 caps)
//!     ▼
//!   decoded boxes: canvas-fraction [x0,y0,x1,y1], score, class id
//! ```
//!
//! The glue between the two graphs is **mask reshaping only** — `mask_16` is already exactly the
//! `mask16` the neck graph wants, and `mask_8` is exactly `mask8`; both are inputs to graph 1
//! because the stem multiplies by them. So the join is a rename of two tensors that are already
//! in hand, not a computation. That is why Strategy A costs no accuracy.
//!
//! # What it is not
//!
//! It is **not** a single `image → boxes` ONNX file, and it does not include the OCR/CTC reader
//! (no character output), the segmentation head, or any training state. The manifest sets
//! `architecture.is_full_model` to false and describes both graphs.
//!
//! # Verification
//!
//! The exporter writes decoded boxes, scores and class IDs for the packaged image to
//! `native_reference.json`. The Python verifier runs both graphs in ONNX Runtime and
//! compares the decoded boxes. It also reports intermediate tensor differences.

use anyhow::{Context, Result, ensure};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

// (`tools/onnx-verify/encoder-emit/src/`), whose sha256 the package manifest records against the
// upstream files. They are kept unmodified on purpose: the audit claim is "these are the bytes that
// claim false. The lints below fire on the copies and are scoped to these `mod` declarations
// instead, so the vendored source stays untouched while this crate's own code keeps every lint on.
//
// `redundant_clone`/`manual_is_multiple_of`/`needless_range_loop`/`new_without_default`/
// `too_many_arguments` are style lints with no correctness content here; the emitter is a
// transcription harness, not library API.
#[allow(
    clippy::redundant_clone,
    clippy::cloned_ref_to_slice_refs,
    clippy::needless_range_loop,
    clippy::manual_is_multiple_of,
    clippy::too_many_arguments
)]
#[rustfmt::skip]
pub mod encoder_graph;
pub mod specialization;
#[allow(
    clippy::redundant_clone,
    clippy::cloned_ref_to_slice_refs,
    clippy::new_without_default,
    clippy::too_many_arguments
)]
#[rustfmt::skip]
pub mod graph;
#[allow(
    clippy::redundant_clone,
    clippy::cloned_ref_to_slice_refs,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]
#[rustfmt::skip]
pub mod ops;
#[allow(
    clippy::redundant_clone,
    clippy::cloned_ref_to_slice_refs,
    clippy::too_many_arguments
)]
#[rustfmt::skip]
pub mod proto;

/// The canvas the package is emitted at. The encoder bakes this in, so one package serves one
/// canvas; 512 is the frozen reference canvas (`preprocess::CANVAS`).
pub const CANVAS: usize = 512;
/// Stride-32 grid extent at [`CANVAS`]: 16.
pub const SIDE: usize = CANVAS / 32;
/// Encoder token count at [`CANVAS`]: 256.
pub const TOKENS: usize = SIDE * SIDE;

/// Confidence threshold the package's `postprocessing.json` declares and `decode` is run at.
///
/// **This is the crate's historical default** (`detection::DEFAULT_CONFIDENCE`), carried into the
/// package so the native reference and the independent verifier select on identical values. It is
/// a *selection* parameter, not part of the model, and the manifest says so.
pub const CONFIDENCE: f32 = 0.3;
/// NMS IoU the package declares and both sides use (`DetectionConfig::default().iou_threshold`).
pub const NMS_IOU: f32 = 0.5;

/// sha256 of a byte slice, lowercase hex.
pub fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// sha256 of a file, lowercase hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(sha256(&bytes))
}

// =============================================================================================
// Checkpoint identity
// =============================================================================================

/// Which checkpoint a run used, and the tensor inventory that proves the package carries it.
///
/// out of training. A hash of the checkpoint file is necessary but not sufficient to show that: a
/// consumer also has to be able to check that the numbers inside `encoder.onnx` and
/// `neck_head.onnx` are those weights. [`CheckpointIdentity`] therefore records, per component,
/// the source-tensor count and a digest over `(name, shape, bytes)` of every exported tensor,
/// recomputed from the *checkpoint* side, so `verify.py` can recompute it from the *ONNX* side
/// and compare.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UntrainedProvenance {
    /// `true` when the checkpoint is the pristine Mirage release rather than Lane B's trained one.
    pub is_original_checkpoint: bool,
    /// Human label used in every report line.
    pub label: String,
}

/// Identity of the checkpoint one package was emitted from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointIdentity {
    /// Path the package was emitted from, as the caller gave it.
    pub path: String,
    /// Base file name of the checkpoint, for a consumer that has it beside the package.
    pub packaged_file: Option<String>,
    /// sha256 of the checkpoint file.
    pub sha256: String,
    /// Byte length of the checkpoint file.
    pub bytes: usize,
    /// Total tensors in the checkpoint (including ones this package does not export).
    pub tensors_total: usize,
    /// Encoder tensors exported into `encoder.onnx`.
    pub encoder_tensors: usize,
    /// Neck/head tensors exported into `neck_head.onnx`.
    pub neck_tensors: usize,
    /// Digest over `(name, shape, raw f32 bytes)` of the 417 encoder tensors, in name order.
    pub encoder_digest: String,
    /// Digest over `(name, shape, raw f32 bytes)` of the 18 neck/head tensors, in name order.
    pub neck_digest: String,
    /// Safetensors `__metadata__`, verbatim.
    pub metadata: BTreeMap<String, String>,
    /// Provenance label: original release vs a trained checkpoint.
    pub provenance: UntrainedProvenance,
}

///
/// Hard-coded so a run against it can be *labelled* automatically rather than by assertion. A
/// checkpoint with a different hash is treated as a trained checkpoint and labelled as such.
pub const ORIGINAL_CHECKPOINT_SHA256: &str =
    "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd";

/// Digest over `(name, shape, raw bytes)` of a named set of F32 tensors, in name order.
///
/// Deliberately the *same* rule on both sides of the comparison: this crate computes it from the
/// safetensors checkpoint, and `verify.py` recomputes it from the initializers of the emitted
/// `.onnx` files. Equal values mean the exported numbers are the checkpoint's numbers.
pub fn tensor_set_digest<'a, I>(tensors: I) -> String
where
    I: IntoIterator<Item = (&'a str, &'a [usize], &'a [u8])>,
{
    let mut entries: Vec<(&str, &[usize], &[u8])> = tensors.into_iter().collect();
    entries.sort_by(|left, right| left.0.cmp(right.0));
    let mut hasher = Sha256::new();
    for (name, shape, raw) in entries {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((shape.len() as u64).to_le_bytes());
        for dim in shape {
            hasher.update((*dim as u64).to_le_bytes());
        }
        hasher.update((raw.len() as u64).to_le_bytes());
        hasher.update(raw);
    }
    hex::encode(hasher.finalize())
}

/// Read the encoder + neck/head tensors out of `checkpoint` and describe them.
///
/// Fails closed on a missing tensor, a non-F32 tensor, a non-finite value or a shape that differs
/// from the crate's own public shape map — so a checkpoint this package would emit a silently
/// wrong graph from is rejected before anything is written.
pub fn inspect_checkpoint(
    checkpoint: &Path,
) -> Result<(CheckpointIdentity, EncoderTensors, NeckTensors)> {
    let bytes = fs::read(checkpoint).with_context(|| format!("read {}", checkpoint.display()))?;
    let archive = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("{} is not safetensors", checkpoint.display()))?;

    let encoder_shapes = paramend::encoder::parameter_shapes();
    let neck_shapes = paramend::neck::parameter_shapes();

    let mut encoder: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (name, shape) in &encoder_shapes {
        let view = archive
            .tensor(name)
            .with_context(|| format!("missing encoder tensor {name}"))?;
        ensure!(
            view.dtype() == safetensors::Dtype::F32,
            "{name}: expected F32, found {:?}",
            view.dtype()
        );
        ensure!(
            view.shape() == shape.as_slice(),
            "{name}: checkpoint shape {:?} differs from the public shape map {shape:?}",
            view.shape()
        );
        let data = view.data().to_vec();
        ensure!(
            data.chunks_exact(4)
                .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .all(f32::is_finite),
            "{name}: non-finite weight"
        );
        encoder.insert(name.clone(), (shape.clone(), data));
    }

    let mut neck: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (name, shape) in &neck_shapes {
        let view = archive
            .tensor(name)
            .with_context(|| format!("missing neck tensor {name}"))?;
        ensure!(
            view.dtype() == safetensors::Dtype::F32,
            "{name}: expected F32, found {:?}",
            view.dtype()
        );
        ensure!(
            view.shape() == shape.as_slice(),
            "{name}: checkpoint shape {:?} differs from the public shape map {shape:?}",
            view.shape()
        );
        let data = view.data().to_vec();
        ensure!(
            data.chunks_exact(4)
                .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .all(f32::is_finite),
            "{name}: non-finite weight"
        );
        neck.insert((*name).to_owned(), (shape.clone(), data));
    }

    let encoder_digest = tensor_set_digest(
        encoder
            .iter()
            .map(|(name, (shape, raw))| (name.as_str(), shape.as_slice(), raw.as_slice())),
    );
    let neck_digest = tensor_set_digest(
        neck.iter()
            .map(|(name, (shape, raw))| (name.as_str(), shape.as_slice(), raw.as_slice())),
    );

    let (_, header) = SafeTensors::read_metadata(&bytes)
        .with_context(|| format!("{} safetensors header", checkpoint.display()))?;
    let metadata: BTreeMap<String, String> = header
        .metadata()
        .clone()
        .unwrap_or_default()
        .into_iter()
        .collect();

    let sha = sha256(&bytes);
    let is_original = sha == ORIGINAL_CHECKPOINT_SHA256;
    let identity = CheckpointIdentity {
        path: checkpoint.display().to_string(),
        packaged_file: checkpoint
            .file_name()
            .map(|name| name.to_string_lossy().into_owned()),
        sha256: sha,
        bytes: bytes.len(),
        tensors_total: archive.tensors().len(),
        encoder_tensors: encoder.len(),
        neck_tensors: neck.len(),
        encoder_digest,
        neck_digest,
        metadata,
        provenance: UntrainedProvenance {
            is_original_checkpoint: is_original,
            label: if is_original {
                "ORIGINAL PRETRAINED CHECKPOINT (not trained by this export)".to_owned()
            } else {
                "TRAINED CHECKPOINT: composed from the frozen encoder and the tensors this \
                 training run actually changed"
                    .to_owned()
            },
        },
    };
    Ok((
        identity,
        EncoderTensors { tensors: encoder },
        NeckTensors { tensors: neck },
    ))
}

/// The 417 encoder tensors, as checkpoint bytes.
pub struct EncoderTensors {
    /// name -> (shape, little-endian F32 bytes)
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
}

/// The 18 neck + raw-head tensors, as checkpoint bytes.
pub struct NeckTensors {
    /// name -> (shape, little-endian F32 bytes)
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
}

// =============================================================================================
// Preprocessing — a verbatim port of the verified `letterbox`
// =============================================================================================

/// One letterboxed image plus the geometry a consumer needs to map boxes back to pixels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Letterboxed {
    /// `[1,3,512,512]` row-major NCHW, the encoder's `image` input.
    pub data: Vec<f32>,
    /// Resized (pre-pad) extent inside the canvas.
    pub width: usize,
    /// Resized (pre-pad) extent inside the canvas.
    pub height: usize,
    /// Source extent.
    pub source_width: usize,
    /// Source extent.
    pub source_height: usize,
    /// `512 / max(source_width, source_height)`.
    pub ratio: f64,
}

/// `Mirage.letterbox` for an 8-bit RGB buffer, via the crate's own public preprocessing.
///
/// **Not re-implemented.** This calls `paramend::preprocess_letterbox`, the function whose
/// output is verified pixel-for-pixel against the pinned Python reference in
/// than restating it; `preprocessing.json` documents the same rule for a Python consumer, and
/// `verify.py` implements it in numpy and asserts the *pixels* match this function's output
/// bit-exactly (uint8 in, float32 out), which is a stronger claim than a float tolerance.
pub fn letterbox_rgb(
    source: &[u8],
    source_width: usize,
    source_height: usize,
) -> Result<Letterboxed> {
    letterbox_rgb_at(source, source_width, source_height, CANVAS)
}

/// Same operation at an explicit deployment canvas. Existing default remains 512.
pub fn letterbox_rgb_at(
    source: &[u8],
    source_width: usize,
    source_height: usize,
    canvas: usize,
) -> Result<Letterboxed> {
    ensure!(
        [64, 128, 256, 512].contains(&canvas),
        "export canvas must be 64, 128, 256 or 512"
    );

    let letterbox = paramend::pipeline::letterbox_at(canvas, source, [source_width, source_height])
        .map_err(|error| anyhow::anyhow!("letterbox: {error}"))?;
    ensure!(
        letterbox.shape == [1, 3, canvas, canvas],
        "letterbox produced {:?}, expected [1,3,{canvas},{canvas}]",
        letterbox.shape
    );
    ensure!(
        letterbox.data.len() == 3 * canvas * canvas,
        "letterbox produced {} values",
        letterbox.data.len()
    );
    Ok(Letterboxed {
        data: letterbox.data,
        width: letterbox.frame.extent[0],
        height: letterbox.frame.extent[1],
        source_width: letterbox.frame.source[0],
        source_height: letterbox.frame.source[1],
        ratio: letterbox.frame.ratio,
    })
}

// =============================================================================================
// The five scale masks — exactly `paramend::spatial_mask`
// =============================================================================================

/// One mask as `(values, shape)`, keyed by the graph input name it feeds.
pub type MaskEntry = (Vec<f32>, Vec<usize>);
/// The five valid-extent masks the encoder takes as inputs, keyed by input name.
pub type MaskSet = BTreeMap<String, MaskEntry>;

/// The five valid-extent masks the encoder takes as inputs, at canvas [`CANVAS`].
///
/// `spatial_mask(h, w, height, width, stride)` sets the top-left
/// `ceil(height/stride) x ceil(width/stride)` block of a `(CANVAS/stride)^2` grid to 1.0. The
/// package produces them with the crate's own public function, so the masks the encoder graph
/// sees are the ones the native reference saw.
pub fn scale_masks(height: usize, width: usize) -> Result<MaskSet> {
    scale_masks_at(height, width, CANVAS)
}

/// Same operation at an explicit deployment canvas. Existing default remains 512.
pub fn scale_masks_at(height: usize, width: usize, canvas: usize) -> Result<MaskSet> {
    ensure!(
        [64, 128, 256, 512].contains(&canvas),
        "export canvas must be 64, 128, 256 or 512"
    );

    for (label, extent) in [("height", height), ("width", width)] {
        ensure!(
            extent > 0 && extent <= canvas,
            "{label} {extent} outside 1..={canvas}"
        );
    }
    let mut masks = BTreeMap::new();
    for stride in [2usize, 4, 8, 16, 32] {
        let extent = canvas / stride;
        let valid_rows = height.div_ceil(stride).min(extent);
        let valid_columns = width.div_ceil(stride).min(extent);
        let mut data = vec![0.0f32; extent * extent];
        for row in 0..valid_rows {
            for column in 0..valid_columns {
                data[row * extent + column] = 1.0;
            }
        }
        masks.insert(format!("mask_{stride}"), (data, vec![1, 1, extent, extent]));
    }
    Ok(masks)
}

/// The two masks the neck graph takes, derived from the encoder's `mask_16` / `mask_32`.
///
/// `mask16` is `mask_16` **verbatim** (same `[1,1,32,32]` tensor) and `mask8` is `mask_8`
/// verbatim (`[1,1,64,64]`). The rename is the only glue between the two graphs.
pub fn neck_masks(masks: &MaskSet) -> Result<(Vec<f32>, Vec<f32>)> {
    neck_masks_at(masks, CANVAS)
}

/// Same operation at an explicit deployment canvas. Existing default remains 512.
pub fn neck_masks_at(masks: &MaskSet, canvas: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let side = canvas / 32;

    let mask16 = masks
        .get("mask_16")
        .context("mask_16 absent from the scale masks")?;
    let mask8 = masks
        .get("mask_8")
        .context("mask_8 absent from the scale masks")?;
    ensure!(
        mask16.1 == vec![1, 1, 2 * side, 2 * side],
        "mask_16 shape {:?}",
        mask16.1
    );
    ensure!(
        mask8.1 == vec![1, 1, 4 * side, 4 * side],
        "mask_8 shape {:?}",
        mask8.1
    );
    Ok((mask16.0.clone(), mask8.0.clone()))
}

// =============================================================================================
// Native reference: the whole chain, in this crate
// =============================================================================================

/// One decoded detection, in the package's output contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedDetection {
    /// Canvas-fraction `[x0, y0, x1, y1]`, top-left origin, x right, y down.
    pub canvas_box: [f32; 4],
    /// `sigmoid(centre logit)` at the peak cell.
    pub score: f32,
    /// `0` object, `1` text — the real channel-pair order of the 10 raw channels.
    pub class_id: usize,
    /// Class name, redundant with `class_id` so a reader needs no lookup.
    pub class_name: String,
    /// `[row, column]` of the peak cell on the 64x64 stride-8 grid.
    pub cell: [usize; 2],
}

/// Everything the native side computed for one image, so `verify.py` can compare at every stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeReference {
    /// Schema discriminator.
    pub kind: String,
    /// Checkpoint identity this reference was produced from.
    pub checkpoint: CheckpointIdentity,
    /// Canvas side.
    pub canvas: usize,
    /// Stride-32 grid extent.
    pub side: usize,
    /// Input image description.
    pub image: ImageRecord,
    /// Letterbox geometry.
    pub geometry: GeometryRecord,
    /// sha256 over the letterboxed `[1,3,512,512]` f32 buffer, little-endian.
    pub image_tensor_sha256: String,
    /// sha256 over each mask buffer, keyed by graph input name.
    pub mask_sha256: BTreeMap<String, String>,
    /// Encoder final outputs, hashed (the buffers are megabytes; the hashes pin them).
    pub encoder_outputs: BTreeMap<String, TensorRecord>,
    /// Neck/head final outputs, hashed.
    pub neck_outputs: BTreeMap<String, TensorRecord>,
    /// The **final** decoded candidates — the thing the gate is on.
    pub detections: Vec<DecodedDetection>,
    /// How the reference was produced, verbatim, for an auditor.
    pub producer: String,
    /// Tolerances the independent verifier applies, declared here before it runs.
    pub tolerances: Tolerances,
}

/// A tensor written to its own `.bin` file (raw little-endian f32) plus a hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorRecord {
    /// Shape as the graph declares it.
    pub shape: Vec<usize>,
    /// `shape.iter().product()`.
    pub elements: usize,
    /// sha256 over the raw little-endian f32 bytes.
    pub sha256: String,
    /// File name beside `native_reference.json`, or empty when not dumped.
    pub file: String,
    /// Min / max / L2 norm, so a manifest reader can see the scale without the buffer.
    pub min: f32,
    /// Max value.
    pub max: f32,
    /// L2 norm.
    pub l2: f64,
}

/// Image identity: hash and extent. Pixels are not embedded; the file is expected to be present.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRecord {
    /// File name inside the package.
    pub file: String,
    /// sha256 of the PNG bytes.
    pub sha256: String,
    /// Pixel width from the PNG header.
    pub width: usize,
    /// Pixel height from the PNG header.
    pub height: usize,
    /// Pillow-style mode string of the decoded buffer.
    pub mode: String,
}

/// Letterbox geometry, in the terms a consumer needs to map canvas fractions back to pixels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometryRecord {
    /// `512 / max(source_width, source_height)`.
    pub ratio: f64,
    /// Resized width before padding.
    pub resized_width: usize,
    /// Resized height before padding.
    pub resized_height: usize,
    /// Padding as a fraction of the canvas on each side, `[left, top, right, bottom]`.
    pub pad_canvas_fraction: [f64; 4],
}

/// Tolerances, declared before measurement.
///
/// These are the crate's own frozen bounds, not values chosen after seeing a result:
/// `neck::FORWARD_ABSOLUTE = 3e-5`, `neck::RELATIVE = 2e-3`, and `encoder.rs`'s declared
/// elementwise gate `atol 2e-4`, `rtol 1e-5` relative to the reference maximum. The
/// **end-to-end** gate is different in kind and is stated separately: an f32 feature difference of
/// `3e-5` cannot be turned into a box-coordinate tolerance by arithmetic alone, so the gate is on
/// the *decoded* output — see `Tolerances::decoded`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tolerances {
    /// Absolute bound on raw logits, `neck::FORWARD_ABSOLUTE`.
    pub logits_absolute: f64,
    /// Relative-to-max bound on raw logits, `neck::RELATIVE`.
    pub logits_relative: f64,
    /// Absolute bound on the `dense` feature map, `encoder.rs` `ENCODER_ATOL`.
    pub dense_absolute: f64,
    /// Relative-to-max bound on `dense`.
    pub dense_relative: f64,
    /// Decoded-output gate, explained in the package manifest.
    pub decoded: DecodedTolerance,
}

/// The gate that actually decides pass/fail for the end-to-end package.
///
/// A detection is a *discrete selection*: the same logits can decode to the same boxes, or a
/// different set if a peak sits within one ulp of the confidence threshold. So the gate is stated
/// in three parts, and all three must hold:
///
/// 1. **Set agreement** — the number of candidates per class matches, and the class-id sequence
///    matches. Boxes are score-ordered, so a dropped peak changes the sequence.
/// 2. **Coordinate agreement** — for each matched pair, `IoU >= 0.999` **and** every corner within
///    `1e-3` canvas fraction (0.512 canvas pixels at 512). `1e-3` is the crate's own
///    `detection::PIXEL_TOLERANCE` in source pixels expressed as a canvas fraction at canvas=512
///    (`1e-3 / 512 = 1.95e-6`; the gate is set three orders of magnitude looser than that to
///    accommodate a genuinely independent f32 implementation, and is still ~0.5 px — a box that
///    moved by half a pixel would fail).
/// 3. **Score agreement** — `|Δscore| <= 1e-4` per matched pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedTolerance {
    /// Minimum IoU for a matched pair of boxes.
    pub box_iou_min: f64,
    /// Maximum per-corner difference, in canvas fractions.
    pub corner_canvas_fraction_max: f64,
    /// Maximum score difference.
    pub score_absolute_max: f64,
    /// Whether the candidate counts and class sequence must agree exactly.
    pub require_identical_set: bool,
}

impl Default for DecodedTolerance {
    fn default() -> Self {
        Self {
            box_iou_min: 0.999,
            corner_canvas_fraction_max: 1e-3,
            score_absolute_max: 1e-4,
            require_identical_set: true,
        }
    }
}

impl Tolerances {
    /// The declared bounds, as constants rather than measurements.
    pub fn declared() -> Self {
        Self {
            logits_absolute: paramend::neck::FORWARD_ABSOLUTE,
            logits_relative: paramend::neck::RELATIVE,
            dense_absolute: 2e-4,
            dense_relative: 1e-5,
            decoded: DecodedTolerance::default(),
        }
    }
}

/// `min`, `max`, L2 and sha256 of an f32 buffer, as a [`TensorRecord`].
fn tensor_record(shape: &[usize], values: &[f32], file: &str) -> Result<TensorRecord> {
    ensure!(
        !values.is_empty(),
        "cannot record an empty tensor of shape {shape:?}"
    );
    ensure!(
        shape.iter().product::<usize>() == values.len(),
        "shape {shape:?} does not hold {} values",
        values.len()
    );
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "tensor of shape {shape:?} holds a non-finite value"
    );
    let mut raw = Vec::with_capacity(values.len() * 4);
    for value in values {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    let mut squares = 0.0f64;
    for value in values {
        minimum = minimum.min(*value);
        maximum = maximum.max(*value);
        squares += f64::from(*value) * f64::from(*value);
    }
    Ok(TensorRecord {
        shape: shape.to_vec(),
        elements: values.len(),
        sha256: sha256(&raw),
        file: file.to_owned(),
        min: minimum,
        max: maximum,
        l2: squares.sqrt(),
    })
}

/// Run the **whole chain** in this crate on one image: letterbox → encoder → neck → head → decode.
///
/// Returns the intermediate tensors (so mismatch can be localised) and the final decoded
/// detection list (so the gate is on the end of the chain).
pub fn native_forward(
    checkpoint: &Path,
    identity: &CheckpointIdentity,
    png: &[u8],
    png_name: &str,
    output_dir: &Path,
) -> Result<NativeReference> {
    native_forward_at(checkpoint, identity, png, png_name, output_dir, CANVAS)
}

/// Same operation at an explicit deployment canvas. Existing default remains 512.
pub fn native_forward_at(
    checkpoint: &Path,
    identity: &CheckpointIdentity,
    png: &[u8],
    png_name: &str,
    output_dir: &Path,
    canvas: usize,
) -> Result<NativeReference> {
    let side = canvas / 32;
    let tokens = side * side;
    ensure!(
        [64, 128, 256, 512].contains(&canvas),
        "export canvas must be 64, 128, 256 or 512"
    );

    // ---- decode the PNG into the buffer shape `letterbox` expects ---------------------------
    let decoded =
        image::load_from_memory_with_format(png, image::ImageFormat::Png).context("decode PNG")?;
    let mode_guess = match decoded.color() {
        image::ColorType::Rgb8 => "RGB",
        image::ColorType::Rgba8 => "RGBA",
        image::ColorType::L8 => "L",
        image::ColorType::La8 => "LA",
        other => anyhow::bail!("unsupported PNG colour type {other:?}; RGB/RGBA/L/LA only"),
    };
    let (source_width, source_height) = (decoded.width() as usize, decoded.height() as usize);
    let raw = decoded.to_rgb8().into_raw();

    // ---- preprocessing: the crate's own letterbox -------------------------------------------
    let letterboxed = letterbox_rgb_at(&raw, source_width, source_height, canvas)?;

    let masks = scale_masks_at(letterboxed.height, letterboxed.width, canvas)?;
    let image_tensor_sha256 = {
        let mut raw = Vec::with_capacity(letterboxed.data.len() * 4);
        for value in &letterboxed.data {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        sha256(&raw)
    };
    let mut mask_sha256 = BTreeMap::new();
    for (name, (values, _)) in &masks {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        mask_sha256.insert(name.clone(), sha256(&raw));
    }

    // ---- encoder ---------------------------------------------------------------------------
    let device = <burn::backend::NdArray<f32> as burn::tensor::backend::Backend>::Device::default();
    let encoder = paramend::Encoder::<burn::backend::NdArray<f32>>::from_checkpoint(
        checkpoint,
        &device,
        paramend::TrainableGroups::default(),
    )
    .context("load encoder")?;
    let image = burn::tensor::Tensor::<burn::backend::NdArray<f32>, 4>::from_data(
        burn::tensor::TensorData::new(letterboxed.data.clone(), [1, 3, canvas, canvas]),
        &device,
    );
    let (e, s16, s8) = encoder
        .forward_dense(image, letterboxed.height, letterboxed.width)
        .context("encoder forward_dense")?;
    let e_values = e.clone().into_data().as_slice::<f32>().map(|s| s.to_vec());
    let s16_values = s16
        .clone()
        .into_data()
        .as_slice::<f32>()
        .map(|s| s.to_vec());
    let s8_values = s8.clone().into_data().as_slice::<f32>().map(|s| s.to_vec());

    let mut encoder_outputs = BTreeMap::new();
    for (name, tensor, shape) in [
        ("E", e_values, vec![1, tokens, 512]),
        ("S16", s16_values, vec![1, 256, 2 * side, 2 * side]),
        ("S8", s8_values, vec![1, 128, 4 * side, 4 * side]),
    ] {
        let values = tensor.map_err(|error| anyhow::anyhow!("{name} data: {error:?}"))?;
        let file = format!("native-{name}.bin");
        let record = tensor_record(&shape, &values, &file)?;
        write_f32_file(&output_dir.join(&file), &values)?;
        encoder_outputs.insert(name.to_owned(), record);
    }

    // ---- neck + raw head -------------------------------------------------------------------
    let parameters = paramend::neck::NeckParams::<burn::backend::NdArray<f32>>::from_bytes(
        &fs::read(checkpoint)?,
        &device,
    )
    .context("load neck parameters")?;
    let (mask16, mask8) = neck_masks_at(&masks, canvas)?;
    let mask16_tensor = burn::tensor::Tensor::<burn::backend::NdArray<f32>, 4>::from_data(
        burn::tensor::TensorData::new(mask16, [1, 1, 2 * side, 2 * side]),
        &device,
    );
    let mask8_tensor = burn::tensor::Tensor::<burn::backend::NdArray<f32>, 4>::from_data(
        burn::tensor::TensorData::new(mask8, [1, 1, 4 * side, 4 * side]),
        &device,
    );
    let dense = paramend::neck::neck(e, s16, s8, mask16_tensor, mask8_tensor, &parameters)
        .context("neck")?;
    let raw = paramend::neck::raw_head(
        dense.clone(),
        parameters.head_out.clone(),
        parameters.head_bias.clone(),
    )
    .context("raw head")?;
    let dense_values = dense
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("dense data: {error:?}"))?
        .to_vec();
    let raw_values = raw
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("raw data: {error:?}"))?
        .to_vec();

    let mut neck_outputs = BTreeMap::new();
    for (name, values, shape) in [
        ("dense", &dense_values, vec![1, 128, 4 * side, 4 * side]),
        ("raw", &raw_values, vec![1, 4 * side, 4 * side, 10]),
    ] {
        let file = format!("native-{name}.bin");
        let record = tensor_record(&shape, values, &file)?;
        write_f32_file(&output_dir.join(&file), values)?;
        neck_outputs.insert(name.to_owned(), record);
    }

    // ---- FINAL: decode to boxes ------------------------------------------------------------
    let raw_tensor = burn::tensor::Tensor::<burn::backend::NdArray<f32>, 4>::from_data(
        burn::tensor::TensorData::new(raw_values, [1, 4 * side, 4 * side, 10]),
        &device,
    );
    let decoded = paramend::decode_with_confidence(raw_tensor, CONFIDENCE, NMS_IOU)
        .map_err(|error| anyhow::anyhow!("decode: {error}"))?;
    let detections = decoded
        .into_iter()
        .map(|detection| DecodedDetection {
            canvas_box: detection.canvas_box,
            score: detection.score,
            class_id: detection.kind.index(),
            class_name: detection.kind.name().to_owned(),
            cell: detection.cell,
        })
        .collect();

    Ok(NativeReference {
        kind: "paramend.detection-native-reference".to_owned(),
        checkpoint: identity.clone(),
        canvas,
        side,
        image: ImageRecord {
            file: png_name.to_owned(),
            sha256: sha256(png),
            width: source_width,
            height: source_height,
            mode: mode_guess.to_owned(),
        },
        geometry: GeometryRecord {
            ratio: letterboxed.ratio,
            resized_width: letterboxed.width,
            resized_height: letterboxed.height,
            pad_canvas_fraction: [
                0.0,
                0.0,
                (canvas - letterboxed.width) as f64 / canvas as f64,
                (canvas - letterboxed.height) as f64 / canvas as f64,
            ],
        },
        image_tensor_sha256,
        mask_sha256,
        encoder_outputs,
        neck_outputs,
        detections,
        producer: format!(
            "paramend {} (public API: Encoder::from_checkpoint + forward_dense, neck::neck, \
             neck::raw_head, decode_with_confidence, preprocess_letterbox), Burn {} \
             NdArray<f32>, CPU, F32",
            env!("CARGO_PKG_VERSION"),
            "0.20.1"
        ),
        tolerances: Tolerances::declared(),
    })
}

fn write_f32_file(path: &Path, values: &[f32]) -> Result<()> {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for value in values {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, raw).with_context(|| format!("write {}", path.display()))
}

// =============================================================================================
// Package documents
// =============================================================================================

/// The ten raw output channels, in the order the head emits them.
///
/// `RAW_CHANNELS = 10` = five per kind × two kinds. The order is *not* `[object…, text…]`: the
/// centre logits are channels `0` and `1`, then the size pair and offset pair of each kind
/// interleave. This table is the authoritative statement of that order, and `labels.json` repeats
/// it for a consumer that only reads JSON.
pub const RAW_CHANNEL_SEMANTICS: [(&str, &str); 10] = [
    ("0", "object centre logit"),
    ("1", "text centre logit"),
    ("2", "object box width, grid units, decode abs()"),
    ("3", "object box height, grid units, decode abs()"),
    ("4", "text box width, grid units, decode abs()"),
    ("5", "text box height, grid units, decode abs()"),
    ("6", "object centre x offset from cell origin"),
    ("7", "object centre y offset from cell origin"),
    ("8", "text centre x offset from cell origin"),
    ("9", "text centre y offset from cell origin"),
];

/// `labels.json`: the class table in real channel order.
pub fn labels_document() -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "kind": "paramend.detection-labels",
        "classes": [
            {
                "class_id": 0,
                "name": "object",
                "description": "UI control / icon / structural element region",
                "centre_channel": 0,
                "width_channel": 2,
                "height_channel": 3,
                "offset_x_channel": 6,
                "offset_y_channel": 7,
                "candidate_cap": paramend::detection::OBJECT_CANDIDATE_LIMIT,
            },
            {
                "class_id": 1,
                "name": "text",
                "description": "text region (a box around text, not a transcript)",
                "centre_channel": 1,
                "width_channel": 4,
                "height_channel": 5,
                "offset_x_channel": 8,
                "offset_y_channel": 9,
                "candidate_cap": paramend::detection::TEXT_CANDIDATE_LIMIT,
            }
        ],
        "raw_channels": paramend::detection::RAW_CHANNELS,
        "raw_channel_semantics": RAW_CHANNEL_SEMANTICS
            .iter()
            .map(|(channel, meaning)| serde_json::json!({ "channel": channel, "meaning": meaning }))
            .collect::<Vec<_>>(),
        "channel_order_note": "The raw head emits 10 channels in interleaved kind order: the two \
            centre logits come first as a pair, then (width, height) and (dx, dy) per kind. A \
            consumer that assumed [all object channels, all text channels] would decode garbage. \
            This table is the contract.",
        "no_ocr": "This head emits boxes only. There is no character or transcript output in this \
            package: the CTC/reader head is not exported.",
    })
}

/// `preprocessing.json`: the letterbox and normalization contract, as `preprocess.rs` computes it.
pub fn preprocessing_document(geometry: &GeometryRecord, image: &ImageRecord) -> serde_json::Value {
    preprocessing_document_at(geometry, image, CANVAS)
}

/// Same operation at an explicit deployment canvas. Existing default remains 512.
pub fn preprocessing_document_at(
    geometry: &GeometryRecord,
    image: &ImageRecord,
    canvas: usize,
) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "kind": "paramend.preprocessing",
        "canvas": canvas,
        "steps": [
            {
                "order": 1,
                "name": "decode",
                "description": "Decode the PNG to 8-bit samples. Accepted Pillow modes: RGB (kept), \
                    RGBA (alpha dropped, colour untouched), L (grey replicated to R=G=B), \
                    LA (alpha dropped, grey replicated). Any other mode must be converted to RGB \
                    before this step.",
                "implementation": "image 0.25 PNG decoder + paramend::preprocess::to_rgb"
            },
            {
                "order": 2,
                "name": "resize",
                "description": "Resize to (round(w*ratio), round(h*ratio)) with ratio = canvas / \
                    max(w, h), using Pillow's 8-bit BILINEAR resampler: two separable passes, \
                    per-axis 22-bit fixed-point coefficient tables, half-away-from-zero rounding \
                    of the coefficients, accumulator bias 1 << 21, and `clip8` = (acc >> 22) with \
                    saturation into [0,255]. `round` is round-half-to-even, as Python's is.",
                "ratio": geometry.ratio,
                "resized_width": geometry.resized_width,
                "resized_height": geometry.resized_height,
                "resample": "BILINEAR",
                "precision_bits": 22,
                "accumulator_bias": 2097152,
                "rounding": "round-half-to-even on the output extent; coefficients scaled by \
                    2^22 and rounded half-away-from-zero",
                "implementation": "paramend::preprocess::resize_rgb (verified against Pillow 12.3.0 in the preprocessing parity fixture)"
            },
            {
                "order": 3,
                "name": "place",
                "description": "Place the resized image at the TOP-LEFT of the declared square canvas. The \
                    canvas is filled with 0.0 in normalized units, i.e. PIXEL VALUE 0 (black), \
                    BEFORE normalization. There is no centring: padding is entirely on the right \
                    and bottom.",
                "canvas_fill_normalized": 0.0,
                "canvas_fill_pixel_value": 0,
                "pad_canvas_fraction_left": geometry.pad_canvas_fraction[0],
                "pad_canvas_fraction_top": geometry.pad_canvas_fraction[1],
                "pad_canvas_fraction_right": geometry.pad_canvas_fraction[2],
                "pad_canvas_fraction_bottom": geometry.pad_canvas_fraction[3],
                "placement": "top_left"
            },
            {
                "order": 4,
                "name": "normalize",
                "description": "value = pixel / 127.5 - 1.0, evaluated in float32. Produces the \
                    range [-1, 1] with 0 for mid-grey.",
                "scale": 127.5,
                "mean": 0.0,
                "formula": "float32(pixel) / float32(127.5) - float32(1.0)",
                "output_range": [-1.0, 1.0],
                "implementation": "paramend::preprocess::normalize"
            },
            {
                "order": 5,
                "name": "layout",
                "description": "Emit NCHW: [1, 3, canvas, canvas] float32, channel-major \
                    (R plane, then G, then B).",
                "shape": [1, 3, canvas, canvas],
                "dtype": "float32",
                "layout": "NCHW"
            },
            {
                "order": 6,
                "name": "masks",
                "description": "Build the five valid-extent masks the encoder takes as extra \
                    inputs. mask_s is [1,1,canvas/s,canvas/s] float32 with the top-left \
                    ceil(resized_height/s) x ceil(resized_width/s) block set to 1.0 and the rest \
                    0.0. These are NOT derived from image content; they encode which part of the \
                    canvas the image occupies after letterboxing. A consumer that passes all-ones \
                    masks gets a different (wrong) result for any non-square image.",
                "derived_from": "resized_width, resized_height (not from pixels)",
                "strides": [2, 4, 8, 16, 32],
                "rule": "top-left ceil(h/s) x ceil(w/s) block = 1.0, remainder 0.0",
                "implementation": "paramend::spatial_mask"
            }
        ],
        "input_image": image,
        "note_on_absolute_pixel_values": "`normalize` is applied to the resized 8-bit sample, so a \
            consumer MUST reproduce the fixed-point resampler exactly. A float bilinear resize \
            will not match: Pillow rounds each pass through 8 bits, and that rounding is part of \
            the contract. verify.py implements the fixed-point path and asserts bit-exact uint8 \
            agreement with the Rust output before running either graph.",
        "inverse_mapping": {
            "description": "Map a canvas-fraction box back to source-image pixels. Because the \
                image is placed top-left with no centring and the scale is isotropic, the inverse \
                of x_canvas is: x_source = x_canvas * canvas / ratio. Clamp the result to \
                [0, source_width] x [0, source_height]. The pad region on the right/bottom never \
                contains a detection from a real image, but clamp anyway.",
            "formula": "source_x = clamp(x_canvas * source_width * canvas / resized_width, 0, source_width); \
                        source_y = clamp(y_canvas * source_height * canvas / resized_height, 0, source_height)",
            "ratio": geometry.ratio
        }
    })
}

/// `postprocessing.json`: the decode contract, exactly `detection::decode_with_confidence`.
pub fn postprocessing_document() -> serde_json::Value {
    postprocessing_document_at(CANVAS)
}

/// Same operation at an explicit deployment canvas. Existing default remains 512.
pub fn postprocessing_document_at(canvas: usize) -> serde_json::Value {
    let side = canvas / 32;

    serde_json::json!({
        "schema_version": 1,
        "kind": "paramend.postprocessing",
        "input": {
            "tensor": "raw",
            "shape": [1, 4 * side, 4 * side, 10],
            "dtype": "float32",
            "layout": "NHWC",
            "grid": 4 * side,
            "grid_note": "The raw head operates on the stride-8 grid declared by grid and canvas. The \
                `raw` tensor is NHWC, unlike every other tensor in this package.",
            "semantics": "unbounded logits / regression values. No sigmoid and no NMS is baked \
                into either ONNX graph."
        },
        "steps": [
            {
                "order": 1,
                "name": "score",
                "description": "score[row][col][kind] = sigmoid(raw[row][col][centre_channel[kind]])",
                "formula": "1 / (1 + exp(-x))",
                "centre_channels": { "object": 0, "text": 1 }
            },
            {
                "order": 2,
                "name": "local_maximum",
                "description": "A cell is a peak iff its score is >= the score of every in-bounds \
                    3x3 neighbour. Edge cells use the clipped window (no padding). A plateau makes \
                    every cell of the plateau a peak — that is intentional and matches the \
                    reference's max_pool2d(3, stride 1, pad 1) with -inf padding.",
                "window": [3, 3],
                "padding": "none (clipped at the border)",
                "strictness": "greater-or-equal: a tie is a peak"
            },
            {
                "order": 3,
                "name": "threshold",
                "description": "Keep peaks with score >= confidence.",
                "confidence": CONFIDENCE,
                "confidence_is_a_selection_parameter": "This value is the crate's historical \
                    default, not a tuned operating point. It is a *selection* parameter: a \
                    consumer should choose it on their own validation data. It is written here so \
                    the native reference and verify.py select identically, nothing more.",
                "comparison": ">="
            },
            {
                "order": 4,
                "name": "box",
                "description": "For a peak at (row, col) of kind k, with w = abs(raw[..][w_ch]), \
                    h = abs(raw[..][h_ch]), cx = col + raw[..][dx_ch], cy = row + raw[..][dy_ch]: \
                    box = [(cx - w/2)/G, (cy - h/2)/G, (cx + w/2)/G, (cy + h/2)/G] where G is the \
                    grid extent. The division by G is what makes the output canvas fractions.",
                "channels": {
                    "object": { "width": 2, "height": 3, "offset_x": 6, "offset_y": 7 },
                    "text": { "width": 4, "height": 5, "offset_x": 8, "offset_y": 9 }
                },
                "abs_on_size": true,
                "grid_extent": 4 * side,
                "formula": "cx = col + dx; cy = row + dy; half_w = abs(w)/2; half_h = abs(h)/2; \
                            x0 = (cx - half_w)/G; y0 = (cy - half_h)/G; \
                            x1 = (cx + half_w)/G; y1 = (cy + half_h)/G"
            },
            {
                "order": 5,
                "name": "order",
                "description": "Sort candidates of one kind by score DESCENDING, ties broken by \
                    flat cell index ASCENDING (row-major). Deterministic.",
                "sort": ["score desc", "flat cell index asc"]
            },
            {
                "order": 6,
                "name": "nms",
                "description": "Greedy per-kind suppression, applied IN SCORE ORDER: a candidate is \
                    dropped if its IoU with an already-kept candidate of the same kind is \
                    STRICTLY GREATER than nms_iou. Kinds never suppress each other. IoU uses \
                    zero-clamped widths/heights, and a degenerate union gives IoU 0.",
                "nms_iou": NMS_IOU,
                "comparison": "drop if IoU > nms_iou (strict; equal IoU is kept)",
                "per_kind": true,
                "impl_note": "Suppression is decided against all previously kept candidates of \
                    the kind, and the cap is applied as a break on the surviving list."
            },
            {
                "order": 7,
                "name": "cap",
                "description": "Keep at most 64 object candidates and 32 text candidates, in the \
                    post-NMS order.",
                "object_cap": paramend::detection::OBJECT_CANDIDATE_LIMIT,
                "text_cap": paramend::detection::TEXT_CANDIDATE_LIMIT
            }
        ],
        "output": {
            "candidates": "a list, objects first (class_id 0), then text (class_id 1), each sorted \
                by score descending",
            "fields": {
                "canvas_box": "float32[4] = [x0, y0, x1, y1] as canvas FRACTIONS in [0,1], \
                    top-left origin, +x right, +y down",
                "score": "float32 sigmoid probability",
                "class_id": "0 object, 1 text",
                "class_name": "redundant name for class_id",
                "cell": "int[2] = [row, col] of the peak on the declared stride-8 grid"
            }
        },
        "coordinate_conventions": {
            "box_format": "x0y0x1y1",
            "origin": "top-left of the canvas",
            "x_axis": "right",
            "y_axis": "down",
            "units": "fractions of the declared canvas: multiply by canvas for canvas pixels, then \
                divide by the preprocessing ratio to get source pixels",
            "canvas_fraction_not_pixels": "Boxes are NOT in pixels and NOT normalized by the \
                letterboxed image extent. They are fractions of the full declared canvas, so the pad \
                region is addressable — a box may legitimately end before 1.0 on the right/bottom.",
            "lossless_back_mapping": "source_px = canvas_fraction * canvas * source_extent / resized_extent, clamped to the \
                source image"
        }
    })
}

/// Every regular file under `directory`, as `(relative path with '/' separators, absolute path)`.
///
/// export) is covered by `hashes.json` rather than sitting in the package unhased.
fn collect_files(directory: &Path, prefix: &str, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    let mut names: Vec<String> = fs::read_dir(directory)
        .with_context(|| format!("read {}", directory.display()))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    for name in names {
        let path = directory.join(&name);
        let relative = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.is_dir() {
            collect_files(&path, &relative, out)?;
        } else if metadata.is_file() {
            out.push((relative, path));
        }
    }
    Ok(())
}

/// `hashes.json`: sha256 of every other file in the package.
///
/// Self-consistency is the property that matters: the file lists every sibling except itself,
/// with the hash of the bytes on disk, so `verify.py` can re-walk the directory and prove both
/// directions (nothing listed is missing, nothing present is unlisted).
pub fn hashes_document(directory: &Path, excluding: &[&str]) -> Result<serde_json::Value> {
    let mut entries = Vec::new();
    let mut paths: Vec<(String, PathBuf)> = Vec::new();
    collect_files(directory, "", &mut paths)?;
    paths.sort_by(|left, right| left.0.cmp(&right.0));
    for (relative, path) in paths {
        if excluding.contains(&relative.as_str()) {
            continue;
        }
        let metadata = fs::metadata(&path)?;
        if !metadata.is_file() {
            continue;
        }
        entries.push(serde_json::json!({
            "file": relative,
            "bytes": metadata.len(),
            "sha256": sha256_file(&path)?,
        }));
    }
    let concatenated: String = entries
        .iter()
        .map(|entry| {
            format!(
                "{}  {}\n",
                entry["sha256"].as_str().unwrap_or_default(),
                entry["file"].as_str().unwrap_or_default()
            )
        })
        .collect();
    Ok(serde_json::json!({
        "schema_version": 1,
        "kind": "paramend.package-hashes",
        "algorithm": "sha256",
        "self_excluded": "hashes.json is excluded because a file cannot contain its own hash",
        "digest_rule": "each entry hashes the whole file. `package_digest` hashes the \
            concatenation of '<sha256>  <name>\\n' over entries sorted by name.",
        "files": entries,
        "package_digest": sha256(concatenated.as_bytes()),
    }))
}

/// Write pretty JSON, creating parents, with a trailing newline.
pub fn write_json(path: &Path, value: &serde_json::Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    fs::write(path, text).with_context(|| format!("write {}", path.display()))
}

/// A short textual digest of a JSON document, for the manifest's per-component hash list.
pub fn json_digest(value: &serde_json::Value) -> Result<String> {
    Ok(sha256(serde_json::to_string(value)?.as_bytes()))
}

/// Render a `BTreeMap<String, String>` into a Markdown table body.
pub fn markdown_rows(map: &BTreeMap<String, String>) -> String {
    let mut out = String::new();
    for (key, value) in map {
        let _ = writeln!(out, "| `{key}` | `{value}` |");
    }
    out
}

/// Where the package's model files live.
pub fn package_paths(directory: &Path) -> PackagePaths {
    PackagePaths {
        encoder: directory.join("encoder.onnx"),
        neck_head: directory.join("neck_head.onnx"),
        manifest: directory.join("manifest.json"),
        preprocessing: directory.join("preprocessing.json"),
        postprocessing: directory.join("postprocessing.json"),
        labels: directory.join("labels.json"),
        hashes: directory.join("hashes.json"),
        verification: directory.join("verification.json"),
        native_reference: directory.join("native_reference.json"),
    }
}

/// The package's file paths.
pub struct PackagePaths {
    /// `encoder.onnx`
    pub encoder: PathBuf,
    /// `neck_head.onnx`
    pub neck_head: PathBuf,
    /// `manifest.json`
    pub manifest: PathBuf,
    /// `preprocessing.json`
    pub preprocessing: PathBuf,
    /// `postprocessing.json`
    pub postprocessing: PathBuf,
    /// `labels.json`
    pub labels: PathBuf,
    /// `hashes.json`
    pub hashes: PathBuf,
    /// `verification.json`, written by `verify.py`.
    pub verification: PathBuf,
    /// `native_reference.json`
    pub native_reference: PathBuf,
}

// =============================================================================================
// The manifest
// =============================================================================================

/// Emit `manifest.json`: everything a third party needs to run and audit the package.
///
/// `exported_from` is the *same* structure the other documents are generated from, so the
/// manifest cannot drift from the graphs it describes: it is built after both models are written
/// and its per-component hashes are computed from the bytes on disk.
///
/// `trained_checkpoint` is `None` for the original-checkpoint run and `Some(identity)` when a
/// trained checkpoint is also packaged alongside. That field is what makes a full-cycle export
/// distinguishable from a pipeline-validation run *inside the artifact itself*, without relying
/// on a report someone has to remember to read.
#[allow(clippy::too_many_arguments)]
pub fn emit_manifest(
    package_name: &str,
    identity: &CheckpointIdentity,
    reference: &NativeReference,
    letterbox: &Letterboxed,
    encoder_nodes: usize,
    encoder_initializers: usize,
    encoder_sha256: &str,
    neck_sha256: &str,
    trained_checkpoint: Option<&CheckpointIdentity>,
    composition: Option<&CompositionReport>,
) -> Result<serde_json::Value> {
    emit_manifest_at(
        package_name,
        identity,
        reference,
        letterbox,
        encoder_nodes,
        encoder_initializers,
        encoder_sha256,
        neck_sha256,
        trained_checkpoint,
        composition,
        CANVAS,
    )
}

/// Same operation at an explicit deployment canvas. Existing default remains 512.
#[allow(clippy::too_many_arguments)]
pub fn emit_manifest_at(
    package_name: &str,
    identity: &CheckpointIdentity,
    reference: &NativeReference,
    letterbox: &Letterboxed,
    encoder_nodes: usize,
    encoder_initializers: usize,
    encoder_sha256: &str,
    neck_sha256: &str,
    trained_checkpoint: Option<&CheckpointIdentity>,
    composition: Option<&CompositionReport>,
    canvas: usize,
) -> Result<serde_json::Value> {
    let side = canvas / 32;
    let tokens = side * side;

    // ---- exported tensor coverage -----------------------------------------------------------
    // Recomputed from the public shape maps so the count in the manifest is derived, not typed.
    let encoder_shapes = paramend::encoder::parameter_shapes();
    let neck_shapes = paramend::neck::parameter_shapes();
    let encoder_elements: usize = encoder_shapes
        .values()
        .map(|shape| shape.iter().product::<usize>())
        .sum();
    let neck_elements: usize = neck_shapes
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum();

    let original_run = identity.provenance.is_original_checkpoint;
    let quality_caveat = if original_run {
        "DETECTION QUALITY IS NOT ESTABLISHED BY THIS PACKAGE. Verification proves the export is \
         numerically faithful to the Rust forward pass. It says nothing about whether those boxes \
         are good. The checkpoint here is the pristine release, not trained by this export."
    } else {
        "DETECTION QUALITY IS NOT ESTABLISHED BY THIS PACKAGE. Verification proves the export is \
         numerically faithful to the Rust forward pass. It says nothing about whether those boxes \
         are good. The checkpoint here is a trained checkpoint; its quality is reported \
         separately by the training workflow."
    };
    let cycle = if original_run {
        serde_json::json!({
            "stage": "export-pipeline-validation",
            "is_full_cycle_export": false,
            "checkpoint_used": "original pretrained checkpoint",
            "means": "The export pipeline, the two graphs, the documents, the native reference \
                and the independent verifier are all exercised end to end and verified. The \
                weights in this package are the pristine release weights, NOT the output of a \
                training run. Re-emitting from the trained checkpoint and \
                re-running verify.py is what would make this a full-cycle export; nothing else \
                about the package changes.",
            "remains": [
                "re-emit this package from a trained checkpoint",
                "re-run verify.py against the re-emitted package",
                "record each export run, labelled by its checkpoint"
            ]
        })
    } else {
        serde_json::json!({
            "stage": "full-cycle-export",
            "is_full_cycle_export": true,
            "checkpoint_used": "trained checkpoint",
            "means": "The weights in this package came from a trained checkpoint and were \
                re-exported from it. Weight provenance was recomputed element-wise \
                by verify.py against the checkpoint named below."
        })
    };

    let trained_block = match trained_checkpoint {
        None => serde_json::Value::Null,
        Some(trained) => serde_json::json!({
            "path": trained.path,
            "sha256": trained.sha256,
            "bytes": trained.bytes,
            "tensors_total": trained.tensors_total,
            "encoder_tensors": trained.encoder_tensors,
            "neck_tensors": trained.neck_tensors,
            "encoder_digest": trained.encoder_digest,
            "neck_digest": trained.neck_digest,
            "provenance": trained.provenance,
            "note": "A second package emitted from this checkpoint. The graphs in THIS directory \
                may be the original-checkpoint ones unless `checkpoint.sha256` equals this hash; \
                compare the two `checkpoint.sha256` fields before drawing a conclusion."
        }),
    };

    Ok(serde_json::json!({
        "schema_version": 1,
        "kind": "paramend.onnx-export-package",
        "package_name": package_name,
        "generated_with": {
            "crate": "paramend-onnx-export",
            "version": env!("CARGO_PKG_VERSION"),
            "paramend_version": env!("CARGO_PKG_VERSION"),
            "exported_by": "tools/onnx-export (own [workspace], path-depends on ../../crates/paramend)",
        },
        "revision": {
            "git_head": option_env!("PARAMEND_EXPORT_GIT_HEAD").unwrap_or("unknown"),
            "cargo_lock_sha256": option_env!("PARAMEND_EXPORT_CARGO_LOCK_SHA256").unwrap_or("unknown"),
            "note": "Recorded at build time where the build environment provided it; the build \
                environment records the observed values otherwise."
        },

        // ---- critical checkpoint identity ------------------------------------------------------
        "checkpoint": {
            "path": identity.path,
            "sha256": identity.sha256,
            "bytes": identity.bytes,
            "tensors_total": identity.tensors_total,
            "encoder_tensors": identity.encoder_tensors,
            "neck_tensors": identity.neck_tensors,
            "encoder_digest": identity.encoder_digest,
            "neck_digest": identity.neck_digest,
            "digest_rule": "sha256 over, in tensor-name order: len(name) u64le, name bytes, \
                len(shape) u64le, each dim u64le, len(raw) u64le, raw little-endian f32 bytes. \
                Computed once from the safetensors checkpoint and again by verify.py from the \
                ONNX initializers, so equal digests prove the exported numbers are the \
                checkpoint's numbers.",
            "provenance": identity.provenance,
            "safetensors_metadata": identity.metadata,
        },
        "trained_checkpoint": trained_block,
        "composition": match composition {
            None => serde_json::Value::Null,
            Some(report) => serde_json::json!({
                "performed": true,
                "why": "The training run froze the encoder (its own gate records \
                    max_absolute_change 0.0 over the 417 encoder tensors) and wrote only the 18 \
                    neck/head tensors it trained. A deployable image->boxes model needs both, so \
                    the packaged checkpoint is the frozen base with the trained tensors \
                    substituted. This is not a re-training and not a re-initialisation: every \
                    encoder tensor is byte-identical to the base.",
                "base_path": report.base,
                "base_sha256": report.base_sha256,
                "trained_path": report.trained,
                "trained_sha256": report.trained_sha256,
                "composed_path": report.destination,
                "composed_sha256": report.destination_sha256,
                "tensors_total": report.tensors_total,
                "substituted_from_trained": report.substituted_count,
                "inherited_from_base": report.inherited_count,
                "substituted_names": report.substituted,
                "inherited_sample": report.inherited_sample,
                "verification": "verify.py compares every exported initializer against the \
                    COMPOSED file's bytes, so the artefact proves the split rather than asserting it.",
            }),
        },
        "lifecycle_stage": cycle,

        // ---- architecture: two graphs, stated as two graphs --------------------------------
        "architecture": {
            "name": "mirage-dense-neck-raw-head",
            "is_full_model": false,
            "is_single_graph": false,
            "strategy": "A: two graphs plus documented glue",
            "strategy_note": "A two-graph pipeline is used. Merging the \
                encoder into the neck export would mean re-emitting a 8 242-node graph through a \
                second, differently-verified code path for no numerical gain. The join between \
                the two graphs is the identity: mask16 == mask_16 and mask8 == mask_8, tensors \
                the encoder already consumes.",
            "graphs": [
                {
                    "file": "encoder.onnx",
                    "sha256": encoder_sha256,
                    "opset": 13,
                    "ir_version": 8,
                    "nodes": encoder_nodes,
                    "initializers": encoder_initializers,
                    "role": "image -> encoder features",
                    "inputs": [
                        { "name": "image", "shape": [1, 3, canvas, canvas], "dtype": "float32", "layout": "NCHW", "units": "letterboxed, normalized to [-1,1]", "canvas_baked_in": canvas },
                        { "name": "mask_2",  "shape": [1, 1, canvas/2, canvas/2], "dtype": "float32", "layout": "NCHW", "units": "binary valid extent" },
                        { "name": "mask_4",  "shape": [1, 1, canvas/4, canvas/4], "dtype": "float32", "layout": "NCHW", "units": "binary valid extent" },
                        { "name": "mask_8",  "shape": [1, 1, 4*side, 4*side],   "dtype": "float32", "layout": "NCHW", "units": "binary valid extent" },
                        { "name": "mask_16", "shape": [1, 1, 2*side, 2*side],   "dtype": "float32", "layout": "NCHW", "units": "binary valid extent" },
                        { "name": "mask_32", "shape": [1, 1, side, side],   "dtype": "float32", "layout": "NCHW", "units": "binary valid extent" }
                    ],
                    "outputs": [
                        { "name": "E",   "shape": [1, tokens, 512],       "dtype": "float32", "layout": "NTC",  "semantics": "final encoder features at the stride-32 token grid (canvas-dependent token count), channel-RMS-normalised and masked" },
                        { "name": "S16", "shape": [1, 256, 2*side, 2*side],    "dtype": "float32", "layout": "NCHW", "semantics": "silu(stem stride-16 stage), post-mask" },
                        { "name": "S8",  "shape": [1, 128, 4*side, 4*side],    "dtype": "float32", "layout": "NCHW", "semantics": "silu(stem stride-8 stage), post-mask" }
                    ]
                },
                {
                    "file": "neck_head.onnx",
                    "sha256": neck_sha256,
                    "opset": 13,
                    "ir_version": 8,
                    "role": "encoder features -> dense features + raw detection logits",
                    "inputs": [
                        { "name": "e",      "shape": [1, tokens, 512],    "dtype": "float32", "layout": "NTC",  "source": "encoder.onnx output E, unchanged" },
                        { "name": "s16",    "shape": [1, 256, 2*side, 2*side], "dtype": "float32", "layout": "NCHW", "source": "encoder.onnx output S16, unchanged" },
                        { "name": "s8",     "shape": [1, 128, 4*side, 4*side], "dtype": "float32", "layout": "NCHW", "source": "encoder.onnx output S8, unchanged" },
                        { "name": "mask16", "shape": [1, 1, 2*side, 2*side],   "dtype": "float32", "layout": "NCHW", "source": "IDENTICAL to encoder.onnx input mask_16 (rename only)" },
                        { "name": "mask8",  "shape": [1, 1, 4*side, 4*side],   "dtype": "float32", "layout": "NCHW", "source": "IDENTICAL to encoder.onnx input mask_8 (rename only)" }
                    ],
                    "outputs": [
                        { "name": "dense", "shape": [1, 128, 4*side, 4*side], "dtype": "float32", "layout": "NCHW", "semantics": "masked, final-normed neck features. Pre-head, no selection. Zero outside mask8." },
                        { "name": "raw",   "shape": [1, 4*side, 4*side, 10],  "dtype": "float32", "layout": "NHWC", "semantics": "raw detection logits at the stride-8 grid, before any activation or selection. NHWC, unlike every other tensor here." }
                    ]
                }
            ],
            "glue": {
                "description": "The only work between the graphs. Both operations are renames of \
                    tensors already in hand, not computations, which is why Strategy A costs no \
                    accuracy.",
                "operations": [
                    { "target": "neck_head.onnx:e", "from": "encoder.onnx:E" },
                    { "target": "neck_head.onnx:s16", "from": "encoder.onnx:S16" },
                    { "target": "neck_head.onnx:s8", "from": "encoder.onnx:S8" },
                    { "target": "neck_head.onnx:mask16", "from": "encoder.onnx:mask_16" },
                    { "target": "neck_head.onnx:mask8", "from": "encoder.onnx:mask_8" }
                ]
            }
        },

        // ---- tensor coverage --------------------------------------------------------------
        "tensor_coverage": {
            "encoder": {
                "exported": identity.encoder_tensors,
                "source_tensors": encoder_shapes.len(),
                "elements": encoder_elements,
                "scope": "every tensor in paramend::encoder::parameter_shapes(): stem, 16 body blocks, 12 top blocks, registers, level gates, enc_norm, 12 level norms",
            },
            "neck_head": {
                "exported": identity.neck_tensors,
                "source_tensors": neck_shapes.len(),
                "elements": neck_elements,
                "tensor_names": neck_shapes.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
                "scope": "every tensor in paramend::neck::parameter_shapes(): 3 projections, 5 norms, 4 depthwise, 4 pointwise, head kernel + bias",
            },
            "total_exported": identity.encoder_tensors + identity.neck_tensors,
            "checkpoint_tensors_total": identity.tensors_total,
            "not_exported": {
                "count": identity.tensors_total - identity.encoder_tensors - identity.neck_tensors,
                "includes": "the OCR/CTC reader, the semantic decoder, the mask/segmentation head, the transformer/MTB stack and every training-state tensor. None of them is on the image->boxes path this package implements."
            }
        },

        // ---- preprocessing / postprocessing pointers --------------------------------------
        "preprocessing": {
            "document": "preprocessing.json",
            "summary": {
                "resample": "Pillow 8-bit BILINEAR, 22-bit fixed-point, two separable passes",
                "canvas": canvas,
                "ratio": letterbox.ratio,
                "resized_width": letterbox.width,
                "resized_height": letterbox.height,
                "placement": "top-left, no centring",
                "canvas_fill_normalized": 0.0,
                "normalization": "float32(pixel) / 127.5 - 1.0",
                "output": "[1,3,canvas,canvas] float32 NCHW",
                "masks": "5 valid-extent masks, top-left ceil(h/s) x ceil(w/s) block = 1.0",
            },
            "inverse": "source_px = canvas_fraction * canvas * source_extent / resized_extent, clamped to the source image"
        },
        "postprocessing": {
            "document": "postprocessing.json",
            "summary": {
                "activation": "sigmoid on the centre channel",
                "peaks": "3x3 local maximum, clipped edges, ties are peaks",
                "confidence": CONFIDENCE,
                "confidence_note": "selection parameter, historical default, not tuned here",
                "nms": "greedy per kind, drop if IoU > 0.5",
                "nms_iou": NMS_IOU,
                "caps": { "object": paramend::detection::OBJECT_CANDIDATE_LIMIT, "text": paramend::detection::TEXT_CANDIDATE_LIMIT },
                "box_units": "canvas fractions in [0,1]"
            }
        },
        "labels": { "document": "labels.json", "classes": 2, "raw_channels": 10 },

        // ---- coordinate conventions, stated once, plainly ----------------------------------
        "coordinate_conventions": {
            "box_format": "x0y0x1y1",
            "units": "canvas fractions of the declared canvas, range [0,1] — NOT pixels, NOT image-relative",
            "origin": "top-left of the canvas",
            "x_axis": "increases right",
            "y_axis": "increases down",
            "padding_location": "right and bottom (top-left placement, no centring)",
            "back_to_source_pixels": "source_x = clamp(x_canvas * source_width * canvas / resized_width, 0, source_width); source_y = clamp(y_canvas * source_height * canvas / resized_height, 0, source_height)",
            "grid": { "stride32": side, "stride16": 2 * side, "stride8": 4 * side },
            "note": "A box may legitimately end below 1.0 on the right/bottom: that region is pad, \
                not image. Do not renormalise boxes by the resized extent."
        },

        // ---- precision --------------------------------------------------------------------
        "precision": {
            "weights": "float32",
            "activations": "float32",
            "accumulation": "float32",
            "mixed_precision": false,
            "quantisation": "none",
            "note": "The reference forward ran in Burn 0.20.1 NdArray<f32> on CPU. Nothing in this \
                package is fp16, bf16 or int8, so a consumer must not enable ONNX Runtime \
                fp16/int8 transformers expecting to reproduce these numbers.",
        },

        // ---- runtime support --------------------------------------------------------------
        "supported_runtime": {
            "verified_on": {
                "onnxruntime": "reported by verify.py -- see verification.json",
                "execution_provider": "CPUExecutionProvider",
                "graph_optimisation": "ORT_DISABLE_ALL (the strictest setting; enables nothing)",
                "python": "3",
                "dependencies": ["onnxruntime", "numpy", "onnx"]
            },
            "expected_elsewhere": "standard ONNX opset 13 operators only; no custom ops, no \
                contrib ops, no dynamic shapes. Any conforming opset-13 runtime should load both \
                graphs. Only ONNX Runtime is claimed as verified.",
            "operators_used": "Add, Concat, Conv, Div, Gather, Identity, Less, MatMul, Mul, Pad, \
                ReduceMean, ReduceSum, Reshape, Sqrt, Sub, Tanh, Transpose, Unsqueeze, Cast, \
                Where, Softmax, Slice, Split, Erf-free tanh-GELU",
            "not_supported": ["browsers without a WebAssembly ONNX runtime (untested here)", "GPU execution providers (the export was verified on CPU only)"],
            "batch": "1 only; the batch axis is static"
        },

        // ---- limitations: honest, specific, not hedged ------------------------------------
        "limitations": [
            "NOT A SINGLE MERGED MODEL. Two ONNX files plus a documented rename. A consumer must run both and keep the order.",
            "NO OCR. `raw` gives boxes. There is no character, word or transcript output: the CTC/reader head is not exported.",
            "NO SEGMENTATION. The mask head is not exported. `dense` is a feature map you must not mistake for a mask.",
            "The declared canvas IS BAKED IN. The encoder graph has static shapes, so one package serves one canvas. A different canvas needs a fresh emit.",
            "BATCH 1 ONLY.",
            "CPU ONLY. No GPU execution provider was exercised; do not assume parity there.",
            quality_caveat,
            "THE THRESHOLD IS A SELECTION PARAMETER. 0.3 is the crate's historical default, present so the reference reproduces; it is not a tuned operating point.",
        ],

        // ---- parity contract: what verify.py must establish -------------------------------
        "parity": {
            "document": "verification.json, written by verify.py",
            "gate_is_on_final_output": true,
            "gate_note": "The comparison is on the FINAL decoded boxes, scores and \
                class ids after the whole chain. Intermediate tensors are compared and reported so \
                a failure can be localised, but they do not decide the verdict.",
            "tolerances": Tolerances::declared(),
            "tolerance_provenance": {
                "logits_absolute": "paramend::neck::FORWARD_ABSOLUTE, frozen in the crate",
                "logits_relative": "paramend::neck::RELATIVE, frozen in the crate",
                "dense_absolute": "encoder.rs's declared elementwise gate, 2e-4",
                "dense_relative": "encoder.rs's declared rtol-to-reference-max, 1e-5",
                "decoded": "Declared before measurement in DecodedTolerance::default. A decoded box is a discrete selection, so the gate is IoU + corner + score agreement rather than a single absolute number.",
                "widening_policy": "Tolerances are declared before the measurement and are not \
                    adjusted to a result. If a checkpoint fails one, the cause is investigated and \
                    recorded in the verification output."
            },
            "null_hypothesis_control": {
                "required": true,
                "arms": [
                    "corrupt one exported initializer (x1.05): verification MUST fail",
                    "wrong preprocessing scale (255.0 instead of 127.5): verification MUST fail",
                    "the unmodified package: verification MUST pass"
                ],
                "reason": "A check that passes a corrupted package proves nothing."
            }
        },

        // ---- evidence scope for this package -------------------------------------------
        "prior_verification_evidence": {
            "encoder_graph_verification": {
                "scope": "Separate encoder-graph check, not a result of this package. Its \
                    encoder-only chain was previously compared against a bound that belongs to the \
                    neck, not the encoder; that comparison is not restated here as a pass. This \
                    package declares its own dense and logit bounds and its own decoded-output \
                    gate in this manifest, and measures them in verification.json."
            },
            "neck_head_graph_verification": {
                "scope": "Separate neck/head graph check, not a result of this package. This \
                    package's joint image-to-boxes verification is written to verification.json."
            },
            "this_package": "No verification result is embedded here. verify.py checks the package \
                bytes and compares the graphs and decoded output against native_reference.json, \
                writing the result to verification.json."
        },

        "provenance": {
            "reused_modules": {
                "note": "src/proto.rs, src/graph.rs and src/ops.rs are byte-identical copies of the \
                    reference encoder emitter modules. The copies are listed here with their sha256 \
                    so an auditor can compare them against the upstream files directly.",
                "upstream_directory": "external encoder emitter source",
                "files": encoder_module_hashes(),
            },
            "neck_emitter": "crates/paramend/src/export.rs::export_neck_head, called read-only through the public API. Its own manifest and fixture are kept under _neck_export_raw/.",
            "crate_readonly": true,
            "native_reference_file": "native_reference.json",
            "input_image": reference.image,
        }
    }))
}

/// The verifier's authoritative source, embedded at build time.
///
/// `verify.py` inside the package must be **byte-identical** to this file, or `hashes.json`
/// would describe a script nobody ran. Embedding it and writing it from the emitter is what
/// makes "the script in the package" and "the script in the repository" the same bytes: there is
/// no path by which they can drift. `include_str!` rather than `include_bytes!` so the file stays
/// a normal `.py` that a linter and a reader can open.
pub const VERIFY_PY: &str = include_str!("../verify.py");

/// The Pillow MIT-CMU permission notice that travels with each emitted `verify.py` copy.
///
/// `verify.py` embeds an independent NumPy port of Pillow's 8-bit BILINEAR resampler. Its
/// permission notice must accompany every copy, so the emitter writes this file next to the
/// verifier inside the package. Source rights and model rights stay separate.
pub const VERIFIER_LICENSE_PATH: &str = "LICENSES/Pillow-MIT-CMU.txt";
/// The permission text written to [`VERIFIER_LICENSE_PATH`].
pub const VERIFIER_LICENSE_TEXT: &str = include_str!("../../../LICENSES/Pillow-MIT-CMU.txt");

/// Source and third-party licence/notice files that travel with an emitted ONNX package.
///
/// The package embeds `verify.py` (Pillow MIT-CMU port) and graphs derived from the
/// Oasis-adapted Paramend implementation (Apache-2.0), with original Paramend source
/// under MIT. `verify.py` and the emitted `README.md` point at `THIRD_PARTY_NOTICES.md`
/// and `LICENSES/`, so the emitter writes the complete product notice set into the
/// package rather than leaving those references dangling.
pub const PACKAGE_NOTICE_FILES: &[(&str, &str)] = &[
    ("LICENSE", include_str!("../../../LICENSE")),
    (
        "THIRD_PARTY_NOTICES.md",
        include_str!("../../../THIRD_PARTY_NOTICES.md"),
    ),
    (
        "LICENSES/Apache-2.0.txt",
        include_str!("../../../LICENSES/Apache-2.0.txt"),
    ),
    (
        "LICENSES/Archify-3.1.0-MIT.txt",
        include_str!("../../../LICENSES/Archify-3.1.0-MIT.txt"),
    ),
    (
        "LICENSES/JetBrainsMono-OFL-1.1.txt",
        include_str!("../../../LICENSES/JetBrainsMono-OFL-1.1.txt"),
    ),
    ("LICENSES/Pillow-MIT-CMU.txt", VERIFIER_LICENSE_TEXT),
    (
        "LICENSES/Zlib.txt",
        include_str!("../../../LICENSES/Zlib.txt"),
    ),
];

/// Write the product licence/notice files into an emitted package.
pub fn write_package_notices(directory: &Path) -> Result<()> {
    for &(relative, text) in PACKAGE_NOTICE_FILES {
        let target = directory.join(relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        }
        fs::write(&target, text).with_context(|| format!("write {}", target.display()))?;
    }
    Ok(())
}

/// Write `verify.py` into the package and make it executable, together with its notices.
pub fn write_verify_py(directory: &Path) -> Result<PathBuf> {
    let path = directory.join("verify.py");
    fs::write(&path, VERIFY_PY).with_context(|| format!("write {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(&path)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions)?;
    }
    write_package_notices(directory)?;
    Ok(path)
}

/// sha256 of the three vendored modules, computed from the source at build time.
fn encoder_module_hashes() -> serde_json::Value {
    serde_json::json!({
        "proto.rs": sha256(include_bytes!("proto.rs")),
        "graph.rs": sha256(include_bytes!("graph.rs")),
        "ops.rs": sha256(include_bytes!("ops.rs")),
        "encoder_graph.rs": sha256(include_bytes!("encoder_graph.rs")),
        "note": "encoder_graph.rs is the emitter's main.rs with its `main()` replaced by \
            `emit_encoder`; the graph-building code is unchanged.",
    })
}

/// The line a report must carry so a run on the original checkpoint is never mislabelled.
pub fn checkpoint_label_for_report(identity: &CheckpointIdentity) -> String {
    if identity.provenance.is_original_checkpoint {
        format!(
            "CHECKPOINT: ORIGINAL (sha256 {}). This is a pipeline-validation export, NOT a \
             full-cycle export. Re-run with a trained checkpoint to complete the cycle.",
            identity.sha256
        )
    } else {
        format!(
            "CHECKPOINT: TRAINED (sha256 {}). Full-cycle export from a trained checkpoint.",
            identity.sha256
        )
    }
}

// =============================================================================================
// Composing the full checkpoint from a frozen base + a trained subset
// =============================================================================================

/// Write a safetensors checkpoint holding `base`'s tensors with `trained`'s tensors substituted.
///
/// # Why this exists
///
/// **neck and raw head only** — the encoder is frozen, and its own gate records the encoder's
/// `max_absolute_change: 0.0` across the run. The artifact that training writes is therefore the
/// 18 neck tensors, not a 583-tensor checkpoint, because writing 7.8M unchanged encoder
/// parameters again would be a copy, not a result.
///
/// But an image→boxes package needs the encoder weights too. Reconstructing the deployable
/// checkpoint is therefore `base ⊕ trained`, and it must be done **by hash identity, not by
/// trust**: this function verifies that every frozen tensor in `base` is still present and that
/// the substitution covers only names the trained side actually provides. If the trained file
/// also contained encoder tensors, they would replace the base's, so the same code handles a
/// partial *and* a full trained checkpoint — the only difference is which names `trained` holds.
///
/// The base must be the very checkpoint the training run started from; [`compose_checkpoint`]
/// takes `expected_base_sha256` and fails closed if the base does not have it, so a merge of a
/// trained neck onto the *wrong* encoder cannot silently produce a package.
/// Write a safetensors file with a deterministic header.
///
/// Entries must already be sorted by name. The header is built as a `serde_json::Map` (a
/// `BTreeMap`), padded with spaces to the 8-byte boundary the format requires, and followed by
/// the tensor payload in entry order. This exists because `safetensors::serialize` accepts a
/// `HashMap` and therefore emits a different header on every run.
fn write_safetensors_sorted(
    entries: &[(String, Vec<usize>, Vec<u8>)],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let mut payload = Vec::new();
    // The safetensors header is FLAT: every tensor name is a top-level key, with the reserved
    // `__metadata__` key alongside them.
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".to_owned(),
        serde_json::to_value(metadata).map_err(|error| anyhow::anyhow!("metadata: {error}"))?,
    );
    for (name, shape, raw) in entries {
        let start = payload.len();
        payload.extend_from_slice(raw);
        let end = payload.len();
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let mut header = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while (8 + header.len()) % 8 != 0 {
        header.push(b' ');
    }
    let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

pub fn compose_checkpoint(
    base: &Path,
    trained: &Path,
    destination: &Path,
    expected_base_sha256: Option<&str>,
) -> Result<CompositionReport> {
    let base_bytes = fs::read(base).with_context(|| format!("read {}", base.display()))?;
    let base_sha = sha256(&base_bytes);
    if let Some(expected) = expected_base_sha256 {
        ensure!(
            base_sha == expected,
            "base checkpoint {} has sha256 {base_sha}, but training started from {expected}: \
             merging a trained subset onto a different encoder would produce a package whose \
             encoder and neck never ran together",
            base.display()
        );
    }
    let trained_bytes = fs::read(trained).with_context(|| format!("read {}", trained.display()))?;

    let (_, base_header) = SafeTensors::read_metadata(&base_bytes)?;
    let (_, trained_header) = SafeTensors::read_metadata(&trained_bytes)?;
    let base_tensors = base_header.tensors();
    let trained_tensors = trained_header.tensors();

    let mut substituted: Vec<String> = Vec::new();
    let mut inherited: Vec<String> = Vec::new();
    let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, info) in &base_tensors {
        if let Some(view) = lookup(&trained_bytes, trained_tensors.get(name), name)? {
            ensure!(
                view.1 == info.shape,
                "{name}: trained shape {:?} differs from the base shape {:?}",
                view.1,
                info.shape
            );
            entries.push((name.clone(), view.1, view.0));
            substituted.push(name.clone());
        } else {
            let view = read_tensor(&base_bytes, name)?;
            entries.push((name.clone(), info.shape.clone(), view));
            inherited.push(name.clone());
        }
    }
    // Only the explicitly versioned Paramend region-classifier parameters may be added.
    // Original Mirage tensor names and shapes are never changed.
    let added = trained_tensors
        .keys()
        .filter(|n| !base_tensors.contains_key(*n))
        .collect::<Vec<_>>();
    if !added.is_empty() {
        use paramend::region_classifier::{BIAS, WEIGHT, WIDTH};
        ensure!(
            added.len() == 2
                && trained_tensors.contains_key(WEIGHT)
                && trained_tensors.contains_key(BIAS),
            "unknown added parameters; only Paramend region_v2 is supported"
        );
        let ws = &trained_tensors[WEIGHT].shape;
        let bs = &trained_tensors[BIAS].shape;
        ensure!(
            ws.len() == 2 && ws[0] == WIDTH && ws[1] >= 2 && bs == &vec![ws[1]],
            "invalid region classifier shapes"
        );
        for name in [WEIGHT, BIAS] {
            let view = lookup(&trained_bytes, trained_tensors.get(name), name)?
                .context("missing semantic tensor")?;
            entries.push((name.into(), view.1, view.0));
            substituted.push(name.into());
        }
    }

    entries.sort_by(|left, right| left.0.cmp(&right.0));
    // `base_tensors` is a HashMap, so the substitution/inheritance lists and the reported sample
    // would otherwise change order between identical runs. Sort them: composition identity must
    // be a function of the inputs, not of hash iteration.
    substituted.sort();
    inherited.sort();
    let views: Vec<(String, Vec<usize>, Vec<u8>)> = entries;
    for (name, shape, raw) in &views {
        TensorView::new(Dtype::F32, shape.clone(), raw)
            .map_err(|error| anyhow::anyhow!("tensor view {name}: {error:?}"))?;
    }
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "paramend.composed_from_base_sha256".to_owned(),
        base_sha.clone(),
    );
    metadata.insert(
        "paramend.composed_from_trained_sha256".to_owned(),
        sha256(&trained_bytes),
    );
    metadata.insert(
        "paramend.composed_substituted".to_owned(),
        substituted.len().to_string(),
    );
    // `safetensors::serialize` takes a `HashMap`, whose iteration order is randomized per
    // process, so two identical compositions produced different bytes and therefore different
    // package digests. Write the header ourselves with sorted keys: the composition identity is
    // then a function of the inputs alone.
    let bytes = write_safetensors_sorted(&views, &metadata)?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(destination, &bytes).with_context(|| format!("write {}", destination.display()))?;

    let report = CompositionReport {
        base: base.display().to_string(),
        base_sha256: base_sha,
        trained: trained.display().to_string(),
        trained_sha256: sha256(&trained_bytes),
        destination: destination.display().to_string(),
        destination_sha256: sha256(&bytes),
        tensors_total: views.len(),
        substituted_count: substituted.len(),
        inherited_count: inherited.len(),
        substituted,
        inherited_sample: inherited.into_iter().take(8).collect(),
    };
    Ok(report)
}

fn lookup(
    bytes: &[u8],
    info: Option<&&safetensors::tensor::TensorInfo>,
    name: &str,
) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
    match info {
        None => Ok(None),
        Some(_) => Ok(Some((read_tensor(bytes, name)?, {
            let archive = SafeTensors::deserialize(bytes)?;
            archive.tensor(name)?.shape().to_vec()
        }))),
    }
}

fn read_tensor(bytes: &[u8], name: &str) -> Result<Vec<u8>> {
    let archive = SafeTensors::deserialize(bytes)?;
    let view = archive
        .tensor(name)
        .with_context(|| format!("tensor {name} absent"))?;
    ensure!(view.dtype() == Dtype::F32, "{name}: F32 required");
    Ok(view.data().to_vec())
}

/// What [`compose_checkpoint`] did, for the manifest and the console.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositionReport {
    /// Base checkpoint path.
    pub base: String,
    /// Base checkpoint sha256.
    pub base_sha256: String,
    /// Trained-subset checkpoint path.
    pub trained: String,
    /// Trained-subset checkpoint sha256.
    pub trained_sha256: String,
    /// Composed checkpoint path.
    pub destination: String,
    /// Composed checkpoint sha256.
    pub destination_sha256: String,
    /// Tensors in the composed file.
    pub tensors_total: usize,
    /// Tensors taken from the trained subset.
    pub substituted_count: usize,
    /// Tensors taken from the base.
    pub inherited_count: usize,
    /// Names taken from the trained subset.
    pub substituted: Vec<String>,
    /// A few names taken from the base, so the split is visible without the full list.
    pub inherited_sample: Vec<String>,
}
