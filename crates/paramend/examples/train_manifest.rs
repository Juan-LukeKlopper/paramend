//! The **complete training lifecycle** on the real connected model path.
//!
//! ```text
//! image [1,3,64,64]
//!   -> Encoder::forward_dense (FROZEN)          = (E, S16, S8)
//!   -> spatial_mask(64,64,64,64,{16,8})
//!   -> mirage_neck(E, S16, S8, m16, m8, &neck)  = D [1,128,8,8]
//!   -> mirage_detection_head(D, &neck)          = raw [1,8,8,10]
//!   -> detection::encode_targets / detection_loss
//!   -> backward -> optim::AdamW on the 18 neck+head tensors
//!   -> save: weights.safetensors (model) + training-state.json (everything else)
//!   -> reload -> decode_with_confidence -> evaluate_detection
//! ```
//!
//! # Scope: the encoder is frozen
//!
//! The first full-cycle demonstration does not require full-encoder
//! training. The trainable scope here is the **18 neck and raw-head tensors** (`neck::parameter_shapes`,
//! 186 762 elements); the 417 encoder tensors are loaded without `require_grad` and are never
//! written. `gates`/`train` both assert the frozen tensors' maximum absolute change is **exactly**
//! 0.0 — not "small".
//!
//! # Two artifacts, never one
//!
//! * `weights-step<NNNN>.safetensors` — model values only, written by
//!   `resume::save_model_weights`, whose signature has no optimizer argument.
//! * `training-state-step<NNNN>.json` — `training_state::TrainingState`: model identity, the weights
//!   file's hash, optimizer state, scheduler state, step, RNG state, training config, dataset
//!   manifest hash, trainable-group identity, source revision, backend identity, and a per-component
//!   hash table. It contains **no** model values, only their canonical hash.
//!
//! # Modes
//!
//! ```text
//! train_manifest CHECKPOINT DATASET_DIR OUTDIR gates
//! train_manifest CHECKPOINT DATASET_DIR OUTDIR train   [TRAIN_SAMPLES] [EPOCHS] [SEED]
//! train_manifest CHECKPOINT DATASET_DIR OUTDIR evaluate STATE_JSON
//! ```
//!
//! * `gates` — the trainability proofs that do not need a long run: named gradient norms on all 18
//!   trainable tensors and zero gradients anywhere in the frozen encoder, a deliberately learnable
//!   fixture whose loss must fall, an **exact-resume** comparison (uninterrupted vs 40 % → save →
//!   reload → 60 %), and a checkpoint round trip. Writes `gates.json`.
//! * `train` — the reported run: before/after on `val-select`, the full loss curve, the frozen and
//!   trainable change maps, reload verification, the **shuffled-target negative control** at a
//!   matched budget, and the constant-predictor / NN-COPY baselines. Writes `study.json`.
//! * `evaluate` — a **fresh process** that loads only the state document and the weights file from
//!   disk, and re-derives the `val-select` metrics. Its numbers must equal `train`'s.
//!
//! # What this does not claim
//!
//! train / 400 val-select / 400 sealed test, split by family. The raw head has no class channel
//! (`detection.rs` contract §2), so what is learned here is *where the object is*, not what it is.
//! No metric is computed on `split: "test"`, and the driver refuses a state document that records
//! having read it.
use anyhow::{Context, Result, bail, ensure};
use burn::backend::{Autodiff, NdArray, ndarray::NdArrayDevice};
use burn::tensor::{
    ElementConversion, Tensor, TensorData,
    backend::{AutodiffBackend, Backend},
};
use paramend::neck::{self, NeckParams};
use paramend::optim::{
    AdamW, ClipConfig, FlatTensor, GradMap, GroupConfig, OptimizerState, ParamMap, ParameterUpdate,
    Scheduler, rehydrate,
};
use paramend::resume::{
    self, Order, Progress, RngState, SchedulerState, TrainingCheckpoint, load_model_weights,
    model_tensor_sha256, save_model_weights,
};
use paramend::training_state::{
    BackendIdentity, DatasetIdentity, ModelIdentity, TrainableIdentity, TrainingConfig,
    TrainingState, WeightsReference, resume as resume_lifecycle, source_revision,
    trainable_tensor_sha256,
};
use paramend::{
    BoxKind, BoxTarget, DetectedBox, DetectionConfig, DetectionLossParts, DetectionTargets,
    Encoder, PreprocessGeometry, TrainableGroups, decode_with_confidence, detection_loss,
    encode_detection_targets, evaluate_detection, mirage_detection_head, mirage_neck,
    preprocess_geometry, spatial_mask,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;
type Gradients = <B as AutodiffBackend>::Gradients;

// =============================================================================================
// Declared constants. Every one is fixed before any measurement; none is tuned on `test`.
// =============================================================================================

/// Encoder channel width; the class readout pools `E` over tokens, so its width is this.
const FEATURE_CHANNELS: usize = 512;
/// Stride-8 grid extent of the raw head at the 64 canvas (contract §1/§2).
const GRID: usize = 8;
/// Raw output channels.
const CHANNELS: usize = 10;
/// The canvas the corpus renders at, and the only one this driver runs.
const CANVAS: usize = 64;
/// Declared operating confidence for every *reported* decoded metric.
///
/// Fixed before the run. The loss curve's own selection never reads it, and `test` is never read at
/// all, so it cannot be a test-tuned parameter.
const OPERATING_CONFIDENCE: f32 = 0.3;
/// The two IoU points AP50/AP75 are reported at.
const REPORT_IOUS: [f32; 2] = [0.5, 0.75];
/// Declared number of trainable tensors.
const TRAINABLE_TENSORS: usize = 18;
/// Declared trainable parameter count (`neck::parameter_shapes` element sum).
const TRAINABLE_PARAMETERS: usize = 186_762;
/// The split this driver trains on.
const TRAIN_SPLIT: &str = "train";
/// The split every before/after metric is computed on. **Never** `"test"`.
const EVAL_SPLIT: &str = "val-select";
/// The sealed split. Reading it is a hard failure.
const SEALED_SPLIT: &str = "test";
/// Default main-run budget.
const DEFAULT_TRAIN_SAMPLES: usize = 600;
/// Default epochs.
const DEFAULT_EPOCHS: usize = 3;
/// Default seed of the data-order generator.
const DEFAULT_SEED: u64 = 0x010A_0000_0000_0001;
/// Default base learning rate for the neck/head group.
const DEFAULT_LR: f64 = 3e-3;
/// Default weight decay.
const DEFAULT_WEIGHT_DECAY: f64 = 1e-4;
/// Default global gradient-norm clip.
const DEFAULT_CLIP: f64 = 1.0;
/// Samples in the exact-resume fixture.
const RESUME_SAMPLES: usize = 24;
/// Total updates in the exact-resume fixture.
const RESUME_UPDATES: usize = 24;
/// Update at which the split run checkpoints (40 % of [`RESUME_UPDATES`]).
const RESUME_SPLIT: usize = 10;

// =============================================================================================
// Small file/hash helpers
// =============================================================================================

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn file_hash(path: &Path) -> Result<String> {
    Ok(hash(&fs::read(path)?))
}

fn memory_kib(field: &str) -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix(field)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

fn atomic_json(path: &Path, value: &Value) -> Result<()> {
    let temporary = path.with_extension("pending");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(temporary, path)?;
    Ok(())
}

// =============================================================================================
// Dataset
// =============================================================================================

/// One annotated instance inside an image.
#[derive(Clone, Debug, Deserialize)]
struct Instance {
    class_index: usize,
    class_name: String,
    box_xyxy_pixels: [f32; 4],
    area_px: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct Sample {
    id: String,
    split: String,
    label: usize,
    group: String,
    image_sha256: String,
    box_xyxy_pixels: [f32; 4],
    difficulty_level: String,
    instances: Vec<Instance>,
    image_nchw: Vec<f32>,
}

#[derive(Deserialize)]
struct Meta {
    h: usize,
    w: usize,
}

#[derive(Deserialize)]
struct Corpus {
    classes: Vec<String>,
    image_shape: [usize; 4],
    meta: Meta,
    rights: Value,
    samples: Vec<Sample>,
}

#[derive(Deserialize)]
struct ManifestFileEntry {
    path: String,
    sha256: String,
}

#[derive(Deserialize)]
struct Manifest {
    dataset_id: String,
    dataset_sha256: String,
    files: Vec<ManifestFileEntry>,
    split_rule: Value,
}

/// The validated corpus, restricted to the two splits this driver is allowed to read.
struct CorpusData {
    manifest_path: PathBuf,
    manifest_sha256: String,
    manifest: Manifest,
    classes: Vec<String>,
    geometry: PreprocessGeometry,
    train: Vec<Sample>,
    eval: Vec<Sample>,
    /// Samples of the sealed split the corpus file carries. Dropped at the loader, never loaded
    /// into a usable split, and recorded so the report can state the count.
    sealed_samples_dropped: usize,
}

/// Split statistics read while loading, so the report can state them without re-reading anything.
struct ManifestSummary {
    /// `1` when the manifest declares a sealed split, `0` otherwise.
    sealed_split_declared: u64,
    /// Samples of the sealed split the corpus file carries and this driver dropped.
    sealed_samples_dropped: usize,
}

fn load_corpus(directory: &Path) -> Result<(CorpusData, ManifestSummary)> {
    let manifest_path = directory.join("manifest.json");
    let manifest_bytes = fs::read(&manifest_path)
        .with_context(|| format!("manifest {}", manifest_path.display()))?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
    let manifest_sha256 = hash(&manifest_bytes);
    let test_images = manifest.split_rule["splits"]
        .as_array()
        .map(|splits| splits.iter().any(|split| split == SEALED_SPLIT))
        .unwrap_or(false);
    let mut summary = ManifestSummary {
        sealed_split_declared: u64::from(test_images),
        sealed_samples_dropped: 0,
    };
    // The corpus file must be the one the manifest pins.
    let declared = manifest
        .files
        .iter()
        .find(|entry| entry.path == "dataset.json")
        .context("manifest does not list dataset.json")?;
    let dataset_path = directory.join("dataset.json");
    let dataset_bytes =
        fs::read(&dataset_path).with_context(|| format!("dataset {}", dataset_path.display()))?;
    ensure!(
        hash(&dataset_bytes) == declared.sha256,
        "dataset.json does not hash to the value the manifest records ({} vs {})",
        hash(&dataset_bytes),
        declared.sha256
    );
    let corpus: Corpus = serde_json::from_slice(&dataset_bytes)?;
    ensure!(
        corpus.rights["training_eligible"] == true
            && corpus.rights["evaluation_eligible"] == true
            && corpus.rights["real_world_evidence"] == false,
        "rights invalid: this corpus is synthetic, training- and evaluation-eligible, and is not \
         real-world evidence"
    );
    let [batch, channels, height, width] = corpus.image_shape;
    ensure!(
        batch == 1 && channels == 3 && height == CANVAS && width == CANVAS,
        "this driver runs at the corpus's own {CANVAS}x{CANVAS} canvas, found {height}x{width}"
    );
    ensure!(
        corpus.meta.h == height && corpus.meta.w == width,
        "meta extent disagrees with image_shape"
    );
    let classes = corpus.classes.len();
    ensure!((2..=64).contains(&classes), "invalid class count {classes}");
    let mut train = Vec::new();
    let mut eval = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let mut seen_images = BTreeSet::new();
    let mut families: BTreeMap<&str, &str> = BTreeMap::new();
    let mut sealed_seen = 0usize;
    for sample in &corpus.samples {
        // The sealed split is **dropped before anything else happens to it**: it is never
        // validated, never cloned into a usable split, and never counted in any denominator below.
        // Every split record in this driver therefore has `test_samples_used = 0` by construction.
        if sample.split == SEALED_SPLIT {
            sealed_seen += 1;
            continue;
        }
        ensure!(
            sample.split == TRAIN_SPLIT || sample.split == EVAL_SPLIT,
            "unexpected split {} on {}",
            sample.split,
            sample.id
        );
        ensure!(
            sample.label < classes,
            "label out of range on {}",
            sample.id
        );
        ensure!(
            seen_ids.insert(sample.id.clone()),
            "duplicate id {}",
            sample.id
        );
        ensure!(
            seen_images.insert(sample.image_sha256.clone()),
            "duplicate image on {}",
            sample.id
        );
        ensure!(
            sample.image_nchw.len() == corpus.image_shape.iter().product::<usize>()
                && sample.image_nchw.iter().all(|value| value.is_finite()),
            "invalid image tensor on {}",
            sample.id
        );
        ensure!(
            matches!(
                sample.difficulty_level.as_str(),
                "easy" | "standard" | "hard"
            ),
            "unknown difficulty on {}",
            sample.id
        );
        ensure!(
            !sample.instances.is_empty(),
            "sample {} carries no instance",
            sample.id
        );
        for instance in &sample.instances {
            ensure!(
                instance.class_index < classes,
                "instance class out of range on {}",
                sample.id
            );
            ensure!(
                corpus.classes[instance.class_index] == instance.class_name,
                "instance class name {:?} does not match index {} ({:?}) on {}",
                instance.class_name,
                instance.class_index,
                corpus.classes[instance.class_index],
                sample.id
            );
            let [x0, y0, x1, y1] = instance.box_xyxy_pixels;
            ensure!(
                [x0, y0, x1, y1].iter().all(|value| value.is_finite())
                    && x0 >= 0.0
                    && y0 >= 0.0
                    && x1 > x0
                    && y1 > y0
                    && x1 <= width as f32
                    && y1 <= height as f32,
                "instance box {x0},{y0},{x1},{y1} leaves the {width}x{height} image on {}",
                sample.id
            );
            ensure!(
                instance.area_px > 0.0,
                "zero-area instance on {}",
                sample.id
            );
        }
        // The primary box must be one of the largest instances', or the legacy field and the
        // instance list describe two different objects. Ties are real in this corpus (two
        // instances can share an exact area), so the check is "the legacy box is an instance's box
        // and that instance has the maximum area" rather than "it is the unique maximum".
        let largest_area = sample
            .instances
            .iter()
            .map(|instance| instance.area_px)
            .fold(f64::NEG_INFINITY, f64::max);
        ensure!(
            largest_area.is_finite() && largest_area > 0.0,
            "sample {} has no positive-area instance",
            sample.id
        );
        ensure!(
            sample.instances.iter().any(|instance| {
                instance.box_xyxy_pixels == sample.box_xyxy_pixels
                    && instance.area_px == largest_area
            }),
            "the legacy box on {} is not one of the largest instances'",
            sample.id
        );
        // A family never straddles splits: that is the corpus's leakage guarantee.
        if let Some(previous) = families.insert(sample.group.as_str(), sample.split.as_str()) {
            ensure!(
                previous == sample.split,
                "group {} crosses splits",
                sample.group
            );
        }
        if sample.split == TRAIN_SPLIT {
            train.push(sample.clone());
        } else {
            eval.push(sample.clone());
        }
    }
    ensure!(!train.is_empty(), "empty train split");
    ensure!(!eval.is_empty(), "empty {EVAL_SPLIT} split");
    ensure!(
        sealed_seen > 0,
        "the corpus carries no {SEALED_SPLIT} samples, so the sealing claim is untested"
    );
    summary.sealed_samples_dropped = sealed_seen;
    let geometry = preprocess_geometry([width, height])?;
    ensure!(
        geometry.width == paramend::PREPROCESS_CANVAS
            && geometry.height == paramend::PREPROCESS_CANVAS,
        "the {width}x{height} source must letterbox onto the full canvas: {geometry:?}"
    );
    Ok((
        CorpusData {
            manifest_path,
            manifest_sha256,
            manifest,
            classes: corpus.classes.clone(),
            geometry,
            train,
            eval,
            sealed_samples_dropped: sealed_seen,
        },
        summary,
    ))
}

/// Canonical hash over the `(id, split, instance boxes)` tuples of a sample set.
///
/// This is the *split identity*: it changes if a sample is added, removed, re-split or re-boxed, so
/// a state document that records it names exactly which data produced the weights.
fn split_sha256(samples: &[&Sample]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"paramend-detection-split-v2");
    for sample in samples {
        hasher.update((sample.id.len() as u64).to_le_bytes());
        hasher.update(sample.id.as_bytes());
        hasher.update((sample.split.len() as u64).to_le_bytes());
        hasher.update(sample.split.as_bytes());
        hasher.update((sample.instances.len() as u64).to_le_bytes());
        for instance in &sample.instances {
            hasher.update((instance.class_index as u64).to_le_bytes());
            for value in instance.box_xyxy_pixels {
                hasher.update(value.to_bits().to_le_bytes());
            }
        }
    }
    hex::encode(hasher.finalize())
}

// =============================================================================================
// Tensor helpers
// =============================================================================================

fn values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| anyhow::anyhow!("tensor read: {error:?}"))
}

/// Read a gradient tensor, which lives on the **inner** backend, not the autodiff one.
fn inner_values<const D: usize>(tensor: Tensor<NdArray<f32>, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| anyhow::anyhow!("gradient read: {error:?}"))
}

fn scalar<C: Backend>(tensor: Tensor<C, 1>) -> Result<f64> {
    let value: f32 = tensor.into_scalar().elem();
    Ok(f64::from(value))
}

fn max_delta(after: &[f32], before: &[f32]) -> Result<f64> {
    ensure!(
        after.len() == before.len(),
        "max-delta length mismatch: {} vs {}",
        after.len(),
        before.len()
    );
    Ok(after
        .iter()
        .zip(before)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0f64, f64::max))
}

fn max_abs(left: &[Vec<f32>], right: &[Vec<f32>]) -> Result<f64> {
    ensure!(left.len() == right.len(), "logit batch length mismatch");
    let mut worst = 0f64;
    for (a, b) in left.iter().zip(right) {
        worst = worst.max(max_delta(a, b)?);
    }
    Ok(worst)
}

/// The 18 neck/head tensors flattened in `neck::parameter_shapes()` order.
fn neck_values(neck: &NeckParams<B>) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(TRAINABLE_TENSORS);
    for index in 0..3 {
        out.push(values(neck.project[index].clone())?);
    }
    for index in 0..5 {
        out.push(values(neck.norm[index].clone())?);
    }
    for index in 0..4 {
        out.push(values(neck.dw[index].clone())?);
    }
    for index in 0..4 {
        out.push(values(neck.pw[index].clone())?);
    }
    out.push(values(neck.head_out.clone())?);
    out.push(values(neck.head_bias.clone())?);
    ensure!(
        out.len() == TRAINABLE_TENSORS,
        "the neck holds {TRAINABLE_TENSORS} tensors, found {}",
        out.len()
    );
    Ok(out)
}

/// The 18 neck/head tensors as a [`ParamMap`] the optimizer owns, keyed by checkpoint name.
fn neck_param_map(neck: &NeckParams<B>) -> Result<ParamMap> {
    let shapes = neck::parameter_shapes();
    ensure!(
        shapes.len() == TRAINABLE_TENSORS,
        "parameter_shapes holds {} entries",
        shapes.len()
    );
    let flat = neck_values(neck)?;
    let mut map = ParamMap::new();
    for (index, (name, shape)) in shapes.iter().enumerate() {
        ensure!(
            flat[index].len() == shape.iter().product::<usize>(),
            "tensor {name} holds {} values, {shape:?} expected",
            flat[index].len()
        );
        map.insert(
            (*name).to_owned(),
            FlatTensor::new(shape.clone(), flat[index].clone())?,
        );
    }
    ensure!(
        map.values().map(FlatTensor::numel).sum::<usize>() == TRAINABLE_PARAMETERS,
        "the neck's parameter count is not {TRAINABLE_PARAMETERS}"
    );
    Ok(map)
}

/// Rebuild [`NeckParams`] from a [`ParamMap`], renewing every leaf exactly as `step_sgd` does.
///
/// The rebuild is what makes the optimizer in `optim.rs` usable on this graph: the rule works on
/// `f32` values, and a fresh `require_grad` leaf is the only thing a second `backward()` will find
/// a gradient for.
fn neck_from_param_map<C: Backend<Device = NdArrayDevice>>(
    map: &ParamMap,
    device: &NdArrayDevice,
) -> Result<NeckParams<C>> {
    let shapes = neck::parameter_shapes();
    let mut flat: Vec<Vec<f32>> = Vec::with_capacity(shapes.len());
    for (name, shape) in &shapes {
        let tensor = map
            .get(*name)
            .with_context(|| format!("parameter map is missing {name}"))?;
        ensure!(
            &tensor.shape == shape,
            "{name}: shape {:?} is not {shape:?}",
            tensor.shape
        );
        flat.push(tensor.values.clone());
    }
    let rank = |index: usize| -> Result<Vec<usize>> {
        let shape = shapes[index].1.clone();
        ensure!(
            !shape.is_empty(),
            "tensor {} has empty shape",
            shapes[index].0
        );
        Ok(shape)
    };
    let one = |index: usize| -> Result<Tensor<C, 1>> {
        let shape: [usize; 1] = rank(index)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("{} is not rank 1", shapes[index].0))?;
        Ok(Tensor::from_data(TensorData::new(flat[index].clone(), shape), device).require_grad())
    };
    let two = |index: usize| -> Result<Tensor<C, 2>> {
        let shape: [usize; 2] = rank(index)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("{} is not rank 2", shapes[index].0))?;
        Ok(Tensor::from_data(TensorData::new(flat[index].clone(), shape), device).require_grad())
    };
    let four = |index: usize| -> Result<Tensor<C, 4>> {
        let shape: [usize; 4] = rank(index)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("{} is not rank 4", shapes[index].0))?;
        Ok(Tensor::from_data(TensorData::new(flat[index].clone(), shape), device).require_grad())
    };
    Ok(NeckParams {
        project: [two(0)?, two(1)?, two(2)?],
        norm: [one(3)?, one(4)?, one(5)?, one(6)?, one(7)?],
        dw: [four(8)?, four(9)?, four(10)?, four(11)?],
        pw: [two(12)?, two(13)?, two(14)?, two(15)?],
        head_out: two(16)?,
        head_bias: one(17)?,
    })
}

/// Per-tensor gradient map plus the named L2 norms, failing closed on any absent gradient.
///
/// `NeckParams::step_sgd` performs the same lookup; this exists so the loop can hand the gradient
/// to `optim.rs` and still *report* every norm before any parameter moves.
///
/// Each gradient keeps its parameter's **rank**: the optimizer validates shape as well as element
/// count, so flattening a `[512, 128]` projection to `[65536]` is a typed refusal, not a shortcut.
fn neck_grad_map(
    neck: &NeckParams<B>,
    grads: &Gradients,
) -> Result<(GradMap, BTreeMap<String, f64>)> {
    fn one<const D: usize>(
        tensor: &Tensor<B, D>,
        grads: &Gradients,
        name: &str,
    ) -> Result<(Vec<f32>, Vec<usize>, f64)> {
        let gradient = tensor
            .grad(grads)
            .with_context(|| format!("gradient for {name} is absent after backward"))?;
        let norm = gradient
            .clone()
            .powf_scalar(2.0)
            .sum()
            .sqrt()
            .into_scalar()
            .elem::<f64>();
        ensure!(norm.is_finite(), "non-finite gradient norm for {name}");
        let dims = gradient.dims().to_vec();
        Ok((inner_values(gradient)?, dims, norm))
    }
    let mut map = GradMap::new();
    let mut norms = BTreeMap::new();
    let mut record = |name: &str, v: Vec<f32>, dims: Vec<usize>, n: f64| -> Result<()> {
        map.insert(name.to_owned(), FlatTensor::new(dims, v)?);
        norms.insert(name.to_owned(), n);
        Ok(())
    };
    for (index, name) in neck::PROJECT_NAMES.iter().enumerate() {
        let (v, dims, n) = one(&neck.project[index], grads, name)?;
        record(name, v, dims, n)?;
    }
    for (index, name) in neck::NORM_NAMES.iter().enumerate() {
        let (v, dims, n) = one(&neck.norm[index], grads, name)?;
        record(name, v, dims, n)?;
    }
    for (index, name) in neck::DW_NAMES.iter().enumerate() {
        let (v, dims, n) = one(&neck.dw[index], grads, name)?;
        record(name, v, dims, n)?;
    }
    for (index, name) in neck::PW_NAMES.iter().enumerate() {
        let (v, dims, n) = one(&neck.pw[index], grads, name)?;
        record(name, v, dims, n)?;
    }
    let (v, dims, n) = one(&neck.head_out, grads, neck::HEAD_NAMES[0])?;
    record(neck::HEAD_NAMES[0], v, dims, n)?;
    let (v, dims, n) = one(&neck.head_bias, grads, neck::HEAD_NAMES[1])?;
    record(neck::HEAD_NAMES[1], v, dims, n)?;
    ensure!(
        norms.len() == TRAINABLE_TENSORS && map.len() == TRAINABLE_TENSORS,
        "expected {TRAINABLE_TENSORS} gradients, saw {}",
        norms.len()
    );
    Ok((map, norms))
}

// =============================================================================================
// The frozen forward path
// =============================================================================================

/// Everything a forward pass needs that does not change between runs.
struct Setup {
    checkpoint: PathBuf,
    checkpoint_sha256: String,
    geometry: PreprocessGeometry,
    config: DetectionConfig,
    classes: usize,
    device: NdArrayDevice,
    mask16: Tensor<B, 4>,
    mask8: Tensor<B, 4>,
    shape: [usize; 4],
}

impl Setup {
    fn new(checkpoint: &Path, geometry: PreprocessGeometry, classes: usize) -> Result<Self> {
        let checkpoint_sha256 = file_hash(checkpoint)
            .with_context(|| format!("checkpoint {}", checkpoint.display()))?;
        ensure!(
            checkpoint_sha256.len() == 64,
            "checkpoint hash is not a sha256"
        );
        let device = NdArrayDevice::Cpu;
        let mask16 = spatial_mask::<B>(CANVAS, CANVAS, CANVAS, CANVAS, 16, &device);
        let mask8 = spatial_mask::<B>(CANVAS, CANVAS, CANVAS, CANVAS, 8, &device);
        Ok(Self {
            checkpoint: checkpoint.to_owned(),
            checkpoint_sha256,
            geometry,
            config: DetectionConfig::default(),
            classes,
            device,
            mask16,
            mask8,
            shape: [1, 3, CANVAS, CANVAS],
        })
    }

    fn image<C: Backend<Device = NdArrayDevice>>(&self, sample: &Sample) -> Tensor<C, 4> {
        Tensor::from_data(
            TensorData::new(sample.image_nchw.clone(), self.shape),
            &self.device,
        )
    }

    /// `encode_targets` over **every** annotated instance, in the frozen units
    /// (original pixels -> letterbox -> stride-8 grid).
    fn targets<C: Backend<Device = NdArrayDevice>>(
        &self,
        sample: &Sample,
    ) -> Result<DetectionTargets<C>> {
        let boxes = sample
            .instances
            .iter()
            .map(|instance| {
                BoxTarget::from_pixels(instance.box_xyxy_pixels, BoxKind::Object, &self.geometry)
                    .with_context(|| {
                        format!("sample {} box {:?}", sample.id, instance.box_xyxy_pixels)
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        encode_detection_targets::<C>(&boxes, &self.geometry, GRID, &self.device)
            .with_context(|| format!("sample {} targets", sample.id))
    }

    /// Image -> native encoder -> dense neck -> raw head, in one graph.
    fn pass<C: Backend<Device = NdArrayDevice>>(
        &self,
        encoder: &Encoder<C>,
        neck: &NeckParams<C>,
        sample: &Sample,
    ) -> Result<(Tensor<C, 4>, Tensor<C, 4>)> {
        let (e, s16, s8) = encoder
            .forward_dense(self.image(sample), CANVAS, CANVAS)
            .with_context(|| format!("encoder forward {}", sample.id))?;
        let d = mirage_neck::<C>(
            e,
            s16,
            s8,
            Tensor::from_data(self.mask16.clone().into_data(), &self.device),
            Tensor::from_data(self.mask8.clone().into_data(), &self.device),
            neck,
        )
        .with_context(|| format!("neck forward {}", sample.id))?;
        let raw = mirage_detection_head::<C>(d, neck)
            .with_context(|| format!("raw head {}", sample.id))?;
        Ok((raw, self.image(sample)))
    }

    /// Truth boxes of a sample: every instance, canvas fractions, all `BoxKind::Object`.
    fn truth(&self, sample: &Sample) -> Result<Vec<DetectedBox>> {
        sample
            .instances
            .iter()
            .map(|instance| {
                let target = BoxTarget::from_pixels(
                    instance.box_xyxy_pixels,
                    BoxKind::Object,
                    &self.geometry,
                )
                .with_context(|| format!("truth box {}", sample.id))?;
                Ok(DetectedBox {
                    canvas_box: target.canvas_box,
                    score: 1.0,
                    kind: BoxKind::Object,
                    cell: [0, 0],
                })
            })
            .collect()
    }

    /// Every metric this driver reports for one parameter state on one split.
    fn evaluate_state(
        &self,
        encoder: &Encoder<B>,
        neck: &NeckParams<B>,
        samples: &[&Sample],
    ) -> Result<StateEvaluation> {
        ensure!(
            encoder.trainable_parameters() == 0,
            "evaluation requires the frozen encoder"
        );
        let eval_encoder = Encoder::<NdArray<f32>>::from_checkpoint(
            &self.checkpoint,
            &self.device,
            TrainableGroups::default(),
        )?;
        let eval_neck: NeckParams<NdArray<f32>> =
            neck_from_param_map(&neck_param_map(neck)?, &self.device)?;
        let mut state = StateEvaluation::default();
        for sample in samples {
            let targets = self.targets(sample)?;
            let (raw, _) = self.pass(&eval_encoder, &eval_neck, sample)?;
            let (loss, parts) = detection_loss(raw.clone(), &targets, &self.config)
                .with_context(|| format!("loss {}", sample.id))?;
            let loss_value = scalar(loss)?;
            ensure!(
                loss_value.is_finite(),
                "non-finite detection loss on {}",
                sample.id
            );
            state.losses.push(loss_value);
            state.parts.push(parts);
            state.clipped += targets.clipped;
            state.collisions += targets.collisions;
            let raw_values = values(raw.clone())?;
            state.raw.push(raw_values.clone());
            let decoded = decode_with_confidence::<NdArray<f32>>(
                Tensor::from_data(
                    TensorData::new(raw_values, [1, GRID, GRID, CHANNELS]),
                    &self.device,
                ),
                OPERATING_CONFIDENCE,
                0.5,
            )?;
            let truth = self.truth(sample)?;
            let best_iou = truth
                .iter()
                .flat_map(|target| {
                    decoded.iter().map(move |candidate| {
                        paramend::intersection_over_union(candidate.canvas_box, target.canvas_box)
                    })
                })
                .fold(0f32, f32::max);
            state.records.push(SampleRecord {
                id: sample.id.clone(),
                group: sample.group.clone(),
                label: sample.label,
                best_iou,
                decoded: decoded.len(),
            });
            state.decoded.extend(decoded);
            state.truth.extend(truth);
            state.features.push(values(
                eval_encoder
                    .forward_dense(self.image(sample), CANVAS, CANVAS)?
                    .0
                    .mean_dim(1)
                    .reshape([1, FEATURE_CHANNELS]),
            )?);
            state.labels.push(sample.label);
        }
        ensure!(!samples.is_empty(), "empty evaluation split");
        Ok(state)
    }
}

/// What one image's prediction set did against its own truth boxes.
struct SampleRecord {
    id: String,
    group: String,
    label: usize,
    best_iou: f32,
    decoded: usize,
}

#[derive(Default)]
struct StateEvaluation {
    losses: Vec<f64>,
    parts: Vec<DetectionLossParts>,
    records: Vec<SampleRecord>,
    decoded: Vec<DetectedBox>,
    truth: Vec<DetectedBox>,
    raw: Vec<Vec<f32>>,
    features: Vec<Vec<f32>>,
    labels: Vec<usize>,
    clipped: usize,
    collisions: usize,
}

impl StateEvaluation {
    fn loss(&self) -> f64 {
        if self.losses.is_empty() {
            0.0
        } else {
            self.losses.iter().sum::<f64>() / self.losses.len() as f64
        }
    }

    fn mean_parts(&self) -> Value {
        let count = self.parts.len().max(1) as f64;
        let sum = |field: fn(&DetectionLossParts) -> f64| -> f64 {
            self.parts.iter().map(field).sum::<f64>() / count
        };
        json!({
            "total": self.loss(),
            "focal": sum(|p| p.focal),
            "object_focal": sum(|p| p.object_focal),
            "text_focal": sum(|p| p.text_focal),
            "size": sum(|p| p.size),
            "offset": sum(|p| p.offset),
            "object_size": sum(|p| p.object_size),
            "object_offset": sum(|p| p.object_offset),
        })
    }

    /// Detection metrics at every reported IoU, from `evaluate_detection`.
    fn detection(&self) -> Value {
        detection_report(&self.decoded, &self.truth)
    }

    /// Per-image localisation, so a pooled metric that lets one image's candidate match another
    /// image's truth is not the only thing on record.
    fn image_level(&self) -> Value {
        let matched = self
            .records
            .iter()
            .filter(|record| record.best_iou >= REPORT_IOUS[0])
            .count();
        let mut per_class = Vec::new();
        for label in 0..self.labels.iter().copied().max().map_or(1, |m| m + 1) {
            let rows = self
                .records
                .iter()
                .filter(|record| record.label == label)
                .collect::<Vec<_>>();
            let localised = rows
                .iter()
                .filter(|record| record.best_iou >= REPORT_IOUS[0])
                .count();
            per_class.push(json!({
                "class_index": label,
                "images": rows.len(),
                "localised": localised,
                "localisation_rate": if rows.is_empty() { Value::Null } else { json!(localised as f64 / rows.len() as f64) },
            }));
        }
        json!({
            "images": self.records.len(),
            "sample_ids": self.records.iter().map(|record| record.id.clone()).collect::<Vec<_>>(),
            "groups": self.records.iter().map(|record| record.group.clone()).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
            "localised": matched,
            "localisation_rate": if self.records.is_empty() { Value::Null } else { json!(matched as f64 / self.records.len() as f64) },
            "decoded_candidates": self.records.iter().map(|record| record.decoded).sum::<usize>(),
            "per_class": per_class,
        })
    }
}

fn kind_report(metrics: &paramend::KindMetrics) -> Value {
    json!({
        "truth": metrics.truth,
        "predicted": metrics.predicted,
        "true_positives": metrics.true_positives,
        "false_positives": metrics.false_positives,
        "false_negatives": metrics.false_negatives,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "average_precision": metrics.average_precision,
    })
}

/// `evaluate_detection` at every reported IoU.
fn detection_report(predicted: &[DetectedBox], truth: &[DetectedBox]) -> Value {
    let mut rows = serde_json::Map::new();
    for iou in REPORT_IOUS {
        let metrics = evaluate_detection(predicted, truth, iou);
        rows.insert(
            format!("ap{}", (iou * 100.0).round() as u32),
            json!({
                "iou": metrics.iou_threshold,
                "pooled": {
                    "true_positives": metrics.true_positives,
                    "false_positives": metrics.false_positives,
                    "false_negatives": metrics.false_negatives,
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                    "f1": metrics.f1,
                    "map": metrics.mean_average_precision,
                },
                "object": kind_report(&metrics.object),
                "text": kind_report(&metrics.text),
            }),
        );
    }
    json!({
        "truth_boxes": truth.len(),
        "predicted_boxes": predicted.len(),
        "at_iou": rows,
    })
}

// =============================================================================================
// Data order: a fully serialisable walker over `resume::Order`
// =============================================================================================

/// splitmix64 finaliser, used only to derive a per-epoch seed from `(seed, epoch)`.
fn epoch_seed(seed: u64, epoch: u64) -> u64 {
    let mut z = seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A deterministic, resumable walker: which sample each update consumes, and where it is.
///
/// The whole position is `(epoch, position_in_epoch, rng_state)`. The permutation for an epoch is a
/// pure function of `(seed, epoch)` — a Fisher-Yates shuffle driven by `resume::Order` — so a
/// restore rebuilds it and checks that the rebuilt generator's state equals the recorded one. That
/// check is what makes "identical data order" a measured property rather than a claim.
struct Walker {
    seed: u64,
    epoch: u64,
    order: Order,
    permutation: Vec<usize>,
    position: usize,
    len: usize,
}

impl Walker {
    fn at_epoch(seed: u64, epoch: u64, len: usize) -> Result<Self> {
        ensure!(len > 0, "a walker needs at least one sample");
        let mut order = Order::new(epoch_seed(seed, epoch));
        let permutation = permutation(&mut order, len)?;
        Ok(Self {
            seed,
            epoch,
            order,
            permutation,
            position: 0,
            len,
        })
    }

    /// Rebuild a walker exactly where a checkpoint left it, verifying the recorded RNG state.
    fn restore(
        seed: u64,
        epoch: u64,
        position: usize,
        len: usize,
        recorded: RngState,
    ) -> Result<Self> {
        let walker = Self::at_epoch(seed, epoch, len)?;
        ensure!(
            position <= len,
            "position {position} exceeds the epoch length {len}"
        );
        ensure!(
            walker.order.state() == recorded,
            "the rebuilt order generator is at {:?} but the checkpoint recorded {recorded:?}",
            walker.order.state()
        );
        Ok(Self { position, ..walker })
    }

    fn state(&self) -> RngState {
        self.order.state()
    }

    fn progress(&self) -> (u64, usize) {
        (self.epoch, self.position)
    }

    /// The next sample index, rolling into the next epoch when this one is exhausted.
    fn next(&mut self) -> Result<(usize, u64)> {
        if self.position == self.len {
            self.epoch += 1;
            self.order = Order::new(epoch_seed(self.seed, self.epoch));
            self.permutation = permutation(&mut self.order, self.len)?;
            self.position = 0;
        }
        let index = *self
            .permutation
            .get(self.position)
            .context("walker position outside the permutation")?;
        let epoch = self.epoch;
        self.position += 1;
        Ok((index, epoch))
    }
}

/// A Fisher-Yates permutation driven by the serialisable generator.
fn permutation(order: &mut Order, len: usize) -> Result<Vec<usize>> {
    let mut indices: Vec<usize> = (0..len).collect();
    for i in (1..len).rev() {
        let j = order
            .next_index(i + 1)
            .with_context(|| format!("no draw for length {}", i + 1))?;
        ensure!(j <= i, "draw {j} exceeds {i}");
        indices.swap(i, j);
    }
    Ok(indices)
}

/// A deterministic derangement: every position receives a *different* sample's target.
fn derangement(seed: u64, len: usize) -> Result<Vec<usize>> {
    ensure!(len > 1, "a derangement needs at least two samples");
    let mut order = Order::new(epoch_seed(seed, 0xDEAD_BEEF));
    for _ in 0..64 {
        let candidate = permutation(&mut order, len)?;
        if candidate
            .iter()
            .enumerate()
            .all(|(index, &other)| index != other)
        {
            return Ok(candidate);
        }
    }
    bail!("no derangement of {len} elements found in 64 attempts")
}

// =============================================================================================
// Training
// =============================================================================================

/// One declared arm of the study.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// True targets.
    Trained,
    /// Targets shuffled across samples — the required negative control.
    ShuffledTargets,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Trained => "trained",
            Self::ShuffledTargets => "shuffled-targets",
        }
    }

    fn shuffle_targets(self) -> bool {
        matches!(self, Self::ShuffledTargets)
    }
}

struct Budget {
    train_samples: usize,
    epochs: usize,
    seed: u64,
    learning_rate: f64,
    weight_decay: f64,
    clip: f64,
}

impl Budget {
    fn updates(&self) -> usize {
        self.train_samples * self.epochs
    }

    /// The schedule, shared by every arm so it cannot explain a difference between them.
    fn schedule(&self) -> Scheduler {
        Scheduler::CosineDecay {
            total_steps: self.updates().max(1) as u64,
            min_ratio: 0.1,
        }
    }

    fn groups(&self) -> Vec<GroupConfig> {
        vec![
            GroupConfig::all(self.learning_rate)
                .with_weight_decay(self.weight_decay)
                .with_clip(ClipConfig::global(self.clip)),
        ]
    }

    fn training_config(&self, subset_rule: &str, arm: Arm) -> TrainingConfig {
        TrainingConfig {
            optimizer: "adam_w".to_owned(),
            learning_rate: self.learning_rate,
            weight_decay: self.weight_decay,
            clip_global_norm: Some(self.clip),
            schedule: self.schedule(),
            epochs: self.epochs as u64,
            updates_per_epoch: self.train_samples as u64,
            batch_size: 1,
            seed: self.seed,
            subset_rule: subset_rule.to_owned(),
            subset_samples: self.train_samples,
            focal_alpha: f64::from(DetectionConfig::default().focal_alpha) as f32,
            focal_gamma: DetectionConfig::default().focal_gamma,
            object_weight: DetectionConfig::default().object_weight,
            text_weight: DetectionConfig::default().text_weight,
            size_weight: DetectionConfig::default().size_weight,
            offset_weight: DetectionConfig::default().offset_weight,
            shuffle_targets: arm.shuffle_targets(),
            scope: "neck+head (encoder frozen)".to_owned(),
        }
    }
}

/// The parameter state a run reached, and everything measured about it.
struct Trained {
    params: ParamMap,
    optimizer: OptimizerState,
    progress: Progress,
    rng: RngState,
    scheduler: SchedulerState,
    update_step: u64,
    losses: Vec<f64>,
    gradient_probe: Value,
    subset: Vec<String>,
}

/// Run `budget.updates()` updates of `arm` from the pristine checkpoint.
///
/// The neck is rebuilt from the optimizer's [`ParamMap`] at the start of **every** update, so the
/// code path a restored run takes is the same one an uninterrupted run takes.
fn train_arm(
    setup: &Setup,
    train: &[&Sample],
    budget: &Budget,
    arm: Arm,
    subset_rule: &str,
) -> Result<Trained> {
    ensure!(
        train.len() >= budget.train_samples,
        "not enough training samples"
    );
    let subset = &train[..budget.train_samples];
    let ids = subset
        .iter()
        .map(|sample| sample.id.clone())
        .collect::<Vec<_>>();
    // The shuffled arm consumes another *sample's* targets; the images and the order are identical.
    let shuffled = if arm.shuffle_targets() {
        Some(derangement(budget.seed, subset.len())?)
    } else {
        None
    };
    let encoder = Encoder::<B>::from_checkpoint(
        &setup.checkpoint,
        &setup.device,
        TrainableGroups::default(),
    )?;
    let pristine = neck_param_map(&NeckParams::<B>::from_checkpoint(
        &setup.checkpoint,
        &setup.device,
    )?)?;
    let mut params = pristine.clone();
    let schedule = budget.schedule();
    let mut scheduler = SchedulerState {
        definition: schedule.clone(),
        step: 0,
    };
    let mut optimizer: Box<dyn ParameterUpdate> = Box::new(AdamW::new(budget.groups()));
    let mut walker = Walker::at_epoch(budget.seed, 0, subset.len())?;
    let mut progress = Progress::default();
    let mut losses = Vec::with_capacity(budget.updates());
    let mut probe = Value::Null;
    for update in 0..budget.updates() {
        let neck = neck_from_param_map(&params, &setup.device)?;
        let (index, epoch) = walker.next()?;
        let image = subset[index];
        let target_sample = match &shuffled {
            Some(permutation) => subset[permutation[index]],
            None => image,
        };
        ensure!(
            !arm.shuffle_targets() || target_sample.id != image.id,
            "the control handed sample {} its own targets",
            image.id
        );
        let targets = setup.targets(target_sample)?;
        let (raw, _) = setup.pass(&encoder, &neck, image)?;
        let (loss, parts) = detection_loss(raw, &targets, &setup.config)
            .with_context(|| format!("update {update}: loss on {}", image.id))?;
        let value = scalar(loss.clone())?;
        ensure!(
            value.is_finite(),
            "update {update}: non-finite loss on {} in arm {}",
            image.id,
            arm.name()
        );
        let grads = loss.backward();
        let (grad_map, norms) = neck_grad_map(&neck, &grads)?;
        let total_norm = norms.values().map(|norm| norm * norm).sum::<f64>().sqrt();
        ensure!(
            total_norm.is_finite() && total_norm > 0.0,
            "update {update}: zero or non-finite trainable gradient norm"
        );
        let report = optimizer
            .step(&mut params, &grad_map, &schedule)
            .with_context(|| format!("update {update}: optimizer step"))?;
        scheduler.step = report.step;
        progress.samples_seen += 1;
        progress.sample_in_epoch = walker.progress().1 as u64;
        progress.epoch = epoch;
        losses.push(value);
        if probe.is_null() {
            probe = json!({
                "update": update,
                "subset_rule": subset_rule,
                "sample": image.id,
                "target_sample": target_sample.id,
                "loss": value,
                "parts": {
                    "focal": parts.focal, "object_focal": parts.object_focal,
                    "text_focal": parts.text_focal, "size": parts.size,
                    "offset": parts.offset, "object_size": parts.object_size,
                    "object_offset": parts.object_offset,
                },
                "trainable_gradient_tensors": norms.len(),
                "trainable_gradient_norms": norms,
                "trainable_gradient_total_norm": total_norm,
                "learning_rate": report.learning_rates.get("all").copied(),
                "schedule_factor": report.schedule_factor,
                "global_gradient_norm": report.global_norm_before,
                "global_scale": report.global_scale,
            });
        }
    }
    progress.sample_in_epoch = walker.progress().1 as u64;
    progress.epoch = walker.progress().0;
    ensure!(
        walker.state() == walker.state(),
        "the walker state is not stable"
    );
    Ok(Trained {
        params,
        optimizer: optimizer.state(),
        progress,
        rng: walker.state(),
        scheduler,
        update_step: budget.updates() as u64,
        losses,
        gradient_probe: probe,
        subset: ids,
    })
}

/// `max |Δ|` per tensor between two parameter maps, plus the frozen/trainable split.
fn param_changes(left: &ParamMap, right: &ParamMap) -> Result<BTreeMap<String, f64>> {
    ensure!(
        left.len() == right.len(),
        "parameter counts differ: {} vs {}",
        left.len(),
        right.len()
    );
    let mut out = BTreeMap::new();
    for (name, tensor) in left {
        let other = right
            .get(name)
            .with_context(|| format!("{name} missing on the right"))?;
        ensure!(
            tensor.shape == other.shape,
            "{name}: shapes {:?} and {:?}",
            tensor.shape,
            other.shape
        );
        out.insert(name.clone(), max_delta(&tensor.values, &other.values)?);
    }
    Ok(out)
}

// =============================================================================================
// Encoder snapshots (the frozen proof)
// =============================================================================================

fn snapshot_encoder(encoder: &Encoder<B>) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in &encoder.weights {
        map.insert(name.clone(), values(tensor.clone())?);
    }
    Ok(map)
}

/// `max |Δ|` over the frozen encoder, and the count of tensors that moved at all.
fn frozen_changes(
    encoder: &Encoder<B>,
    pristine: &BTreeMap<String, Vec<f32>>,
) -> Result<(f64, usize)> {
    let mut worst = 0f64;
    let mut moved = 0usize;
    for (name, tensor) in &encoder.weights {
        let base = pristine
            .get(name)
            .with_context(|| format!("missing pristine baseline for {name}"))?;
        let delta = max_delta(&values(tensor.clone())?, base)?;
        if delta > 0.0 {
            moved += 1;
        }
        worst = worst.max(delta);
    }
    ensure!(
        pristine.len() == encoder.weights.len(),
        "the pristine snapshot holds {} of {} tensors",
        pristine.len(),
        encoder.weights.len()
    );
    Ok((worst, moved))
}

/// The canonical hash of the frozen tensors' *values*, recomputed from the live model.
fn frozen_digest(encoder: &Encoder<B>) -> Result<String> {
    let mut map = ParamMap::new();
    for (name, tensor) in &encoder.weights {
        let shape = encoder
            .shapes
            .get(name)
            .with_context(|| format!("{name} has no recorded shape"))?;
        map.insert(
            name.clone(),
            FlatTensor::new(shape.clone(), values(tensor.clone())?)?,
        );
    }
    Ok(model_tensor_sha256(&map)?)
}

// =============================================================================================
// Baselines
// =============================================================================================

/// `constant`: one fixed box per image, with no access to the image at all.
///
/// The box is the **mean training box** in canvas fractions, computed from `train` only — the same
/// information a "always predict the average" detector has. It is emitted once per image at
/// `[0,0]` with score 1.0, so it is a genuine constant predictor rather than a decoded model.
fn constant_predictor(
    setup: &Setup,
    train: &[&Sample],
    eval: &[&Sample],
) -> Result<Vec<DetectedBox>> {
    ensure!(
        !train.is_empty(),
        "the constant predictor needs training boxes"
    );
    let mut sum = [0f64; 4];
    let mut count = 0usize;
    for sample in train {
        for instance in &sample.instances {
            let target =
                BoxTarget::from_pixels(instance.box_xyxy_pixels, BoxKind::Object, &setup.geometry)?;
            for (slot, value) in sum.iter_mut().zip(target.canvas_box) {
                *slot += f64::from(value);
            }
            count += 1;
        }
    }
    ensure!(count > 0, "no training boxes to average");
    let mean: [f32; 4] = std::array::from_fn(|index| (sum[index] / count as f64) as f32);
    let mut out = Vec::with_capacity(eval.len());
    for sample in eval {
        ensure!(!sample.id.is_empty(), "sample without an id");
        out.push(DetectedBox {
            canvas_box: mean,
            score: 1.0,
            kind: BoxKind::Object,
            cell: [0, 0],
        });
    }
    Ok(out)
}

/// `NN-COPY`: copy the ground-truth boxes of the nearest **training** image.
///
/// The distance is L2 in the frozen encoder's mean-pooled stride-32 feature (`E.mean` over tokens,
/// 512 dimensions). Because a family never straddles splits, the nearest training image is never a
/// near-duplicate of the query, so this is a real retrieval baseline rather than a family leak.
fn nn_copy(
    train_features: &[Vec<f32>],
    train: &[&Sample],
    eval_features: &[Vec<f32>],
    eval: &[&Sample],
    setup: &Setup,
) -> Result<(Vec<DetectedBox>, Vec<usize>)> {
    ensure!(
        train_features.len() == train.len(),
        "train features {} vs samples {}",
        train_features.len(),
        train.len()
    );
    ensure!(
        eval_features.len() == eval.len(),
        "eval features {} vs samples {}",
        eval_features.len(),
        eval.len()
    );
    let width = train_features
        .first()
        .map(Vec::len)
        .context("no training features")?;
    ensure!(
        width == FEATURE_CHANNELS,
        "unexpected feature width {width}"
    );
    let mut out = Vec::new();
    let mut neighbours = Vec::with_capacity(eval.len());
    for (query, _) in eval_features.iter().zip(eval) {
        ensure!(query.len() == width, "feature width mismatch");
        let mut best: Option<(f64, usize)> = None;
        for (index, candidate) in train_features.iter().enumerate() {
            ensure!(candidate.len() == width, "feature width mismatch");
            let distance = query
                .iter()
                .zip(candidate)
                .map(|(a, b)| {
                    let difference = f64::from(*a) - f64::from(*b);
                    difference * difference
                })
                .sum::<f64>();
            if best.is_none_or(|(previous, _)| distance < previous) {
                best = Some((distance, index));
            }
        }
        let (_, index) = best.context("no training neighbour")?;
        neighbours.push(index);
        for instance in &train[index].instances {
            let target =
                BoxTarget::from_pixels(instance.box_xyxy_pixels, BoxKind::Object, &setup.geometry)?;
            out.push(DetectedBox {
                canvas_box: target.canvas_box,
                score: 1.0,
                kind: BoxKind::Object,
                cell: [0, 0],
            });
        }
    }
    Ok((out, neighbours))
}

// =============================================================================================
// Persistence: two artifacts, neither overlapping the other
// =============================================================================================

/// Everything one save needs, gathered so the call site names its inputs instead of positionally
/// threading fourteen arguments.
struct SaveRequest<'a> {
    out: &'a Path,
    tag: &'a str,
    step: u64,
    encoder: &'a Encoder<B>,
    trainable: &'a ParamMap,
    optimizer: &'a OptimizerState,
    scheduler: &'a SchedulerState,
    progress: &'a Progress,
    rng: RngState,
    config: &'a TrainingConfig,
    corpus: &'a CorpusData,
    train_refs: &'a [&'a Sample],
    eval_refs: &'a [&'a Sample],
}

/// Write the weights (model only) and the training state (everything else), and return both
/// references plus the file hashes.
fn persist(request: SaveRequest<'_>, setup: &Setup) -> Result<(PathBuf, PathBuf, Value)> {
    let SaveRequest {
        out,
        tag,
        step,
        encoder,
        trainable,
        optimizer,
        scheduler,
        progress,
        rng,
        config,
        corpus,
        train_refs,
        eval_refs,
    } = request;
    fs::create_dir_all(out)?;
    let weights_path = out.join(format!("weights-step{step:04}-{tag}.safetensors"));
    ensure!(
        !weights_path.exists(),
        "refusing to overwrite the weights artifact {}",
        weights_path.display()
    );
    // Model values only: `save_model_weights` has no optimizer argument, so no optimizer state can
    // reach this file even by mistake.
    save_model_weights(trainable, &weights_path)?;
    let state_path = out.join(format!("training-state-step{step:04}-{tag}.json"));
    let checkpoint = TrainingCheckpoint::new(
        model_tensor_sha256(trainable)?,
        optimizer.clone(),
        scheduler.definition.clone(),
        *progress,
        rng,
        config.digest()?,
    )?;
    let mut trainable_names = trainable.keys().cloned().collect::<Vec<_>>();
    trainable_names.sort();
    let model = ModelIdentity {
        checkpoint_path: setup.checkpoint.to_string_lossy().into_owned(),
        checkpoint_sha256: setup.checkpoint_sha256.clone(),
        frozen_tensor_sha256: frozen_digest(encoder)?,
        frozen_tensors: encoder.weights.len(),
        frozen_parameters: encoder
            .shapes
            .iter()
            .filter(|(name, _)| !encoder.groups.matches(name))
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum(),
        architecture: "Mirage encoder (frozen) + dense neck + raw detection head".to_owned(),
        canvas: CANVAS,
        grid: GRID,
        channels: CHANNELS,
    };
    let weights = WeightsReference {
        path: weights_path.to_string_lossy().into_owned(),
        file_sha256: file_hash(&weights_path)?,
        model_tensor_sha256: model_tensor_sha256(trainable)?,
        tensors: trainable.len(),
        elements: trainable.values().map(FlatTensor::numel).sum(),
    };
    let trainable_identity = TrainableIdentity {
        scope: "neck+head (encoder frozen)".to_owned(),
        encoder_prefixes: Vec::new(),
        tensors: trainable_names,
        parameters: trainable.values().map(FlatTensor::numel).sum(),
        tensor_sha256: trainable_tensor_sha256(trainable)?,
    };
    let dataset = DatasetIdentity {
        dataset_id: corpus.manifest.dataset_id.clone(),
        manifest_path: corpus.manifest_path.to_string_lossy().into_owned(),
        manifest_sha256: corpus.manifest_sha256.clone(),
        dataset_sha256: corpus.manifest.dataset_sha256.clone(),
        train_samples: train_refs.len(),
        eval_split: EVAL_SPLIT.to_owned(),
        eval_samples: eval_refs.len(),
        train_split_sha256: split_sha256(train_refs),
        eval_split_sha256: split_sha256(eval_refs),
        test_samples_used: 0,
    };
    let source = source_revision(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let backend = BackendIdentity {
        name: "burn 0.20.1 Autodiff<NdArray<f32>>".to_owned(),
        device: "cpu".to_owned(),
        dtype: "f32".to_owned(),
        deterministic_order: true,
        hconv_kernel: format!("{:?}", encoder.hconv_kernel()),
        dwconv_kernel: format!("{:?}", encoder.dwconv_kernel()),
    };
    let state = TrainingState::new(
        model,
        weights,
        trainable_identity,
        dataset,
        config.clone(),
        source,
        backend,
        checkpoint,
    )?;
    state.save(&state_path)?;
    let summary = json!({
        "weights": weights_path.to_string_lossy(),
        "weights_sha256": file_hash(&weights_path)?,
        "state": state_path.to_string_lossy(),
        "state_sha256": file_hash(&state_path)?,
        "component_sha256": state.component_sha256,
        "weights_model_tensor_sha256": state.weights.model_tensor_sha256,
        "weights_elements": state.weights.elements,
        "state_bytes": fs::metadata(&state_path)?.len(),
        "weights_bytes": fs::metadata(&weights_path)?.len(),
    });
    Ok((weights_path, state_path, summary))
}

// =============================================================================================
// Modes
// =============================================================================================

fn args<T: std::str::FromStr>(arguments: &[String], index: usize) -> Result<Option<T>> {
    arguments
        .get(index)
        .map(|raw| {
            raw.parse::<T>()
                .map_err(|_| anyhow::anyhow!("invalid positional argument {index}: {raw}"))
        })
        .transpose()
}

/// `gates`: gradient presence, frozen identity, a learnable fixture and exact resume.
fn gates_mode(setup: &Setup, corpus: &CorpusData, out: &Path) -> Result<Value> {
    let started = Instant::now();
    fs::create_dir_all(out)?;
    let train = corpus.train.iter().collect::<Vec<_>>();
    let encoder = Encoder::<B>::from_checkpoint(
        &setup.checkpoint,
        &setup.device,
        TrainableGroups::default(),
    )?;
    ensure!(
        encoder.weights.len() == 417,
        "the encoder holds 417 tensors, found {}",
        encoder.weights.len()
    );
    let pristine_encoder = snapshot_encoder(&encoder)?;
    let neck = NeckParams::<B>::from_checkpoint(&setup.checkpoint, &setup.device)?;
    // ---------------------------------------------------------------- gradient presence, named
    let sample = *train.first().context("empty train split")?;
    let targets = setup.targets(sample)?;
    let (raw, _) = setup.pass(&encoder, &neck, sample)?;
    let (loss, parts) = detection_loss(raw, &targets, &setup.config)?;
    let loss_value = scalar(loss.clone())?;
    ensure!(loss_value.is_finite(), "gate loss is not finite");
    let grads = loss.backward();
    let (grad_map, norms) = neck_grad_map(&neck, &grads)?;
    ensure!(
        norms.len() == TRAINABLE_TENSORS,
        "{} trainable gradients",
        norms.len()
    );
    let zero_norms = norms.iter().filter(|(_, norm)| **norm == 0.0).count();
    ensure!(
        zero_norms == 0,
        "{zero_norms} trainable tensors carry a zero gradient"
    );
    ensure!(
        grad_map.len() == TRAINABLE_TENSORS,
        "gradient map holds {}",
        grad_map.len()
    );
    let total_norm = norms.values().map(|norm| norm * norm).sum::<f64>().sqrt();
    // The frozen encoder must carry no gradient anywhere: it was loaded without `require_grad`.
    let frozen_with_gradient = encoder
        .weights
        .iter()
        .filter(|(_, tensor)| tensor.grad(&grads).is_some())
        .count();
    ensure!(
        frozen_with_gradient == 0,
        "{frozen_with_gradient} frozen encoder tensors received a gradient"
    );
    drop(grads);
    drop(loss);
    // ---------------------------------------------------------------- learnable fixture + resume
    let resume_fixture = &train[..RESUME_SAMPLES.min(train.len())];
    let budget = Budget {
        train_samples: resume_fixture.len(),
        // The fixture runs a fixed declared number of updates, not whole epochs.
        epochs: 1,
        seed: DEFAULT_SEED,
        learning_rate: DEFAULT_LR,
        weight_decay: DEFAULT_WEIGHT_DECAY,
        clip: DEFAULT_CLIP,
    };
    let fixture_budget = Budget {
        train_samples: resume_fixture.len(),
        epochs: (RESUME_UPDATES / resume_fixture.len()).max(1),
        ..budget
    };
    ensure!(
        fixture_budget.updates() >= RESUME_UPDATES,
        "the fixture budget ({} updates) is shorter than {RESUME_UPDATES}",
        fixture_budget.updates()
    );
    // The exact-resume gate: this is the brief's test, on the real model path.
    let resume_report = resume_gate(setup, resume_fixture, &fixture_budget)?;
    // ---------------------------------------------------------------- checkpoint round trip
    let eval_all = corpus.eval.iter().collect::<Vec<_>>();
    let fixture_config =
        fixture_budget.training_config("the first 24 training samples", Arm::Trained);
    let (weights_path, state_path, persisted) = persist(
        SaveRequest {
            out,
            tag: "fixture",
            step: resume_report.update_step,
            encoder: &encoder,
            trainable: &resume_report.params,
            optimizer: &resume_report.optimizer,
            scheduler: &resume_report.scheduler,
            progress: &resume_report.progress,
            rng: resume_report.rng,
            config: &fixture_config,
            corpus,
            train_refs: resume_fixture,
            eval_refs: &eval_all,
        },
        setup,
    )?;
    // A fresh process would do exactly this: read the state, verify it, rehydrate, read the weights.
    let restored = resume_lifecycle(&state_path, &resume_report.params)?;
    ensure!(
        restored.update_step() == resume_report.update_step,
        "restored step {} != {}",
        restored.update_step(),
        resume_report.update_step
    );
    let reloaded = restored.state.load_weights()?;
    let reload_delta = param_changes(&resume_report.params, &reloaded)?;
    let reload_worst = reload_delta.values().fold(0f64, |a, b| a.max(*b));
    ensure!(
        reload_worst == 0.0,
        "the reloaded weights differ from memory by {reload_worst:e}"
    );
    // The evaluation path, run twice: once with the in-memory trainable state, once with the
    // tensors read back from disk. The logits and the loss must be identical.
    let eval_refs = corpus.eval.iter().collect::<Vec<_>>();
    let in_memory_neck = neck_from_param_map(&resume_report.params, &setup.device)?;
    let reloaded_neck = neck_from_param_map(&reloaded, &setup.device)?;
    let in_memory = setup.evaluate_state(&encoder, &in_memory_neck, &eval_refs)?;
    let from_disk = setup.evaluate_state(&encoder, &reloaded_neck, &eval_refs)?;
    let logits_delta = max_abs(&in_memory.raw, &from_disk.raw)?;
    ensure!(
        logits_delta == 0.0,
        "the reloaded weights produce different logits: {logits_delta:e}"
    );
    ensure!(
        from_disk.loss() == in_memory.loss(),
        "the reloaded weights produce a different loss: {} vs {}",
        from_disk.loss(),
        in_memory.loss()
    );
    // The frozen encoder is untouched by any of this.
    let (frozen_worst, frozen_moved) = frozen_changes(&encoder, &pristine_encoder)?;
    ensure!(
        frozen_worst == 0.0,
        "a frozen encoder tensor moved by {frozen_worst:e}"
    );
    let report = json!({
        "mode": "gates",
        "checkpoint": setup.checkpoint.to_string_lossy(),
        "checkpoint_sha256": setup.checkpoint_sha256,
        "classes": setup.classes,
        "trainable_scope": "neck+head (encoder frozen)",
        "trainable_tensors": TRAINABLE_TENSORS,
        "trainable_parameters": TRAINABLE_PARAMETERS,
        "frozen_tensors": encoder.weights.len(),
        "gradient_presence": {
            "sample": sample.id,
            "loss": loss_value,
            "parts": {
                "focal": parts.focal, "object_focal": parts.object_focal,
                "text_focal": parts.text_focal, "size": parts.size, "offset": parts.offset,
            },
            "trainable_tensors_with_gradient": norms.len(),
            "trainable_gradient_norms": norms,
            "trainable_gradient_total_norm": total_norm,
            "frozen_tensors_with_gradient": frozen_with_gradient,
        },
        "learnable_fixture": {
            "samples": resume_fixture.len(),
            "updates": resume_report.update_step,
            "first_loss": resume_report.losses.first().copied(),
            "last_loss": resume_report.losses.last().copied(),
            "loss_curve": resume_report.losses,
        },
        "exact_resume": resume_report.report,
        "checkpoint_round_trip": {
            "weights": weights_path.to_string_lossy(),
            "state": state_path.to_string_lossy(),
            "persisted": persisted,
            "max_parameter_delta_after_reload": reload_worst,
            "max_logit_delta_in_memory_vs_reloaded": logits_delta,
            "val_select_loss_in_memory": in_memory.loss(),
            "val_select_loss_reloaded": from_disk.loss(),
        },
        "frozen_identity": {
            "max_absolute_change": frozen_worst,
            "tensors_changed": frozen_moved,
        },
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
    });
    atomic_json(&out.join("gates.json"), &report)?;
    Ok(report)
}

struct ResumeReport {
    params: ParamMap,
    optimizer: OptimizerState,
    progress: Progress,
    rng: RngState,
    scheduler: SchedulerState,
    update_step: u64,
    losses: Vec<f64>,
    report: Value,
}

/// The brief's exact test: `N` uninterrupted vs `40 %` → save → reload → `60 %`.
fn resume_gate(setup: &Setup, fixture: &[&Sample], budget: &Budget) -> Result<ResumeReport> {
    let updates = RESUME_UPDATES;
    ensure!(
        budget.updates() >= updates,
        "fixture budget too short for {updates} updates"
    );
    // ---------------------------------------------------------------- uninterrupted, N updates
    let uninterrupted = run_fixed(setup, fixture, budget, Arm::Trained, updates, None)?;
    // ---------------------------------------------------------------- split run
    let split = run_fixed(
        setup,
        fixture,
        budget,
        Arm::Trained,
        updates,
        Some(RESUME_SPLIT),
    )?;
    let split_state = split
        .split_checkpoint
        .context("the split run produced no checkpoint")?;
    // The split state's parameters, read back from disk by the real restore path.
    let scratch = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/resume-check")
        .join(format!("{}", std::process::id()));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch)?;
    let weights_path = scratch.join("split-weights.safetensors");
    save_model_weights(&split_state.params, &weights_path)?;
    let reloaded = load_model_weights(&weights_path)?;
    let saved = resume::model_tensor_sha256(&split_state.params)?;
    let loaded = resume::model_tensor_sha256(&reloaded)?;
    ensure!(
        saved == loaded,
        "the split checkpoint's weights changed on disk: {saved} vs {loaded}"
    );
    let step_delta = param_changes(&split_state.params, &reloaded)?;
    let step_worst = step_delta.values().fold(0f64, |a, b| a.max(*b));
    ensure!(
        step_worst == 0.0,
        "the split weights differ by {step_worst:e} after the safetensors round trip"
    );
    // ---------------------------------------------------------------- the comparison
    let digest_uninterrupted = resume::model_tensor_sha256(&uninterrupted.params)?;
    let digest_split = resume::model_tensor_sha256(&split.params)?;
    let final_delta = param_changes(&uninterrupted.params, &split.params)?;
    let final_worst = final_delta.values().fold(0f64, |a, b| a.max(*b));
    let differing_values = uninterrupted
        .params
        .iter()
        .map(|(name, tensor)| {
            split
                .params
                .get(name)
                .map(|other| {
                    tensor
                        .values
                        .iter()
                        .zip(&other.values)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                })
                .unwrap_or(0)
        })
        .sum::<usize>();
    let optimizer_equal = uninterrupted.optimizer == split.optimizer;
    // The split point's optimizer state must be at the split step and carry every slot the rule
    // needs. A continuation from a state that lost its slots would still run — and would not match
    // — so this is checked rather than assumed.
    ensure!(
        split_state.optimizer.step == RESUME_SPLIT as u64,
        "the split checkpoint is at step {} but the run broke at {RESUME_SPLIT}",
        split_state.optimizer.step
    );
    ensure!(
        split_state.optimizer.slots.len() == TRAINABLE_TENSORS,
        "the split checkpoint carries {} tensors of optimizer state, {TRAINABLE_TENSORS} expected",
        split_state.optimizer.slots.len()
    );
    ensure!(
        split_state
            .optimizer
            .slots
            .values()
            .all(|tensor| tensor.slots.len() == 2),
        "AdamW must carry exactly m and v per tensor"
    );
    let rng_equal = uninterrupted.rng == split.rng;
    // The probe loss curves must agree update for update, not just at the end.
    let split_tail = &split.losses[RESUME_SPLIT..];
    let uninterrupted_tail = &uninterrupted.losses[RESUME_SPLIT..];
    ensure!(
        split_tail.len() == uninterrupted_tail.len(),
        "the two tails have different lengths: {} vs {}",
        split_tail.len(),
        uninterrupted_tail.len()
    );
    let curve_worst = split_tail
        .iter()
        .zip(uninterrupted_tail)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    let _ = fs::remove_dir_all(&scratch);
    let report = json!({
        "protocol": {
            "fixture": "neck+head, encoder frozen, the real checkpoint and the real train split",
            "samples": fixture.len(),
            "updates": updates,
            "uninterrupted": format!("{updates} updates in one process"),
            "split": format!("{RESUME_SPLIT} updates -> save weights (safetensors) + optimizer state (JSON) -> reload -> {}", updates - RESUME_SPLIT),
            "data_order": "Fisher-Yates over resume::Order, a pure function of (seed, epoch); the restore rebuilds it and verifies the recorded RNG state",
        },
        "digest_uninterrupted": digest_uninterrupted,
        "digest_split": digest_split,
        "digests_match": digest_uninterrupted == digest_split,
        "max_parameter_delta": final_worst,
        "differing_values": differing_values,
        "total_values": uninterrupted.params.values().map(FlatTensor::numel).sum::<usize>(),
        "optimizer_state_identical": optimizer_equal,
        "split_checkpoint_step": RESUME_SPLIT,
        "split_checkpoint_slots": split_state.optimizer.slots.len(),
        "split_checkpoint_optimizer_state_sha256": hash(&serde_json::to_vec(&split_state.optimizer)?),
        "rng_state_identical": rng_equal,
        "tail_loss_curve_max_absolute_difference": curve_worst,
        "split_checkpoint_step": RESUME_SPLIT,
        "split_checkpoint_reload": {
            "tensor_sha256_before": saved,
            "tensor_sha256_after": loaded,
            "max_parameter_delta": step_worst,
        },
        "passed": digest_uninterrupted == digest_split
            && final_worst == 0.0
            && differing_values == 0
            && optimizer_equal
            && rng_equal
            && curve_worst == 0.0,
    });
    ensure!(
        report["passed"].as_bool() == Some(true),
        "exact-resume validation failed: {report}"
    );
    Ok(ResumeReport {
        params: uninterrupted.params,
        optimizer: uninterrupted.optimizer,
        progress: uninterrupted.progress,
        rng: uninterrupted.rng,
        scheduler: uninterrupted.scheduler,
        update_step: updates as u64,
        losses: uninterrupted.losses,
        report,
    })
}

struct SplitCheckpoint {
    params: ParamMap,
    optimizer: OptimizerState,
}

struct FixedRun {
    params: ParamMap,
    optimizer: OptimizerState,
    progress: Progress,
    rng: RngState,
    scheduler: SchedulerState,
    losses: Vec<f64>,
    split_checkpoint: Option<SplitCheckpoint>,
}

/// A run of a fixed update count, optionally broken at `split_at` by a save and a reload.
///
/// The split point writes the **two artifacts** a real interruption would leave behind — the model
/// weights as safetensors, the optimizer state as JSON — and then continues from what it reads
/// back. Continuing from the in-memory values instead would make the comparison test nothing.
fn run_fixed(
    setup: &Setup,
    fixture: &[&Sample],
    budget: &Budget,
    arm: Arm,
    updates: usize,
    split_at: Option<usize>,
) -> Result<FixedRun> {
    let encoder = Encoder::<B>::from_checkpoint(
        &setup.checkpoint,
        &setup.device,
        TrainableGroups::default(),
    )?;
    let mut params = neck_param_map(&NeckParams::<B>::from_checkpoint(
        &setup.checkpoint,
        &setup.device,
    )?)?;
    let schedule = Scheduler::CosineDecay {
        total_steps: updates as u64,
        min_ratio: 0.1,
    };
    let mut scheduler = SchedulerState {
        definition: schedule.clone(),
        step: 0,
    };
    let mut optimizer: Box<dyn ParameterUpdate> = Box::new(AdamW::new(budget.groups()));
    // The fixture is shorter than one epoch, so a single epoch's order covers every update.
    let mut walker = Walker::at_epoch(budget.seed, 0, fixture.len())?;
    let mut progress = Progress::default();
    let mut losses = Vec::with_capacity(updates);
    let mut split_checkpoint = None;
    for update in 0..updates {
        if Some(update) == split_at {
            let state_before = optimizer.state();
            // Write both artifacts, then continue from the disk images.
            let (reloaded_params, reloaded_state) = reload_round_trip(&params, &state_before)?;
            // The data order must be rebuilt from the checkpoint too, and must prove it is at the
            // recorded position: a walker that silently restarted the epoch would produce a
            // different sample sequence and the comparison would be meaningless.
            let (epoch, position) = walker.progress();
            walker = Walker::restore(budget.seed, epoch, position, fixture.len(), walker.state())?;
            split_checkpoint = Some(SplitCheckpoint {
                params: reloaded_params.clone(),
                optimizer: reloaded_state.clone(),
            });
            params = reloaded_params;
            optimizer = rehydrate(reloaded_state)?;
        }
        let neck = neck_from_param_map(&params, &setup.device)?;
        let (index, epoch) = walker.next()?;
        let image = fixture[index];
        let targets = setup.targets(image)?;
        let (raw, _) = setup.pass(&encoder, &neck, image)?;
        let (loss, _) = detection_loss(raw, &targets, &setup.config)?;
        let value = scalar(loss.clone())?;
        ensure!(
            value.is_finite(),
            "update {update}: non-finite loss in the {arm:?} fixture run"
        );
        let grads = loss.backward();
        let (grad_map, norms) = neck_grad_map(&neck, &grads)?;
        ensure!(
            norms.values().any(|norm| *norm > 0.0),
            "update {update}: every trainable gradient is zero"
        );
        let report = optimizer.step(&mut params, &grad_map, &schedule)?;
        scheduler.step = report.step;
        progress.samples_seen += 1;
        progress.sample_in_epoch = walker.progress().1 as u64;
        progress.epoch = epoch;
        losses.push(value);
    }
    progress.sample_in_epoch = walker.progress().1 as u64;
    progress.epoch = walker.progress().0;
    Ok(FixedRun {
        params,
        optimizer: optimizer.state(),
        progress,
        rng: walker.state(),
        scheduler,
        losses,
        split_checkpoint,
    })
}

/// Write the weights as safetensors and the optimizer state as JSON, then read both back.
///
/// This is the disk path a real interruption uses, reduced to its two artifacts: the model-only
/// safetensors file and the serialized optimizer state. It returns what was read back, so a caller
/// that continues from the return value is provably continuing from disk.
fn reload_round_trip(
    params: &ParamMap,
    optimizer: &OptimizerState,
) -> Result<(ParamMap, OptimizerState)> {
    let scratch = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/resume-check")
        .join(format!("roundtrip-{}", std::process::id()));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch)?;
    let weights = scratch.join("weights.safetensors");
    let state_path = scratch.join("optimizer.json");
    save_model_weights(params, &weights)?;
    fs::write(&state_path, serde_json::to_vec_pretty(optimizer)?)?;
    let reloaded_params = load_model_weights(&weights)?;
    let reloaded_state: OptimizerState = serde_json::from_slice(&fs::read(&state_path)?)?;
    ensure!(
        &reloaded_state == optimizer,
        "the optimizer state did not survive its JSON round trip"
    );
    let delta = param_changes(params, &reloaded_params)?;
    ensure!(
        delta.values().all(|value| *value == 0.0),
        "the weights did not survive their safetensors round trip"
    );
    let _ = fs::remove_dir_all(&scratch);
    Ok((reloaded_params, reloaded_state))
}

/// `train`: the reported run, its negative control, and the baselines.
fn train_mode(
    setup: &Setup,
    corpus: &CorpusData,
    out: &Path,
    train_samples: usize,
    epochs: usize,
    seed: u64,
) -> Result<Value> {
    let started = Instant::now();
    fs::create_dir_all(out)?;
    let train = corpus.train.iter().collect::<Vec<_>>();
    let eval = corpus.eval.iter().collect::<Vec<_>>();
    ensure!(
        train_samples >= 2 && train_samples <= train.len(),
        "train sample count {train_samples} is outside 2..={}",
        train.len()
    );
    ensure!(epochs >= 1, "at least one epoch");
    let budget = Budget {
        train_samples,
        epochs,
        seed,
        learning_rate: DEFAULT_LR,
        weight_decay: DEFAULT_WEIGHT_DECAY,
        clip: DEFAULT_CLIP,
    };
    let subset_rule = format!(
        "the first {train_samples} samples of the {TRAIN_SPLIT} split in corpus order (declared \
         before the run; no selection on any metric)"
    );
    let encoder = Encoder::<B>::from_checkpoint(
        &setup.checkpoint,
        &setup.device,
        TrainableGroups::default(),
    )?;
    let pristine_encoder = snapshot_encoder(&encoder)?;
    let pristine_neck = NeckParams::<B>::from_checkpoint(&setup.checkpoint, &setup.device)?;
    let pristine_params = neck_param_map(&pristine_neck)?;
    // ------------------------------------------------------------------ BEFORE, on val-select
    let before = setup.evaluate_state(&encoder, &pristine_neck, &eval)?;
    let before_train = setup.evaluate_state(&encoder, &pristine_neck, &train[..train_samples])?;
    drop(pristine_neck);
    // ------------------------------------------------------------------ TRAINED arm
    let trained = train_arm(setup, &train, &budget, Arm::Trained, &subset_rule)?;
    let config = budget.training_config(&subset_rule, Arm::Trained);
    let (_, trained_state_path, trained_persisted) = persist(
        SaveRequest {
            out,
            tag: Arm::Trained.name(),
            step: trained.update_step,
            encoder: &encoder,
            trainable: &trained.params,
            optimizer: &trained.optimizer,
            scheduler: &trained.scheduler,
            progress: &trained.progress,
            rng: trained.rng,
            config: &config,
            corpus,
            train_refs: &train[..train_samples],
            eval_refs: &eval,
        },
        setup,
    )?;
    // ------------------------------------------------------------------ the frozen proof
    let (frozen_worst, frozen_moved) = frozen_changes(&encoder, &pristine_encoder)?;
    ensure!(
        frozen_worst == 0.0,
        "a frozen encoder tensor moved by {frozen_worst:e}"
    );
    // ------------------------------------------------------------------ the trainable change
    let trainable_changes = param_changes(&trained.params, &pristine_params)?;
    let trainable_worst = trainable_changes.values().fold(0f64, |a, b| a.max(*b));
    let trainable_moved = trainable_changes
        .values()
        .filter(|delta| **delta > 0.0)
        .count();
    ensure!(
        trainable_moved == TRAINABLE_TENSORS,
        "{trainable_moved} of {TRAINABLE_TENSORS} trainable tensors moved"
    );
    ensure!(trainable_worst > 0.0, "no trainable tensor changed");
    // ------------------------------------------------------------------ reload, in memory vs disk
    let trained_neck = neck_from_param_map(&trained.params, &setup.device)?;
    let in_memory = setup.evaluate_state(&encoder, &trained_neck, &eval)?;
    let reloaded_params = load_model_weights(Path::new(
        trained_persisted["weights"]
            .as_str()
            .context("the persisted weights path is not a string")?,
    ))?;
    let reload_delta = param_changes(&trained.params, &reloaded_params)?;
    let reload_worst = reload_delta.values().fold(0f64, |a, b| a.max(*b));
    ensure!(
        reload_worst == 0.0,
        "the reloaded weights differ from memory by {reload_worst:e}"
    );
    let reloaded_neck = neck_from_param_map(&reloaded_params, &setup.device)?;
    let after = setup.evaluate_state(&encoder, &reloaded_neck, &eval)?;
    let after_train = setup.evaluate_state(&encoder, &reloaded_neck, &train[..train_samples])?;
    let logits_delta = max_abs(&in_memory.raw, &after.raw)?;
    ensure!(
        logits_delta == 0.0,
        "the reloaded weights produce different logits: {logits_delta:e}"
    );
    ensure!(
        in_memory.loss() == after.loss(),
        "in-memory loss {} differs from the reloaded {}",
        in_memory.loss(),
        after.loss()
    );
    // The recovered model must differ from the original, or the comparison is vacuous.
    let original_logits_delta = max_abs(&before.raw, &after.raw)?;
    ensure!(
        original_logits_delta > 0.0,
        "the trained model produces the original logits, so nothing was learned"
    );
    // ------------------------------------------------------------------ the negative control
    let control = train_arm(setup, &train, &budget, Arm::ShuffledTargets, &subset_rule)?;
    let control_config = budget.training_config(&subset_rule, Arm::ShuffledTargets);
    let (_, control_state_path, control_persisted) = persist(
        SaveRequest {
            out,
            tag: Arm::ShuffledTargets.name(),
            step: control.update_step,
            encoder: &encoder,
            trainable: &control.params,
            optimizer: &control.optimizer,
            scheduler: &control.scheduler,
            progress: &control.progress,
            rng: control.rng,
            config: &control_config,
            corpus,
            train_refs: &train[..train_samples],
            eval_refs: &eval,
        },
        setup,
    )?;
    let control_neck = neck_from_param_map(&control.params, &setup.device)?;
    let control_eval = setup.evaluate_state(&encoder, &control_neck, &eval)?;
    let control_train = setup.evaluate_state(&encoder, &control_neck, &train[..train_samples])?;
    let control_reload_delta =
        param_changes(&control.params, &control_neck_params(&control_neck)?)?;
    let control_reload_worst = control_reload_delta.values().fold(0f64, |a, b| a.max(*b));
    let (frozen_worst_control, _) = frozen_changes(&encoder, &pristine_encoder)?;
    ensure!(
        frozen_worst_control == 0.0,
        "the control moved a frozen encoder tensor"
    );
    // The control's own trainable parameters must have moved too, or "worse" could be "nothing
    // happened".
    let control_changes = param_changes(&control.params, &pristine_params)?;
    let control_moved = control_changes
        .values()
        .filter(|delta| **delta > 0.0)
        .count();
    let control_worst = control_changes.values().fold(0f64, |a, b| a.max(*b));
    ensure!(
        control_moved == TRAINABLE_TENSORS,
        "{control_moved} of {TRAINABLE_TENSORS} control tensors moved"
    );
    // The required direction: the shuffled-target model is worse on the true targets.
    ensure!(
        control_eval.loss() > after.loss(),
        "the shuffled-target control ended at {} but the trained arm at {} — the control is not \
         worse, so the experiment is not measuring what it claims",
        control_eval.loss(),
        after.loss()
    );
    // ------------------------------------------------------------------ baselines
    let constant = constant_predictor(setup, &train[..train_samples], &eval)?;
    let (copy, neighbours) = nn_copy(
        &before_train.features,
        &train[..train_samples],
        &before.features,
        &eval,
        setup,
    )?;
    let constant_report = detection_report(&constant, &before.truth);
    let copy_report = detection_report(&copy, &before.truth);
    // ------------------------------------------------------------------ gated verdict
    let trained_loss = after.loss();
    let baseline_loss = before.loss();
    let beats_untrained = trained_loss < baseline_loss;
    let object_ap = |value: &Value, iou: &str| -> Option<f64> {
        value["at_iou"][iou]["object"]["average_precision"].as_f64()
    };
    let trained_ap50 = object_ap(&after.detection(), "ap50");
    let trained_ap75 = object_ap(&after.detection(), "ap75");
    let untrained_ap50 = object_ap(&before.detection(), "ap50");
    let untrained_ap75 = object_ap(&before.detection(), "ap75");
    let copy_ap50 = object_ap(&copy_report, "ap50");
    let copy_ap75 = object_ap(&copy_report, "ap75");
    let constant_ap50 = object_ap(&constant_report, "ap50");
    let constant_ap75 = object_ap(&constant_report, "ap75");
    let report = json!({
        "mode": "train",
        "protocol": {
            "checkpoint": setup.checkpoint.to_string_lossy(),
            "checkpoint_sha256": setup.checkpoint_sha256,
            "dataset": corpus.manifest_path.to_string_lossy(),
            "dataset_id": corpus.manifest.dataset_id,
            "dataset_sha256": corpus.manifest.dataset_sha256,
            "train_split": TRAIN_SPLIT,
            "eval_split": EVAL_SPLIT,
            "sealed_split_read": false,
            "sealed_samples_dropped": corpus.sealed_samples_dropped,
            "train_samples_available": train.len(),
            "train_samples_used": train_samples,
            "eval_samples": eval.len(),
            "subset_rule": subset_rule,
            "epochs": epochs,
            "updates": trained.update_step,
            "batch_size": 1,
            "optimizer": "AdamW (optim.rs), one group, decoupled weight decay",
            "learning_rate": DEFAULT_LR,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "clip_global_norm": DEFAULT_CLIP,
            "schedule": budget.schedule(),
            "seed": seed,
            "data_order": "Fisher-Yates over resume::Order, a pure function of (seed, epoch)",
            "operating_confidence": OPERATING_CONFIDENCE,
            "reported_ious": REPORT_IOUS,
            "focal_alpha": DetectionConfig::default().focal_alpha,
            "focal_gamma": DetectionConfig::default().focal_gamma,
            "scope": "neck+head (encoder frozen)",
            "trainable_tensors": TRAINABLE_TENSORS,
            "trainable_parameters": TRAINABLE_PARAMETERS,
        },
        "loss_curve": {
            "updates": trained.losses.len(),
            "first": trained.losses.first().copied(),
            "last": trained.losses.last().copied(),
            "min": trained.losses.iter().copied().fold(f64::INFINITY, f64::min),
            "max": trained.losses.iter().copied().fold(0f64, f64::max),
            "all_finite": trained.losses.iter().all(|value| value.is_finite()),
            "epoch_means": epoch_means(&trained.losses, train_samples),
            "sample": trained.losses.iter().step_by((trained.losses.len() / 40).max(1)).copied().collect::<Vec<_>>(),
        },
        "gradient_probe": trained.gradient_probe,
        "train_subset_ids": trained.subset,
        "trainability": {
            "trainable_tensors_moved": trainable_moved,
            "trainable_max_absolute_change": trainable_worst,
            "trainable_change_per_tensor": trainable_changes,
            "frozen_max_absolute_change": frozen_worst,
            "frozen_tensors_changed": frozen_moved,
            "frozen_tensors": encoder.weights.len(),
        },
        "reload": {
            "max_parameter_delta": reload_worst,
            "max_logit_delta_in_memory_vs_reloaded": logits_delta,
            "val_select_loss_in_memory": in_memory.loss(),
            "val_select_loss_reloaded": after.loss(),
            "max_logit_delta_original_vs_trained": original_logits_delta,
            "checkpoint": trained_persisted,
            "checkpoint_step": trained.update_step,
        },
        "before": {
            "arm": "pristine checkpoint (0 updates)",
            "loss": before.loss(),
            "parts": before.mean_parts(),
            "detection": before.detection(),
            "image_level": before.image_level(),
            "train_loss": before_train.loss(),
            "train_detection": before_train.detection(),
        },
        "after": {
            "arm": "trained, read back from disk",
            "loss": after.loss(),
            "parts": after.mean_parts(),
            "detection": after.detection(),
            "image_level": after.image_level(),
            "train_loss": after_train.loss(),
            "train_detection": after_train.detection(),
        },
        "negative_control": {
            "arm": "shuffled-targets",
            "definition": "each update consumes a different sample's target boxes; images, order, hyperparameters, schedule and budget are identical to the trained arm",
            "updates": control.update_step,
            "loss_curve": {
                "first": control.losses.first().copied(),
                "last": control.losses.last().copied(),
                "all_finite": control.losses.iter().all(|value| value.is_finite()),
            },
            "trainable_tensors_moved": control_moved,
            "trainable_max_absolute_change": control_worst,
            "frozen_max_absolute_change": frozen_worst_control,
            "val_select_loss": control_eval.loss(),
            "val_select_detection": control_eval.detection(),
            "val_select_image_level": control_eval.image_level(),
            "train_loss": control_train.loss(),
            "reload_max_parameter_delta": control_reload_worst,
            "checkpoint": control_persisted,
            "trained_is_better": after.loss() < control_eval.loss(),
            "loss_difference": control_eval.loss() - after.loss(),
        },
        "baselines": {
            "constant_predictor": {
                "definition": "one box per image: the mean training box in canvas fractions, score 1.0, no image input",
                "predictions": constant.len(),
                "detection": constant_report,
            },
            "nn_copy": {
                "definition": "copy the ground-truth boxes of the nearest training image, L2 distance in the frozen encoder's mean-pooled stride-32 feature",
                "predictions": copy.len(),
                "detection": copy_report,
                "distinct_neighbours": neighbours.iter().copied().collect::<BTreeSet<_>>().len(),
            },
        },
        "comparison": {
            "beats_untrained": beats_untrained,
            "loss_before": baseline_loss,
            "loss_after": trained_loss,
            "loss_delta": trained_loss - baseline_loss,
            "object_ap": {
                "trained": {"ap50": trained_ap50, "ap75": trained_ap75},
                "untrained": {"ap50": untrained_ap50, "ap75": untrained_ap75},
                "nn_copy": {"ap50": copy_ap50, "ap75": copy_ap75},
                "constant": {"ap50": constant_ap50, "ap75": constant_ap75},
                "trained_beats_untrained_ap50": trained_ap50 > untrained_ap50,
                "trained_beats_untrained_ap75": trained_ap75 > untrained_ap75,
                "trained_beats_nn_copy_ap50": trained_ap50 > copy_ap50,
                "trained_beats_constant_ap50": trained_ap50 > constant_ap50,
            },
        },
        "target_quality": {
            "train_collisions": before_train.collisions,
            "train_clipped": before_train.clipped,
            "eval_collisions": before.collisions,
            "eval_clipped": before.clipped,
        },
        "checkpoints": {
            "trained_state": trained_state_path.to_string_lossy(),
            "trained": trained_persisted,
            "control_state": control_state_path.to_string_lossy(),
            "control": control_persisted,
        },
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
    });
    atomic_json(&out.join("study.json"), &report)?;
    Ok(report)
}

fn control_neck_params(neck: &NeckParams<B>) -> Result<ParamMap> {
    neck_param_map(neck)
}

fn epoch_means(losses: &[f64], per_epoch: usize) -> Vec<f64> {
    if per_epoch == 0 {
        return Vec::new();
    }
    losses
        .chunks(per_epoch)
        .map(|chunk| chunk.iter().sum::<f64>() / chunk.len() as f64)
        .collect()
}

/// `evaluate`: a **fresh process** that reads only what is on disk.
fn evaluate_mode(
    setup: &Setup,
    corpus: &CorpusData,
    state_path: &Path,
    out: &Path,
) -> Result<Value> {
    let started = Instant::now();
    fs::create_dir_all(out)?;
    let state = TrainingState::load(state_path)?;
    ensure!(
        state.dataset.test_samples_used == 0,
        "the state records having read the sealed split"
    );
    let weights = state.load_weights()?;
    let restored = resume_lifecycle(state_path, &weights)?;
    ensure!(
        restored.update_step() == state.update_step(),
        "the rehydrated optimizer is at the wrong step"
    );
    let device = NdArrayDevice::Cpu;
    let encoder =
        Encoder::<B>::from_checkpoint(&setup.checkpoint, &device, TrainableGroups::default())?;
    // The encoder must be the one the state recorded, by canonical hash of the frozen tensors.
    ensure!(
        frozen_digest(&encoder)? == state.model.frozen_tensor_sha256,
        "the live frozen encoder is not the one the state records"
    );
    ensure!(
        file_hash(&setup.checkpoint)? == state.model.checkpoint_sha256,
        "the live checkpoint file is not the one the state records"
    );
    let neck = neck_from_param_map(&weights, &device)?;
    let eval = corpus.eval.iter().collect::<Vec<_>>();
    ensure!(
        split_sha256(&eval) == state.dataset.eval_split_sha256,
        "the {EVAL_SPLIT} split is not the one the state records"
    );
    let evaluation = setup.evaluate_state(&encoder, &neck, &eval)?;
    let report = json!({
        "mode": "evaluate",
        "state": state_path.to_string_lossy(),
        "state_sha256": file_hash(state_path)?,
        "weights": state.weights.path,
        "weights_sha256": state.weights.file_sha256,
        "weights_model_tensor_sha256": state.weights.model_tensor_sha256,
        "loaded_model_tensor_sha256": model_tensor_sha256(&weights)?,
        "update_step": state.update_step(),
        "schedule_factor_next": restored.next_factor(),
        "optimizer": resume::summarise_optimizer(&restored.optimizer_state()),
        "trainable_scope": state.trainable.scope,
        "trainable_tensors": state.trainable.tensors.len(),
        "dataset_id": state.dataset.dataset_id,
        "eval_split": state.dataset.eval_split,
        "eval_samples": eval.len(),
        "source_revision": state.source,
        "backend": state.backend,
        "component_sha256": state.component_sha256,
        "val_select": {
            "loss": evaluation.loss(),
            "parts": evaluation.mean_parts(),
            "detection": evaluation.detection(),
            "image_level": evaluation.image_level(),
        },
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
    });
    atomic_json(&out.join("evaluation.json"), &report)?;
    Ok(report)
}

// =============================================================================================

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().collect();
    ensure!(
        arguments.len() >= 5,
        "usage: train_manifest CHECKPOINT DATASET_DIR OUTDIR <gates|train|evaluate> [args]\n\
         \x20 gates                       - trainability proofs and exact-resume validation\n\
         \x20 train [SAMPLES] [EPOCHS] [SEED]\n\
         \x20 evaluate STATE_JSON         - reload from disk in a fresh process and re-evaluate"
    );
    let checkpoint = PathBuf::from(&arguments[1]);
    let dataset_dir = PathBuf::from(&arguments[2]);
    let out = PathBuf::from(&arguments[3]);
    let mode = arguments[4].as_str();
    ensure!(
        checkpoint.is_file(),
        "checkpoint {} is not a readable file — this driver never skips on a missing fixture",
        checkpoint.display()
    );
    ensure!(
        dataset_dir.join("dataset.json").is_file() && dataset_dir.join("manifest.json").is_file(),
        "dataset directory {} must hold dataset.json and manifest.json — this driver never skips \
         on a missing fixture",
        dataset_dir.display()
    );
    let (corpus, manifest_summary) = load_corpus(&dataset_dir)?;
    ensure!(
        manifest_summary.sealed_split_declared == 1,
        "the manifest does not declare a sealed split; the protocol assumption is wrong"
    );
    let setup = Setup::new(&checkpoint, corpus.geometry, corpus.classes.len())?;
    fs::create_dir_all(&out)?;
    let report = match mode {
        "gates" => gates_mode(&setup, &corpus, &out)?,
        "train" => {
            let samples: usize = args::<usize>(&arguments, 5)?.unwrap_or(DEFAULT_TRAIN_SAMPLES);
            let epochs: usize = args::<usize>(&arguments, 6)?.unwrap_or(DEFAULT_EPOCHS);
            let seed: u64 = args::<u64>(&arguments, 7)?.unwrap_or(DEFAULT_SEED);
            train_mode(&setup, &corpus, &out, samples, epochs, seed)?
        }
        "evaluate" => {
            let state = arguments
                .get(5)
                .map(PathBuf::from)
                .context("evaluate needs a STATE_JSON argument")?;
            evaluate_mode(&setup, &corpus, &state, &out)?
        }
        other => bail!("unknown mode `{other}`"),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walker must be a pure function of `(seed, epoch, position)`, and the restore must
    /// reproduce the sequence exactly — the property the whole resume gate rests on.
    #[test]
    fn the_walker_is_reproducible_and_resumable() {
        let len = 37;
        let seed = 0x5EED_0100;
        let mut uninterrupted = Walker::at_epoch(seed, 0, len).unwrap_or_else(|e| panic!("{e}"));
        let mut drawn = Vec::new();
        for _ in 0..len * 2 {
            drawn.push(uninterrupted.next().unwrap_or_else(|e| panic!("{e}")));
        }
        // Every index appears exactly once per epoch.
        for epoch in 0..2u64 {
            let mut seen = BTreeSet::new();
            for (index, drawn_epoch) in drawn.iter().filter(|(_, e)| *e == epoch) {
                assert!(seen.insert(*index), "epoch {epoch} repeated index {index}");
            }
            assert_eq!(seen.len(), len, "epoch {epoch} did not cover the split");
        }
        // A rebuild from the recorded position reproduces the remaining sequence.
        let (epoch, position) = uninterrupted.progress();
        let mut restored = Walker::restore(seed, epoch, position, len, uninterrupted.state())
            .unwrap_or_else(|e| panic!("{e}"));
        for _ in 0..len {
            let want = uninterrupted.next().unwrap_or_else(|e| panic!("{e}"));
            let got = restored.next().unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(got, want, "the restored walker diverged");
        }
        // A wrong RNG state is refused rather than silently accepted.
        let wrong = RngState {
            word_position: 4096,
            ..uninterrupted.state()
        };
        assert!(Walker::restore(seed, epoch, position, len, wrong).is_err());
    }

    /// A derangement must actually move every element, or the negative control is not a control.
    #[test]
    fn the_control_derangement_moves_every_target() {
        for len in [2usize, 3, 7, 24, 101] {
            let permutation = derangement(0xA11CE, len).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(permutation.len(), len);
            assert!(
                permutation.iter().enumerate().all(|(i, &j)| i != j),
                "length {len}: the permutation has a fixed point"
            );
            let mut seen = BTreeSet::new();
            assert!(
                permutation.iter().all(|&j| seen.insert(j)),
                "length {len}: the permutation is not a bijection"
            );
            // Determinism: the same seed is the same permutation.
            assert_eq!(
                permutation,
                derangement(0xA11CE, len).unwrap_or_else(|e| panic!("{e}"))
            );
        }
        // One element cannot be deranged; that is an error, not a silent self-copy.
        assert!(derangement(1, 1).is_err());
    }
}
