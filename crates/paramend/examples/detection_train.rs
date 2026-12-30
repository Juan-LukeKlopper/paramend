//! Native Mirage detection training, end to end, on real labelled boxes.
//!
//! The chain this driver builds and measures:
//!
//! ```text
//! image [1,3,64,64] -> Encoder::forward_dense -> neck -> raw [1,8,8,10]
//!                   -> detection::encode_targets/detection_loss -> backward
//!                   -> NeckParams::step_sgd (+ Encoder::step_sgd when unfrozen)
//!                   -> one selected checkpoint -> reload -> decode -> evaluate
//! ```
//!
//! It is deliberately an *integration and training* driver, not a new implementation:
//! every operator, loss, target encoder, decoder and metric comes from the library
//! (`paramend::neck` / `paramend::detection`), and the neck/head parameters come from
//! the pinned Mirage checkpoint. The one library addition needed is
//! [`NeckParams::step_sgd`], a leaf-renewing SGD step with the same pattern as
//! [`Encoder::step_sgd`](paramend::encoder::Encoder::step_sgd).
//!
//! # Modes
//!
//! ```text
//! detection_train CHECKPOINT DATASET OUTDIR probe
//! detection_train CHECKPOINT DATASET OUTDIR calibrate [EPOCHS] [SEED]
//! detection_train CHECKPOINT DATASET OUTDIR study NECK_LR [EPOCHS] [SEED]
//! ```
//!
//! * `probe` — path integration and target geometry. One real dataset sample through the
//!   full graph, the frozen contract shapes, a finite loss, gradient presence on all 18
//!   neck/head tensors plus the frozen/unfrozen encoder distinction, and the
//!   original-pixel -> letterbox -> stride-8-grid -> decode round trip over every box in
//!   the dataset. No training.
//! * `calibrate` — the frozen-encoder arm on a **development split carved out of `train`
//!   only**, over a declared learning-rate grid. The study's validation split is never
//!   touched here; only the learning rate is selected, and only on the development split.
//! * `study` — BASE (no training), Arm 1 (frozen encoder, neck+head only) and Arm 2
//!   (`top_11/` + neck + head) with matched budgets, one selected checkpoint per arm,
//!   reload verification and detection metrics on the validation split.
//!
//! # What this does not claim
//!
//! The dataset is 54 synthetic 64x64 images, 36 train / 18 validation, but the box is
//! **group-determined**: the three class variants of one group share one box, so there are
//! 12 unique training boxes and 6 unique validation boxes. The detection head has no class
//! channel at all (contract §2), so the only thing detectably learnable here is *where the
//! object is*. Nothing below is a UI-detection or real-world quality claim.
use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray};
use burn::tensor::{
    ElementConversion, Tensor, TensorData,
    backend::{AutodiffBackend, Backend},
};
use paramend::neck::{self, NeckParams};
use paramend::{
    BoxKind, BoxTarget, DetectedBox, DetectionConfig, DetectionLossParts, DetectionTargets,
    Encoder, PreprocessGeometry, TrainableGroups, decode_with_confidence, detection_loss,
    encode_detection_targets, evaluate_detection, mirage_detection_head, mirage_neck,
    preprocess_geometry, spatial_mask,
};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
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

/// Encoder channel width. The class readout pools E over tokens, so its width is this.
const FEATURE_CHANNELS: usize = 512;
/// Stride-8 grid extent at the 64 canvas (contract §1/§2: `raw` is `[1,8,8,10]` at canvas 64).
const GRID: usize = 8;
/// Raw output channels.
const CHANNELS: usize = 10;
/// The canvas this study runs at. The dataset image is already 64x64.
const CANVAS: usize = 64;
/// Declared operating confidence for the *reported* decoded metrics. The reference default
/// (`detect(conf=0.3)`), fixed before the run; the sweep is reported separately and labelled
/// as a selection surface.
const OPERATING_CONFIDENCE: f32 = 0.3;
/// Contract §3 reporting IoU.
const REPORT_IOU: f32 = 0.5;
/// Declared confidence sweep, reported for transparency only.
const THRESHOLD_SWEEP: [f32; 5] = [0.1, 0.3, 0.5, 0.7, 0.9];
/// A centre logit low enough that `sigmoid` is far below any threshold in the sweep.
const QUIET_LOGIT: f32 = -12.0;
/// A centre logit high enough that `sigmoid` is above any threshold in the sweep.
const LOUD_LOGIT: f32 = 8.0;

// ---------------------------------------------------------------------------------------------
// atomic JSON, refusal to overwrite a checkpoint)
// ---------------------------------------------------------------------------------------------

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

fn parse_arg<T>(args: &[String], index: usize) -> Result<Option<T>>
where
    T: std::str::FromStr,
{
    args.get(index)
        .map(|raw| {
            raw.parse::<T>()
                .map_err(|_| anyhow::anyhow!("invalid positional argument {index}: {raw}"))
        })
        .transpose()
}

// ---------------------------------------------------------------------------------------------
// dataset
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct Sample {
    id: String,
    split: String,
    label: usize,
    group: String,
    image_sha256: String,
    box_xyxy_pixels: [f32; 4],
    image_nchw: Vec<f32>,
}

#[derive(Deserialize)]
struct Meta {
    h: usize,
    w: usize,
}

#[derive(Deserialize)]
struct Dataset {
    classes: Vec<String>,
    image_shape: [usize; 4],
    meta: Meta,
    samples: Vec<Sample>,
    rights: Value,
    #[serde(default)]
    protocol: Value,
}

impl Dataset {
    fn split(&self, name: &str) -> Vec<&Sample> {
        self.samples
            .iter()
            .filter(|sample| sample.split == name)
            .collect()
    }

    /// Unique `(x0,y0,x1,y1)` boxes of a split. The box is group-determined, so this is the
    /// real sample size of the localization task, not the image count.
    fn unique_boxes(&self, split: &str) -> usize {
        self.samples
            .iter()
            .filter(|sample| sample.split == split)
            .map(|sample| {
                sample
                    .box_xyxy_pixels
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<u32>>()
            })
            .collect::<BTreeSet<_>>()
            .len()
    }

    fn groups(&self, split: &str) -> usize {
        self.samples
            .iter()
            .filter(|sample| sample.split == split)
            .map(|sample| sample.group.as_str())
            .collect::<BTreeSet<_>>()
            .len()
    }
}

fn load_dataset(path: &Path) -> Result<Dataset> {
    let dataset: Dataset = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        dataset.rights["training_eligible"] == true
            && dataset.rights["evaluation_eligible"] == true,
        "rights invalid: dataset must be training and evaluation eligible"
    );
    ensure!(
        dataset.rights["license"].is_string(),
        "rights invalid: license must be declared"
    );
    let [batch, channels, height, width] = dataset.image_shape;
    ensure!(
        batch == 1 && channels == 3 && height == CANVAS && width == CANVAS,
        "this driver trains at the dataset's own {CANVAS}x{CANVAS} canvas"
    );
    ensure!(
        dataset.meta.h == height && dataset.meta.w == width,
        "meta extent disagrees with image_shape"
    );
    let classes = dataset.classes.len();
    ensure!((2..=32).contains(&classes), "invalid class count");
    let mut ids = BTreeSet::new();
    let mut images = BTreeSet::new();
    let mut groups: BTreeMap<&str, &str> = BTreeMap::new();
    for sample in &dataset.samples {
        ensure!(
            matches!(sample.split.as_str(), "train" | "validation"),
            "loader accepts train/validation only"
        );
        ensure!(sample.label < classes, "label out of range");
        ensure!(ids.insert(&sample.id), "duplicate sample id");
        ensure!(images.insert(&sample.image_sha256), "duplicate image");
        ensure!(
            sample.image_nchw.len() == dataset.image_shape.iter().product::<usize>()
                && sample.image_nchw.iter().all(|value| value.is_finite()),
            "invalid image"
        );
        let [x0, y0, x1, y1] = sample.box_xyxy_pixels;
        ensure!(
            [x0, y0, x1, y1].iter().all(|value| value.is_finite())
                && x0 >= 0.0
                && y0 >= 0.0
                && x1 > x0
                && y1 > y0
                && x1 <= width as f32
                && y1 <= height as f32,
            "sample {} box leaves the {width}x{height} image",
            sample.id
        );
        if let Some(previous) = groups.insert(&sample.group, &sample.split) {
            ensure!(previous == sample.split, "group crosses split");
        }
    }
    ensure!(!dataset.split("train").is_empty(), "empty train split");
    ensure!(
        !dataset.split("validation").is_empty(),
        "empty validation split"
    );
    Ok(dataset)
}

// ---------------------------------------------------------------------------------------------
// tensor helpers
// ---------------------------------------------------------------------------------------------

fn values<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| anyhow::anyhow!("tensor read: {error:?}"))
}

fn scalar(tensor: Tensor<B, 1>) -> Result<f64> {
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

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

// ---------------------------------------------------------------------------------------------
// the frozen forward path
// ---------------------------------------------------------------------------------------------

/// Everything a forward pass needs that does not change between arms.
struct Setup<'a> {
    checkpoint: &'a Path,
    dataset: &'a Path,
    shape: [usize; 4],
    geometry: PreprocessGeometry,
    config: DetectionConfig,
    classes: usize,
    device: <B as Backend>::Device,
}

/// One execution of the integrated graph for a single sample.
struct Pass {
    /// `[1, n32, 512]` — the encoder output.
    e: Tensor<B, 3>,
    /// `[1,128,8,8]` — the dense-neck output.
    d: Tensor<B, 4>,
    /// `[1,8,8,10]` — the raw detection contract.
    raw: Tensor<B, 4>,
}

impl Setup<'_> {
    fn image(&self, sample: &Sample) -> Tensor<B, 4> {
        Tensor::from_data(
            TensorData::new(sample.image_nchw.clone(), self.shape),
            &self.device,
        )
    }

    /// `encode_targets` for the sample's one `BoxKind::Object` box, in the frozen units
    /// (original pixels -> letterbox -> stride-8 grid).
    fn targets(&self, sample: &Sample) -> Result<DetectionTargets<B>> {
        let target =
            BoxTarget::from_pixels(sample.box_xyxy_pixels, BoxKind::Object, &self.geometry)
                .with_context(|| format!("sample {} box", sample.id))?;
        encode_detection_targets::<B>(&[target], &self.geometry, GRID, &self.device)
            .with_context(|| format!("sample {} targets", sample.id))
    }

    /// Image -> native encoder -> dense neck -> raw head, in one graph.
    fn pass(&self, encoder: &Encoder<B>, neck: &NeckParams<B>, sample: &Sample) -> Result<Pass> {
        let [_, _, height, width] = self.shape;
        let (e, s16, s8) = encoder
            .forward_dense(self.image(sample), height, width)
            .with_context(|| format!("encoder forward {}", sample.id))?;
        let mask16 = spatial_mask::<B>(height, width, height, width, 16, &self.device);
        let mask8 = spatial_mask::<B>(height, width, height, width, 8, &self.device);
        let d = mirage_neck::<B>(e.clone(), s16, s8, mask16, mask8, neck)
            .with_context(|| format!("neck forward {}", sample.id))?;
        let raw = mirage_detection_head::<B>(d.clone(), neck)
            .with_context(|| format!("raw head {}", sample.id))?;
        Ok(Pass { e, d, raw })
    }

    /// Everything the study reports for one parameter state on one split.
    fn evaluate_state(
        &self,
        encoder: &Encoder<B>,
        neck: &NeckParams<B>,
        samples: &[&Sample],
    ) -> Result<StateEvaluation> {
        let mut state = StateEvaluation::default();
        for sample in samples {
            let targets = self.targets(sample)?;
            let pass = self.pass(encoder, neck, sample)?;
            let (loss, parts) = detection_loss(pass.raw.clone(), &targets, &self.config)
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
            let raw = values(pass.raw)?;
            let decoded = decode_with_confidence::<B>(
                Tensor::from_data(
                    TensorData::new(raw.clone(), [1, GRID, GRID, CHANNELS]),
                    &self.device,
                ),
                OPERATING_CONFIDENCE,
                REPORT_IOU,
            )?;
            let oracle = oracle_boxes(&raw, &targets);
            let truth = truth_boxes(sample, &self.geometry)?;
            let best_iou = truth
                .iter()
                .flat_map(|target| {
                    decoded.iter().map(move |candidate| {
                        paramend::intersection_over_union(candidate.canvas_box, target.canvas_box)
                    })
                })
                .fold(0f32, f32::max);
            let oracle_iou = truth
                .iter()
                .zip(&oracle)
                .map(|(target, candidate)| {
                    paramend::intersection_over_union(candidate.canvas_box, target.canvas_box)
                })
                .fold(0f32, f32::max);
            state.records.push(SampleRecord {
                id: sample.id.clone(),
                group: sample.group.clone(),
                label: sample.label,
                best_iou,
                matched: best_iou >= REPORT_IOU,
                oracle_iou,
                decoded: decoded.len(),
            });
            state.decoded.extend(decoded);
            state.oracle.extend(oracle);
            state.truth.extend(truth);
            state.raw.push(raw);
            let pooled = values(pass.e.mean_dim(1).reshape([1, FEATURE_CHANNELS]))?;
            state.features.push(pooled);
            state.labels.push(sample.label);
        }
        ensure!(!samples.is_empty(), "empty evaluation split");
        Ok(state)
    }
}

/// What one image's prediction set did against its own truth box.
struct SampleRecord {
    id: String,
    group: String,
    label: usize,
    /// Best IoU any decoded candidate of this image reaches against this image's truth box.
    best_iou: f32,
    /// `best_iou >= REPORT_IOU`: this image was localised.
    matched: bool,
    /// IoU of the box decoded at the *target's own cell* (contract §3 oracle centre).
    oracle_iou: f32,
    /// Number of candidates this image decoded at the operating confidence.
    decoded: usize,
}

/// Everything measured for one parameter state on one split.
#[derive(Default)]
struct StateEvaluation {
    losses: Vec<f64>,
    parts: Vec<DetectionLossParts>,
    records: Vec<SampleRecord>,
    decoded: Vec<DetectedBox>,
    oracle: Vec<DetectedBox>,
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
            "text_size": sum(|p| p.text_size),
            "text_offset": sum(|p| p.text_offset),
        })
    }

    fn detection(&self) -> Value {
        detection_report(&self.decoded, &self.truth)
    }

    /// Per-image localisation and the oracle-centre IoU distribution.
    ///
    /// The pooled [`detection_report`] follows contract §3 exactly, which means a candidate from
    /// one image may match another image's truth box. With a group-determined box that is not a
    /// different localisation, but it does hide which images were actually found, so this records
    /// each image against its own annotation as well.
    fn image_level(&self, classes: usize) -> Value {
        let mut per_class = Vec::new();
        for label in 0..classes {
            let rows: Vec<&SampleRecord> = self
                .records
                .iter()
                .filter(|record| record.label == label)
                .collect();
            let matched = rows.iter().filter(|record| record.matched).count();
            let oracle = rows
                .iter()
                .map(|record| f64::from(record.oracle_iou))
                .sum::<f64>()
                / rows.len().max(1) as f64;
            per_class.push(json!({
                "class_index": label,
                "images": rows.len(),
                "localised": matched,
                "localisation_rate": if rows.is_empty() { Value::Null } else { json!(matched as f64 / rows.len() as f64) },
                "oracle_iou_mean": if rows.is_empty() { Value::Null } else { json!(oracle) },
            }));
        }
        let matched = self.records.iter().filter(|record| record.matched).count();
        let ious = self
            .records
            .iter()
            .map(|record| f64::from(record.oracle_iou))
            .collect::<Vec<_>>();
        json!({
            "images": self.records.len(),
            "localised": matched,
            "localisation_rate": if self.records.is_empty() { Value::Null } else { json!(matched as f64 / self.records.len() as f64) },
            "decoded_candidates": self.records.iter().map(|record| record.decoded).sum::<usize>(),
            "oracle_iou": {
                "min": ious.iter().copied().fold(f64::INFINITY, f64::min),
                "mean": if ious.is_empty() { 0.0 } else { ious.iter().sum::<f64>() / ious.len() as f64 },
                "max": ious.iter().copied().fold(0f64, f64::max),
                "at_least_iou_threshold": ious.iter().filter(|value| **value >= f64::from(REPORT_IOU)).count(),
            },
            "per_class": per_class,
            "images_detail": self
                .records
                .iter()
                .map(|record| {
                    json!({
                        "id": record.id,
                        "group": record.group,
                        "class_index": record.label,
                        "best_iou": record.best_iou,
                        "localised": record.matched,
                        "oracle_iou": record.oracle_iou,
                        "decoded_candidates": record.decoded,
                    })
                })
                .collect::<Vec<_>>(),
        })
    }

    fn oracle(&self) -> Value {
        detection_report(&self.oracle, &self.truth)
    }

    /// The same state decoded at every declared confidence, so the operating point's effect is
    /// visible instead of hidden. Every row is the same validation split.
    fn threshold_sweep(&self, device: &<B as Backend>::Device) -> Result<Value> {
        let mut rows = Vec::new();
        for confidence in THRESHOLD_SWEEP {
            let mut decoded = Vec::new();
            for raw in &self.raw {
                decoded.extend(decode_with_confidence::<B>(
                    Tensor::from_data(
                        TensorData::new(raw.clone(), [1, GRID, GRID, CHANNELS]),
                        device,
                    ),
                    confidence,
                    REPORT_IOU,
                )?);
            }
            let report = detection_report(&decoded, &self.truth);
            rows.push(json!({
                "confidence": confidence,
                "predicted_boxes": decoded.len(),
                "precision": report["pooled"]["precision"],
                "recall": report["pooled"]["recall"],
                "f1": report["pooled"]["f1"],
                "map": report["pooled"]["map"],
            }));
        }
        Ok(Value::Array(rows))
    }
}

/// Canvas-fraction truth boxes, all `BoxKind::Object`: this dataset annotates the object only.
fn truth_boxes(sample: &Sample, geometry: &PreprocessGeometry) -> Result<Vec<DetectedBox>> {
    let target = BoxTarget::from_pixels(sample.box_xyxy_pixels, BoxKind::Object, geometry)
        .with_context(|| format!("sample {} box", sample.id))?;
    Ok(vec![DetectedBox {
        canvas_box: target.canvas_box,
        score: 1.0,
        kind: BoxKind::Object,
        cell: [0, 0],
    }])
}

/// The reference's box arithmetic (contract §2) applied at one explicit cell.
///
/// This is the "oracle-centre" decode of contract §3: the cell comes from the *target*, not
/// from a threshold or a peak test, so assignment quality and selection quality stay separable.
fn decode_at(raw: &[f32], row: usize, column: usize, kind: BoxKind) -> DetectedBox {
    let base = (row * GRID + column) * CHANNELS;
    let [width_channel, height_channel] = kind.size_channels();
    let [x_channel, y_channel] = kind.offset_channels();
    let width = raw[base + width_channel].abs();
    let height = raw[base + height_channel].abs();
    let centre_x = column as f32 + raw[base + x_channel];
    let centre_y = row as f32 + raw[base + y_channel];
    let extent = GRID as f32;
    DetectedBox {
        canvas_box: [
            (centre_x - width / 2.0) / extent,
            (centre_y - height / 2.0) / extent,
            (centre_x + width / 2.0) / extent,
            (centre_y + height / 2.0) / extent,
        ],
        score: sigmoid(raw[base + kind.centre_channel()]),
        kind,
        cell: [row, column],
    }
}

fn oracle_boxes(raw: &[f32], targets: &DetectionTargets<B>) -> Vec<DetectedBox> {
    targets
        .centres(BoxKind::Object)
        .iter()
        .map(|flat| decode_at(raw, flat / GRID, flat % GRID, BoxKind::Object))
        .collect()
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

fn detection_report(predicted: &[DetectedBox], truth: &[DetectedBox]) -> Value {
    let metrics = evaluate_detection(predicted, truth, REPORT_IOU);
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
        "truth_boxes": truth.len(),
        "predicted_boxes": predicted.len(),
    })
}

/// Nearest-class-mean readout of the encoder feature, fitted on `train` and scored on `eval`.
///
/// The raw detection head has no class channel (contract §2), so *detection cannot classify*.
/// This is the only class information in the pipeline: what the stride-32 encoder feature still
/// separates. It is a closed-form readout with no trained parameters, no learning rate and no
/// steps, fitted on the training split only, so it cannot leak the validation labels and it is
/// identical for every arm that leaves the encoder unchanged.
fn centroid_readout(
    train: &StateEvaluation,
    eval: &StateEvaluation,
    classes: usize,
) -> Result<Value> {
    ensure!(
        train.features.len() == train.labels.len() && eval.features.len() == eval.labels.len(),
        "readout label/feature mismatch"
    );
    ensure!(!eval.features.is_empty(), "no evaluation features");
    let width = eval.features[0].len();
    ensure!(width > 0, "empty feature");
    let mut centroids = vec![vec![0f64; width]; classes];
    let mut counts = vec![0usize; classes];
    for (feature, &label) in train.features.iter().zip(&train.labels) {
        ensure!(feature.len() == width, "feature width mismatch");
        ensure!(label < classes, "train label out of range");
        counts[label] += 1;
        for (slot, value) in centroids[label].iter_mut().zip(feature) {
            *slot += f64::from(*value);
        }
    }
    ensure!(
        counts.iter().all(|count| *count > 0),
        "every class needs a training centroid"
    );
    for (centroid, count) in centroids.iter_mut().zip(&counts) {
        for slot in centroid.iter_mut() {
            *slot /= *count as f64;
        }
    }
    let mut confusion = vec![vec![0usize; classes]; classes];
    let mut correct = 0usize;
    for (feature, &label) in eval.features.iter().zip(&eval.labels) {
        ensure!(label < classes, "evaluation label out of range");
        let mut best = (f64::INFINITY, 0usize);
        for (index, centroid) in centroids.iter().enumerate() {
            let distance = feature
                .iter()
                .zip(centroid)
                .map(|(value, centre)| (f64::from(*value) - centre).powi(2))
                .sum::<f64>();
            if distance < best.0 {
                best = (distance, index);
            }
        }
        confusion[label][best.1] += 1;
        correct += usize::from(best.1 == label);
    }
    let per_class = confusion
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let support = row.iter().sum::<usize>();
            json!({
                "class_index": index,
                "support": support,
                "correct": row[index],
                "recall": if support == 0 { Value::Null } else { json!(row[index] as f64 / support as f64) },
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "method": "nearest class mean of the mean-pooled stride-32 encoder feature",
        "fitted_on": "train split of the same arm state; no gradient training, no learning rate",
        "accuracy": correct as f64 / eval.features.len() as f64,
        "correct": correct,
        "samples": eval.features.len(),
        "per_class": per_class,
        "confusion": confusion,
    }))
}

// ---------------------------------------------------------------------------------------------
// parameter snapshots, restore and change maps
// ---------------------------------------------------------------------------------------------

fn snapshot_weights(encoder: &Encoder<B>) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in &encoder.weights {
        map.insert(name.clone(), values(tensor.clone())?);
    }
    Ok(map)
}

fn restore_weights(
    encoder: &mut Encoder<B>,
    snapshot: &BTreeMap<String, Vec<f32>>,
    device: &<B as Backend>::Device,
) -> Result<()> {
    for (name, data) in snapshot {
        let track = encoder.groups.matches(name);
        let tensor = Tensor::<B, 1>::from_data(TensorData::new(data.clone(), [data.len()]), device);
        encoder.weights.insert(
            name.clone(),
            if track { tensor.require_grad() } else { tensor },
        );
    }
    Ok(())
}

struct Changes {
    per_tensor: BTreeMap<String, f64>,
    frozen_worst: f64,
    trainable_worst: f64,
}

impl Changes {
    fn moved(&self) -> usize {
        self.per_tensor
            .values()
            .filter(|delta| **delta > 0.0)
            .count()
    }

    fn unchanged(&self) -> Vec<&String> {
        self.per_tensor
            .iter()
            .filter(|(_, delta)| **delta == 0.0)
            .map(|(name, _)| name)
            .collect()
    }
}

fn encoder_changes(
    weights: &BTreeMap<String, Tensor<B, 1>>,
    groups: &TrainableGroups,
    pristine: &BTreeMap<String, Vec<f32>>,
) -> Result<Changes> {
    let mut per_tensor = BTreeMap::new();
    let mut frozen_worst = 0f64;
    let mut trainable_worst = 0f64;
    for (name, tensor) in weights {
        let base = pristine
            .get(name)
            .with_context(|| format!("missing pristine baseline for {name}"))?;
        let delta = max_delta(&values(tensor.clone())?, base)?;
        if groups.matches(name) {
            trainable_worst = trainable_worst.max(delta);
            per_tensor.insert(name.clone(), delta);
        } else {
            frozen_worst = frozen_worst.max(delta);
        }
    }
    Ok(Changes {
        per_tensor,
        frozen_worst,
        trainable_worst,
    })
}

/// The eighteen neck/head tensors flattened in `neck::parameter_shapes()` order.
fn neck_values(neck: &NeckParams<B>) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(18);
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
    ensure!(out.len() == 18, "the neck holds eighteen tensors");
    Ok(out)
}

/// Rebuild [`NeckParams`] from [`neck_values`], renewing every leaf.
fn neck_from_values(data: &[Vec<f32>], device: &<B as Backend>::Device) -> Result<NeckParams<B>> {
    let shapes = neck::parameter_shapes();
    ensure!(
        data.len() == shapes.len(),
        "neck snapshot holds {} tensors, {shapes:?} expected",
        data.len()
    );
    let check = |index: usize, rank: usize| -> Result<Vec<usize>> {
        let shape = shapes[index].1.clone();
        ensure!(
            shape.len() == rank,
            "neck snapshot tensor {} has rank {}, {rank} expected",
            shapes[index].0,
            shape.len()
        );
        ensure!(
            data[index].len() == shape.iter().product::<usize>(),
            "neck snapshot tensor {} has {} values, {shape:?} expected",
            shapes[index].0,
            data[index].len()
        );
        Ok(shape)
    };
    let one = |index: usize| -> Result<Tensor<B, 1>> {
        let shape: [usize; 1] = check(index, 1)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck snapshot rank"))?;
        Ok(Tensor::from_data(TensorData::new(data[index].clone(), shape), device).require_grad())
    };
    let two = |index: usize| -> Result<Tensor<B, 2>> {
        let shape: [usize; 2] = check(index, 2)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck snapshot rank"))?;
        Ok(Tensor::from_data(TensorData::new(data[index].clone(), shape), device).require_grad())
    };
    let four = |index: usize| -> Result<Tensor<B, 4>> {
        let shape: [usize; 4] = check(index, 4)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck snapshot rank"))?;
        Ok(Tensor::from_data(TensorData::new(data[index].clone(), shape), device).require_grad())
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

/// Per-tensor gradient L2 norm of the eighteen neck/head tensors, failing closed on absence.
///
/// `NeckParams::step_sgd` performs the same lookup and also refuses a missing gradient, so this
/// is a *reporting* pass: it exists so the run can write the eighteen norms and assert presence
/// before any parameter moves.
fn neck_gradient_norms(neck: &NeckParams<B>, grads: &Gradients) -> Result<BTreeMap<String, f64>> {
    fn norm<const D: usize>(tensor: &Tensor<B, D>, grads: &Gradients) -> Result<f64> {
        let gradient = tensor
            .grad(grads)
            .context("neck gradient absent after backward")?;
        let value = gradient
            .powf_scalar(2.0)
            .sum()
            .sqrt()
            .into_scalar()
            .elem::<f64>();
        ensure!(value.is_finite(), "non-finite neck gradient norm");
        Ok(value)
    }
    let mut norms = BTreeMap::new();
    for (index, name) in neck::PROJECT_NAMES.iter().enumerate() {
        norms.insert((*name).to_owned(), norm(&neck.project[index], grads)?);
    }
    for (index, name) in neck::NORM_NAMES.iter().enumerate() {
        norms.insert((*name).to_owned(), norm(&neck.norm[index], grads)?);
    }
    for (index, name) in neck::DW_NAMES.iter().enumerate() {
        norms.insert((*name).to_owned(), norm(&neck.dw[index], grads)?);
    }
    for (index, name) in neck::PW_NAMES.iter().enumerate() {
        norms.insert((*name).to_owned(), norm(&neck.pw[index], grads)?);
    }
    norms.insert(neck::HEAD_NAMES[0].to_owned(), norm(&neck.head_out, grads)?);
    norms.insert(
        neck::HEAD_NAMES[1].to_owned(),
        norm(&neck.head_bias, grads)?,
    );
    ensure!(norms.len() == 18, "eighteen neck gradient norms");
    Ok(norms)
}

/// Total L2 norm over the arm's trainable encoder tensors, how many carried one, and each
/// tensor's own norm (which is what explains a parameter that a step leaves untouched).
fn encoder_gradient_norm(
    encoder: &Encoder<B>,
    grads: &Gradients,
) -> Result<(f64, usize, usize, BTreeMap<String, f64>)> {
    let mut total = 0f64;
    let mut present = 0usize;
    let mut expected = 0usize;
    let mut per_tensor = BTreeMap::new();
    for (name, tensor) in &encoder.weights {
        if !encoder.groups.matches(name) {
            continue;
        }
        expected += 1;
        let gradient = tensor
            .grad(grads)
            .with_context(|| format!("missing encoder gradient {name}"))?;
        present += 1;
        let norm = gradient
            .powf_scalar(2.0)
            .sum()
            .sqrt()
            .into_scalar()
            .elem::<f64>();
        ensure!(norm.is_finite(), "non-finite encoder gradient norm");
        total += norm * norm;
        per_tensor.insert(name.clone(), norm);
    }
    ensure!(
        total.is_finite(),
        "non-finite encoder gradient norm in this arm"
    );
    Ok((total.max(0.0).sqrt(), present, expected, per_tensor))
}

fn neck_changes(neck: &NeckParams<B>, pristine: &[Vec<f32>]) -> Result<BTreeMap<String, f64>> {
    let current = neck_values(neck)?;
    let shapes = neck::parameter_shapes();
    let mut map = BTreeMap::new();
    for (index, (name, _)) in shapes.iter().enumerate() {
        map.insert(
            (*name).to_owned(),
            max_delta(&current[index], &pristine[index])?,
        );
    }
    ensure!(map.len() == 18, "eighteen neck change entries");
    Ok(map)
}

// ---------------------------------------------------------------------------------------------
// training
// ---------------------------------------------------------------------------------------------

/// The matched budget every arm runs under. `epochs`, `seed` and whether a checkpoint is
/// retained are the same for both arms by construction, because one value is passed to both.
struct Budget {
    epochs: usize,
    seed: u64,
    persistence: bool,
}

struct ArmSpec {
    name: &'static str,
    prefixes: Vec<String>,
    neck_lr: f64,
    backbone_lr: f64,
}

/// The validation-selected state of one arm. `encoder: None` means "the pristine encoder",
/// which is what a frozen arm always selects and what any arm selects before its first epoch.
struct Selection {
    epoch: usize,
    loss: f64,
    raw: Vec<Vec<f32>>,
    neck: Vec<Vec<f32>>,
    encoder: Option<BTreeMap<String, Vec<f32>>>,
}

fn train_arm(
    setup: &Setup,
    spec: &ArmSpec,
    train: &[&Sample],
    val: &[&Sample],
    baseline: &StateEvaluation,
    budget: &Budget,
    out: &Path,
) -> Result<Value> {
    let epochs = budget.epochs;
    let seed = budget.seed;
    let persistence = budget.persistence;
    ensure!(epochs >= 1, "at least one epoch");
    ensure!(
        spec.neck_lr.is_finite() && spec.neck_lr > 0.0,
        "invalid neck learning rate"
    );
    let tick = Instant::now();
    let mut encoder = Encoder::<B>::from_checkpoint(
        setup.checkpoint,
        &setup.device,
        TrainableGroups {
            prefixes: spec.prefixes.clone(),
        },
    )?;
    let mut neck = NeckParams::<B>::from_checkpoint(setup.checkpoint, &setup.device)?;
    let trainable_encoder_tensors = encoder
        .weights
        .keys()
        .filter(|name| encoder.groups.matches(name))
        .count();
    ensure!(
        (trainable_encoder_tensors == 0) == spec.prefixes.is_empty(),
        "arm {} declares {} prefixes but matches {trainable_encoder_tensors} tensors",
        spec.name,
        spec.prefixes.len()
    );
    if trainable_encoder_tensors > 0 {
        ensure!(
            spec.backbone_lr.is_finite() && spec.backbone_lr > 0.0,
            "an unfrozen arm needs a positive backbone learning rate"
        );
    }
    let pristine_encoder = snapshot_weights(&encoder)?;
    let pristine_neck = neck_values(&neck)?;
    let neck_parameters = neck.elements();
    let frozen_encoder_parameters = encoder
        .shapes
        .iter()
        .filter(|(name, _)| !encoder.groups.matches(name))
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum::<usize>();
    // The selected state starts at the untouched parameters, which is what the study's BASE
    // evaluation measured. Selecting "epoch 0" is therefore a real, reportable outcome.
    let mut selection = Selection {
        epoch: 0,
        loss: baseline.loss(),
        raw: baseline.raw.clone(),
        neck: pristine_neck.clone(),
        encoder: None,
    };
    let mut history = Vec::new();
    let mut probes = Vec::new();
    let mut neck_norms_last: BTreeMap<String, f64> = BTreeMap::new();
    let mut backbone_norms_last: BTreeMap<String, f64> = BTreeMap::new();
    for epoch in 1..=epochs {
        let mut order = train.to_vec();
        order.shuffle(&mut ChaCha8Rng::seed_from_u64(
            seed.wrapping_add(epoch as u64),
        ));
        let mut losses = Vec::with_capacity(order.len());
        let mut backbone_updates = 0usize;
        for sample in &order {
            let targets = setup.targets(sample)?;
            let pass = setup.pass(&encoder, &neck, sample)?;
            let (loss, _) = detection_loss(pass.raw, &targets, &setup.config)
                .with_context(|| format!("loss {}", sample.id))?;
            let value = scalar(loss.clone())?;
            ensure!(
                value.is_finite(),
                "non-finite loss on {} in arm {}",
                sample.id,
                spec.name
            );
            let grads = loss.backward();
            let norms = neck_gradient_norms(&neck, &grads)?;
            ensure!(
                norms.len() == 18,
                "arm {} saw {} neck gradient tensors",
                spec.name,
                norms.len()
            );
            let neck_total = norms.values().map(|norm| norm * norm).sum::<f64>().sqrt();
            ensure!(
                neck_total.is_finite() && neck_total > 0.0,
                "zero neck gradient norm on {}",
                sample.id
            );
            let (backbone_norm, backbone_present, backbone_expected, backbone_norms) =
                if trainable_encoder_tensors > 0 {
                    encoder_gradient_norm(&encoder, &grads)?
                } else {
                    (0.0, 0, 0, BTreeMap::new())
                };
            if trainable_encoder_tensors > 0 {
                ensure!(
                    backbone_present == backbone_expected
                        && backbone_expected == trainable_encoder_tensors,
                    "arm {} received encoder gradients on {backbone_present} of {trainable_encoder_tensors} tensors",
                    spec.name
                );
                ensure!(
                    backbone_norm > 0.0,
                    "zero encoder gradient norm on {}",
                    sample.id
                );
            }
            let neck_step = spec.neck_lr / neck_total.max(1.0);
            let stepped = neck.step_sgd(&grads, neck_step)?;
            ensure!(
                stepped.len() == 18,
                "arm {} updated {} neck tensors",
                spec.name,
                stepped.len()
            );
            // `step_sgd` returns the gradient norms it actually used; they must be the same
            // numbers this loop measured, otherwise one of the two paths is reading a stale leaf.
            ensure!(
                stepped == norms,
                "arm {}: step_sgd gradient norms disagree with the pre-step measurement on {}",
                spec.name,
                sample.id
            );
            // SGD moves each parameter by exactly `lr_effective * gradient`, so the parameter
            // delta norm is exact and not an estimate. It is NOT the gradient norm.
            let neck_delta = neck_step * neck_total;
            let mut backbone_delta = 0f64;
            let mut backbone_tensors = 0usize;
            if trainable_encoder_tensors > 0 {
                let backbone_step = spec.backbone_lr / backbone_norm.max(1.0);
                let updated = encoder.step_sgd(&grads, backbone_step)?;
                backbone_tensors = updated.len();
                ensure!(
                    updated.len() == trainable_encoder_tensors,
                    "arm {} updated {backbone_tensors} of {trainable_encoder_tensors} encoder tensors",
                    spec.name
                );
                ensure!(
                    updated == backbone_norms,
                    "arm {}: Encoder::step_sgd gradient norms disagree with the pre-step measurement",
                    spec.name
                );
                backbone_delta = backbone_step * backbone_norm;
                ensure!(backbone_delta > 0.0, "zero encoder parameter delta");
                backbone_updates += 1;
                backbone_norms_last = backbone_norms;
            }
            neck_norms_last = stepped;
            losses.push(value);
            probes.push(json!({
                "epoch": epoch,
                "id": sample.id,
                "loss": value,
                "neck_gradient_norm": neck_total,
                "neck_gradient_tensors": norms.len(),
                "neck_step_lr": neck_step,
                "neck_parameter_delta_norm": neck_delta,
                "backbone_gradient_norm": backbone_norm,
                "backbone_gradient_tensors": backbone_present,
                "backbone_parameter_delta_norm": backbone_delta,
                "backbone_tensors_updated": backbone_tensors,
                "rss_kib": memory_kib("VmRSS:"),
            }));
        }
        let evaluation = setup.evaluate_state(&encoder, &neck, val)?;
        let changes = encoder_changes(&encoder.weights, &encoder.groups, &pristine_encoder)?;
        ensure!(
            changes.frozen_worst == 0.0,
            "arm {} moved a frozen encoder tensor",
            spec.name
        );
        let neck_moved = neck_changes(&neck, &pristine_neck)?;
        let improved = evaluation.loss() < selection.loss;
        if improved {
            selection = Selection {
                epoch,
                loss: evaluation.loss(),
                raw: evaluation.raw.clone(),
                neck: neck_values(&neck)?,
                encoder: if trainable_encoder_tensors > 0 {
                    Some(snapshot_weights(&encoder)?)
                } else {
                    None
                },
            };
        }
        history.push(json!({
            "epoch": epoch,
            "online_train_loss": losses.iter().sum::<f64>() / losses.len() as f64,
            "validation_loss": evaluation.loss(),
            "validation_parts": evaluation.mean_parts(),
            "validation_detection": evaluation.detection(),
            "validation_oracle_centres": evaluation.oracle(),
            "neck_gradient_norms": neck_norms_last,
            "backbone_gradient_norms_last_update": backbone_norms_last,
            "neck_tensors_moved_since_init": neck_moved.values().filter(|delta| **delta > 0.0).count(),
            "neck_max_delta_since_init": neck_moved.values().fold(0f64, |a, b| a.max(*b)),
            "encoder_trainable_max_delta_since_init": changes.trainable_worst,
            "encoder_trainable_tensors_changed": changes.moved(),
            "encoder_frozen_max_delta_since_init": changes.frozen_worst,
            "backbone_updates": backbone_updates,
            "selected": improved,
            "rss_kib": memory_kib("VmRSS:"),
        }));
        atomic_json(
            &out.join(format!("{}-progress.json", spec.name)),
            &json!({"history": history, "gradient_probes": probes}),
        )?;
    }
    // ------------------------------------------------------------------ restore the selection
    let selected_encoder = selection.encoder.as_ref().unwrap_or(&pristine_encoder);
    if trainable_encoder_tensors > 0 {
        restore_weights(&mut encoder, selected_encoder, &setup.device)?;
    }
    neck = neck_from_values(&selection.neck, &setup.device)?;
    let restored = setup.evaluate_state(&encoder, &neck, val)?;
    let restore_error = max_abs(&restored.raw, &selection.raw)?;
    ensure!(
        restore_error == 0.0,
        "arm {} restored to epoch {} but its logits differ by {restore_error:e}",
        spec.name,
        selection.epoch
    );
    let restored_changes = encoder_changes(&encoder.weights, &encoder.groups, &pristine_encoder)?;
    ensure!(
        restored_changes.frozen_worst == 0.0,
        "restoring arm {} moved a frozen tensor",
        spec.name
    );
    let neck_moved = neck_changes(&neck, &pristine_neck)?;
    if trainable_encoder_tensors == 0 {
        ensure!(
            restored_changes.per_tensor.is_empty(),
            "a frozen arm has no trainable encoder tensor"
        );
    } else {
        ensure!(
            restored_changes.trainable_worst > 0.0 && restored_changes.moved() > 0,
            "arm {}: no trainable encoder tensor moved",
            spec.name
        );
    }
    ensure!(
        neck_moved.len() == 18 && neck_moved.values().all(|delta| *delta > 0.0),
        "arm {}: {} of 18 neck tensors moved",
        spec.name,
        neck_moved.values().filter(|delta| **delta > 0.0).count()
    );
    // ------------------------------------------------------------------ persist and reload
    let mut checkpoint = Value::Null;
    let mut checkpoint_sha256 = Value::Null;
    let mut neck_snapshot = Value::Null;
    let mut neck_snapshot_sha256 = Value::Null;
    let mut reload_error = Value::Null;
    let mut reported = restored;
    if persistence {
        let path = out.join(format!("{}-selected.safetensors", spec.name));
        ensure!(
            !path.exists(),
            "refusing to overwrite the selected checkpoint {}",
            path.display()
        );
        encoder.save_checkpoint(setup.checkpoint, &path)?;
        let neck_path = out.join(format!("{}-selected-neck.json", spec.name));
        let names = neck::parameter_shapes()
            .into_iter()
            .map(|(name, _)| name.to_owned())
            .collect::<Vec<_>>();
        atomic_json(
            &neck_path,
            &json!({
                "names": names,
                "values": selection.neck,
                "checkpoint": path,
                "note": "the eighteen neck/raw-head tensors; the encoder tensors are in the checkpoint",
            }),
        )?;
        let reloaded_encoder = Encoder::<B>::from_checkpoint(
            &path,
            &setup.device,
            TrainableGroups {
                prefixes: spec.prefixes.clone(),
            },
        )?;
        let stored: Value = serde_json::from_slice(&fs::read(&neck_path)?)?;
        let reloaded_values: Vec<Vec<f32>> = serde_json::from_value(stored["values"].clone())?;
        let reloaded_neck = neck_from_values(&reloaded_values, &setup.device)?;
        let replayed = setup.evaluate_state(&reloaded_encoder, &reloaded_neck, val)?;
        let error = max_abs(&replayed.raw, &selection.raw)?;
        ensure!(
            error == 0.0,
            "arm {} checkpoint does not reproduce the selected logits: {error:e}",
            spec.name
        );
        let reload_changes = encoder_changes(
            &reloaded_encoder.weights,
            &reloaded_encoder.groups,
            &pristine_encoder,
        )?;
        ensure!(
            reload_changes.frozen_worst == 0.0,
            "arm {} reloaded checkpoint moved a frozen tensor",
            spec.name
        );
        if trainable_encoder_tensors > 0 {
            ensure!(
                reload_changes.trainable_worst == restored_changes.trainable_worst,
                "arm {} reloaded trainable deltas disagree with memory",
                spec.name
            );
        }
        checkpoint = json!(path.display().to_string());
        checkpoint_sha256 = json!(file_hash(&path)?);
        neck_snapshot = json!(neck_path.display().to_string());
        neck_snapshot_sha256 = json!(file_hash(&neck_path)?);
        reload_error = json!(error);
        // The reported metrics are the *reloaded* state's, not the in-memory one's: the run
        // claims only what survives a round trip through disk.
        reported = replayed;
    }
    // ------------------------------------------------------------------ report the state
    let per_group = one_per_group(val);
    let deduplicated = setup.evaluate_state(&encoder, &neck, &per_group)?;
    let train_state = setup.evaluate_state(&encoder, &neck, train)?;
    let readout = centroid_readout(&train_state, &reported, setup.classes)?;
    let feature_summary = json!({
        "train_features_mean": mean_feature(&train_state.features),
        "validation_features_mean": mean_feature(&reported.features),
    });
    let report = json!({
        "arm": spec.name,
        "prefixes": spec.prefixes,
        "encoder_state": if trainable_encoder_tensors == 0 { "frozen (TrainableGroups::default())" } else { "partially unfrozen" },
        "trainable_encoder_tensors": trainable_encoder_tensors,
        "trainable_encoder_parameters": encoder.trainable_parameters(),
        "frozen_encoder_parameters": frozen_encoder_parameters,
        "neck_parameters": neck_parameters,
        "neck_lr": spec.neck_lr,
        "backbone_lr": if trainable_encoder_tensors > 0 { json!(spec.backbone_lr) } else { Value::Null },
        "epochs": epochs,
        "updates": epochs * train.len(),
        "history": history,
        "gradient_probes": probes,
        "gradient_probe_summary": {
            "updates": probes.len(),
            "neck_gradient_tensors_per_update": 18,
            "min_neck_gradient_norm": probes.iter().filter_map(|probe| probe["neck_gradient_norm"].as_f64()).fold(f64::INFINITY, f64::min),
            "max_neck_gradient_norm": probes.iter().filter_map(|probe| probe["neck_gradient_norm"].as_f64()).fold(0f64, f64::max),
            "min_neck_parameter_delta_norm": probes.iter().filter_map(|probe| probe["neck_parameter_delta_norm"].as_f64()).fold(f64::INFINITY, f64::min),
            "min_neck_step_lr": probes.iter().filter_map(|probe| probe["neck_step_lr"].as_f64()).fold(f64::INFINITY, f64::min),
            "max_neck_step_lr": probes.iter().filter_map(|probe| probe["neck_step_lr"].as_f64()).fold(0f64, f64::max),
            "backbone_updates_with_gradients": probes.iter().filter(|probe| probe["backbone_gradient_tensors"].as_u64().unwrap_or(0) > 0).count(),
            "min_backbone_gradient_norm": probes.iter().filter_map(|probe| probe["backbone_gradient_norm"].as_f64()).filter(|value| *value > 0.0).fold(f64::INFINITY, f64::min),
            "max_backbone_gradient_norm": probes.iter().filter_map(|probe| probe["backbone_gradient_norm"].as_f64()).fold(0f64, f64::max),
            "min_backbone_parameter_delta_norm": probes.iter().filter_map(|probe| probe["backbone_parameter_delta_norm"].as_f64()).filter(|value| *value > 0.0).fold(f64::INFINITY, f64::min),
        },
        "selected_epoch": selection.epoch,
        "selected_validation_loss": selection.loss,
        "neck_changes": neck_moved,
        "neck_tensors_moved": neck_moved.values().filter(|delta| **delta > 0.0).count(),
        "encoder_changes": restored_changes.per_tensor,
        "encoder_trainable_tensors_changed": restored_changes.moved(),
        "encoder_trainable_tensors_unchanged": restored_changes.unchanged(),
        "encoder_trainable_max_delta": restored_changes.trainable_worst,
        "encoder_frozen_max_delta": restored_changes.frozen_worst,
        "restore_max_error": restore_error,
        "reload_max_error": reload_error,
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "neck_snapshot": neck_snapshot,
        "neck_snapshot_sha256": neck_snapshot_sha256,
        "retained_checkpoints": usize::from(persistence),
        "validation": {
            "loss": reported.loss(),
            "parts": reported.mean_parts(),
            "detection": reported.detection(),
            "oracle_centres": reported.oracle(),
            "image_level": reported.image_level(setup.classes),
            "threshold_sweep": reported.threshold_sweep(&setup.device)?,
            "clipped_boxes": reported.clipped,
            "collisions": reported.collisions,
        },
        "validation_one_per_group": {
            "samples": per_group.len(),
            "groups": per_group.iter().map(|sample| sample.group.clone()).collect::<BTreeSet<_>>(),
            "detection": deduplicated.detection(),
            "oracle_centres": deduplicated.oracle(),
            "image_level": deduplicated.image_level(setup.classes),
        },
        "train": {
            "loss": train_state.loss(),
            "detection": train_state.detection(),
            "oracle_centres": train_state.oracle(),
            "image_level": train_state.image_level(setup.classes),
        },
        "classification": readout,
        "feature_summary": feature_summary,
        "seconds": tick.elapsed().as_secs_f64(),
        "peak_rss_kib_so_far": memory_kib("VmHWM:"),
    });
    Ok(report)
}

fn mean_feature(features: &[Vec<f32>]) -> Option<f64> {
    if features.is_empty() {
        return None;
    }
    let total: f64 = features
        .iter()
        .flat_map(|feature| feature.iter())
        .map(|value| f64::from(*value))
        .sum();
    Some(total / (features.len() * features[0].len()) as f64)
}

// ---------------------------------------------------------------------------------------------
// modes
// ---------------------------------------------------------------------------------------------

fn arm_specs(neck_lr: f64) -> Vec<ArmSpec> {
    vec![
        ArmSpec {
            name: "frozen",
            prefixes: Vec::new(),
            neck_lr,
            backbone_lr: 0.0,
        },
        ArmSpec {
            name: "top11",
            prefixes: vec!["top_11/".to_owned()],
            neck_lr,
            // Declared rule, fixed before the study and never tuned on the study's validation
            // split: the frozen arm's calibration picks the neck rate, and the backbone runs at
            // one hundredth of it. This is the only relationship needed, and it keeps
            // the two arms' *relative* step sizes identical to that rule.
            backbone_lr: neck_lr / 100.0,
        },
    ]
}

/// `probe`: path integration, gradient presence, and the target-geometry round trip.
fn probe_mode(setup: &Setup, dataset: &Dataset, out: &Path) -> Result<Value> {
    let started = Instant::now();
    let train = dataset.split("train");
    let validation = dataset.split("validation");
    let frozen =
        Encoder::<B>::from_checkpoint(setup.checkpoint, &setup.device, TrainableGroups::default())?;
    let neck = NeckParams::<B>::from_checkpoint(setup.checkpoint, &setup.device)?;
    ensure!(
        frozen.weights.len() == 417,
        "the encoder holds 417 tensors, found {}",
        frozen.weights.len()
    );
    let sample = *train.first().context("empty train split")?;
    let pass = setup.pass(&frozen, &neck, sample)?;
    let shapes = json!({
        "e": pass.e.dims(),
        "d": pass.d.dims(),
        "raw": pass.raw.dims(),
    });
    ensure!(
        pass.e.dims() == [1, 4, FEATURE_CHANNELS],
        "encoder output {:?}",
        pass.e.dims()
    );
    ensure!(
        pass.d.dims() == [1, 128, GRID, GRID],
        "neck output {:?}",
        pass.d.dims()
    );
    ensure!(
        pass.raw.dims() == [1, GRID, GRID, CHANNELS],
        "raw output {:?}",
        pass.raw.dims()
    );
    // Contract §1: `E` from forward and from forward_dense must be bit-identical.
    let e_plain = frozen.forward(setup.image(sample), setup.shape[2], setup.shape[3])?;
    let dense_identity = max_delta(&values(e_plain)?, &values(pass.e.clone())?)?;
    ensure!(
        dense_identity == 0.0,
        "forward_dense E differs from forward E by {dense_identity:e}"
    );
    let targets = setup.targets(sample)?;
    ensure!(
        targets.total_positives() == 1 && targets.collisions == 0 && targets.clipped == 0,
        "one object box must produce exactly one unclipped positive"
    );
    let (loss, parts) = detection_loss(pass.raw, &targets, &setup.config)?;
    let loss_value = scalar(loss.clone())?;
    ensure!(loss_value.is_finite(), "probe loss is not finite");
    let grads = loss.backward();
    // Neck and head: all eighteen, with their norms.
    let neck_norms = neck_gradient_norms(&neck, &grads)?;
    ensure!(neck_norms.len() == 18, "eighteen neck gradients");
    ensure!(
        neck_norms.values().all(|norm| *norm > 0.0),
        "every neck/head tensor must carry a non-zero gradient"
    );
    // Frozen encoder: no trainable leaf, so no gradient may exist anywhere in it.
    let frozen_with_gradient = frozen
        .weights
        .iter()
        .filter(|(_, tensor)| tensor.grad(&grads).is_some())
        .count();
    ensure!(
        frozen_with_gradient == 0,
        "a frozen encoder tensor received a gradient"
    );
    // Unfrozen encoder: `top_11/` must reach every one of its tensors through the same graph.
    let open = Encoder::<B>::from_checkpoint(
        setup.checkpoint,
        &setup.device,
        TrainableGroups {
            prefixes: vec!["top_11/".to_owned()],
        },
    )?;
    let open_targets = open
        .weights
        .keys()
        .filter(|name| open.groups.matches(name))
        .count();
    ensure!(open_targets > 0, "top_11/ matches no encoder tensor");
    let open_pass = setup.pass(&open, &neck, sample)?;
    let (open_loss, _) = detection_loss(open_pass.raw, &targets, &setup.config)?;
    let open_grads = open_loss.backward();
    let (open_norm, open_present, open_expected, open_norms) =
        encoder_gradient_norm(&open, &open_grads)?;
    ensure!(
        open_present == open_expected && open_expected == open_targets,
        "unfrozen gradients on {open_present} of {open_targets} tensors"
    );
    ensure!(open_norm > 0.0, "zero unfrozen encoder gradient norm");
    // Target geometry: original pixels -> letterbox -> stride-8 grid -> raw -> decode.
    let mut round_trip = Vec::new();
    let mut worst_canvas = 0f64;
    let mut worst_pixels = 0f64;
    let mut worst_iou = 1f64;
    let mut worst_cell_centre = 0f64;
    for sample in train.iter().chain(validation.iter()) {
        let targets = setup.targets(sample)?;
        let raw = target_raw(&targets, &setup.device)?;
        let decoded = decode_with_confidence::<B>(raw, 0.5, 1.0)?;
        ensure!(
            targets.object_centres.len() == 1,
            "sample {} must have one object positive",
            sample.id
        );
        let flat = targets.object_centres[0];
        let cell = [flat / GRID, flat % GRID];
        let found = decoded
            .iter()
            .find(|candidate| candidate.cell == cell)
            .with_context(|| format!("sample {}: no decoded box at cell {cell:?}", sample.id))?;
        let truth = truth_boxes(sample, &setup.geometry)?;
        let original = truth[0].canvas_box;
        let error = max_delta(&found.canvas_box, &original)?;
        let iou = paramend::intersection_over_union(found.canvas_box, original);
        // What the assignment alone costs: the same box placed at the cell centre instead of
        // at the offset target, i.e. what an offset-free decode would return.
        let half_width = (original[2] - original[0]) / 2.0;
        let half_height = (original[3] - original[1]) / 2.0;
        let centred = [
            (cell[1] as f32 + 0.5) / GRID as f32 - half_width,
            (cell[0] as f32 + 0.5) / GRID as f32 - half_height,
            (cell[1] as f32 + 0.5) / GRID as f32 + half_width,
            (cell[0] as f32 + 0.5) / GRID as f32 + half_height,
        ];
        let centred_error = max_delta(&centred, &original)?;
        worst_canvas = worst_canvas.max(error);
        worst_pixels = worst_pixels.max(error * CANVAS as f64);
        worst_iou = worst_iou.min(f64::from(iou));
        worst_cell_centre = worst_cell_centre.max(centred_error);
        round_trip.push(json!({
            "id": sample.id,
            "split": sample.split,
            "pixel_box": sample.box_xyxy_pixels,
            "canvas_box": original,
            "grid_cell": cell,
            "decoded": found.canvas_box,
            "max_abs_error_canvas_fraction": error,
            "max_abs_error_pixels": error * CANVAS as f64,
            "iou": iou,
            "cell_centre_max_abs_error_canvas_fraction": centred_error,
        }));
    }
    ensure!(
        worst_canvas < 1e-5,
        "target round trip error {worst_canvas:e} exceeds f32 noise"
    );
    let report = json!({
        "mode": "probe",
        "sample": sample.id,
        "shapes": shapes,
        "forward_dense_matches_forward_max_delta": dense_identity,
        "targets": {
            "object_positives": targets.object_centres.len(),
            "text_positives": targets.text_centres.len(),
            "collisions": targets.collisions,
            "clipped": targets.clipped,
            "grid": targets.grid,
            "valid_extent": targets.valid_extent,
        },
        "loss": {"total": parts.total, "focal": parts.focal, "size": parts.size, "offset": parts.offset},
        "gradients": {
            "frozen_encoder_trainable_tensors": 0,
            "frozen_encoder_tensors_with_gradient": frozen_with_gradient,
            "neck_gradient_tensors": neck_norms.len(),
            "neck_gradient_norms": neck_norms,
            "unfrozen_prefix": "top_11/",
            "unfrozen_encoder_tensors": open_targets,
            "unfrozen_encoder_tensors_with_gradient": open_present,
            "unfrozen_encoder_expected": open_expected,
            "unfrozen_encoder_gradient_norm": open_norm,
            "unfrozen_encoder_gradient_norms": open_norms,
        },
        "target_round_trip": {
            "samples": round_trip.len(),
            "max_abs_error_canvas_fraction": worst_canvas,
            "max_abs_error_pixels": worst_pixels,
            "min_iou": worst_iou,
            "cell_centre_max_abs_error_canvas_fraction": worst_cell_centre,
            "per_sample": round_trip,
        },
        "neck_parameters": neck.elements(),
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
        // Derived, not asserted: every constituent is a measured quantity above, so this
        // flag cannot read true for a run whose checks failed. (An unconditional literal
        "passed": dense_identity == 0.0
            && worst_canvas < 1e-5
            && frozen_with_gradient == 0
            && open_present == open_expected
            && open_expected == open_targets
            && neck_norms.iter().all(|(_, norm)| norm.is_finite())
            && parts.total.is_finite(),
    });
    atomic_json(&out.join("probe.json"), &report)?;
    Ok(report)
}

/// One image per group: the honest sample size of a group-determined task.
fn one_per_group<'a>(samples: &[&'a Sample]) -> Vec<&'a Sample> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut out = Vec::new();
    for sample in samples {
        if seen.insert(sample.group.as_str()) {
            out.push(*sample);
        }
    }
    out
}

/// The raw tensor a perfect detector would emit for these targets: the assignment's own box
/// (size and offset) at the assigned cell, with a loud centre logit, and quiet everywhere else.
fn target_raw(
    targets: &DetectionTargets<B>,
    device: &<B as Backend>::Device,
) -> Result<Tensor<B, 4>> {
    let [height, width] = targets.grid;
    ensure!(
        height == GRID && width == GRID,
        "targets are not on the stride-8 grid"
    );
    let mask = values(targets.positive_mask.clone())?;
    let sizes = values(targets.width_height.clone())?;
    let offsets = values(targets.offsets.clone())?;
    let mut raw = vec![0f32; GRID * GRID * CHANNELS];
    for flat in 0..GRID * GRID {
        let base = flat * CHANNELS;
        raw[base] = QUIET_LOGIT;
        raw[base + 1] = QUIET_LOGIT;
    }
    for &flat in targets.centres(BoxKind::Object) {
        ensure!(mask[flat] == 1.0, "object positive mask");
        let base = flat * CHANNELS;
        raw[base] = LOUD_LOGIT;
        raw[base + 2] = sizes[flat];
        raw[base + 3] = sizes[GRID * GRID + flat];
        raw[base + 6] = offsets[flat];
        raw[base + 7] = offsets[GRID * GRID + flat];
    }
    Ok(Tensor::from_data(
        TensorData::new(raw, [1, GRID, GRID, CHANNELS]),
        device,
    ))
}

/// `timing`: where a single integrated update spends its time, so the run's build choice is a
/// measured decision instead of a guess.
fn timing_mode(setup: &Setup, dataset: &Dataset, out: &Path, repeats: usize) -> Result<Value> {
    ensure!((1..=20).contains(&repeats), "invalid repeat count");
    let train = dataset.split("train");
    let sample = *train.first().context("empty train split")?;
    let targets = setup.targets(sample)?;
    let encoder =
        Encoder::<B>::from_checkpoint(setup.checkpoint, &setup.device, TrainableGroups::default())?;
    let mut neck = NeckParams::<B>::from_checkpoint(setup.checkpoint, &setup.device)?;
    let [_, _, height, width] = setup.shape;
    let mut rows = Vec::new();
    for _ in 0..repeats {
        let forward = Instant::now();
        let (e, s16, s8) = encoder.forward_dense(setup.image(sample), height, width)?;
        let forward_seconds = forward.elapsed().as_secs_f64();
        let mask16 = spatial_mask::<B>(height, width, height, width, 16, &setup.device);
        let mask8 = spatial_mask::<B>(height, width, height, width, 8, &setup.device);
        let neck_clock = Instant::now();
        let d = mirage_neck::<B>(e, s16, s8, mask16, mask8, &neck)?;
        let neck_seconds = neck_clock.elapsed().as_secs_f64();
        let head_clock = Instant::now();
        let raw = mirage_detection_head::<B>(d, &neck)?;
        let head_seconds = head_clock.elapsed().as_secs_f64();
        let loss_clock = Instant::now();
        let (loss, _) = detection_loss(raw, &targets, &setup.config)?;
        let loss_seconds = loss_clock.elapsed().as_secs_f64();
        let backward_clock = Instant::now();
        let grads = loss.backward();
        let backward_seconds = backward_clock.elapsed().as_secs_f64();
        let step_clock = Instant::now();
        neck.step_sgd(&grads, 1e-4)?;
        let step_seconds = step_clock.elapsed().as_secs_f64();
        rows.push(json!({
            "forward_dense": forward_seconds,
            "neck": neck_seconds,
            "head": head_seconds,
            "loss": loss_seconds,
            "backward": backward_seconds,
            "neck_step": step_seconds,
            "total": forward_seconds + neck_seconds + head_seconds + loss_seconds + backward_seconds + step_seconds,
        }));
    }
    let mean = |field: &str| -> f64 {
        rows.iter()
            .filter_map(|row| row[field].as_f64())
            .sum::<f64>()
            / rows.len() as f64
    };
    let report = json!({
        "mode": "timing",
        "repeats": repeats,
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "mean_seconds": {
            "forward_dense": mean("forward_dense"),
            "neck": mean("neck"),
            "head": mean("head"),
            "loss": mean("loss"),
            "backward": mean("backward"),
            "neck_step": mean("neck_step"),
            "total": mean("total"),
        },
        "runs": rows,
    });
    atomic_json(&out.join("timing.json"), &report)?;
    Ok(report)
}

/// `calibrate`: the frozen arm on a development split carved out of `train`.
fn calibrate_mode(
    setup: &Setup,
    dataset: &Dataset,
    out: &Path,
    epochs: usize,
    seed: u64,
    candidates: &[f64],
) -> Result<Value> {
    let train = dataset.split("train");
    let groups = train
        .iter()
        .map(|sample| sample.group.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    ensure!(
        groups.len() >= 4,
        "a development split needs at least four training groups"
    );
    let dev_groups = groups.len() * 2 / 3;
    let (development, holdout): (BTreeSet<_>, BTreeSet<_>) = groups.iter().enumerate().fold(
        (BTreeSet::new(), BTreeSet::new()),
        |(mut a, mut b), (index, group)| {
            if index < dev_groups {
                a.insert(group.clone());
            } else {
                b.insert(group.clone());
            }
            (a, b)
        },
    );
    let dev_train = train
        .iter()
        .copied()
        .filter(|sample| development.contains(&sample.group))
        .collect::<Vec<_>>();
    let dev_val = train
        .iter()
        .copied()
        .filter(|sample| holdout.contains(&sample.group))
        .collect::<Vec<_>>();
    ensure!(
        !dev_train.is_empty() && !dev_val.is_empty(),
        "empty development split"
    );
    let frozen =
        Encoder::<B>::from_checkpoint(setup.checkpoint, &setup.device, TrainableGroups::default())?;
    let neck = NeckParams::<B>::from_checkpoint(setup.checkpoint, &setup.device)?;
    let baseline = setup.evaluate_state(&frozen, &neck, &dev_val)?;
    drop(frozen);
    drop(neck);
    let mut rows = Vec::new();
    for &candidate in candidates {
        let spec = ArmSpec {
            name: "calibration",
            prefixes: Vec::new(),
            neck_lr: candidate,
            backbone_lr: 0.0,
        };
        let report = train_arm(
            setup,
            &spec,
            &dev_train,
            &dev_val,
            &baseline,
            &Budget {
                epochs,
                seed,
                persistence: false,
            },
            out,
        )?;
        rows.push(json!({
            "neck_lr": candidate,
            "selected_epoch": report["selected_epoch"],
            "selected_development_loss": report["selected_validation_loss"],
            "development_loss_history": report["history"].as_array().map(|rows| rows.iter().map(|row| row["validation_loss"].clone()).collect::<Vec<_>>()),
            "final_development_detection": report["validation"]["detection"],
            "final_development_oracle": report["validation"]["oracle_centres"],
            "neck_tensors_moved": report["neck_tensors_moved"],
        }));
    }
    let winner = rows
        .iter()
        .filter_map(|row| {
            Some((
                row["neck_lr"].as_f64()?,
                row["selected_development_loss"].as_f64()?,
            ))
        })
        .fold(None::<(f64, f64)>, |best, (lr, loss)| match best {
            Some((_, current)) if current <= loss => best,
            _ => Some((lr, loss)),
        })
        .context("calibration produced no candidate")?;
    let report = json!({
        "mode": "calibrate",
        "rule": "lowest development-split validation detection loss over the declared grid; the study's validation split is never read here",
        "grid": candidates,
        "epochs": epochs,
        "seed": seed,
        "batch_size": 1,
        "development_train": {
            "groups": dev_train.iter().map(|sample| sample.group.clone()).collect::<BTreeSet<_>>(),
            "samples": dev_train.len(),
            "ids": dev_train.iter().map(|sample| &sample.id).collect::<Vec<_>>(),
        },
        "development_holdout": {
            "groups": dev_val.iter().map(|sample| sample.group.clone()).collect::<BTreeSet<_>>(),
            "samples": dev_val.len(),
            "ids": dev_val.iter().map(|sample| &sample.id).collect::<Vec<_>>(),
        },
        "baseline_development_loss": baseline.loss(),
        "candidates": rows,
        "selected_neck_lr": winner.0,
        "selected_backbone_lr": winner.0 / 100.0,
        "backbone_rule": "backbone learning rate = selected neck learning rate / 100, fixed before the study",
        "peak_rss_kib": memory_kib("VmHWM:"),
    });
    atomic_json(&out.join("calibration.json"), &report)?;
    Ok(report)
}

/// `study`: BASE plus both arms, matched budgets, one selected checkpoint each.
fn study_mode(
    setup: &Setup,
    dataset: &Dataset,
    out: &Path,
    neck_lr: f64,
    epochs: usize,
    seed: u64,
) -> Result<Value> {
    let started = Instant::now();
    let train = dataset.split("train");
    let validation = dataset.split("validation");
    let classes = dataset.classes.len();
    // ------------------------------------------------------------------ BASE, no training
    let base_encoder =
        Encoder::<B>::from_checkpoint(setup.checkpoint, &setup.device, TrainableGroups::default())?;
    let base_neck = NeckParams::<B>::from_checkpoint(setup.checkpoint, &setup.device)?;
    let base_validation = setup.evaluate_state(&base_encoder, &base_neck, &validation)?;
    let base_train = setup.evaluate_state(&base_encoder, &base_neck, &train)?;
    let base_per_group = one_per_group(&validation);
    let base_deduplicated = setup.evaluate_state(&base_encoder, &base_neck, &base_per_group)?;
    let base = json!({
        "arm": "base",
        "encoder_state": "frozen, untrained",
        "neck_state": "checkpoint values, untrained",
        "training_steps": 0,
        "validation": {
            "loss": base_validation.loss(),
            "parts": base_validation.mean_parts(),
            "detection": base_validation.detection(),
            "oracle_centres": base_validation.oracle(),
            "image_level": base_validation.image_level(classes),
            "threshold_sweep": base_validation.threshold_sweep(&setup.device)?,
        },
        "validation_one_per_group": {
            "samples": base_per_group.len(),
            "detection": base_deduplicated.detection(),
            "oracle_centres": base_deduplicated.oracle(),
            "image_level": base_deduplicated.image_level(classes),
        },
        "train": {
            "loss": base_train.loss(),
            "detection": base_train.detection(),
            "oracle_centres": base_train.oracle(),
            "image_level": base_train.image_level(classes),
        },
        "classification": centroid_readout(&base_train, &base_validation, classes)?,
    });
    drop(base_encoder);
    drop(base_neck);
    drop(base_train);
    // ------------------------------------------------------------------ both arms
    let mut arms = Vec::new();
    for spec in arm_specs(neck_lr) {
        let encoder = Encoder::<B>::from_checkpoint(
            setup.checkpoint,
            &setup.device,
            TrainableGroups {
                prefixes: spec.prefixes.clone(),
            },
        )?;
        let neck = NeckParams::<B>::from_checkpoint(setup.checkpoint, &setup.device)?;
        // The arm's own epoch-0 baseline is the study BASE measurement: same checkpoint, same
        // samples, same config. Asserting equality keeps selection honest at epoch 0.
        let arm_baseline = setup.evaluate_state(&encoder, &neck, &validation)?;
        ensure!(
            arm_baseline.loss() == base_validation.loss(),
            "arm {} baseline disagrees with BASE",
            spec.name
        );
        drop(encoder);
        drop(neck);
        arms.push(train_arm(
            setup,
            &spec,
            &train,
            &validation,
            &arm_baseline,
            &Budget {
                epochs,
                seed,
                persistence: true,
            },
            out,
        )?);
    }
    let protocol = json!({
        "checkpoint": setup.checkpoint.display().to_string(),
        "checkpoint_sha256": file_hash(setup.checkpoint)?,
        "dataset": setup.dataset.display().to_string(),
        "dataset_sha256": file_hash(setup.dataset)?,
        "dataset_protocol": dataset.protocol,
        "classes": dataset.classes.clone(),
        "image_shape": dataset.image_shape,
        "canvas": CANVAS,
        "grid": GRID,
        "stride": CANVAS / GRID,
        "train_samples": train.len(),
        "validation_samples": validation.len(),
        "train_groups": dataset.groups("train"),
        "validation_groups": dataset.groups("validation"),
        "train_unique_boxes": dataset.unique_boxes("train"),
        "validation_unique_boxes": dataset.unique_boxes("validation"),
        "batch_size": 1,
        "batch_size_reason": "neck/raw_head/detection_loss are batch-1 by contract; one update per sample",
        "epochs": epochs,
        "updates_per_arm": epochs * train.len(),
        "seed": seed,
        "batch_order": "ChaCha8Rng(seed + epoch) shuffle of the identical train list, shared by both arms",
        "neck_lr": neck_lr,
        "backbone_lr": neck_lr / 100.0,
        "backbone_lr_rule": "selected neck learning rate / 100 (declared before the study, from the frozen arm's development-split calibration)",
        "optimizer": "plain SGD with explicit leaf renewal (Encoder::step_sgd, NeckParams::step_sgd)",
        "gradient_normalisation": "per-step, per-group global L2 norm clipped to 1 before the step: lr_effective = lr / max(||g||, 1)",
        "selection_metric": "validation detection loss (mean of detection_loss over the 18 validation samples)",
        "selection_rule": "lowest validation detection loss; epoch 0 competes, so a run that learns nothing selects the untouched state",
        "retained_checkpoints_per_arm": 1,
        "detection_config": {
            "object_weight": setup.config.object_weight,
            "text_weight": setup.config.text_weight,
            "size_weight": setup.config.size_weight,
            "offset_weight": setup.config.offset_weight,
            "focal_alpha": setup.config.focal_alpha,
            "focal_gamma": setup.config.focal_gamma,
            "iou_threshold": setup.config.iou_threshold,
        },
        "operating_confidence": OPERATING_CONFIDENCE,
        "report_iou": REPORT_IOU,
        "loss_design": "owner's historical design (centre-cell assignment, sigmoid focal + smooth-L1), not the public Mirage objective",
        "driver_sha256": hash(include_bytes!("detection_train.rs")),
        "neck_source_sha256": hash(include_bytes!("../src/neck.rs")),
        "detection_source_sha256": hash(include_bytes!("../src/detection.rs")),
    });
    let all_reload_exact = arms.iter().all(|arm| arm["reload_max_error"] == 0.0);
    let frozen_untouched = arms
        .iter()
        .all(|arm| arm["encoder_frozen_max_delta"] == 0.0);
    let neck_fully_moved = arms
        .iter()
        .all(|arm| arm["neck_tensors_moved"].as_u64() == Some(18));
    let gradients_every_update = arms.iter().all(|arm| {
        let expected_backbone = arm["trainable_encoder_tensors"].as_u64().unwrap_or(0);
        arm["gradient_probes"].as_array().is_some_and(|probes| {
            probes.len() == epochs * train.len()
                && probes.iter().all(|probe| {
                    probe["neck_gradient_tensors"].as_u64() == Some(18)
                        && probe["backbone_gradient_tensors"].as_u64() == Some(expected_backbone)
                })
        })
    });
    let report = json!({
        "mode": "study",
        "protocol": protocol,
        "base": base,
        "arms": arms,
        "comparison": {
            "budget": {
                "epochs": epochs,
                "updates_per_arm": epochs * train.len(),
                "batch_size": 1,
                "same_batch_order": true,
                "selection_metric": "validation detection loss",
            },
            "verification": {
                "reload_max_error_zero": all_reload_exact,
                "frozen_encoder_untouched": frozen_untouched,
                "all_eighteen_neck_tensors_moved": neck_fully_moved,
                "gradients_present_every_update": gradients_every_update,
            },
        },
        "limitations": [
            "12 unique training boxes and 6 unique validation boxes: the box is group-determined, so the effective sample size of the localization task is group count, not image count",
            "the detection head has no class channel; detection learns where the object is, never which class",
            "the validation split is used for checkpoint selection and for reporting, so no metric here is an untouched test estimate",
            "synthetic 64x64 procedural shapes: no UI-detection or real-world quality claim",
        ],
        "seconds": started.elapsed().as_secs_f64(),
        "peak_rss_kib": memory_kib("VmHWM:"),
        "passed": all_reload_exact && frozen_untouched && neck_fully_moved && gradients_every_update,
    });
    atomic_json(&out.join("study.json"), &report)?;
    Ok(report)
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(
        args.len() >= 5,
        "usage: detection_train CHECKPOINT DATASET OUTDIR MODE [NECK_LR|EPOCHS] [EPOCHS|SEED] [SEED]\n\
         MODE is probe, timing, calibrate or study"
    );
    let checkpoint = PathBuf::from(&args[1]);
    let dataset_path = PathBuf::from(&args[2]);
    let out = PathBuf::from(&args[3]);
    let mode = args[4].as_str();
    ensure!(
        matches!(mode, "probe" | "timing" | "calibrate" | "study"),
        "unknown mode {mode}"
    );
    ensure!(
        checkpoint.is_file(),
        "checkpoint {} missing",
        checkpoint.display()
    );
    ensure!(
        dataset_path.is_file(),
        "dataset {} missing",
        dataset_path.display()
    );
    fs::create_dir_all(&out)?;
    let dataset = load_dataset(&dataset_path)?;
    let geometry = preprocess_geometry([CANVAS, CANVAS])?;
    ensure!(
        geometry.width == 512
            && geometry.height == 512
            && geometry.ratio == 8.0
            && geometry.source_width == CANVAS
            && geometry.source_height == CANVAS,
        "the 64x64 source must letterbox to the full 512 canvas: {geometry:?}"
    );
    let setup = Setup {
        checkpoint: checkpoint.as_path(),
        dataset: dataset_path.as_path(),
        shape: dataset.image_shape,
        geometry,
        config: DetectionConfig::default(),
        classes: dataset.classes.len(),
        device: Default::default(),
    };
    let report = match mode {
        "probe" => probe_mode(&setup, &dataset, &out)?,
        "timing" => {
            let repeats = parse_arg::<usize>(&args, 5)?.unwrap_or(3);
            timing_mode(&setup, &dataset, &out, repeats)?
        }
        "calibrate" => {
            let epochs = parse_arg::<usize>(&args, 5)?.unwrap_or(2);
            ensure!((1..=10).contains(&epochs), "invalid calibration budget");
            let seed = parse_arg::<u64>(&args, 6)?.unwrap_or(42);
            calibrate_mode(&setup, &dataset, &out, epochs, seed, &[3e-3, 1e-2, 3e-2])?
        }
        _ => {
            let neck_lr = parse_arg::<f64>(&args, 5)?
                .context("study mode needs the calibrated neck learning rate")?;
            ensure!(
                neck_lr.is_finite() && neck_lr > 0.0 && neck_lr <= 1.0,
                "invalid neck learning rate"
            );
            let epochs = parse_arg::<usize>(&args, 6)?.unwrap_or(6);
            ensure!((1..=20).contains(&epochs), "invalid training budget");
            let seed = parse_arg::<u64>(&args, 7)?.unwrap_or(42);
            study_mode(&setup, &dataset, &out, neck_lr, epochs, seed)?
        }
    };
    println!("{}", serde_json::to_string_pretty(&summary(&report))?);
    Ok(())
}

/// A short console summary, so a run's log carries the outcome without opening the JSON.
fn summary(report: &Value) -> Value {
    let mode = report["mode"].as_str().unwrap_or("unknown");
    match mode {
        "timing" => json!({
            "mode": mode,
            "profile": report["profile"],
            "mean_seconds": report["mean_seconds"],
        }),
        "probe" => json!({
            "mode": mode,
            "sample": report["sample"],
            "shapes": report["shapes"],
            "forward_dense_matches_forward_max_delta": report["forward_dense_matches_forward_max_delta"],
            "loss": report["loss"],
            "neck_gradient_tensors": report["gradients"]["neck_gradient_tensors"],
            "frozen_encoder_tensors_with_gradient": report["gradients"]["frozen_encoder_tensors_with_gradient"],
            "unfrozen_encoder_tensors_with_gradient": report["gradients"]["unfrozen_encoder_tensors_with_gradient"],
            "target_round_trip_max_error_canvas_fraction": report["target_round_trip"]["max_abs_error_canvas_fraction"],
            "target_round_trip_max_error_pixels": report["target_round_trip"]["max_abs_error_pixels"],
            "target_round_trip_min_iou": report["target_round_trip"]["min_iou"],
            "passed": report["passed"],
        }),
        "calibrate" => json!({
            "mode": mode,
            "grid": report["grid"],
            "selected_neck_lr": report["selected_neck_lr"],
            "candidates": report["candidates"].as_array().map(|rows| rows.iter().map(|row| json!({
                "neck_lr": row["neck_lr"],
                "selected_epoch": row["selected_epoch"],
                "selected_development_loss": row["selected_development_loss"],
                "development_loss_history": row["development_loss_history"],
            })).collect::<Vec<_>>()),
        }),
        _ => json!({
            "mode": mode,
            "verification": report["comparison"]["verification"],
            "base_validation": {
                "loss": report["base"]["validation"]["loss"],
                "detection": report["base"]["validation"]["detection"]["pooled"],
                "accuracy": report["base"]["classification"]["accuracy"],
            },
            "arms": report["arms"].as_array().map(|arms| arms.iter().map(|arm| json!({
                "arm": arm["arm"],
                "selected_epoch": arm["selected_epoch"],
                "validation_loss": arm["validation"]["loss"],
                "pooled": arm["validation"]["detection"]["pooled"],
                "object": arm["validation"]["detection"]["object"],
                "oracle_pooled": arm["validation"]["oracle_centres"]["pooled"],
                "accuracy": arm["classification"]["accuracy"],
                "neck_tensors_moved": arm["neck_tensors_moved"],
                "encoder_trainable_tensors_changed": arm["encoder_trainable_tensors_changed"],
                "reload_max_error": arm["reload_max_error"],
                "checkpoint": arm["checkpoint"],
                "seconds": arm["seconds"],
            })).collect::<Vec<_>>()),
            "seconds": report["seconds"],
            "peak_rss_kib": report["peak_rss_kib"],
            "passed": report["passed"],
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_(box_: [f32; 4]) -> DetectedBox {
        DetectedBox {
            canvas_box: box_,
            score: 1.0,
            kind: BoxKind::Object,
            cell: [0, 0],
        }
    }

    #[test]
    fn decode_at_is_the_frozen_formula_and_clamps_nothing() -> Result<()> {
        // Row 2, column 3, 8x8 grid: a width of 2 and a height of 1 grid units centred at
        // (3.25, 2.75) must decode to the same canvas-fraction box the contract describes.
        let mut raw = vec![0f32; GRID * GRID * CHANNELS];
        let base = (2 * GRID + 3) * CHANNELS;
        raw[base] = 4.0;
        raw[base + 2] = 2.0;
        raw[base + 3] = 1.0;
        raw[base + 6] = 0.25;
        raw[base + 7] = 0.75;
        let decoded = decode_at(&raw, 2, 3, BoxKind::Object);
        let expected = [2.25 / 8.0, 2.25 / 8.0, 4.25 / 8.0, 3.25 / 8.0];
        assert!(max_delta(&decoded.canvas_box, &expected)? < 1e-7);
        assert_eq!(decoded.cell, [2, 3]);
        assert!((decoded.score - sigmoid(4.0)).abs() < 1e-7);
        Ok(())
    }

    #[test]
    fn detection_report_separates_kinds_and_scores_a_perfect_prediction() -> Result<()> {
        let truth = vec![box_([0.25, 0.25, 0.5, 0.5])];
        let perfect = detection_report(&truth, &truth);
        assert_eq!(perfect["pooled"]["precision"], json!(1.0));
        assert_eq!(perfect["pooled"]["recall"], json!(1.0));
        assert_eq!(perfect["pooled"]["map"], json!(1.0));
        assert_eq!(perfect["text"]["truth"], json!(0));
        assert_eq!(perfect["text"]["average_precision"], json!(0.0));
        let missed = detection_report(&[], &truth);
        assert_eq!(missed["pooled"]["recall"], json!(0.0));
        assert_eq!(missed["pooled"]["false_negatives"], json!(1));
        let disjoint = detection_report(&[box_([0.75, 0.75, 0.9, 0.9])], &truth);
        assert_eq!(disjoint["pooled"]["true_positives"], json!(0));
        Ok(())
    }

    #[test]
    fn centroid_readout_is_fitted_on_train_and_scores_separable_features() -> Result<()> {
        let train = StateEvaluation {
            features: vec![
                vec![0.0, 0.0],
                vec![0.1, 0.0],
                vec![5.0, 5.0],
                vec![5.1, 5.0],
            ],
            labels: vec![0, 0, 1, 1],
            ..Default::default()
        };
        let eval = StateEvaluation {
            features: vec![vec![0.05, 0.05], vec![4.9, 5.0]],
            labels: vec![0, 1],
            ..Default::default()
        };
        let report = centroid_readout(&train, &eval, 2)?;
        assert_eq!(report["accuracy"], json!(1.0));
        assert_eq!(report["confusion"], json!([[1, 0], [0, 1]]));
        assert_eq!(report["per_class"][1]["support"], json!(1));
        Ok(())
    }
}
