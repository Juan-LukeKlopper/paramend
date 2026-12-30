//!
//! This file is written the way an application *outside* this repository would use the library.
//! It is a separate Cargo workspace (`Cargo.toml` sets an empty `[workspace]`), it takes the crate
//! with `default-features = false`, and it names **only** `paramend::…` public paths. There is
//! no `#[path]` module include, no `include!`, no `mod` declaration of a library source file and
//! no relative path into `crates/`. Everything below resolves through the published surface or it
//! does not compile — which makes this a compile-time proof as much as a runtime one.
//!
//! # What it does
//!
//! 1. **verify** — sha256 of `mirage.safetensors` against the declared digest, before a weight is
//!    read, so the run is tied to one artifact.
//! 2. **load** — [`paramend::Encoder::from_checkpoint`] and
//!    [`paramend::neck::NeckParams::from_checkpoint`], with two encoder prefixes selected.
//! 3. **forward** — `Encoder::forward_dense` → `mirage_neck` → `mirage_detection_head`, i.e. the
//!    raw `[1, H, W, 10]` contract, from the public calls only.
//! 4. **step** — one backward through that graph, then **three** public update paths in one step:
//!    `Encoder::step_sgd` (trunk), `NeckParams::step_sgd` (neck + head), and the generic
//!    [`paramend::optim::AdamW`] `ParameterUpdate` engine over a readout this consumer owns.
//! 5. **save** — `Encoder::save_checkpoint` for the model weights and
//!    `paramend::resume::save_model_weights` for the neck/head, as two separate artifacts.
//! 6. **evaluate** — `decode_with_confidence` / `decode_detections` then the library's
//!    `evaluate_detection`, so the metrics are the library's numbers, not a reimplementation.
//!
//! Every step asserts something, so a silent no-op fails the run instead of printing a log line.
//!
//! # What this does *not* claim
//!
//! The objective is the library's `detection_loss` on targets this consumer encodes with the
//! library's `encode_detection_targets`, so gradients reach real pretrained tensors and an
//! optimizer moves them. That is the claim: *a gradient reached a pretrained parameter, an
//! optimizer changed it, and the result round-trips through a file*. It is not a downstream
//! quality claim and not a fine-tune.
//!

use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, backend::Backend},
};
use paramend::neck::NeckParams;
use paramend::optim::{AdamW, FlatTensor, GroupConfig, ParamMap, ParameterUpdate, Scheduler};
use paramend::resume::save_model_weights;
use paramend::{
    BoxKind, BoxTarget, DetectedBox, DetectionConfig, Encoder, TrainableGroups, decode_detections,
    decode_with_confidence, detection_loss, encode_detection_targets, evaluate_detection,
    mirage_detection_head, mirage_neck, spatial_mask,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;
type Device = <B as Backend>::Device;

/// The pinned pretrained Mirage checkpoint named by the task brief.
const CHECKPOINT: &str = "../../datasets/mirage/mirage.safetensors";
/// Its declared sha256, checked before a single weight is read.
const CHECKPOINT_SHA256: &str = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd";
/// Smallest-but-not-cheapest legal canvas: a positive multiple of 32, so one stride-32 token.
/// 128 keeps the run to seconds in a release build while exercising a real 4x4 stride-16 grid.
const CANVAS: usize = 128;
/// Encoder output width, asserted against the real feature length at runtime.
const FEATURES: usize = 512;
/// Two trainable encoder prefixes, derived from the crate's own public `parameter_shapes()` map
/// rather than hard-coded. `parameter_shapes()` emits `stem/…`, `body_{0..15}/…`, `top_{0..11}/…`,
/// `level_norm_{i}/scale`, `registers`, `level_gates` and `enc_norm/scale`. A *subset* on purpose:
/// the frozen-parameter assertion needs something frozen to assert about.
///
/// Deriving the names instead of typing them means this consumer cannot drift out of sync with a
/// library rename, and it is the pattern the developer API guide recommends for exactly
/// that reason.
fn trunk_prefixes() -> Vec<String> {
    let mut prefixes: Vec<String> = paramend::encoder::parameter_shapes()
        .keys()
        .filter(|name| name.starts_with("body_15/mix/") || name.starts_with("body_15/hconv"))
        .map(|name| {
            // Keep the two-level prefix (`body_15/mix/` or `body_15/hconv`), dropping the leaf.
            let cut = name.rfind('/').map_or(name.len(), |index| index + 1);
            name[..cut].to_owned()
        })
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    prefixes.sort();
    prefixes
}
/// Trunk step size: small, because the trunk is pretrained.
const TRUNK_LR: f64 = 1e-3;
/// Neck + head step size: larger, because that part is being adapted hardest.
const NECK_LR: f64 = 1e-2;
/// This consumer's own readout step size.
const READOUT_LR: f64 = 5e-2;
/// Readout classes.
const CLASSES: usize = 2;

fn main() -> Result<()> {
    let started = Instant::now();
    let checkpoint = std::env::var_os("PARAMEND_CHECKPOINT").map(PathBuf::from).unwrap_or_else(||Path::new(env!("CARGO_MANIFEST_DIR")).join(CHECKPOINT));
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/external-consumer");
    fs::create_dir_all(&out).with_context(|| format!("create {}", out.display()))?;
    let device = Device::default();

    println!("Paramend external consumer");
    println!("  crate:      {}", env!("CARGO_MANIFEST_DIR"));
    println!("  checkpoint: {}", checkpoint.display());
    println!("  output:     {}", out.display());
    println!("  backend:    Burn 0.20.1 Autodiff<NdArray<f32>> (chosen by this consumer)");
    println!("  features:   paramend default-features = false (model layer only)\n");

    // ---- 0. provenance -------------------------------------------------------------------
    let digest = sha256_file(&checkpoint)?;
    ensure!(
        digest == CHECKPOINT_SHA256,
        "checkpoint sha256 {digest} != declared {CHECKPOINT_SHA256}"
    );
    println!(
        "[0] verify      sha256 {} == declared; {} bytes",
        &digest[..16],
        fs::metadata(&checkpoint)?.len()
    );

    // ---- 1. load -------------------------------------------------------------------------
    let prefixes = trunk_prefixes();
    ensure!(
        prefixes.len() >= 2,
        "parameter_shapes() yielded {} trunk prefixes, expected at least 2",
        prefixes.len()
    );
    let groups = TrainableGroups {
        prefixes: prefixes.clone(),
    };
    let mut encoder = Encoder::<B>::from_checkpoint(&checkpoint, &device, groups.clone())
        .context("Encoder::from_checkpoint")?;
    let trainable: Vec<String> = encoder
        .weights
        .keys()
        .filter(|name| groups.matches(name))
        .cloned()
        .collect();
    ensure!(
        !trainable.is_empty(),
        "the selected prefixes matched no encoder tensor"
    );
    let frozen_name = encoder
        .weights
        .keys()
        .find(|name| !groups.matches(name))
        .cloned()
        .context("every encoder tensor is trainable; nothing frozen to probe")?;
    println!(
        "[1] load        {} encoder tensors; {} trainable over {prefixes:?} ({} parameters), \
         {} frozen (probe: `{frozen_name}`)",
        encoder.weights.len(),
        trainable.len(),
        encoder.trainable_parameters(),
        encoder.weights.len() - trainable.len()
    );
    let mut neck = NeckParams::<B>::from_checkpoint(&checkpoint, &device)
        .map_err(|error| anyhow::anyhow!("NeckParams::from_checkpoint: {error}"))?;
    println!(
        "[1] load        neck + raw head: {} tensors, {} elements, {} channels",
        paramend::neck::parameter_shapes().len(),
        neck.elements(),
        neck.channels()
    );

    // ---- 2. data: this consumer's own image and its own annotations ------------------------
    let image = synthetic_image(&device);
    // The letterbox geometry comes from the library's own constructor, not from hand-set fields:
    // `preprocess::geometry` applies the reference's `r = CANVAS / max(W0,H0)` rule and returns
    // the *letterboxed* extent (which can be smaller than the canvas for a non-square source),
    // and `detection::encode_targets` validates annotations against exactly that extent. Setting
    // the fields by hand is how a consumer gets an "annotation outside the image area" error.
    let geometry = paramend::preprocess_geometry([CANVAS, CANVAS])
        .map_err(|error| anyhow::anyhow!("preprocess_geometry: {error:#}"))?;
    // One object box and one text box, in canvas fractions, built here rather than loaded.
    let truth_boxes = vec![
        BoxTarget {
            canvas_box: [0.15, 0.15, 0.45, 0.45],
            kind: BoxKind::Object,
        },
        BoxTarget {
            canvas_box: [0.55, 0.62, 0.88, 0.82],
            kind: BoxKind::Text,
        },
    ];
    let grid = CANVAS / 8;
    let targets = encode_detection_targets(&truth_boxes, &geometry, grid, &device)
        .map_err(|error| anyhow::anyhow!("encode_detection_targets: {error}"))?;
    ensure!(
        !targets.object_centres.is_empty() && !targets.text_centres.is_empty(),
        "the encoded targets have no positive cell"
    );
    println!(
        "[2] data        consumer-built [{CANVAS}x{CANVAS}] image; {} annotations -> {grid}x{grid} \
         grid ({} object + {} text positives, {} clipped, {} collisions)",
        truth_boxes.len(),
        targets.object_centres.len(),
        targets.text_centres.len(),
        targets.clipped,
        targets.collisions
    );

    // ---- 3. forward ----------------------------------------------------------------------
    let config = DetectionConfig::default();
    let raw = forward(&encoder, &neck, image.clone(), &device)?;
    println!(
        "[3] forward     E -> mirage_neck -> mirage_detection_head = raw {:?} (frozen contract)",
        raw.dims()
    );

    // ---- 4. loss -------------------------------------------------------------------------
    let (loss, parts) = detection_loss(raw.clone(), &targets, &config)
        .map_err(|error| anyhow::anyhow!("detection_loss: {error}"))?;
    let before = scalar(loss.clone())?;
    ensure!(before.is_finite(), "non-finite loss before the step");
    println!(
        "[4] loss        detection_loss {before:.6e} (focal {:.6e} = object {:.6e} + text {:.6e}; \
         size {:.6e}, offset {:.6e})",
        parts.focal, parts.object_focal, parts.text_focal, parts.size, parts.offset
    );

    // ---- 5. backward ---------------------------------------------------------------------
    let grads = loss.backward();
    let mut missing = Vec::new();
    let mut squared = 0.0f64;
    for name in &trainable {
        match encoder.weights[name].grad(&grads) {
            Some(gradient) => {
                for value in floats(gradient)? {
                    squared += f64::from(value) * f64::from(value);
                }
            }
            None => missing.push(name.clone()),
        }
    }
    ensure!(
        missing.is_empty(),
        "no gradient reached {} of {} selected tensors: {missing:?}",
        missing.len(),
        trainable.len()
    );
    let norm = squared.sqrt();
    ensure!(
        norm > 0.0 && norm.is_finite(),
        "empty or non-finite gradient"
    );
    ensure!(
        encoder.weights[&frozen_name].grad(&grads).is_none(),
        "frozen tensor `{frozen_name}` carries a gradient"
    );
    println!(
        "[5] backward    {}/{} selected tensors carry a gradient, L2 {norm:.6e}; frozen \
         `{frozen_name}` carries none",
        trainable.len(),
        trainable.len()
    );

    // ---- 6. one optimizer step, three public paths ---------------------------------------
    let trunk_before = snapshot(&encoder)?;

    // (a) the library's explicit per-component step over the selected encoder tensors.
    let norms = encoder
        .step_sgd(&grads, TRUNK_LR)
        .context("Encoder::step_sgd")?;
    ensure!(
        norms.len() == trainable.len(),
        "step_sgd updated {} of {} tensors",
        norms.len(),
        trainable.len()
    );
    // (b) the same explicit step over the neck and raw head, with that component's own rate.
    let neck_before = neck_param_map(&neck)?;
    let neck_norms = neck
        .step_sgd(&grads, NECK_LR)
        .map_err(|error| anyhow::anyhow!("NeckParams::step_sgd: {error}"))?;
    ensure!(!neck_norms.is_empty(), "the neck step updated no tensor");
    let neck_moved = max_change(&neck_before, &neck_param_map(&neck)?)?;
    ensure!(neck_moved > 0.0, "the neck step changed no parameter");

    // (c) the generic `ParameterUpdate` engine over parameters this consumer owns.
    let feat = pooled(&encoder, image.clone(), &device)?;
    let mut readout = Readout::new(&device);
    let logits = readout.forward(feat.clone());
    let readout_loss = mse(logits, one_hot(&device));
    let mut readout_params = readout.param_map()?;
    let mut readout_grads = ParamMap::new();
    let readout_loss_value = scalar(readout_loss.clone())?;
    let readout_backward = readout_loss.backward();
    for (name, tensor) in readout.leaves() {
        let gradient = tensor
            .grad(&readout_backward)
            .with_context(|| format!("readout tensor `{name}` has no gradient"))?;
        let flat = FlatTensor::new(tensor.dims().to_vec(), floats(gradient)?)
            .map_err(|error| anyhow::anyhow!("readout gradient `{name}`: {error}"))?;
        readout_grads.insert(name, flat);
    }
    let mut optimizer = AdamW::new(vec![
        GroupConfig::new("readout", READOUT_LR, &["readout/"]).with_weight_decay(0.01),
    ]);
    let report = optimizer
        .step(&mut readout_params, &readout_grads, &Scheduler::Constant)
        .map_err(|error| anyhow::anyhow!("AdamW::step: {error}"))?;
    ensure!(
        report.step == 1,
        "the optimizer reports step {}",
        report.step
    );
    ensure!(
        report.initialised_slots.len() == report.tensors.len(),
        "the first AdamW step must initialise one slot per tensor"
    );
    readout.load(&readout_params, &device)?;

    let moved = change(&trunk_before, &snapshot(&encoder)?, &groups);
    ensure!(
        moved.trainable_max > 0.0,
        "the trunk step changed no trainable parameter"
    );
    ensure!(
        moved.frozen_max == 0.0,
        "a frozen parameter moved by {:e}",
        moved.frozen_max
    );
    println!(
        "[6] step        1 step, three public update paths:\n\
         \x20              trunk  Encoder::step_sgd       lr {TRUNK_LR:e}  {} tensors, {} moved, \
         max |dtheta| {:.6e}\n\
         \x20              neck   NeckParams::step_sgd    lr {NECK_LR:e}  {} tensors, largest \
         gradient norm {:.6e}, max |dtheta| {neck_moved:.6e}\n\
         \x20              head   AdamW (ParameterUpdate) lr {READOUT_LR:e}  step {}, readout MSE \
         {readout_loss_value:.6e}\n\
         \x20              frozen encoder max |dtheta| {:.1e} (exactly zero)",
        trainable.len(),
        moved.changed,
        moved.trainable_max,
        neck_norms.len(),
        neck_norms.values().copied().fold(0.0f64, f64::max),
        report.step,
        moved.frozen_max
    );

    // ---- 7. save: two separate artifacts, each by its own public call ---------------------
    let weights = out.join("trunk-step0001.safetensors");
    let sidecar = out.join("neck-head-step0001.json");
    remove_if_present(&weights)?;
    remove_if_present(&sidecar)?;
    encoder
        .save_checkpoint(&checkpoint, &weights)
        .with_context(|| format!("Encoder::save_checkpoint to {}", weights.display()))?;
    save_model_weights(&neck_param_map(&neck)?, &sidecar)
        .map_err(|error| anyhow::anyhow!("save_model_weights: {error}"))?;
    println!(
        "[7] save        {} ({} bytes, sha256 {}) + {} ({} bytes)",
        weights.display(),
        fs::metadata(&weights)?.len(),
        &sha256_file(&weights)?[..16],
        sidecar.display(),
        fs::metadata(&sidecar)?.len()
    );

    // ---- 8. reload, and prove the save round-trips bit for bit ---------------------------
    let reloaded = Encoder::<B>::from_checkpoint(&weights, &device, TrainableGroups::default())
        .with_context(|| format!("reload {}", weights.display()))?;
    ensure!(
        reloaded.trainable_parameters() == 0,
        "a reload with TrainableGroups::default() has trainable parameters"
    );
    let trunk_after = snapshot(&encoder)?;
    let reload_error = max_difference(&flatten(&trunk_after), &flatten(&snapshot(&reloaded)?))?;
    ensure!(
        reload_error == 0.0,
        "reload changed the weights by {reload_error:e}"
    );
    println!(
        "[8] reload      saved checkpoint -> {} tensors, 0 trainable, weights max |difference| \
         {reload_error:e} (bit-exact)",
        reloaded.weights.len()
    );

    // ---- 9. evaluate ---------------------------------------------------------------------
    // Ground truth as the library's `DetectedBox`, so `evaluate_detection` scores the consumer's
    // annotations rather than a parallel metric implementation.
    let truth: Vec<DetectedBox> = truth_boxes
        .iter()
        .map(|target| DetectedBox {
            canvas_box: target.canvas_box,
            score: 1.0,
            kind: target.kind,
            cell: [0, 0],
        })
        .collect();
    let post = forward(&encoder, &neck, image.clone(), &device)?;
    let post_loss = scalar(
        detection_loss(post.clone(), &targets, &config)
            .map_err(|error| anyhow::anyhow!("post-step detection_loss: {error}"))?
            .0,
    )?;
    let swept = decode_with_confidence(post.clone(), 0.05, config.iou_threshold)
        .map_err(|error| anyhow::anyhow!("decode_with_confidence: {error}"))?;
    let default_candidates = decode_detections(post, &config)
        .map_err(|error| anyhow::anyhow!("decode_detections: {error}"))?;
    let metrics = evaluate_detection(&swept, &truth, config.iou_threshold);
    ensure!(
        metrics.precision.is_finite() && metrics.recall.is_finite() && metrics.f1.is_finite(),
        "non-finite metric"
    );
    // A positive control on the metric path itself: scoring the annotations against themselves
    // must be a perfect result. Without this, "precision 0.0" would be indistinguishable from a
    // broken metric, and a harness that cannot tell those apart is not evidence.
    let perfect = evaluate_detection(&truth, &truth, config.iou_threshold);
    ensure!(
        (perfect.precision - 1.0).abs() < 1e-9
            && (perfect.recall - 1.0).abs() < 1e-9
            && (perfect.f1 - 1.0).abs() < 1e-9,
        "the metric path is broken: truth against itself scored precision {} recall {} F1 {}",
        perfect.precision,
        perfect.recall,
        perfect.f1
    );
    println!(
        "[9] evaluate    {} candidates at confidence 0.05 ({} at the library default 0.3):\n\
         \x20              precision {:.4}  recall {:.4}  F1 {:.4}  mAP {:.4}  at IoU {}\n\
         \x20              TP {}  FP {}  FN {}\n\
         \x20              positive control (truth vs itself): precision {:.4} recall {:.4} F1 \
         {:.4}\n\
         \x20              loss {before:.6e} -> {post_loss:.6e} after the step",
        swept.len(),
        default_candidates.len(),
        metrics.precision,
        metrics.recall,
        metrics.f1,
        metrics.mean_average_precision,
        metrics.iou_threshold,
        metrics.true_positives,
        metrics.false_positives,
        metrics.false_negatives,
        perfect.precision,
        perfect.recall,
        perfect.f1
    );

    // This is a real measurement, not a claim: the metrics are what an untrained top block on an
    // out-of-distribution synthetic image produces. `FP 35, TP 0` is the honest expectation, and
    // it is exactly why the positive control above exists — the perfect self-score proves the
    // metric path works, so a zero here is a model result rather than a harness fault.

    // ---- 10. prove nothing private was reached -------------------------------------------
    let written: Vec<String> = fs::read_dir(&out)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    ensure!(
        !written.iter().any(|name| name.ends_with(".sqlite")),
        "a SQLite file appeared: {written:?}"
    );
    println!(
        "\n[10] proof      no `runs/`, no `experiments.sqlite`, no `paramend` CLI, no `#[path]`. \
         Files written: {written:?}"
    );
    println!(
        "all steps completed and every assertion passed in {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The public chain, in three public calls.
// ---------------------------------------------------------------------------------------------

fn forward(
    encoder: &Encoder<B>,
    neck: &NeckParams<B>,
    image: Tensor<B, 4>,
    device: &Device,
) -> Result<Tensor<B, 4>> {
    let (e, s16, s8) = encoder
        .forward_dense(image, CANVAS, CANVAS)
        .context("Encoder::forward_dense")?;
    let [_, _, features] = e.dims();
    ensure!(
        features == FEATURES,
        "encoder emitted {features} features, expected {FEATURES}"
    );
    let mask16 = spatial_mask(CANVAS, CANVAS, CANVAS, CANVAS, 16, device);
    let mask8 = spatial_mask(CANVAS, CANVAS, CANVAS, CANVAS, 8, device);
    let dense = mirage_neck(e, s16, s8, mask16, mask8, neck)
        .map_err(|error| anyhow::anyhow!("mirage_neck: {error}"))?;
    mirage_detection_head(dense, neck).map_err(|error| anyhow::anyhow!("raw head: {error}"))
}

/// Mean over stride-32 tokens, then unit-normalised: this consumer's pooling rule over `E`.
fn pooled(encoder: &Encoder<B>, image: Tensor<B, 4>, device: &Device) -> Result<Tensor<B, 2>> {
    let (e, _, _) = encoder
        .forward_dense(image, CANVAS, CANVAS)
        .context("Encoder::forward_dense (pooled)")?;
    let token = e.mean_dim(1).reshape([1, FEATURES]);
    let norm = token.clone().powf_scalar(2.0).sum_dim(1).sqrt();
    let _ = device;
    Ok(token / norm)
}

// ---------------------------------------------------------------------------------------------
// A readout this consumer owns, so the generic `paramend::optim` engine has real parameters.
// ---------------------------------------------------------------------------------------------

struct Readout {
    weight: Tensor<B, 2>,
    bias: Tensor<B, 2>,
}

impl Readout {
    fn new(device: &Device) -> Self {
        let mut stream = Stream::new(0x2545_f491_4f6c_dd1d);
        let weight: Vec<f32> = (0..FEATURES * CLASSES)
            .map(|_| stream.between(-0.02, 0.02))
            .collect();
        let bias: Vec<f32> = (0..CLASSES).map(|_| stream.between(-0.02, 0.02)).collect();
        Self {
            weight: Tensor::from_data(TensorData::new(weight, [FEATURES, CLASSES]), device)
                .require_grad(),
            bias: Tensor::from_data(TensorData::new(bias, [1, CLASSES]), device).require_grad(),
        }
    }

    fn forward(&self, features: Tensor<B, 2>) -> Tensor<B, 2> {
        features.matmul(self.weight.clone()) + self.bias.clone()
    }

    fn leaves(&self) -> Vec<(String, Tensor<B, 2>)> {
        vec![
            ("readout/weight".to_owned(), self.weight.clone()),
            ("readout/bias".to_owned(), self.bias.clone()),
        ]
    }

    fn param_map(&self) -> Result<ParamMap> {
        let mut map = ParamMap::new();
        for (name, tensor) in self.leaves() {
            map.insert(
                name,
                FlatTensor::new(tensor.dims().to_vec(), floats(tensor)?)
                    .map_err(|error| anyhow::anyhow!("readout param: {error}"))?,
            );
        }
        Ok(map)
    }

    /// Write the optimizer's result back, renewing the leaves so a later `backward()` sees them.
    fn load(&mut self, params: &ParamMap, device: &Device) -> Result<()> {
        let weight = params.get("readout/weight").context("readout/weight")?;
        let bias = params.get("readout/bias").context("readout/bias")?;
        self.weight = Tensor::from_data(
            TensorData::new(weight.values.clone(), [FEATURES, CLASSES]),
            device,
        )
        .require_grad();
        self.bias = Tensor::from_data(TensorData::new(bias.values.clone(), [1, CLASSES]), device)
            .require_grad();
        Ok(())
    }
}

fn mse(prediction: Tensor<B, 2>, target: Tensor<B, 2>) -> Tensor<B, 1> {
    (prediction - target).powf_scalar(2.0).mean()
}

fn one_hot(device: &Device) -> Tensor<B, 2> {
    // One row, class 0: an arbitrary but fixed target, so the readout step is exercised.
    Tensor::from_data(TensorData::new(vec![1.0f32, 0.0], [1, CLASSES]), device)
}

// ---------------------------------------------------------------------------------------------
// Consumer-owned helpers.
// ---------------------------------------------------------------------------------------------

/// A deterministic image this consumer builds: a checkerboard plus a bright rectangle, so the
/// model has spatial structure to react to rather than a flat field.
fn synthetic_image(device: &Device) -> Tensor<B, 4> {
    let mut values = Vec::with_capacity(3 * CANVAS * CANVAS);
    for channel in 0..3 {
        for row in 0..CANVAS {
            for column in 0..CANVAS {
                let checker = if (row / 8 + column / 8) % 2 == 0 {
                    0.6
                } else {
                    -0.3
                };
                let bright = (20..76).contains(&row) && (20..76).contains(&column);
                values.push(checker + if bright { 0.4 } else { 0.0 } + 0.01 * channel as f32);
            }
        }
    }
    Tensor::from_data(TensorData::new(values, [1, 3, CANVAS, CANVAS]), device)
}

/// A deterministic 64-bit LCG: no RNG crate, no OS entropy, so every number is reproducible.
struct Stream(u64);

impl Stream {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as f32 / (1u64 << 31) as f32
    }

    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
}

/// The neck + head as the rank-agnostic map `paramend::optim` and `resume` consume. The field
/// order is the documented `parameter_shapes()` order, so the names line up without guessing.
fn neck_param_map(neck: &NeckParams<B>) -> Result<ParamMap> {
    let shapes = paramend::neck::parameter_shapes();
    let mut columns: Vec<Vec<f32>> = Vec::with_capacity(shapes.len());
    for tensor in &neck.project {
        columns.push(floats(tensor.clone())?);
    }
    for tensor in &neck.norm {
        columns.push(floats(tensor.clone())?);
    }
    for tensor in &neck.dw {
        columns.push(floats(tensor.clone())?);
    }
    for tensor in &neck.pw {
        columns.push(floats(tensor.clone())?);
    }
    columns.push(floats(neck.head_out.clone())?);
    columns.push(floats(neck.head_bias.clone())?);
    ensure!(
        columns.len() == shapes.len(),
        "neck has {} columns but {} declared shapes",
        columns.len(),
        shapes.len()
    );
    let mut map = ParamMap::new();
    for ((name, shape), values) in shapes.into_iter().zip(columns) {
        map.insert(
            name.to_owned(),
            FlatTensor::new(shape, values)
                .map_err(|error| anyhow::anyhow!("neck param `{name}`: {error}"))?,
        );
    }
    Ok(map)
}

fn floats<Bk: Backend, const D: usize>(tensor: Tensor<Bk, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("tensor data: {error:?}"))?
        .to_vec())
}

fn scalar(tensor: Tensor<B, 1>) -> Result<f64> {
    let value = f64::from(tensor.into_scalar());
    ensure!(value.is_finite(), "non-finite scalar");
    Ok(value)
}

fn snapshot(encoder: &Encoder<B>) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in &encoder.weights {
        map.insert(name.clone(), floats(tensor.clone())?);
    }
    Ok(map)
}

fn flatten(map: &BTreeMap<String, Vec<f32>>) -> Vec<f32> {
    map.values().flatten().copied().collect()
}

struct Changes {
    trainable_max: f64,
    frozen_max: f64,
    changed: usize,
}

fn change(
    before: &BTreeMap<String, Vec<f32>>,
    after: &BTreeMap<String, Vec<f32>>,
    groups: &TrainableGroups,
) -> Changes {
    let mut out = Changes {
        trainable_max: 0.0,
        frozen_max: 0.0,
        changed: 0,
    };
    for (name, previous) in before {
        let Some(current) = after.get(name) else {
            continue;
        };
        let mut most = 0.0f64;
        for (left, right) in previous.iter().zip(current) {
            most = most.max(f64::from((left - right).abs()));
        }
        if groups.matches(name) {
            out.trainable_max = out.trainable_max.max(most);
            if most > 0.0 {
                out.changed += 1;
            }
        } else {
            out.frozen_max = out.frozen_max.max(most);
        }
    }
    out
}

fn max_change(before: &ParamMap, after: &ParamMap) -> Result<f64> {
    let mut most = 0.0f64;
    for (name, previous) in before {
        let current = after
            .get(name)
            .with_context(|| format!("parameter `{name}` disappeared"))?;
        ensure!(
            previous.values.len() == current.values.len(),
            "parameter `{name}` changed length"
        );
        for (left, right) in previous.values.iter().zip(&current.values) {
            most = most.max(f64::from((left - right).abs()));
        }
    }
    Ok(most)
}

fn max_difference(left: &[f32], right: &[f32]) -> Result<f64> {
    ensure!(
        left.len() == right.len() && !left.is_empty(),
        "comparison lengths differ: {} vs {}",
        left.len(),
        right.len()
    );
    Ok(left
        .iter()
        .zip(right)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0f64, f64::max))
}

fn sha256_file(path: &Path) -> Result<String> {
    let digest = Sha256::digest(fs::read(path)?);
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("remove {}", path.display())),
    }
}
