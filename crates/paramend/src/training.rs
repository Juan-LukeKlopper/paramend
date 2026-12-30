//! Supported image-manifest training: your own annotated images in, a deployment-ready
//! checkpoint out.
//!
//! Two strategies share one engine. `frozen-encoder` is the default and the documented
//! recommendation: it trains the 18 neck and head tensors with the encoder fixed, is 11-15%
//! faster than the alternative, and uses roughly one seventh of the peak memory.
//! `selective-encoder` additionally trains one named late encoder group. It is verified
//! engineering — the gradients reach the selected tensors, the frozen ones stay bit-identical,
//! and the adapted weights reach the exported package — but on the measured protocol its AP50
//! advantage over the matched frozen control was +0.0028 with 2.4x the spread, so it is an
//! experimental option and not an improvement.
//!
//! # Validate before you train
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let config = paramend::training::Config::load(std::path::Path::new("train.toml"))?;
//! // Checks the strategy, the adaptation declaration and the hyperparameters, and names the
//! // offending field rather than returning a generic rejection.
//! config.validate()?;
//! // Checks every image hash, decode, dimension and box bound, and that no group or image hash
//! // crosses a split. Spends no compute.
//! let manifest = paramend::training::validate_dataset(&config)?;
//! println!("{} records validated", manifest.records.len());
//! # Ok(())
//! # }
//! ```
//!
//! # Train, then evaluate the checkpoint you would deploy
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let config_path = std::path::Path::new("train.toml");
//! let config = paramend::training::Config::load(config_path)?;
//! let run = paramend::training::train(config, None)?;
//! // `--stop_after` semantics: stop at a chosen update and still write the resume pair.
//! paramend::training::evaluate_checkpoint(
//!     config_path,
//!     &run.join("checkpoints/state-step000750.json"),
//!     &run.join("evaluation.json"),
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! # Select an operating point, then score a genuinely new split once
//!
//! Selection reads only the saved validation predictions and never the test split:
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! paramend::training::select_operating_point(
//!     std::path::Path::new("run"),
//!     std::path::Path::new("operating-point.json"),
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! `score_external` requires an explicit sealed-final flag and records both manifest hashes. It
//! cannot select a checkpoint or tune a threshold, which is a deliberate limit: the value of a
//! sealed test is that nothing was chosen after seeing it.
//!
//! # Errors
//!
//! Every entry point returns a typed error naming the file, field or tensor involved. A
//! checkpoint hash mismatch, a split that leaks a group, a resume whose strategy differs from
//! the run that wrote it, and an unreadable image are each refused before any compute is spent.
mod recognition;
mod selection;

use crate::neck::{self, NeckParams};
use crate::optim::{
    AdamW, ClipConfig, FlatTensor, GradMap, GroupConfig, ParamMap, ParameterUpdate, Scheduler,
};
use crate::{
    BoxKind, BoxTarget, DetectedBox, DetectionConfig, Encoder, PreprocessGeometry, TrainableGroups,
    decode_with_confidence, detection_loss, encode_detection_targets, encoder::AdaptationSelection,
    evaluate_detection, mirage_detection_head, mirage_neck, spatial_mask,
};
use crate::{resume, training_state as life};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray, ndarray::NdArrayDevice},
    tensor::{
        ElementConversion, Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};
type B = Autodiff<NdArray<f32>>;
type Gradients = <B as AutodiffBackend>::Gradients;
const TRAINABLE_TENSORS: usize = 18;
const TRAINABLE_PARAMETERS: usize = 186_762;
fn values<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| anyhow::anyhow!("tensor read: {error:?}"))
}

/// Read a gradient tensor, which lives on the **inner** backend, not the autodiff one.
fn inner_values<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| anyhow::anyhow!("gradient read: {error:?}"))
}

fn scalar(tensor: Tensor<B, 1>) -> Result<f64> {
    let value: f32 = tensor.into_scalar().elem();
    Ok(f64::from(value))
}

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
fn neck_from_param_map<C: Backend>(map: &ParamMap, device: &C::Device) -> Result<NeckParams<C>> {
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

/// Selective-adaptation declaration. Empty `groups` is the proven frozen-encoder strategy.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Adaptation {
    /// Named encoder groups from [`crate::encoder::ADAPTATION_GROUPS`].
    pub groups: Vec<String>,
}

/// The default encoder learning rate for a selective run.
pub const DEFAULT_ENCODER_LEARNING_RATE: f64 = 1e-5;

/// Bounded original reader parameter groups. No parameters are added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReaderGroup {
    /// Output projection and bias. This preserves the original training scope.
    #[default]
    Output,
    /// Output projection, bias, and final normalization scale.
    OutputNorm,
    /// Last original sequence block, final normalization, and output readout.
    LastBlock,
}

/// One supported CPU localization or detection experiment. Paths are relative to the TOML file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Task specialization. New task-only modes are `object-localization`, `text-localization` and `text-recognition`. Legacy modes preserve their historical joint loss.
    pub task: String,
    /// Encoder strategy. `frozen-encoder` is the default and the documented recommendation; `selective-encoder` trains one named late group.
    pub strategy: String,
    /// Backend name. Only the CPU backend is supported for training.
    pub backend: String,
    /// Base Mirage checkpoint path.
    pub checkpoint: PathBuf,
    /// Starting representation: `fp32` (default) or original `compact` archive.
    /// Compact sources support frozen original neck/head learning only.
    pub checkpoint_format: String,
    /// Hash the base checkpoint must have. Training fails closed if it differs, so a different model is never trained by accident.
    pub checkpoint_sha256: String,
    /// Root that every manifest image path is resolved against.
    pub dataset_root: PathBuf,
    /// Dataset manifest path.
    pub manifest: PathBuf,
    /// Name of the training split.
    pub train_split: String,
    /// Name of the validation split. This is the only split used for operating-point selection.
    pub validation_split: String,
    /// Output directory. Must be new; an existing directory is refused.
    pub output: PathBuf,
    /// Model canvas side in pixels. Supported class canvases are 64, 128, 256 and 512; 128 is the verified one.
    pub canvas: usize,
    /// Batch size for the head step.
    pub batch_size: usize,
    /// Optimizer name, validated against the supported set.
    pub optimizer: String,
    /// Head learning rate.
    pub learning_rate: f64,
    /// Decoupled weight decay.
    pub weight_decay: f64,
    /// Stop after this many optimizer updates. The checkpoint pair is still written.
    pub max_steps: u64,
    /// Evaluate every N updates. Each evaluation is recorded, so this also sets how many checkpoints a run can select from.
    pub eval_interval: u64,
    /// RNG seed; the same seed reproduces the same data order and initialisation.
    pub seed: u64,
    /// Resume from this training-state file. The strategy, seed, budget and optimizer must match the run that wrote it, which is checked rather than assumed.
    pub resume: Option<PathBuf>,
    /// Class names in index order. Required for class-aware detection.
    pub classes: Vec<String>,
    /// Decoding strategy name, validated against the supported set.
    pub decoder: String,
    /// Objectness times the maximum class probability.
    pub confidence: f32,
    /// IoU above which a lower-scoring box of the same class is suppressed.
    pub nms_iou: f32,
    /// The metric a checkpoint is selected by. Selection always uses validation only.
    pub primary_metric: String,
    /// Selective encoder adaptation. Ignored only when `strategy = "frozen-encoder"`, and then it
    /// must be empty so a header/frozen-encoder combination cannot silently train nothing.
    pub adaptation: Adaptation,
    /// Learning rate for the selected encoder group. Must be the default under `frozen-encoder`.
    pub encoder_learning_rate: f64,
    /// Original reader group. Non-default groups require `text-recognition`.
    pub reader_group: ReaderGroup,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            task: "localization".into(),
            strategy: "frozen-encoder".into(),
            backend: "cpu".into(),
            checkpoint: "mirage.safetensors".into(),
            checkpoint_sha256: String::new(),
            checkpoint_format: "fp32".into(),
            dataset_root: ".".into(),
            manifest: "manifest.json".into(),
            train_split: "train".into(),
            validation_split: "validation".into(),
            output: "run".into(),
            canvas: 64,
            batch_size: 1,
            optimizer: "adamw".into(),
            learning_rate: 0.001,
            weight_decay: 0.0001,
            max_steps: 300,
            eval_interval: 50,
            seed: 11,
            resume: None,
            classes: vec![],
            decoder: "reference".into(),
            confidence: 0.05,
            nms_iou: 0.5,
            primary_metric: "validation_loss".into(),
            adaptation: Adaptation::default(),
            encoder_learning_rate: DEFAULT_ENCODER_LEARNING_RATE,
            reader_group: ReaderGroup::Output,
        }
    }
}
impl Config {
    /// Load and validate this document.
    ///
    /// # Errors
    ///
    /// Fails on a missing or unreadable file, malformed syntax, an unknown configuration field, or any field the validator rejects.
    pub fn load(path: &Path) -> Result<Self> {
        let mut c: Self = toml::from_str(&fs::read_to_string(path)?)
            .with_context(|| format!("training config {}", path.display()))?;
        c.validate()?;
        let parent = fs::canonicalize(path)?
            .parent()
            .context("config has no parent")?
            .to_owned();
        for p in [
            &mut c.checkpoint,
            &mut c.dataset_root,
            &mut c.manifest,
            &mut c.output,
        ] {
            if p.is_relative() {
                *p = parent.join(&*p);
            }
        }
        if let Some(p) = &mut c.resume
            && p.is_relative()
        {
            *p = parent.join(&*p);
        }
        Ok(c)
    }
    /// Check every field against the supported set.
    ///
    /// # Errors
    ///
    /// Names the offending field rather than returning a generic rejection.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            ["fp32", "compact"].contains(&self.checkpoint_format.as_str()),
            "checkpoint_format must be fp32 or compact"
        );
        if self.checkpoint_format == "compact" {
            ensure!(
                self.strategy == "frozen-encoder" && self.adaptation.groups.is_empty(),
                "compact source requires frozen-encoder"
            );
            ensure!(
                ["object-localization", "text-localization"].contains(&self.task.as_str())
                    && self.classes.is_empty(),
                "compact source supports original object-localization or text-localization only"
            );
            ensure!(
                self.checkpoint_sha256
                    == "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237",
                "compact source requires canonical original archive hash"
            );
        }
        ensure!(
            self.reader_group == ReaderGroup::Output || self.task == "text-recognition",
            "reader_group requires text-recognition"
        );
        ensure!(
            [
                "localization",
                "detection",
                "text-localization",
                "text-recognition",
                "object-localization"
            ]
            .contains(&self.task.as_str()),
            "task must be localization, detection, object-localization, text-localization or text-recognition"
        );
        ensure!(
            self.task != "text-localization"
                || (self.decoder == "valid-text" && self.strategy == "frozen-encoder"),
            "text-localization requires valid-text and frozen-encoder"
        );
        ensure!(
            self.decoder != "valid-text" || self.task == "text-localization",
            "valid-text requires text-localization"
        );
        ensure!(
            self.task != "text-recognition"
                || (self.decoder == "ctc-greedy"
                    && self.strategy == "frozen-encoder"
                    && self.canvas == 320
                    && self.primary_metric == "recognition_cer"),
            "text-recognition requires frozen-encoder, canvas 320, ctc-greedy and recognition_cer"
        );
        ensure!(
            self.decoder != "ctc-greedy" || self.task == "text-recognition",
            "ctc-greedy requires text-recognition"
        );
        ensure!(
            self.primary_metric != "recognition_cer" || self.task == "text-recognition",
            "recognition_cer requires text-recognition"
        );
        ensure!(
            self.strategy == "frozen-encoder" || self.strategy == "selective-encoder",
            "strategy must be frozen-encoder or selective-encoder"
        );
        if self.strategy == "frozen-encoder" {
            ensure!(
                self.adaptation.groups.is_empty(),
                "frozen-encoder requires an empty [adaptation] groups list; \
                 declare strategy = \"selective-encoder\" to train encoder tensors"
            );
            ensure!(
                (self.encoder_learning_rate - DEFAULT_ENCODER_LEARNING_RATE).abs() < 1e-12,
                "encoder_learning_rate is unused under frozen-encoder; remove it or declare \
                 strategy = \"selective-encoder\""
            );
        } else {
            ensure!(
                !self.adaptation.groups.is_empty(),
                "selective-encoder requires at least one [adaptation] group"
            );
            ensure!(
                self.encoder_learning_rate.is_finite() && self.encoder_learning_rate > 0.0,
                "encoder_learning_rate must be finite and positive"
            );
            ensure!(
                self.encoder_learning_rate < self.learning_rate,
                "encoder_learning_rate must be below the head learning rate; \
                 pretrained parameters need a conservative step"
            );
            // Resolve now so a typo fails before the dataset is read or any tensor is moved.
            crate::encoder::resolve_adaptation(&self.adaptation.groups)?;
        }
        ensure!(
            self.backend == "cpu",
            "supported training backend is cpu; use the separate experimental GPU harness for B580 research"
        );
        ensure!(self.batch_size == 1, "batch_size must be 1");
        ensure!(
            self.task != "detection" || self.decoder == "valid-object",
            "detection requires valid-object decoder"
        );
        ensure!(
            ["reference", "valid-object", "valid-text", "ctc-greedy"]
                .contains(&self.decoder.as_str()),
            "unknown decoder"
        );
        ensure!(
            [self.confidence, self.nms_iou]
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
            "invalid operating point"
        );
        ensure!(
            [
                "validation_loss",
                "dataset_ap50",
                "proposal_ap50",
                "class_aware_ap50",
                "recognition_cer"
            ]
            .contains(&self.primary_metric.as_str()),
            "unknown primary_metric"
        );
        ensure!(
            self.task == "detection" && self.classes.len() >= 2
                || [
                    "localization",
                    "text-localization",
                    "text-recognition",
                    "object-localization"
                ]
                .contains(&self.task.as_str())
                    && self.classes.is_empty(),
            "detection requires at least two class names; localization has no semantic classes"
        );
        ensure!(
            self.classes.iter().all(|s| !s.trim().is_empty())
                && self.classes.iter().collect::<BTreeSet<_>>().len() == self.classes.len(),
            "invalid class names"
        );
        ensure!(
            self.task == "text-recognition" || self.primary_metric != "recognition_cer",
            "recognition_cer requires text-recognition"
        );
        ensure!(
            self.task != "text-recognition" || self.primary_metric == "recognition_cer",
            "text-recognition requires recognition_cer"
        );
        ensure!(
            self.primary_metric != "class_aware_ap50" || self.task == "detection",
            "class-aware metric requires detection"
        );
        ensure!(
            ([64, 128, 256, 512].contains(&self.canvas)
                || self.task == "text-recognition" && self.canvas == 320),
            "canvas must be 64, 128, 256 or 512; reader training requires 320"
        );
        ensure!(self.optimizer == "adamw", "optimizer must be adamw");
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.0,
            "learning_rate must be finite and positive"
        );
        ensure!(
            self.weight_decay.is_finite() && self.weight_decay >= 0.0,
            "weight_decay must be finite and nonnegative"
        );
        ensure!(
            self.max_steps > 0 && self.eval_interval > 0,
            "max_steps and eval_interval must be positive"
        );
        ensure!(
            self.train_split != self.validation_split
                && self.train_split != "test"
                && self.validation_split != "test",
            "train and validation splits must differ and cannot be test"
        );
        ensure!(
            self.checkpoint_sha256.len() == 64
                && self
                    .checkpoint_sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "checkpoint_sha256 must be 64 lowercase hex digits"
        );
        Ok(())
    }
    fn box_kind(&self) -> BoxKind {
        if self.task == "text-localization" {
            BoxKind::Text
        } else {
            BoxKind::Object
        }
    }
    fn loss_config(&self) -> DetectionConfig {
        DetectionConfig {
            object_weight: if self.task == "text-localization" {
                0.0
            } else {
                1.0
            },
            text_weight: if self.task == "object-localization" {
                0.0
            } else {
                1.0
            },
            ..Default::default()
        }
    }
    fn lifecycle(&self, n: usize) -> life::TrainingConfig {
        life::TrainingConfig {
            optimizer: "adamw".into(),
            learning_rate: self.learning_rate,
            weight_decay: self.weight_decay,
            clip_global_norm: Some(1.0),
            schedule: Scheduler::Constant,
            epochs: 1,
            updates_per_epoch: self.max_steps,
            batch_size: 1,
            seed: self.seed,
            subset_rule: "all declared training records; seeded sampling with replacement".into(),
            subset_samples: n,
            focal_alpha: 0.25,
            focal_gamma: 2.0,
            object_weight: self.loss_config().object_weight,
            text_weight: self.loss_config().text_weight,
            size_weight: 1.0,
            offset_weight: 1.0,
            shuffle_targets: false,
            scope: if self.task == "text-recognition" {
                if self.reader_group == ReaderGroup::Output {
                    "reader CTC short-line v1; output projection only; width<=320; charset e7d27e53"
                        .into()
                } else {
                    format!(
                        "reader CTC short-line v2; group={:?}; width<=320; charset e7d27e53",
                        self.reader_group
                    )
                }
            } else if self.task == "localization"
                && self.classes.is_empty()
                && self.decoder == "reference"
                && self.primary_metric == "validation_loss"
                && self.confidence == 0.05
                && self.nms_iou == 0.5
            {
                "neck+head (encoder frozen)".into()
            } else {
                format!(
                    "neck+head; paramend-region-v2; classes={}; decoder={}; confidence={}; nms={}; selection={}",
                    serde_json::to_string(&self.classes).unwrap_or_default(),
                    self.decoder,
                    self.confidence,
                    self.nms_iou,
                    self.primary_metric
                )
            } + &self.adaptation_scope()
                + if self.checkpoint_format == "compact" {
                    "; source=original-compact; master=decoded-f32"
                } else {
                    ""
                },
        }
    }
    /// Identity suffix for the adaptation strategy. Empty for the frozen default, so an existing
    /// frozen run's `scope` and resume digest are unchanged.
    fn adaptation_scope(&self) -> String {
        if self.adaptation.groups.is_empty() {
            return String::new();
        }
        format!(
            "; selective-encoder groups={}; encoder_lr={}",
            serde_json::to_string(&self.adaptation.groups).unwrap_or_default(),
            self.encoder_learning_rate
        )
    }
}
/// Canonical manifest. Boxes are half-open, zero-origin original-image pixels.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Dataset identifier recorded with the run.
    pub dataset_id: String,
    /// How the images were obtained.
    pub source: String,
    /// Permitted use and attribution for these images.
    pub license: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// Class names in index order. Required when any record carries class ids.
    pub class_names: Vec<String>,
    /// The images, in file order.
    pub records: Vec<Record>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// A dataset manifest field.
pub struct Record {
    /// Stable image identifier, unique within the manifest.
    pub id: String,
    /// Image path, resolved relative to the dataset root. Absolute paths and parent traversal are refused.
    pub image: PathBuf,
    /// SHA-256 of the image file, checked before the image is used.
    pub sha256: String,
    /// Decoded width in pixels; must match the file.
    pub width: usize,
    /// Decoded height in pixels; must match the file.
    pub height: usize,
    /// One of the declared splits. A group or image hash may not cross splits.
    pub split: String,
    /// Capture or subject grouping. Related images share a group so they cannot be split across train and validation.
    pub group: String,
    /// Half-open `[xmin, ymin, xmax, ymax]` boxes in ORIGINAL-image pixels.
    pub boxes: Vec<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// Class index per box, into the config class list. Absent means class-agnostic localization.
    pub class_ids: Vec<usize>,
    /// Optional transcription per box. Required by text-recognition; never inferred from filenames.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transcriptions: Vec<String>,
}
fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn file_hash(p: &Path) -> Result<String> {
    Ok(hash(
        &fs::read(p).with_context(|| format!("read {}", p.display()))?,
    ))
}
fn write_json(p: &Path, v: &impl Serialize) -> Result<()> {
    fs::write(p, serde_json::to_vec_pretty(v)?)?;
    Ok(())
}
fn image_path(root: &Path, r: &Record) -> Result<PathBuf> {
    ensure!(
        !r.image.is_absolute()
            && r.image
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_))),
        "record {}: image must be a relative path without parent traversal",
        r.id
    );
    let p = fs::canonicalize(root.join(&r.image))
        .with_context(|| format!("record {}: missing {}", r.id, r.image.display()))?;
    ensure!(
        p.starts_with(fs::canonicalize(root)?),
        "record {}: image symlink escapes dataset_root",
        r.id
    );
    Ok(p)
}
/// Validate active-split images, all box metadata, and split separation.
///
/// Image files outside the configured train and validation splits are not read.
/// Their identifiers, hashes, groups, and annotation metadata still participate
/// in the split checks. This keeps sealed images closed during preflight.
pub fn validate_dataset(c: &Config) -> Result<Manifest> {
    let m: Manifest = serde_json::from_slice(&fs::read(&c.manifest)?)?;
    ensure!(
        !m.dataset_id.is_empty() && !m.source.is_empty() && !m.license.is_empty(),
        "dataset identity, source and license are required"
    );
    ensure!(
        m.class_names.iter().all(|n| !n.trim().is_empty())
            && m.class_names.iter().collect::<BTreeSet<_>>().len() == m.class_names.len(),
        "empty or duplicate class names"
    );
    ensure!(
        c.classes.is_empty() || c.classes == m.class_names,
        "config and manifest class mappings differ"
    );
    let mut ids = BTreeSet::new();
    let mut groups = BTreeMap::new();
    let mut hashes = BTreeMap::new();
    for r in &m.records {
        ensure!(
            ids.insert(&r.id) && !r.id.is_empty() && !r.group.is_empty(),
            "record {}: duplicate/empty id or empty group",
            r.id
        );
        for (key, table) in [(&r.group, &mut groups), (&r.sha256, &mut hashes)] {
            if let Some(split) = table.insert(key.clone(), r.split.clone()) {
                ensure!(
                    split == r.split,
                    "record {}: shared group or image hash crosses splits",
                    r.id
                );
            }
        }
        ensure!(
            !r.image.is_absolute()
                && r.image
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_)))
                && r.width > 0
                && r.height > 0,
            "record {}: invalid image metadata",
            r.id
        );
        if r.split == c.train_split || r.split == c.validation_split {
            let p = image_path(&c.dataset_root, r)?;
            ensure!(
                file_hash(&p)? == r.sha256,
                "record {}: image SHA-256 mismatch",
                r.id
            );
            let im = image::open(&p).with_context(|| format!("record {}: decode image", r.id))?;
            ensure!(
                im.width() as usize == r.width && im.height() as usize == r.height,
                "record {}: image dimensions do not match manifest",
                r.id
            );
        }
        ensure!(
            r.class_ids.is_empty() && m.class_names.is_empty()
                || r.class_ids.len() == r.boxes.len()
                    && r.class_ids.iter().all(|i| *i < m.class_names.len()),
            "record {}: class IDs must align one-to-one with boxes and class_names",
            r.id
        );
        ensure!(
            r.transcriptions.is_empty() || r.transcriptions.len() == r.boxes.len(),
            "record {}: transcription count differs from boxes",
            r.id
        );
        ensure!(
            c.task != "text-recognition" || r.transcriptions.len() == r.boxes.len(),
            "text-recognition requires transcriptions for every box"
        );
        if c.task == "text-recognition" {
            for text in &r.transcriptions {
                ensure!(
                    !text.is_empty()
                        && text
                            .chars()
                            .all(|ch| crate::ocr_pipeline::MIRAGE_CHARSET.contains(ch)),
                    "record {}: empty or unsupported reader transcription",
                    r.id
                );
            }
        }
        for b in &r.boxes {
            ensure!(
                b.iter().all(|v| v.is_finite())
                    && b[0] >= 0.0
                    && b[1] >= 0.0
                    && b[2] > b[0]
                    && b[3] > b[1]
                    && b[2] <= r.width as f32
                    && b[3] <= r.height as f32,
                "record {}: invalid box {:?}; expected original pixels [xmin,ymin,xmax,ymax]",
                r.id,
                b
            );
        }
    }
    for split in [&c.train_split, &c.validation_split] {
        ensure!(
            m.records.iter().any(|r| &r.split == split),
            "empty declared split {split}"
        );
    }
    Ok(m)
}
#[derive(Clone)]
struct EncodedOf<C: Backend> {
    e: Tensor<C, 3>,
    s16: Tensor<C, 4>,
    s8: Tensor<C, 4>,
    frame: crate::pipeline::Frame,
}
type Encoded = EncodedOf<NdArray<f32>>;

/// Process-local cache of frozen-encoder outputs for the `frozen-encoder` strategy.
///
/// The encoder is a constant on this path, so the letterboxed image, `e`, `s16`, `s8` and frame
/// are identical for every visit to a record. Caching them removes repeated image decoding and
/// encoder work from the complete training step without changing the head arithmetic.
///
/// The cache is lazy and bounded: a record whose features would exceed the byte budget is
/// recomputed instead of retained. It lives for one process, is keyed by the manifest's unique
/// record id, and is invalidated by process exit. `frozen-encoder` only — a `selective-encoder`
/// run changes encoder weights every step, so it never builds this cache.
///
/// Set `PARAMEND_FEATURE_CACHE_MB` to change the budget (default 2048) or
/// `PARAMEND_DISABLE_FEATURE_CACHE=1` for the matched uncached control.
struct FrozenFeatures {
    entries: std::collections::HashMap<String, Encoded>,
    bytes: usize,
    limit_bytes: usize,
    enabled: bool,
    source_identity: String,
    hits: u64,
    misses: u64,
    uncached: u64,
}
impl FrozenFeatures {
    fn new() -> Self {
        let enabled = std::env::var_os("PARAMEND_DISABLE_FEATURE_CACHE").is_none();
        let limit_bytes = std::env::var("PARAMEND_FEATURE_CACHE_MB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .map_or(2048, |mb| mb)
            .saturating_mul(1024 * 1024);
        Self {
            entries: std::collections::HashMap::new(),
            bytes: 0,
            limit_bytes,
            enabled,
            source_identity: String::new(),
            hits: 0,
            misses: 0,
            uncached: 0,
        }
    }
    fn get(&mut self, id: &str) -> Option<Encoded> {
        if !self.enabled {
            return None;
        }
        let found = self.entries.get(id).cloned();
        if found.is_some() {
            self.hits += 1;
        }
        found
    }
    fn insert(&mut self, id: String, x: &Encoded) {
        if !self.enabled {
            return;
        }
        self.misses += 1;
        let bytes = encoded_bytes(x);
        if self.bytes.saturating_add(bytes) > self.limit_bytes {
            self.uncached += 1;
            return;
        }
        self.bytes += bytes;
        self.entries.insert(id, x.clone());
    }
    fn stats(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "source_identity": self.source_identity,
            "entries": self.entries.len(),
            "bytes": self.bytes,
            "limit_bytes": self.limit_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "uncached_records": self.uncached,
        })
    }
}
fn encoded_bytes(x: &Encoded) -> usize {
    let elements = x.e.dims().iter().product::<usize>()
        + x.s16.dims().iter().product::<usize>()
        + x.s8.dims().iter().product::<usize>();
    elements * std::mem::size_of::<f32>()
}
/// Letterbox one record and run whichever encoder backend the caller holds.
///
/// The frozen path passes an `NdArray` encoder; the selective path passes an autodiff encoder
/// whose selected tensors are graph leaves. Everything downstream is generic so both paths use
/// one implementation.
fn encode_backend<C: Backend>(
    c: &Config,
    encoder: &Encoder<C>,
    r: &Record,
) -> Result<EncodedOf<C>> {
    let rgb = image::open(image_path(&c.dataset_root, r)?)?.to_rgb8();
    let p = crate::pipeline::letterbox_at(c.canvas, rgb.as_raw(), [r.width, r.height])?;
    let (e, s16, s8) = encoder.forward_dense(
        Tensor::from_data(TensorData::new(p.data, p.shape), &C::Device::default()),
        p.frame.extent[1],
        p.frame.extent[0],
    )?;
    Ok(EncodedOf {
        e,
        s16,
        s8,
        frame: p.frame,
    })
}
fn encode(c: &Config, encoder: &Encoder<NdArray<f32>>, r: &Record) -> Result<Encoded> {
    encode_backend(c, encoder, r)
}
/// Frozen encoder features, served from the bounded cache when one is supplied.
fn encode_any(
    c: &Config,
    encoder: &Encoder<NdArray<f32>>,
    r: &Record,
    cache: Option<&mut FrozenFeatures>,
) -> Result<Encoded> {
    if let Some(cache) = cache {
        if let Some(x) = cache.get(&r.id) {
            return Ok(x);
        }
        let x = encode(c, encoder, r)?;
        cache.insert(r.id.clone(), &x);
        return Ok(x);
    }
    encode(c, encoder, r)
}
/// Move already-computed host features into the autodiff backend as constants.
fn to_backend<C: Backend>(x: &Encoded) -> EncodedOf<C> {
    let device = C::Device::default();
    fn transfer<C: Backend, const D: usize>(
        t: Tensor<NdArray<f32>, D>,
        device: &C::Device,
    ) -> Tensor<C, D> {
        Tensor::from_data(t.into_data(), device)
    }
    EncodedOf {
        e: transfer(x.e.clone(), &device),
        s16: transfer(x.s16.clone(), &device),
        s8: transfer(x.s8.clone(), &device),
        frame: x.frame,
    }
}
fn raw<C: Backend>(x: &EncodedOf<C>, neck: &NeckParams<C>, canvas: usize) -> Result<Tensor<C, 4>> {
    let device = C::Device::default();
    let d = mirage_neck(
        x.e.clone(),
        x.s16.clone(),
        x.s8.clone(),
        spatial_mask(
            canvas,
            canvas,
            x.frame.extent[1],
            x.frame.extent[0],
            16,
            &device,
        ),
        spatial_mask(
            canvas,
            canvas,
            x.frame.extent[1],
            x.frame.extent[0],
            8,
            &device,
        ),
        neck,
    )?;
    Ok(mirage_detection_head(d, neck)?)
}
fn targets<C: Backend>(
    x: &EncodedOf<C>,
    r: &Record,
    canvas: usize,
    kind: BoxKind,
) -> Result<crate::DetectionTargets<C>> {
    // The inherited target API expresses valid extents in a virtual 512-pixel canvas.
    // Boxes already use fractions from the actual rounded image frame.
    let geometry = PreprocessGeometry {
        source_width: r.width,
        source_height: r.height,
        width: x.frame.extent[0] * 512 / canvas,
        height: x.frame.extent[1] * 512 / canvas,
        ratio: 512.0 / r.width.max(r.height) as f64,
    };
    let boxes = r
        .boxes
        .iter()
        .map(|b| BoxTarget {
            canvas_box: x.frame.forward(*b),
            kind,
        })
        .collect::<Vec<_>>();
    Ok(encode_detection_targets(
        &boxes,
        &geometry,
        canvas / 8,
        &C::Device::default(),
    )?)
}
fn truth<C: Backend>(x: &EncodedOf<C>, r: &Record, kind: BoxKind) -> Vec<DetectedBox> {
    r.boxes
        .iter()
        .map(|b| DetectedBox {
            canvas_box: x.frame.forward(*b),
            score: 1.0,
            kind,
            cell: [0, 0],
        })
        .collect()
}
#[derive(Clone, Serialize, Deserialize)]
struct Prediction {
    id: String,
    image: PathBuf,
    truth: Vec<[f32; 4]>,
    boxes: Vec<[f32; 4]>,
    scores: Vec<f32>,
    #[serde(default)]
    class_ids: Vec<usize>,
    #[serde(default)]
    class_probabilities: Vec<f32>,
    #[serde(default)]
    objectness: Vec<f32>,
    #[serde(default)]
    cells: Vec<[usize; 2]>,
}
#[derive(Clone, Serialize, Deserialize)]
struct Evaluation {
    loss: f64,
    mean_image_ap50: f64,
    precision: f64,
    recall: f64,
    predictions: Vec<Prediction>,
    #[serde(default)]
    dataset_metrics: Option<crate::detection_metrics::Metrics>,
    #[serde(default)]
    proposal_metrics: Option<crate::detection_metrics::Metrics>,
}
fn score(pred: &[DetectedBox], truth: &[DetectedBox]) -> (f64, f64, f64) {
    let m = evaluate_detection(pred, truth, 0.5);
    (m.mean_average_precision, m.precision, m.recall)
}
// This function has concrete non-autodiff types. No validation graph can be retained.
fn evaluate(
    c: &Config,
    encoder: &Encoder<NdArray<f32>>,
    params: &ParamMap,
    records: &[&Record],
    mut cache: Option<&mut FrozenFeatures>,
) -> Result<Evaluation> {
    let neck = neck_from_param_map::<NdArray<f32>>(params, &NdArrayDevice::Cpu)?;
    let mut result = Evaluation {
        loss: 0.0,
        mean_image_ap50: 0.0,
        precision: 0.0,
        recall: 0.0,
        predictions: Vec::new(),
        dataset_metrics: None,
        proposal_metrics: None,
    };
    for r in records {
        let x = encode_any(c, encoder, r, cache.as_deref_mut())?;
        let raw = raw(&x, &neck, c.canvas)?;
        let (loss, _) = detection_loss(
            raw.clone(),
            &targets::<NdArray<f32>>(&x, r, c.canvas, c.box_kind())?,
            &c.loss_config(),
        )?;
        result.loss += f64::from(loss.into_scalar());
        let pred = proposals(
            raw,
            &x.frame,
            c,
            if c.decoder == "reference" {
                c.confidence
            } else {
                0.0
            },
        )?;
        // Historical continuity: per-image 11-point AP on unclipped canvas boxes, confidence .05.
        let historical = pred
            .iter()
            .filter(|p| p.score >= 0.05)
            .copied()
            .collect::<Vec<_>>();
        let (ap, p, rec) = score(&historical, &truth(&x, r, c.box_kind()));
        result.mean_image_ap50 += ap;
        result.precision += p;
        result.recall += rec;
        let named = name_proposals(&x, &pred, params, &c.classes, c.canvas)?;
        result.predictions.push(Prediction {
            id: r.id.clone(),
            image: r.image.clone(),
            truth: r.boxes.clone(),
            boxes: named.iter().map(|p| p.bbox).collect(),
            scores: named.iter().map(|p| p.confidence).collect(),
            class_ids: named.iter().map(|p| p.class_id).collect(),
            class_probabilities: named.iter().map(|p| p.class_probability).collect(),
            objectness: named.iter().map(|p| p.objectness).collect(),
            cells: named.iter().map(|p| p.cell).collect(),
        });
    }
    let samples = result
        .predictions
        .iter()
        .zip(records)
        .map(|(p, r)| crate::detection_metrics::Image {
            id: p.id.clone(),
            truth: p
                .truth
                .iter()
                .enumerate()
                .map(|(i, b)| crate::detection_metrics::Object {
                    bbox: *b,
                    class_id: if c.classes.is_empty() {
                        0
                    } else {
                        r.class_ids[i]
                    },
                    score: 1.,
                })
                .collect(),
            predictions: p
                .boxes
                .iter()
                .enumerate()
                .map(|(i, b)| crate::detection_metrics::Object {
                    bbox: *b,
                    class_id: p.class_ids[i],
                    score: p.scores[i],
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    let thresholds = [
        c.confidence,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ];
    result.dataset_metrics = Some(crate::detection_metrics::evaluate(
        &samples,
        c.classes.len().max(1),
        &thresholds,
    )?);
    let mut agnostic = samples;
    for (im, p) in agnostic.iter_mut().zip(&result.predictions) {
        for t in &mut im.truth {
            t.class_id = 0;
        }
        for (t, s) in im.predictions.iter_mut().zip(&p.objectness) {
            t.class_id = 0;
            t.score = *s;
        }
    }
    result.proposal_metrics = Some(crate::detection_metrics::evaluate(
        &agnostic,
        1,
        &thresholds,
    )?);
    let n = records.len() as f64;
    result.loss /= n;
    result.mean_image_ap50 /= n;
    result.precision /= n;
    result.recall /= n;
    ensure!(result.loss.is_finite(), "nonfinite validation loss");
    Ok(result)
}
/// Canonical hash of every encoder tensor that the declared groups do **not** make trainable.
///
/// Both a frozen run and a selective run record this: it is the identity of the pretrained
/// capability the run promises not to touch. Excluding the selected prefixes is what makes the
/// hash comparable before and after a legitimate adaptation.
fn frozen_hash(encoder: &Encoder<NdArray<f32>>, trainable_prefixes: &[String]) -> Result<String> {
    let selection = TrainableGroups {
        prefixes: trainable_prefixes.to_vec(),
    };
    let mut map = ParamMap::new();
    for (name, shape) in &encoder.shapes {
        if selection.matches(name) {
            continue;
        }
        let value = match shape.len() {
            1 => inner_values(encoder.tensor::<1>(name))?,
            2 => inner_values(encoder.tensor::<2>(name))?,
            3 => inner_values(encoder.tensor::<3>(name))?,
            4 => inner_values(encoder.tensor::<4>(name))?,
            rank => anyhow::bail!("unsupported encoder tensor rank {rank}: {name}"),
        };
        map.insert(name.clone(), FlatTensor::new(shape.clone(), value)?);
    }
    Ok(resume::model_tensor_sha256(&map)?)
}

/// The base checkpoint's values for exactly the selected encoder tensors.
fn selected_encoder_params(
    encoder: &Encoder<NdArray<f32>>,
    selection: &AdaptationSelection,
) -> Result<ParamMap> {
    let mut map = ParamMap::new();
    for name in &selection.tensor_names {
        map.insert(
            name.clone(),
            FlatTensor::new(
                encoder.shapes[name].clone(),
                inner_values(encoder.weights[name].clone())?,
            )?,
        );
    }
    Ok(map)
}

/// The encoder to run for evaluation or inference: base weights with every trained tensor applied.
///
/// For a frozen run the weights map holds no encoder names and this is the base encoder exactly.
/// For a selective run it is the *adapted* encoder, so evaluation cannot silently score the head
/// on the original pretrained weights.
/// Build the immutable source used by both training and independent evaluation.
fn source_encoder(c: &Config) -> Result<Encoder<NdArray<f32>>> {
    ensure!(
        file_hash(&c.checkpoint)? == c.checkpoint_sha256,
        "source checkpoint SHA-256 mismatch"
    );
    if c.checkpoint_format == "compact" {
        let source = std::sync::Arc::new(crate::compact::VisualWeights::new(
            fs::read(&c.checkpoint)?.into(),
        )?);
        Encoder::from_compact(source, &NdArrayDevice::Cpu)
    } else {
        Encoder::from_checkpoint(
            &c.checkpoint,
            &NdArrayDevice::Cpu,
            TrainableGroups::default(),
        )
    }
}
fn source_neck(c: &Config) -> Result<ParamMap> {
    if c.checkpoint_format == "compact" {
        let source = crate::compact::VisualWeights::new(fs::read(&c.checkpoint)?.into())?;
        let bytes = source.component(
            neck::parameter_shapes()
                .into_iter()
                .map(|(n, s)| (n.into(), s)),
        )?;
        neck_param_map(&NeckParams::<B>::from_bytes(&bytes, &NdArrayDevice::Cpu)?)
    } else {
        neck_param_map(&NeckParams::<B>::from_checkpoint(
            &c.checkpoint,
            &NdArrayDevice::Cpu,
        )?)
    }
}
fn inference_encoder(c: &Config, params: &ParamMap) -> Result<Encoder<NdArray<f32>>> {
    if c.checkpoint_format == "compact" {
        source_encoder(c)
    } else {
        Encoder::from_checkpoint_with_overrides(
            &c.checkpoint,
            &NdArrayDevice::Cpu,
            TrainableGroups::default(),
            params,
        )
    }
}

fn split_hash(records: &[&Record]) -> Result<String> {
    Ok(hash(&serde_json::to_vec(records)?))
}
fn dataset_identity(
    c: &Config,
    m: &Manifest,
    train: &[&Record],
    val: &[&Record],
) -> Result<life::DatasetIdentity> {
    let h = file_hash(&c.manifest)?;
    Ok(life::DatasetIdentity {
        dataset_id: m.dataset_id.clone(),
        manifest_path: c.manifest.display().to_string(),
        manifest_sha256: h.clone(),
        dataset_sha256: h,
        train_samples: train.len(),
        eval_split: c.validation_split.clone(),
        eval_samples: val.len(),
        train_split_sha256: split_hash(train)?,
        eval_split_sha256: split_hash(val)?,
        test_samples_used: 0,
    })
}
/// Everything one optimization step produced, before the optimizer consumes it.
struct TrainStep {
    loss: f64,
    class_loss: Option<f64>,
    size_loss: f64,
    gradients: GradMap,
    encoder_grad_norm: f64,
    head_grad_norm: f64,
}

/// Sum of squared gradients for the selected encoder tensors and for everything else.
fn gradient_norms(grads: &GradMap, selection: &AdaptationSelection) -> (f64, f64) {
    let mut encoder = 0.0;
    let mut head = 0.0;
    for (name, gradient) in grads {
        let squared = gradient
            .values
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>();
        if selection.tensor_names.contains(name) {
            encoder += squared;
        } else {
            head += squared;
        }
    }
    (encoder.sqrt(), head.sqrt())
}

/// Sum of parameter-update norms reported by the optimizer, split the same way.
fn update_norms(
    report: &crate::optim::UpdateReport,
    selection: &AdaptationSelection,
) -> (f64, f64) {
    let mut encoder = 0.0;
    let mut head = 0.0;
    for (name, update) in &report.tensors {
        if selection.tensor_names.contains(name) {
            encoder += update.update_norm * update.update_norm;
        } else {
            head += update.update_norm * update.update_norm;
        }
    }
    (encoder.sqrt(), head.sqrt())
}

/// pools host vectors, and only the neck/head and classifier receive gradients.
fn train_step_frozen(
    c: &Config,
    encoder: &Encoder<NdArray<f32>>,
    params: &ParamMap,
    r: &Record,
    selection: &AdaptationSelection,
    cache: &mut FrozenFeatures,
) -> Result<TrainStep> {
    let device = NdArrayDevice::Cpu;
    let x = encode_any(c, encoder, r, Some(cache))?;
    let xb = to_backend::<B>(&x);
    let neck = neck_from_param_map::<B>(params, &device)?;
    let (detection, parts) = detection_loss(
        raw(&xb, &neck, c.canvas)?,
        &targets::<B>(&xb, r, c.canvas, c.box_kind())?,
        &c.loss_config(),
    )?;
    let class_head = if c.classes.is_empty() {
        None
    } else {
        Some(crate::region_classifier::Head::<B>::load(
            params,
            c.classes.len(),
        )?)
    };
    let class_loss = if let Some(h) = &class_head {
        if r.boxes.is_empty() {
            None
        } else {
            Some(h.loss(&region_features(&x, &r.boxes, c.canvas)?, &r.class_ids)?)
        }
    } else {
        None
    };
    let class_value = class_loss.as_ref().map(|l| scalar(l.clone())).transpose()?;
    let loss = if let Some(l) = class_loss {
        detection + l
    } else {
        detection
    };
    let value = scalar(loss.clone())?;
    ensure!(value.is_finite(), "nonfinite training loss");
    let grads = loss.backward();
    let (mut gradients, _) = neck_grad_map(&neck, &grads)?;
    if let Some(h) = &class_head {
        if r.boxes.is_empty() {
            for name in [
                crate::region_classifier::WEIGHT,
                crate::region_classifier::BIAS,
            ] {
                let p = &params[name];
                gradients.insert(
                    name.into(),
                    FlatTensor::new(p.shape.clone(), vec![0.; p.numel()])?,
                );
            }
        } else {
            gradients.extend(h.gradients(&grads)?);
        }
    }
    let (encoder_grad_norm, head_grad_norm) = gradient_norms(&gradients, selection);
    Ok(TrainStep {
        loss: value,
        class_loss: class_value,
        size_loss: parts.size,
        gradients,
        encoder_grad_norm,
        head_grad_norm,
    })
}

/// The selective path: the encoder runs on the autodiff backend, the region features stay a
/// tensor, and every selected encoder tensor receives a real gradient.
fn train_step_selective(
    c: &Config,
    encoder: &Encoder<B>,
    params: &ParamMap,
    r: &Record,
    selection: &AdaptationSelection,
) -> Result<TrainStep> {
    let device = NdArrayDevice::Cpu;
    let x = encode_backend::<B>(c, encoder, r)?;
    let neck = neck_from_param_map::<B>(params, &device)?;
    let (detection, parts) = detection_loss(
        raw(&x, &neck, c.canvas)?,
        &targets::<B>(&x, r, c.canvas, c.box_kind())?,
        &c.loss_config(),
    )?;
    let class_head = if c.classes.is_empty() {
        None
    } else {
        Some(crate::region_classifier::Head::<B>::load(
            params,
            c.classes.len(),
        )?)
    };
    let class_loss = if let Some(h) = &class_head {
        if r.boxes.is_empty() {
            None
        } else {
            let boxes = r
                .boxes
                .iter()
                .map(|b| x.frame.forward(*b))
                .collect::<Vec<_>>();
            let valid = [
                x.frame.extent[0] as f32 / c.canvas as f32,
                x.frame.extent[1] as f32 / c.canvas as f32,
            ];
            let pooled = crate::region_classifier::pooled_tensor_regions(
                x.e.clone(),
                c.canvas / 32,
                &boxes,
                valid,
            )?;
            Some(h.loss_tensor(
                crate::region_classifier::rms_normalize(pooled),
                &r.class_ids,
            )?)
        }
    } else {
        None
    };
    let class_value = class_loss.as_ref().map(|l| scalar(l.clone())).transpose()?;
    let loss = if let Some(l) = class_loss {
        detection + l
    } else {
        detection
    };
    let value = scalar(loss.clone())?;
    ensure!(value.is_finite(), "nonfinite training loss");
    let grads = loss.backward();
    let (mut gradients, _) = neck_grad_map(&neck, &grads)?;
    if let Some(h) = &class_head {
        if r.boxes.is_empty() {
            for name in [
                crate::region_classifier::WEIGHT,
                crate::region_classifier::BIAS,
            ] {
                let p = &params[name];
                gradients.insert(
                    name.into(),
                    FlatTensor::new(p.shape.clone(), vec![0.; p.numel()])?,
                );
            }
        } else {
            gradients.extend(h.gradients(&grads)?);
        }
    }
    gradients.extend(encoder.gradient_map(&grads)?);
    let (encoder_grad_norm, head_grad_norm) = gradient_norms(&gradients, selection);
    Ok(TrainStep {
        loss: value,
        class_loss: class_value,
        size_loss: parts.size,
        gradients,
        encoder_grad_norm,
        head_grad_norm,
    })
}

/// The exact trainable tensor set a run declares, so resume can refuse a different one.
fn expected_trainable_names(selection: &AdaptationSelection, classes: usize) -> BTreeSet<String> {
    let mut names = neck::parameter_shapes()
        .into_iter()
        .map(|(name, _)| name.to_owned())
        .collect::<BTreeSet<_>>();
    if classes >= 2 {
        names.insert(crate::region_classifier::WEIGHT.to_owned());
        names.insert(crate::region_classifier::BIAS.to_owned());
    }
    names.extend(selection.tensor_names.iter().cloned());
    names
}

/// Refuse a resumed parameter map whose names differ from the declared trainable set.
///
/// This catches missing members, unexpected tensors and a checkpoint that carries both an old and
/// a new classifier key at once. The error names the missing and unexpected keys.
fn validate_resume_trainable_names(
    selection: &AdaptationSelection,
    classes: usize,
    params: &ParamMap,
) -> Result<()> {
    let expected = expected_trainable_names(selection, classes);
    let actual = params.keys().cloned().collect::<BTreeSet<_>>();
    ensure!(
        actual == expected,
        "resume weights do not match the declared trainable set; missing {:?}, unexpected {:?}",
        expected.difference(&actual).collect::<Vec<_>>(),
        actual.difference(&expected).collect::<Vec<_>>()
    );
    Ok(())
}

/// Optimizer groups for the strategy. The encoder group is declared first because the first
/// matching group owns a parameter, and the head group's empty prefix is the fallback.
fn optimizer_groups(c: &Config, selection: &AdaptationSelection) -> Vec<GroupConfig> {
    let mut groups = Vec::new();
    if !selection.prefixes.is_empty() {
        groups.push(
            GroupConfig::new(
                "encoder",
                c.encoder_learning_rate,
                &selection
                    .prefixes
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            )
            .with_weight_decay(c.weight_decay)
            .with_clip(ClipConfig::global(1.0)),
        );
    }
    groups.push(
        GroupConfig::all(c.learning_rate)
            .with_weight_decay(c.weight_decay)
            .with_clip(ClipConfig::global(1.0)),
    );
    groups
}

#[allow(clippy::too_many_arguments)]
fn save(
    c: &Config,
    encoder: &Encoder<NdArray<f32>>,
    params: &ParamMap,
    optimizer: &dyn ParameterUpdate,
    order: &resume::Order,
    dataset: &life::DatasetIdentity,
    config: &life::TrainingConfig,
    selection: &AdaptationSelection,
) -> Result<PathBuf> {
    let step = optimizer.step_count();
    let dir = c.output.join("checkpoints");
    fs::create_dir_all(&dir)?;
    let weights = dir.join(format!("weights-step{step:06}.safetensors"));
    resume::save_model_weights(params, &weights)?;
    let frozen = frozen_hash(encoder, &selection.prefixes)?;
    let classifier = if c.classes.is_empty() {
        String::new()
    } else {
        format!(
            " + Paramend region classifier v2; classes={}",
            serde_json::to_string(&c.classes)?
        )
    };
    let architecture = if c.checkpoint_format == "compact" {
        "Mirage original compact frozen encoder + decoded FP32 trainable neck/head master".into()
    } else if c.task == "text-recognition" {
        if c.reader_group == ReaderGroup::Output {
            // Keep the existing model identity for default-reader recovery.
            "Mirage reader CTC; output projection trained, encoder and reader feature extractor frozen".into()
        } else {
            format!(
                "Mirage reader CTC; original {:?} group; remaining original tensors frozen",
                c.reader_group
            )
        }
    } else if selection.groups.is_empty() {
        format!("Mirage frozen encoder + trainable neck and detection head{classifier}")
    } else {
        format!(
            "Mirage selectively adapted encoder groups={} ({} trainable / {} frozen tensors, {} trainable / {} frozen parameters) + trainable neck{classifier}",
            serde_json::to_string(&selection.groups)?,
            selection.tensor_names.len(),
            selection.frozen_tensors,
            selection.parameters,
            selection.frozen_parameters
        )
    };
    let backend = if c.task == "text-recognition" {
        if c.reader_group == ReaderGroup::Output {
            "burn NdArray evaluation; Autodiff<NdArray> CTC output projection".into()
        } else {
            "burn NdArray evaluation; Autodiff<NdArray> original reader CTC".into()
        }
    } else if selection.groups.is_empty() {
        "burn 0.20.1 NdArray encoder/evaluation; Autodiff<NdArray> neck training".to_owned()
    } else {
        "burn 0.20.1 NdArray evaluation; Autodiff<NdArray> selective encoder + neck training"
            .to_owned()
    };
    let state = life::TrainingState::new(
        life::ModelIdentity {
            checkpoint_path: c.checkpoint.display().to_string(),
            checkpoint_sha256: c.checkpoint_sha256.clone(),
            frozen_tensor_sha256: frozen,
            frozen_tensors: selection.frozen_tensors,
            frozen_parameters: selection.frozen_parameters,
            architecture,
            canvas: c.canvas,
            grid: if c.task == "text-recognition" {
                80
            } else {
                c.canvas / 8
            },
            channels: if c.task == "text-recognition" {
                307
            } else {
                10
            },
        },
        life::WeightsReference {
            path: weights.display().to_string(),
            file_sha256: file_hash(&weights)?,
            model_tensor_sha256: resume::model_tensor_sha256(params)?,
            tensors: params.len(),
            elements: params.values().map(FlatTensor::numel).sum(),
        },
        life::TrainableIdentity {
            scope: config.scope.clone(),
            encoder_prefixes: selection.prefixes.clone(),
            tensors: params.keys().cloned().collect(),
            parameters: params.values().map(FlatTensor::numel).sum(),
            tensor_sha256: life::trainable_tensor_sha256(params)?,
        },
        dataset.clone(),
        config.clone(),
        life::source_revision(Path::new(env!("CARGO_MANIFEST_DIR"))),
        life::BackendIdentity {
            name: backend,
            device: "cpu".into(),
            dtype: "f32".into(),
            deterministic_order: true,
            hconv_kernel: format!("{:?}", encoder.hconv_kernel()),
            dwconv_kernel: format!("{:?}", encoder.dwconv_kernel()),
        },
        resume::TrainingCheckpoint::new(
            resume::model_tensor_sha256(params)?,
            optimizer.state(),
            Scheduler::Constant,
            resume::Progress {
                samples_seen: step,
                epoch: step / config.subset_samples as u64,
                sample_in_epoch: step % config.subset_samples as u64,
            },
            order.state(),
            config.digest()?,
        )?,
    )?;
    let path = dir.join(format!("state-step{step:06}.json"));
    state.save(&path)?;
    Ok(path)
}

/// Resolve and describe the declared adaptation without reading images or a checkpoint.
///
/// This is what `paramend adaptation CONFIG` prints and what `train --validate-only` appends, so a
/// developer can see the exact tensors a group selects before spending a training run on it.
pub fn adaptation_summary(c: &Config) -> Result<Value> {
    c.validate()?;
    let selection = crate::encoder::resolve_adaptation(&c.adaptation.groups)?;
    Ok(json!({
        "strategy": c.strategy,
        "checkpoint_format": c.checkpoint_format,
        "source_sha256": c.checkpoint_sha256,
        "task": c.task,
        "canvas": c.canvas,
        "groups": selection.groups,
        "prefixes": selection.prefixes,
        "trainable_encoder_tensors": selection.tensor_names,
        "trainable_encoder_tensor_count": selection.tensor_names.len(),
        "trainable_encoder_parameters": selection.parameters,
        "frozen_encoder_tensor_count": selection.frozen_tensors,
        "frozen_encoder_parameters": selection.frozen_parameters,
        "head_learning_rate": c.learning_rate,
        "encoder_learning_rate": if selection.groups.is_empty() { Value::Null } else { json!(c.encoder_learning_rate) },
        "optimizer_groups": if selection.groups.is_empty() {
            json!([{"name": "all", "learning_rate": c.learning_rate}])
        } else {
            json!([
                {"name": "encoder", "learning_rate": c.encoder_learning_rate, "prefixes": selection.prefixes},
                {"name": "all", "learning_rate": c.learning_rate}
            ])
        },
        "available_groups": crate::encoder::ADAPTATION_GROUPS.iter().map(|g| json!({
            "name": g.name, "description": g.description, "prefixes": g.prefixes
        })).collect::<Vec<_>>(),
    }))
}

/// Run the supported lifecycle. `stop_after` makes a recoverable interruption for resume checks.
pub fn train(c: Config, stop_after: Option<u64>) -> Result<PathBuf> {
    c.validate()?;
    if c.task == "text-recognition" {
        return recognition::train(c, stop_after);
    }
    ensure!(
        file_hash(&c.checkpoint)? == c.checkpoint_sha256,
        "base checkpoint SHA-256 mismatch"
    );
    let selection = crate::encoder::resolve_adaptation(&c.adaptation.groups)?;
    let selective = !selection.groups.is_empty();
    let m = validate_dataset(&c)?;
    ensure!(
        !c.output.exists(),
        "output {} already exists; choose a new directory (resume also writes a new segment)",
        c.output.display()
    );
    let train = m
        .records
        .iter()
        .filter(|r| r.split == c.train_split)
        .collect::<Vec<_>>();
    let val = m
        .records
        .iter()
        .filter(|r| r.split == c.validation_split)
        .collect::<Vec<_>>();
    let dataset = dataset_identity(&c, &m, &train, &val)?;
    let config = c.lifecycle(train.len());
    let device = NdArrayDevice::Cpu;
    let base_encoder = source_encoder(&c)?;
    let frozen_before = frozen_hash(&base_encoder, &selection.prefixes)?;
    let mut original = source_neck(&c)?;
    if !c.classes.is_empty() {
        crate::region_classifier::initialize(&mut original, c.classes.len(), c.seed)?;
    }
    if selective {
        for (name, tensor) in selected_encoder_params(&base_encoder, &selection)? {
            ensure!(
                original.insert(name.clone(), tensor).is_none(),
                "selected encoder tensor {name} collides with a trainable head name"
            );
        }
    }
    let mut params = original.clone();
    let mut order = resume::Order::new(c.seed);
    let mut optimizer: Box<dyn ParameterUpdate> =
        Box::new(AdamW::new(optimizer_groups(&c, &selection)));
    if let Some(path) = &c.resume {
        let state = life::TrainingState::load(path)?;
        ensure!(
            state.trainable.encoder_prefixes == selection.prefixes,
            "resume adaptation group differs; recorded prefixes {:?}, this config resolves to {:?}",
            state.trainable.encoder_prefixes,
            selection.prefixes
        );
        params = state.load_weights()?;
        ensure!(
            state.model.checkpoint_sha256 == c.checkpoint_sha256
                && state.model.canvas == c.canvas
                && state.model.frozen_tensor_sha256 == frozen_before,
            "resume base checkpoint/geometry/frozen tensors differ"
        );
        ensure!(
            state.dataset.manifest_sha256 == dataset.manifest_sha256
                && state.dataset.train_split_sha256 == dataset.train_split_sha256
                && state.dataset.eval_split_sha256 == dataset.eval_split_sha256,
            "resume dataset or splits differ"
        );
        ensure!(
            state.config == config,
            "resume training configuration differs; preserve seed, budget, optimizer and adaptation settings"
        );
        validate_resume_trainable_names(&selection, c.classes.len(), &params)?;
        let restored = life::resume(path, &params)?;
        order = resume::Order::restore(restored.state.rng());
        optimizer = restored.optimizer;
    }
    // The selective encoder is rebuilt from the authoritative parameter map, so a resumed run
    // starts from the restored encoder values rather than the base file.
    let mut train_encoder = if selective {
        let mut encoder = Encoder::<B>::from_checkpoint(
            &c.checkpoint,
            &device,
            TrainableGroups {
                prefixes: selection.prefixes.clone(),
            },
        )?;
        encoder.refresh_from_params(&params)?;
        Some(encoder)
    } else {
        None
    };
    let end = stop_after.unwrap_or(c.max_steps).min(c.max_steps);
    ensure!(
        end > optimizer.step_count(),
        "requested stop/budget is not beyond the resume step"
    );
    fs::create_dir_all(c.output.join("predictions"))?;
    fs::write(c.output.join("config.toml"), toml::to_string_pretty(&c)?)?;
    write_json(&c.output.join("manifest.json"), &m)?;
    let adaptation_document = json!({
        "strategy": c.strategy,
        "groups": selection.groups,
        "prefixes": selection.prefixes,
        "trainable_encoder_tensors": selection.tensor_names,
        "trainable_encoder_parameters": selection.parameters,
        "frozen_encoder_tensors": selection.frozen_tensors,
        "frozen_encoder_parameters": selection.frozen_parameters,
        "encoder_learning_rate": if selective { Some(c.encoder_learning_rate) } else { None },
        "head_learning_rate": c.learning_rate,
        "frozen_tensor_sha256": frozen_before,
        "checkpoint_format": c.checkpoint_format,
        "composition": if c.checkpoint_format == "compact" { "original compact source + original-format selected-record export; dense master is not a complete checkpoint" } else { "base checkpoint + saved trainable weights; encoder tensors outside the groups are never written" },
    });
    write_json(&c.output.join("adaptation.json"), &adaptation_document)?;
    write_json(
        &c.output.join("provenance.json"),
        &json!({"source":life::source_revision(Path::new(env!("CARGO_MANIFEST_DIR"))),"dataset":dataset,"base_sha256":c.checkpoint_sha256,"checkpoint_format":c.checkpoint_format,"feature_source":if c.checkpoint_format == "compact" { "actual original compact encoder; FP32 activations" } else { "FP32 checkpoint encoder" },"master_representation":"FP32 selected dense values","trainable_tensors":params.len(),"trainable_parameters":params.values().map(FlatTensor::numel).sum::<usize>(),"class_names":c.classes,"specialization":"Paramend region v2; area-pooled stride-32 features + linear softmax; not original Mirage semantic decoder","evaluation_backend":"NdArray<f32>, no autodiff","training_backend":if selective {"CPU; selective autodiff encoder groups + autodiff neck"} else {"CPU; frozen encoder NdArray<f32>, trainable neck Autodiff<NdArray<f32>>"},"adaptation":adaptation_document,"resume_parent":c.resume,"confidence":0.05,"iou":0.5,"selection":c.primary_metric,"decoder":c.decoder,"historical_metric":"mean_image_ap50 is mean per-image 11-point object localization AP50 at confidence .05; not dataset AP","precision":"fp32 activations and trainable master; starting weights identified by checkpoint_format"}),
    )?;
    let mut feature_cache = if selective {
        None
    } else {
        Some(FrozenFeatures {
            source_identity: format!(
                "{}:{}:canvas={}",
                c.checkpoint_format, c.checkpoint_sha256, c.canvas
            ),
            ..FrozenFeatures::new()
        })
    };
    let started = Instant::now();
    let initial_encoder = inference_encoder(&c, &original)?;
    let initial = evaluate(
        &c,
        &initial_encoder,
        &original,
        &val,
        feature_cache.as_mut(),
    )?;
    write_json(&c.output.join("predictions/original.json"), &initial)?;
    let baseline = nearest_neighbor(&c, &base_encoder, &train, &val, feature_cache.as_mut())?;
    let mut baseline_json = serde_json::to_value(&baseline)?;
    baseline_json["loss"] = Value::Null;
    write_json(&c.output.join("predictions/baseline.json"), &baseline_json)?;
    let mut best_selection = selection::restore(&c)?;
    let mut history = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(c.output.join("history.jsonl"))?;
    let first_step = optimizer.step_count();
    for step in first_step + 1..=end {
        let r = train[order
            .next_index(train.len())
            .context("empty training split")?];
        let outcome = if let Some(encoder) = train_encoder.as_mut() {
            train_step_selective(&c, encoder, &params, r, &selection)?
        } else {
            let cache = feature_cache
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("frozen strategy requires a feature cache"))?;
            train_step_frozen(&c, &base_encoder, &params, r, &selection, cache)?
        };
        ensure!(outcome.loss.is_finite(), "step {step}: nonfinite loss");
        let update = optimizer.step(&mut params, &outcome.gradients, &Scheduler::Constant)?;
        if let Some(encoder) = train_encoder.as_mut() {
            encoder.refresh_from_params(&params)?;
        }
        let (encoder_update, head_update) = update_norms(&update, &selection);
        let mut row = json!({
            "step": step,
            "sample": r.id,
            "loss": outcome.loss,
            "size_loss": outcome.size_loss,
            "class_loss": outcome.class_loss,
            "grad_norm_encoder": if selective { Some(outcome.encoder_grad_norm) } else { None },
            "grad_norm_head": outcome.head_grad_norm,
            "update_norm_encoder": if selective { Some(encoder_update) } else { None },
            "update_norm_head": head_update,
            "seconds": started.elapsed().as_secs_f64(),
            "rss_kib": memory_kib("VmRSS:")
        });
        if step % c.eval_interval == 0 || step == end {
            let eval_encoder = inference_encoder(&c, &params)?;
            let evaluation = evaluate(&c, &eval_encoder, &params, &val, feature_cache.as_mut())?;
            row["validation_loss"] = json!(evaluation.loss);
            row["validation_ap50"] = json!(evaluation.mean_image_ap50);
            row["dataset_ap50"] = json!(evaluation.dataset_metrics.as_ref().and_then(|m| m.ap50));
            row["proposal_ap50"] = json!(evaluation.proposal_metrics.as_ref().and_then(|m| m.ap50));
            let path = save(
                &c,
                &base_encoder,
                &params,
                optimizer.as_ref(),
                &order,
                &dataset,
                &config,
                &selection,
            )?;
            let selected_value = match c.primary_metric.as_str() {
                "dataset_ap50" | "proposal_ap50" => {
                    evaluation.proposal_metrics.as_ref().and_then(|m| m.ap50)
                }
                "class_aware_ap50" => evaluation.dataset_metrics.as_ref().and_then(|m| m.ap50),
                "validation_loss" => Some(evaluation.loss),
                _ => None,
            };
            selection::observe(
                &mut best_selection,
                &c.primary_metric,
                selected_value,
                &path,
            )?;
            selection::save(&best_selection, &path)?;
            row["selection_metric"] =
                json!(selection::metric(&c.primary_metric, selected_value)?.0);
            row["selection_value"] = json!(selected_value);
            row["checkpoint"] = json!(path);
            println!(
                "step {step}/{} loss {:.5} validation loss {:.5} localization AP50 {:.4}",
                c.max_steps, outcome.loss, evaluation.loss, evaluation.mean_image_ap50
            );
        }
        writeln!(history, "{}", serde_json::to_string(&row)?)?;
        history.flush()?;
    }
    let last = c
        .output
        .join(format!("checkpoints/state-step{end:06}.json"));
    let selected = best_selection.context("no validation checkpoint selected")?;
    let best_path = &selected.state;
    let best = life::TrainingState::load(best_path)?;
    let reloaded = best.load_weights()?;
    let reloaded_encoder = inference_encoder(&c, &reloaded)?;
    let final_eval = evaluate(
        &c,
        &reloaded_encoder,
        &reloaded,
        &val,
        feature_cache.as_mut(),
    )?;
    let final_again = evaluate(
        &c,
        &reloaded_encoder,
        &reloaded,
        &val,
        feature_cache.as_mut(),
    )?;
    ensure!(
        serde_json::to_vec(&final_eval)? == serde_json::to_vec(&final_again)?,
        "reloaded validation is not deterministic"
    );
    ensure!(
        frozen_before == frozen_hash(&base_encoder, &selection.prefixes)?,
        "frozen encoder changed"
    );
    // A trained encoder name outside the declared groups is a freeze-boundary defect, not a
    // reporting nuance: the checkpoint must contain exactly the declared trainable set.
    let encoder_names = base_encoder.shapes.keys().collect::<BTreeSet<_>>();
    let leaked = params
        .keys()
        .filter(|name| encoder_names.contains(name) && !selection.tensor_names.contains(name))
        .collect::<Vec<_>>();
    ensure!(
        leaked.is_empty(),
        "checkpoint holds encoder tensors outside the declared groups: {leaked:?}"
    );
    let changed_names = reloaded
        .iter()
        .filter(|(name, t)| original.get(*name) != Some(t))
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    let unchanged_names = params
        .keys()
        .filter(|name| !changed_names.contains(name))
        .cloned()
        .collect::<Vec<_>>();
    let changed = changed_names.len();
    let changed_encoder = changed_names
        .iter()
        .filter(|name| selection.tensor_names.contains(name))
        .count();
    let metrics = json!({"original":initial,"trained":final_eval,"baseline":baseline_json,"best_state":best_path,"last_state":last,"best_weights":best.weights.path,"best_weights_sha256":best.weights.file_sha256,"best_step":best.update_step(),"completed_steps":end,"segment_steps":end-first_step,"seconds":started.elapsed().as_secs_f64(),"updates_per_second_including_evaluation":(end-first_step) as f64/started.elapsed().as_secs_f64(),"peak_rss_kib":memory_kib("VmHWM:"),"frozen_before":frozen_before,"frozen_after":frozen_hash(&base_encoder, &selection.prefixes)?,"changed_trainable_tensors":changed,"changed_encoder_tensors":changed_encoder,"trainable_tensor_names":params.keys().cloned().collect::<Vec<_>>(),"changed_trainable_names":changed_names,"unchanged_trainable_names":unchanged_names,"frozen_encoder_tensors":selection.frozen_tensors,"frozen_encoder_parameters":selection.frozen_parameters,"execution_participation":{"encoder":if selective {"selected encoder tensors are tracked by autodiff; per-tensor gradients require separate diagnostics; other encoder tensors remain frozen"} else {"forward constant on frozen-encoder; receives no gradient"}, "trained":if selective {"selected encoder tensors, neck, head and optional classifier"} else {"neck, head and optional classifier"}, "frozen_ownership":"encoder tensors outside the selected groups are never written; frozen_before equals frozen_after"},"compact_records_modified":"none during training; the separate selected-record exporter supports mapped records and verifies ownership","trainable_tensors":params.len(),"trainable_parameters":params.values().map(FlatTensor::numel).sum::<usize>(),"adaptation":adaptation_document,"class_names":c.classes,"decoder":c.decoder,"primary_metric":c.primary_metric,"selection":selected,"reload_deterministic":true,"test_records_used":0,"feature_cache":feature_cache.as_ref().map_or_else(|| json!({"enabled":false,"reason":"selective-encoder recomputes moving encoder features"}), FrozenFeatures::stats),"export":{"status":"not run","supported":if c.checkpoint_format == "compact" { "original-format selected-record exporter; use immutable original FP32 codec origin; FP32-first ONNX package unsupported" } else { "two ONNX graphs, FP32, batch 1, deployment canvas follows training state" }}});
    write_json(&c.output.join("metrics.json"), &metrics)?;
    write_json(&c.output.join("predictions/trained.json"), &final_eval)?;
    report(&c.output)?;
    Ok(c.output)
}
fn feature(x: &Encoded) -> Result<Vec<f32>> {
    inner_values(x.e.clone().mean_dim(1).reshape([1, 512]))
}
fn nearest_neighbor(
    c: &Config,
    encoder: &Encoder<NdArray<f32>>,
    train: &[&Record],
    val: &[&Record],
    mut cache: Option<&mut FrozenFeatures>,
) -> Result<Evaluation> {
    let bank = train
        .iter()
        .map(|r| {
            let x = encode_any(c, encoder, r, cache.as_deref_mut())?;
            Ok((feature(&x)?, truth(&x, r, c.box_kind())))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut out = Evaluation {
        loss: 0.0,
        mean_image_ap50: 0.0,
        precision: 0.0,
        recall: 0.0,
        predictions: vec![],
        dataset_metrics: None,
        proposal_metrics: None,
    };
    for r in val {
        let x = encode_any(c, encoder, r, cache.as_deref_mut())?;
        let f = feature(&x)?;
        let nearest = bank
            .iter()
            .min_by(|a, b| cosine_distance(&f, &a.0).total_cmp(&cosine_distance(&f, &b.0)))
            .context("empty NN bank")?;
        // Copy normalized original coordinates, not source letterbox fractions.
        let idx = bank
            .iter()
            .position(|v| std::ptr::eq(v, nearest))
            .context("NN index")?;
        let source = train[idx];
        let boxes = source
            .boxes
            .iter()
            .map(|b| {
                [
                    b[0] / source.width as f32 * r.width as f32,
                    b[1] / source.height as f32 * r.height as f32,
                    b[2] / source.width as f32 * r.width as f32,
                    b[3] / source.height as f32 * r.height as f32,
                ]
            })
            .collect::<Vec<_>>();
        let pred = boxes
            .iter()
            .map(|b| DetectedBox {
                canvas_box: x.frame.forward(*b),
                score: 1.0,
                kind: c.box_kind(),
                cell: [0, 0],
            })
            .collect::<Vec<_>>();
        let (ap, p, rec) = score(&pred, &truth(&x, r, c.box_kind()));
        out.mean_image_ap50 += ap;
        out.precision += p;
        out.recall += rec;
        out.predictions.push(Prediction {
            id: r.id.clone(),
            image: r.image.clone(),
            truth: r.boxes.clone(),
            boxes,
            scores: vec![1.0; pred.len()],
            class_ids: vec![0; pred.len()],
            class_probabilities: vec![1.; pred.len()],
            objectness: vec![1.; pred.len()],
            cells: vec![[0, 0]; pred.len()],
        });
    }
    let n = val.len() as f64;
    out.mean_image_ap50 /= n;
    out.precision /= n;
    out.recall /= n;
    Ok(out)
}
fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    let dot = a
        .iter()
        .zip(b)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum::<f64>();
    let norm = |v: &[f32]| v.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
    1.0 - dot / (norm(a) * norm(b)).max(1e-30)
}
fn memory_kib(field: &str) -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|l| l.starts_with(field))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}
/// Evaluate a saved pair independently of the training process.
pub fn evaluate_checkpoint(config: &Path, state: &Path, output: &Path) -> Result<()> {
    let c = Config::load(config)?;
    if c.task == "text-recognition" {
        return recognition::evaluate_checkpoint(&c, state, output);
    }
    let m = validate_dataset(&c)?;
    let state = life::TrainingState::load(state)?;
    ensure!(
        file_hash(&c.checkpoint)? == state.model.checkpoint_sha256
            && file_hash(&c.manifest)? == state.dataset.manifest_sha256
            && c.canvas == state.model.canvas
            && c.validation_split == state.dataset.eval_split
            && c.lifecycle(state.dataset.train_samples).scope == state.config.scope,
        "evaluation config differs from checkpoint identity"
    );
    let params = state.load_weights()?;
    let encoder = inference_encoder(&c, &params)?;
    let records = m
        .records
        .iter()
        .filter(|r| r.split == c.validation_split)
        .collect::<Vec<_>>();
    let evaluation = evaluate(&c, &encoder, &params, &records, None)?;
    write_json(output, &evaluation)
}
fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
/// Rebuild a portable report from structured run artifacts. Images are embedded as data URIs.
pub fn report(run: &Path) -> Result<()> {
    let c: Config = toml::from_str(&fs::read_to_string(run.join("config.toml"))?)?;
    if c.task == "text-recognition" {
        return recognition::report(run);
    }
    let m: Value = serde_json::from_slice(&fs::read(run.join("metrics.json"))?)?;
    let original: &Value = &m["original"];
    let trained: &Value = &m["trained"];
    let base: &Value = &m["baseline"];
    let mut html = String::from(
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Paramend experiment</title><style>body{font:17px/1.6 system-ui;background:#f4f2ec;color:#17221c;margin:0}main{max-width:1100px;margin:auto;padding:48px 24px}h1{font-size:48px;line-height:1.1}h2{margin-top:48px}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #bbb}pre{overflow:auto;background:#e8e6de;padding:20px;font-size:12px}figure{margin:24px 0}svg{background:#ddd;width:100%;max-height:540px}small{color:#48574f}.gain{color:#246c46}</style><main><small>PARAMEND / LOCALIZATION EXPERIMENT</small><h1>A trained head.<br>A measured result.</h1>",
    );
    html.push_str(&format!("<p>Mirage frozen encoder. Trainable neck/head plus optional fixed-vocabulary region classifier. CPU FP32. Canvas {}. Batch 1. Test partition unused during training and selection.</p><table><tr><th>Validation</th><th>Original</th><th>Trained</th><th>Nearest neighbor</th></tr>",c.canvas));
    for (key, label) in [
        (
            "mean_image_ap50",
            "Historical mean image localization AP50 (.05)",
        ),
        ("precision", "Mean image precision"),
        ("recall", "Mean image recall"),
    ] {
        html.push_str(&format!(
            "<tr><td>{label}</td><td>{:.4}</td><td>{:.4}</td><td>{:.4}</td></tr>",
            original[key].as_f64().unwrap_or(0.0),
            trained[key].as_f64().unwrap_or(0.0),
            base[key].as_f64().unwrap_or(0.0)
        ));
    }
    html.push_str("</table>");
    if let Some(metrics) = trained.get("dataset_metrics").filter(|v| !v.is_null()) {
        html.push_str(&format!("<h2>Dataset detection quality</h2><p>Classes: {}. Primary selection: {}. Dataset AP50: {:.4}. AP75: {:.4}. These use global score ranking, one-to-one matching and 101 recall samples. Historical image AP above is a different protocol.</p><pre>{}</pre>",escape(&format!("{:?}",c.classes)),escape(&c.primary_metric),metrics["ap50"].as_f64().unwrap_or(0.),metrics["ap75"].as_f64().unwrap_or(0.),escape(&serde_json::to_string_pretty(&metrics["operating_points"])?)));
    }
    let delta = trained["mean_image_ap50"].as_f64().unwrap_or(0.0)
        - original["mean_image_ap50"].as_f64().unwrap_or(0.0);
    let beat = trained["mean_image_ap50"].as_f64().unwrap_or(0.0)
        > base["mean_image_ap50"].as_f64().unwrap_or(0.0);
    html.push_str(&format!("<p>Localization AP50 change: {delta:+.4}. Beat nearest neighbor: {beat}. Inspect small heads, extra boxes, and missed objects below. These are validation results from one seed and a small subset. They do not establish benchmark-wide accuracy or class-aware detection.</p><p>Best step: {}. Completed steps: {}. Runtime: {} seconds. Peak RSS: {} KiB. Frozen tensors unchanged: {}. Independent reload deterministic: {}.</p>",m["best_step"],m["completed_steps"],m["seconds"],m["peak_rss_kib"],m["frozen_before"]==m["frozen_after"],m["reload_deterministic"]));
    html.push_str("<h2>Learning history</h2><p>Training loss (gray), validation loss (green). Each value remains available in history.jsonl.</p>");
    let history = fs::read_to_string(run.join("history.jsonl"))?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let ymax = history
        .iter()
        .flat_map(|r| [r["loss"].as_f64(), r["validation_loss"].as_f64()])
        .flatten()
        .fold(0.01, f64::max);
    html.push_str("<svg viewBox='0 0 1000 220' role=img aria-label='Learning curves'>");
    for (key, color) in [("loss", "#8a8c87"), ("validation_loss", "#267147")] {
        let points = history
            .iter()
            .filter_map(|r| {
                r[key].as_f64().map(|v| {
                    format!(
                        "{:.2},{:.2}",
                        20.0 + 960.0 * r["step"].as_f64().unwrap_or(0.0)
                            / m["completed_steps"].as_f64().unwrap_or(1.0),
                        200.0 - 180.0 * v / ymax
                    )
                })
            })
            .collect::<Vec<_>>()
            .join(" ");
        html.push_str(&format!(
            "<polyline points='{points}' stroke='{color}' fill='none' stroke-width='2'/>"
        ));
    }
    html.push_str("</svg><h2>Before and after</h2><p>Ground truth: green. Original: orange. Trained: blue. Highest scoring 10 predictions shown per model. Files retain all predictions.</p>");
    let before: Evaluation = serde_json::from_value(original.clone())?;
    let after: Evaluation = serde_json::from_value(trained.clone())?;
    let manifest: Manifest = serde_json::from_slice(&fs::read(run.join("manifest.json"))?)?;
    html.push_str(&format!(
        "<p>Dataset: {}. Source: {}. License and attribution: {}.</p>",
        escape(&manifest.dataset_id),
        escape(&manifest.source),
        escape(&manifest.license)
    ));
    for (a, b) in before.predictions.iter().zip(&after.predictions).take(12) {
        let r = manifest
            .records
            .iter()
            .find(|r| r.id == a.id)
            .context("report record missing")?;
        let im = image::open(image_path(&c.dataset_root, r)?)?.to_rgb8();
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(im).write_to(&mut bytes, image::ImageFormat::Png)?;
        html.push_str(&format!("<figure><figcaption>{}</figcaption><svg viewBox='0 0 {} {}'><image width='{}' height='{}' href='data:image/png;base64,{}'/>",escape(&a.id),r.width,r.height,r.width,r.height,base64(&bytes.into_inner())));
        for (boxes, color) in [
            (&a.boxes, "#e58c26"),
            (&b.boxes, "#3f8bff"),
            (&a.truth, "#25d16e"),
        ] {
            for v in boxes.iter().take(10) {
                html.push_str(&format!("<rect x='{}' y='{}' width='{}' height='{}' fill='none' stroke='{color}' stroke-width='3'/>",v[0],v[1],v[2]-v[0],v[3]-v[1]));
            }
        }
        html.push_str("</svg></figure>");
    }
    let quality_path = run.join("deployment-matching-quality.json");
    if quality_path.is_file() {
        let quality: Value = serde_json::from_slice(&fs::read(quality_path)?)?;
        html.push_str(&format!("<h2>Independent deployment quality</h2><p>ONNX localization AP50 at canvas {}: {:.4}, across {} validation images. The independent runner preserves the measured training resolution.</p>", quality["canvas"], quality["mean_image_ap50"].as_f64().unwrap_or(0.0), quality["images"]));
    }
    let failure_path = run.join("failure-analysis.json");
    if failure_path.is_file() {
        let failure: Value = serde_json::from_slice(&fs::read(failure_path)?)?;
        html.push_str(&format!("<p>Visual diagnostic: best clipped-box IoU improved on {} images and deteriorated on {}. {} original IoU50 hits were lost; {} were gained. This diagnostic is separate from the primary AP scorer.</p>", failure["improved"], failure["deteriorated"], failure["lost_iou50"], failure["gained_iou50"]));
    }
    html.push_str(&format!("<h2>Deployment</h2><pre>{}</pre><p>Export uses two ONNX graphs at the canvas declared above. Export with the lifecycle state to preserve the training resolution. Independent parity and quality checks remain separate. FP16, BF16, INT8/4/3/2 and WASM training export are unsupported.</p><h2>Identity and reproduction</h2><p>Use config.toml, manifest.json, provenance.json and checkpoints beside this report. Resume segments each select their own best checkpoint by validation loss. Compare segments before deployment.</p><pre>{}</pre><h2>Configuration</h2><pre>{}</pre></main></html>",escape(&serde_json::to_string_pretty(&m["export"])?),escape(&fs::read_to_string(run.join("provenance.json"))?),escape(&toml::to_string_pretty(&c)?)));
    fs::write(run.join("report.html"), html)?;
    Ok(())
}
fn base64(bytes: &[u8]) -> String {
    const C: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in bytes.chunks(3) {
        let x = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            s.push(if i > c.len() {
                '='
            } else {
                C[((x >> (18 - 6 * i)) & 63) as usize] as char
            });
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_trainable_validation_rejects_missing_mixed_and_unexpected_keys() -> Result<()> {
        let selection = AdaptationSelection::frozen();
        let mut params = ParamMap::new();
        for (name, shape) in neck::parameter_shapes() {
            let count: usize = shape.iter().product();
            params.insert(name.to_owned(), FlatTensor::new(shape, vec![0.; count])?);
        }
        assert!(validate_resume_trainable_names(&selection, 0, &params).is_ok());
        // A declared classifier needs both members.
        assert!(validate_resume_trainable_names(&selection, 2, &params).is_err());
        params.insert(
            crate::region_classifier::WEIGHT.into(),
            FlatTensor::new(vec![crate::region_classifier::WIDTH, 2], vec![0.; 1024])?,
        );
        assert!(validate_resume_trainable_names(&selection, 2, &params).is_err());
        params.insert(
            crate::region_classifier::BIAS.into(),
            FlatTensor::new(vec![2], vec![0.; 2])?,
        );
        assert!(validate_resume_trainable_names(&selection, 2, &params).is_ok());
        // An unexpected tensor, including a second classifier-style key, is refused.
        params.insert(
            "paramend/region_v2_extra/kernel".into(),
            FlatTensor::new(vec![crate::region_classifier::WIDTH, 2], vec![0.; 1024])?,
        );
        assert!(validate_resume_trainable_names(&selection, 2, &params).is_err());
        Ok(())
    }

    fn encoded_fixture() -> Result<Encoded> {
        let device = NdArrayDevice::Cpu;
        Ok(Encoded {
            e: Tensor::<NdArray<f32>, 3>::zeros([512, 2, 2], &device),
            s16: Tensor::<NdArray<f32>, 4>::zeros([1, 1, 4, 4], &device),
            s8: Tensor::<NdArray<f32>, 4>::zeros([1, 1, 8, 8], &device),
            frame: crate::pipeline::Frame::new([64, 64], 64)?,
        })
    }

    #[test]
    fn frozen_feature_cache_counts_hits_and_reports_bytes() -> Result<()> {
        let x = encoded_fixture()?;
        let mut cache = FrozenFeatures {
            entries: std::collections::HashMap::new(),
            bytes: 0,
            limit_bytes: 1 << 20,
            enabled: true,
            source_identity: "test-fp32".into(),
            hits: 0,
            misses: 0,
            uncached: 0,
        };
        assert!(cache.get("a").is_none());
        cache.insert("a".into(), &x);
        assert!(cache.get("a").is_some());
        let stats = cache.stats();
        assert_eq!(stats["entries"], 1);
        assert_eq!(stats["hits"], 1);
        assert_eq!(stats["misses"], 1);
        assert_eq!(stats["bytes"], encoded_bytes(&x));
        assert_eq!(stats["uncached_records"], 0);
        Ok(())
    }

    #[test]
    fn frozen_feature_cache_skips_records_over_budget_and_can_be_disabled() -> Result<()> {
        let x = encoded_fixture()?;
        let mut tight = FrozenFeatures {
            entries: std::collections::HashMap::new(),
            bytes: 0,
            limit_bytes: encoded_bytes(&x) - 1,
            enabled: true,
            source_identity: "test-fp32".into(),
            hits: 0,
            misses: 0,
            uncached: 0,
        };
        tight.insert("a".into(), &x);
        assert!(tight.get("a").is_none());
        let stats = tight.stats();
        assert_eq!(stats["entries"], 0);
        assert_eq!(stats["bytes"], 0);
        assert_eq!(stats["uncached_records"], 1);

        let mut disabled = FrozenFeatures {
            entries: std::collections::HashMap::new(),
            bytes: 0,
            limit_bytes: 1 << 20,
            enabled: false,
            source_identity: "test-fp32".into(),
            hits: 0,
            misses: 0,
            uncached: 0,
        };
        disabled.insert("a".into(), &x);
        assert!(disabled.get("a").is_none());
        let stats = disabled.stats();
        assert_eq!(stats["entries"], 0);
        assert_eq!(stats["hits"], 0);
        assert_eq!(stats["misses"], 0);
        Ok(())
    }

    #[test]
    fn compact_source_rejects_incompatible_modes_and_binds_resume_scope() -> Result<()> {
        let mut c = Config {
            checkpoint_format: "compact".into(),
            checkpoint_sha256: "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237"
                .into(),
            task: "object-localization".into(),
            decoder: "valid-object".into(),
            ..Config::default()
        };
        c.validate()?;
        assert!(c.lifecycle(2).scope.contains("source=original-compact"));
        let compact_scope = c.lifecycle(2).scope;
        c.checkpoint_format = "fp32".into();
        assert_ne!(compact_scope, c.lifecycle(2).scope);
        c.checkpoint_format = "compact".into();
        c.checkpoint_sha256 = "0".repeat(64);
        assert!(c.validate().is_err());
        c.checkpoint_sha256 =
            "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237".into();
        c.task = "text-recognition".into();
        assert!(c.validate().is_err());
        c.task = "object-localization".into();
        c.strategy = "selective-encoder".into();
        assert!(c.validate().is_err());
        c.strategy = "frozen-encoder".into();
        c.checkpoint_format = "unknown".into();
        assert!(c.validate().is_err());
        Ok(())
    }

    #[test]
    fn source_caches_keep_same_record_separate() -> Result<()> {
        let x = encoded_fixture()?;
        let mut fp32 = FrozenFeatures {
            source_identity: "fp32:one:canvas=64".into(),
            ..FrozenFeatures::new()
        };
        let compact = FrozenFeatures {
            source_identity: "compact:two:canvas=64".into(),
            ..FrozenFeatures::new()
        };
        fp32.enabled = true;
        fp32.insert("same-record".into(), &x);
        assert!(fp32.get("same-record").is_some());
        assert!(compact.entries.is_empty());
        assert_ne!(
            fp32.stats()["source_identity"],
            compact.stats()["source_identity"]
        );
        Ok(())
    }

    #[test]
    fn text_task_masks_unknown_objects_and_versions_resume() -> Result<()> {
        let mut c = Config {
            checkpoint_sha256: "a".repeat(64),
            ..Default::default()
        };
        let legacy = c.lifecycle(2);
        assert_eq!(c.loss_config().text_weight, 1.0);
        c.task = "text-localization".into();
        assert!(c.validate().is_err());
        c.decoder = "valid-text".into();
        c.validate()?;
        assert_ne!(c.lifecycle(2), legacy);
        assert_eq!(c.box_kind(), BoxKind::Text);
        let device = NdArrayDevice::Cpu;
        let geometry = PreprocessGeometry {
            source_width: 512,
            source_height: 512,
            width: 512,
            height: 512,
            ratio: 1.0,
        };
        let target = encode_detection_targets::<B>(&[], &geometry, 2, &device)?;
        let output = Tensor::<B, 4>::zeros([1, 2, 2, 10], &device).require_grad();
        let (loss, _) = detection_loss(output.clone(), &target, &c.loss_config())?;
        let gradients = loss.backward();
        let gradient = inner_values(output.grad(&gradients).context("raw gradient absent")?)?;
        for row in gradient.chunks_exact(10) {
            for channel in [0, 2, 3, 6, 7] {
                assert_eq!(row[channel], 0.0);
            }
            assert!(row[1] > 0.0);
        }
        Ok(())
    }

    #[test]
    fn object_only_task_does_not_supervise_unknown_text() -> Result<()> {
        let c = Config {
            task: "object-localization".into(),
            decoder: "valid-object".into(),
            checkpoint_sha256: "a".repeat(64),
            ..Default::default()
        };
        c.validate()?;
        assert_eq!(c.loss_config().text_weight, 0.0);
        assert_eq!(
            Config::default().loss_config().text_weight,
            1.0,
            "legacy behavior is retained"
        );
        assert_ne!(c.lifecycle(2), Config::default().lifecycle(2));
        let geometry = PreprocessGeometry {
            source_width: 512,
            source_height: 512,
            width: 512,
            height: 512,
            ratio: 1.0,
        };
        let target = encode_detection_targets::<B>(&[], &geometry, 2, &NdArrayDevice::Cpu)?;
        let raw = Tensor::<B, 4>::zeros([1, 2, 2, 10], &NdArrayDevice::Cpu).require_grad();
        let (loss, _) = detection_loss(raw.clone(), &target, &c.loss_config())?;
        let gradients = loss.backward();
        let values = inner_values(raw.grad(&gradients).context("missing raw gradient")?)?;
        for row in values.chunks_exact(10) {
            assert!(row[0] > 0.0);
            for channel in [1, 4, 5, 8, 9] {
                assert_eq!(row[channel], 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn unnamed_text_predictions_keep_their_kind() -> Result<()> {
        let frame = crate::pipeline::Frame::new([64, 64], 64)?;
        let x = EncodedOf::<NdArray<f32>> {
            e: Tensor::zeros([1, 4, 512], &NdArrayDevice::Cpu),
            s16: Tensor::zeros([1, 256, 4, 4], &NdArrayDevice::Cpu),
            s8: Tensor::zeros([1, 128, 8, 8], &NdArrayDevice::Cpu),
            frame,
        };
        let prediction = DetectedBox {
            canvas_box: [0.1, 0.1, 0.5, 0.2],
            score: 0.7,
            kind: BoxKind::Text,
            cell: [1, 1],
        };
        let named = name_proposals(&x, &[prediction], &ParamMap::new(), &[], 64)?;
        assert_eq!(named[0].class_name, "text");
        assert_eq!(named[0].confidence, 0.7);
        Ok(())
    }

    #[test]
    fn unsupported_modes_fail_before_io() {
        let mut c = Config {
            checkpoint_sha256: "a".repeat(64),
            ..Config::default()
        };
        assert!(c.validate().is_ok());
        c.backend = "b580".into();
        assert!(c.validate().is_err());
        c.backend = "cpu".into();
        c.batch_size = 2;
        assert!(c.validate().is_err());
        c.batch_size = 1;
        c.validation_split = "test".into();
        assert!(c.validate().is_err());
    }
    #[test]
    fn target_geometry_uses_actual_letterbox_at_small_canvas() -> Result<()> {
        let frame = crate::pipeline::Frame::new([1000, 100], 64)?;
        let x = Encoded {
            e: Tensor::zeros([1, 4, 512], &NdArrayDevice::Cpu),
            s16: Tensor::zeros([1, 96, 4, 4], &NdArrayDevice::Cpu),
            s8: Tensor::zeros([1, 48, 8, 8], &NdArrayDevice::Cpu),
            frame,
        };
        let r = Record {
            id: "wide".into(),
            image: "wide.png".into(),
            sha256: "a".repeat(64),
            width: 1000,
            height: 100,
            split: "train".into(),
            group: "wide".into(),
            boxes: vec![[100.0, 10.0, 900.0, 90.0]],
            class_ids: vec![],
            transcriptions: vec![],
        };
        let t = targets::<NdArray<f32>>(&x, &r, 64, BoxKind::Object)?;
        assert_eq!(t.valid_extent, [1, 8]);
        assert_eq!(t.clipped, 0);
        let b = truth(&x, &r, BoxKind::Object)[0].canvas_box;
        assert!((b[2] - 0.9).abs() < 1e-6);
        assert!((b[3] - 0.084375).abs() < 1e-6);
        Ok(())
    }
    #[test]
    fn manifest_rejects_split_leakage_and_bad_boxes() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("paramend-manifest-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join("a.png");
        image::RgbImage::new(8, 8).save(&path)?;
        let record = Record {
            id: "a".into(),
            image: "a.png".into(),
            sha256: file_hash(&path)?,
            width: 8,
            height: 8,
            split: "train".into(),
            group: "a".into(),
            boxes: vec![[0.0, 0.0, 8.0, 8.0]],
            class_ids: vec![],
            transcriptions: vec![],
        };
        let mut second = record.clone();
        second.id = "b".into();
        second.split = "validation".into();
        second.group = "b".into();
        let mut manifest = Manifest {
            dataset_id: "fixture".into(),
            source: "test".into(),
            license: "CC0".into(),
            class_names: vec![],
            records: vec![record, second],
        };
        let c = Config {
            dataset_root: dir.clone(),
            manifest: dir.join("manifest.json"),
            ..Config::default()
        };
        write_json(&c.manifest, &manifest)?;
        assert!(validate_dataset(&c).is_err());
        manifest.records[1].sha256 = "b".repeat(64);
        write_json(&c.manifest, &manifest)?;
        assert!(validate_dataset(&c).is_err());
        fs::remove_file(path)?;
        fs::remove_file(c.manifest)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
    #[test]
    fn base64_padding_and_html_escaping() {
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(escape("<script>\""), "&lt;script&gt;&quot;");
    }
}

/// Capture one frozen-source learning step for independent numerical admission.
///
/// Writes exact source features, initial selected weights, analytic gradients,
/// forward outputs, targets, first AdamW weights and optimizer state. This is a
/// diagnostic; it does not select or promote a trained model.
///
/// # Errors
/// Rejects unsupported strategies/tasks, changed source or image identities,
/// unknown sample ids, existing output directories and nonfinite gradients.
pub fn diagnose_learning(config: &Path, sample: &str, output: &Path) -> Result<()> {
    let c = Config::load(config)?;
    ensure!(
        c.strategy == "frozen-encoder" && c.classes.is_empty() && c.task == "object-localization",
        "learning diagnostic supports frozen original object-localization only"
    );
    let manifest = validate_dataset(&c)?;
    let record = manifest
        .records
        .iter()
        .find(|r| r.id == sample && r.split == c.train_split)
        .context("diagnostic sample must belong to the declared training split")?;
    let encoder = source_encoder(&c)?;
    let initial = source_neck(&c)?;
    let frozen = frozen_hash(&encoder, &[])?;
    let x = encode(&c, &encoder, record)?;
    let device = NdArrayDevice::Cpu;
    let mut capture = ParamMap::new();
    fn capture_tensor<const D: usize>(
        map: &mut ParamMap,
        name: &str,
        t: Tensor<NdArray<f32>, D>,
    ) -> Result<()> {
        let shape = t.dims().to_vec();
        map.insert(name.into(), FlatTensor::new(shape, inner_values(t)?)?);
        Ok(())
    }
    capture_tensor(&mut capture, "E", x.e.clone())?;
    capture_tensor(&mut capture, "S16", x.s16.clone())?;
    capture_tensor(&mut capture, "S8", x.s8.clone())?;
    capture_tensor(
        &mut capture,
        "mask16",
        spatial_mask(
            c.canvas,
            c.canvas,
            x.frame.extent[1],
            x.frame.extent[0],
            16,
            &device,
        ),
    )?;
    capture_tensor(
        &mut capture,
        "mask8",
        spatial_mask(
            c.canvas,
            c.canvas,
            x.frame.extent[1],
            x.frame.extent[0],
            8,
            &device,
        ),
    )?;
    let neck = neck_from_param_map::<NdArray<f32>>(&initial, &device)?;
    capture_tensor(&mut capture, "raw", raw(&x, &neck, c.canvas)?)?;
    let targets = targets::<NdArray<f32>>(&x, record, c.canvas, c.box_kind())?;
    capture_tensor(&mut capture, "target_wh", targets.width_height.clone())?;
    capture_tensor(&mut capture, "target_xy", targets.offsets.clone())?;
    capture_tensor(&mut capture, "positive_mask", targets.positive_mask.clone())?;
    let selection = crate::encoder::resolve_adaptation(&[])?;
    let step = train_step_frozen(
        &c,
        &encoder,
        &initial,
        record,
        &selection,
        &mut FrozenFeatures::new(),
    )?;
    let mut updated = initial.clone();
    let mut optimizer = AdamW::new(optimizer_groups(&c, &selection));
    optimizer.step(&mut updated, &step.gradients, &Scheduler::Constant)?;
    ensure!(
        frozen == frozen_hash(&encoder, &[])?,
        "frozen source changed during diagnostic"
    );
    ensure!(
        !output.exists(),
        "learning diagnostic output already exists"
    );
    fs::create_dir(output)?;
    for (name, map) in [
        ("features", &capture),
        ("initial", &initial),
        ("gradients", &step.gradients),
        ("step1", &updated),
    ] {
        resume::save_model_weights(map, &output.join(format!("{name}.safetensors")))?;
    }
    write_json(&output.join("optimizer.json"), &optimizer.state())?;
    write_json(
        &output.join("diagnostic.json"),
        &json!({
            "schema_version": 1, "source_format": c.checkpoint_format,
            "source_sha256": c.checkpoint_sha256, "source_path": c.checkpoint,
            "manifest_sha256": file_hash(&c.manifest)?, "sample": record.id,
            "sample_sha256": record.sha256, "canvas": c.canvas, "extent": x.frame.extent,
            "sample_box_pixels": record.boxes, "image_size": [record.width, record.height],
            "loss": step.loss, "loss_config": {"object_weight": c.loss_config().object_weight, "text_weight": c.loss_config().text_weight, "focal_alpha": c.loss_config().focal_alpha, "focal_gamma": c.loss_config().focal_gamma, "size_weight": c.loss_config().size_weight, "offset_weight": c.loss_config().offset_weight},
            "object_centres": targets.object_centres, "text_centres": targets.text_centres,
        "training_predictions": proposals(raw(&x, &neck, c.canvas)?, &x.frame, &c, 0.)?,
            "frozen_before": frozen, "frozen_after": frozen_hash(&encoder, &[])?,
            "frozen_tensors": encoder.shapes.len(), "selected_tensors": initial.len(),
            "selected_values": initial.values().map(FlatTensor::numel).sum::<usize>(),
            "initial_tensor_sha256": resume::model_tensor_sha256(&initial)?,
            "source_revision": life::source_revision(Path::new(env!("CARGO_MANIFEST_DIR"))),
            "scope": "one actual source frozen feature interface and original18 training step; FP32 activations/master; no full compact model backward claim"
        }),
    )
}

/// Reproducible proposal diagnostics. `split=test` requires an explicit final-test declaration.
/// Unlike resume evaluation this permits a new dataset, but always records all identities.
pub fn diagnose(
    config: &Path,
    weights: Option<&Path>,
    split: &str,
    output: &Path,
    sealed_final: bool,
) -> Result<()> {
    ensure!(
        split != "test" || sealed_final,
        "sealed evaluation requires explicit final-test declaration"
    );
    let c = Config::load(config)?;
    let m = validate_dataset(&c)?;
    ensure!(
        file_hash(&c.checkpoint)? == c.checkpoint_sha256,
        "base hash mismatch"
    );
    let encoder = source_encoder(&c)?;
    let params = if let Some(p) = weights {
        resume::load_model_weights(p)?
    } else {
        source_neck(&c)?
    };
    let neck = neck_from_param_map::<NdArray<f32>>(&params, &NdArrayDevice::Cpu)?;
    let mut rows = vec![];
    let mut legacy_images = vec![];
    let mut corrected_images = vec![];
    let started = Instant::now();
    for r in m.records.iter().filter(|r| r.split == split) {
        let x = encode(&c, &encoder, r)?;
        let raw = raw(&x, &neck, c.canvas)?;
        let (loss, parts) = detection_loss(
            raw.clone(),
            &targets::<NdArray<f32>>(&x, r, c.canvas, c.box_kind())?,
            &c.loss_config(),
        )?;
        let all = decode_with_confidence(raw.clone(), 0.0, 1.0)?;
        let old = decode_with_confidence(raw.clone(), 0.0, 0.5)?
            .into_iter()
            .filter(|b| b.kind == BoxKind::Object && !x.frame.in_padding(b.canvas_box))
            .collect::<Vec<_>>();
        let valid = [x.frame.extent[1].div_ceil(8), x.frame.extent[0].div_ceil(8)];
        let pre_nms = crate::detection::decode_objects(raw.clone(), 0.0, 1.0, valid)?;
        let corrected = crate::detection::decode_objects(raw.clone(), 0.0, 0.5, valid)?
            .into_iter()
            .filter(|b| {
                !x.frame.in_padding(b.canvas_box) && {
                    let p = x.frame.restore(b.canvas_box);
                    p[2] > p[0] && p[3] > p[1]
                }
            })
            .collect::<Vec<_>>();
        let object = |bbox, score| crate::detection_metrics::Object {
            bbox,
            class_id: 0,
            score,
        };
        let truth = r.boxes.iter().map(|b| object(*b, 1.)).collect::<Vec<_>>();
        let sample = |pred: &[DetectedBox]| crate::detection_metrics::Image {
            id: r.id.clone(),
            truth: truth.clone(),
            predictions: pred
                .iter()
                .map(|b| object(x.frame.restore(b.canvas_box), b.score))
                .collect(),
        };
        legacy_images.push(sample(&old));
        corrected_images.push(sample(&corrected));
        let f = inner_values(x.e.clone())?;
        let valid_fraction = [
            x.frame.extent[0] as f32 / c.canvas as f32,
            x.frame.extent[1] as f32 / c.canvas as f32,
        ];
        let gt_features = r
            .boxes
            .iter()
            .map(|b| {
                crate::region_classifier::pool(
                    &f,
                    c.canvas / 32,
                    x.frame.forward(*b),
                    valid_fraction,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let proposal_features = corrected
            .iter()
            .map(|b| {
                crate::region_classifier::pool(&f, c.canvas / 32, b.canvas_box, valid_fraction)
            })
            .collect::<Result<Vec<_>>>()?;
        rows.push(json!({"id":r.id,"image":r.image,"source":[r.width,r.height],"extent":x.frame.extent,"valid_grid":valid,"raw":inner_values(raw)?,"raw_shape":[1,c.canvas/8,c.canvas/8,10],"loss":f64::from(loss.into_scalar()),"loss_parts":parts,"all_kinds":all,"legacy":old,"corrected":corrected,"candidates_before_nms":pre_nms.len(),"padding_cells_before_nms":all.iter().filter(|b|b.kind==BoxKind::Object && (b.cell[0]>=valid[0] || b.cell[1]>=valid[1])).count(),"fully_padded_boxes":all.iter().filter(|b|x.frame.in_padding(b.canvas_box)).count(),"class_ids":r.class_ids,"gt_features":gt_features,"proposal_features":proposal_features}));
    }
    ensure!(!rows.is_empty(), "empty diagnostic split");
    let thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let value = json!({"config":c,"manifest_sha256":file_hash(&c.manifest)?,"weights_sha256":weights.map(file_hash).transpose()?,"split":split,"sealed_final":sealed_final,"images":rows.len(),"seconds":started.elapsed().as_secs_f64(),"peak_rss_kib":memory_kib("VmHWM:"),"legacy_metrics":crate::detection_metrics::evaluate(&legacy_images,1,&thresholds)?,"corrected_metrics":crate::detection_metrics::evaluate(&corrected_images,1,&thresholds)?,"legacy_samples":legacy_images,"corrected_samples":corrected_images,"rows":rows});
    write_json(output, &value)
}

fn proposals(
    raw: Tensor<NdArray<f32>, 4>,
    frame: &crate::pipeline::Frame,
    c: &Config,
    confidence: f32,
) -> Result<Vec<DetectedBox>> {
    let boxes = if c.decoder == "valid-text" {
        crate::detection::decode_text(
            raw,
            confidence,
            c.nms_iou,
            [frame.extent[1].div_ceil(8), frame.extent[0].div_ceil(8)],
        )?
    } else if c.decoder == "valid-object" {
        crate::detection::decode_objects(
            raw,
            confidence,
            c.nms_iou,
            [frame.extent[1].div_ceil(8), frame.extent[0].div_ceil(8)],
        )?
    } else {
        decode_with_confidence(raw, confidence, c.nms_iou)?
    };
    Ok(boxes
        .into_iter()
        .filter(|b| b.kind == c.box_kind() && !frame.in_padding(b.canvas_box))
        .filter(|b| {
            c.decoder == "reference" || {
                let p = frame.restore(b.canvas_box);
                p[2] > p[0] && p[3] > p[1]
            }
        })
        .collect())
}
fn region_features(x: &Encoded, boxes: &[[f32; 4]], canvas: usize) -> Result<Vec<Vec<f32>>> {
    let f = inner_values(x.e.clone())?;
    boxes
        .iter()
        .map(|b| {
            crate::region_classifier::pool(
                &f,
                canvas / 32,
                x.frame.forward(*b),
                [
                    x.frame.extent[0] as f32 / canvas as f32,
                    x.frame.extent[1] as f32 / canvas as f32,
                ],
            )
        })
        .collect()
}
/// Named prediction in original-image pixels. Semantic IDs refer only to the declared vocabulary,
/// never to Mirage's object/text kind channels. Confidence = objectness * class_probability.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NamedDetection {
    /// Half-open box in ORIGINAL-image pixels.
    pub bbox: [f32; 4],
    /// Class index.
    pub class_id: usize,
    /// Class name from the config, by index.
    pub class_name: String,
    /// Objectness times the maximum class probability.
    pub confidence: f32,
    /// Probability of `class_name`.
    pub class_probability: f32,
    /// Objectness alone, before the class factor.
    pub objectness: f32,
    /// The stride-8 grid cell this box was encoded into.
    pub cell: [usize; 2],
}
fn name_proposals(
    x: &Encoded,
    pred: &[DetectedBox],
    params: &ParamMap,
    classes: &[String],
    canvas: usize,
) -> Result<Vec<NamedDetection>> {
    if pred.is_empty() {
        return Ok(vec![]);
    }
    let boxes = pred
        .iter()
        .map(|p| x.frame.restore(p.canvas_box))
        .collect::<Vec<_>>();
    let probabilities = if classes.is_empty() {
        vec![vec![1.]; pred.len()]
    } else {
        crate::region_classifier::Head::<NdArray<f32>>::load(params, classes.len())?
            .probabilities(&region_features(x, &boxes, canvas)?)?
    };
    pred.iter()
        .zip(boxes)
        .zip(probabilities)
        .map(|((p, bbox), prob)| {
            let (class_id, &class_probability) = prob
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .context("no class probabilities")?;
            Ok(NamedDetection {
                bbox,
                class_id,
                class_name: classes
                    .get(class_id)
                    .cloned()
                    .unwrap_or_else(|| p.kind.name().into()),
                confidence: p.score * class_probability,
                class_probability,
                objectness: p.score,
                cell: p.cell,
            })
        })
        .collect()
}
/// Reusable CPU detector for a trained localization or fixed-vocabulary specialization.
/// Model initialization validates the saved state, class mapping, frozen base and canvas.
/// Forward-only inference uses NdArray and retains no autodiff graph.
pub struct DetectionModel {
    c: Config,
    encoder: Encoder<NdArray<f32>>,
    params: ParamMap,
}
impl DetectionModel {
    /// A trained detector: the config it was trained with and a loaded checkpoint.
    pub fn load(config: &Path, state: &Path) -> Result<Self> {
        let c = Config::load(config)?;
        let s = life::TrainingState::load(state)?;
        ensure!(
            s.model.checkpoint_sha256 == file_hash(&c.checkpoint)?
                && c.canvas == s.model.canvas
                && c.lifecycle(s.dataset.train_samples).scope == s.config.scope,
            "model base, canvas or specialization differs from state"
        );
        let params = s.load_weights()?;
        // Load the adapted encoder, not the base file: a selective checkpoint carries encoder
        // tensors, and scoring the head on the original weights would be a silent composition bug.
        let encoder = inference_encoder(&c, &params)?;
        ensure!(
            frozen_hash(&encoder, &s.trainable.encoder_prefixes)? == s.model.frozen_tensor_sha256,
            "frozen encoder mismatch"
        );
        Ok(Self { c, encoder, params })
    }
    /// A trained detector: the config it was trained with and a loaded checkpoint.
    pub fn infer(
        &self,
        rgb: &[u8],
        size: [usize; 2],
        confidence: f32,
    ) -> Result<Vec<NamedDetection>> {
        ensure!(
            confidence.is_finite() && (0.0..=1.0).contains(&confidence),
            "invalid confidence"
        );
        let p = crate::pipeline::letterbox_at(self.c.canvas, rgb, size)?;
        let (e, s16, s8) = self.encoder.forward_dense(
            Tensor::from_data(TensorData::new(p.data, p.shape), &NdArrayDevice::Cpu),
            p.frame.extent[1],
            p.frame.extent[0],
        )?;
        let x = Encoded {
            e,
            s16,
            s8,
            frame: p.frame,
        };
        let neck = neck_from_param_map::<NdArray<f32>>(&self.params, &NdArrayDevice::Cpu)?;
        let pred = proposals(raw(&x, &neck, self.c.canvas)?, &x.frame, &self.c, 0.)?;
        let mut named = name_proposals(&x, &pred, &self.params, &self.c.classes, self.c.canvas)?;
        named.retain(|p| p.confidence >= confidence);
        named.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then(a.cell.cmp(&b.cell))
        });
        Ok(named)
    }
}
/// Deliberate split evaluation after selection. Test is refused without final-test declaration.
/// This does not select or update a checkpoint. The chosen operating point is explicit.
pub fn evaluate_selected(
    config: &Path,
    state: &Path,
    split: &str,
    confidence: f32,
    output: &Path,
    sealed_final: bool,
) -> Result<()> {
    ensure!(
        split != "test" || sealed_final,
        "test scoring requires final-test declaration"
    );
    let mut c = Config::load(config)?;
    let m = validate_dataset(&c)?;
    let model = DetectionModel::load(config, state)?;
    let s = life::TrainingState::load(state)?;
    ensure!(
        file_hash(&c.manifest)? == s.dataset.manifest_sha256,
        "final evaluation dataset differs from training identity"
    );
    c.confidence = confidence;
    let records = m
        .records
        .iter()
        .filter(|r| r.split == split)
        .collect::<Vec<_>>();
    ensure!(!records.is_empty(), "empty split");
    let evaluation = evaluate(&c, &model.encoder, &model.params, &records, None)?;
    write_json(
        output,
        &json!({"split":split,"sealed_final":sealed_final,"confidence":confidence,"nms_iou":c.nms_iou,"classes":c.classes,"weights_sha256":s.weights.file_sha256,"manifest_sha256":s.dataset.manifest_sha256,"evaluation":evaluation}),
    )
}

/// Score a selected model once on an external, independently prepared manifest.
///
/// The ordinary `evaluate_selected` path refuses a manifest that differs from the training
/// identity, which is the right default. A genuinely new held-out dataset must therefore use an
/// explicit command: this function requires `sealed_final`, refuses the validation split, applies
/// the model without selection, and records **both** manifest hashes so the substitution is
/// visible. It cannot choose a checkpoint or tune a threshold.
pub fn score_external(
    config: &Path,
    state: &Path,
    split: &str,
    confidence: f32,
    output: &Path,
    sealed_final: bool,
) -> Result<()> {
    ensure!(
        split == "test",
        "external scoring is only for a declared test split; use evaluate-detection for validation"
    );
    ensure!(
        sealed_final,
        "external test scoring requires --sealed-final; no retuning is permitted afterwards"
    );
    ensure!(
        !output.exists(),
        "external result exists; preserve prior independent evaluations"
    );
    let mut c = Config::load(config)?;
    let model = DetectionModel::load(config, state)?;
    let s = life::TrainingState::load(state)?;
    ensure!(
        file_hash(&c.manifest)? != s.dataset.manifest_sha256,
        "external manifest is the training manifest; use evaluate-detection instead"
    );
    ensure!(
        c.validation_split != split,
        "external test split must not be the validation split"
    );
    c.confidence = confidence;
    let m = validate_dataset(&c)?;
    let records = m
        .records
        .iter()
        .filter(|r| r.split == split)
        .collect::<Vec<_>>();
    ensure!(!records.is_empty(), "empty external split");
    let evaluation = evaluate(&c, &model.encoder, &model.params, &records, None)?;
    write_json(
        output,
        &json!({
            "split": split,
            "sealed_final": true,
            "external": true,
            "confidence": confidence,
            "nms_iou": c.nms_iou,
            "classes": c.classes,
            "weights_sha256": s.weights.file_sha256,
            "training_manifest_sha256": s.dataset.manifest_sha256,
            "external_manifest": c.manifest.display().to_string(),
            "external_manifest_sha256": file_hash(&c.manifest)?,
            "external_dataset_id": m.dataset_id,
            "selection": "weights and operating point fixed before this score; no checkpoint or threshold search",
            "evaluation": evaluation,
        }),
    )
}

/// Select a deployment confidence from the completed run's validation operating points.
/// Criterion: maximum micro F1; ties prefer precision, then higher confidence. NMS is fixed.
/// This function never scores test images or changes a checkpoint.
pub fn select_operating_point(run: &Path, output: &Path) -> Result<()> {
    ensure!(
        !output.exists(),
        "operating point output exists; preserve prior selections"
    );
    let c = Config::load(&run.join("config.toml"))?;
    let m: Value = serde_json::from_slice(&fs::read(run.join("metrics.json"))?)?;
    let metrics: crate::detection_metrics::Metrics =
        serde_json::from_value(m["trained"]["dataset_metrics"].clone())?;
    let selected = metrics
        .operating_points
        .iter()
        .max_by(|a, b| {
            a.f1.total_cmp(&b.f1)
                .then(a.precision.total_cmp(&b.precision))
                .then(a.threshold.total_cmp(&b.threshold))
        })
        .context("no validation operating points")?;
    let state = life::TrainingState::load(Path::new(
        m["best_state"].as_str().context("missing selected state")?,
    ))?;
    state.load_weights()?;
    ensure!(
        c.validation_split == state.dataset.eval_split
            && c.lifecycle(state.dataset.train_samples).scope == state.config.scope,
        "selection config/state mismatch"
    );
    write_json(
        output,
        &json!({"schema_version":1,"weights_sha256":state.weights.file_sha256,"state_sha256":file_hash(Path::new(m["best_state"].as_str().context("state")?))?,"classes":c.classes,"canvas":c.canvas,"confidence":selected.threshold,"nms_iou":c.nms_iou,"selection":"maximum validation micro F1; ties prefer precision then higher confidence; NMS fixed; no sealed scoring","validation_split":c.validation_split,"manifest_sha256":state.dataset.manifest_sha256,"point":selected,"candidates":metrics.operating_points,"checkpoint_selection":c.primary_metric}),
    )
}

/// Test-only bridge to the retained standalone text path. No replacement math.
#[cfg(test)]
pub(crate) fn text_step_reference(
    c: &Config,
    sample: &str,
    params: &ParamMap,
) -> Result<(Vec<f32>, f64, GradMap)> {
    ensure!(
        c.task == "text-localization" && c.classes.is_empty(),
        "text-only reference required"
    );
    let m: Manifest = serde_json::from_slice(&fs::read(&c.manifest)?)?;
    let record = m
        .records
        .iter()
        .find(|r| r.id == sample && r.split == "train")
        .context("unknown reference sample")?;
    let encoder = Encoder::<NdArray<f32>>::from_checkpoint(
        &c.checkpoint,
        &NdArrayDevice::Cpu,
        TrainableGroups::default(),
    )?;
    let encoded = encode(c, &encoder, record)?;
    let x = to_backend::<B>(&encoded);
    let neck = neck_from_param_map::<B>(params, &NdArrayDevice::Cpu)?;
    let raw = raw(&x, &neck, c.canvas)?;
    let output = inner_values(raw.clone())?;
    let (loss, _) = detection_loss(
        raw,
        &targets::<B>(&x, record, c.canvas, c.box_kind())?,
        &c.loss_config(),
    )?;
    let scalar = loss.clone().into_scalar().elem::<f64>();
    let g = loss.backward();
    Ok((output, scalar, neck_grad_map(&neck, &g)?.0))
}
