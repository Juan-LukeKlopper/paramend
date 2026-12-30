//! Reuses the existing optimizer, RNG, checkpoint and model-weight contracts.
use super::*;
use crate::{
    optim::{AdamW, GroupConfig, ParameterUpdate, Scheduler},
    resume::{self, Order, Progress, SchedulerState, TrainingCheckpoint},
    semantic_decoder::DecoderWeights,
};
use serde::{Deserialize, Serialize};

/// Bounded original CQ2-backed late visual group selected for independent detection controls.
pub(super) const LATE_KEY: &str = "top_11/self_attn/k_proj/kernel";
pub(super) fn encoder_selection(name: &str) -> bool {
    name == "enc_norm/scale" || name == LATE_KEY
}
/// True for every original encoder tensor in the execution graph, so a declared
/// full-model selection can rebuild the encoder with exactly those leaves.
pub(super) fn encoder_tensor(name: &str) -> bool {
    static SHAPES: std::sync::OnceLock<BTreeMap<String, Vec<usize>>> = std::sync::OnceLock::new();
    SHAPES
        .get_or_init(crate::encoder::parameter_shapes)
        .contains_key(name)
}
/// True for the 30 original reader tensors.
pub(super) fn reader_tensor(name: &str) -> bool {
    crate::reader::PARAM_NAMES.contains(&name)
}
/// True for a training-only auxiliary-supervision parameter.
///
/// These are declared by [`crate::aux_sequence`], never by a config's parameter
/// list, and they are never composed into a deployed artifact.
pub(super) fn aux_tensor(name: &str) -> bool {
    crate::aux_sequence::AUX_PARAM_NAMES.contains(&name)
}
/// The auxiliary parameters this config adds, as ordinary `ParamMap` entries.
///
/// Empty when auxiliary supervision is not declared, so a CTC-only run's parameter
/// map is bit-identical to the historical one. The values are the mechanism's own
/// deterministic initialisation: a fixed recipe, not an RNG draw, so adding the
/// mechanism cannot perturb the training data order or any other stochastic state.
pub(super) fn aux_parameters(c: &Config) -> Result<ParamMap> {
    if c.aux_supervision.is_none() {
        return Ok(ParamMap::new());
    }
    aux_parameters_from(&ParamMap::new())
}
/// The auxiliary parameters, taking each current value from `params` when present
/// and its declared initialisation otherwise.
///
/// A diagnostic on the initial selection has no trained auxiliary values; one on a
/// trained state has them. One function covers both, so neither caller re-derives
/// the recipe and the two cannot disagree.
pub(super) fn aux_parameters_from(params: &ParamMap) -> Result<ParamMap> {
    crate::aux_sequence::parameter_shapes()
        .into_iter()
        .map(|(name, shape)| {
            let values = match params.get(name) {
                Some(tensor) => {
                    ensure!(
                        tensor.shape.as_slice() == shape,
                        "auxiliary parameter {name} shape {} differs from {shape:?}",
                        tensor.shape.len()
                    );
                    tensor.values.clone()
                }
                None => crate::aux_sequence::initial_values(name, &shape)?,
            };
            Ok((name.to_owned(), FlatTensor::new(shape, values)?))
        })
        .collect()
}
/// True for a tensor owned by the original semantic decoder or region memory.
pub(super) fn decoder_name(name: &str) -> bool {
    static NAMES: std::sync::OnceLock<std::collections::BTreeSet<String>> =
        std::sync::OnceLock::new();
    NAMES
        .get_or_init(|| {
            let shapes: BTreeMap<String, Vec<usize>> =
                serde_json::from_str(include_str!("../semantic_shapes.json"))
                    .unwrap_or_else(|_| BTreeMap::new());
            shapes
                .into_keys()
                .chain(
                    crate::semantic::parameter_shapes()
                        .into_iter()
                        .map(|(n, _)| n.to_owned()),
                )
                .collect()
        })
        .contains(name)
}

/// One independently identified manifest in a mixed run.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Stable source name. It appears in every consumed-sample receipt.
    pub name: String,
    /// Manifest path. Paths inside it resolve as the manifest already declares them.
    pub manifest: PathBuf,
    /// Frozen visual feature cache for this source, if separate from the run cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<PathBuf>,
    /// Explicit mixture weight. This is dataset weighting, distinct from task
    /// weighting (`objectives[].weight`) and from per-microstep loss scaling.
    pub weight: f64,
}

/// One manifest and the identity of the file it was read from.
pub(super) struct LoadedSource {
    pub name: String,
    pub path: PathBuf,
    pub sha256: String,
    pub cache: PathBuf,
    pub manifest: Manifest,
}

/// How many microsteps draw from each source. This is the dataset mixture, not the
/// task mixture.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Exposure {
    pub source: usize,
    pub name: String,
    pub draws: u64,
}

/// Original capability to optimize. Missing annotations never imply negative labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    /// Original prototype and coefficient branches.
    Mask,
    /// Original class-agnostic proposal head with explicit negative-cell scope.
    Detection,
    /// Original text-localization objective on explicitly complete word labels.
    Text,
    /// Original decoder under the released bounded-choice grammar.
    Semantic,
    /// Original reader CTC over supplied text-box crops with independent
    /// transcriptions. The crop boundary is fixed and non-differentiable.
    Reader,
    /// Original decoder under the deployed integer-range field contract. The target
    /// is an independent integer annotation; the loss is the deployed candidate
    /// cross-entropy over the declared range, not a regressed scalar.
    Count,
    /// Original decoder under the deployed bounded text-field contract. The target
    /// is an independent transcription; the loss is teacher-forced cross-entropy on
    /// the value tokens plus the field terminator.
    TextValue,
    /// Original decoder under the deployed region-reference contract. The target is
    /// an independently annotated instance; the loss is over the region tokens the
    /// decoder can emit, not over regressed box coordinates.
    BoxReference,
}
/// How one microstep's image is chosen when several objectives are declared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskSampling {
    /// Historical: draw an image uniformly from the union of supervised images;
    /// every present label contributes in that microstep.
    #[default]
    Union,
    /// Draw one positive-weight task uniformly per microstep, then an image
    /// annotated for it. Only that task contributes; one AdamW step follows
    /// the declared accumulation. Requires `sample_order = None`.
    Balanced,
}
/// Semantic loss family. `Token` preserves the historical teacher-forced mean
/// token loss. `CandidateNll` optimizes the deployed candidate decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticObjective {
    /// Historical answer-only masked token cross-entropy.
    #[default]
    Token,
    /// Cross-entropy over declared candidates plus abstention using the exact
    /// deployed candidate scoring contract, evaluated teacher-forced.
    CandidateNll,
    /// Candidate cross-entropy evaluated on the request with the declared
    /// candidate order AND on the same request with the order reversed, summed.
    /// The image, memory and target label are identical in both halves; only the
    /// serialized prompt changes. This penalises a decision that depends on
    /// candidate position rather than on the image, which is the failure the
    CandidatePaired,
}

/// Bounded learning policies for original late visual CQ2 record 708.
/// Other parameters and activations retain the original FP32 training contract.
/// This does not claim complete compact-model training or exact discrete gradients.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CqLearning {
    /// Initialize this group from deployed compact values; train continuously.
    CompactInit,
    /// Original FP32 master; exact original CQ forward, identity surrogate VJP.
    ExactForward,
    /// Compact-derived master; exact CQ forward with identity surrogate VJP.
    /// Uses the same selected CQ initialization as `CompactInit`. Other tensors
    /// retain their FP32 values. Re-encoding decoded weights is not an identity.
    CompactExactForward,
    /// Train 128 log group norms; preserve original codes. FP16 rounding uses
    /// an identity scale surrogate and the exponential log-scale derivative.
    ScaleOnly,
}

/// Training-only auxiliary autoregressive sequence supervision.
///
/// The auxiliary decoder consumes the reader's own `[B,80,384]` token sequence —
/// the tensor the CTC head classifies — and predicts each character given the
/// preceding ones. Its gradient reaches the shared reader parameters, so it can
/// shape the representation the original CTC head reads at inference. Every
/// `aux/*` parameter is training-only and is excluded from composition, so the
/// deployed artifact keeps the original 30-tensor reader inventory.
///
/// Absent means the historical CTC-only objective, bit for bit. Present means
/// `total = ctc + weight * auxiliary`, with each term normalised over its own
/// valid extent as declared by [`crate::aux_sequence::AuxLoss::positions`] and
/// the reader crop count.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuxSupervision {
    /// Real visual stream. The training condition.
    Original,
    /// Zeroed visual stream. The control that decides whether the decoder is
    /// reading the image rather than only fitting a character prior. Its
    /// parameters are identical and its masking is identical; only the visual
    /// values differ.
    Blank,
}
impl AuxSupervision {
    /// The matching module-level visual condition.
    pub fn condition(self) -> crate::aux_sequence::VisualCondition {
        match self {
            Self::Original => crate::aux_sequence::VisualCondition::Original,
            Self::Blank => crate::aux_sequence::VisualCondition::Blank,
        }
    }
}

/// One named original tensor whose deployed record is Cactus-Quant.
///
/// `stored` is the shape the archive actually holds, which is the transpose of
/// the logical tensor for every reader CQ record. The master the trainer keeps is
/// always the logical tensor, so a stored-order round trip is explicit here and
/// never inferred.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CqRecord {
    /// Logical tensor name, as it appears in `parameters`.
    pub name: String,
    /// Positional record identity in the original archive.
    pub record: usize,
    /// Stored row/column extents. The master is `cols x rows` in logical order.
    pub stored: [usize; 2],
    /// Whether the archive stores the logical transpose.
    #[serde(default)]
    pub transpose: bool,
}
/// One independently normalized original loss in a joint update.
///
/// All objectives use the same manifest and parameter union. Sampling draws an
/// image uniformly with replacement from the union of supervised images. Missing
/// labels omit only that loss. Weights are never renormalized by task count.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    /// Original capability. Each capability may occur once.
    pub task: Task,
    /// Finite nonnegative multiplier after token/pixel mean normalization.
    pub weight: f64,
    /// First optimizer step where this objective contributes. Zero by default.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub start_step: u64,
    /// Exclusive last contributing step. None means the complete run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_step: Option<u64>,
}
fn is_zero(value: &u64) -> bool {
    *value == 0
}
fn is_zero_weight(value: &f32) -> bool {
    *value == 0.
}
fn is_false(value: &bool) -> bool {
    !*value
}
fn is_union_sampling(value: &TaskSampling) -> bool {
    *value == TaskSampling::Union
}
fn is_token_objective(value: &SemanticObjective) -> bool {
    *value == SemanticObjective::Token
}

/// Exact original tensor, optionally restricted to one layer of a stacked tensor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    /// Exact safetensors name.
    pub name: String,
    /// First-axis layer, only for the stacked eight-layer decoder families.
    pub layer: Option<usize>,
}
impl Selection {
    fn id(&self) -> String {
        self.layer
            .map_or_else(|| self.name.clone(), |l| format!("{}@{l}", self.name))
    }
    fn extent(&self, base: &ParamMap) -> Result<(usize, usize, Vec<usize>)> {
        let p = base
            .get(&self.name)
            .ok_or_else(|| anyhow::anyhow!("unknown parameter {}", self.name))?;
        if let Some(l) = self.layer {
            ensure!(
                self.name.starts_with("stack/") && p.shape[0] == 8 && l < 8,
                "invalid layer selection"
            );
            let n = p.values.len() / 8;
            let shape = if p.shape.len() == 1 {
                vec![1]
            } else {
                p.shape[1..].to_vec()
            };
            Ok((l * n, n, shape))
        } else {
            Ok((0, p.values.len(), p.shape.clone()))
        }
    }
}
/// Training arithmetic boundary. Evaluation and Adam updates stay on the CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingBackend {
    /// Authoritative CPU FP32 forward and backward.
    #[default]
    Cpu,
    /// Experimental WGPU FP32 dense head forward/backward with cached frozen D.
    /// Only original dense output kernel and bias may be selected. Host Adam
    /// receives the copied gradients. Requires the `gpu-wgpu` crate feature.
    WgpuHeads,
    /// Experimental original semantic decoder and memory forward/backward.
    /// Encoder and neck stay frozen. Host Adam and CPU evaluation are retained.
    /// This policy needs its own gradient and optimizer evidence; it does not
    /// resolve the full-encoder WGPU numerical gate.
    WgpuSemantic,
}
#[cfg(feature = "gpu-wgpu")]
fn initialize_gpu_heads() -> Result<()> {
    let device = burn_wgpu::WgpuDevice::default();
    let setup = burn_wgpu::init_setup::<burn_wgpu::graphics::Vulkan>(&device, Default::default());
    let info = setup.adapter.get_info();
    ensure!(
        format!("{:?}", info.device_type) == "DiscreteGpu",
        "training requires an actual discrete GPU, received {}",
        info.name
    );
    eprintln!(
        "forward/backward adapter: {}; backend {:?}; driver {}; host Adam and evaluation",
        info.name, info.backend, info.driver
    );
    Ok(())
}
fn is_cpu(backend: &TrainingBackend) -> bool {
    *backend == TrainingBackend::Cpu
}

/// CPU supervised run with exact original parameter selections. Shared neck
/// groups reuse cached encoder features. Selecting `enc_norm/scale` or the late
/// CQ-backed `top_11/self_attn/k_proj/kernel` recomputes the original encoder.
/// These paths require independent gradient checks before research promotion.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Unchanged FP32 origin checkpoint.
    pub model: PathBuf,
    /// Original tokenizer archive.
    pub archive: PathBuf,
    /// Hash-pinned annotated split manifest.
    ///
    /// This is the single source used when [`Config::sources`] is empty. With sources
    /// declared it must be absent or equal to the first source's path, so a config
    /// cannot silently train on a different dataset than it reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<PathBuf>,
    /// Independently identified manifests mixed into one run.
    ///
    /// Each source is validated and hashed separately. Sampling selects a source by
    /// weight, then an eligible record from that source, using the one existing ChaCha
    /// stream; the source identity and its hash are recorded in every checkpoint
    /// receipt, and a resume whose source set or hashes differ is rejected.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<Source>,
    /// Frozen visual feature directory from [`prepare`].
    ///
    /// This is the default cache. A source may override it, which is required when
    /// two independent manifests reuse the same record IDs and would otherwise
    /// collide on one cache key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<PathBuf>,
    /// Destination for state, selected weights, histories and the composed model.
    pub output: PathBuf,
    /// Original capability and loss.
    pub task: Task,
    /// Explicit forward/backward backend; CPU is the historical default.
    #[serde(default, skip_serializing_if = "is_cpu")]
    pub backend: TrainingBackend,
    /// Optional prespecified sample IDs in consumed-image order. Length must
    /// equal steps times accumulation. This permits independent task streams
    /// with identical per-task exposure across single and joint comparisons.
    /// RNG stays unchanged; checkpoint progress selects the next ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_order: Option<Vec<String>>,
    /// Explicit joint objectives. Empty preserves the historical single task.
    /// The parameter list is their union, with one optimizer slot per selection.
    /// All selected parameters take one AdamW step, including zero derivatives
    /// for absent tasks; momentum and decay therefore still apply to that union.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub objectives: Vec<Objective>,
    /// Optional dense-head columns allowed to update. Other selected tensors
    /// remain eligible. None preserves historical whole-tensor updates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainable_columns: Option<Vec<usize>>,
    /// Preserve task-inactive values and optimizer moments, including decay.
    /// False retains historical union updates. Adam uses one global step.
    #[serde(default, skip_serializing_if = "is_false")]
    pub freeze_inactive: bool,
    /// Exact parameter identities. Overlapping selections are rejected.
    pub parameters: Vec<Selection>,
    /// Existing optimizer parameter groups. First matching name prefix wins.
    pub optimizer_groups: Vec<GroupConfig>,
    /// Existing learning-rate schedule, evaluated at completed update count.
    pub schedule: Scheduler,
    /// Total optimizer updates in the declared budget.
    pub steps: u64,
    /// Batch-one microsteps averaged per optimizer update.
    pub accumulation: usize,
    /// Evaluate validation and save state at this update interval.
    pub interval: u64,
    /// Existing ChaCha data-order seed. Samples are drawn with replacement.
    pub seed: u64,
    /// Optional deterministic sample-stream restart period in consumed images.
    /// This permits paired sequential stages to replay exactly the same draws.
    /// None preserves the historical uninterrupted ChaCha stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_cycle: Option<u64>,
    /// Maximum teacher-forced input length including prompt and answer.
    pub max_sequence: usize,
    /// Explicit label smoothing over valid tokens; zero disables it.
    pub label_smoothing: f64,
    /// Alternate original/reversed choice order by consumed training example.
    /// Evaluation reports both orders and their explicit mean. The existing
    /// progress counter determines the schedule, so resume adds no hidden RNG.
    /// False preserves a fixed request. Only the semantic task accepts true.
    #[serde(default)]
    pub alternate_choice_order: bool,
    /// Microstep image/task sampling policy. `Union` is the historical policy.
    #[serde(default, skip_serializing_if = "is_union_sampling")]
    pub task_sampling: TaskSampling,
    /// Semantic loss family. `Token` is the historical objective.
    #[serde(default, skip_serializing_if = "is_token_objective")]
    pub semantic_objective: SemanticObjective,
    /// Optional smooth Dice added to each independently normalized mask BCE.
    /// Zero preserves the historical objective exactly. Unknown pixels are
    /// excluded from both numerator and denominator. Research option only.
    #[serde(default, skip_serializing_if = "is_zero_weight")]
    pub mask_dice_weight: f32,
    /// Optional training-only reconstructed-mask teacher loss. Zero preserves
    /// the historical objective and does not load teacher files. A positive
    /// weight requires independently fitted training-mask teachers bound to
    /// the original model, manifest, features and instance identity.
    #[serde(default, skip_serializing_if = "is_zero_weight")]
    pub mask_teacher_weight: f32,
    /// SHA-256 of the training teacher index in `cache/mask-teachers/index.json`.
    /// Required with positive teacher weight. This binds checkpoint recovery to
    /// the same teacher content. It must be absent when teacher loss is disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_teacher_sha256: Option<String>,
    /// Training-only original-Mirage raw proposal-output self-distillation.
    /// The loss is the mean squared difference over ten raw channels and valid
    /// stride-eight cells. Cached original D and the immutable original head
    /// form a detached behavioural reference, not independent ground truth.
    /// Zero preserves the historical path. Positive values require CPU,
    /// original FP32/compact identities, detection/text objectives, neck-only
    /// selections and ordinary union updates (`freeze_inactive = false`).
    #[serde(default, skip_serializing_if = "is_zero_weight")]
    pub proposal_retention_weight: f32,
    /// Research primitive: one independently supplied foreground box replaces
    /// detected object/text regions. Uses the original centre-cell pool and
    /// original reference8203. Coordinates are fixed, never differentiated.
    #[serde(default, skip_serializing_if = "is_false")]
    pub supplied_semantic_region: bool,
    /// Explicit bounded record708 learning intervention. None preserves historical
    /// FP32 training. Requires the original non-stacked late-key selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cq_learning: Option<CqLearning>,
    /// Named original tensors whose deployed records are Cactus-Quant.
    ///
    /// Empty keeps the historical single-record (708) behaviour exactly. When a
    /// record is declared here and its tensor is selected, `cq_learning` applies
    /// to that exact tensor with the archive's own stored-order convention. This
    /// is still a bounded research primitive: it quantizes weights of the named
    /// tensors only. Activations, KV state and every unnamed tensor keep the
    /// original FP32 contract.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cq_records: Vec<CqRecord>,
    /// Positive-assignment radius for the dense object/text objective.
    ///
    /// Zero is the original Mirage centre-cell assignment and leaves every
    /// existing run bit-identical. A positive value additionally supervises the
    /// surrounding cells with the same geometry and confidence target. The
    /// decoder is unchanged, so this is a supervision intervention, not a new
    /// inference architecture. Bounded to `AssignmentPolicy::MAX_RADIUS`.
    #[serde(default, skip_serializing_if = "is_zero_radius")]
    pub positive_radius: usize,
    /// Training-only auxiliary autoregressive sequence supervision.
    ///
    /// None preserves the historical CTC-only objective exactly. This requires the
    /// reader task and at least one selected original reader tensor; it adds
    /// `aux/*` parameters that are training-only and never composed into the
    /// deployed artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_supervision: Option<AuxSupervision>,
    /// Multiplier on the auxiliary sequence loss: `total = ctc + weight * aux`.
    ///
    /// Required with `aux_supervision`, forbidden without it. The declared value
    /// is frozen before the principal comparison and is never selected against an
    /// independent final cohort.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_weight: Option<f64>,
    /// Evidence-driven paired counterfactual candidate margin.
    ///
    /// For an answer-changing pair `(a, b)` with correct labels `y_a != y_b`, and
    /// `s(c | m)` the **per-token** candidate log-probability of candidate `c`
    /// under memory `m`:
    ///
    /// ```text
    /// L_pair = max(0, margin
    ///                + s(y_a|m_b)/n(y_a) - s(y_a|m_a)/n(y_a)
    ///                + s(y_b|m_a)/n(y_b) - s(y_b|m_b)/n(y_b))
    /// ```
    ///
    /// The rank candidate is the highest-scoring *declared* candidate of the
    /// partner's memory, so the term measures whether each image's own memory
    /// prefers its own correct label more strongly than the other image's memory
    /// does. The sign is fixed by the two independent labels; it never rewards a
    /// larger margin irrespective of correctness. Score normalisation is per
    /// token because the deployed summed score is measurably length-biased.
    ///
    /// Zero preserves the historical objective exactly and builds no second
    /// graph. Positive requires the semantic objective, supplied geometry and
    /// CPU.
    #[serde(default, skip_serializing_if = "is_zero_weight")]
    pub semantic_paired_weight: f32,
    /// Margin in nats per token for [`Self::semantic_paired_weight`].
    ///
    /// Required positive with a positive weight, forbidden otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_paired_margin: Option<f32>,
}

fn is_zero_radius(value: &usize) -> bool {
    *value == 0
}
impl Config {
    /// Read JSON. Hashes and selections are checked before any training step.
    pub fn load(path: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    }
    pub(super) fn objectives(&self) -> Vec<Objective> {
        if self.objectives.is_empty() {
            vec![Objective {
                task: self.task,
                weight: 1.,
                start_step: 0,
                end_step: None,
            }]
        } else {
            self.objectives.clone()
        }
    }
    /// The declared sources, synthesising one from `manifest` when `sources` is empty.
    ///
    /// A config may not declare both a bare `manifest` and a disagreeing source list.
    pub fn declared_sources(&self) -> Result<Vec<Source>> {
        if self.sources.is_empty() {
            let manifest = self
                .manifest
                .clone()
                .ok_or_else(|| anyhow::anyhow!("config declares neither manifest nor sources"))?;
            return Ok(vec![Source {
                name: "default".into(),
                manifest,
                cache: None,
                weight: 1.,
            }]);
        }
        if let Some(manifest) = &self.manifest {
            ensure!(
                self.sources
                    .first()
                    .is_some_and(|s| &s.manifest == manifest),
                "manifest and the first source disagree"
            );
        }
        let names: std::collections::BTreeSet<&String> =
            self.sources.iter().map(|s| &s.name).collect();
        ensure!(
            names.len() == self.sources.len()
                && !names.iter().any(|n| n.is_empty() || n.contains('/')),
            "source names must be unique and path-free"
        );
        ensure!(
            self.sources
                .iter()
                .all(|s| s.weight.is_finite() && s.weight > 0.),
            "source weights must be finite and positive"
        );
        ensure!(
            self.sources.len() <= 16,
            "at most sixteen independent sources"
        );
        Ok(self.sources.clone())
    }
    /// Load, validate and hash every declared source.
    ///
    /// Each source is validated by the same loader a single-manifest run uses, so
    /// split isolation, RGB identity and annotation states are enforced per source.
    pub(super) fn load_sources(&self) -> Result<Vec<LoadedSource>> {
        let sources: Vec<LoadedSource> = self
            .declared_sources()?
            .into_iter()
            .map(|source| {
                let manifest = Manifest::load(&source.manifest)?;
                Ok(LoadedSource {
                    sha256: crate::data::file_hash(&source.manifest)?,
                    cache: source
                        .cache
                        .clone()
                        .or_else(|| self.cache.clone())
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "config declares neither a run cache nor a source cache"
                            )
                        })?,
                    name: source.name,
                    path: source.manifest,
                    manifest,
                })
            })
            .collect::<Result<_>>()?;
        validate_source_splits(&sources)?;
        Ok(sources)
    }
    /// Combined identity of every declared source, in declaration order.
    ///
    /// A single source reduces to that source's file hash, so the historical identity
    /// is unchanged. A mixed run binds the whole set, which is what a resume must
    /// reproduce.
    pub fn sources_identity(&self) -> Result<String> {
        let sources = self.load_sources()?;
        if sources.len() == 1 {
            return Ok(sources[0].sha256.clone());
        }
        Ok(hash(&serde_json::to_vec(
            &sources
                .iter()
                .map(|s| serde_json::json!({"name": s.name, "sha256": s.sha256}))
                .collect::<Vec<_>>(),
        )?))
    }
    /// The run-level cache directory.
    pub(super) fn run_cache(&self) -> Result<&Path> {
        self.cache
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("this operation requires a run cache"))
    }
    /// The declared validation split name. `evaluate` takes an explicit split, so
    /// a comparison contract records the split the protocol fixes rather than
    /// inferring one. Every maintained runner passes `"validation"`.
    pub fn evaluation_split(&self) -> &'static str {
        "validation"
    }
    /// The single manifest this config resolves to. Evaluation, contract audits and
    /// scoring remain single-source by design; a mixed run is a training-only
    /// composition whose evaluation is per source.
    pub fn single_manifest(&self) -> Result<PathBuf> {
        let sources = self.declared_sources()?;
        ensure!(
            sources.len() == 1,
            "this operation requires exactly one manifest; declare sources only for training"
        );
        Ok(sources[0].manifest.clone())
    }
    /// Dataset mixture draws over `count` microsteps. The largest-remainder method
    /// keeps the total exact while following the declared weights.
    pub(super) fn exposure(&self, count: u64) -> Result<Vec<Exposure>> {
        let sources = self.declared_sources()?;
        ensure!(
            count <= (1u64 << 53),
            "mixture budget exceeds exact f64 integer range"
        );
        let largest = sources.iter().map(|s| s.weight).fold(0f64, f64::max);
        let total: f64 = sources.iter().map(|s| s.weight / largest).sum();
        let share = |s: &Source| (s.weight / largest) / total * count as f64;
        let mut draws: Vec<u64> = sources.iter().map(|s| share(s).floor() as u64).collect();
        let assigned: u64 = draws.iter().sum();
        ensure!(assigned <= count, "mixture rounding exceeds draw budget");
        let mut remainder: Vec<(usize, f64)> = sources
            .iter()
            .enumerate()
            .map(|(i, s)| (i, share(s) - draws[i] as f64))
            .collect();
        remainder.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (i, _) in remainder.into_iter().take((count - assigned) as usize) {
            draws[i] += 1;
        }
        ensure!(
            draws.iter().sum::<u64>() == count,
            "mixture rounding cannot fill draw budget"
        );
        Ok(sources
            .into_iter()
            .enumerate()
            .map(|(i, s)| Exposure {
                source: i,
                name: s.name,
                draws: draws[i],
            })
            .collect())
    }
    pub(super) fn accepts(&self, task: Task) -> bool {
        self.objectives().iter().any(|o| o.task == task)
    }
    fn at_step(&self, step: u64) -> Self {
        let mut c = self.clone();
        for o in &mut c.objectives {
            if step < o.start_step || o.end_step.is_some_and(|end| step >= end) {
                o.weight = 0.;
            }
        }
        c
    }
    fn digest(&self) -> Result<String> {
        let mut c = self.clone();
        c.output = PathBuf::new();
        Ok(hash(&serde_json::to_vec(&c)?))
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cq_learning: Option<CqLearning>,
    origin_sha256: String,
    archive_sha256: String,
    manifest_sha256: String,
    source_sha256: String,
    config_sha256: String,
    weights: PathBuf,
    weights_sha256: String,
    selected_parameters: Vec<Selection>,
    resume: TrainingCheckpoint,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    consumed: Vec<serde_json::Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Control {
    Original,
    ZeroVisual,
    NoRegions,
    CorruptVisual,
    SwapLabel,
    ZeroCoarse,
    ZeroRegionFeatures,
    SwapRegionMemory,
    SwapCoarseMemory,
    ZeroCoarseMemory,
    ZeroRegionMemory,
}
pub(super) struct Runtime<C: Backend = A> {
    pub control: Control,
    pub evaluation: std::cell::RefCell<tasks::EvaluationCache<C>>,
    pub reader_cache: std::cell::RefCell<BTreeMap<String, std::rc::Rc<Vec<ReaderCrop>>>>,
    pub base: ParamMap,
    pub model: PathBuf,
    pub neck: Option<crate::neck::NeckParams<C>>,
    pub decoder: DecoderWeights<C>,
    pub selections: Vec<Selection>,
    pub origin: String,
    pub manifest: String,
    pub archive: String,
    pub vocab: crate::compact::Vocabulary,
    pub supplied_semantic_region: bool,
    pub cq_learning: Option<CqLearning>,
    cq_archive: Vec<u8>,
    /// Named CQ records declared by the config. Empty means the historical
    /// single-record (708) behaviour.
    cq_records: Vec<CqRecord>,
    /// Dense positive-assignment radius. Zero is the original centre cell.
    pub positive_radius: usize,
}
/// One supplied-geometry reader crop. The crop boundary is fixed and carries no
/// derivative; only the reader weights and the CTC graph are differentiable.
#[derive(Clone, Debug)]
pub(super) struct ReaderCrop {
    pub id: String,
    pub input: Vec<f32>,
    pub frames: usize,
    pub ids: Vec<u32>,
    pub truth: String,
}
impl<C: Backend> Runtime<C> {
    pub fn new(c: &Config) -> Result<Self> {
        ensure!(
            c.steps > 0
                && c.steps
                    .checked_mul(c.accumulation as u64)
                    .is_some_and(|n| n <= (1u64 << 53))
                && c.accumulation > 0
                && c.accumulation <= 64
                && c.interval > 0
                && (1..=crate::semantic_decoder::MAX_CONTEXT).contains(&c.max_sequence),
            "invalid resource budget"
        );
        ensure!(
            c.label_smoothing.is_finite() && (0.0..1.0).contains(&c.label_smoothing),
            "invalid smoothing"
        );
        ensure!(
            c.positive_radius <= crate::detection::AssignmentPolicy::MAX_RADIUS
                && (c.positive_radius == 0 || c.accepts(Task::Detection) || c.accepts(Task::Text)),
            "positive_radius must be bounded and requires a dense objective"
        );
        ensure!(
            c.mask_dice_weight.is_finite()
                && c.mask_dice_weight >= 0.
                && (c.mask_dice_weight == 0. || c.accepts(Task::Mask)),
            "invalid mask Dice weight"
        );
        ensure!(
            c.mask_teacher_weight.is_finite()
                && c.mask_teacher_weight >= 0.
                && (c.mask_teacher_weight == 0. || c.accepts(Task::Mask)),
            "invalid mask teacher weight"
        );
        ensure!(
            if c.mask_teacher_weight > 0. {
                c.mask_teacher_sha256
                    .as_ref()
                    .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    && c.parameters.len() == 1
                    && c.parameters[0].name == "dense/coef/kernel"
                    && c.parameters[0].layer.is_none()
            } else {
                c.mask_teacher_sha256.is_none()
            },
            "mask teacher requires a bound SHA-256 and frozen prototype/geometry with only dense/coef/kernel selected"
        );
        ensure!(
            !c.supplied_semantic_region || c.accepts(Task::Semantic),
            "supplied semantic region requires semantic objective"
        );
        ensure!(
            !c.alternate_choice_order || c.accepts(Task::Semantic),
            "choice-order scheduling requires semantic supervision"
        );
        ensure!(
            c.sampling_cycle != Some(0),
            "sampling cycle must be positive"
        );
        // Auxiliary supervision is a training-only mechanism: it adds parameters
        // and a loss, never a deployed tensor. Both fields are declared together
        // or not at all, and the weight must be a usable positive multiplier.
        match (c.aux_supervision, c.aux_weight) {
            (None, None) => {}
            (Some(_), Some(weight)) => {
                ensure!(
                    c.accepts(Task::Reader),
                    "auxiliary sequence supervision requires the reader objective"
                );
                ensure!(
                    weight.is_finite() && weight > 0.,
                    "auxiliary loss weight must be finite and positive"
                );
                ensure!(
                    c.parameters.iter().any(|s| reader_tensor(&s.name)),
                    "auxiliary sequence supervision requires at least one selected reader tensor"
                );
                ensure!(
                    c.backend == TrainingBackend::Cpu,
                    "auxiliary sequence supervision requires the CPU reference backend"
                );
                ensure!(
                    !c.parameters.iter().any(|s| s.name.starts_with("aux/")),
                    "auxiliary parameters are declared by the mechanism, not by the parameter list"
                );
            }
            (Some(_), None) => {
                anyhow::bail!("auxiliary supervision requires an explicit aux_weight")
            }
            (None, Some(_)) => {
                anyhow::bail!("aux_weight requires aux_supervision")
            }
        }
        ensure!(
            c.task_sampling == TaskSampling::Union
                || (c.sample_order.is_none()
                    && !c.objectives.is_empty()
                    && c.objectives().iter().filter(|o| o.weight > 0.).count() > 1),
            "balanced task sampling requires at least two objectives and no fixed sample order"
        );
        ensure!(
            c.semantic_objective == SemanticObjective::Token || c.accepts(Task::Semantic),
            "candidate semantic objective requires semantic supervision"
        );
        // The paired counterfactual margin builds a SECOND region-memory graph for
        // the donor image. It is a semantic intervention on the same four memory
        // tensors, so it needs supplied geometry (a detected region would make the
        // two graphs' geometry differ for reasons unrelated to the label) and it
        // is not offered on the GPU policy.
        match (c.semantic_paired_weight, c.semantic_paired_margin) {
            (weight, margin) if weight == 0. && margin.is_none() => {}
            (weight, margin) => {
                ensure!(
                    weight.is_finite()
                        && weight > 0.
                        && margin.is_some_and(|m| m.is_finite() && m > 0.),
                    "paired semantic margin needs both a positive weight and an explicit margin"
                );
                ensure!(
                    c.accepts(Task::Semantic) && c.supplied_semantic_region,
                    "paired semantic margin requires the semantic objective with supplied geometry"
                );
                ensure!(
                    c.backend == TrainingBackend::Cpu,
                    "paired semantic margin requires the CPU reference backend"
                );
            }
        }
        if c.accepts(Task::Reader) || c.task_sampling == TaskSampling::Balanced {
            let sources = c.load_sources()?;
            for objective in c.objectives().iter().filter(|o| o.weight > 0.) {
                ensure!(
                    sources.iter().any(|s| s
                        .manifest
                        .records
                        .iter()
                        .any(|r| r.split == "train" && annotated(objective.task, r))),
                    "objective {:?} has no training annotations",
                    objective.task
                );
            }
        }
        ensure!(
            c.proposal_retention_weight.is_finite()
                && c.proposal_retention_weight >= 0.
                && (c.proposal_retention_weight == 0.
                    || (c.backend == TrainingBackend::Cpu
                        && !c.freeze_inactive
                        && c.trainable_columns.is_none()
                        && c.cq_learning.is_none()
                        && c.objectives()
                            .iter()
                            .all(|o| matches!(o.task, Task::Detection | Task::Text))
                        && c.parameters.iter().all(|s| s.layer.is_none()
                            && crate::neck::parameter_shapes()
                                .iter()
                                .any(|(n, _)| *n == s.name)))),
            "proposal retention requires nonnegative finite weight, CPU detection/text neck-only union updates"
        );
        if let Some(columns) = &c.trainable_columns {
            let unique: std::collections::BTreeSet<_> = columns.iter().collect();
            ensure!(
                !columns.is_empty()
                    && unique.len() == columns.len()
                    && columns.iter().all(|v| *v < 10),
                "invalid trainable dense columns"
            );
        }
        let objectives = c.objectives();
        ensure!(
            objectives.iter().all(|o| o.weight.is_finite()
                && o.weight >= 0.
                && o.start_step < c.steps
                && o.end_step
                    .is_none_or(|end| end > o.start_step && end <= c.steps))
                && objectives.iter().any(|o| o.weight > 0.),
            "invalid objective weights"
        );
        for (i, o) in objectives.iter().enumerate() {
            ensure!(
                !objectives[..i].iter().any(|p| p.task == o.task),
                "duplicate objective"
            );
        }
        if c.backend == TrainingBackend::WgpuHeads {
            ensure!(
                c.parameters.iter().all(
                    |p| crate::neck::HEAD_NAMES.contains(&p.name.as_str()) && p.layer.is_none()
                ) && c.cq_learning.is_none()
                    && c.objectives()
                        .iter()
                        .all(|o| matches!(o.task, Task::Detection | Task::Text)),
                "WGPU training is restricted to frozen-feature original output heads"
            );
        }
        if c.backend == TrainingBackend::WgpuSemantic {
            ensure!(
                c.cq_learning.is_none()
                    && c.objectives().iter().all(|o| o.task == Task::Semantic)
                    && c.parameters.iter().all(|p| !encoder_selection(&p.name)
                        && !crate::neck::parameter_shapes()
                            .iter()
                            .any(|(n, _)| *n == p.name)),
                "WGPU semantic training requires frozen encoder/neck and semantic-only objectives"
            );
        }
        if let Some(order) = &c.sample_order {
            ensure!(
                u64::try_from(order.len()).ok() == c.steps.checked_mul(c.accumulation as u64),
                "sample order length differs from budget"
            );
        }
        if c.mask_teacher_weight > 0. {
            let manifest = Manifest::load(&c.single_manifest()?)?;
            ensure!(
                manifest.schema_version == 2
                    && manifest
                        .records
                        .iter()
                        .filter(|r| { r.split == "train" && r.mask_supervised() })
                        .all(|r| !r.instances.is_empty()),
                "mask teachers require schema2 training instances"
            );
        }
        let bytes = fs::read(&c.model)?;
        let archive = fs::read(&c.archive)?;
        if c.proposal_retention_weight > 0. {
            ensure!(
                hash(&bytes) == "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"
                    && hash(&archive)
                        == "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237",
                "proposal retention requires immutable original Mirage teacher identities"
            );
        }
        if c.cq_learning.is_some() {
            ensure!(
                hash(&bytes) == "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd",
                "CQ learning requires the original FP32 checkpoint"
            );
            ensure!(
                hash(&archive)
                    == "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237",
                "CQ learning requires the pinned original archive"
            );
            // The historical single-record policy requires record 708. A declared
            // record set is a separate, explicit scope: every declared tensor must
            // be selected, must be a real CQ record in the archive, and must not
            // restate record 708 (which has its own path and its own receipt).
            if c.cq_records.is_empty() {
                ensure!(
                    c.parameters
                        .iter()
                        .any(|s| s.name == LATE_KEY && s.layer.is_none()),
                    "CQ policy requires original record708 group"
                );
            } else {
                ensure!(
                    !c.cq_records.iter().any(|r| r.record == 708),
                    "declared CQ records must not restate record 708"
                );
                let parsed = crate::compact::Archive::parse(&archive)?;
                for record in &c.cq_records {
                    ensure!(
                        c.parameters
                            .iter()
                            .any(|s| s.name == record.name && s.layer.is_none()),
                        "declared CQ record {} is not a selected whole tensor",
                        record.name
                    );
                    let encoding = parsed.inspect_cq(record.record).map_err(|e| {
                        anyhow::anyhow!("declared CQ record {}: {e}", record.record)
                    })?;
                    let entry = &parsed.entries[record.record];
                    ensure!(
                        entry.shape.as_slice() == record.stored,
                        "declared CQ record {} stored shape {:?} differs from the archive {:?}",
                        record.record,
                        record.stored,
                        entry.shape
                    );
                    ensure!(
                        !encoding.codes.is_empty(),
                        "declared CQ record {} has an empty payload",
                        record.record
                    );
                }
            }
        }
        let shared = c.parameters.iter().any(|s| {
            encoder_tensor(&s.name)
                || crate::neck::parameter_shapes()
                    .iter()
                    .any(|(n, _)| *n == s.name)
        }) || c.accepts(Task::Detection)
            || c.accepts(Task::Text);
        let neck = if shared {
            let mut neck = crate::neck::NeckParams::<C>::from_bytes(&bytes, &Default::default())?;
            neck.project = neck.project.map(|t| t.detach());
            neck.norm = neck.norm.map(|t| t.detach());
            neck.dw = neck.dw.map(|t| t.detach());
            neck.pw = neck.pw.map(|t| t.detach());
            neck.head_out = neck.head_out.detach();
            neck.head_bias = neck.head_bias.detach();
            Some(neck)
        } else {
            None
        };
        let runtime = Self {
            control: Control::Original,
            evaluation: Default::default(),
            reader_cache: Default::default(),
            model: c.model.clone(),
            neck,
            base: resume::load_model_weights(&c.model)?,
            decoder: DecoderWeights::from_bytes(&bytes, &Default::default())?,
            selections: c.parameters.clone(),
            origin: hash(&bytes),
            manifest: c.sources_identity()?,
            archive: hash(&archive),
            vocab: crate::compact::Vocabulary::from_archive(&crate::compact::Archive::parse(
                &archive,
            )?)?,
            supplied_semantic_region: c.supplied_semantic_region,
            cq_learning: c.cq_learning,
            cq_archive: if c.cq_learning.is_some() {
                archive
            } else {
                Vec::new()
            },
            cq_records: c.cq_records.clone(),
            positive_radius: c.positive_radius,
        };
        for objective in c.objectives() {
            let required = match objective.task {
                Task::Semantic => crate::semantic::parameter_shapes()
                    .into_iter()
                    .map(|(n, s)| (n.to_owned(), s))
                    .collect(),
                Task::Mask => crate::mask::parameter_shapes(),
                Task::Detection | Task::Text => crate::neck::parameter_shapes()
                    .into_iter()
                    .map(|(n, s)| (n.into(), s))
                    .collect(),
                Task::Reader => crate::reader::parameter_shapes()
                    .into_iter()
                    .map(|(n, s)| (n.to_owned(), s))
                    .collect(),
                Task::Count | Task::TextValue | Task::BoxReference => {
                    crate::semantic::parameter_shapes()
                        .into_iter()
                        .map(|(n, s)| (n.to_owned(), s))
                        .collect()
                }
            };
            validate_component(&runtime.base, &required)?;
        }
        let mask_names: Vec<_> = crate::mask::parameter_shapes()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        let mut names = std::collections::BTreeSet::new();
        ensure!(!c.parameters.is_empty(), "no trainable parameters");
        for s in &c.parameters {
            s.extent(&runtime.base)?;
            ensure!(
                names.insert(&s.name),
                "multiple selections from same tensor are not supported"
            );
            let mask = c.accepts(Task::Mask) && mask_names.contains(&s.name) && s.layer.is_none();
            let semantic = c.accepts(Task::Semantic)
                && (runtime.decoder.tensors.contains_key(&s.name)
                    || [
                        "pe_gate",
                        "slot_proj/kernel",
                        "slot_pool/kernel",
                        "slot_norm/scale",
                    ]
                    .contains(&s.name.as_str()));
            let structured = (c.accepts(Task::Count)
                || c.accepts(Task::TextValue)
                || c.accepts(Task::BoxReference))
                && decoder_name(&s.name);
            let encoder = (c.accepts(Task::Detection)
                || c.accepts(Task::Text)
                || c.accepts(Task::Mask)
                || c.accepts(Task::Semantic)
                || c.accepts(Task::Count)
                || c.accepts(Task::TextValue)
                || c.accepts(Task::BoxReference))
                && encoder_tensor(&s.name)
                && s.layer.is_none();
            let reader = c.accepts(Task::Reader) && reader_tensor(&s.name) && s.layer.is_none();
            ensure!(
                mask || semantic
                    || structured
                    || encoder
                    || reader
                    || ((c.accepts(Task::Detection) || c.accepts(Task::Text))
                        && crate::neck::parameter_shapes()
                            .iter()
                            .any(|(n, _)| *n == s.name)
                        && s.layer.is_none())
                    || (c.accepts(Task::Mask)
                        && crate::neck::parameter_shapes()
                            .iter()
                            .any(|(n, _)| *n == s.name)
                        && !crate::neck::HEAD_NAMES.contains(&s.name.as_str())
                        && s.layer.is_none())
                    || (s.name == "enc_norm/scale" && s.layer.is_none())
                    || (s.name == LATE_KEY
                        && s.layer.is_none()
                        && (c.accepts(Task::Detection)
                            || c.accepts(Task::Text)
                            || c.accepts(Task::Mask))),
                "parameter is outside the declared objective union"
            );
        }
        Ok(runtime)
    }
    /// The weight map the first forward pass actually sees, before any update.
    ///
    /// Restricted to the selected tensors, with effective weight shapes. Norm
    /// variables expand to their decoded matrix shape. A continuous mode
    /// returns exactly the master values; a compact exact-forward mode returns
    /// the dequantized values the graph consumes, which are not a fixed point of
    /// re-encoding. Frozen tensors are checked separately.
    pub fn effective_initial(&self) -> Result<ParamMap> {
        let initial = self.initial()?;
        let leaves = self.leaves(&initial, false)?;
        initial
            .iter()
            .map(|(name, declared)| {
                let tensor = self.parameter(name, &leaves)?;
                let shape = if self.cq_learning == Some(CqLearning::ScaleOnly)
                    && (self.cq_record(name).is_some() || name == LATE_KEY)
                {
                    self.base
                        .get(name)
                        .ok_or_else(|| anyhow::anyhow!("missing effective tensor {name}"))?
                        .shape
                        .clone()
                } else {
                    declared.shape.clone()
                };
                Ok((name.clone(), FlatTensor::new(shape, values(tensor)?)?))
            })
            .collect()
    }
    pub fn initial(&self) -> Result<ParamMap> {
        self.selections
            .iter()
            .map(|s| {
                if self.cq_learning == Some(CqLearning::ScaleOnly)
                    && let Some(record) = self.cq_record(&s.name)
                {
                    // The declared-record scale-only path. The trainable variable is
                    // the log of each stored FP16 group norm, so the graph sees the
                    // exact directions the archive holds and only their scale moves.
                    // Zero norms are genuine structural zeros in this codec; the
                    // log needs a floor, and reviving a dead group from exactly zero
                    // is deliberately not possible because `exp(ln(0))` would be an
                    // infinite step.
                    let original = crate::compact::Archive::parse(&self.cq_archive)?
                        .inspect_cq(record.record)?;
                    ensure!(
                        original.scales.iter().all(|s| *s > 0.),
                        "log-scale initialization requires positive original scales; \
                         record {} has {} exactly-zero norms",
                        record.record,
                        original.scales.iter().filter(|s| **s == 0.).count()
                    );
                    return Ok((
                        s.id(),
                        FlatTensor::new(
                            vec![original.scales.len()],
                            original.scales.iter().map(|s| s.ln()).collect(),
                        )?,
                    ));
                }
                if s.name == LATE_KEY && self.cq_learning == Some(CqLearning::ScaleOnly) {
                    let original =
                        crate::compact::Archive::parse(&self.cq_archive)?.inspect_cq(708)?;
                    ensure!(
                        original.scales.iter().all(|s| *s > 0.),
                        "log-scale initialization requires positive original scales"
                    );
                    return Ok((
                        s.id(),
                        FlatTensor::new(
                            vec![original.scales.len()],
                            original.scales.iter().map(|s| s.ln()).collect(),
                        )?,
                    ));
                }
                let (start, n, shape) = s.extent(&self.base)?;
                let values = if s.name == LATE_KEY
                    && matches!(
                        self.cq_learning,
                        Some(CqLearning::CompactInit | CqLearning::CompactExactForward)
                    ) {
                    logical_key(
                        &crate::compact::Archive::parse(&self.cq_archive)?
                            .inspect_cq(708)?
                            .values,
                    )
                } else if matches!(
                    self.cq_learning,
                    Some(CqLearning::CompactInit | CqLearning::CompactExactForward)
                ) && let Some(record) = self.cq_record(&s.name)
                {
                    ensure!(
                        start == 0 && n == shape.iter().product::<usize>(),
                        "compact initialization requires a whole-tensor CQ selection"
                    );
                    self.record_values(record)?
                } else {
                    self.base[&s.name].values[start..start + n].to_vec()
                };
                Ok((s.id(), FlatTensor::new(shape, values)?))
            })
            .collect()
    }
    pub fn leaves(
        &self,
        params: &ParamMap,
        training: bool,
    ) -> Result<BTreeMap<String, Tensor<C, 1>>> {
        let initial = self.initial()?;
        // A training-only auxiliary parameter is not part of the original model, so
        // it is accepted here and simply carried through as a leaf: the reader and
        // the auxiliary decoder both take their values from this one map. Anything
        // else that is not a selected original tensor is still a name mismatch.
        let declared: BTreeMap<&String, &FlatTensor> = params
            .iter()
            .filter(|(name, _)| !aux_tensor(name.as_str()))
            .collect();
        ensure!(
            declared.len() == initial.len()
                && declared
                    .iter()
                    .all(|(name, p)| initial.get(*name).is_some_and(|i| i.shape == p.shape)),
            "selected checkpoint tensor names differ"
        );
        ensure!(
            params.iter().all(|(n, p)| {
                let reference = initial.get(n).or_else(|| {
                    // The auxiliary initial values are the mechanism's own recipe, so
                    // a trained value must match the declared shape and nothing else.
                    let shape = crate::aux_sequence::AUX_PARAM_SHAPES
                        .iter()
                        .zip(crate::aux_sequence::AUX_PARAM_NAMES)
                        .find(|(_, candidate)| *candidate == n.as_str())
                        .map(|(shape, _)| *shape);
                    shape.and_then(|shape| (p.shape.as_slice() == shape).then_some(p))
                });
                reference.is_some_and(|r| {
                    p.shape == r.shape
                        && p.values.len() == r.values.len()
                        && p.values.iter().all(|v| v.is_finite())
                })
            }),
            "invalid selected checkpoint shape or values"
        );
        params
            .iter()
            .map(|(n, p)| {
                let t = Tensor::from_data(
                    TensorData::new(p.values.clone(), [p.values.len()]),
                    &Default::default(),
                );
                Ok((n.clone(), if training { t.require_grad() } else { t }))
            })
            .collect()
    }
    pub fn parameter(
        &self,
        name: &str,
        leaves: &BTreeMap<String, Tensor<C, 1>>,
    ) -> Result<Tensor<C, 1>> {
        let p = &self.base[name];
        if let Some(s) = self.selections.iter().find(|s| s.name == name) {
            let (start, n, _) = s.extent(&self.base)?;
            let leaf = leaves
                .get(&s.id())
                .ok_or_else(|| anyhow::anyhow!("missing selected leaf"))?
                .clone();
            if name == LATE_KEY
                && matches!(
                    self.cq_learning,
                    Some(
                        CqLearning::ExactForward
                            | CqLearning::CompactExactForward
                            | CqLearning::ScaleOnly
                    )
                )
            {
                return self.quantized_key(leaf);
            }
            // A declared CQ record with the exact-forward policy takes the same
            // treatment as record 708: the forward uses the real serialized
            // quantization and an exactly-zero surrogate edge supplies the VJP.
            if let Some(record) = self.cq_record(name)
                && matches!(
                    self.cq_learning,
                    Some(CqLearning::ExactForward | CqLearning::CompactExactForward)
                )
            {
                return self.quantized_record(record, leaf);
            }
            // Declared-record scale-only: the codes are the archive's original
            // codes, exactly unchanged. Only the FP16 group norms are rewritten,
            // through the real `scale_cq`, so the forward value is the deployed
            // representation. The surrogate edge makes d(dequantized)/d(log scale)
            // equal to the decoded direction, which is the true derivative of a
            // positive scale times a fixed direction.
            if let Some(record) = self.cq_record(name)
                && self.cq_learning == Some(CqLearning::ScaleOnly)
            {
                return self.scaled_record(record, leaf);
            }
            if start == 0 && n == p.values.len() {
                return Ok(leaf);
            }
            let mut parts = Vec::new();
            if start > 0 {
                parts.push(Tensor::from_data(
                    TensorData::new(p.values[..start].to_vec(), [start]),
                    &Default::default(),
                ));
            }
            parts.push(leaf);
            let end = start + n;
            if end < p.values.len() {
                parts.push(Tensor::from_data(
                    TensorData::new(p.values[end..].to_vec(), [p.values.len() - end]),
                    &Default::default(),
                ));
            }
            Ok(Tensor::cat(parts, 0))
        } else {
            Ok(Tensor::from_data(
                TensorData::new(p.values.clone(), [p.values.len()]),
                &Default::default(),
            ))
        }
    }
    pub fn compose(&self, params: &ParamMap) -> Result<ParamMap> {
        let mut model = self.base.clone();
        for s in &self.selections {
            let (start, n, shape) = s.extent(&self.base)?;
            let p = &params[&s.id()];
            if s.name == LATE_KEY
                && matches!(
                    self.cq_learning,
                    Some(
                        CqLearning::ExactForward
                            | CqLearning::CompactExactForward
                            | CqLearning::ScaleOnly
                    )
                )
            {
                let encoded = self.encode_key(&p.values)?;
                model
                    .get_mut(LATE_KEY)
                    .ok_or_else(|| anyhow::anyhow!("missing original key"))?
                    .values = logical_key(&encoded.values);
                continue;
            }
            if let Some(_record) = self.cq_record(&s.name)
                && matches!(
                    self.cq_learning,
                    Some(CqLearning::ExactForward | CqLearning::CompactExactForward)
                )
            {
                ensure!(
                    start == 0 && n == shape.iter().product::<usize>(),
                    "CQ export requires a whole-tensor selection"
                );
                // The composed checkpoint carries the trained MASTER, not a
                // dequantised payload. Decode-then-requantise is NOT the identity
                // (codes are stable but live group norms shrink, measured in
                // `declared_cq_records_round_trip_through_the_real_archive`), so
                // writing a dequantised value here would make the export script
                // quantise an already-quantised matrix and lose a second time.
                // The export script encodes the master once, which is the path
                // the archive format is defined against.
                model
                    .get_mut(&s.name)
                    .ok_or_else(|| anyhow::anyhow!("missing original"))?
                    .values[start..start + n]
                    .copy_from_slice(&p.values);
                continue;
            }
            // Declared-record scale-only: the trained variable is one log norm per
            // `(row, 128-column group)`, not a weight. Composing it means writing
            // the *decoded* matrix the archive will hold — the original codes at
            // the new norms — so a downstream export does not have to know the
            // representation. `scaled_record` already asserts the codes did not
            // move, so this cannot silently become a re-quantisation.
            if let Some(record) = self.cq_record(&s.name)
                && self.cq_learning == Some(CqLearning::ScaleOnly)
            {
                let leaf = Tensor::<C, 1>::from_data(
                    TensorData::new(p.values.clone(), [p.values.len()]),
                    &Default::default(),
                );
                let decoded = self.scaled_record(record, leaf)?;
                let values = values(decoded)?;
                ensure!(
                    values.len() == n,
                    "scale-only record {} decodes {} values, selection is {n}",
                    s.name,
                    values.len()
                );
                model
                    .get_mut(&s.name)
                    .ok_or_else(|| anyhow::anyhow!("missing original"))?
                    .values[start..start + n]
                    .copy_from_slice(&values);
                continue;
            }
            ensure!(
                p.shape == shape && p.values.len() == n,
                "selection shape differs"
            );
            ensure!(
                p.values.iter().all(|v| v.is_finite()),
                "nonfinite specialist weight"
            );
            model
                .get_mut(&s.name)
                .ok_or_else(|| anyhow::anyhow!("missing original"))?
                .values[start..start + n]
                .copy_from_slice(&p.values);
        }
        Ok(model)
    }
    /// Supplied-geometry reader crops for one record, computed once per Runtime.
    /// Infeasible crops (wider than one 320-pixel window, or too few frames for
    /// their transcription) are excluded and never truncated. Missing
    /// transcriptions are not negative labels.
    pub fn reader_crops(&self, record: &Record) -> Result<std::rc::Rc<Vec<ReaderCrop>>> {
        cached_reader_crops(&self.reader_cache, record)
    }

    fn encode_key(&self, master: &[f32]) -> Result<crate::compact::CqEncoding> {
        let archive = crate::compact::Archive::parse(&self.cq_archive)?;
        if self.cq_learning == Some(CqLearning::ScaleOnly) {
            ensure!(master.len() == 128, "log-scale extent differs");
            archive.scale_cq(708, &master.iter().map(|s| s.exp()).collect::<Vec<_>>())
        } else {
            ensure!(master.len() == 16384, "master key extent differs");
            archive.quantize_cq(708, &stored_key(master))
        }
    }

    /// The declared CQ record for a tensor name, if any.
    fn cq_record(&self, name: &str) -> Option<&CqRecord> {
        self.cq_records.iter().find(|r| r.name == name)
    }

    /// Exact serialized CQ forward for one declared record, plus a surrogate.
    ///
    /// The forward value is the dequantized view of the real packed payload, so
    /// what the graph sees is what the archive will store and the deployed reader
    /// will read. The surrogate edge is `leaf - leaf.detach()`, whose value is
    /// exactly zero and whose derivative is exactly one: the gradient is the
    /// straight-through estimator for a discontinuous quantizer. It is a declared
    /// training surrogate, not the derivative of code selection.
    fn quantized_record(&self, record: &CqRecord, leaf: Tensor<C, 1>) -> Result<Tensor<C, 1>> {
        let detached = leaf.clone().detach();
        let n = leaf.dims()[0];
        let master = values(detached.clone())?;
        let stored = to_stored(record, &master)?;
        let encoded = crate::compact::Archive::parse(&self.cq_archive)?
            .quantize_cq(record.record, &stored)?;
        let logical = to_logical(record, &encoded.values)?;
        let quantized = Tensor::from_data(TensorData::new(logical, [n]), &Default::default());
        Ok(quantized + (leaf - detached))
    }

    /// Declared-record scale-only forward: original codes, rewritten group norms.
    ///
    /// The codec decodes one (row, 128-column group) block as the inverse Hadamard
    /// of `codebook[code]` times that block's stored norm. With the codes held
    /// exactly fixed the block is **linear** in the norm and no other block depends
    /// on it, so:
    ///
    /// - `forward` is the real deployed reading with the current norms;
    /// - `d(block)/d(ln norm_g) = norm_g * unit_block_g`, where `unit_block_g` is
    ///   the same decode with every norm set to one.
    ///
    /// The backward rule uses the analytic derivative of continuous reconstruction:
    /// unit direction times `exp(leaf)`. The forward rounds norms to FP16. Passing
    /// this continuous derivative through that rounding is a surrogate, not the
    /// mathematical derivative of the serialized forward.
    ///
    /// # Errors
    /// Rejects a non-CQ record, a leaf whose extent is not the stored norm count,
    /// nonfinite values, or a record geometry that does not match its norm count.
    fn scaled_record(&self, record: &CqRecord, leaf: Tensor<C, 1>) -> Result<Tensor<C, 1>> {
        let archive = crate::compact::Archive::parse(&self.cq_archive)?;
        let entry = &archive.entries[record.record];
        let [rows, cols] = [entry.shape[0], entry.shape[1]];
        let padded = cols.div_ceil(128);
        let groups = rows * padded;
        ensure!(
            leaf.dims()[0] == groups,
            "log-scale leaf extent {} differs from {groups}",
            leaf.dims()[0]
        );
        let values_len = rows * cols;
        let log_scales = values(leaf.clone().detach())?;
        ensure!(
            log_scales.iter().all(|v| v.is_finite()),
            "nonfinite log scale"
        );
        let scales = log_scales.iter().map(|s| s.exp()).collect::<Vec<_>>();
        let encoded = archive.scale_cq(record.record, &scales)?;
        ensure!(
            encoded.codes == archive.inspect_cq(record.record)?.codes,
            "scale-only encoding changed a code"
        );
        let forward_values = to_logical(record, &encoded.values)?;
        ensure!(
            forward_values.len() == values_len,
            "forward extent differs from the record geometry"
        );
        let forward = Tensor::<C, 1>::from_data(
            TensorData::new(forward_values, [values_len]),
            &leaf.device(),
        );
        // Unit-norm padded decode, in stored (row-major, padded) order.
        let unit = archive.unit_padded_cq(record.record)?;
        ensure!(
            unit.len() == rows * padded * 128,
            "unit direction extent differs"
        );
        let direction =
            Tensor::<C, 2>::from_data(TensorData::new(unit, [rows, padded * 128]), &leaf.device());
        // `exp(leaf)` on the group axis, broadcast over that group's 128 elements.
        let expanded = leaf
            .clone()
            .exp()
            .reshape([rows, padded])
            .unsqueeze_dim::<3>(2)
            .repeat_dim(2, 128)
            .reshape([rows, padded * 128]);
        let stored_surrogate = direction * expanded;
        // Stored rows are `rows x padded*128`; the logical master keeps `cols`
        // columns of each row's stored order and, for a transposed record, the
        // stored matrix transpose. Both steps are tensor ops so the graph edge
        // survives: a host-side reindex would detach the surrogate.
        let narrowed = stored_surrogate.reshape([rows, padded * 128]);
        let narrowed = narrowed.slice_dim(1, 0..cols);
        let surrogate = if record.transpose {
            narrowed.transpose().reshape([values_len])
        } else {
            narrowed.reshape([values_len])
        };
        // The surrogate uses continuous norms; the forward uses rounded norms.
        // Its derivative is the continuous scale derivative. `forward + (surrogate -
        // surrogate.detach())` therefore reports the real value exactly while
        // carrying that derivative; adding `surrogate` outright would double the
        // reported value.
        let detached_surrogate = surrogate.clone().detach();
        Ok(forward + (surrogate - detached_surrogate))
    }

    /// Logical dequantized values of one declared record, for initialization.
    fn record_values(&self, record: &CqRecord) -> Result<Vec<f32>> {
        let stored = crate::compact::Archive::parse(&self.cq_archive)?
            .inspect_cq(record.record)?
            .values;
        to_logical(record, &stored)
    }

    fn quantized_key(&self, leaf: Tensor<C, 1>) -> Result<Tensor<C, 1>> {
        let encoded = self.encode_key(&values(leaf.clone().detach())?)?;
        let quantized = Tensor::from_data(
            TensorData::new(logical_key(&encoded.values), [16384]),
            &leaf.device(),
        );
        let surrogate = if self.cq_learning == Some(CqLearning::ScaleOnly) {
            let scales = leaf.exp();
            let delta = (scales.clone() - scales.detach()).reshape([32, 4, 1]);
            let archive = crate::compact::Archive::parse(&self.cq_archive)?;
            let directions = archive.scale_cq(708, &[1.; 128])?.values;
            (Tensor::<C, 3>::from_data(TensorData::new(directions, [32, 4, 128]), &delta.device())
                * delta)
                .reshape([32, 512])
                .transpose()
                .reshape([16384])
        } else {
            leaf.clone() - leaf.detach()
        };
        // Exact quantized forward plus an exactly-zero surrogate edge. No
        // subtraction of two differently rounded nonzero weight representations.
        Ok(quantized + surrogate)
    }
    fn cq_receipt(&self, params: &ParamMap) -> Result<Option<serde_json::Value>> {
        if self.cq_learning.is_none() {
            return Ok(None);
        }
        // The historical receipt covers record 708 only. A declared-record run
        // has no 708 selection, so it must report the records it actually used
        // rather than indexing `params` at a tensor that is not selected.
        if !params.contains_key(LATE_KEY) {
            let mut rows = Vec::new();
            for record in &self.cq_records {
                let p = params.get(&record.name).ok_or_else(|| {
                    anyhow::anyhow!("missing declared CQ selection {}", record.name)
                })?;
                // In scale-only the selection holds one log norm per group, not a
                // master matrix. Encoding it means rewriting the original norms
                // with the codes held fixed, which is what `scale_cq` does; a
                // `to_stored` here would read 64 log scales as a 64x32 matrix.
                let encoded = if self.cq_learning == Some(CqLearning::ScaleOnly) {
                    crate::compact::Archive::parse(&self.cq_archive)?.scale_cq(
                        record.record,
                        &p.values.iter().map(|s| s.exp()).collect::<Vec<_>>(),
                    )?
                } else {
                    let stored = to_stored(record, &p.values)?;
                    crate::compact::Archive::parse(&self.cq_archive)?
                        .quantize_cq(record.record, &stored)?
                };
                let original =
                    crate::compact::Archive::parse(&self.cq_archive)?.inspect_cq(record.record)?;
                // The training forward reads `scaled_record`/`quantized_record`, which build
                // exactly this payload. Carrying it verbatim lets an exporter write the trained
                // bytes instead of re-deriving them from the composed *decoded matrix*: decoding
                // and re-encoding is not a fixed point, so that detour moves codes and norms the
                // graph never saw. This is the declared-record counterpart of the record-708
                // `payload_hex` route and is populated for every mode, including the zero-update
                // control, where `scale_cq` at the original norms reproduces the original bytes.
                rows.push(serde_json::json!({
                    "record": record.record,
                    "logical_name": record.name,
                    "stored_shape": record.stored,
                    "transpose": record.transpose,
                    "payload_sha256": hash(&encoded.payload),
                    "payload_hex": encoded.payload.iter().map(|b|format!("{b:02x}")).collect::<String>(),
                    "changed_codes": encoded.codes.iter().zip(&original.codes).filter(|(a, b)| a != b).count(),
                    "changed_scales": encoded.scales.iter().zip(&original.scales).filter(|(a, b)| a.to_bits() != b.to_bits()).count(),
                }));
            }
            return Ok(Some(serde_json::json!({
                "mode": self.cq_learning,
                "declared_records": rows,
                "origin_archive_sha256": hash(&self.cq_archive),
                "backward_rule": if self.cq_learning == Some(CqLearning::ScaleOnly) {
                    "continuous fixed-code log-norm derivative passed through FP16 norm rounding"
                } else if self.cq_learning == Some(CqLearning::CompactInit) {
                    "ordinary continuous master derivative"
                } else {
                    "identity surrogate through CQ quantization"
                },
                "selected_tensor_count": params.len(),
                "trainable_variables": params.values().map(|p| p.values.len()).sum::<usize>(),
                "scope": "declared CQ records only; other selected tensors may use ordinary weight learning; frozen execution dependencies remain FP32; not full packed-model training",
            })));
        }
        let encoded = self.encode_key(&params[LATE_KEY].values)?;
        let original = crate::compact::Archive::parse(&self.cq_archive)?.inspect_cq(708)?;
        Ok(Some(
            serde_json::json!({"mode":self.cq_learning,"record":708,"logical_name":LATE_KEY,"origin_archive_sha256":hash(&self.cq_archive),"payload_sha256":hash(&encoded.payload),"payload_hex":encoded.payload.iter().map(|b|format!("{b:02x}")).collect::<String>(),"changed_codes":encoded.codes.iter().zip(&original.codes).filter(|(a,b)|a!=b).count(),"changed_scales":encoded.scales.iter().zip(&original.scales).filter(|(a,b)|a.to_bits()!=b.to_bits()).count(),"encoding":encoded,"scope":"one CQ2 group in otherwise FP32 original training; exact serialized forward; documented surrogate, not discrete finite differences"}),
        ))
    }
}

fn logical_key(stored: &[f32]) -> Vec<f32> {
    (0..16384)
        .map(|i| stored[(i % 32) * 512 + i / 32])
        .collect()
}
fn stored_key(logical: &[f32]) -> Vec<f32> {
    (0..16384)
        .map(|i| logical[(i % 512) * 32 + i / 512])
        .collect()
}

/// Transpose a row-major `rows x cols` matrix into `cols x rows`.
fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    // The result is `cols` rows of width `rows`, so output index `i` is
    // (row' = i / rows, col' = i % rows). That element is source (row = col',
    // col = row'), i.e. `col' * cols + row'`.
    (0..cols * rows)
        .map(|i| values[(i % rows) * cols + i / rows])
        .collect()
}

/// Stored-order values for one declared CQ record.
///
/// The master the trainer holds is always the logical tensor. A record whose
/// archive layout is the logical transpose must be transposed into stored order
/// before `quantize_cq`, and transposed back afterwards. Both directions are
/// explicit here and the extents are checked, so a shape mistake fails instead of
/// silently quantizing the wrong matrix.
fn to_stored(record: &CqRecord, logical: &[f32]) -> Result<Vec<f32>> {
    let [rows, cols] = record.stored;
    ensure!(
        logical.len() == rows * cols,
        "CQ record {} master has {} values, stored shape {rows}x{cols} expects {}",
        record.name,
        logical.len(),
        rows * cols
    );
    Ok(if record.transpose {
        transpose(logical, cols, rows)
    } else {
        logical.to_vec()
    })
}

fn to_logical(record: &CqRecord, stored: &[f32]) -> Result<Vec<f32>> {
    let [rows, cols] = record.stored;
    ensure!(
        stored.len() == rows * cols,
        "CQ record {} payload has {} values, stored shape {rows}x{cols} expects {}",
        record.name,
        stored.len(),
        rows * cols
    );
    Ok(if record.transpose {
        transpose(stored, rows, cols)
    } else {
        stored.to_vec()
    })
}

/// Train an original capability with AdamW, token/pixel masking and exact state.
///
/// `stop_after` stops only at an optimizer boundary. `resume_state` restores the
/// existing [`TrainingCheckpoint`], including moments, schedule, RNG and progress.
/// Visual features are frozen unless `enc_norm/scale` is selected. That selection
/// recomputes original vision per example. Region memory is recomputed per step.
/// Model-only weights remain separate from resumable state. Test metrics are
/// computed only by [`evaluate`], never by this function.
pub fn train(c: &Config, resume_state: Option<&Path>, stop_after: Option<u64>) -> Result<PathBuf> {
    match c.backend {
        TrainingBackend::Cpu => train_backend::<A>(c, resume_state, stop_after),
        TrainingBackend::WgpuHeads | TrainingBackend::WgpuSemantic => {
            #[cfg(feature = "gpu-wgpu")]
            {
                initialize_gpu_heads()?;
                train_backend::<Autodiff<burn_wgpu::Wgpu<f32>>>(c, resume_state, stop_after)
            }
            #[cfg(not(feature = "gpu-wgpu"))]
            {
                anyhow::bail!("WGPU training requires gpu-wgpu; no CPU fallback")
            }
        }
    }
}
fn train_backend<C: burn::tensor::backend::AutodiffBackend>(
    c: &Config,
    resume_state: Option<&Path>,
    stop_after: Option<u64>,
) -> Result<PathBuf> {
    let sources = c.load_sources()?;
    let mixed = sources.len() > 1;
    let runtime = Runtime::<C>::new(c)?;
    let evaluation = Runtime::<B>::new(c)?;
    // Every training record keeps the identity of the source it came from. A single
    // source preserves the historical flat list exactly.
    let base_train: Vec<(usize, &Record)> = sources
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            s.manifest
                .records
                .iter()
                .filter(|r| r.split == "train")
                .map(move |r| (i, r))
        })
        .collect();
    let train: Vec<(usize, &Record)> = base_train
        .iter()
        .copied()
        .filter(|(_, r)| {
            c.objectives()
                .iter()
                .any(|o| o.weight > 0. && annotated(o.task, r))
        })
        .collect();
    ensure!(!train.is_empty(), "task has no training annotations");
    ensure!(
        !mixed || c.sample_order.is_none(),
        "a fixed sample order cannot address several independent manifests"
    );
    if mixed {
        for (i, source) in sources.iter().enumerate() {
            ensure!(
                train.iter().any(|(s, _)| *s == i),
                "source {} has no record supervised by the active objectives",
                source.name
            );
        }
    }
    // A mixed run draws by the declared weights through a per-source draw quota, so a
    // 2:1 declaration really produces two draws for every one. The quota is the
    // largest-remainder apportionment of `steps * accumulation`, which keeps the total
    // exact and makes the mixture reproducible from the config alone. A source that
    // cannot serve a sampled objective does not consume its quota.
    let exposure = c.exposure(c.steps * c.accumulation as u64)?;
    let mut drawn = vec![0u64; exposure.len()];
    let digest = c.digest()?;
    let mut params = runtime.initial()?;
    // Auxiliary supervision adds training-only parameters to the same map, so one
    // AdamW step updates both heads. `aux_parameters` is empty without the
    // mechanism, leaving a CTC-only run's parameter map unchanged.
    for (name, tensor) in aux_parameters(c)? {
        ensure!(
            params.insert(name.clone(), tensor).is_none(),
            "auxiliary parameter {name} collides with a selected tensor"
        );
    }
    let mut optimizer: Box<dyn ParameterUpdate> = Box::new(AdamW::new(c.optimizer_groups.clone()));
    let mut order = Order::new(c.seed);
    let mut progress = Progress::default();
    let mut consumed = Vec::new();
    let mut scheduler = SchedulerState {
        definition: c.schedule.clone(),
        step: 0,
    };
    if let Some(path) = resume_state {
        let state: State = serde_json::from_slice(&fs::read(path)?)?;
        verify_state(c, &runtime, &state, &sources)?;
        params = resume::load_model_weights(&state.weights)?;
        state.resume.verify_model(&params)?;
        optimizer = state.resume.optimizer()?;
        order = Order::restore(state.resume.rng);
        progress = state.resume.progress;
        // The mixture quota is part of the schedule, so the draws already taken must be
        // reconstructed from the consumed receipts. Resetting them would restart the
        // mixture at every resume and break reproducibility.
        for receipt in &state.consumed {
            if let Some(name) = receipt["source"].as_str()
                && let Some(index) = sources.iter().position(|s| s.name == name)
            {
                drawn[index] += 1;
            }
        }
        consumed = state.consumed;
        scheduler = state.resume.scheduler;
    }
    fs::create_dir_all(&c.output)?;
    let mut history = if let Some(path) = resume_state {
        let parent = path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("resume parent absent"))?;
        let history_path = parent.join(format!("history-through-{:06}.json", scheduler.step));
        let prior: Vec<serde_json::Value> =
            serde_json::from_slice(&fs::read(&history_path).map_err(|e| {
                anyhow::anyhow!("resume validation history {}: {e}", history_path.display())
            })?)?;
        ensure!(
            prior.last().and_then(|r| r["step"].as_u64()) == Some(scheduler.step),
            "resume history boundary differs"
        );
        ensure!(
            prior
                .windows(2)
                .all(|p| p[0]["step"].as_u64() < p[1]["step"].as_u64()),
            "resume history steps are not strictly increasing"
        );
        prior
    } else {
        Vec::new()
    };
    if c.objectives.is_empty() && resume_state.is_none() {
        let initial = score_all(c, &evaluation, &sources, &params, "validation")?;
        history.push(serde_json::json!({"step":scheduler.step,"validation":initial}));
    }
    let stop = stop_after.unwrap_or(c.steps).min(c.steps);
    ensure!(scheduler.step <= stop, "resume step exceeds stop budget");
    while scheduler.step < stop {
        let step_active = c.at_step(scheduler.step);
        ensure!(
            step_active.objectives().iter().any(|o| o.weight > 0.),
            "step has no active objectives"
        );
        let step_start = Instant::now();
        let mut sums = ParamMap::new();
        let mut ownership = params
            .iter()
            .map(|(name, p)| (name.clone(), vec![false; p.values.len()]))
            .collect::<crate::optim::UpdateMask>();
        let mut losses = Vec::new();
        let mut forward_s = 0.;
        let mut backward_s = 0.;
        let mut loading_s = 0.;
        let mut observations = Vec::new();
        for microstep in 0..c.accumulation {
            let ordinal = progress.samples_seen + microstep as u64;
            if ordinal > 0
                && c.sampling_cycle
                    .is_some_and(|period| ordinal.is_multiple_of(period))
            {
                order = Order::new(c.seed);
            }
            // A source with quota left that can supervise this task. Used both to keep
            // the task draw serviceable and to weight the source draw.
            let can_serve = |task: Task| -> bool {
                train
                    .iter()
                    .any(|(s, r)| (!mixed || drawn[*s] < exposure[*s].draws) && annotated(task, r))
            };
            let active = if c.task_sampling == TaskSampling::Balanced {
                // A task is drawable only while some source can still serve it. Without
                // this, an exhausted source and a drawn task would deadlock the run.
                let tasks: Vec<Task> = step_active
                    .objectives()
                    .into_iter()
                    .filter(|o| o.weight > 0.)
                    .map(|o| o.task)
                    .filter(|task| can_serve(*task))
                    .collect();
                ensure!(
                    !tasks.is_empty(),
                    "declared mixture has no remaining capacity for any active task"
                );
                let task = tasks[order
                    .next_index(tasks.len())
                    .ok_or_else(|| anyhow::anyhow!("empty balanced task set"))?];
                let mut chosen = step_active.clone();
                for objective in &mut chosen.objectives {
                    if objective.task != task {
                        objective.weight = 0.;
                    }
                }
                chosen
            } else {
                step_active.clone()
            };
            // Dataset mixture: draw a source among those able to serve the active
            // objective set, then a record within it. A source with no record for the
            // sampled task is not a drawing candidate rather than a hard failure,
            // because independent manifests are explicitly allowed to provide
            // different capabilities. Declared weights still control the mixture
            // whenever both sources can serve.
            let (source, r) = if mixed {
                // A source is a candidate while it can serve the sampled objectives and
                // still has quota left. Capacity is weighted by the remaining quota, so
                // the declared mixture is realised rather than merely reported.
                let serving: Vec<(usize, u64)> = exposure
                    .iter()
                    .filter(|e| {
                        drawn[e.source] < e.draws
                            && train.iter().any(|(s, r)| {
                                *s == e.source
                                    && active
                                        .objectives()
                                        .iter()
                                        .any(|o| o.weight > 0. && annotated(o.task, r))
                            })
                    })
                    .map(|e| (e.source, e.draws - drawn[e.source]))
                    .collect();
                // When every eligible source has spent its quota the budget has been
                // reached; continuing would silently stop matching the declared mixture.
                ensure!(
                    !serving.is_empty(),
                    "declared mixture exhausted after {ordinal} microsteps; the budget or the weights are inconsistent"
                );
                let total: u64 = serving.iter().map(|(_, left)| *left).sum();
                let mut ticket = order
                    .next_index(usize::try_from(total)?)
                    .ok_or_else(|| anyhow::anyhow!("empty source mixture"))?
                    as u64;
                let mut chosen = serving[0].0;
                for (index, left) in &serving {
                    if ticket < *left {
                        chosen = *index;
                        break;
                    }
                    ticket -= *left;
                }
                drawn[chosen] += 1;
                let candidates: Vec<&Record> = train
                    .iter()
                    .filter(|(s, r)| {
                        *s == chosen
                            && active
                                .objectives()
                                .iter()
                                .any(|o| o.weight > 0. && annotated(o.task, r))
                    })
                    .map(|(_, r)| *r)
                    .collect();
                let idx = order
                    .next_index(candidates.len())
                    .ok_or_else(|| anyhow::anyhow!("empty source train set"))?;
                (chosen, candidates[idx])
            } else {
                let candidates: Vec<&Record> = train
                    .iter()
                    .filter(|(_, r)| {
                        active
                            .objectives()
                            .iter()
                            .any(|o| o.weight > 0. && annotated(o.task, r))
                    })
                    .map(|(_, r)| *r)
                    .collect();
                ensure!(
                    !candidates.is_empty(),
                    "sampled task has no training annotations"
                );
                let r = if let Some(samples) = &c.sample_order {
                    let id = samples
                        .get(usize::try_from(ordinal)?)
                        .ok_or_else(|| anyhow::anyhow!("sample ordinal outside budget"))?;
                    candidates
                        .into_iter()
                        .find(|r| r.id == *id)
                        .ok_or_else(|| {
                            anyhow::anyhow!("planned sample {id} is not supervised by active tasks")
                        })?
                } else {
                    let idx = order
                        .next_index(candidates.len())
                        .ok_or_else(|| anyhow::anyhow!("empty train"))?;
                    candidates[idx]
                };
                (0usize, r)
            };
            let source_manifest = &sources[source];
            let start = Instant::now();
            // A reader-only microstep never builds the visual graph (see
            // `tasks::joint_loss`), so it must not require the encoder feature
            // cache either. Preparing that cache costs one full encoder forward
            // per image and would be pure waste for a reader experiment. Every
            // run with at least one visual objective takes the historical path
            // unchanged, including the cache identity checks.
            let needs_visual = active
                .objectives()
                .iter()
                .any(|o| o.weight > 0. && o.task != Task::Reader);
            let (meta, features) = if needs_visual {
                data::Cached::load(
                    &source_manifest.cache,
                    r,
                    &runtime.origin,
                    &source_manifest.sha256,
                )?
            } else {
                ensure!(
                    r.reader_supervised(),
                    "reader-only microstep has no reader supervision"
                );
                (data::Cached::empty(r), ParamMap::new())
            };
            loading_s += start.elapsed().as_secs_f64();
            let leaves = runtime.leaves(&params, true)?;
            let start = Instant::now();
            let mut alternate = None;
            if c.alternate_choice_order && !(ordinal).is_multiple_of(2) {
                let mut target = source_manifest.manifest.clone();
                let crate::forms::FormField::Choice { choices, .. } = &mut target.fields[0] else {
                    unreachable!()
                };
                choices.reverse();
                alternate = Some(target);
            }
            let (loss, task_rows) = tasks::joint_loss(
                &active,
                &runtime,
                alternate.as_ref().unwrap_or(&source_manifest.manifest),
                r,
                &meta,
                &features,
                &leaves,
            )?;
            observations.push(serde_json::json!({
                "id": r.id,
                "ordinal": ordinal,
                "source": source_manifest.name,
                "source_sha256": source_manifest.sha256,
                "task": if c.task_sampling == TaskSampling::Balanced {
                    serde_json::json!(active
                        .objectives()
                        .iter()
                        .find(|o| o.weight > 0.)
                        .map(|o| o.task))
                } else {
                    serde_json::Value::Null
                },
                "tasks": task_rows,
            }));
            for (name, mask) in &mut ownership {
                if crate::neck::HEAD_NAMES.contains(&name.as_str()) {
                    for (i, value) in mask.iter_mut().enumerate() {
                        *value |= tasks::value_active(&active, r, name, i);
                    }
                } else if tasks::value_active(&active, r, name, 0) {
                    mask.fill(true);
                }
            }
            losses.push(f64::from(values(loss.clone())?[0]));
            forward_s += start.elapsed().as_secs_f64();
            let start = Instant::now();
            let grads = loss.backward();
            backward_s += start.elapsed().as_secs_f64();
            for (name, leaf) in &leaves {
                let g = if let Some(gradient) = leaf.grad(&grads) {
                    values(gradient)?
                } else {
                    ensure!(
                        !c.objectives.is_empty() && !tasks::expected(&active, r, name),
                        "disconnected parameter {name}"
                    );
                    vec![0.; params[name].values.len()]
                };
                ensure!(g.iter().all(|v| v.is_finite()), "nonfinite gradient {name}");
                let sum = sums.entry(name.clone()).or_insert_with(|| FlatTensor {
                    shape: params[name].shape.clone(),
                    values: vec![0.; g.len()],
                });
                for (a, b) in sum.values.iter_mut().zip(g) {
                    *a += b / c.accumulation as f32;
                }
            }
        }
        let start = Instant::now();
        let report = if c.freeze_inactive || c.trainable_columns.is_some() {
            let report =
                optimizer.step_masked(&mut params, &sums, &scheduler.definition, &ownership)?;
            scheduler.step = report.step;
            progress.samples_seen += c.accumulation as u64;
            progress.sample_in_epoch += c.accumulation as u64;
            report
        } else {
            resume::advance(
                optimizer.as_mut(),
                &mut scheduler,
                &mut params,
                &sums,
                &mut progress,
                c.accumulation as u64,
            )?
        };
        let optimizer_s = start.elapsed().as_secs_f64();
        let elapsed = step_start.elapsed().as_secs_f64();
        let mut row = serde_json::json!({"step":scheduler.step,"loss":losses.iter().sum::<f64>()/losses.len() as f64,"seconds":elapsed,"forward_seconds":forward_s,"backward_seconds":backward_s,"optimizer_seconds":optimizer_s,"loading_seconds":loading_s,"samples_per_second":c.accumulation as f64/elapsed,"update":report,"training_backend":std::any::type_name::<C>(),"optimizer_backend":"host_fp32_slots_f64_arithmetic"});
        if mixed {
            row["dataset_mixture"] = serde_json::to_value(&exposure)?;
        }
        consumed.extend(observations.clone());
        row["observations"] = serde_json::json!(observations);
        if scheduler.step.is_multiple_of(c.interval) || scheduler.step == stop {
            row["validation"] = score_all(c, &evaluation, &sources, &params, "validation")?;
            save(
                c,
                &runtime,
                &sources,
                &params,
                optimizer.as_ref(),
                &scheduler,
                &progress,
                &order,
                &consumed,
            )?;
        }
        eprintln!(
            "step {} loss {} {:.3}s",
            scheduler.step, row["loss"], elapsed
        );
        history.push(row);
        crate::data::atomic_json(
            &c.output
                .join(format!("history-through-{:06}.json", scheduler.step)),
            &serde_json::to_value(&history)?,
        )?;
    }
    let path = c
        .output
        .join(format!("state-step{:06}.json", scheduler.step));
    ensure!(digest == c.digest()?, "configuration changed");
    Ok(path)
}

/// Score every source separately. A mixed run never reports one blended number: the
/// mixture is a training control, and each source keeps its own evaluation identity.
fn score_all<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    sources: &[LoadedSource],
    params: &ParamMap,
    split: &str,
) -> Result<serde_json::Value> {
    if sources.len() == 1 {
        return tasks::score(c, r, &sources[0].manifest, params, split);
    }
    let mut per_source = serde_json::Map::new();
    for source in sources {
        // Each source is evaluated against its own cache and its own manifest hash,
        // so a record ID shared by two manifests cannot read the wrong features.
        per_source.insert(
            source.name.clone(),
            serde_json::json!({
                "manifest": source.path,
                "manifest_sha256": source.sha256,
                "result": tasks::score_bound(
                    c,
                    r,
                    &source.manifest,
                    params,
                    split,
                    Some(tasks::SourceBinding {
                        cache: &source.cache,
                        sha256: &source.sha256,
                    }),
                )?,
            }),
        );
    }
    Ok(serde_json::json!({
        "split": split,
        "sources": per_source,
        "scope": "independent per-source evaluation; no blended capability score",
    }))
}

#[allow(clippy::too_many_arguments)]
fn save<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    sources: &[LoadedSource],
    params: &ParamMap,
    optimizer: &dyn ParameterUpdate,
    scheduler: &SchedulerState,
    progress: &Progress,
    order: &Order,
    consumed: &[serde_json::Value],
) -> Result<()> {
    let step = scheduler.step;
    let weights = c.output.join(format!("weights-step{step:06}.safetensors"));
    resume::save_model_weights(params, &weights)?;
    let state = State {
        consumed: consumed.to_vec(),
        schema_version: if c.cq_learning.is_some() { 3 } else { 1 },
        cq_learning: c.cq_learning,
        origin_sha256: r.origin.clone(),
        archive_sha256: r.archive.clone(),
        manifest_sha256: if sources.len() == 1 {
            sources[0].sha256.clone()
        } else {
            // A mixed run binds every source; the single field carries the combined
            // identity so an old reader cannot mistake it for a one-manifest state.
            hash(&serde_json::to_vec(
                &sources
                    .iter()
                    .map(|s| serde_json::json!({"name": s.name, "sha256": s.sha256}))
                    .collect::<Vec<_>>(),
            )?)
        },
        source_sha256: env!("PARAMEND_SOURCE_SHA256").into(),
        config_sha256: c.digest()?,
        weights: fs::canonicalize(&weights)?,
        weights_sha256: crate::data::file_hash(&weights)?,
        selected_parameters: c.parameters.clone(),
        resume: TrainingCheckpoint::new(
            resume::model_tensor_sha256(params)?,
            optimizer.state(),
            scheduler.definition.clone(),
            *progress,
            order.state(),
            c.digest()?,
        )?,
    };
    crate::data::atomic_json(
        &c.output.join(format!("state-step{step:06}.json")),
        &serde_json::to_value(state)?,
    )?;
    Ok(())
}

fn verify_assets<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    s: &State,
    sources: &[LoadedSource],
) -> Result<()> {
    let manifest = if sources.len() == 1 {
        sources[0].sha256.clone()
    } else {
        hash(&serde_json::to_vec(
            &sources
                .iter()
                .map(|x| serde_json::json!({"name": x.name, "sha256": x.sha256}))
                .collect::<Vec<_>>(),
        )?)
    };
    ensure!(
        s.schema_version == if c.cq_learning.is_some() { 3 } else { 1 }
            && s.cq_learning == c.cq_learning
            && s.origin_sha256 == r.origin
            && s.archive_sha256 == r.archive
            && s.manifest_sha256 == manifest
            && s.config_sha256 == c.digest()?
            && s.selected_parameters == c.parameters
            && s.source_sha256.len() == 64
            && s.source_sha256.bytes().all(|c| c.is_ascii_hexdigit()),
        "resume identity differs"
    );
    ensure!(
        crate::data::file_hash(&s.weights)? == s.weights_sha256,
        "state weights differ"
    );
    s.resume.validate()?;
    if !c.objectives.is_empty() {
        ensure!(
            s.consumed.len() as u64 == s.resume.progress.samples_seen,
            "consumed sample count differs"
        );
        for (i, row) in s.consumed.iter().enumerate() {
            ensure!(
                row["ordinal"].as_u64() == Some(i as u64) && row["id"].as_str().is_some(),
                "invalid consumed sample receipt"
            );
        }
    }
    if sources.len() > 1 {
        verify_source_receipts(c, sources, &s.consumed, s.resume.progress.samples_seen)?;
    }
    Ok(())
}

fn cached_reader_crops(
    cache: &std::cell::RefCell<BTreeMap<String, std::rc::Rc<Vec<ReaderCrop>>>>,
    record: &Record,
) -> Result<std::rc::Rc<Vec<ReaderCrop>>> {
    // Record IDs are local to a manifest. Bind pixels, crop geometry and labels,
    // so two sources may reuse an ID without sharing a different crop or target.
    let key = hash(&serde_json::to_vec(record)?);
    if let Some(cached) = cache.borrow().get(&key) {
        return Ok(cached.clone());
    }
    let crops = std::rc::Rc::new(tasks::load_reader_crops(record)?);
    cache.borrow_mut().insert(key, crops.clone());
    Ok(crops)
}

fn validate_source_splits(sources: &[LoadedSource]) -> Result<()> {
    let mut rgb_splits = BTreeMap::new();
    for source in sources {
        for record in &source.manifest.records {
            if let Some(split) = rgb_splits.insert(&record.rgb_sha256, &record.split) {
                ensure!(
                    split == &record.split,
                    "RGB identity leaks across source splits"
                );
            }
        }
    }
    Ok(())
}

fn verify_source_receipts(
    c: &Config,
    sources: &[LoadedSource],
    receipts: &[serde_json::Value],
    samples_seen: u64,
) -> Result<()> {
    ensure!(
        receipts.len() as u64 == samples_seen,
        "source receipt count differs"
    );
    let quotas = c.exposure(
        c.steps
            .checked_mul(c.accumulation as u64)
            .ok_or_else(|| anyhow::anyhow!("mixture budget overflow"))?,
    )?;
    let mut counts = vec![0u64; sources.len()];
    for (ordinal, row) in receipts.iter().enumerate() {
        let (index, source) = sources
            .iter()
            .enumerate()
            .find(|(_, source)| row["source"].as_str() == Some(&source.name))
            .ok_or_else(|| anyhow::anyhow!("unknown consumed source"))?;
        ensure!(
            row["ordinal"].as_u64() == Some(ordinal as u64)
                && row["source_sha256"].as_str() == Some(&source.sha256)
                && source
                    .manifest
                    .records
                    .iter()
                    .any(|r| r.split == "train" && row["id"].as_str() == Some(&r.id)),
            "consumed source or record identity differs"
        );
        counts[index] += 1;
        ensure!(
            counts[index] <= quotas[index].draws,
            "consumed source exceeds mixture quota"
        );
    }
    Ok(())
}
fn verify_state<C: Backend>(
    c: &Config,
    r: &Runtime<C>,
    s: &State,
    sources: &[LoadedSource],
) -> Result<()> {
    verify_assets(c, r, s, sources)?;
    ensure!(
        s.source_sha256 == env!("PARAMEND_SOURCE_SHA256"),
        "resume source identity differs"
    );
    Ok(())
}

pub(super) fn annotated(task: Task, r: &Record) -> bool {
    match task {
        Task::Semantic => r.semantic_supervised(),
        Task::Mask => r.mask_supervised(),
        Task::Detection => r.detection_supervised(),
        Task::Text => r.text_supervised(),
        Task::Reader => r.reader_supervised(),
        Task::Count => r.count_supervised(),
        Task::TextValue => r.text_value_supervised(),
        Task::BoxReference => r.box_supervised(),
    }
}
/// Audit the maintained training-side semantic scoring against the deployed
/// `forms::fill` candidate scoring on one record. No optimizer and no corpus run.
pub fn semantic_contract(c: &Config, sample: &str, output: &Path) -> Result<()> {
    let m = Manifest::load(&c.single_manifest()?)?;
    let r = Runtime::<B>::new(c)?;
    let record = m
        .records
        .iter()
        .find(|x| x.id == sample)
        .ok_or_else(|| anyhow::anyhow!("unknown contract sample {sample}"))?;
    let params = r.initial()?;
    let leaves = r.leaves(&params, false)?;
    let identity = crate::resume::model_tensor_sha256(&params)?;
    let (meta, features) = tasks::evaluation_visual(c, &r, record, &leaves, &identity)?;
    let (decoder, memory) = tasks::semantic_model(&r, &meta, &features, &leaves)?;
    let report = tasks::contract_audit(c, &r, &m, &decoder, &memory)?;
    let mut out =
        serde_json::json!({"sample": record.id, "split": record.split, "answer": record.answer});
    if let (Some(dst), Some(src)) = (out.as_object_mut(), report.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    crate::data::atomic_json(output, &out)?;
    Ok(())
}

/// Developer preflight: load the config and manifest, execute every existing
/// identity and union check, and report the resolved ownership without training.
pub fn describe(c: &Config) -> Result<serde_json::Value> {
    let sources = c.load_sources()?;
    let r = Runtime::<B>::new(c)?;
    let initial = r.initial()?;
    let mut per_split: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut per_source: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for source in &sources {
        let mut splits: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        for record in &source.manifest.records {
            let row = per_split.entry(record.split.clone()).or_default();
            *row.entry("records".into()).or_insert(0) += 1;
            let local = splits.entry(record.split.clone()).or_default();
            *local.entry("records".into()).or_insert(0) += 1;
            for (name, present) in [
                ("mask", record.mask_supervised()),
                ("detection", record.detection_supervised()),
                ("text", record.text_supervised()),
                ("semantic", record.semantic_supervised()),
                ("reader", record.reader_supervised()),
                ("count", record.count_supervised()),
                ("text_value", record.text_value_supervised()),
                ("box", record.box_supervised()),
            ] {
                if present {
                    *row.entry(name.into()).or_insert(0) += 1;
                    *local.entry(name.into()).or_insert(0) += 1;
                }
            }
        }
        per_source.insert(
            source.name.clone(),
            serde_json::json!({
                "manifest": source.path,
                "manifest_sha256": source.sha256,
                "records": source.manifest.records.len(),
                "per_split": splits,
            }),
        );
    }
    let neck_names = crate::neck::parameter_shapes()
        .into_iter()
        .map(|(n, _)| n)
        .collect::<std::collections::BTreeSet<_>>();
    let mask_names = crate::mask::parameter_shapes()
        .into_iter()
        .map(|(n, _)| n)
        .collect::<std::collections::BTreeSet<_>>();
    let mut ownership: BTreeMap<String, usize> = BTreeMap::new();
    for s in &c.parameters {
        let group = if reader_tensor(&s.name) {
            "reader"
        } else if encoder_tensor(&s.name) {
            "encoder"
        } else if neck_names.contains(s.name.as_str()) {
            "neck"
        } else if mask_names.contains(&s.name) {
            "mask"
        } else if r.decoder.tensors.contains_key(&s.name)
            || crate::semantic::parameter_shapes()
                .iter()
                .any(|(n, _)| *n == s.name)
        {
            "semantic"
        } else {
            "other"
        };
        *ownership.entry(group.into()).or_insert(0) += 1;
    }
    Ok(serde_json::json!({
        "manifest": c.manifest,
        "sources": per_source,
        "exposure": c.exposure(c.steps * c.accumulation as u64)?,
        "records": per_split.values().map(|v| v["records"]).sum::<usize>(),
        "per_split": per_split,
        "objectives": c.objectives(),
        "task_sampling": c.task_sampling,
        "semantic_objective": c.semantic_objective,
        "parameters": c.parameters.len(),
        "selected_elements": initial.values().map(FlatTensor::numel).sum::<usize>(),
        "ownership": ownership,
        "steps": c.steps,
        "accumulation": c.accumulation,
        "optimizer_groups": c.optimizer_groups,
        "scope": "identity and union validation only; no image, cache or gradient access"
    }))
}
/// Evaluate a fixed checkpoint on one declared split, and optionally compose
/// full original-architecture safetensors for the existing inference loader.
pub fn evaluate(
    c: &Config,
    state: Option<&Path>,
    split: &str,
    output: &Path,
    composed: Option<&Path>,
) -> Result<()> {
    evaluate_weights(c, state, None, split, output, composed)
}
/// Evaluate declared capability metrics from any maintained weight identity:
/// a supervision state, an original-format composed checkpoint, or the origin.
/// A composed checkpoint is validated against every selected tensor identity
/// before scoring; it is never treated as a trained-state substitute.
pub fn evaluate_weights(
    c: &Config,
    state: Option<&Path>,
    trained: Option<&Path>,
    split: &str,
    output: &Path,
    composed: Option<&Path>,
) -> Result<()> {
    ensure!(
        ["train", "validation", "test"].contains(&split),
        "invalid evaluation split"
    );
    ensure!(
        state.is_none() || trained.is_none(),
        "evaluate one weight identity at a time"
    );
    let m = Manifest::load(&c.single_manifest()?)?;
    let r = Runtime::<B>::new(c)?;
    let params = if let Some(path) = trained {
        let full = resume::load_model_weights(path)?;
        ensure!(
            full.len() >= r.base.len(),
            "composed checkpoint is smaller than the original model"
        );
        let mut selected = ParamMap::new();
        for selection in &c.parameters {
            let (start, n, shape) = selection.extent(&r.base)?;
            let source = full
                .get(&selection.name)
                .ok_or_else(|| anyhow::anyhow!("composed checkpoint missing {}", selection.name))?;
            ensure!(
                source.shape == r.base[&selection.name].shape,
                "composed checkpoint shape differs for {}",
                selection.name
            );
            selected.insert(
                selection.id(),
                FlatTensor::new(shape, source.values[start..start + n].to_vec())?,
            );
        }
        let _ = r.leaves(&selected, false)?;
        selected
    } else if let Some(path) = state {
        let s: State = serde_json::from_slice(&fs::read(path)?)?;
        verify_state(c, &r, &s, &c.load_sources()?)?;
        let p = resume::load_model_weights(&s.weights)?;
        s.resume.verify_model(&p)?;
        p
    } else {
        r.initial()?
    };
    let mut result = score(c, &r, &m, &params, split)?;
    result["origin_sha256"] = serde_json::json!(r.origin);
    result["manifest_sha256"] = serde_json::json!(r.manifest);
    result["archive_sha256"] = serde_json::json!(r.archive);
    result["selected_weights_sha256"] = serde_json::json!(resume::model_tensor_sha256(&params)?);
    // A composed checkpoint identifies stored weights, not the forward policy.
    // In particular, --trained still passes through Runtime::leaves and can
    // quantize a continuous master when the config declares an exact CQ forward.
    result["evaluation_forward"] = serde_json::json!({
        "cq_learning": c.cq_learning,
        "cq_records": c.cq_records,
        "note": "the configured runtime forward is applied to the selected weights; a composed checkpoint does not disable codec emulation",
    });
    result["trained_checkpoint_sha256"] =
        serde_json::to_value(trained.map(crate::data::file_hash).transpose()?)?;
    result["evaluation_state_sha256"] =
        serde_json::to_value(state.map(crate::data::file_hash).transpose()?)?;
    result["parameters"] = serde_json::to_value(&c.parameters)?;
    result["parameter_bytes"] =
        serde_json::json!(params.values().map(|p| p.values.len() * 4).sum::<usize>());
    if let Some(path) = composed {
        let audit = write_composed(&r, &params, path)?;
        for key in [
            "frozen_tensors_exact",
            "frozen_elements_exact",
            "composed_sha256",
        ] {
            result[key] = audit[key].clone();
        }
    }
    if c.accepts(Task::Mask) && m.schema_version == 1 {
        super::tasks::export_masks(
            c,
            c.run_cache()?,
            &r.manifest,
            &r,
            &m,
            &params,
            split,
            &output.with_extension(""),
        )?;
    }
    crate::data::atomic_json(output, &result)?;
    Ok(())
}

fn write_composed<C: Backend>(
    r: &Runtime<C>,
    params: &ParamMap,
    path: &Path,
) -> Result<serde_json::Value> {
    // The deployed artifact keeps the original tensor inventory. An auxiliary
    // parameter reaching this path would mean the mechanism leaked into
    // composition, so it is refused by name rather than merely ignored.
    let leaked: Vec<&String> = params.keys().filter(|n| aux_tensor(n.as_str())).collect();
    ensure!(
        leaked.is_empty(),
        "composition received training-only auxiliary parameters: {leaked:?}"
    );
    let model = r.compose(params)?;
    ensure!(
        !model.keys().any(|n| aux_tensor(n.as_str())),
        "composed model contains training-only auxiliary parameters"
    );
    let mut frozen = 0;
    let mut frozen_elements = 0usize;
    for selection in &r.selections {
        let (start, n, _) = selection.extent(&r.base)?;
        let before = &r.base[&selection.name].values;
        let after = &model[&selection.name].values;
        ensure!(
            same_bits(&before[..start], &after[..start])
                && same_bits(&before[start + n..], &after[start + n..]),
            "frozen layer slice changed"
        );
        frozen_elements += before.len() - n;
    }
    for (name, p) in &r.base {
        if !r.selections.iter().any(|s| s.name == *name) {
            ensure!(
                p.shape == model[name].shape && same_bits(&p.values, &model[name].values),
                "frozen tensor changed"
            );
            frozen += 1;
            frozen_elements += p.values.len();
        }
    }

    resume::save_model_weights(&model, path)?;
    let mut receipt = serde_json::json!({"frozen_tensors_exact":frozen,"frozen_elements_exact":frozen_elements,"composed_sha256":crate::data::file_hash(path)?});
    if let Some(cq) = r.cq_receipt(params)? {
        receipt["cq_training"] = cq;
    }
    Ok(receipt)
}

/// Compose selected weights without running model evaluation.
///
/// Origin, archive, manifest, configuration, tensor selections, selected weights,
/// optimizer payload and frozen bits are checked using the same composition path
/// as [`evaluate`]. This operation copies tensors only. It accepts a different
/// training source version and records both source identities in `report`.
/// Exact training resume and state-based evaluation still require the matching
/// training source. No data images are decoded and no task metric is computed.
///
/// The JSON report records origin/archive/manifest/state/selected/composed hashes,
/// selected parameter identities, training/composition source hashes, and exact
/// frozen tensor/element counts. Existing model files are never overwritten.
pub fn compose(c: &Config, state: &Path, output: &Path, report: &Path) -> Result<()> {
    compose_with(c, Some(state), output, report, false)
}

/// Compose the runtime's *initial* selection instead of a trained state.
///
/// This is the zero-update export control. It answers a question a trained arm
/// cannot answer about itself: how much of the exported byte difference came
/// from the export path rather than from learning? With a scale-only selection
/// the initial values are the logarithms of the archive's own stored norms, so a
/// sound export reproduces the original decoded matrices, and any byte difference
/// it reports is the exporter's own re-encoding rather than a trained change.
///
/// # Errors
/// Rejects an existing output or report, or a selection the initial state cannot
/// produce.
pub fn compose_zero_update(c: &Config, output: &Path, report: &Path) -> Result<()> {
    compose_with(c, None, output, report, true)
}

fn compose_with(
    c: &Config,
    state: Option<&Path>,
    output: &Path,
    report: &Path,
    zero_update: bool,
) -> Result<()> {
    ensure!(
        !report.exists() && output != report,
        "composition report already exists or aliases output"
    );
    let r = Runtime::<B>::new(c)?;
    let (params, state_row) = match state {
        Some(path) => {
            let s: State = serde_json::from_slice(&fs::read(path)?)?;
            verify_assets(c, &r, &s, &c.load_sources()?)?;
            let trained = resume::load_model_weights(&s.weights)?;
            s.resume.verify_model(&trained)?;
            // Auxiliary supervision adds training-only tensors to a checkpoint.
            // Composition produces the deployed artifact, so those tensors are
            // dropped here and their absence is recorded rather than assumed.
            let dropped: Vec<String> = trained
                .keys()
                .filter(|n| aux_tensor(n.as_str()))
                .cloned()
                .collect();
            let mut params = trained;
            for name in &dropped {
                params.remove(name);
            }
            let row = serde_json::json!({
                "state": path.display().to_string(),
                "state_sha256": crate::data::file_hash(path)?,
                "selected_weights_file_sha256": s.weights_sha256,
                "training_source_sha256": s.source_sha256,
                "auxiliary_parameters_dropped": dropped,
                "deployed_inventory_note": "training-only auxiliary-supervision tensors are not composed; the artifact keeps the original tensor inventory",
            });
            (params, row)
        }
        None => {
            ensure!(zero_update, "a composition needs a state or zero_update");
            // The initial selection is what the graph reads before any update.
            let initial = r.initial()?;
            let map: ParamMap = initial.into_iter().collect();
            (
                map,
                serde_json::json!({
                    "state": serde_json::Value::Null,
                    "basis": "runtime initial selection; no update was applied",
                }),
            )
        }
    };
    let _ = r.leaves(&params, false)?;
    let mut result = write_composed(&r, &params, output)?;
    result["zero_update"] = serde_json::json!(zero_update);
    for (key, value) in state_row.as_object().into_iter().flatten() {
        result[key] = value.clone();
    }
    result["origin_sha256"] = serde_json::json!(r.origin);
    result["archive_sha256"] = serde_json::json!(r.archive);
    result["manifest_sha256"] = serde_json::json!(r.manifest);
    result["selected_tensor_sha256"] = serde_json::json!(resume::model_tensor_sha256(&params)?);
    result["selected_parameters"] = serde_json::to_value(&c.parameters)?;
    result["composition_source_sha256"] = serde_json::json!(env!("PARAMEND_SOURCE_SHA256"));
    ensure!(
        !report.exists(),
        "composition report aliases an existing file"
    );
    crate::data::atomic_json(report, &result)?;
    Ok(())
}

/// Evaluate paired visual-conditioning controls on the same annotated images.
///
/// Scores both candidate orders. Cross-label swapping first uses a same-family
/// opposite-label record, then the first sorted donor in the same split.
/// Zero/corrupted features and removed
/// regions are diagnostics, not quality benchmarks. Each image remains one
/// statistical unit. State identity is verified before any control is applied.
/// Only bounded semantics is scored, on the first four IDs per group.
pub fn controls(c: &Config, state: Option<&Path>, split: &str, output: &Path) -> Result<()> {
    ensure!(
        ["train", "validation", "test"].contains(&split),
        "invalid split"
    );
    ensure!(c.accepts(Task::Semantic), "semantic objective not declared");
    let mut m = Manifest::load(&c.single_manifest()?)?;
    // Bounded, prespecified diagnostic: first four IDs per group in this split.
    m.records.sort_by(|a, b| a.id.cmp(&b.id));
    let mut counts = BTreeMap::<String, usize>::new();
    m.records.retain(|record| {
        if record.split != split {
            return false;
        }
        let count = counts.entry(record.group.clone()).or_default();
        *count += 1;
        *count <= 4
    });
    let mut r = Runtime::<B>::new(c)?;
    let params = if let Some(path) = state {
        let s: State = serde_json::from_slice(&fs::read(path)?)?;
        verify_state(c, &r, &s, &c.load_sources()?)?;
        let p = resume::load_model_weights(&s.weights)?;
        s.resume.verify_model(&p)?;
        p
    } else {
        r.initial()?
    };
    let mut diagnostic = c.clone();
    diagnostic.task = Task::Semantic;
    diagnostic.objectives.clear();
    diagnostic.alternate_choice_order = true;
    let mut rows = Vec::new();
    let mut interventions = vec![
        Control::Original,
        Control::ZeroVisual,
        Control::NoRegions,
        Control::CorruptVisual,
        Control::SwapLabel,
    ];
    if c.supplied_semantic_region {
        interventions.extend([
            Control::ZeroCoarse,
            Control::ZeroRegionFeatures,
            Control::SwapRegionMemory,
            Control::SwapCoarseMemory,
            Control::ZeroCoarseMemory,
            Control::ZeroRegionMemory,
        ]);
    }
    for control in interventions {
        r.control = control;
        match score(&diagnostic, &r, &m, &params, split) {
            Ok(evaluation) => {
                rows.push(serde_json::json!({"control":control,"evaluation":evaluation}))
            }
            Err(error) => rows.push(serde_json::json!({
                "control": control,
                "unavailable": error.to_string(),
                "policy": "a control that requires identical supplied geometry across donors is                            reported unavailable, never silently replaced",
            })),
        }
    }
    // Publisher species synonyms preserve labels but change token length/phrasing.
    let mut wording = m.clone();
    if let crate::forms::FormField::Choice { choices, .. } = &mut wording.fields[0]
        && choices == &["cat", "dog"]
    {
        *choices = vec!["domestic cat".into(), "domestic dog".into()];
        for record in &mut wording.records {
            if let Some(answer) = &mut record.answer
                && (answer == "cat" || answer == "dog")
            {
                *answer = format!("domestic {answer}");
            }
        }
        r.control = Control::Original;
        rows.push(serde_json::json!({"control":"equivalent_wording","evaluation":score(&diagnostic, &r, &wording, &params, split)?}));
    }
    crate::data::atomic_json(
        output,
        &serde_json::json!({"origin_sha256":r.origin,"manifest_sha256":r.manifest,"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"selected_weights_sha256":resume::model_tensor_sha256(&params)?,"controls":rows,"scope":"paired same-image diagnostic; no ground-truth region references; no independent-prompt sample claim"}),
    )?;
    Ok(())
}

/// Central-difference convergence policy for diagnostic gradient checks.
///
/// A single `0.01 * max(|x|, 1)` step is a large perturbation for unit-scale
/// against an analytic 20.6769, a 5.4 percent discrepancy. Independent FP64
/// convergence locates the derivative at 20.67858. This policy samples
/// `h = 1e-3 * max(|x|, 1)` and `h/10`, removes the leading O(h^2) central
/// difference term by Richardson extrapolation, and requires the finer raw
/// estimate to improve (or both raw estimates to lie inside tolerance). The
/// tolerance is 0.1 percent absolute plus 0.5 percent relative. A negated
/// gradient must exceed that tolerance. This is a bounded diagnostic
/// derivative check, not a proof for every entry and not a training gate.
#[cfg(test)]
fn finite_difference_convergence(
    mut eval: impl FnMut(f32) -> Result<f32>,
    x: f32,
    analytic: f32,
) -> Result<serde_json::Value> {
    finite_difference_convergence_with_scale(&mut eval, x, analytic, None)
}

/// Estimate the smallest coordinate derivative this f32 evaluation can resolve.
///
/// A central difference divides a loss difference by `2h`, so the forward pass's own
/// f32 noise is amplified by `1/(2h)`. With loss magnitude `M` and `n` accumulated
/// f32 operations, the difference of two nearby losses carries roughly
/// `2*sqrt(n)*eps*M` absolute noise, giving a derivative noise floor near
/// `sqrt(n)*eps*M/h`. Reporting that next to the observed error separates "the
/// derivative is wrong" from "this loss cannot be differentiated to this precision
/// in f32".
fn precision_floor(loss_magnitude: f32, h: f32, operations: f32) -> f64 {
    const EPS: f64 = f32::EPSILON as f64;
    f64::from(operations.sqrt()) * EPS * f64::from(loss_magnitude.abs()) / f64::from(h)
}

fn finite_difference_convergence_with_scale(
    eval: &mut impl FnMut(f32) -> Result<f32>,
    x: f32,
    analytic: f32,
    loss_magnitude: Option<f32>,
) -> Result<serde_json::Value> {
    const COARSE: f32 = 1e-3;
    const RATIO: f32 = 10.;
    let base = COARSE * x.abs().max(1.);
    let fine = base / RATIO;
    let mut sample = |h: f32| -> Result<(f32, f32, f32)> {
        let plus = x + h;
        let minus = x - h;
        let step = plus - minus;
        ensure!(
            step != 0. && step.is_finite(),
            "finite-difference step collapsed in f32"
        );
        Ok(((eval(plus)? - eval(minus)?) / step, plus, minus))
    };
    let (coarse, coarse_plus, coarse_minus) = sample(base)?;
    let (fine_value, fine_plus, fine_minus) = sample(fine)?;
    let ratio_squared = f64::from(base / fine).powi(2);
    let numeric =
        (ratio_squared * f64::from(fine_value) - f64::from(coarse)) / (ratio_squared - 1.);
    let analytic = f64::from(analytic);
    let error = (numeric - analytic).abs();
    let tolerance = 0.001 + 0.005 * analytic.abs();
    let coarse_error = (f64::from(coarse) - analytic).abs();
    let fine_error = (f64::from(fine_value) - analytic).abs();
    let improved = fine_error <= coarse_error;
    let plateau = coarse_error <= tolerance && fine_error <= tolerance;
    let passed = error <= tolerance && (improved || plateau);
    let negated_gradient_rejected = (numeric + analytic).abs() > tolerance;
    // 4096 is a conservative bound on accumulated f32 operations in one forward.
    let floor = loss_magnitude.map(|m| precision_floor(m, base, 4096.));
    let within_floor = floor.is_some_and(|f| error <= f);
    Ok(serde_json::json!({
        "precision_floor": floor,
        "within_precision_floor": within_floor,
        "analytic": analytic,
        "epsilon_coarse": base,
        "epsilon_fine": fine,
        "coordinate_plus_coarse": coarse_plus,
        "coordinate_minus_coarse": coarse_minus,
        "coordinate_plus_fine": fine_plus,
        "coordinate_minus_fine": fine_minus,
        "numeric_coarse": coarse,
        "numeric_fine": fine_value,
        "numeric": numeric,
        "error": error,
        "tolerance": tolerance,
        "coarse_error": coarse_error,
        "fine_error": fine_error,
        "finer_estimate_improved": improved,
        "plateau_within_tolerance": plateau,
        "policy": "central differences at h=1e-3*max(|x|,1) and h/10; Richardson O(h^4) extrapolation; tolerance 0.001+0.005*|analytic|; finer raw estimate must improve or both raw estimates must lie inside tolerance",
        "passed": passed,
        "negated_gradient_rejected": negated_gradient_rejected
    }))
}

/// Export selected task-connected gradients on one annotated example.
///
/// The output JSON records loss, norms and exact identities. A separate
/// safetensors file holds complete gradients for independent derivative checks.
/// No optimizer runs and no weights change. Selecting `enc_norm/scale` executes
/// the original visual graph rather than detaching cached features.
pub fn gradients(c: &Config, sample: &str, output: &Path) -> Result<()> {
    gradients_at(c, sample, None, None, output)
}
/// Export the unit original-proposal retention derivative on one training input.
///
/// This diagnostic does not use the configured loss coefficient. It loads a
/// verified state or original selected values and writes JSON plus selected
/// gradient safetensors. It rejects validation/test samples, nonoriginal model
/// identities, unsupported selections and existing output files. Teacher outputs
/// are behavioural references, not independently correct labels.
pub fn proposal_retention_gradients(
    c: &Config,
    sample: &str,
    state: Option<&Path>,
    output: &Path,
) -> Result<()> {
    ensure!(
        !output.exists() && !output.with_extension("safetensors").exists(),
        "proposal retention diagnostic output exists"
    );
    let mut admitted = c.clone();
    admitted.proposal_retention_weight = 1.;
    let runtime = Runtime::<A>::new(&admitted)?;
    let manifest = Manifest::load(&c.single_manifest()?)?;
    let record = manifest
        .records
        .iter()
        .find(|r| r.id == sample)
        .ok_or_else(|| anyhow::anyhow!("unknown retention sample"))?;
    ensure!(
        record.split == "train",
        "proposal retention diagnostic requires training-only sample"
    );
    let params = if let Some(path) = state {
        let s: State = serde_json::from_slice(&fs::read(path)?)?;
        verify_state(c, &runtime, &s, &c.load_sources()?)?;
        let p = resume::load_model_weights(&s.weights)?;
        s.resume.verify_model(&p)?;
        p
    } else {
        runtime.initial()?
    };
    let leaves = runtime.leaves(&params, true)?;
    let (meta, features) =
        data::Cached::load(c.run_cache()?, record, &runtime.origin, &runtime.manifest)?;
    let (loss, denominator) =
        tasks::reference_proposal_loss(&runtime, record, &meta, &features, &leaves)?;
    let scalar = values(loss.clone())?[0];
    let gradients = loss.backward();
    let mut arrays = ParamMap::new();
    for (name, leaf) in leaves {
        let g = leaf
            .grad(&gradients)
            .ok_or_else(|| anyhow::anyhow!("retention derivative disconnected {name}"))?;
        let g = values(g)?;
        ensure!(
            g.iter().all(|x| x.is_finite()),
            "nonfinite retention derivative"
        );
        arrays.insert(
            name.clone(),
            FlatTensor::new(params[&name].shape.clone(), g)?,
        );
    }
    let path = output.with_extension("safetensors");
    resume::save_model_weights(&arrays, &path)?;
    crate::data::atomic_json(
        output,
        &serde_json::json!({
            "task":"proposal_retention","coefficient":1.,"sample":sample,"split":"train",
            "loss":scalar,"denominator":denominator,"origin_sha256":runtime.origin,
            "manifest_sha256":runtime.manifest,"source_sha256":env!("PARAMEND_SOURCE_SHA256"),
            "selected_tensor_sha256":resume::model_tensor_sha256(&params)?,
            "gradients_sha256":crate::data::file_hash(&path)?,
            "groups":arrays.iter().map(|(n,g)|serde_json::json!({"name":n,"norm":g.l2_norm(),"parameters":g.values.len()})).collect::<Vec<_>>()
        }),
    )?;
    Ok(())
}
/// Measure gradients at a verified specialist state, optionally for one task.
/// The task override affects only diagnostics, after full resume identity checks.
/// It uses unit task weight and the same selected parameter union. Other leaves
/// receive explicit zero derivatives only when they have no path from that task.
pub fn gradients_at(
    c: &Config,
    sample: &str,
    state: Option<&Path>,
    task: Option<Task>,
    output: &Path,
) -> Result<()> {
    gradients_with_limit(c, sample, state, task, None, output)
}
/// Separate the CTC and auxiliary gradients on one fixed training crop.
///
/// The principal comparison optimises `ctc + weight * auxiliary`, so the optimizer
/// only ever sees the sum and cannot say how much of the reader's gradient the
/// auxiliary term supplied. This diagnostic evaluates the two terms separately on
/// the same crop and reports, per reader tensor, each term's gradient norm, their
/// cosine, and the ratio of auxiliary to CTC magnitude. It also reruns the
/// auxiliary term with the visual stream blanked: when the stream is zeroed the
/// reader's contribution to the auxiliary loss must be exactly zero, because a
/// constant is not a function of the reader. A blank arm that still moves reader
/// parameters would mean the control is not a control.
///
/// This is a bounded diagnostic, not a gradient-conflict study and not
/// a quality measurement. It runs on one crop, refuses a sealed sample, and writes
/// only to a new file.
///
/// # Errors
/// Rejects a config without auxiliary supervision, an unknown or sealed sample, a
/// record with no feasible crop, an existing output, or a disconnected reader
/// tensor that the declared objectives claim should be connected.
pub fn aux_gradients(c: &Config, sample: &str, state: Option<&Path>, output: &Path) -> Result<()> {
    ensure!(
        !output.exists(),
        "auxiliary gradient diagnostic output exists"
    );
    ensure!(
        c.aux_supervision.is_some() && c.aux_weight.is_some(),
        "auxiliary gradient diagnostic requires a declared auxiliary objective"
    );
    let m = Manifest::load(&c.single_manifest()?)?;
    let r = Runtime::<A>::new(c)?;
    let record = m
        .records
        .iter()
        .find(|record| record.id == sample)
        .ok_or_else(|| anyhow::anyhow!("unknown sample"))?;
    ensure!(record.split != "test", "sealed diagnostic sample refused");
    let params = match state {
        Some(path) => {
            let s: State = serde_json::from_slice(&fs::read(path)?)?;
            verify_state(c, &r, &s, &c.load_sources()?)?;
            let p = resume::load_model_weights(&s.weights)?;
            s.resume.verify_model(&p)?;
            for (name, tensor) in aux_parameters(c)? {
                ensure!(
                    !p.contains_key(&name) || p[&name].shape == tensor.shape,
                    "auxiliary checkpoint tensor {name} differs"
                );
            }
            p
        }
        None => {
            let mut p = r.initial()?;
            for (name, tensor) in aux_parameters(c)? {
                p.insert(name, tensor);
            }
            p
        }
    };
    let crops = r.reader_crops(record)?;
    ensure!(!crops.is_empty(), "record {sample} has no feasible crop");
    let crop = &crops[0];
    // Each measurement builds its OWN leaf map, reader graph and auxiliary graph.
    // A Burn autodiff graph is consumed by `backward()`, so sharing one set of
    // leaves across three backward passes makes the later readings silently empty.
    // That failure is invisible in the numbers -- a missing gradient and a zero
    // gradient look alike -- so the three evaluations are kept independent by
    // construction rather than by care.
    let (ctc_vectors, ctc_loss_total) = probe_ctc_gradients(&r, &params, crop)?;
    let row = crate::aux_sequence::teacher_forcing_row(&crop.ids)?;
    let length = row.len();
    let mut conditions = serde_json::Map::new();
    let mut vectors: BTreeMap<&str, BTreeMap<String, Vec<f32>>> = BTreeMap::new();
    for (label, condition) in [
        ("original", crate::aux_sequence::VisualCondition::Original),
        ("blank", crate::aux_sequence::VisualCondition::Blank),
    ] {
        let (evaluated, detail, peak) =
            probe_auxiliary_gradients(&r, &params, crop, &row, length, condition)?;
        conditions.insert(
            label.to_owned(),
            serde_json::json!({
                "loss": detail.mean,
                "positions": detail.positions,
                "mean_visual_peak_attention": peak,
                "reader_gradients_l2": evaluated
                    .iter()
                    .map(|(name, values)| (name.clone(), l2(values)))
                    .collect::<BTreeMap<_, _>>(),
            }),
        );
        vectors.insert(label, evaluated);
    }

    // ---- compare -------------------------------------------------------------
    let mut comparison = Vec::new();
    for (name, ctc) in &ctc_vectors {
        let original = vectors.get("original").and_then(|map| map.get(name));
        let blank = vectors.get("blank").and_then(|map| map.get(name));
        comparison.push(serde_json::json!({
            "tensor": name,
            "ctc_gradient_l2": l2(ctc),
            "aux_gradient_l2_original": original.map(|v| l2(v)),
            "aux_gradient_l2_blank": blank.map(|v| l2(v)),
            "cosine_ctc_vs_aux_original": original.and_then(|b| cosine(ctc, b)),
            "aux_over_ctc_ratio": original.and_then(|b| {
                let (na, nb) = (l2(ctc), l2(b));
                (na > 0.0).then_some(nb / na)
            }),
        }));
    }
    let output_connected = comparison
        .iter()
        .find(|row| row["tensor"] == "reader/out/kernel")
        .and_then(|row| row["aux_gradient_l2_original"].as_f64())
        .unwrap_or(0.0);
    crate::data::atomic_json(
        output,
        &serde_json::json!({
            "schema_version": 1,
            "kind": "paramend-auxiliary-sequence-gradient-probe",
            "sample": sample,
            "crop": crop.id,
            "frames": crop.frames,
            "characters": crop.ids.len(),
            "declared_aux_weight": c.aux_weight,
            "ctc_loss": ctc_loss_total,
            "reader_channels": crate::reader::READER_CHANNELS,
            "reader_tokens": crate::reader::READER_TOKENS,
            "auxiliary_parameters": crate::aux_sequence::parameter_count(),
            "auxiliary_conditions": conditions,
            "comparison": comparison,
            "out_kernel_receives_auxiliary_gradient": output_connected > 0.0,
            "origin_sha256": r.origin,
            "manifest_sha256": r.manifest,
            "source_sha256": env!("PARAMEND_SOURCE_SHA256"),
            "selected_tensor_sha256": resume::model_tensor_sha256(&params)?,
            "scope": "one supplied crop; a bounded diagnostic of where each objective sends gradient, not an optimisation result, not a conflict study and not a quality claim",
        }),
    )?;
    Ok(())
}

/// The reader tensors this diagnostic reports, in declaration order.
const PROBE_READER_TENSORS: [&str; 6] = [
    "reader/w0",
    "reader/pw_2/kernel",
    "reader/up_3/kernel",
    "reader/down_3/kernel",
    "reader/final_norm/scale",
    "reader/out/kernel",
];

/// The CTC term's reader gradients, on a graph of their own.
fn probe_ctc_gradients(
    r: &Runtime<A>,
    params: &ParamMap,
    crop: &ReaderCrop,
) -> Result<(ProbeGradients, f64)> {
    let (reader, leaves) = tasks::reader_graph_for_probe(r, params)?;
    let input = Tensor::<A, 4>::from_data(
        TensorData::new(crop.input.clone(), [1, 3, 48, 320]),
        &Default::default(),
    );
    let (logits, _) = crate::reader::reader_frames_and_sequence(input, &reader, false)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let targets = crate::ctc::CtcTargets::from_rows(&[&crop.ids], &[crop.frames])?;
    let (loss, detail) = crate::ctc::ctc_loss_graph(
        logits,
        &targets,
        crate::ctc::CtcOptions::new().with_infeasibility(crate::ctc::Infeasibility::Reject),
    )?;
    let grads = loss.backward();
    Ok((probe_reader_gradients(&leaves, &grads), detail.total))
}

/// The auxiliary term's reader gradients, on a graph of their own.
fn probe_auxiliary_gradients(
    r: &Runtime<A>,
    params: &ParamMap,
    crop: &ReaderCrop,
    row: &[usize],
    length: usize,
    condition: crate::aux_sequence::VisualCondition,
) -> Result<(ProbeGradients, crate::aux_sequence::AuxLoss, Option<f32>)> {
    // A fresh map and graph for every call: one backward pass consumes a graph, so
    // reusing leaves across evaluations makes the later readings silently empty.
    let mut merged: ParamMap = params.clone();
    for (name, tensor) in aux_parameters_from(params)? {
        merged.entry(name).or_insert(tensor);
    }
    let (reader, leaves) = tasks::reader_graph_for_probe(r, &merged)?;
    let aux = tasks::aux_decoder_from_leaves(&leaves)?;
    let input = Tensor::<A, 4>::from_data(
        TensorData::new(crop.input.clone(), [1, 3, 48, 320]),
        &Default::default(),
    );
    let (_, sequence) = crate::reader::reader_frames_and_sequence(input, &reader, false)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let outcome = aux.forward(
        sequence,
        &[crop.frames],
        std::slice::from_ref(&row.to_vec()),
        &[length],
        condition,
    )?;
    let peak = values(outcome.visual_peak_mass)?.first().copied();
    let (loss, detail) =
        crate::aux_sequence::aux_sequence_loss_graph(outcome.logits, &[row.to_vec()], &[length])?;
    let grads = loss.backward();
    Ok((probe_reader_gradients(&leaves, &grads), detail, peak))
}

/// `[name] -> gradient vector` for the reader tensors one measurement reached.
type ProbeGradients = BTreeMap<String, Vec<f32>>;

/// `[name] -> gradient vector` for every reader tensor the graph reached.
///
/// Read from the leaves, because a leaf is the node the optimizer owns. A tensor
/// the graph did not reach is omitted rather than reported as zero.
fn probe_reader_gradients(
    leaves: &BTreeMap<String, Tensor<A, 1>>,
    grads: &<A as burn::tensor::backend::AutodiffBackend>::Gradients,
) -> ProbeGradients {
    PROBE_READER_TENSORS
        .iter()
        .filter_map(|name| {
            tasks::reader_leaf_gradient(leaves, name, grads).map(|v| ((*name).to_owned(), v))
        })
        .collect()
}

/// L2 norm of a gradient vector; `0` for an empty one.
fn l2(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

/// Cosine between two gradient vectors of the same length.
fn cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let (na, nb) = (l2(a), l2(b));
    (na > 0.0 && nb > 0.0).then_some(dot / (na * nb))
}

/// As [`gradients_at`], but a `fd_limit` caps the independent finite-difference
/// probe to the first N tensors in declaration order. `Some(0)` exports the
/// analytic gradients only. The cap is recorded in the receipt, and it never
/// changes an analytic derivative or a historical gate.
pub fn gradients_with_limit(
    c: &Config,
    sample: &str,
    state: Option<&Path>,
    task: Option<Task>,
    fd_limit: Option<usize>,
    output: &Path,
) -> Result<()> {
    match c.backend {
        TrainingBackend::Cpu => gradients_backend::<A>(c, sample, state, task, fd_limit, output),
        TrainingBackend::WgpuHeads | TrainingBackend::WgpuSemantic => {
            #[cfg(feature = "gpu-wgpu")]
            {
                initialize_gpu_heads()?;
                gradients_backend::<Autodiff<burn_wgpu::Wgpu<f32>>>(
                    c, sample, state, task, fd_limit, output,
                )
            }
            #[cfg(not(feature = "gpu-wgpu"))]
            {
                anyhow::bail!("WGPU diagnostics require gpu-wgpu; no CPU fallback")
            }
        }
    }
}
fn gradients_backend<C: burn::tensor::backend::AutodiffBackend>(
    c: &Config,
    sample: &str,
    state: Option<&Path>,
    task: Option<Task>,
    fd_limit: Option<usize>,
    output: &Path,
) -> Result<()> {
    let m = Manifest::load(&c.single_manifest()?)?;
    let r = Runtime::<C>::new(c)?;
    let record = m
        .records
        .iter()
        .find(|r| r.id == sample)
        .ok_or_else(|| anyhow::anyhow!("unknown sample"))?;
    ensure!(record.split != "test", "sealed diagnostic sample refused");
    ensure!(
        c.objectives()
            .iter()
            .any(|o| o.weight > 0. && annotated(o.task, record)),
        "task not annotated"
    );
    let params = if let Some(path) = state {
        let s: State = serde_json::from_slice(&fs::read(path)?)?;
        verify_state(c, &r, &s, &c.load_sources()?)?;
        let p = resume::load_model_weights(&s.weights)?;
        s.resume.verify_model(&p)?;
        p
    } else {
        r.initial()?
    };
    let mut diagnostic = c.clone();
    if let Some(task) = task {
        ensure!(
            c.accepts(task),
            "diagnostic task outside declared objectives"
        );
        diagnostic.objectives = c.objectives();
        for objective in &mut diagnostic.objectives {
            objective.weight = if objective.task == task { 1. } else { 0. };
        }
    }
    let c = &diagnostic;
    let leaves = r.leaves(&params, true)?;
    let (meta, features) = data::Cached::load(c.run_cache()?, record, &r.origin, &r.manifest)?;
    let start = Instant::now();
    let (loss, observations) = tasks::joint_loss(c, &r, &m, record, &meta, &features, &leaves)?;
    let scalar = values(loss.clone())?[0];
    let forward_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let grads = loss.backward();
    let backward_s = start.elapsed().as_secs_f64();
    let mut arrays = ParamMap::new();
    for (name, leaf) in leaves {
        let g = if let Some(g) = leaf.grad(&grads) {
            values(g)?
        } else {
            ensure!(
                !c.objectives.is_empty() && !tasks::expected(c, record, &name),
                "disconnected {name}"
            );
            vec![0.; params[&name].values.len()]
        };
        ensure!(g.iter().all(|v| v.is_finite()), "nonfinite {name}");
        arrays.insert(
            name.clone(),
            FlatTensor::new(params[&name].shape.clone(), g)?,
        );
    }
    let mut finite_differences = Vec::new();
    if c.accepts(Task::Detection)
        || c.accepts(Task::Text)
        || c.accepts(Task::Semantic)
        || c.accepts(Task::Count)
        || c.accepts(Task::TextValue)
        || c.accepts(Task::BoxReference)
        || c.mask_dice_weight > 0.
        || c.mask_teacher_weight > 0.
    {
        // A different derivative calculation: two-scale central differences of
        // CPU non-autodiff forward losses with Richardson extrapolation. Check
        // the strongest coordinate in each selected tensor. This is bounded
        // path verification, not every entry.
        let reference = Runtime::<B>::new(c)?;
        let probes = fd_limit.unwrap_or(usize::MAX);
        for (name, g) in arrays.iter().take(probes) {
            if name == LATE_KEY
                && matches!(
                    c.cq_learning,
                    Some(
                        CqLearning::ExactForward
                            | CqLearning::CompactExactForward
                            | CqLearning::ScaleOnly
                    )
                )
            {
                // The declared surrogate is not the derivative of discrete code
                // selection/FP16 rounding. Verify it independently instead.
                continue;
            }
            let (index, &analytic) = g
                .values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .ok_or_else(|| anyhow::anyhow!("empty selected tensor"))?;
            if analytic == 0. {
                continue;
            }
            let x = params[name].values[index];
            let mut eval = |value: f32| -> Result<f32> {
                let mut candidate = params.clone();
                candidate
                    .get_mut(name)
                    .ok_or_else(|| anyhow::anyhow!("missing selected parameter"))?
                    .values[index] = value;
                let leaves = reference.leaves(&candidate, false)?;
                let (loss, _) =
                    tasks::joint_loss(c, &reference, &m, record, &meta, &features, &leaves)?;
                Ok(values(loss)?[0])
            };
            let mut row =
                finite_difference_convergence_with_scale(&mut eval, x, analytic, Some(scalar))?;
            row["name"] = serde_json::json!(name);
            row["index"] = serde_json::json!(index);
            finite_differences.push(row);
        }
    }
    let path = output.with_extension("safetensors");
    resume::save_model_weights(&arrays, &path)?;
    crate::data::atomic_json(
        output,
        &serde_json::json!({"cq_training":r.cq_receipt(&params)?,"finite_differences":finite_differences,"task":c.task,"objectives":observations,"sample":sample,"loss":scalar,"forward_seconds":forward_s,"backward_seconds":backward_s,"origin_sha256":r.origin,"manifest_sha256":r.manifest,"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"gradients_sha256":crate::data::file_hash(&path)?,"groups":arrays.iter().map(|(n,g)|serde_json::json!({"name":n,"parameters":g.values.len(),"nonzero":g.values.iter().filter(|v|**v!=0.).count(),"norm":g.l2_norm()})).collect::<Vec<_>>() }),
    )?;
    Ok(())
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}
fn validate_component(params: &ParamMap, shapes: &[(String, Vec<usize>)]) -> Result<()> {
    for (name, shape) in shapes {
        let p = params
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing supervised component tensor {name}"))?;
        ensure!(
            &p.shape == shape && p.values.len() == shape.iter().product::<usize>(),
            "invalid supervised component shape {name}"
        );
        ensure!(
            p.values.iter().all(|v| v.is_finite()),
            "nonfinite supervised component {name}"
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config_fixture() -> Result<Config> {
        Ok(serde_json::from_value(serde_json::json!({
            "model":"model", "archive":"archive", "manifest":"manifest", "cache":"cache", "output":"out",
            "task":"semantic", "parameters":[{"name":"enc_norm/scale", "layer":null}],
            "optimizer_groups":[], "schedule":"Constant", "steps":8, "accumulation":2,
            "interval":4, "seed":19, "max_sequence":128, "label_smoothing":0., "alternate_choice_order":false
        }))?)
    }

    fn codec_finish(
        check_id: &str,
        fixture_ids: &[&str],
        fixture_sha256: std::collections::BTreeMap<String, String>,
        assertions: u64,
        comparisons: u64,
    ) -> Result<()> {
        let cases = crate::test_support::case_ids(&["declared_codec_control"]);
        crate::test_support::finish_check(&crate::test_support::CheckReceipt {
            check_id: check_id.to_owned(),
            fixture_ids: fixture_ids.iter().map(|id| (*id).to_owned()).collect(),
            fixture_sha256,
            comparator: "codec_exact".to_owned(),
            precision: "f32".to_owned(),
            tolerances: serde_json::json!({
                "codes": "exact",
                "scale_ratio": [0.70, 1.10],
                "analytic_derivative_absolute": 1e-4,
                "analytic_derivative_relative": 1e-4
            }),
            expected_case_ids: cases.clone(),
            observed_case_ids: cases,
            assertion_count: assertions,
            comparison_count: comparisons,
        })
    }

    #[test]
    fn finite_difference_convergence_rejects_large_step_truncation() -> Result<()> {
        // A rational loss near a pole reproduces the observed pattern: a 1 percent
        // step carries percent-scale truncation, while two smaller steps converge.
        let x = -1.9f32;
        let analytic = -1. / ((x + 2.) * (x + 2.));
        let old_epsilon = 0.01 * x.abs().max(1.);
        let old_numeric =
            (1. / (x + old_epsilon + 2.) - 1. / (x - old_epsilon + 2.)) / (2. * old_epsilon);
        let tolerance = 0.001 + 0.005 * f64::from(analytic.abs());
        assert!(
            f64::from((old_numeric - analytic).abs()) > tolerance,
            "large-step control must exceed tolerance"
        );
        let row = finite_difference_convergence(|value| Ok(1. / (value + 2.)), x, analytic)?;
        assert_eq!(row["passed"], true);
        assert_eq!(row["negated_gradient_rejected"], true);
        assert!(
            row["error"].as_f64().unwrap_or(f64::INFINITY)
                < row["coarse_error"].as_f64().unwrap_or(0.)
        );
        let wrong = finite_difference_convergence(|value| Ok(1. / (value + 2.)), x, -analytic)?;
        assert_eq!(wrong["passed"], false);
        Ok(())
    }

    #[test]
    fn semantic_gpu_policy_rejects_encoder_before_loading() -> Result<()> {
        let mut c = config_fixture()?;
        c.backend = TrainingBackend::WgpuSemantic;
        let error = Runtime::<A>::new(&c)
            .err()
            .ok_or_else(|| anyhow::anyhow!("encoder selection unexpectedly accepted"))?;
        assert!(error.to_string().contains("frozen encoder/neck"));
        c.backend = TrainingBackend::WgpuHeads;
        let error = Runtime::<A>::new(&c)
            .err()
            .ok_or_else(|| anyhow::anyhow!("semantic task unexpectedly accepted by head policy"))?;
        assert!(error.to_string().contains("restricted"));
        Ok(())
    }
    #[test]
    fn legacy_serialization_adds_no_joint_fields() -> Result<()> {
        let c = config_fixture()?;
        let json = serde_json::to_value(&c)?;
        assert!(json.get("objectives").is_none());
        assert!(json.get("sampling_cycle").is_none());
        assert!(json.get("mask_teacher_weight").is_none());
        assert!(json.get("mask_teacher_sha256").is_none());
        assert!(json.get("proposal_retention_weight").is_none());
        // The evidence-margin fields must not appear in a config that does not use
        // them, so a historical config's serialization stays byte-compatible and a
        // reader cannot mistake absence for a zero declaration.
        assert!(json.get("semantic_paired_weight").is_none());
        assert!(json.get("semantic_paired_margin").is_none());
        assert_eq!(c.semantic_paired_weight, 0.);
        assert_eq!(c.semantic_paired_margin, None);
        assert_eq!(c.objectives()[0].task, Task::Semantic);
        assert_eq!(c.objectives()[0].weight, 1.);
        let mut relocated = c.clone();
        relocated.output = "elsewhere".into();
        assert_eq!(c.digest()?, relocated.digest()?);
        Ok(())
    }
    /// The paired evidence margin is a declared training objective, so the
    /// executable admission contract must be able to SEE it. Without this, two
    /// arms that differ only in this term hash identical and the mechanism is
    /// defect, where an intervention had no factor to declare itself under.
    #[test]
    fn paired_evidence_margin_is_visible_to_comparison_admission() -> Result<()> {
        use crate::supervision::comparison;
        let plain = config_fixture()?;
        let mut paired = plain.clone();
        paired.semantic_paired_weight = 0.5;
        paired.semantic_paired_margin = Some(0.1);
        let digest = |c: &Config| comparison::training_objective_identity_for_test(c);
        assert_ne!(
            digest(&plain),
            digest(&paired),
            "a declared evidence margin must change the training-objective identity"
        );
        // The margin value alone is a different function from the margin weight
        // alone, so both are bound rather than only the product.
        let mut other_margin = paired.clone();
        other_margin.semantic_paired_margin = Some(0.2);
        assert_ne!(digest(&paired), digest(&other_margin));
        Ok(())
    }
    /// A positive weight with no margin, or a margin with no weight, is an
    /// ambiguous declaration and must be refused rather than silently ignored.
    #[test]
    fn paired_evidence_margin_requires_both_fields() -> Result<()> {
        let mut weight_only = config_fixture()?;
        weight_only.semantic_paired_weight = 0.5;
        assert!(
            Runtime::<A>::new(&weight_only)
                .err()
                .is_some_and(|e| e.to_string().contains("both a positive weight"))
        );
        let mut margin_only = config_fixture()?;
        margin_only.semantic_paired_margin = Some(0.1);
        assert!(
            Runtime::<A>::new(&margin_only)
                .err()
                .is_some_and(|e| e.to_string().contains("both a positive weight"))
        );
        // And it requires the semantic objective with supplied geometry.
        let mut wrong_task = config_fixture()?;
        wrong_task.task = Task::Reader;
        wrong_task.objectives.clear();
        wrong_task.semantic_paired_weight = 0.5;
        wrong_task.semantic_paired_margin = Some(0.1);
        assert!(
            Runtime::<A>::new(&wrong_task)
                .err()
                .is_some_and(|e| e.to_string().contains("supplied geometry"))
        );
        Ok(())
    }
    #[test]
    fn reader_cache_does_not_mix_manifest_local_record_ids() -> Result<()> {
        let scratch = crate::test_support::scratch_root("reader-cache")?;
        let dir = scratch.join("data");
        fs::create_dir_all(&dir)?;
        let image = dir.join("crop.png");
        image::RgbImage::new(64, 32).save(&image)?;
        let first: Record = serde_json::from_value(serde_json::json!({
            "id":"local_id", "group":"fixture", "split":"train", "image":image,
            "image_sha256":"", "rgb_sha256":"", "size":[64,32], "text_state":"complete",
            "texts":[{"id":"word", "bbox":[0.,0.,64.,32.], "text":"A"}]
        }))?;
        let mut second = first.clone();
        second.texts[0].text = Some("B".into());
        let cache = std::cell::RefCell::new(BTreeMap::new());
        let a = cached_reader_crops(&cache, &first)?;
        let b = cached_reader_crops(&cache, &second)?;
        assert_eq!(a[0].truth, "A");
        assert_eq!(b[0].truth, "B");
        assert_ne!(a[0].ids, b[0].ids);
        assert!(!std::rc::Rc::ptr_eq(&a, &b));
        assert!(std::rc::Rc::ptr_eq(
            &b,
            &cached_reader_crops(&cache, &second)?
        ));
        fs::remove_file(image)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
    #[test]
    fn source_quota_handles_large_weights_and_rejects_forged_receipts() -> Result<()> {
        let mut c = config_fixture()?;
        c.manifest = None;
        c.steps = 12;
        c.accumulation = 1;
        c.sources = vec![
            Source {
                name: "a".into(),
                manifest: "a.json".into(),
                cache: None,
                weight: f64::MAX,
            },
            Source {
                name: "b".into(),
                manifest: "b.json".into(),
                cache: None,
                weight: f64::MAX / 2.,
            },
        ];
        assert_eq!(
            c.exposure(12)?.iter().map(|e| e.draws).collect::<Vec<_>>(),
            [8, 4]
        );
        assert!(c.exposure(u64::MAX).is_err());
        let mut sources: Vec<LoadedSource> = ["a", "b"]
            .into_iter()
            .map(|name| {
                Ok(LoadedSource {
                    name: name.into(),
                    path: format!("{name}.json").into(),
                    sha256: name.repeat(64),
                    cache: "unused".into(),
                    manifest: Manifest {
                        schema_version: 2,
                        fields: vec![],
                        records: vec![serde_json::from_value(serde_json::json!({
                            "id":"record", "group":"parent", "split":"train", "image":"unused",
                            "image_sha256":"", "rgb_sha256":"same-rgb", "size":[1,1]
                        }))?],
                    },
                })
            })
            .collect::<Result<_>>()?;
        validate_source_splits(&sources)?;
        sources[1].manifest.records[0].split = "validation".into();
        assert!(validate_source_splits(&sources).is_err());
        sources[1].manifest.records[0].split = "train".into();
        let receipt = serde_json::json!({"source":"a", "source_sha256":"a".repeat(64), "id":"record", "ordinal":0});
        verify_source_receipts(&c, &sources, std::slice::from_ref(&receipt), 1)?;
        for (key, value) in [
            ("source", "unknown"),
            ("source_sha256", "wrong"),
            ("id", "unknown"),
        ] {
            let mut changed = receipt.clone();
            changed[key] = serde_json::json!(value);
            assert!(verify_source_receipts(&c, &sources, &[changed], 1).is_err());
        }
        let excess: Vec<_> = (0..9)
            .map(|ordinal| {
                let mut row = receipt.clone();
                row["ordinal"] = serde_json::json!(ordinal);
                row
            })
            .collect();
        assert!(verify_source_receipts(&c, &sources, &excess, 9).is_err());
        Ok(())
    }
    #[test]
    fn proposal_retention_rejects_unsupported_contracts_before_assets() -> Result<()> {
        let mut c = config_fixture()?;
        c.proposal_retention_weight = 1.;
        let fails = |config: &Config| -> Result<()> {
            let error = Runtime::<A>::new(config)
                .err()
                .ok_or_else(|| anyhow::anyhow!("invalid proposal retention accepted"))?;
            ensure!(
                error.to_string().contains("proposal retention"),
                "unexpected error: {error}"
            );
            Ok(())
        };
        fails(&c)?; // semantic/encoder path
        c.task = Task::Detection;
        c.parameters = vec![Selection {
            name: "dense/out/kernel".into(),
            layer: None,
        }];
        c.proposal_retention_weight = f32::NAN;
        fails(&c)?;
        c.proposal_retention_weight = -1.;
        fails(&c)?;
        c.proposal_retention_weight = 1.;
        c.freeze_inactive = true;
        fails(&c)?;
        c.freeze_inactive = false;
        c.trainable_columns = Some(vec![0]);
        fails(&c)?;
        c.trainable_columns = None;
        c.backend = TrainingBackend::WgpuHeads;
        fails(&c)?;
        Ok(())
    }
    #[test]
    fn mask_teacher_rejects_unbound_and_unfrozen_paths() -> Result<()> {
        let mut c = config_fixture()?;
        c.task = Task::Mask;
        c.mask_teacher_weight = 0.05;
        c.parameters = vec![Selection {
            name: "dense/coef/kernel".into(),
            layer: None,
        }];
        let error = Runtime::<A>::new(&c)
            .err()
            .ok_or_else(|| anyhow::anyhow!("unbound teacher accepted"))?;
        assert!(error.to_string().contains("bound SHA-256"));
        c.mask_teacher_sha256 = Some("f".repeat(64));
        c.parameters[0].name = "dense/proto/kernel".into();
        let error = Runtime::<A>::new(&c)
            .err()
            .ok_or_else(|| anyhow::anyhow!("prototype teacher selection accepted"))?;
        assert!(error.to_string().contains("frozen prototype"));
        c.mask_teacher_weight = 0.;
        let error = Runtime::<A>::new(&c)
            .err()
            .ok_or_else(|| anyhow::anyhow!("inactive teacher binding accepted"))?;
        assert!(error.to_string().contains("mask teacher"));
        c.mask_teacher_sha256 = None;
        c.mask_teacher_weight = f32::NAN;
        let error = Runtime::<A>::new(&c)
            .err()
            .ok_or_else(|| anyhow::anyhow!("nonfinite teacher weight accepted"))?;
        assert!(error.to_string().contains("invalid mask teacher weight"));
        Ok(())
    }
    #[test]
    fn sequential_boundaries_do_not_change_identity() -> Result<()> {
        let mut c = config_fixture()?;
        c.objectives = vec![
            Objective {
                task: Task::Mask,
                weight: 1.,
                start_step: 0,
                end_step: Some(4),
            },
            Objective {
                task: Task::Semantic,
                weight: 0.1,
                start_step: 4,
                end_step: None,
            },
        ];
        assert_eq!(
            c.at_step(3)
                .objectives
                .iter()
                .map(|o| o.weight)
                .collect::<Vec<_>>(),
            vec![1., 0.]
        );
        assert_eq!(
            c.at_step(4)
                .objectives
                .iter()
                .map(|o| o.weight)
                .collect::<Vec<_>>(),
            vec![0., 0.1]
        );
        assert_eq!(c.objectives[0].weight, 1.);
        assert!(c.accepts(Task::Mask) && c.accepts(Task::Semantic));
        Ok(())
    }
    #[test]
    fn model_components_fail_before_task_execution() -> Result<()> {
        let shapes = vec![("required".into(), vec![2, 2])];
        let mut p = ParamMap::new();
        assert!(validate_component(&p, &shapes).is_err());
        p.insert("required".into(), FlatTensor::new(vec![4], vec![0.; 4])?);
        assert!(validate_component(&p, &shapes).is_err());
        p.insert(
            "required".into(),
            FlatTensor::new(vec![2, 2], vec![0., 1., f32::NAN, 3.])?,
        );
        assert!(validate_component(&p, &shapes).is_err());
        p.insert(
            "required".into(),
            FlatTensor::new(vec![2, 2], vec![0., 1., 2., 3.])?,
        );
        validate_component(&p, &shapes)?;
        Ok(())
    }
    #[test]
    fn frozen_identity_preserves_signed_zero() {
        assert_eq!([0f32], [-0f32]);
        assert!(!same_bits(&[0f32], &[-0f32]));
        assert!(same_bits(&[0f32, -0f32], &[0f32, -0f32]));
    }

    /// Declared-record scale-only must hold the original codes and move only norms.
    ///
    /// This is the property the mechanism claims. It is checked against the real
    /// archive: encoding the initial scales reproduces the original payload's
    /// codes exactly, and the scale derivative is the real analytic one, not a
    /// straight-through edge.
    #[test]
    fn scale_surrogate_ops_keep_the_graph_edge() {
        use burn::tensor::TensorData;
        let leaf = Tensor::<A, 1>::from_data(
            TensorData::new(vec![0.5f32, -0.25, 1.0], [3]),
            &Default::default(),
        )
        .require_grad();
        // repeat_dim path
        let repeated = leaf
            .clone()
            .exp()
            .reshape([1, 3])
            .unsqueeze_dim::<3>(2)
            .repeat_dim(2, 4)
            .reshape([1, 12]);
        let sum = repeated.sum();
        let g = sum.backward();
        assert!(
            leaf.grad(&g).is_some(),
            "repeat_dim path dropped the graph edge"
        );
        // select path
        let index = Tensor::<A, 1, burn::tensor::Int>::from_data(
            TensorData::new(vec![0i64, 1, 2, 0], [4]),
            &Default::default(),
        );
        let selected = leaf.clone().exp().select(0, index);
        let g2 = selected.sum().backward();
        assert!(
            leaf.grad(&g2).is_some(),
            "select path dropped the graph edge"
        );
    }

    #[test]
    #[ignore = "external asset: codec_archive"]
    fn declared_scale_only_rejects_zero_norm_records() -> Result<()> {
        let archive_asset = crate::test_support::load_verified_bytes("canonical_archive")?;
        let bytes = archive_asset.bytes.clone();
        let archive = crate::compact::Archive::parse(&bytes)?;
        // The reader's twelve CQ records: five contain exactly-zero group norms.
        let zero: Vec<usize> = [
            777usize, 780, 783, 787, 788, 791, 792, 795, 796, 799, 800, 802,
        ]
        .into_iter()
        .filter(|record| {
            archive
                .inspect_cq(*record)
                .is_ok_and(|e| e.scales.contains(&0.))
        })
        .collect();
        assert_eq!(zero, vec![787, 791, 795, 799, 802]);
        codec_finish(
            "codec.declared_scale_only_rejects_zero_norm_records",
            &["canonical_archive"],
            std::collections::BTreeMap::from([(
                "canonical_archive".to_owned(),
                archive_asset.sha256,
            )]),
            3,
            2,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: codec_archive"]
    fn declared_scale_only_preserves_codes_and_has_the_analytic_derivative() -> Result<()> {
        let model_file = crate::test_support::load_verified_file("fp32_checkpoint")?;
        let archive_file = crate::test_support::load_verified_file("canonical_archive")?;
        let mut c = config_fixture()?;
        c.model = model_file.path.clone();
        c.archive = archive_file.path.clone();
        c.task = Task::Reader;
        c.parameters = vec![Selection {
            name: "reader/pw_0/kernel".into(),
            layer: None,
        }];
        c.cq_records = vec![CqRecord {
            name: "reader/pw_0/kernel".into(),
            record: 777,
            stored: [64, 32],
            transpose: true,
        }];
        c.cq_learning = Some(CqLearning::ScaleOnly);
        let scratch = crate::test_support::scratch_root("scale-only")?;
        let directory = scratch.join("data");
        fs::create_dir_all(&directory)?;
        let mut records = Vec::new();
        for (split, pixel) in [("train", 0u8), ("validation", 1u8)] {
            let image = directory.join(format!("{split}.png"));
            image::RgbImage::from_pixel(4, 4, image::Rgb([pixel; 3])).save(&image)?;
            records.push(serde_json::json!({
                "id":split, "group":split, "split":split, "image":image,
                "image_sha256":crate::data::file_hash(&image)?,
                "rgb_sha256":hash(image::RgbImage::from_pixel(4,4,image::Rgb([pixel;3])).as_raw()),
                "size":[4,4], "text_state":"complete",
                "annotation_scope":"scale-only control",
                "texts":[{"id":"word","bbox":[0.,0.,4.,4.],"text":"A"}]
            }));
        }
        let manifest = directory.join("manifest.json");
        fs::write(
            &manifest,
            serde_json::to_vec(&serde_json::json!({
                "schema_version":2,"fields":[],"records":records
            }))?,
        )?;
        c.manifest = Some(manifest);
        let runtime = Runtime::<A>::new(&c)?;
        let initial = runtime.initial()?;
        let leaf = &initial["reader/pw_0/kernel"];
        let effective = runtime.effective_initial()?;
        assert_eq!(effective["reader/pw_0/kernel"].shape, vec![32, 64]);
        assert_eq!(effective["reader/pw_0/kernel"].values.len(), 2048);
        let archive = crate::compact::Archive::parse(&runtime.cq_archive)?;
        let original = archive.inspect_cq(777)?;
        assert_eq!(leaf.values.len(), original.scales.len());
        // The initial leaf is the log of the stored norms, so exp(leaf) is the
        // stored norm exactly, up to the f32 level the encoder rounds to.
        for (log, stored) in leaf.values.iter().zip(&original.scales) {
            assert!((log.exp() - stored).abs() <= stored.abs() * 1e-5 + 1e-9);
        }
        // The forward moves only through the scales: the codes of the initial
        // state are the original codes, so a zero update is byte-stable.
        let recomputed = archive.scale_cq(
            777,
            &leaf.values.iter().map(|s| s.exp()).collect::<Vec<_>>(),
        )?;
        assert_eq!(recomputed.codes, original.codes, "codes moved");
        // The surrogate derivative must be the analytic one. With all-ones
        // incoming, d(sum)/d(leaf_g) is sum over that group of
        // exp(leaf_g) * unit_direction, which a finite difference confirms.
        let leaves = runtime.leaves(&initial, true)?;
        let actual = runtime.parameter("reader/pw_0/kernel", &leaves)?;
        let gradient = actual.sum().backward();
        let g = values(
            leaves["reader/pw_0/kernel"]
                .grad(&gradient)
                .ok_or_else(|| anyhow::anyhow!("missing scale gradient"))?,
        )?;
        // The surrogate derivative must be the real analytic one, not a
        // straight-through edge. The incoming derivative of `sum()` is one, so
        // `d(sum)/d(ln norm_g)` is the sum over that group's surviving columns of
        // `exp(ln norm_g) * unit_direction`. That expression is built here from the
        // archive's own padded unit decode and compared coordinate by coordinate.
        let unit = archive.unit_padded_cq(777)?;
        let padded_groups = 1usize;
        let mut expected = vec![0f64; original.scales.len()];
        for row in 0..64usize {
            for group in 0..padded_groups {
                let mut sum = 0f64;
                for column in 0..32usize {
                    sum += f64::from(unit[row * padded_groups * 128 + group * 128 + column]);
                }
                expected[row * padded_groups + group] =
                    leaf.values[row * padded_groups + group].exp() as f64 * sum;
            }
        }
        for index in [0usize, 1, 31, original.scales.len() - 1] {
            assert!(
                (f64::from(g[index]) - expected[index]).abs()
                    <= expected[index].abs() * 1e-4 + 1e-4,
                "coordinate {index}: analytic {} expected {}",
                g[index],
                expected[index]
            );
        }
        for name in ["train.png", "validation.png", "manifest.json"] {
            fs::remove_file(directory.join(name))?;
        }
        fs::remove_dir(directory)?;
        codec_finish(
            "codec.declared_scale_only_preserves_codes_and_has_the_analytic_derivative",
            &["fp32_checkpoint", "canonical_archive"],
            std::collections::BTreeMap::from([
                ("fp32_checkpoint".to_owned(), model_file.sha256),
                ("canonical_archive".to_owned(), archive_file.sha256),
            ]),
            12,
            10,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: codec_archive"]
    fn declared_scale_only_composes_to_the_decoded_matrix_without_moving_codes() -> Result<()> {
        // Composing a scale-only selection must write the matrix the archive will
        // hold — the original codes at the trained norms — and it must not require
        // the caller to know the representation. A pass-through of the raw
        // selection would write 64 log norms into a 64x32 record.
        let model_file = crate::test_support::load_verified_file("fp32_checkpoint")?;
        let archive_file = crate::test_support::load_verified_file("canonical_archive")?;
        let mut c = config_fixture()?;
        c.model = model_file.path.clone();
        c.archive = archive_file.path.clone();
        c.task = Task::Reader;
        c.parameters = vec![Selection {
            name: "reader/pw_0/kernel".into(),
            layer: None,
        }];
        c.cq_records = vec![CqRecord {
            name: "reader/pw_0/kernel".into(),
            record: 777,
            stored: [64, 32],
            transpose: true,
        }];
        c.cq_learning = Some(CqLearning::ScaleOnly);
        let scratch = crate::test_support::scratch_root("scale-compose")?;
        let directory = scratch.join("data");
        fs::create_dir_all(&directory)?;
        let mut records = Vec::new();
        for (split, pixel) in [("train", 0u8), ("validation", 1u8)] {
            let image = directory.join(format!("{split}.png"));
            image::RgbImage::from_pixel(4, 4, image::Rgb([pixel; 3])).save(&image)?;
            records.push(serde_json::json!({
                "id":split, "group":split, "split":split, "image":image,
                "image_sha256":crate::data::file_hash(&image)?,
                "rgb_sha256":hash(image::RgbImage::from_pixel(4,4,image::Rgb([pixel;3])).as_raw()),
                "size":[4,4], "text_state":"complete",
                "annotation_scope":"scale-only compose control",
                "texts":[{"id":"word","bbox":[0.,0.,4.,4.],"text":"A"}]
            }));
        }
        let manifest = directory.join("manifest.json");
        fs::write(
            &manifest,
            serde_json::to_vec(&serde_json::json!({
                "schema_version":2,"fields":[],"records":records
            }))?,
        )?;
        c.manifest = Some(manifest);
        let runtime = Runtime::<A>::new(&c)?;
        let initial = runtime.initial()?;
        let archive = crate::compact::Archive::parse(&runtime.cq_archive)?;
        let original = archive.inspect_cq(777)?;
        let record = CqRecord {
            name: "reader/pw_0/kernel".into(),
            record: 777,
            stored: [64, 32],
            transpose: true,
        };
        // `inspect_cq` returns stored order truncated to the declared columns, and
        // this record is stored transposed relative to the logical master, so the
        // comparison identity is the logical decode rather than the raw payload.
        let logical_original = to_logical(&record, &original.values)?;
        // A zero update composes back to the original decoded matrix, and the
        // composed buffer is a full 64x32 record rather than 64 log norms.
        let composed = runtime.compose(&initial)?;
        let values_out = &composed["reader/pw_0/kernel"].values;
        assert_eq!(
            values_out.len(),
            logical_original.len(),
            "compose wrote {} values into a {}-value record",
            values_out.len(),
            logical_original.len()
        );
        let worst = values_out
            .iter()
            .zip(&logical_original)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst <= 1e-5,
            "a zero-update scale-only compose moved the decoded matrix by {worst}"
        );
        // And a non-trivial update still keeps every code.
        let mut moved = initial.clone();
        for value in &mut moved
            .get_mut("reader/pw_0/kernel")
            .ok_or_else(|| anyhow::anyhow!("missing selection"))?
            .values
        {
            *value += 0.01;
        }
        let updated = runtime.compose(&moved)?;
        let recomputed = archive.scale_cq(
            777,
            &moved["reader/pw_0/kernel"]
                .values
                .iter()
                .map(|s| s.exp())
                .collect::<Vec<_>>(),
        )?;
        assert_eq!(
            recomputed.codes, original.codes,
            "scale-only compose moved codes"
        );
        let logical = to_logical(&record, &recomputed.values)?;
        let delta = updated["reader/pw_0/kernel"]
            .values
            .iter()
            .zip(&logical)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            delta <= 1e-5,
            "composed update differs from the decoded update by {delta}"
        );
        for name in ["train.png", "validation.png", "manifest.json"] {
            fs::remove_file(directory.join(name))?;
        }
        fs::remove_dir(directory)?;
        codec_finish(
            "codec.declared_scale_only_composes_to_the_decoded_matrix_without_moving_codes",
            &["fp32_checkpoint", "canonical_archive"],
            std::collections::BTreeMap::from([
                ("fp32_checkpoint".to_owned(), model_file.sha256),
                ("canonical_archive".to_owned(), archive_file.sha256),
            ]),
            14,
            12,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: codec_archive"]
    fn compact_exact_forward_uses_compact_initial_values() -> Result<()> {
        let model_file = crate::test_support::load_verified_file("fp32_checkpoint")?;
        let archive_file = crate::test_support::load_verified_file("canonical_archive")?;
        let mut c = config_fixture()?;
        c.model = model_file.path.clone();
        c.archive = archive_file.path.clone();
        let scratch = crate::test_support::scratch_root("cq-init")?;
        let directory = scratch.join("data");
        fs::create_dir_all(&directory)?;
        let mut records = Vec::new();
        for (split, pixel) in [("train", 0u8), ("validation", 1)] {
            let image = directory.join(format!("{split}.png"));
            let pixels = image::RgbImage::from_pixel(4, 4, image::Rgb([pixel; 3]));
            pixels.save(&image)?;
            records.push(serde_json::json!({
                "id":split, "group":split, "split":split, "image":image,
                "image_sha256":crate::data::file_hash(&image)?,
                "rgb_sha256":hash(pixels.as_raw()), "size":[4,4],
                "text_state":"complete", "annotation_scope":"initialization control",
                "texts":[{"id":"word", "bbox":[0.,0.,4.,4.], "text":"A"}]
            }));
        }
        let manifest = directory.join("manifest.json");
        fs::write(
            &manifest,
            serde_json::to_vec(&serde_json::json!({
                "schema_version":2, "fields":[], "records":records
            }))?,
        )?;
        c.manifest = Some(manifest);
        c.task = Task::Reader;
        c.parameters = vec![Selection {
            name: "reader/pw_0/kernel".into(),
            layer: None,
        }];
        c.cq_records = vec![CqRecord {
            name: "reader/pw_0/kernel".into(),
            record: 777,
            stored: [64, 32],
            transpose: true,
        }];
        c.cq_learning = Some(CqLearning::CompactInit);
        let mut runtime = Runtime::<A>::new(&c)?;
        let compact = runtime.initial()?;
        runtime.cq_learning = Some(CqLearning::CompactExactForward);
        let qat = runtime.initial()?;
        assert!(same_bits(
            &compact["reader/pw_0/kernel"].values,
            &qat["reader/pw_0/kernel"].values
        ));
        let leaves = runtime.leaves(&qat, true)?;
        let actual = runtime.parameter("reader/pw_0/kernel", &leaves)?;
        let expected = crate::compact::Archive::parse(&runtime.cq_archive)?.quantize_cq(
            777,
            &to_stored(&runtime.cq_records[0], &qat["reader/pw_0/kernel"].values)?,
        )?;
        assert!(same_bits(
            &values(actual.clone())?,
            &to_logical(&runtime.cq_records[0], &expected.values)?
        ));
        let gradients = actual.sum().backward();
        let gradient = leaves["reader/pw_0/kernel"]
            .grad(&gradients)
            .ok_or_else(|| anyhow::anyhow!("missing CQ surrogate gradient"))?;
        assert!(values(gradient)?.iter().all(|v| *v == 1.));
        runtime.cq_learning = Some(CqLearning::ExactForward);
        let legacy = runtime.initial()?;
        assert!(same_bits(
            &legacy["reader/pw_0/kernel"].values,
            &runtime.base["reader/pw_0/kernel"].values
        ));
        assert!(!same_bits(
            &legacy["reader/pw_0/kernel"].values,
            &qat["reader/pw_0/kernel"].values
        ));
        for name in ["train.png", "validation.png", "manifest.json"] {
            fs::remove_file(directory.join(name))?;
        }
        fs::remove_dir(directory)?;
        codec_finish(
            "codec.compact_exact_forward_uses_compact_initial_values",
            &["fp32_checkpoint", "canonical_archive"],
            std::collections::BTreeMap::from([
                ("fp32_checkpoint".to_owned(), model_file.sha256),
                ("canonical_archive".to_owned(), archive_file.sha256),
            ]),
            12,
            10,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "external asset: codec_archive"]
    fn declared_cq_records_round_trip_through_the_real_archive() -> Result<()> {
        // The stored/logical transpose is not symmetric in general, so a square
        // matrix would hide a wrong convention. `reader/up_0/kernel` is 384x768
        // logical and 768x384 stored.
        let record = CqRecord {
            name: "reader/up_0/kernel".into(),
            record: 787,
            stored: [768, 384],
            transpose: true,
        };
        assert_eq!(
            transpose(&[1., 2., 3., 4., 5., 6.], 2, 3),
            vec![1., 4., 2., 5., 3., 6.]
        );
        let logical: Vec<f32> = (0..384 * 768)
            .map(|i| (i % 97) as f32 * 0.01 - 0.5)
            .collect();
        let stored = to_stored(&record, &logical)?;
        assert_eq!(stored.len(), 384 * 768);
        assert_eq!(to_logical(&record, &stored)?, logical);
        // Distinct values must move under the transpose, or the round trip above
        // is vacuously true.
        assert_ne!(stored[..16], logical[..16]);

        // Against the real archive: the documented CQ property is that
        // requantizing the DECODED values is not byte-identical -- codes stay
        // stable but the implied group norm is smaller than the stored norm, so
        // scale-only iteration walks down. A test demanding byte identity here
        // would be asserting the wrong contract. The invariant that must hold is
        // code stability plus a strictly smaller-or-equal implied norm, and a
        // second requantization must be a fixed point of its own scale sequence.
        // The archive is third-party and not redistributable; it is loaded through the shared
        // verified pin. Missing or mismatched bytes are an error, never a skip.
        let archive_asset = crate::test_support::load_verified_bytes("canonical_archive")?;
        let bytes = archive_asset.bytes.clone();
        let archive = crate::compact::Archive::parse(&bytes)?;
        let shipped = archive.inspect_cq(787)?;
        let reencoded = archive.quantize_cq(787, &shipped.values)?;
        assert_eq!(
            reencoded.codes, shipped.codes,
            "codes must be stable on the decoded values"
        );
        // A zero stored group norm is a genuinely dead group: the decoder emits
        // zero there regardless of its code. A live group norm cannot grow by
        // more than the codebook's own discretisation slack: midpoint nearest-code
        // selection can pick a code vector slightly longer than the one that was
        // encoded, so a small upward move is possible. Measured on records 787 and
        // 802 the live ratio lies in [0.759, 1.047]; the bound below admits that
        // and rejects a formula error.
        let mut live_shrunk = 0usize;
        let mut live = 0usize;
        let mut zero = 0usize;
        for (new, old) in reencoded.scales.iter().zip(&shipped.scales) {
            assert!(
                *old >= 0. && *new >= 0.,
                "CQ group norms cannot be negative"
            );
            if *old == 0. {
                zero += 1;
                assert_eq!(*new, 0., "a dead group must stay dead");
            } else {
                live += 1;
                let ratio = new / old;
                assert!(
                    (0.70..=1.10).contains(&ratio),
                    "live group norm ratio {ratio} outside the measured codebook slack"
                );
                if *new < *old {
                    live_shrunk += 1;
                }
            }
        }
        assert!(
            zero > 0 && live > 0 && live_shrunk * 100 >= live * 95,
            "record 787 must exercise dead groups and an overwhelming majority of shrinking live groups"
        );
        codec_finish(
            "codec.declared_cq_records_round_trip_through_the_real_archive",
            &["canonical_archive"],
            std::collections::BTreeMap::from([(
                "canonical_archive".to_owned(),
                archive_asset.sha256,
            )]),
            10,
            8,
        )?;
        Ok(())
    }
}
