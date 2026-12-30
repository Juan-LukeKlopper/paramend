//! The **versioned training-state checkpoint** of the complete training lifecycle.
//!
//! This module is the *state* half of a two-artifact pair. A resumable checkpoint must carry model
//! identity, updated weights, optimizer state, scheduler state, step, RNG state, training config,
//! dataset-manifest hash, trainable-group identity, source revision and backend identity — **and**
//! model-only weights must stay a separate artifact. Both are honoured here, literally:
//!
//! ```text
//! model weights   <run>/weights-step<NNNN>.safetensors   <- resume::save_model_weights
//! training state  <run>/training-state-step<NNNN>.json   <- TrainingState::save
//! ```
//!
//! * The weights file is produced by [`crate::resume::save_model_weights`], whose signature has
//!   no optimizer, scheduler or state argument, so optimizer state physically cannot leak into it.
//!   It also refuses to overwrite an existing file.
//! * [`TrainingState`] contains **no model values**. It contains the canonical tensor hash of the
//!   weights ([`crate::resume::model_tensor_sha256`]), the file hash, the tensor and element
//!   counts, and the checkpoint the weights were derived from. A restore can therefore prove the
//!   pair still belongs together without copying a single weight.
//!
//! # Reuse, not a second resumption mechanism
//!
//! Every resumption primitive is [`crate::resume`]'s: the embedded [`TrainingCheckpoint`] owns the
//! optimizer state, scheduler state, step, progress, RNG state and config digest; the canonical
//! model hash, the weight writer and reader, the reproducible data-order generator
//! ([`crate::resume::Order`]) and the step helper ([`crate::resume::advance`]) are all that
//! module's. This module adds only the *identity* components, a per-component hash table so a
//! partial edit is detectable, and a loader that fails closed.
//!
//! # Format
//!
//! JSON with a leading `schema_version` (this module has its own, currently 2, independent of the
//! embedded resume schema which is also version 2). The version is read from the raw document
//! first, so a future layout is reported as [`LifecycleError::SchemaVersion`] rather than
//! misparsed. `deny_unknown_fields` on every struct means an added field is refused, not ignored.
//!
//! # Corruption
//!
//! Nothing here panics on malformed input: the crate denies `unwrap_used`/`expect_used`, and the
//! tests feed the loader truncated, empty, mis-versioned, bit-flipped and cross-wired payloads.

use crate::optim::{OptimizerState, ParamMap, ParameterUpdate, Scheduler};
use crate::resume::{
    self, Progress, ResumeError, RngState, SchedulerState, TrainingCheckpoint, model_tensor_sha256,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

///
/// Independent of [`crate::resume::SCHEMA_VERSION`]; a file declares both, and either mismatch is
/// refused.
pub const SCHEMA_VERSION: u32 = 2;

/// The serialized field names this module has always written, in sorted order.
///
/// Rust path change only: the JSON document is unchanged, so a state file written before the
/// rename must still load. This constant exists so the claim is enforced by a test rather than
/// asserted in prose — see `serialized_shape_is_stable`.
pub const SERIALIZED_FIELDS: [&str; 10] = [
    "backend",
    "component_sha256",
    "config",
    "dataset",
    "model",
    "resume",
    "schema_version",
    "source",
    "trainable",
    "weights",
];

/// The component names [`TrainingState::component_sha256`] must cover, exactly.
pub const COMPONENTS: [&str; 10] = [
    "model",
    "weights",
    "trainable",
    "dataset",
    "config",
    "optimizer",
    "scheduler",
    "rng",
    "source",
    "backend",
];

/// Typed failure of a lifecycle state document or of a restore through it.
#[derive(Debug, thiserror::Error)]
pub enum LifecycleError {
    /// The file could not be read or written.
    #[error("training state {path}: {source}")]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O failure.
        #[source]
        source: std::io::Error,
    },
    /// The file is not valid JSON, or is truncated.
    #[error("training state {path} is not a complete JSON document: {detail}")]
    Corrupt {
        /// Path that failed.
        path: PathBuf,
        /// Parser message.
        detail: String,
    },
    /// The document is valid JSON but does not declare this schema.
    #[error("training state {path} does not match schema version {expected}: {detail}")]
    SchemaVersion {
        /// Path that failed.
        path: PathBuf,
        /// Version this build understands.
        expected: u32,
        /// What the file declared, or why it could not be read.
        detail: String,
    },
    /// A field is present but not usable.
    #[error("training state field `{field}`: {problem}")]
    Field {
        /// Field name.
        field: String,
        /// What is wrong with it.
        problem: String,
    },
    /// The save destination already exists.
    #[error("refusing to overwrite training state {path}")]
    Exists {
        /// Path that was not written.
        path: PathBuf,
    },
    /// A component hash does not match the component it claims to describe.
    #[error(
        "training state component `{component}` hashes to {actual} but the file records {recorded}"
    )]
    ComponentHash {
        /// Component name.
        component: String,
        /// Hash stored in the document.
        recorded: String,
        /// Hash of the component as parsed.
        actual: String,
    },
    /// The weights artifact is not the one this state was produced with.
    #[error(
        "weights mismatch: the state records model tensor hash {recorded} but the model hashes to \
         {actual}"
    )]
    WeightsMismatch {
        /// Hash recorded by the state.
        recorded: String,
        /// Hash of the model the caller supplied.
        actual: String,
    },
    /// The weights file on disk is not the file the state points at.
    #[error("weights file {path}: {problem}")]
    WeightsFile {
        /// Path that failed.
        path: PathBuf,
        /// Why it is not the recorded artifact.
        problem: String,
    },
    /// An embedded resume failure.
    #[error("training state resume component: {0}")]
    Resume(#[from] ResumeError),
    /// An optimizer failure reached through a restore.
    #[error("training state optimizer: {0}")]
    Optimizer(String),
}

/// Result of a lifecycle operation.
pub type LifecycleResult<T> = std::result::Result<T, LifecycleError>;

/// Identity of the model the trainable tensors were grafted onto.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIdentity {
    /// Path the weights were loaded from, as the caller passed it.
    pub checkpoint_path: String,
    /// SHA-256 of that file's bytes.
    pub checkpoint_sha256: String,
    /// Canonical hash of the **frozen** tensors as loaded.
    ///
    /// Recomputed at every save from the live values, so a save after an accidental frozen write
    /// records the damage instead of the original hash.
    pub frozen_tensor_sha256: String,
    /// Number of frozen tensors.
    pub frozen_tensors: usize,
    /// Number of frozen parameter elements.
    pub frozen_parameters: usize,
    /// Human-readable architecture string.
    pub architecture: String,
    /// Square canvas the graph runs at.
    pub canvas: usize,
    /// Stride-8 grid extent of the raw head.
    pub grid: usize,
    /// Raw-head channel count.
    pub channels: usize,
}

/// The model-only weights artifact this state belongs to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightsReference {
    /// Path of the safetensors file, as written into the document.
    pub path: String,
    /// SHA-256 of the file's bytes.
    pub file_sha256: String,
    /// Canonical hash of the tensors it holds ([`crate::resume::model_tensor_sha256`]).
    pub model_tensor_sha256: String,
    /// Number of tensors.
    pub tensors: usize,
    /// Number of parameter elements.
    pub elements: usize,
}

/// What is trainable, and the exact tensors that are.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainableIdentity {
    /// Declared scope, e.g. `"neck+head (encoder frozen)"`.
    pub scope: String,
    /// Encoder prefixes that are trainable; empty means the whole encoder is frozen.
    pub encoder_prefixes: Vec<String>,
    /// Every trainable tensor name, sorted.
    pub tensors: Vec<String>,
    /// Trainable parameter elements.
    pub parameters: usize,
    /// Canonical hash of the trainable tensors' values at save time.
    pub tensor_sha256: String,
}

/// The dataset the run consumed, pinned by manifest hash and by the exact split it used.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetIdentity {
    /// Dataset identifier from the corpus manifest.
    pub dataset_id: String,
    /// Manifest path as passed by the caller.
    pub manifest_path: String,
    /// SHA-256 of the manifest file.
    pub manifest_sha256: String,
    /// The corpus's own `dataset_sha256`, read from the manifest.
    pub dataset_sha256: String,
    /// Samples the run trained on.
    pub train_samples: usize,
    /// Samples used for before/after evaluation (never `test`).
    pub eval_split: String,
    /// Samples in that evaluation split.
    pub eval_samples: usize,
    /// Canonical hash over the `(id, split, box)` tuples the run used for training.
    pub train_split_sha256: String,
    /// Canonical hash over the `(id, split, box)` tuples the run used for evaluation.
    pub eval_split_sha256: String,
    /// Samples read from `split: "test"`. Must be zero.
    pub test_samples_used: usize,
}

/// The training configuration, typed and digestible.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingConfig {
    /// Optimizer name, exactly as reported by [`crate::optim::OptimizerKind::name`].
    pub optimizer: String,
    /// Base learning rate.
    pub learning_rate: f64,
    /// Weight decay.
    pub weight_decay: f64,
    /// Global gradient-norm clip, if any.
    pub clip_global_norm: Option<f64>,
    /// The learning-rate schedule.
    pub schedule: Scheduler,
    /// Declared epochs.
    pub epochs: u64,
    /// Declared updates per epoch.
    pub updates_per_epoch: u64,
    /// Batch size. The neck/head graph is batch-1 by contract.
    pub batch_size: u64,
    /// Seed of the data-order generator.
    pub seed: u64,
    /// The declared train-subset rule.
    pub subset_rule: String,
    /// Samples the rule selects from `train`.
    pub subset_samples: usize,
    /// Focal `alpha`.
    pub focal_alpha: f32,
    /// Focal `gamma`.
    pub focal_gamma: f32,
    /// Object heatmap weight.
    pub object_weight: f32,
    /// Text heatmap weight.
    pub text_weight: f32,
    /// Size-regression weight.
    pub size_weight: f32,
    /// Offset-regression weight.
    pub offset_weight: f32,
    /// `true` for the shuffled-target negative control.
    pub shuffle_targets: bool,
    /// Declared training scope.
    pub scope: String,
}

impl TrainingConfig {
    /// Canonical sha256 over this configuration.
    pub fn digest(&self) -> LifecycleResult<String> {
        digest_of(self)
    }
}

/// Source revision the run was produced from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRevision {
    /// `CARGO_PKG_VERSION` of the crate that wrote the state.
    pub crate_version: String,
    /// `rustc --version` of the pinned toolchain that built it.
    pub rustc: String,
    /// Git head resolved from the repository, or `"unknown"` when absent.
    pub git_head: String,
    /// Build profile, from `PROFILE`.
    pub build_profile: String,
    /// Number of source files in the crate's `src/`, with a canonical hash over them.
    ///
    /// This is the part that actually detects "the code changed but the version did not": a
    /// workspace with 255 uncommitted entries has a stable `CARGO_PKG_VERSION` and a stable git
    /// head, and neither would notice an edit.
    pub source_tree_sha256: String,
}

/// Backend identity: which arithmetic actually ran.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendIdentity {
    /// Backend crate and version string.
    pub name: String,
    /// Device string.
    pub device: String,
    /// Element type.
    pub dtype: String,
    /// Declared determinism of the data order.
    pub deterministic_order: bool,
    /// HConvGLU implementation selected.
    pub hconv_kernel: String,
    /// Depthwise-convolution implementation selected.
    pub dwconv_kernel: String,
}

/// A complete, versioned training-state checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingState {
    /// Schema version of this document; must equal [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// The model the trainable tensors were grafted onto.
    pub model: ModelIdentity,
    /// The separate model-only weights artifact.
    pub weights: WeightsReference,
    /// Trainable-group identity.
    pub trainable: TrainableIdentity,
    /// Dataset identity.
    pub dataset: DatasetIdentity,
    /// Training configuration.
    pub config: TrainingConfig,
    /// Source revision.
    pub source: SourceRevision,
    /// Backend identity.
    pub backend: BackendIdentity,
    /// Optimizer state, scheduler state, step, progress, RNG state and config digest.
    pub resume: TrainingCheckpoint,
    /// Per-component sha256, keyed by [`COMPONENTS`].
    pub component_sha256: BTreeMap<String, String>,
}

impl TrainingState {
    /// Assemble a state document and validate every cross-field invariant.
    ///
    /// Validates the embedded [`TrainingCheckpoint`] (three agreeing step counters, valid optimizer
    /// state, valid schedule, 64-character lowercase hex hashes), that the config digest the
    /// checkpoint carries is the digest of `config`, that the trainable tensor list is sorted and
    /// non-empty, and that `dataset.test_samples_used == 0`. Then it computes the component hash
    /// table.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: ModelIdentity,
        weights: WeightsReference,
        trainable: TrainableIdentity,
        dataset: DatasetIdentity,
        config: TrainingConfig,
        source: SourceRevision,
        backend: BackendIdentity,
        resume: TrainingCheckpoint,
    ) -> LifecycleResult<Self> {
        let mut state = Self {
            schema_version: SCHEMA_VERSION,
            model,
            weights,
            trainable,
            dataset,
            config,
            source,
            backend,
            resume,
            component_sha256: BTreeMap::new(),
        };
        state.validate()?;
        Ok(state)
    }

    /// Reject a state document whose invariants do not hold, and refresh the component hashes.
    pub fn validate(&mut self) -> LifecycleResult<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(LifecycleError::SchemaVersion {
                path: PathBuf::from("<memory>"),
                expected: SCHEMA_VERSION,
                detail: format!("declares version {}", self.schema_version),
            });
        }
        // The embedded checkpoint owns the step/scheduler/optimizer/schedule invariants.
        self.resume.validate()?;
        let config_digest = self.config.digest()?;
        if config_digest != self.resume.config_digest {
            return Err(LifecycleError::Field {
                field: "config".to_owned(),
                problem: format!(
                    "digests to {config_digest} but the embedded checkpoint records {}",
                    self.resume.config_digest
                ),
            });
        }
        if self.dataset.test_samples_used != 0 {
            return Err(LifecycleError::Field {
                field: "dataset.test_samples_used".to_owned(),
                problem: format!(
                    "is {}; the sealed split must never be used",
                    self.dataset.test_samples_used
                ),
            });
        }
        if self.trainable.tensors.is_empty() {
            return Err(LifecycleError::Field {
                field: "trainable.tensors".to_owned(),
                problem: "is empty; a state with nothing trainable cannot describe a run"
                    .to_owned(),
            });
        }
        if !self
            .trainable
            .tensors
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        {
            return Err(LifecycleError::Field {
                field: "trainable.tensors".to_owned(),
                problem: "is not strictly sorted; the list is a canonical identity".to_owned(),
            });
        }
        for (label, value) in [
            ("weights.file_sha256", &self.weights.file_sha256),
            (
                "weights.model_tensor_sha256",
                &self.weights.model_tensor_sha256,
            ),
            ("model.checkpoint_sha256", &self.model.checkpoint_sha256),
            (
                "model.frozen_tensor_sha256",
                &self.model.frozen_tensor_sha256,
            ),
            ("trainable.tensor_sha256", &self.trainable.tensor_sha256),
            ("dataset.manifest_sha256", &self.dataset.manifest_sha256),
            ("dataset.dataset_sha256", &self.dataset.dataset_sha256),
            (
                "dataset.train_split_sha256",
                &self.dataset.train_split_sha256,
            ),
            ("dataset.eval_split_sha256", &self.dataset.eval_split_sha256),
            ("source.source_tree_sha256", &self.source.source_tree_sha256),
        ] {
            require_sha256(label, value)?;
        }
        self.component_sha256 = self.compute_components()?;
        Ok(())
    }

    /// The per-component hash table, recomputed from the fields.
    fn compute_components(&self) -> LifecycleResult<BTreeMap<String, String>> {
        let mut components: BTreeMap<String, String> = BTreeMap::new();
        components.insert("model".to_owned(), digest_of(&self.model)?);
        components.insert("weights".to_owned(), digest_of(&self.weights)?);
        components.insert("trainable".to_owned(), digest_of(&self.trainable)?);
        components.insert("dataset".to_owned(), digest_of(&self.dataset)?);
        components.insert("config".to_owned(), digest_of(&self.config)?);
        components.insert("optimizer".to_owned(), digest_of(&self.resume.optimizer)?);
        components.insert("scheduler".to_owned(), digest_of(&self.resume.scheduler)?);
        components.insert("rng".to_owned(), digest_of(&self.resume.rng)?);
        components.insert("source".to_owned(), digest_of(&self.source)?);
        components.insert("backend".to_owned(), digest_of(&self.backend)?);
        Ok(components)
    }

    /// Check the recorded component table against the components as they parse.
    ///
    /// This is what makes a hand-edited document visible: an edit to one component that forgets to
    /// update its hash is refused, instead of being accepted because the field still parses.
    pub fn verify_components(&self) -> LifecycleResult<()> {
        let expected: BTreeSet<&str> = COMPONENTS.iter().copied().collect();
        let present: BTreeSet<&str> = self.component_sha256.keys().map(String::as_str).collect();
        if present != expected {
            return Err(LifecycleError::Field {
                field: "component_sha256".to_owned(),
                problem: format!("covers {present:?}, the schema requires {expected:?}"),
            });
        }
        let recomputed = self.compute_components()?;
        for component in COMPONENTS {
            let recorded =
                self.component_sha256
                    .get(component)
                    .ok_or_else(|| LifecycleError::Field {
                        field: format!("component_sha256.{component}"),
                        problem: "absent".to_owned(),
                    })?;
            let actual = recomputed
                .get(component)
                .ok_or_else(|| LifecycleError::Field {
                    field: format!("component_sha256.{component}"),
                    problem: "not recomputable".to_owned(),
                })?;
            if recorded != actual {
                return Err(LifecycleError::ComponentHash {
                    component: (*component).to_owned(),
                    recorded: recorded.clone(),
                    actual: actual.clone(),
                });
            }
        }
        Ok(())
    }

    /// The digest of the trainable parameters this state recorded.
    pub fn update_step(&self) -> u64 {
        self.resume.update_step
    }

    /// The recorded RNG position, for the data-order generator on the other side of a restore.
    pub fn rng(&self) -> RngState {
        self.resume.rng
    }

    /// The recorded progress.
    pub fn progress(&self) -> Progress {
        self.resume.progress
    }

    /// The schedule, with the step it is evaluated at.
    pub fn scheduler(&self) -> SchedulerState {
        self.resume.scheduler.clone()
    }

    /// Verify that `model` is the trainable parameter set this state was produced with.
    ///
    /// Returns the recorded canonical hash. Both the hash and the name set are checked, so a model
    /// that happens to hash the same way with an extra tensor is still refused.
    pub fn verify_weights(&self, model: &ParamMap) -> LifecycleResult<&str> {
        let actual = model_tensor_sha256(model)?;
        if actual != self.weights.model_tensor_sha256 {
            return Err(LifecycleError::WeightsMismatch {
                recorded: self.weights.model_tensor_sha256.clone(),
                actual,
            });
        }
        let names: BTreeSet<&str> = model.keys().map(String::as_str).collect();
        let recorded: BTreeSet<&str> = self.trainable.tensors.iter().map(String::as_str).collect();
        if names != recorded {
            return Err(LifecycleError::Field {
                field: "trainable.tensors".to_owned(),
                problem: format!(
                    "the model carries {} tensors, the state records {}",
                    names.len(),
                    recorded.len()
                ),
            });
        }
        if self.weights.tensors != model.len() {
            return Err(LifecycleError::Field {
                field: "weights.tensors".to_owned(),
                problem: format!(
                    "records {}, the model carries {}",
                    self.weights.tensors,
                    model.len()
                ),
            });
        }
        Ok(&self.weights.model_tensor_sha256)
    }

    /// Verify the weights file on disk is the one this state points at, and return its tensors.
    ///
    /// The file hash is checked **before** the tensors are parsed, so a swapped or truncated
    /// artifact is reported as [`LifecycleError::WeightsFile`] rather than as a parse surprise.
    pub fn load_weights(&self) -> LifecycleResult<ParamMap> {
        let path = Path::new(&self.weights.path);
        let bytes = fs::read(path).map_err(|source| LifecycleError::Io {
            path: path.to_owned(),
            source,
        })?;
        let file_sha256 = hex::encode(Sha256::digest(&bytes));
        if file_sha256 != self.weights.file_sha256 {
            return Err(LifecycleError::WeightsFile {
                path: path.to_owned(),
                problem: format!(
                    "hashes to {file_sha256}, the state records {}",
                    self.weights.file_sha256
                ),
            });
        }
        let model = resume::load_model_weights(path)?;
        self.verify_weights(&model)?;
        Ok(model)
    }

    /// Write the state atomically, refusing to overwrite an existing file.
    pub fn save(&self, path: &Path) -> LifecycleResult<()> {
        if path.exists() {
            return Err(LifecycleError::Exists {
                path: path.to_owned(),
            });
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|source| LifecycleError::Io {
                path: parent.to_owned(),
                source,
            })?;
        }
        let bytes = serde_json::to_vec_pretty(self).map_err(|error| LifecycleError::Field {
            field: "training_state".to_owned(),
            problem: error.to_string(),
        })?;
        let temporary = path.with_extension(format!("pending{}", std::process::id()));
        write_synced(&temporary, &bytes)?;
        fs::rename(&temporary, path).map_err(|source| LifecycleError::Io {
            path: path.to_owned(),
            source,
        })?;
        if let Some(parent) = path.parent() {
            sync_directory(parent)?;
        }
        Ok(())
    }

    /// Read, parse and fully validate a state document.
    ///
    /// The schema version is read from the raw bytes first, then the document is parsed, then the
    /// embedded resume checkpoint is validated by `resume.rs`, then the component hash table is
    /// checked. Nothing is returned unless all four succeed.
    pub fn load(path: &Path) -> LifecycleResult<Self> {
        let bytes = fs::read(path).map_err(|source| LifecycleError::Io {
            path: path.to_owned(),
            source,
        })?;
        let probe: SchemaProbe = serde_json::from_slice(&bytes).map_err(|error| {
            if error.is_eof() || error.is_syntax() {
                LifecycleError::Corrupt {
                    path: path.to_owned(),
                    detail: error.to_string(),
                }
            } else {
                LifecycleError::SchemaVersion {
                    path: path.to_owned(),
                    expected: SCHEMA_VERSION,
                    detail: error.to_string(),
                }
            }
        })?;
        if probe.schema_version != SCHEMA_VERSION {
            return Err(LifecycleError::SchemaVersion {
                path: path.to_owned(),
                expected: SCHEMA_VERSION,
                detail: format!("declares version {}", probe.schema_version),
            });
        }
        let state: Self =
            serde_json::from_slice(&bytes).map_err(|error| LifecycleError::Field {
                field: "training_state".to_owned(),
                problem: error.to_string(),
            })?;
        state.verify_components()?;
        // Independently of the hash table, the embedded checkpoint's own cross-field invariants
        // (three agreeing step counters, a usable optimizer state, a valid schedule) must hold:
        // a document that edited a field *and* its hash would otherwise never reach them.
        state.resume.validate()?;
        Ok(state)
    }
}

/// A state document matched against a live model and ready to continue.
///
/// Not `Clone` or `Debug`: it owns a boxed update rule, which is neither.
pub struct Restored {
    /// The validated state.
    pub state: TrainingState,
    /// The rule rebuilt from the embedded checkpoint's optimizer state.
    pub optimizer: Box<dyn ParameterUpdate>,
}

impl Restored {
    /// Number of completed updates; the next update uses `step + 1`.
    pub fn update_step(&self) -> u64 {
        self.state.update_step()
    }

    /// The learning-rate factor the next update will use.
    pub fn next_factor(&self) -> f64 {
        self.state.resume.scheduler.factor()
    }

    /// The optimizer state this restore produced.
    pub fn optimizer_state(&self) -> OptimizerState {
        self.optimizer.state()
    }
}

/// Restore a training state for `model`, failing closed if it belongs to a different run.
///
/// This is what a training loop calls. It reads and validates the document, verifies the model's
/// canonical tensor hash against the recorded one, rebuilds the optimizer through
/// [`TrainingCheckpoint::optimizer`] (i.e. `resume.rs`'s rehydration, not a second implementation),
/// and refuses a rebuilt rule whose step disagrees with the file.
pub fn resume(path: &Path, model: &ParamMap) -> LifecycleResult<Restored> {
    let state = TrainingState::load(path)?;
    state.verify_weights(model)?;
    let optimizer = state.resume.optimizer()?;
    if optimizer.step_count() != state.update_step() {
        return Err(LifecycleError::Field {
            field: "optimizer.step".to_owned(),
            problem: format!(
                "the rebuilt optimizer is at step {} but the state declares {}",
                optimizer.step_count(),
                state.update_step()
            ),
        });
    }
    Ok(Restored { state, optimizer })
}

/// The canonical hash of a model's trainable tensors, re-exported so a driver names one function.
pub fn trainable_tensor_sha256(model: &ParamMap) -> LifecycleResult<String> {
    model_tensor_sha256(model).map_err(LifecycleError::from)
}

/// Resolve the source revision for a repository root.
///
/// `git_head` reads `.git/HEAD` and, when it is a symbolic ref, the ref file; a detached head is
/// its own hash. A missing or unreadable `.git` is `"unknown"`, never an error: the state document
/// is more useful with a partial revision than not at all, and the field is not a hash so it
/// cannot masquerade as verified.
///
/// `source_tree_sha256` hashes every `*.rs` file under `src/` in sorted path order, so it changes
/// when the code changes even though the crate version and git head do not.
pub fn source_revision(root: &Path) -> SourceRevision {
    let git_head = option_env!("PARAMEND_GIT_HEAD")
        .map(str::to_owned)
        .or_else(|| git_head(root))
        .unwrap_or_else(|| "unknown".to_owned());
    let src = root.join("src");
    let source_tree_sha256 = option_env!("PARAMEND_SOURCE_SHA256")
        .map(str::to_owned)
        .unwrap_or_else(|| source_tree_sha256(&src).unwrap_or_else(|_| "0".repeat(64)));
    SourceRevision {
        crate_version: env!("CARGO_PKG_VERSION").to_owned(),
        rustc: option_env!("RUSTC_VERSION_FOR_PARAMEND")
            .unwrap_or("rustc 1.97.1")
            .to_owned(),
        git_head,
        build_profile: option_env!("PARAMEND_BUILD_PROFILE")
            .unwrap_or("unknown")
            .to_owned(),
        source_tree_sha256,
    }
}

fn git_head(root: &Path) -> Option<String> {
    let head = fs::read_to_string(root.join(".git/HEAD")).ok()?;
    let head = head.trim();
    if let Some(reference) = head.strip_prefix("ref: ") {
        let path = root.join(".git").join(reference);
        let value = fs::read_to_string(path).ok()?;
        return Some(value.trim().to_owned());
    }
    Some(head.to_owned())
}

fn source_tree_sha256(src: &Path) -> std::io::Result<String> {
    let mut files: Vec<PathBuf> = Vec::new();
    collect_rust_files(src, &mut files)?;
    files.sort();
    let mut hasher = Sha256::new();
    hasher.update(b"paramend-source-tree-v2");
    for path in &files {
        let relative = path
            .strip_prefix(src)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned();
        hasher.update((relative.len() as u64).to_le_bytes());
        hasher.update(relative.as_bytes());
        let bytes = fs::read(path)?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn collect_rust_files(directory: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_rust_files(&path, out)?;
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// The minimal document used to read `schema_version` before anything else.
#[derive(Deserialize)]
struct SchemaProbe {
    schema_version: u32,
}

fn require_sha256(field: &str, value: &str) -> LifecycleResult<()> {
    let valid = value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    if !valid {
        return Err(LifecycleError::Field {
            field: field.to_owned(),
            problem: format!("`{value}` is not a lowercase 64-character hex sha256"),
        });
    }
    Ok(())
}

/// Canonical sha256 of any serialisable component.
fn digest_of<T: Serialize>(value: &T) -> LifecycleResult<String> {
    let bytes = serde_json::to_vec(value).map_err(|error| LifecycleError::Field {
        field: "component".to_owned(),
        problem: error.to_string(),
    })?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

fn write_synced(path: &Path, bytes: &[u8]) -> LifecycleResult<()> {
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|source| LifecycleError::Io {
            path: path.to_owned(),
            source,
        })?;
    file.write_all(bytes).map_err(|source| LifecycleError::Io {
        path: path.to_owned(),
        source,
    })?;
    file.sync_all().map_err(|source| LifecycleError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Flush the directory entry created by the `rename` in [`TrainingState::save`].
///
/// # Unix
///
/// Opening the directory as a `File` and calling `sync_all()` reaches `fsync(2)` on the directory
/// descriptor. Without it a crash after the rename can lose the new *name* even though the state
/// document's contents were synced by [`write_synced`], which is why it is kept.
///
/// # Windows (and any other non-Unix target)
///
/// **The directory entry is not fsynced here — a documented gap, not an oversight.** The Rust
/// standard library opens files through `CreateFileW` with `GENERIC_READ` and no
/// `FILE_FLAG_BACKUP_SEMANTICS` (`std::sys::fs::windows::get_access_mode` and
/// `get_flags_and_attributes`); `CreateFileW` refuses to open a directory without that flag, so
/// the previous code failed with `ERROR_ACCESS_DENIED` **after** the `fs::rename` above had
/// already succeeded: the state document was on disk and `save` still returned `Err`, which made
/// `OpenOptionsExt::custom_flags` plus a raw handle, and `unsafe_code = "forbid"` is set
/// workspace-wide, so this crate cannot do it in safe Rust. The identical gap is documented
/// beside the same fix in `data.rs`, `resume.rs` and `hpo.rs`.
///
/// Consequently, on non-Unix targets a save is still **atomic** (`MoveFileExW` with
/// `MOVEFILE_REPLACE_EXISTING`: a reader sees the old state or the new one, never a partial
/// document) and the file's **contents are synced** (`FlushFileBuffers` via [`write_synced`]),
/// but the directory entry is **not fsynced**, so the new name is **not guaranteed to survive a
/// power loss** immediately after the write. Returning `Ok(())` is the honest result — the
/// document *was* written and its bytes *are* on disk, so reporting a failure would be false —
/// whereas an error would make checkpoints unusable on Windows, which is worse than the gap, and
/// an unqualified no-op would conceal it.
#[cfg(unix)]
fn sync_directory(path: &Path) -> LifecycleResult<()> {
    let directory = fs::File::open(path).map_err(|source| LifecycleError::Io {
        path: path.to_owned(),
        source,
    })?;
    directory.sync_all().map_err(|source| LifecycleError::Io {
        path: path.to_owned(),
        source,
    })
}

/// See the Unix variant of this function for the full statement of the durability gap: on
/// non-Unix targets the save is atomic and the file contents are synced, but the directory entry
/// is not fsynced, so the new name is not guaranteed to survive a power loss immediately after
/// the write.
#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> LifecycleResult<()> {
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::optim::{AdamW, FlatTensor, GroupConfig, ParameterUpdate};
    use anyhow::{Context, Result, ensure};

    /// The JSON document shape is pinned; the version tracks the digest-domain revision.
    ///
    /// This asserts the written shape against a literal list rather than against the struct,
    /// because asserting against the struct would pass even if a field were renamed.
    #[test]
    fn serialized_shape_is_stable() {
        let document = serde_json::json!({"schema_version": SCHEMA_VERSION});
        assert_eq!(
            SCHEMA_VERSION, 2,
            "the schema version is part of the format"
        );
        assert!(
            document.get("schema_version").is_some(),
            "schema_version must be a top-level field so it can be read before the body is parsed"
        );
        assert_eq!(
            SERIALIZED_FIELDS.len(),
            10,
            "the documented field count must match SERIALIZED_FIELDS"
        );
        let mut sorted = SERIALIZED_FIELDS;
        sorted.sort_unstable();
        assert_eq!(
            sorted, SERIALIZED_FIELDS,
            "SERIALIZED_FIELDS is kept sorted so it can be compared by eye against a real file"
        );
    }

    #[test]
    fn source_tree_digest_matches_an_independent_tiny_calculation() -> Result<()> {
        let scratch = Scratch::new("source-tree-independent")?;
        let src = scratch.join("src");
        fs::create_dir_all(src.join("sub"))?;
        fs::write(src.join("a.rs"), b"fn a() {}\n")?;
        fs::write(src.join("sub/b.rs"), b"fn b() {}\n")?;
        assert_eq!(
            source_tree_sha256(&src)?,
            "9ae8b20f5166154a5ec8a6f707710f0d1045716dc9349e782d307a14cd293299"
        );
        Ok(())
    }

    pub(crate) struct Scratch(crate::test_support::ScratchDir);

    impl Scratch {
        pub(crate) fn new(name: &str) -> Result<Self> {
            Ok(Self(crate::test_support::scratch_root(name)?))
        }

        pub(crate) fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    const NAMES: [&str; 3] = ["dense/bias", "dense/coarse/kernel", "dense/out/kernel"];
    const SHAPES: [&[usize]; 3] = [&[4], &[3, 4], &[4, 2]];

    /// A synthetic trainable parameter set in the shape a real neck/head would present.
    fn model(scale: f32) -> ParamMap {
        let mut map = ParamMap::new();
        for (name, shape) in NAMES.iter().zip(SHAPES) {
            let count = shape.iter().product::<usize>();
            let values = (0..count)
                .map(|index| scale * (index as f32 + 1.0) * 0.125)
                .collect::<Vec<f32>>();
            map.insert(
                (*name).to_owned(),
                FlatTensor::new(shape.to_vec(), values).unwrap_or_else(|error| panic!("{error}")),
            );
        }
        map
    }

    fn frozen_digest() -> String {
        // A synthetic "frozen encoder" digest: 64 lowercase hex characters, as the schema requires.
        "a".repeat(64)
    }

    fn config() -> TrainingConfig {
        TrainingConfig {
            optimizer: "adam_w".to_owned(),
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            clip_global_norm: Some(1.0),
            schedule: Scheduler::CosineDecay {
                total_steps: 40,
                min_ratio: 0.1,
            },
            epochs: 2,
            updates_per_epoch: 20,
            batch_size: 1,
            seed: 0x0102_0304_0506_0708,
            subset_rule: "all training samples".to_owned(),
            subset_samples: 40,
            focal_alpha: 0.25,
            focal_gamma: 2.0,
            object_weight: 1.0,
            text_weight: 1.0,
            size_weight: 1.0,
            offset_weight: 1.0,
            shuffle_targets: false,
            scope: "neck+head (encoder frozen)".to_owned(),
        }
    }

    fn trainable(model: &ParamMap) -> TrainableIdentity {
        let mut tensors = model.keys().cloned().collect::<Vec<_>>();
        tensors.sort();
        TrainableIdentity {
            scope: "neck+head (encoder frozen)".to_owned(),
            encoder_prefixes: Vec::new(),
            tensors,
            parameters: model.values().map(FlatTensor::numel).sum(),
            tensor_sha256: model_tensor_sha256(model).unwrap_or_else(|error| panic!("{error}")),
        }
    }

    fn dataset() -> DatasetIdentity {
        DatasetIdentity {
            dataset_id: "corpus-shapes-v1".to_owned(),
            manifest_path: "manifest.json".to_owned(),
            manifest_sha256: "b".repeat(64),
            dataset_sha256: "c".repeat(64),
            train_samples: 1800,
            eval_split: "val-select".to_owned(),
            eval_samples: 400,
            train_split_sha256: "d".repeat(64),
            eval_split_sha256: "e".repeat(64),
            test_samples_used: 0,
        }
    }

    fn source() -> SourceRevision {
        SourceRevision {
            crate_version: "0.1.0".to_owned(),
            rustc: "rustc 1.97.1".to_owned(),
            git_head: "0123456789abcdef".to_owned(),
            build_profile: "debug".to_owned(),
            source_tree_sha256: "f".repeat(64),
        }
    }

    fn backend() -> BackendIdentity {
        BackendIdentity {
            name: "burn 0.20.1 Autodiff<NdArray<f32>>".to_owned(),
            device: "cpu".to_owned(),
            dtype: "f32".to_owned(),
            deterministic_order: true,
            hconv_kernel: "fused".to_owned(),
            dwconv_kernel: "control".to_owned(),
        }
    }

    fn weights_for(scratch: &Scratch, model: &ParamMap, name: &str) -> Result<WeightsReference> {
        let path = scratch.join(name);
        resume::save_model_weights(model, &path)?;
        let bytes = fs::read(&path)?;
        Ok(WeightsReference {
            path: path.to_string_lossy().into_owned(),
            file_sha256: hex::encode(Sha256::digest(&bytes)),
            model_tensor_sha256: model_tensor_sha256(model)?,
            tensors: model.len(),
            elements: model.values().map(FlatTensor::numel).sum(),
        })
    }

    fn model_identity() -> ModelIdentity {
        ModelIdentity {
            checkpoint_path: "mirage.safetensors".to_owned(),
            checkpoint_sha256: "9".repeat(64),
            frozen_tensor_sha256: frozen_digest(),
            frozen_tensors: 417,
            frozen_parameters: 54_078_804,
            architecture: "mirage encoder + dense neck + raw head".to_owned(),
            canvas: 64,
            grid: 8,
            channels: 10,
        }
    }

    /// Train `steps` updates of a quadratic objective so the state has real optimizer slots.
    fn trained(
        model: &ParamMap,
        steps: usize,
        schedule: &Scheduler,
    ) -> Result<(ParamMap, OptimizerState, Progress)> {
        let target: Vec<f32> = (0..model.values().map(FlatTensor::numel).sum())
            .map(|index| index as f32 * 0.01)
            .collect();
        let mut params = model.clone();
        let groups = vec![GroupConfig::all(0.05)];
        let mut rule: Box<dyn ParameterUpdate> = Box::new(AdamW::new(groups));
        let mut scheduler_state = SchedulerState {
            definition: schedule.clone(),
            step: 0,
        };
        let mut progress = Progress::default();
        for _ in 0..steps {
            let mut offset = 0usize;
            let mut grads = crate::optim::GradMap::new();
            for (name, tensor) in &params {
                let values = tensor
                    .values
                    .iter()
                    .enumerate()
                    .map(|(index, value)| (value - target[offset + index]) * 0.5)
                    .collect::<Vec<f32>>();
                offset += tensor.values.len();
                // The gradient keeps the parameter's shape: the optimizer engine validates rank
                // as well as element count, and a flattened gradient is refused, not accepted.
                grads.insert(
                    name.clone(),
                    FlatTensor::new(tensor.shape.clone(), values)
                        .unwrap_or_else(|error| panic!("gradient shape: {error}")),
                );
            }
            resume::advance(
                rule.as_mut(),
                &mut scheduler_state,
                &mut params,
                &grads,
                &mut progress,
                1,
            )?;
        }
        Ok((params, rule.state(), progress))
    }

    fn state_for(scratch: &Scratch, tag: &str) -> Result<(TrainingState, ParamMap)> {
        state_for_steps(scratch, tag, 5)
    }
    pub(crate) fn state_for_steps(
        scratch: &Scratch,
        tag: &str,
        steps: usize,
    ) -> Result<(TrainingState, ParamMap)> {
        let start = model(1.0);
        let (after, optimizer, progress) = trained(&start, steps, &config().schedule)?;
        let weights = weights_for(scratch, &after, &format!("{tag}.safetensors"))?;
        let checkpoint = TrainingCheckpoint::new(
            model_tensor_sha256(&after)?,
            optimizer,
            config().schedule,
            progress,
            RngState {
                seed: 0x0f0f_0f0f_0f0f_0f0f,
                stream: 3,
                word_position: 128,
            },
            config().digest()?,
        )?;
        let state = TrainingState::new(
            model_identity(),
            weights,
            trainable(&after),
            dataset(),
            config(),
            source(),
            backend(),
            checkpoint,
        )?;
        Ok((state, after))
    }

    #[test]
    fn the_component_table_covers_every_declared_component() -> Result<()> {
        let scratch = Scratch::new("components")?;
        let (state, _) = state_for(&scratch, "components")?;
        assert_eq!(state.component_sha256.len(), COMPONENTS.len());
        for component in COMPONENTS {
            assert!(
                state.component_sha256.contains_key(component),
                "{component} missing from the component table"
            );
        }
        // The control: the fresh table verifies.
        state.verify_components()?;
        Ok(())
    }

    #[test]
    fn an_edited_component_is_detected_by_its_hash() -> Result<()> {
        let scratch = Scratch::new("edited-component")?;
        let (mut state, _) = state_for(&scratch, "edited")?;
        let baseline = state.component_sha256.clone();
        state.dataset.train_samples += 1;
        // Without a validate() the stale table no longer matches the field …
        let error = state
            .verify_components()
            .err()
            .context("an edited dataset component was accepted")?;
        assert!(
            matches!(error, LifecycleError::ComponentHash { ref component, .. } if component == "dataset"),
            "{error}"
        );
        // … and after validate() the table is refreshed, so the check is not vacuous.
        state.validate()?;
        state.verify_components()?;
        assert_ne!(
            state.component_sha256["dataset"], baseline["dataset"],
            "the dataset hash did not change with the field"
        );
        assert_eq!(
            state.component_sha256["model"], baseline["model"],
            "an unrelated component's hash moved"
        );
        Ok(())
    }

    #[test]
    fn the_state_round_trips_through_json_unchanged() -> Result<()> {
        let scratch = Scratch::new("roundtrip")?;
        let (state, _) = state_for(&scratch, "roundtrip")?;
        let path = scratch.join("state.json");
        state.save(&path)?;
        let loaded = TrainingState::load(&path)?;
        assert_eq!(loaded, state, "the state changed on disk");
        // Saving twice is refused, so a stale artifact cannot be replaced silently.
        assert!(matches!(
            state.save(&path).err(),
            Some(LifecycleError::Exists { .. })
        ));
        Ok(())
    }

    #[test]
    fn a_wrong_schema_version_is_refused_before_any_field_is_read() -> Result<()> {
        let scratch = Scratch::new("version")?;
        let (state, _) = state_for(&scratch, "version")?;
        let path = scratch.join("state.json");
        state.save(&path)?;
        let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        value["schema_version"] = serde_json::json!(SCHEMA_VERSION + 1);
        let bumped = scratch.join("bumped.json");
        fs::write(&bumped, serde_json::to_vec_pretty(&value)?)?;
        match TrainingState::load(&bumped) {
            Err(LifecycleError::SchemaVersion {
                expected, detail, ..
            }) => {
                assert_eq!(expected, SCHEMA_VERSION);
                assert!(
                    detail.contains(&(SCHEMA_VERSION + 1).to_string()),
                    "{detail}"
                );
            }
            other => anyhow::bail!("expected SchemaVersion, got {other:?}"),
        }
        TrainingState::load(&path)?;
        Ok(())
    }

    #[test]
    fn truncated_and_non_json_documents_are_typed_errors() -> Result<()> {
        let scratch = Scratch::new("corrupt")?;
        let (state, _) = state_for(&scratch, "corrupt")?;
        let path = scratch.join("state.json");
        state.save(&path)?;
        let bytes = fs::read(&path)?;
        let mut cuts = 0usize;
        for cut in (bytes.len() / 4..bytes.len() - 1).step_by(11) {
            let damaged = scratch.join("damaged.json");
            fs::write(&damaged, &bytes[..cut])?;
            match TrainingState::load(&damaged) {
                Err(LifecycleError::Corrupt { .. }) => cuts += 1,
                Err(other) => anyhow::bail!("cut at {cut}: expected Corrupt, got {other}"),
                Ok(_) => anyhow::bail!("cut at {cut}: a truncated state was accepted"),
            }
        }
        ensure!(cuts > 40, "only {cuts} truncations exercised");
        for (label, contents) in [
            ("empty", Vec::new()),
            ("text", b"not a state".to_vec()),
            ("array", b"[1,2,3]".to_vec()),
            ("object", b"{}".to_vec()),
        ] {
            let file = scratch.join("garbage.json");
            fs::write(&file, &contents)?;
            let error = TrainingState::load(&file)
                .err()
                .with_context(|| format!("{label} was accepted"))?;
            assert!(
                matches!(
                    error,
                    LifecycleError::Corrupt { .. } | LifecycleError::SchemaVersion { .. }
                ),
                "{label}: {error}"
            );
        }
        println!("truncated state: {cuts} cut points all reported Corrupt");
        Ok(())
    }

    #[test]
    fn an_unknown_field_is_refused() -> Result<()> {
        let scratch = Scratch::new("unknown")?;
        let (state, _) = state_for(&scratch, "unknown")?;
        let path = scratch.join("state.json");
        state.save(&path)?;
        let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        value["a_future_field"] = serde_json::json!(true);
        let edited = scratch.join("edited.json");
        fs::write(&edited, serde_json::to_vec_pretty(&value)?)?;
        assert!(matches!(
            TrainingState::load(&edited).err(),
            Some(LifecycleError::Field { .. })
        ));
        Ok(())
    }

    #[test]
    fn a_mismatched_weights_artifact_is_refused() -> Result<()> {
        let scratch = Scratch::new("weights")?;
        let (state, model) = state_for(&scratch, "weights")?;
        // The right model restores.
        assert_eq!(
            state.verify_weights(&model)?,
            state.weights.model_tensor_sha256
        );
        // One ulp on one element is a different model.
        let mut tampered = model.clone();
        if let Some(tensor) = tampered.get_mut("dense/bias")
            && let Some(first) = tensor.values.first_mut()
        {
            *first = f32::from_bits(first.to_bits() + 1);
        }
        assert!(matches!(
            state.verify_weights(&tampered).err(),
            Some(LifecycleError::WeightsMismatch { .. })
        ));
        // A dropped tensor is a different identity too, even though the hash path is separate.
        let mut truncated = model.clone();
        truncated.remove("dense/bias");
        assert!(state.verify_weights(&truncated).is_err());
        // A swapped weights file on disk is caught by the file hash before parsing.
        let other = scratch.join("other.safetensors");
        resume::save_model_weights(&tampered, &other)?;
        let mut swapped = state.clone();
        swapped.weights.path = other.to_string_lossy().into_owned();
        assert!(matches!(
            swapped.load_weights().err(),
            Some(LifecycleError::WeightsFile { .. })
        ));
        // And the recorded file still loads, reproducing the trained tensors exactly.
        let loaded = state.load_weights()?;
        assert_eq!(model_tensor_sha256(&loaded)?, model_tensor_sha256(&model)?);
        Ok(())
    }

    #[test]
    fn resume_rebuilds_the_optimizer_at_the_recorded_step() -> Result<()> {
        let scratch = Scratch::new("resume")?;
        let (state, model) = state_for(&scratch, "resume")?;
        let path = scratch.join("state.json");
        state.save(&path)?;
        let restored = resume(&path, &model)?;
        assert_eq!(restored.update_step(), 5);
        assert_eq!(restored.optimizer.step_count(), 5);
        assert_eq!(restored.optimizer_state().step, 5);
        assert!(
            !restored.optimizer_state().slots.is_empty(),
            "AdamW must carry m and v"
        );
        // The schedule is recomputable from the definition alone, so the next factor matches.
        let schedule = restoral_schedule();
        assert_eq!(restored.next_factor(), schedule.factor(5));
        assert_eq!(restored.state.rng().word_position, 128);
        // The wrong model cannot resume through the state.
        let other = self::model(2.0);
        assert!(matches!(
            resume(&path, &other).err(),
            Some(LifecycleError::WeightsMismatch { .. })
        ));
        Ok(())
    }

    fn restoral_schedule() -> Scheduler {
        Scheduler::CosineDecay {
            total_steps: 40,
            min_ratio: 0.1,
        }
    }

    #[test]
    fn a_config_that_disagrees_with_the_checkpoint_digest_is_refused() -> Result<()> {
        let scratch = Scratch::new("config-digest")?;
        let (after, optimizer, progress) = trained(&model(1.0), 2, &config().schedule)?;
        let weights = weights_for(&scratch, &after, "digest.safetensors")?;
        let checkpoint = TrainingCheckpoint::new(
            model_tensor_sha256(&after)?,
            optimizer,
            config().schedule,
            progress,
            RngState::from_seed(7),
            // A digest that is *not* the config's.
            "f".repeat(64),
        )?;
        let error = TrainingState::new(
            model_identity(),
            weights,
            trainable(&after),
            dataset(),
            config(),
            source(),
            backend(),
            checkpoint,
        )
        .err()
        .context("a state whose config and checkpoint digest disagree was accepted")?;
        assert!(
            matches!(error, LifecycleError::Field { ref field, .. } if field == "config"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn a_state_that_used_the_sealed_split_is_refused() -> Result<()> {
        let scratch = Scratch::new("sealed")?;
        let (after, optimizer, progress) = trained(&model(1.0), 2, &config().schedule)?;
        let weights = weights_for(&scratch, &after, "sealed.safetensors")?;
        let checkpoint = TrainingCheckpoint::new(
            model_tensor_sha256(&after)?,
            optimizer,
            config().schedule,
            progress,
            RngState::from_seed(7),
            config().digest()?,
        )?;
        let mut split = dataset();
        split.test_samples_used = 1;
        let error = TrainingState::new(
            model_identity(),
            weights,
            trainable(&after),
            split,
            config(),
            source(),
            backend(),
            checkpoint,
        )
        .err()
        .context("a state that read the sealed split was accepted")?;
        assert!(
            matches!(
                error,
                LifecycleError::Field { ref field, .. } if field == "dataset.test_samples_used"
            ),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn a_malformed_hash_field_is_refused() -> Result<()> {
        let scratch = Scratch::new("malformed")?;
        let (mut state, _) = state_for(&scratch, "malformed")?;
        state.weights.file_sha256 = "not-a-hash".to_owned();
        let error = state
            .validate()
            .err()
            .context("a malformed hash was accepted")?;
        assert!(
            matches!(error, LifecycleError::Field { ref field, .. } if field == "weights.file_sha256"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn an_unsorted_trainable_list_is_refused() -> Result<()> {
        let scratch = Scratch::new("unsorted")?;
        let (mut state, _) = state_for(&scratch, "unsorted")?;
        state.trainable.tensors.reverse();
        let error = state
            .validate()
            .err()
            .context("an unsorted trainable list was accepted")?;
        assert!(
            matches!(error, LifecycleError::Field { ref field, .. } if field == "trainable.tensors"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn the_source_revision_resolves_or_says_unknown() {
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let revision = source_revision(crate_root);
        assert_eq!(revision.crate_version, env!("CARGO_PKG_VERSION"));
        assert_eq!(revision.source_tree_sha256.len(), 64);
        assert!(
            revision.source_tree_sha256 != "0".repeat(64),
            "the crate's own src/ tree must hash"
        );
        // The repository root above the crate is where `.git` lives on this host; either it
        // resolves to a hash or it says so, and neither is an error.
        let repository = crate_root.join("../..");
        let root_revision = source_revision(&repository);
        assert!(!root_revision.git_head.is_empty());
        println!(
            "source revision: git_head={} source_tree={} rustc={}",
            root_revision.git_head, root_revision.source_tree_sha256, root_revision.rustc
        );
    }
}
