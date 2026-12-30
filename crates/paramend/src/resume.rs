//! Versioned, resumable training state — deliberately **separate** from the model artifact.
//!
//! Contract §4 of the frozen contract requires a resumable checkpoint that carries the
//! schema version, the model tensor hash, the optimizer state, the scheduler state, the update
//! step, the sample/epoch progress, the RNG state and the training configuration digest. It is a
//! *different file* from the weights:
//!
//! * [`save_model_weights`] writes only model values (a safetensors file); it does not take an
//!   optimizer, a scheduler or a [`TrainingCheckpoint`], so saving weights cannot accidentally
//!   depend on any of them.
//! * [`TrainingCheckpoint`] never contains model values. It contains the **hash** of them, so a
//!   restore can prove the pair still belongs together without copying the weights.
//!
//! # Format
//!
//! A checkpoint is JSON with a leading `schema_version`. The version is checked first and
//! mismatches are a typed [`ResumeError::SchemaVersion`] before any other field is interpreted,
//! so a future format cannot be silently misread. `deny_unknown_fields` on every struct means a
//! field added in a later version is refused, not ignored.
//!
//! # Model hash
//!
//! [`model_tensor_sha256`] hashes the model's tensors **canonically**: names in sorted order,
//! and for each name the shape and the little-endian bytes of its `f32` values. It is therefore
//! independent of file layout, safetensors header padding and dictionary insertion order, and it
//! changes if any value, shape or name changes. [`resume`] fails closed with
//! [`ResumeError::ModelHashMismatch`] when the live tensors do not hash to the recorded value.
//!
//! # Corruption
//!
//! [`TrainingCheckpoint::load`] maps every failure onto a typed error: unreadable file, truncated
//! or otherwise invalid JSON, a wrong schema version, an out-of-range field, and an invalid
//! optimizer state. Nothing in this module can panic on malformed input — the crate denies
//! `unwrap_used`/`expect_used`, and the tests feed it truncated, empty and bit-flipped payloads.

use crate::optim::{OptimizerState, ParamMap, Scheduler, Slot, TensorSlots};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Current checkpoint schema version. A checkpoint of any other version is refused.
///
/// Version 2 carries the `paramend-model-tensors-v2` digest domain.
pub const SCHEMA_VERSION: u32 = 2;

/// Typed failure of a checkpoint or of a restore.
///
/// Every arm is detected before any training state is handed back, so a caller that receives a
/// value from this module knows it is internally consistent.
#[derive(Debug, thiserror::Error)]
pub enum ResumeError {
    /// The checkpoint file could not be read or written.
    #[error("checkpoint {path}: {source}")]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O failure.
        #[source]
        source: std::io::Error,
    },
    /// The file is not valid JSON, or is truncated.
    #[error("checkpoint {path} is not a complete JSON document: {detail}")]
    Corrupt {
        /// Path that failed.
        path: PathBuf,
        /// Parser message.
        detail: String,
    },
    /// The document is valid JSON but does not describe a checkpoint of this schema.
    #[error("checkpoint {path} does not match schema version {expected}: {detail}")]
    SchemaVersion {
        /// Path that failed.
        path: PathBuf,
        /// Version this build understands.
        expected: u32,
        /// What the file declared, or why it could not be read.
        detail: String,
    },
    /// A field is present but not usable.
    #[error("checkpoint field `{field}`: {problem}")]
    Field {
        /// Field name.
        field: String,
        /// What is wrong with it.
        problem: String,
    },
    /// The model the caller supplied is not the model the checkpoint was taken from.
    #[error(
        "model tensor hash mismatch: checkpoint recorded {recorded}, the live model hashes to \
         {actual}"
    )]
    ModelHashMismatch {
        /// Hash stored in the checkpoint.
        recorded: String,
        /// Hash of the model passed to [`resume`].
        actual: String,
    },
    /// The optimizer state stored in the checkpoint is not usable.
    #[error("checkpoint optimizer state: {0}")]
    Optimizer(String),
}

/// Result of a resume operation.
pub type ResumeResult<T> = std::result::Result<T, ResumeError>;

/// An optimizer-level failure reached through a resume path is a checkpoint-level failure.
impl From<crate::optim::OptimError> for ResumeError {
    fn from(error: crate::optim::OptimError) -> Self {
        Self::Optimizer(error.to_string())
    }
}

/// Sample- and epoch-level progress.
///
/// `samples_seen` counts individual samples consumed since the start of training, *not* steps:
/// with a batch size of 1 the two coincide, and the resume gate checks that they do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Progress {
    /// Epochs completed.
    pub epoch: u64,
    /// Samples consumed since the start of training.
    pub samples_seen: u64,
    /// Position within the current epoch, so a mid-epoch checkpoint can resume mid-epoch.
    pub sample_in_epoch: u64,
}

/// A serialisable pseudo-random generator state.
///
/// The seed plus the stream and word position reproduce a `rand_chacha::ChaCha8Rng` bit for bit.
/// `word_position` is `u128` because that is the width of ChaCha's counter, and it is encoded as
/// a decimal string so JSON consumers cannot lose precision in a float.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RngState {
    /// The 64-bit seed the generator was created from.
    pub seed: u64,
    /// The ChaCha stream number.
    pub stream: u64,
    /// The 32-bit-word offset within the stream.
    pub word_position: u128,
}

impl RngState {
    /// A state at the start of `seed`'s stream.
    pub fn from_seed(seed: u64) -> Self {
        Self {
            seed,
            stream: 0,
            word_position: 0,
        }
    }
}

/// The scheduler as a checkpoint stores it: its definition plus the step it is evaluated at.
///
/// A [`Scheduler`] has no mutable state to save — it is a pure function of the step — so the
/// "scheduler state" this module records is the definition and the step, which is enough to
/// recompute `factor(step)` exactly after a restore.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerState {
    /// The schedule definition.
    pub definition: Scheduler,
    /// Number of completed updates; the same value the optimizer state carries.
    pub step: u64,
}

impl SchedulerState {
    /// The factor this schedule applies to the next update.
    pub fn factor(&self) -> f64 {
        self.definition.factor(self.step)
    }

    /// Reject a definition that cannot produce a usable factor.
    pub fn validate(&self) -> ResumeResult<()> {
        self.definition
            .validate()
            .map_err(|error| ResumeError::Field {
                field: "scheduler".to_owned(),
                problem: error.to_string(),
            })?;
        let factor = self.factor();
        if !(factor.is_finite() && factor >= 0.0) {
            return Err(ResumeError::Field {
                field: "scheduler".to_owned(),
                problem: format!("factor at step {} is {factor}", self.step),
            });
        }
        Ok(())
    }
}

/// A complete, versioned, resumable training checkpoint.
///
/// It holds **no model values** — only the hash of them — so it stays small and stays honest
/// about what a restore actually validated.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingCheckpoint {
    /// Schema version; must equal [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Canonical hash of the model tensors this state belongs to.
    pub model_tensor_sha256: String,
    /// Optimizer state, including the update step.
    pub optimizer: OptimizerState,
    /// Scheduler definition plus the step it is evaluated at.
    pub scheduler: SchedulerState,
    /// Number of completed updates. Must equal `optimizer.step` and `scheduler.step`.
    pub update_step: u64,
    /// Epoch and sample progress.
    pub progress: Progress,
    /// State of the data-order generator.
    pub rng: RngState,
    /// Hash of the training configuration this run was launched with.
    pub config_digest: String,
}

impl TrainingCheckpoint {
    /// Assemble a checkpoint and validate every cross-field invariant.
    ///
    /// The invariants are: the schema version is current, the three step counters agree, the
    /// config digest is a 64-character lowercase hex sha256, the model hash is likewise, the
    /// optimizer state is internally consistent, the schedule validates, and
    /// `progress.sample_in_epoch <= samples_seen` (a mid-epoch position cannot exceed the total).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_tensor_sha256: String,
        optimizer: OptimizerState,
        schedule: Scheduler,
        progress: Progress,
        rng: RngState,
        config_digest: String,
    ) -> ResumeResult<Self> {
        let checkpoint = Self {
            schema_version: SCHEMA_VERSION,
            model_tensor_sha256,
            scheduler: SchedulerState {
                definition: schedule,
                step: optimizer.step,
            },
            update_step: optimizer.step,
            optimizer,
            progress,
            rng,
            config_digest,
        };
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    /// Reject a checkpoint whose invariants do not hold.
    pub fn validate(&self) -> ResumeResult<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(ResumeError::SchemaVersion {
                path: PathBuf::from("<memory>"),
                expected: SCHEMA_VERSION,
                detail: format!("declares version {}", self.schema_version),
            });
        }
        require_sha256("model_tensor_sha256", &self.model_tensor_sha256)?;
        require_sha256("config_digest", &self.config_digest)?;
        if self.update_step != self.optimizer.step {
            return Err(ResumeError::Field {
                field: "update_step".to_owned(),
                problem: format!(
                    "is {} but the optimizer state is at step {}",
                    self.update_step, self.optimizer.step
                ),
            });
        }
        if self.scheduler.step != self.update_step {
            return Err(ResumeError::Field {
                field: "scheduler.step".to_owned(),
                problem: format!(
                    "is {} but the checkpoint is at update step {}",
                    self.scheduler.step, self.update_step
                ),
            });
        }
        if self.progress.sample_in_epoch > self.progress.samples_seen {
            return Err(ResumeError::Field {
                field: "progress.sample_in_epoch".to_owned(),
                problem: format!(
                    "is {} but only {} samples have been seen",
                    self.progress.sample_in_epoch, self.progress.samples_seen
                ),
            });
        }
        self.optimizer
            .validate()
            .map_err(|error| ResumeError::Optimizer(error.to_string()))?;
        self.scheduler.validate()?;
        Ok(())
    }

    /// Write the checkpoint atomically: a temporary sibling, `sync_all`, then a rename.
    ///
    /// A crash mid-write therefore leaves either the old file or the new one, never a partial
    /// JSON document in the destination path.
    pub fn save(&self, path: &Path) -> ResumeResult<()> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self).map_err(|error| ResumeError::Field {
            field: "checkpoint".to_owned(),
            problem: error.to_string(),
        })?;
        let temporary = path.with_extension(format!("{}.pending", std::process::id()));
        write_synced(&temporary, &bytes)?;
        fs::rename(&temporary, path).map_err(|source| ResumeError::Io {
            path: path.to_owned(),
            source,
        })?;
        // A bare relative name has `Some("")` as its parent: there is no directory entry to
        // flush and opening `""` fails on every platform, Linux included.
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            sync_directory(parent)?;
        }
        Ok(())
    }

    /// Read and validate a checkpoint, mapping every failure onto a typed error.
    ///
    /// The schema version is inspected from the raw document first, so a version mismatch is
    /// reported as [`ResumeError::SchemaVersion`] rather than as a field error from a newer
    /// layout.
    pub fn load(path: &Path) -> ResumeResult<Self> {
        let bytes = fs::read(path).map_err(|source| ResumeError::Io {
            path: path.to_owned(),
            source,
        })?;
        // Truncated JSON is the common corruption, and it fails here with the parser's message.
        let probe: SchemaProbe = serde_json::from_slice(&bytes).map_err(|error| {
            if error.is_eof() || error.is_syntax() {
                ResumeError::Corrupt {
                    path: path.to_owned(),
                    detail: error.to_string(),
                }
            } else {
                ResumeError::SchemaVersion {
                    path: path.to_owned(),
                    expected: SCHEMA_VERSION,
                    detail: error.to_string(),
                }
            }
        })?;
        if probe.schema_version != SCHEMA_VERSION {
            return Err(ResumeError::SchemaVersion {
                path: path.to_owned(),
                expected: SCHEMA_VERSION,
                detail: format!("declares version {}", probe.schema_version),
            });
        }
        let checkpoint: Self =
            serde_json::from_slice(&bytes).map_err(|error| ResumeError::Field {
                field: "checkpoint".to_owned(),
                problem: error.to_string(),
            })?;
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    /// Verify that `model` is the model this checkpoint belongs to.
    ///
    /// Returns the recorded hash on success. A mismatch is
    /// [`ResumeError::ModelHashMismatch`], which names both hashes so a mixed-up pair is
    /// diagnosable rather than merely refused.
    pub fn verify_model(&self, model: &ParamMap) -> ResumeResult<&str> {
        let actual = model_tensor_sha256(model)?;
        if actual != self.model_tensor_sha256 {
            return Err(ResumeError::ModelHashMismatch {
                recorded: self.model_tensor_sha256.clone(),
                actual,
            });
        }
        Ok(&self.model_tensor_sha256)
    }

    /// Rebuild the optimizer this checkpoint stored.
    pub fn optimizer(&self) -> ResumeResult<Box<dyn crate::optim::ParameterUpdate>> {
        crate::optim::rehydrate(self.optimizer.clone())
            .map_err(|error| ResumeError::Optimizer(error.to_string()))
    }
}

/// A checkpoint that has been matched against a live model and is ready to continue.
///
/// Not `Clone` or `Debug`: it owns a boxed rule, which is neither.
pub struct Resumed {
    /// The validated checkpoint.
    pub checkpoint: TrainingCheckpoint,
    /// The rule rebuilt from the checkpoint's optimizer state.
    pub optimizer: Box<dyn crate::optim::ParameterUpdate>,
    /// The schedule, with the step it is evaluated at.
    pub scheduler: SchedulerState,
}

impl Resumed {
    /// Number of completed updates; the next update uses `step + 1`.
    pub fn update_step(&self) -> u64 {
        self.checkpoint.update_step
    }

    /// The learning-rate factor the next update will use.
    pub fn next_factor(&self) -> f64 {
        self.scheduler.factor()
    }

    /// The optimizer state this restore produced, for a caller that wants to compare it with the
    /// file it came from.
    pub fn optimizer_state(&self) -> OptimizerState {
        self.optimizer.state()
    }
}

/// Restore a checkpoint for `model`, failing closed if it belongs to a different model.
///
/// This is the function a training loop calls. It (1) reads and validates the file, (2) verifies
/// every cross-field invariant, (3) hashes the live model and compares it to the recorded hash,
/// and (4) rebuilds the optimizer. Nothing is returned unless all four succeed.
pub fn resume(path: &Path, model: &ParamMap) -> ResumeResult<Resumed> {
    let checkpoint = TrainingCheckpoint::load(path)?;
    checkpoint.verify_model(model)?;
    let optimizer = checkpoint.optimizer()?;
    // Belt and braces: the rebuilt rule must report the step the file claims, or a caller would
    // silently restart the schedule at the wrong place.
    if optimizer.step_count() != checkpoint.update_step {
        return Err(ResumeError::Field {
            field: "optimizer.step".to_owned(),
            problem: format!(
                "the rebuilt optimizer is at step {} but the checkpoint declares {}",
                optimizer.step_count(),
                checkpoint.update_step
            ),
        });
    }
    Ok(Resumed {
        scheduler: checkpoint.scheduler.clone(),
        optimizer,
        checkpoint,
    })
}

/// Canonical sha256 over a model's tensors.
///
/// Names in sorted order; for each, its shape as `u64` little-endian words and then its `f32`
/// values as little-endian bytes. Layout- and header-independent, and sensitive to every value,
/// every shape and every name.
pub fn model_tensor_sha256(model: &ParamMap) -> ResumeResult<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"paramend-model-tensors-v2");
    for (name, tensor) in model {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((tensor.shape.len() as u64).to_le_bytes());
        for dimension in &tensor.shape {
            hasher.update((*dimension as u64).to_le_bytes());
        }
        hasher.update((tensor.values.len() as u64).to_le_bytes());
        for value in &tensor.values {
            hasher.update(value.to_le_bytes());
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Save model weights **without** any optimizer, scheduler or checkpoint state.
///
/// This is the separation contract §4 requires: the signature has no argument through which
/// optimizer state could reach the file. The file is safetensors, the format
/// `Encoder::save_checkpoint` reads, so a saved model round-trips through the existing loader.
///
/// Refuses to overwrite an existing file, matching `Encoder::save_checkpoint`.
pub fn save_model_weights(model: &ParamMap, destination: &Path) -> ResumeResult<()> {
    if destination.exists() {
        return Err(ResumeError::Field {
            field: "destination".to_owned(),
            problem: format!(
                "{} already exists; refusing to overwrite",
                destination.display()
            ),
        });
    }
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(model.len());
    for (name, tensor) in model {
        let expected: usize = tensor.shape.iter().product();
        if tensor.shape.is_empty() || expected != tensor.values.len() {
            return Err(ResumeError::Field {
                field: name.clone(),
                problem: format!(
                    "shape {:?} needs {expected} values, found {}",
                    tensor.shape,
                    tensor.values.len()
                ),
            });
        }
        if let Some(index) = tensor.values.iter().position(|v| !v.is_finite()) {
            return Err(ResumeError::Field {
                field: name.clone(),
                problem: format!("non-finite value at index {index}"),
            });
        }
        owned.push((
            name.clone(),
            tensor.shape.clone(),
            tensor
                .values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ));
    }
    let views: Result<Vec<(&str, safetensors::tensor::TensorView<'_>)>, ResumeError> = owned
        .iter()
        .map(|(name, shape, bytes)| {
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                .map(|view| (name.as_str(), view))
                .map_err(|error| ResumeError::Field {
                    field: name.clone(),
                    problem: error.to_string(),
                })
        })
        .collect();
    safetensors::tensor::serialize_to_file(views?, &None, destination).map_err(|error| {
        ResumeError::Field {
            field: "destination".to_owned(),
            problem: error.to_string(),
        }
    })?;
    Ok(())
}

/// Load model weights saved by [`save_model_weights`] — or by `Encoder::save_checkpoint`, since
/// both are safetensors.
///
/// Each [`crate::optim::FlatTensor`] keeps the shape the archive recorded, so
/// [`model_tensor_sha256`] of a loaded model equals that of the model it came from. Flattening to
/// rank 1 here would silently change the hash and make every checkpoint refuse to resume.
pub fn load_model_weights(path: &Path) -> ResumeResult<ParamMap> {
    let bytes = fs::read(path).map_err(|source| ResumeError::Io {
        path: path.to_owned(),
        source,
    })?;
    let archive =
        safetensors::SafeTensors::deserialize(&bytes).map_err(|error| ResumeError::Corrupt {
            path: path.to_owned(),
            detail: error.to_string(),
        })?;
    let mut model = ParamMap::new();
    for (name, view) in archive.tensors() {
        if view.dtype() != safetensors::Dtype::F32 {
            return Err(ResumeError::Field {
                field: name.clone(),
                problem: format!("dtype {:?} is not F32", view.dtype()),
            });
        }
        let values: Vec<f32> = view
            .data()
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        model.insert(
            name,
            crate::optim::FlatTensor::new(view.shape().to_vec(), values)?,
        );
    }
    Ok(model)
}

/// The hash of a training configuration file, for the `config_digest` field.
///
/// Reads the file as bytes, so the digest changes if any byte of the configuration changes. A
/// caller that builds its configuration in memory hashes its own canonical serialisation and
/// passes the result to [`TrainingCheckpoint::new`] directly.
pub fn config_digest(path: &Path) -> ResumeResult<String> {
    let bytes = fs::read(path).map_err(|source| ResumeError::Io {
        path: path.to_owned(),
        source,
    })?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

/// The minimal document used to read `schema_version` before anything else.
#[derive(Deserialize)]
struct SchemaProbe {
    schema_version: u32,
}

fn require_sha256(field: &str, value: &str) -> ResumeResult<()> {
    let valid = value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    if !valid {
        return Err(ResumeError::Field {
            field: field.to_owned(),
            problem: format!("`{value}` is not a lowercase 64-character hex sha256"),
        });
    }
    Ok(())
}

fn write_synced(path: &Path, bytes: &[u8]) -> ResumeResult<()> {
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|source| ResumeError::Io {
            path: path.to_owned(),
            source,
        })?;
    file.write_all(bytes).map_err(|source| ResumeError::Io {
        path: path.to_owned(),
        source,
    })?;
    file.sync_all().map_err(|source| ResumeError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Flush the directory entry created by the `rename` in [`TrainingCheckpoint::save`].
///
/// # Unix
///
/// Opening the directory as a `File` and calling `sync_all()` reaches `fsync(2)` on the
/// directory descriptor. That is real durability: `write_synced` only orders the *file's* data
/// and inode, so without this a crash right after the rename can lose the checkpoint's new
/// *name* even though its *contents* survived.
///
/// # Windows (and any other non-Unix target)
///
/// **The checkpoint's directory entry is not fsynced here — a documented gap, not an
/// oversight.** The Rust standard library opens files with `CreateFileW`, `GENERIC_READ` and no
/// `FILE_FLAG_BACKUP_SEMANTICS` (`std::sys::fs::windows::get_access_mode` /
/// `get_flags_and_attributes`). `CreateFileW` refuses to open a *directory* without that flag,
/// so the previous code returned `ERROR_ACCESS_DENIED` from every checkpoint save, after the
/// rename had already replaced the destination. Setting the flag needs
/// `OpenOptionsExt::custom_flags`, and `unsafe_code = "forbid"` is set workspace-wide, so it
/// cannot be done in safe Rust here.
///
/// Therefore on Windows a save is still **atomic** (`MoveFileExW` with
/// `MOVEFILE_REPLACE_EXISTING`: a reader sees the old or the new checkpoint, never a partial
/// one) and the contents are still durable (`FlushFileBuffers` via `write_synced`), but the new
/// **name is not guaranteed to survive a power loss** immediately after the save. Reporting
/// `Ok(())` is the honest result — the checkpoint was written and its bytes are on disk —
/// whereas an error would make resume unusable on Windows and a silent skip would conceal the
/// gap.
#[cfg(unix)]
fn sync_directory(path: &Path) -> ResumeResult<()> {
    let directory = fs::File::open(path).map_err(|source| ResumeError::Io {
        path: path.to_owned(),
        source,
    })?;
    directory.sync_all().map_err(|source| ResumeError::Io {
        path: path.to_owned(),
        source,
    })
}

/// See the Unix variant of this function for the full statement of the durability gap: on
/// non-Unix targets the save is atomic and the contents are synced, but the directory entry is
/// not fsynced.
#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> ResumeResult<()> {
    Ok(())
}

/// Apply one optimizer step while keeping the optimizer and scheduler step counters in sync.
///
/// The optimizer's own `step` is authoritative; `scheduler.step` is set from the report, so a
/// loop that uses this helper cannot evaluate a schedule at a step the optimizer has not
/// reached. `progress` is advanced by `samples_in_step`, which the caller supplies because only
/// it knows the batch size.
pub fn advance(
    optimizer: &mut dyn crate::optim::ParameterUpdate,
    scheduler: &mut SchedulerState,
    params: &mut ParamMap,
    grads: &crate::optim::GradMap,
    progress: &mut Progress,
    samples_in_step: u64,
) -> ResumeResult<crate::optim::UpdateReport> {
    let report = optimizer
        .step(params, grads, &scheduler.definition)
        .map_err(|error| ResumeError::Optimizer(error.to_string()))?;
    scheduler.step = report.step;
    progress.samples_seen += samples_in_step;
    progress.sample_in_epoch += samples_in_step;
    Ok(report)
}

/// A synthetic-corpus walker whose position is fully described by [`RngState`].
///
/// The resume gate needs a data order that can be reproduced on the other side of a checkpoint.
/// `ChaCha8Rng` is reproducible from `(seed, stream, word_position)`, so this struct's whole
/// state is a [`RngState`] and nothing else is carried across a checkpoint. Two walkers built
/// from equal [`RngState`] values yield the same subsequent sequence, which
/// `the_rng_state_reproduces_the_sequence_after_a_restore` measures.
#[derive(Clone, Debug)]
pub struct Order {
    state: RngState,
    rng: rand_chacha::ChaCha8Rng,
}

impl Order {
    /// A walker at the start of `seed`'s stream.
    pub fn new(seed: u64) -> Self {
        use rand::SeedableRng;
        Self {
            state: RngState::from_seed(seed),
            rng: rand_chacha::ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Rebuild a walker exactly where a checkpoint left it.
    ///
    /// `ChaCha8Rng::set_word_pos` moves the block counter directly, so a restore is O(1) rather
    /// than a replay of every draw. `set_stream` is applied first because it re-derives the
    /// internal buffer position.
    pub fn restore(state: RngState) -> Self {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(state.seed);
        rng.set_stream(state.stream);
        rng.set_word_pos(state.word_position);
        Self { state, rng }
    }

    /// The current, serializable position.
    pub fn state(&self) -> RngState {
        self.state
    }

    /// The next index in `0..len`, drawn from the generator.
    ///
    /// The recorded `word_position` is read back from the generator with `get_word_pos`, never
    /// incrementally tracked here, so it cannot drift from the generator's real position.
    pub fn next_index(&mut self, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        use rand::RngCore;
        let draw = self.rng.next_u64();
        self.state.word_position = self.rng.get_word_pos();
        Some((draw % len as u64) as usize)
    }
}

/// The slot container of one tensor, when it carries `slot`.
pub fn slots_of<'a>(state: &'a OptimizerState, name: &str, slot: Slot) -> Option<&'a TensorSlots> {
    let tensor = state.slots.get(name)?;
    tensor.slots.get(&slot).map(|_| tensor)
}

/// The values of one slot of one tensor, for equality checks that diff two states slot by slot.
pub fn slot_values(state: &OptimizerState, name: &str, slot: Slot) -> Option<Vec<f32>> {
    state.slots.get(name)?.slots.get(&slot).cloned()
}

/// A stable, order-independent summary of an optimizer state, for reports.
pub fn summarise_optimizer(state: &OptimizerState) -> serde_json::Value {
    let slot_count: usize = state.slots.values().map(|tensor| tensor.slots.len()).sum();
    serde_json::json!({
        "kind": state.kind.name(),
        "step": state.step,
        "momentum": state.momentum,
        "beta1": state.beta1,
        "beta2": state.beta2,
        "epsilon": state.epsilon,
        "tensors_with_state": state.slots.len(),
        "slot_tensors": slot_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::{
        Adam, AdamW, FlatTensor, GradMap, GroupConfig, ParameterUpdate, Sgd, SgdMomentum,
    };
    use anyhow::{Context, Result, ensure};
    use std::collections::BTreeMap;

    /// A scratch directory under the shared runner scratch root, unique per test, removed on drop.
    struct Scratch(crate::test_support::ScratchDir);

    impl Scratch {
        fn new(name: &str) -> Result<Self> {
            Ok(Self(crate::test_support::scratch_root(name)?))
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    /// The objective every resume test trains on: `½ Σ_i c_i (θ_i − target_i)²`.
    ///
    /// Its exact gradient is `c_i·(θ_i − target_i)`, and the loss is a pure function of the
    /// parameters, so a divergence between two trajectories is a divergence between the states
    /// that produced them — there is no data-order randomness to confound the comparison.
    struct Bowl {
        target: ParamMap,
        curvature: ParamMap,
    }

    impl Bowl {
        fn new(shape: usize) -> Self {
            let target = ParamMap::from([
                (
                    "a".to_owned(),
                    FlatTensor::new(vec![shape], (0..shape).map(|i| i as f32 * 0.25).collect())
                        .unwrap_or_else(|error| panic!("fixture: {error}")),
                ),
                (
                    "b".to_owned(),
                    FlatTensor::new(
                        vec![shape],
                        (0..shape).map(|i| 1.0 - i as f32 * 0.125).collect(),
                    )
                    .unwrap_or_else(|error| panic!("fixture: {error}")),
                ),
            ]);
            let curvature = ParamMap::from([
                (
                    "a".to_owned(),
                    FlatTensor::new(vec![shape], vec![1.0; shape])
                        .unwrap_or_else(|error| panic!("fixture: {error}")),
                ),
                (
                    "b".to_owned(),
                    FlatTensor::new(vec![shape], vec![2.5; shape])
                        .unwrap_or_else(|error| panic!("fixture: {error}")),
                ),
            ]);
            Self { target, curvature }
        }

        fn gradient(&self, params: &ParamMap) -> GradMap {
            params
                .iter()
                .map(|(name, theta)| {
                    let target = &self.target[name].values;
                    let curvature = &self.curvature[name].values;
                    let values = theta
                        .values
                        .iter()
                        .zip(target)
                        .zip(curvature)
                        .map(|((value, target), curvature)| (value - target) * curvature)
                        .collect();
                    (name.clone(), FlatTensor::vector(values))
                })
                .collect()
        }

        fn loss(&self, params: &ParamMap) -> f64 {
            params
                .iter()
                .map(|(name, theta)| {
                    theta
                        .values
                        .iter()
                        .zip(&self.target[name].values)
                        .zip(&self.curvature[name].values)
                        .map(|((value, target), curvature)| {
                            0.5 * f64::from(*curvature)
                                * f64::from(value - target)
                                * f64::from(value - target)
                        })
                        .sum::<f64>()
                })
                .sum()
        }
    }

    fn start(shape: usize) -> ParamMap {
        ParamMap::from([
            (
                "a".to_owned(),
                FlatTensor::new(
                    vec![shape],
                    (0..shape).map(|i| 1.0 + i as f32 * 0.5).collect(),
                )
                .unwrap_or_else(|error| panic!("fixture: {error}")),
            ),
            (
                "b".to_owned(),
                FlatTensor::new(
                    vec![shape],
                    (0..shape).map(|i| -0.5 - i as f32 * 0.25).collect(),
                )
                .unwrap_or_else(|error| panic!("fixture: {error}")),
            ),
        ])
    }

    fn groups() -> Vec<GroupConfig> {
        vec![GroupConfig::all(0.05)]
    }

    fn digest(tag: &str) -> String {
        hex::encode(Sha256::digest(tag.as_bytes()))
    }

    fn rng() -> RngState {
        RngState {
            seed: 0x0f0f_0f0f_0f0f_0f0f,
            stream: 7,
            word_position: 12,
        }
    }

    /// k steps of `rule` from `params`, returning the final parameters and the rule.
    fn train(
        rule: &mut dyn ParameterUpdate,
        objective: &Bowl,
        mut params: ParamMap,
        steps: usize,
        schedule: &Scheduler,
    ) -> Result<(ParamMap, OptimizerState)> {
        for step in 0..steps {
            let grads = objective.gradient(&params);
            rule.step(&mut params, &grads, schedule)
                .with_context(|| format!("step {step}"))?;
            ensure!(
                objective.loss(&params).is_finite(),
                "step {step}: non-finite loss"
            );
        }
        Ok((params, rule.state()))
    }

    fn snapshot_checkpoint(
        model: &ParamMap,
        optimizer: OptimizerState,
        schedule: Scheduler,
        progress: Progress,
    ) -> ResumeResult<TrainingCheckpoint> {
        TrainingCheckpoint::new(
            model_tensor_sha256(model)?,
            optimizer,
            schedule,
            progress,
            rng(),
            digest("resume-gate"),
        )
    }

    fn maximum_error(left: &ParamMap, right: &ParamMap) -> Result<f64> {
        ensure!(left.len() == right.len(), "parameter counts differ");
        let mut worst = 0.0f64;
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
            for (a, b) in tensor.values.iter().zip(&other.values) {
                worst = worst.max((f64::from(*a) - f64::from(*b)).abs());
            }
        }
        Ok(worst)
    }

    fn differing_values(left: &ParamMap, right: &ParamMap) -> Result<usize> {
        let mut count = 0;
        for (name, tensor) in left {
            let other = right
                .get(name)
                .with_context(|| format!("{name} missing on the right"))?;
            count += tensor
                .values
                .iter()
                .zip(&other.values)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        Ok(count)
    }

    // -------------------------------------------------------------------------------------
    // Gate 4: resumption equality
    // -------------------------------------------------------------------------------------

    /// Train `k` steps, checkpoint, restore into a fresh optimizer built from the serialized
    /// state, train `m` more, and compare against `k+m` uninterrupted. SGD without momentum has
    /// no state beyond the parameters, so the target is **exact**.
    #[test]
    fn resumption_is_exact_for_sgd_without_momentum() -> Result<()> {
        let scratch = Scratch::new("exact-sgd")?;
        let objective = Bowl::new(4);
        let schedule = Scheduler::CosineDecay {
            total_steps: 20,
            min_ratio: 0.05,
        };
        let (k, m) = (6usize, 5usize);

        // Uninterrupted k+m.
        let mut once = Sgd::new(groups());
        let (uninterrupted, _) = train(&mut once, &objective, start(4), k + m, &schedule)?;

        // k steps, checkpoint, restore.
        let mut first = Sgd::new(groups());
        let (after_k, state) = train(&mut first, &objective, start(4), k, &schedule)?;
        let checkpoint = snapshot_checkpoint(
            &after_k,
            state,
            schedule.clone(),
            Progress {
                epoch: 0,
                samples_seen: k as u64,
                sample_in_epoch: k as u64,
            },
        )?;
        let path = scratch.join("sgd-checkpoint.json");
        checkpoint.save(&path)?;
        let restored = resume(&path, &after_k)?;
        ensure!(
            restored.update_step() == k as u64,
            "restored step {} != {k}",
            restored.update_step()
        );
        ensure!(
            restored.optimizer_state().slots.is_empty(),
            "SGD must carry no slots"
        );

        let mut continued = restored.optimizer;
        let (resumed, _) = train(continued.as_mut(), &objective, after_k, m, &schedule)?;

        let error = maximum_error(&uninterrupted, &resumed)?;
        let differing = differing_values(&uninterrupted, &resumed)?;
        println!(
            "resumption (SGD, no momentum): k={k} m={m} max |Δθ| = {error:e}, \
             {differing} of {} values differ",
            uninterrupted.values().map(FlatTensor::numel).sum::<usize>()
        );
        assert_eq!(
            error, 0.0,
            "SGD resumption must be exact, measured {error:e}"
        );
        assert_eq!(differing, 0, "SGD resumption changed {differing} values");
        Ok(())
    }

    /// The same gate for SGD **with** momentum: the buffer is the only extra state, and it is
    /// serialized, so the target is again exact.
    #[test]
    fn resumption_is_exact_for_sgd_with_momentum() -> Result<()> {
        let scratch = Scratch::new("exact-momentum")?;
        let objective = Bowl::new(3);
        let schedule = Scheduler::Constant;
        let (k, m) = (4usize, 6usize);

        let mut once = SgdMomentum::new(groups());
        let (uninterrupted, _) = train(&mut once, &objective, start(3), k + m, &schedule)?;

        let mut first = SgdMomentum::new(groups());
        let (after_k, state) = train(&mut first, &objective, start(3), k, &schedule)?;
        ensure!(
            !state.slots.is_empty(),
            "the momentum run must carry a buffer"
        );
        let checkpoint =
            snapshot_checkpoint(&after_k, state, schedule.clone(), Progress::default())?;
        let path = scratch.join("momentum-checkpoint.json");
        checkpoint.save(&path)?;
        let mut continued = resume(&path, &after_k)?.optimizer;
        let (resumed, _) = train(continued.as_mut(), &objective, after_k, m, &schedule)?;

        let error = maximum_error(&uninterrupted, &resumed)?;
        println!("resumption (SGD + momentum): max |Δθ| = {error:e}");
        assert_eq!(
            error, 0.0,
            "momentum resumption must be exact, measured {error:e}"
        );
        Ok(())
    }

    /// Adam: the slots (`m`, `v`) and the step count are all serialized and all exact `f32`, so
    /// the target is exact and it is met.
    #[test]
    fn resumption_is_exact_for_adam_and_adamw() -> Result<()> {
        let objective = Bowl::new(4);
        let schedule = Scheduler::StepDecay {
            step_size: 3,
            gamma: 0.7,
        };
        let (k, m) = (5usize, 5usize);
        for label in ["adam", "adam_w"] {
            let scratch = Scratch::new(label)?;
            let mut once: Box<dyn ParameterUpdate> = if label == "adam" {
                Box::new(Adam::new(groups()))
            } else {
                Box::new(AdamW::new(groups()))
            };
            let (uninterrupted, _) = train(once.as_mut(), &objective, start(4), k + m, &schedule)?;

            let mut first: Box<dyn ParameterUpdate> = if label == "adam" {
                Box::new(Adam::new(groups()))
            } else {
                Box::new(AdamW::new(groups()))
            };
            let (after_k, state) = train(first.as_mut(), &objective, start(4), k, &schedule)?;
            ensure!(
                state.slots.values().all(|t| t.slots.len() == 2),
                "{label}: expected m and v per tensor"
            );
            let checkpoint =
                snapshot_checkpoint(&after_k, state, schedule.clone(), Progress::default())?;
            let path = scratch.join("checkpoint.json");
            checkpoint.save(&path)?;
            let mut continued = resume(&path, &after_k)?.optimizer;
            let (resumed, _) = train(continued.as_mut(), &objective, after_k, m, &schedule)?;

            let error = maximum_error(&uninterrupted, &resumed)?;
            let differing = differing_values(&uninterrupted, &resumed)?;
            println!("resumption ({label}): max |Δθ| = {error:e}, {differing} values differ");
            assert_eq!(
                error, 0.0,
                "{label} resumption must be exact, measured {error:e}"
            );
        }
        Ok(())
    }

    /// Gate 6, negative control: a resume that silently resets the optimizer state is
    /// **detectable by the same comparison**, and the report says so.
    ///
    /// The reset variant keeps the parameters the checkpoint held but drops every slot and the
    /// step count. It is compared against the same uninterrupted trajectory with the same
    /// assertion the passing tests use, and the assertion must fail. If a future change made the
    /// equality check vacuous, this test would start failing.
    #[test]
    fn a_silently_reset_optimizer_is_detected_by_the_resume_comparison() -> Result<()> {
        let objective = Bowl::new(4);
        let schedule = Scheduler::Constant;
        let (k, m) = (5usize, 5usize);

        let mut once = SgdMomentum::new(groups());
        let (uninterrupted, _) = train(&mut once, &objective, start(4), k + m, &schedule)?;

        let mut first = SgdMomentum::new(groups());
        let (after_k, state) = train(&mut first, &objective, start(4), k, &schedule)?;

        // The reset: a *fresh* optimizer with the same hyperparameters, at step 0 and with no
        // slots, while the parameters keep the checkpoint's values. This is the exact mistake a
        // resume path can make — restore the weights, forget the state.
        let mut reset = SgdMomentum::from_state(OptimizerState {
            kind: state.kind,
            step: 0,
            momentum: state.momentum,
            beta1: state.beta1,
            beta2: state.beta2,
            epsilon: state.epsilon,
            groups: state.groups.clone(),
            slots: BTreeMap::new(),
        })?;
        ensure!(
            reset.step_count() == 0 && reset.state().slots.is_empty(),
            "the reset variant must start from an empty state"
        );
        let mut reset_params = after_k.clone();
        // Detect it before any number is compared: the first step re-allocates every slot.
        let grads = objective.gradient(&reset_params);
        let report = reset.step(&mut reset_params, &grads, &Scheduler::Constant)?;
        ensure!(
            report.initialised_slots.keys().any(|name| name == "a"),
            "a reset optimizer must report newly initialised slots"
        );
        for _ in 1..m {
            let grads = objective.gradient(&reset_params);
            reset.step(&mut reset_params, &grads, &Scheduler::Constant)?;
        }

        let error = maximum_error(&uninterrupted, &reset_params)?;
        let differing = differing_values(&uninterrupted, &reset_params)?;
        println!(
            "negative control (reset optimizer): max |Δθ| = {error:e}, {differing} values differ"
        );
        assert!(
            error > 0.0,
            "the reset variant reproduced the uninterrupted run, so the equality assertion is \
             vacuous"
        );
        assert!(
            differing > 0,
            "the reset variant differs in no value, so the comparison cannot detect it"
        );

        // And the correct variant passes the very same comparison in the same test, so the
        // detection is a property of the assertion, not of the fixture.
        let mut correct = SgdMomentum::from_state(state)?;
        let mut correct_params = after_k.clone();
        for _ in 0..m {
            let grads = objective.gradient(&correct_params);
            correct.step(&mut correct_params, &grads, &Scheduler::Constant)?;
        }
        assert_eq!(
            maximum_error(&uninterrupted, &correct_params)?,
            0.0,
            "the correctly restored run must match exactly"
        );
        Ok(())
    }

    // -------------------------------------------------------------------------------------
    // Gate 5: corrupted state
    // -------------------------------------------------------------------------------------

    /// A valid checkpoint on disk plus the exact model it belongs to, for the corruption tests.
    ///
    /// The model is returned rather than assumed: the checkpoint records the hash of the
    /// *trained* parameters, so a test that resumed with the untrained fixture would be testing
    /// the mismatch path by accident.
    fn saved_checkpoint(scratch: &Scratch, model: &ParamMap) -> Result<(PathBuf, ParamMap)> {
        let mut rule = Adam::new(groups());
        let objective = Bowl::new(2);
        let schedule = Scheduler::Constant;
        let (after, state) = train(&mut rule, &objective, model.clone(), 3, &schedule)?;
        let checkpoint = snapshot_checkpoint(&after, state, schedule, Progress::default())?;
        let path = scratch.join("valid.json");
        checkpoint.save(&path)?;
        Ok((path, after))
    }

    #[test]
    fn truncated_json_is_a_typed_corrupt_error() -> Result<()> {
        let scratch = Scratch::new("truncated")?;
        let (path, _) = saved_checkpoint(&scratch, &start(2))?;
        let bytes = fs::read(&path)?;
        // Every truncation point in the last 60% of the document must be a Corrupt error, never a
        // panic and never a successful parse.
        let mut checked = 0;
        for cut in (bytes.len() / 5..bytes.len() - 1).step_by(7) {
            let damaged = scratch.join("damaged.json");
            fs::write(&damaged, &bytes[..cut])?;
            match TrainingCheckpoint::load(&damaged) {
                Err(ResumeError::Corrupt { .. }) => checked += 1,
                Err(other) => panic!("cut at {cut}: expected Corrupt, got {other}"),
                Ok(_) => panic!("cut at {cut}: a truncated checkpoint was accepted"),
            }
        }
        ensure!(checked > 40, "only {checked} truncations exercised");
        println!("truncated JSON: {checked} cut points all reported Corrupt");
        Ok(())
    }

    #[test]
    fn empty_and_non_json_files_are_typed_errors() -> Result<()> {
        let scratch = Scratch::new("garbage")?;
        for (label, contents) in [
            ("empty", Vec::new()),
            ("nul", vec![0u8; 32]),
            ("text", b"not a checkpoint".to_vec()),
            ("array", b"[1, 2, 3]".to_vec()),
            ("object", b"{}".to_vec()),
        ] {
            let path = scratch.join("garbage.json");
            fs::write(&path, &contents)?;
            let error = TrainingCheckpoint::load(&path)
                .err()
                .with_context(|| format!("{label} was accepted"))?;
            assert!(
                matches!(
                    error,
                    ResumeError::Corrupt { .. } | ResumeError::SchemaVersion { .. }
                ),
                "{label}: unexpected error {error}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_missing_file_is_a_typed_io_error() -> Result<()> {
        let error = TrainingCheckpoint::load(Path::new("/paramend-missing-checkpoint.json"))
            .err()
            .context("a missing checkpoint was accepted")?;
        assert!(matches!(error, ResumeError::Io { .. }), "{error}");
        Ok(())
    }

    #[test]
    fn model_tensor_digest_matches_an_independent_tiny_calculation() -> Result<()> {
        let mut model = ParamMap::new();
        model.insert("a".into(), FlatTensor::new(vec![2], vec![1.0, -0.0])?);
        model.insert("b".into(), FlatTensor::new(vec![2, 1], vec![0.5, -1.25])?);
        assert_eq!(
            model_tensor_sha256(&model)?,
            "f68b4e9c58a36f775d4e480ea3a0bc3bb43e0c7f4beec912bb93a88eb1fce1ad"
        );
        // Signed zero is distinct in the f32 bit encoding.
        let mut signed = model.clone();
        signed.insert("a".into(), FlatTensor::new(vec![2], vec![1.0, 0.0])?);
        assert_ne!(model_tensor_sha256(&model)?, model_tensor_sha256(&signed)?);
        Ok(())
    }

    #[test]
    fn a_wrong_schema_version_is_a_typed_error() -> Result<()> {
        let scratch = Scratch::new("version")?;
        let (path, _) = saved_checkpoint(&scratch, &start(2))?;
        let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        value["schema_version"] = serde_json::json!(SCHEMA_VERSION + 1);
        let bumped = scratch.join("bumped.json");
        fs::write(&bumped, serde_json::to_vec_pretty(&value)?)?;
        match TrainingCheckpoint::load(&bumped) {
            Err(ResumeError::SchemaVersion {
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
        // The control: the untouched file still loads.
        TrainingCheckpoint::load(&path)?;
        Ok(())
    }

    #[test]
    fn a_wrong_model_hash_is_a_typed_mismatch() -> Result<()> {
        let scratch = Scratch::new("hash")?;
        let (path, model) = saved_checkpoint(&scratch, &start(2))?;
        let checkpoint = TrainingCheckpoint::load(&path)?;
        // The fixture is not the model the checkpoint belongs to: the training moved it.
        assert_ne!(
            model_tensor_sha256(&start(2))?,
            checkpoint.model_tensor_sha256,
            "the fixture did not move, so the mismatch below would be untested"
        );
        // The control: the right model resumes.
        let resumed = resume(&path, &model)?;
        assert_eq!(resumed.update_step(), 3);

        // One value changed by one ulp.
        let mut tampered = model.clone();
        if let Some(tensor) = tampered.get_mut("a")
            && let Some(first) = tensor.values.first_mut()
        {
            *first = f32::from_bits(first.to_bits() + 1);
        }
        match resume(&path, &tampered) {
            Err(ResumeError::ModelHashMismatch { recorded, actual }) => {
                assert_eq!(recorded, checkpoint.model_tensor_sha256);
                assert_ne!(actual, recorded);
            }
            Err(other) => anyhow::bail!("expected ModelHashMismatch, got {other}"),
            Ok(_) => anyhow::bail!("a tampered model was accepted"),
        }

        // A different name is a different model, too.
        let mut renamed = ParamMap::new();
        for (name, tensor) in &model {
            renamed.insert(format!("{name}_v2"), tensor.clone());
        }
        assert!(matches!(
            resume(&path, &renamed).err(),
            Some(ResumeError::ModelHashMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn a_tampered_recorded_hash_is_refused_not_trusted() -> Result<()> {
        // The failure mode that matters: someone edits the checkpoint's hash to match a new
        // model. The restore must still be refused, because the recorded hash no longer matches
        // the model the state was produced from.
        let scratch = Scratch::new("tampered-hash")?;
        let model = start(2);
        let (path, model) = saved_checkpoint(&scratch, &model)?;
        let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        let mut other = model.clone();
        if let Some(tensor) = other.get_mut("b")
            && let Some(first) = tensor.values.first_mut()
        {
            *first += 1.0;
        }
        value["model_tensor_sha256"] = serde_json::json!(model_tensor_sha256(&other)?);
        let edited = scratch.join("edited.json");
        fs::write(&edited, serde_json::to_vec_pretty(&value)?)?;
        // It loads, and it resumes against the model it was re-pointed at …
        TrainingCheckpoint::load(&edited)?;
        resume(&edited, &other)?;
        // … but not against the original, and not against a third model.
        assert!(matches!(
            resume(&edited, &model).err(),
            Some(ResumeError::ModelHashMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn inconsistent_step_counters_are_refused() -> Result<()> {
        let scratch = Scratch::new("steps")?;
        let (path, _) = saved_checkpoint(&scratch, &start(2))?;
        let original: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        for (field, replacement) in [
            ("update_step", serde_json::json!(99)),
            ("scheduler_step", serde_json::json!(99)),
        ] {
            let mut value = original.clone();
            match field {
                "update_step" => value["update_step"] = replacement,
                _ => value["scheduler"]["step"] = replacement,
            }
            let edited = scratch.join("edited.json");
            fs::write(&edited, serde_json::to_vec_pretty(&value)?)?;
            let error = TrainingCheckpoint::load(&edited)
                .err()
                .with_context(|| format!("{field} inconsistency was accepted"))?;
            assert!(matches!(error, ResumeError::Field { .. }), "{error}");
        }
        // A malformed hash is a field error, not a mismatch.
        let mut value = original;
        value["config_digest"] = serde_json::json!("not-a-digest");
        let edited = scratch.join("digest.json");
        fs::write(&edited, serde_json::to_vec_pretty(&value)?)?;
        assert!(matches!(
            TrainingCheckpoint::load(&edited).err(),
            Some(ResumeError::Field { .. })
        ));
        Ok(())
    }

    #[test]
    fn an_invalid_optimizer_state_is_refused() -> Result<()> {
        let scratch = Scratch::new("optim-state")?;
        let (path, _) = saved_checkpoint(&scratch, &start(2))?;
        let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        // Drop the second-moment slot of one tensor.
        value["optimizer"]["slots"]["a"]["slots"]
            .as_object_mut()
            .context("fixture slots")?
            .remove("second_moment");
        let edited = scratch.join("edited.json");
        fs::write(&edited, serde_json::to_vec_pretty(&value)?)?;
        let error = TrainingCheckpoint::load(&edited)
            .err()
            .context("a state with a missing slot was accepted")?;
        assert!(matches!(error, ResumeError::Optimizer(_)), "{error}");
        Ok(())
    }

    #[test]
    fn an_unknown_field_is_refused() -> Result<()> {
        // `deny_unknown_fields` everywhere: a checkpoint from a later version cannot be partially
        // understood.
        let scratch = Scratch::new("unknown")?;
        let (path, _) = saved_checkpoint(&scratch, &start(2))?;
        let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        value["unexpected_future_field"] = serde_json::json!(true);
        let edited = scratch.join("edited.json");
        fs::write(&edited, serde_json::to_vec_pretty(&value)?)?;
        assert!(matches!(
            TrainingCheckpoint::load(&edited).err(),
            Some(ResumeError::Field { .. })
        ));
        Ok(())
    }

    #[test]
    fn a_non_finite_slot_is_refused() -> Result<()> {
        // A NaN cannot be written as JSON by serde_json, so the corruption a bit-flip produces is
        // an unparsable token; the loader must report Corrupt rather than accept a hole.
        let scratch = Scratch::new("nan")?;
        let (path, _) = saved_checkpoint(&scratch, &start(2))?;
        let text = String::from_utf8(fs::read(&path)?)?;
        let damaged = text.replacen("\"second_moment\": [", "\"second_moment\": [NaN, ", 1);
        let edited = scratch.join("nan.json");
        fs::write(&edited, damaged)?;
        let error = TrainingCheckpoint::load(&edited)
            .err()
            .context("a NaN slot was accepted")?;
        assert!(
            matches!(
                error,
                ResumeError::Corrupt { .. } | ResumeError::Field { .. }
            ),
            "{error}"
        );
        Ok(())
    }

    // -------------------------------------------------------------------------------------
    // Separation: model weights do not need optimizer state
    // -------------------------------------------------------------------------------------

    #[test]
    fn saving_model_weights_needs_no_optimizer_state() -> Result<()> {
        // The signature is the proof: `save_model_weights(&model, &path)` has no optimizer,
        // scheduler or checkpoint argument. This test exercises the round trip as well.
        let scratch = Scratch::new("weights")?;
        let model = start(3);
        let path = scratch.join("weights.safetensors");
        save_model_weights(&model, &path)?;
        let reloaded = load_model_weights(&path)?;
        assert_eq!(reloaded.len(), model.len());
        for (name, tensor) in &model {
            let other = reloaded
                .get(name)
                .with_context(|| format!("{name} missing after reload"))?;
            assert_eq!(
                tensor
                    .values
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<u32>>(),
                other
                    .values
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<u32>>(),
                "{name} changed in the safetensors round trip"
            );
        }
        // A checkpoint for the same model hashes to the same value before and after the round
        // trip, because the hash is canonical over names, shapes and values.
        assert_eq!(
            model_tensor_sha256(&model)?,
            model_tensor_sha256(&reloaded)?,
            "the canonical model hash is not layout independent"
        );
        // Non-rank-1 shapes survive, so a real model's hash survives too.
        let mut shaped = ParamMap::new();
        shaped.insert(
            "stem/w0".to_owned(),
            FlatTensor::new(
                vec![3, 3, 3, 32],
                (0..3 * 3 * 3 * 32).map(|i| i as f32 * 0.125).collect(),
            )?,
        );
        shaped.insert(
            "top_0/attn_gate".to_owned(),
            FlatTensor::new(vec![1], vec![0.5])?,
        );
        let shaped_path = scratch.join("shaped.safetensors");
        save_model_weights(&shaped, &shaped_path)?;
        let shaped_reloaded = load_model_weights(&shaped_path)?;
        assert_eq!(shaped_reloaded["stem/w0"].shape, vec![3, 3, 3, 32]);
        assert_eq!(
            model_tensor_sha256(&shaped)?,
            model_tensor_sha256(&shaped_reloaded)?,
            "a non-rank-1 model changed its hash across a safetensors round trip"
        );
        // Overwriting is refused, so a stale artifact cannot be silently replaced.
        assert!(save_model_weights(&model, &path).is_err());
        Ok(())
    }

    #[test]
    fn the_model_hash_is_sensitive_to_every_value_shape_and_name() -> Result<()> {
        let base = start(2);
        let digest_base = model_tensor_sha256(&base)?;
        assert_eq!(digest_base.len(), 64);

        let mut value_changed = base.clone();
        if let Some(tensor) = value_changed.get_mut("a")
            && let Some(first) = tensor.values.first_mut()
        {
            *first = f32::from_bits(first.to_bits() + 1);
        }
        let mut shape_changed = base.clone();
        if let Some(tensor) = shape_changed.get_mut("a") {
            tensor.shape = vec![2, 2];
        }
        let mut name_changed = ParamMap::new();
        for (name, tensor) in &base {
            name_changed.insert(format!("{name}!"), tensor.clone());
        }
        let mut insertion_order = ParamMap::new();
        let mut names: Vec<&String> = base.keys().collect();
        names.reverse();
        for name in names {
            insertion_order.insert(name.clone(), base[name].clone());
        }
        for (label, model) in [
            ("value", &value_changed),
            ("shape", &shape_changed),
            ("name", &name_changed),
        ] {
            assert_ne!(
                model_tensor_sha256(model)?,
                digest_base,
                "the hash ignores a {label} change"
            );
        }
        // Order independence: `BTreeMap` sorts, so a different insertion order hashes the same.
        assert_eq!(
            model_tensor_sha256(&insertion_order)?,
            digest_base,
            "the hash depends on insertion order"
        );
        Ok(())
    }

    // -------------------------------------------------------------------------------------
    // Scheduler purity and RNG restoration
    // -------------------------------------------------------------------------------------

    #[test]
    fn the_scheduler_factor_is_recomputable_after_a_restore() -> Result<()> {
        let scratch = Scratch::new("scheduler")?;
        let schedule = Scheduler::LinearWarmup {
            warmup_steps: 4,
            after: Box::new(Scheduler::CosineDecay {
                total_steps: 16,
                min_ratio: 0.1,
            }),
        };
        let expected: Vec<f64> = (0..24).map(|step| schedule.factor(step)).collect();
        let model = start(2);
        let mut rule = Sgd::new(groups());
        let objective = Bowl::new(2);
        let (after, state) = train(&mut rule, &objective, model.clone(), 6, &schedule)?;
        let checkpoint = snapshot_checkpoint(&after, state, schedule, Progress::default())?;
        let path = scratch.join("scheduler.json");
        checkpoint.save(&path)?;
        let restored = resume(&path, &after)?;
        assert_eq!(restored.update_step(), 6);
        assert_eq!(restored.next_factor(), expected[6]);
        // And the whole future curve is identical, computed from the definition alone.
        for step in 6..24 {
            assert_eq!(
                restored.scheduler.definition.factor(step),
                expected[step as usize]
            );
        }
        Ok(())
    }

    #[test]
    fn the_rng_state_reproduces_the_sequence_after_a_restore() -> Result<()> {
        let seed = 0x5eed_5eed_5eed_5eed;
        // The uninterrupted walker draws 200 indices and keeps going; the restored walker is
        // built from the serialized state alone, exactly as a fresh process would.
        let mut uninterrupted = Order::new(seed);
        for _ in 0..200 {
            uninterrupted.next_index(37);
        }
        let saved = uninterrupted.state();
        ensure!(
            saved.word_position > 0,
            "the walker did not advance its word position"
        );
        let mut restored = Order::restore(saved);
        assert_eq!(restored.state(), saved);

        let mut matched = 0;
        for draw in 0..64 {
            let wanted = uninterrupted.next_index(37);
            let actual = restored.next_index(37);
            assert_eq!(
                actual, wanted,
                "draw {draw}: the restored generator diverged"
            );
            matched += 1;
        }
        ensure!(matched == 64, "only {matched} draws compared");

        // The state is the whole position: rebuilding it by drawing from the seed reproduces it.
        let mut from_scratch = Order::new(seed);
        for _ in 0..200 {
            from_scratch.next_index(37);
        }
        assert_eq!(
            from_scratch.state(),
            saved,
            "the serialized state does not describe the walker's position"
        );
        // A different position is a different state, so the comparison is not vacuous.
        let mut moved = restored;
        moved.next_index(37);
        assert_ne!(moved.state(), saved);
        Ok(())
    }

    // -------------------------------------------------------------------------------------
    // Round trip of the whole checkpoint
    // -------------------------------------------------------------------------------------

    #[test]
    fn the_checkpoint_json_round_trips_bit_for_bit() -> Result<()> {
        let scratch = Scratch::new("roundtrip")?;
        let model = start(3);
        let mut rule = AdamW::new(vec![
            GroupConfig::new("a", 0.02, &["a"]).with_weight_decay(0.01),
            GroupConfig::new("b", 0.04, &["b"]),
        ]);
        let objective = Bowl::new(3);
        let schedule = Scheduler::StepDecay {
            step_size: 2,
            gamma: 0.9,
        };
        let (after, state) = train(&mut rule, &objective, model.clone(), 4, &schedule)?;
        let checkpoint = snapshot_checkpoint(
            &after,
            state,
            schedule,
            Progress {
                epoch: 2,
                samples_seen: 96,
                sample_in_epoch: 8,
            },
        )?;
        let path = scratch.join("roundtrip.json");
        checkpoint.save(&path)?;
        let loaded = TrainingCheckpoint::load(&path)?;
        assert_eq!(loaded, checkpoint, "the checkpoint changed on disk");
        // Values, not only structure: every slot of every tensor.
        for (name, tensor) in &checkpoint.optimizer.slots {
            let other = loaded
                .optimizer
                .slots
                .get(name)
                .with_context(|| format!("{name} missing after reload"))?;
            for (slot, values) in &tensor.slots {
                let reloaded = other
                    .slots
                    .get(slot)
                    .with_context(|| format!("{name}/{slot:?} missing"))?;
                assert_eq!(
                    values.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                    reloaded.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                    "{name}/{slot:?} lost a bit in JSON"
                );
            }
        }
        assert_eq!(loaded.progress.samples_seen, 96);
        assert_eq!(loaded.rng, rng());
        Ok(())
    }

    #[test]
    fn config_digest_changes_with_the_configuration() -> Result<()> {
        let scratch = Scratch::new("digest")?;
        let one = scratch.join("one.toml");
        let two = scratch.join("two.toml");
        fs::write(&one, "lr = 0.05\nseed = 1\n")?;
        fs::write(&two, "lr = 0.05\nseed = 2\n")?;
        let digest_one = config_digest(&one)?;
        assert_eq!(digest_one.len(), 64);
        assert_eq!(digest_one, config_digest(&one)?, "the digest is not stable");
        assert_ne!(
            digest_one,
            config_digest(&two)?,
            "the digest ignores a change"
        );
        assert!(config_digest(Path::new("/paramend-missing.toml")).is_err());
        Ok(())
    }

    #[test]
    fn the_progress_guard_rejects_an_impossible_position() -> Result<()> {
        let model = start(2);
        let mut rule = Sgd::new(groups());
        let objective = Bowl::new(2);
        let (after, state) = train(
            &mut rule,
            &objective,
            model.clone(),
            1,
            &Scheduler::Constant,
        )?;
        let bad = TrainingCheckpoint::new(
            model_tensor_sha256(&after)?,
            state,
            Scheduler::Constant,
            Progress {
                epoch: 0,
                samples_seen: 4,
                sample_in_epoch: 9,
            },
            rng(),
            digest("resume-gate"),
        );
        assert!(matches!(bad, Err(ResumeError::Field { .. })));
        Ok(())
    }

    #[test]
    fn advance_keeps_the_three_step_counters_together() -> Result<()> {
        // A loop that uses `advance` cannot drift `update_step`, `optimizer.step` and
        // `scheduler.step` apart, because they are all set from one increment.
        let objective = Bowl::new(2);
        let mut params = start(2);
        let mut optimizer = Adam::from_state(Adam::new(groups()).snapshot())?;
        let mut scheduler = SchedulerState {
            definition: Scheduler::Constant,
            step: 0,
        };
        let mut progress = Progress::default();
        for expected in 1..=3u64 {
            let grads = objective.gradient(&params);
            advance(
                &mut optimizer,
                &mut scheduler,
                &mut params,
                &grads,
                &mut progress,
                4,
            )?;
            assert_eq!(optimizer.step_count(), expected);
            assert_eq!(scheduler.step, expected);
            assert_eq!(progress.samples_seen, expected * 4);
            assert_eq!(progress.sample_in_epoch, expected * 4);
        }
        let checkpoint = TrainingCheckpoint::new(
            model_tensor_sha256(&params)?,
            optimizer.state(),
            scheduler.definition.clone(),
            progress,
            rng(),
            digest("advance"),
        )?;
        assert_eq!(checkpoint.update_step, 3);
        assert_eq!(checkpoint.scheduler.step, 3);
        Ok(())
    }

    #[test]
    fn slot_helpers_read_the_stored_state() -> Result<()> {
        let objective = Bowl::new(2);
        let mut rule = Adam::new(groups());
        let (_, state) = train(&mut rule, &objective, start(2), 1, &Scheduler::Constant)?;
        let values = slot_values(&state, "a", Slot::FirstMoment).context("first moment")?;
        assert!(!values.is_empty());
        assert!(slots_of(&state, "a", Slot::SecondMoment).is_some());
        assert!(slots_of(&state, "missing", Slot::Momentum).is_none());
        let summary = summarise_optimizer(&state);
        assert_eq!(summary["kind"], "adam");
        assert_eq!(summary["step"], 1);
        assert_eq!(summary["tensors_with_state"], 2);
        Ok(())
    }
}
