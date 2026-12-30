//! Paramend: train, evaluate, specialize and deploy compact multifaceted neural networks.
//!
//! Paramend takes a compact pretrained model — currently [Cactus Compute
//! Mirage](https://huggingface.co/Cactus-Compute/mirage) — and lets you train a supported
//! capability on your own data, measure whether the training helped, export an independently
//! runnable artifact, and keep a record of what you did.
//!
//! # What actually works today
//!
//! This is an alpha. The honest scope is narrow and is stated here rather than discovered later:
//!
//! | Capability | State |
//! |---|---|
//! | Class-agnostic localization on your own annotated images | Supported, CPU, verified |
//! | Fixed-vocabulary class-aware detection | Supported, two classes verified |
//! | Frozen-encoder training | **Default and recommended** |
//! | Selective encoder training (one named late group) | Supported on CPU; no measured quality gain |
//! | Exact checkpoint resume | Verified for the configurations tested |
//! | FP32 ONNX export and independent inference | Verified on Linux x86-64 CPU |
//! | Complete-image OCR | Supported native and independent ONNX inference |
//! | Semantic decoding, grounded records, masks, forms | Connected FP32 CPU inference; bounded reference evidence — see [`perception`] |
//!
//! Everything else is unverified. In particular there is no GPU training claim, no full-encoder
//! backward claim, no cross-platform runtime claim beyond Linux x86-64, and no quality claim
//! about Mirage's unused heads.
//!
//! # The typical workflow
//!
//! ```no_run
//! use std::path::Path;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // 1. Validate the configuration and data BEFORE spending compute.
//! let config = paramend::training::Config::load(Path::new("train.toml"))?;
//! config.validate()?;
//! let manifest = paramend::training::validate_dataset(&config)?;
//! println!("{} records validated", manifest.records.len());
//!
//! // 2. Train. Frozen-encoder is the default strategy.
//! let run = paramend::training::train(config, None)?;
//!
//! // 3. Evaluate the checkpoint you would deploy.
//! paramend::training::evaluate_checkpoint(
//!     Path::new("train.toml"),
//!     &run.join("checkpoints/state-step000750.json"),
//!     &run.join("evaluation.json"),
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! # Design principles
//!
//! **Fail closed.** A checkpoint hash mismatch, a split that leaks a group, a box outside its
//! declared image, an encoder rate not below the head rate — each is a typed error before any
//! compute is spent. The alternative, a run that silently trains on the wrong weights, produces
//! a number nobody can trust and no way to notice.
//!
//! **Two artifacts, never one.** Deployable weights and resumable training state are written
//! separately ([`resume`], [`training_state`]). The weights file has no optimizer state in its
//! signature, so optimizer state cannot leak into a deployment bundle, and resume cannot be
//! confused with deployment.
//!
//! **Conventions are documented where they are implemented.** Boxes are half-open in
//! original-image pixels. Preprocessing letterboxes at the top-left and pads without centring,
//! so the inverse map is a scale plus an offset. AP uses 101-sample interpolation with a stated
//! tie order. Each of those has a reasonable alternative, and the two differ in the fourth
//! decimal, so the choice is written down and pinned by a test rather than left to whoever reads
//! the code next.
//!
//! tolerances, the controls and the failed cases alongside the passing ones. A limitation that
//! is written down is a known boundary; one that is quietly dropped becomes a later defect.
//!
//! # Feature flags
//!
//! - `default = ["cpu", "study"]`
//! - `cpu` — the pure-Rust `burn-ndarray` backend. Always compiled; the feature exists so
//!   `default` reads truthfully.
//! - `study` — training runs, the experiment-lifecycle database and stale-run recovery. This
//!   pulls `rusqlite`, and therefore a C toolchain. A consumer of the model layer alone can
//!   turn it off:
//!
//!   ```toml
//!   paramend = { version = "0.1", default-features = false, features = ["cpu"] }
//!   ```
//!
//! - `gpu-wgpu` — the wgpu backend, off by default. Every GPU measurement in the research
//!   record used it, and none of them produced a supported training result.
//!
//! # Where to start
//!
//! - [`pipeline`] — decoded image in, structured detections in original-image pixels out. Most
//!   callers want this.
//! - [`training`] — configuration-driven training on your own annotated images.
//! - [`encoder`], [`neck`], [`detection`] — the model internals, for a caller assembling its own
//!   objective.
//! - [`export`] and [`resume`] — the artifact layer.
//! - [`hpo`], [`optim`], [`batch`] — model-independent building blocks usable on their own.
//!
//! The crate has no image-decoding dependency by design: [`pipeline`] takes already-decoded RGB
//! bytes, so file format handling stays at the edge and the library works from a test, a service
//! or a browser without pulling a decoder.
//!
//! # Stability
//!
//! The API is evolving. Items marked in their own documentation as experimental may change
//! between alpha releases; the serialized formats (dataset manifests, configurations, training
//! state, export packages) are versioned and a version this build does not know is refused
//! rather than guessed at.
//
// The staged encoder report is a large `serde_json::json!` literal; the default
// macro recursion limit (128) is not enough, so raise it crate-wide.
#![recursion_limit = "256"]
// Documentation is part of the public contract, not a nicety: an undocumented public item is an
// API nobody can safely call. Enforced so a new `pub` item cannot land without its documentation.
#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]
#![warn(rustdoc::private_intra_doc_links)]
/// Training-only auxiliary autoregressive sequence supervision for the reader.
pub mod aux_sequence;
pub mod batch;
mod bench;
mod body;
mod checkpoint;
// Public so examples that `#[path]`-include a library module can resolve
// `crate::clock::Instant`; not part of the stable API surface.
#[doc(hidden)]
pub mod clock;
mod config;
pub mod ctc;
mod data;
pub mod deployment_eval;
pub mod depthwise_wgrad;
pub mod detection;
pub mod detection_metrics;
pub mod encoder;
pub mod export;
mod hconvglu;
mod hconvglu_fused;
pub mod hpo;
pub mod region_classifier;
// The SQLite-backed experiment lifecycle.
#[cfg(feature = "study")]
mod lifecycle;
pub mod mask;
pub mod mask_geometry;
mod model;
mod native;
pub mod neck;
pub mod ocr_pipeline;
pub mod training;
pub mod training_state;
pub use ocr_pipeline::{Crop, OcrError, OcrPipeline, OcrReading, OcrText, PixelRect};
pub mod compact;
pub mod forms;
pub mod optim;
pub mod perception;
pub mod pipeline;
mod preprocess;
pub mod reader;
pub mod resume;
pub mod segment;
pub mod semantic;
pub mod semantic_decoder;
// Capability-declared specialist artifacts derived from the canonical archive.
pub mod specialist;
// Consumed only by `train.rs`, so it travels with the study layer.
#[cfg(feature = "study")]
mod source;
mod stem;
mod threshold;
// The study-layer training entry point.
#[cfg(feature = "study")]
mod train;
mod train_native;
pub use bench::Options as BenchmarkOptions;
pub use body::{
    BodyParams, KEYS as BODY_KEYS, body_block as mirage_body_block,
    body_block_with_selector as mirage_body_block_with_selector, verify as verify_body_block,
};
pub use config::Config;
pub use data::{Features as FeatureDataset, Metrics, Predictions, Sample as FeatureSample};
pub use detection::{
    BoxKind, BoxTarget, DetectedBox, DetectionConfig, DetectionError, DetectionLossParts,
    DetectionMetrics, DetectionResult, DetectionTargets, GridBox, KindMetrics, boxes_to_grid,
    decode as decode_detections, decode_with_confidence, detection_loss,
    encode_targets as encode_detection_targets, evaluate as evaluate_detection,
    intersection_over_union,
};
pub use encoder::{Encoder, TrainableGroups, spatial_mask};
// selector below and reachable at the same level, so a caller selecting implementations names one
// path: `paramend::{HconvGluKernel, DwconvKernel}`. `DwconvKernel::Control` is the default on a
// CPU backend because the gather form is a measured regression there; `Gather` is the target on
// GPU. The selector is a value carried by each `Encoder` (hoisted tap indices per geometry), never
// a global cache. Re-exported here rather than left at `encoder::` so the two selectors are
// discoverable together — `stem` is a private module, so without this line the type would only be
// reachable through a path a consumer has to guess.
pub use stem::{
    DWCONV_CPU_DEFAULT, DWCONV_KERNEL_ENV, DwconvKernel, DwconvSelector, dwconv_bias_selected,
    dwconv_selected,
};
// etc.); these re-exports exist so a consumer training in a loop does not have to name six
// module paths. Nothing here is required by the model, the encoder or the CLI — a caller that
// only runs a forward pass needs none of it.
pub use batch::{
    BatchError, BatchNeckOutput, BatchResult, GradientAccumulator, Reduction, ReductionSpec,
    ReductionSummary, Throughput, batch_detection_loss, batch_neck, batch_neck_head,
    batch_raw_head, measure_throughput, reduce_sample_losses, stack_images, stack_targets,
};
pub use ctc::{CtcTargets, ctc_loss, ctc_loss_backward};
pub use export::{ExportConfig, ExportOutcome, export_neck_head};
pub use hconvglu::{
    HconvParams as HconvParameters, WalshOrder, band as hconv_band, hadamard as walsh_hadamard,
    hadamard_transform, hconvglu as hconv_glu, hconvglu_stable as hconv_glu_stable,
    sequency_permutation, sigmoid_stable, tanh_gelu as hconv_tanh_gelu,
    tanh_gelu_stable as hconv_tanh_gelu_stable, walsh_sequency, walsh_transform,
};
// untouched numerical control and is never bypassed: `HconvKernel::Control` still runs it at both
// parity at both sites. The selector is a value carried by each `Encoder` (one hoisted
// `GatherIndex` per model geometry per device), never a global cache.
pub use hconvglu_fused::KERNEL_ENV as HCONV_KERNEL_ENV;
pub use hconvglu_fused::{
    BandKernel as HconvFusedBandKernel, GatherIndex as HconvGatherIndex,
    HconvHost as HconvHostReference, HconvKernel as HconvGluKernel, HconvSelector,
    band_gather as hconv_band_gather, band_gather_pair as hconv_band_gather_pair,
    hconvglu_fused as hconv_glu_fused,
};
// `study` gates the SQLite-backed experiment lifecycle: `rusqlite` -> `libsqlite3-sys` -> a C
// toolchain. Gating the three modules is sufficient — `train.rs:19` and `lifecycle.rs:16` name
// `rusqlite` unconditionally but are only compiled when their `mod` declaration is compiled, so
// no attribute inside those files is needed. `source` is gated with them because `train.rs:77` is
// its only consumer. With `--no-default-features` a consumer still gets the complete CPU model
// layer; see the developer API guide §2 and §6.
#[cfg(feature = "study")]
pub use lifecycle::{
    RecoverOptions as RecoveryOptions, RecoveryReport, Status as RunStatus, run_status,
    verify_artifacts,
};
pub use neck::{
    HEAD_CHANNELS as DETECTION_CHANNELS, NeckParams, head as mirage_detection_head,
    neck as mirage_neck, raw_head,
};
pub use optim::{
    Adam, AdamW, ClipConfig, GroupConfig, OptimError, OptimResult, OptimizerState, ParamMap,
    ParameterUpdate, Scheduler, Sgd, SgdMomentum, UpdateReport,
};
pub use preprocess::{
    CANVAS as PREPROCESS_CANVAS, Errors as PreprocessErrors, Geometry as PreprocessGeometry,
    Letterbox as PreprocessLetterbox, Mode as PreprocessMode, TOLERANCES as PREPROCESS_TOLERANCES,
    geometry as preprocess_geometry, letterbox as preprocess_letterbox,
    normalize as normalize_pixel, python_round, resize_rgb as resize_rgb_bilinear,
};
pub use training_state::{
    BackendIdentity, DatasetIdentity, LifecycleError, ModelIdentity, Restored, SourceRevision,
    TrainableIdentity, TrainingConfig, TrainingState, WeightsReference, resume as resume_lifecycle,
    source_revision, trainable_tensor_sha256,
};
// crate still has no image dependency; decoding stays at the edge. These re-exports are the
// names a caller actually types (`paramend::Detector`, `paramend::Inference`, ...); the
// types are also reachable as `paramend::pipeline::*` without them.
pub use forms::FormField;
pub use perception::{DescribeOptions, Mirage, PerceptionResult};
pub use pipeline::{
    Detection, Detector, Frame, InferConfig, Inference, PipelineError, PipelineResult,
    Preprocessed, letterbox_at,
};
pub use resume::{ResumeError, ResumeResult, TrainingCheckpoint};
use std::path::{Path, PathBuf};
pub use stem::{
    EPS as STEM_EPS, StemParams, cnorm as stem_cnorm, conv3 as stem_conv3, dwconv as stem_dwconv,
    dwconv_bias as stem_dwconv_bias, pw as stem_pw, rms_unit as stem_rms_unit, stem as mirage_stem,
    stem_stages, stem_stages_observed, valid_mask as stem_valid_mask, zc_norm as stem_zc_norm,
};
pub use threshold::{
    Objective as ThresholdObjective, Parameters as ThresholdParameters, Report as ThresholdReport,
    Request as ThresholdRequest, objective_names as threshold_objectives,
    validate_objective as validate_threshold_objective,
};
#[cfg(feature = "study")]
pub use train::Summary as RunSummary;
pub use train_native::verify as verify_native_training;
/// Operation categories with the original contextual error preserved as source.
///
/// Every variant keeps the path, run or fixture it was operating on, so a failure message says
/// which file was wrong rather than only what kind of thing went wrong.
///
/// # Handling
///
/// ```no_run
/// use std::path::Path;
///
/// match paramend::load_config(Path::new("train.toml")) {
///     Ok(config) => println!("loaded"),
///     // A missing or malformed configuration is a distinct variant, so a caller can retry on
///     // one and give up on the other.
///     Err(paramend::Error::Configuration { path, source }) => {
///         eprintln!("config {} is unusable: {source}", path.display())
///     }
///     Err(other) => eprintln!("unexpected: {other}"),
/// }
/// ```
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("configuration {path}: {source}")]
    /// A configuration file could not be loaded or failed validation.
    Configuration {
        /// The filesystem path involved.
        path: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("feature dataset {path}: {source}")]
    /// A dataset manifest failed validation: a hash, a decode, a dimension, a box bound, or a split-isolation rule.
    Dataset {
        /// The filesystem path involved.
        path: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("training failed: {source}")]
    /// A training run failed after it started.
    Training {
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("evaluation {run}: {source}")]
    /// A completed run could not be evaluated.
    Evaluation {
        /// Path to the run directory.
        run: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("checkpoint {path}: {source}")]
    /// A safetensors checkpoint could not be inspected.
    Checkpoint {
        /// The filesystem path involved.
        path: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("benchmark output {output}: {source}")]
    /// The head benchmark could not be written.
    Benchmark {
        /// Path the artifact would have been written to.
        output: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("native stem fixture {fixture}, checkpoint {checkpoint}: {source}")]
    /// The stem parity check could not run or could not read its fixture.
    NativeStem {
        /// Path to the reference fixture.
        fixture: PathBuf,
        /// Path to the checkpoint file.
        checkpoint: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("preprocessing parity fixture {fixture}, dataset {dataset}: {source}")]
    /// The preprocessing parity check could not run, or its fixture did not match the frozen dataset hashes.
    Preprocessing {
        /// Path to the reference fixture.
        fixture: PathBuf,
        /// Path to the dataset manifest.
        dataset: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("body fixture {fixture}, checkpoint {checkpoint}: {source}")]
    /// The body-block parity check could not run or could not read its fixture.
    Body {
        /// Path to the reference fixture.
        fixture: PathBuf,
        /// Path to the checkpoint file.
        checkpoint: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("hconvglu fixture {fixture}, checkpoint {checkpoint}: {source}")]
    /// The HConvGLU parity check could not run or could not read its fixture.
    Hconvglu {
        /// Path to the reference fixture.
        fixture: PathBuf,
        /// Path to the checkpoint file.
        checkpoint: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("threshold selection run {run} objective {objective}: {source}")]
    /// Operating-point selection failed, usually because the run has no saved validation predictions or is not a binary run.
    Threshold {
        /// Path to the run directory.
        run: PathBuf,
        /// The selection objective that was requested.
        objective: String,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
    #[error("lifecycle database {db}: {source}")]
    /// The experiment-lifecycle database could not be read or written.
    Lifecycle {
        /// Path to the lifecycle database.
        db: PathBuf,
        #[source]
        /// The underlying error, preserved rather than flattened.
        source: anyhow::Error,
    },
}
/// Load and validate a versioned training configuration.
pub fn load_config(path: &Path) -> Result<Config, Error> {
    Config::load(path).map_err(|source| Error::Configuration {
        path: path.to_owned(),
        source,
    })
}
/// Train a head and return its immutable run directory.
#[cfg(feature = "study")]
pub fn train(config: Config) -> Result<PathBuf, Error> {
    train::train(config).map_err(|source| Error::Training { source })
}
/// Reload a completed checkpoint and evaluate the declared validation split.
#[cfg(feature = "study")]
pub fn evaluate(run: &Path) -> Result<Metrics, Error> {
    train::evaluate(run).map_err(|source| Error::Evaluation {
        run: run.to_owned(),
        source,
    })
}
/// Validate features, split isolation, eligibility, and all declared source hashes.
pub fn validate_features(path: &Path) -> Result<FeatureDataset, Error> {
    data::Features::load(path).map_err(|source| Error::Dataset {
        path: path.to_owned(),
        source,
    })
}
/// Return validated feature metadata.
pub fn inspect_features(path: &Path) -> Result<serde_json::Value, Error> {
    let d = validate_features(path)?;
    let digest = data::file_hash(path).map_err(|source| Error::Dataset {
        path: path.to_owned(),
        source,
    })?;
    Ok(
        serde_json::json!({"classes":d.classes,"feature_dim":d.feature_dim,"samples":d.samples.len(),"sha256":digest}),
    )
}
/// Inspect a safetensors checkpoint without executing model code.
pub fn inspect_checkpoint(path: &Path, output: Option<&Path>) -> Result<serde_json::Value, Error> {
    checkpoint::inspect(path, output).map_err(|source| Error::Checkpoint {
        path: path.to_owned(),
        source,
    })
}
/// Benchmark cached fullbatch SGD with separate warmup and measured repetitions.
pub fn benchmark_head(options: BenchmarkOptions) -> Result<serde_json::Value, Error> {
    let output = options.output.clone();
    bench::run(options).map_err(|source| Error::Benchmark { output, source })
}
/// Verify the original Mirage stem against an independent numerical fixture.
pub fn verify_native_stem(
    fixture: &Path,
    checkpoint: &Path,
    output: &Path,
) -> Result<serde_json::Value, Error> {
    native::verify(fixture, checkpoint, output).map_err(|source| Error::NativeStem {
        fixture: fixture.to_owned(),
        checkpoint: checkpoint.to_owned(),
        source,
    })
}
/// Verify `Mirage.letterbox` preprocessing against a pinned-reference fixture.
///
/// Fails closed: the fixture's checkpoint, reference and dataset hashes must
/// match `datasets/mirage-frozen-v1.json` before any number is trusted.
pub fn verify_preprocessing(
    fixture: &Path,
    dataset: &Path,
    output: &Path,
) -> Result<serde_json::Value, Error> {
    preprocess::verify(fixture, dataset, output).map_err(|source| Error::Preprocessing {
        fixture: fixture.to_owned(),
        dataset: dataset.to_owned(),
        source,
    })
}
/// Train a differentiable subnetwork of real Mirage parameters and record the evidence.
///
/// Supervised stem training: proves gradients reach genuine pretrained tensors and that
/// an optimizer updates them. It is not a downstream-quality or fine-tune claim.
pub fn train_native_subnetwork(
    fixture: &Path,
    checkpoint: &Path,
    output: &Path,
    epochs: usize,
    learning_rate: f64,
) -> Result<serde_json::Value, Error> {
    train_native::verify(fixture, checkpoint, output, epochs, learning_rate).map_err(|source| {
        Error::Training {
            source: source.context("native subnetwork training"),
        }
    })
}
/// Verify one complete Mirage body block against the pinned-reference fixture.
///
/// One block only: no multi-block stack, no attention and no encoder claim.
pub fn verify_body(
    fixture: &Path,
    checkpoint: &Path,
    output: &Path,
    natural_walsh: bool,
) -> Result<serde_json::Value, Error> {
    let order = if natural_walsh {
        WalshOrder::Natural
    } else {
        WalshOrder::Sequency
    };
    body::verify(fixture, checkpoint, output, order).map_err(|source| Error::Body {
        fixture: fixture.to_owned(),
        checkpoint: checkpoint.to_owned(),
        source,
    })
}
/// Verify the complete Mirage stem against the pinned-reference fixture.
///
/// Stem parity only: no body block, no attention and no encoder claim.
pub fn verify_stem(
    fixture: &Path,
    checkpoint: &Path,
    output: &Path,
) -> Result<serde_json::Value, Error> {
    stem::verify(fixture, checkpoint, output).map_err(|source| Error::NativeStem {
        fixture: fixture.to_owned(),
        checkpoint: checkpoint.to_owned(),
        source,
    })
}
/// Verify Mirage HConvGLU (Walsh transform, banded channel filters, tanh-GELU).
///
/// Operator parity only: this does not imply body-block, encoder or training support.
pub fn verify_hconvglu(
    fixture: &Path,
    checkpoint: &Path,
    output: &Path,
) -> Result<serde_json::Value, Error> {
    hconvglu::verify(fixture, checkpoint, output).map_err(|source| Error::Hconvglu {
        fixture: fixture.to_owned(),
        checkpoint: checkpoint.to_owned(),
        source,
    })
}
/// Select an operating point from a run's SAVED validation predictions.
///
/// Reads only `validation_predictions.json`/`predictions.json`; never retrains
/// and never reads the `test` split. Binary runs only (`classes == 2`,
/// positive class index 1); multiclass runs are a typed error.
pub fn select_threshold(request: ThresholdRequest) -> Result<ThresholdReport, Error> {
    let objective = request.objective.name().to_owned();
    let run = request.run.clone();
    threshold::select(request).map_err(|source| Error::Threshold {
        run,
        objective,
        source,
    })
}
/// Recover stale `RUNNING` rows as `INTERRUPTED`. Preserves every row.
#[cfg(feature = "study")]
pub fn recover_stale_runs(options: &RecoveryOptions) -> Result<RecoveryReport, Error> {
    lifecycle::recover(options).map_err(|source| Error::Lifecycle {
        db: options.db.clone(),
        source,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_config_has_typed_context() {
        let error = load_config(Path::new("/paramend-missing-config.toml"));
        assert!(matches!(error, Err(Error::Configuration { .. })));
    }
    #[test]
    fn missing_dataset_has_typed_context() {
        let error = validate_features(Path::new("/paramend-missing-data.json"));
        assert!(matches!(error, Err(Error::Dataset { .. })));
    }
    #[test]
    fn missing_run_has_typed_threshold_context() {
        let error = select_threshold(ThresholdRequest {
            run: PathBuf::from("/paramend-missing-run"),
            objective: ThresholdObjective::MaxF1,
            parameters: ThresholdParameters::default(),
            output: None,
            curve_stride: None,
        });
        match error {
            Err(Error::Threshold { run, objective, .. }) => {
                assert_eq!(run, PathBuf::from("/paramend-missing-run"));
                assert_eq!(objective, "max-f1");
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    #[cfg(feature = "study")]
    #[test]
    fn recover_missing_database_has_typed_context() {
        let error = recover_stale_runs(&RecoveryOptions {
            db: PathBuf::from("/paramend-missing-db/experiments.sqlite"),
            older_than_seconds: 60,
            dry_run: true,
        });
        assert!(matches!(error, Err(Error::Lifecycle { .. })));
    }
}

#[cfg(test)]
mod test_support;

/// Synchronous CPU inference measurements.
pub mod inference_profile;

/// Supervised original-model tasks and frozen feature preparation.
pub mod supervision;
