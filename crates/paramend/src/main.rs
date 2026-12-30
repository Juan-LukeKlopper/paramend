// Licence notice: the canonical Huffman single-bit walk in this PNG/DEFLATE
// decoder follows zlib contrib/puff/puff.c version 2.3 (zlib 1.3.1;
// SHA-256 5b9d75aeb5baf3575415bc6ade3f2a02e50b6b971b3f8b4fda2b03543bc6e52f;
// Copyright (C) 2002-2013 Mark Adler). Zlib license; see LICENSES/Zlib.txt
// and THIRD_PARTY_NOTICES.md. Changes: rewritten in Rust with checked
// bounds and typed errors. Retained conservatively pending confirmation that
// the implementation is independent.
use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use paramend::{ThresholdObjective, ThresholdParameters};
use std::{fs, io::Write, path::PathBuf, str::FromStr};
#[derive(Parser)]
#[command(
    name = "paramend",
    version,
    about = "Train, evaluate and deploy compact Mirage models"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Compose original specialist weights without running evaluation.
    ComposeSupervision {
        #[arg(long)]
        config: PathBuf,
        /// Trained state. Omit with `--zero-update` to compose the initial selection.
        #[arg(long, required_unless_present = "zero_update")]
        state: Option<PathBuf>,
        /// Compose the runtime's initial selection instead of a trained state.
        #[arg(long)]
        zero_update: bool,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        report: PathBuf,
    },
    /// Paired visual-conditioning and candidate-order diagnostics.
    ControlSupervision {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        state: Option<PathBuf>,
        #[arg(long)]
        split: String,
        #[arg(long)]
        output: PathBuf,
    },
    /// Export selected original-model task gradients for independent checks.
    DiagnoseSupervision {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        state: Option<PathBuf>,
        #[arg(long, value_parser = ["mask", "semantic", "detection", "text", "reader", "count", "text_value", "box_reference"])]
        objective: Option<String>,
        #[arg(long)]
        sample: String,
        /// Cap the independent finite-difference probe to the first N tensors.
        #[arg(long)]
        fd_limit: Option<usize>,
        #[arg(long)]
        output: PathBuf,
    },
    /// Separate the CTC and auxiliary gradients of the reader on one fixed crop.
    ///
    /// The principal auxiliary comparison optimises the sum of the two losses, so
    /// the optimizer cannot report how much of the reader's gradient the auxiliary
    /// term supplied. This prints, per reader tensor, each term's gradient norm,
    /// their cosine and the auxiliary-to-CTC ratio, plus the blanked-visual control.
    AuxGradients {
        #[arg(long)]
        config: PathBuf,
        /// Trained state. Omit to measure the runtime's initial selection.
        #[arg(long)]
        state: Option<PathBuf>,
        #[arg(long)]
        sample: String,
        #[arg(long)]
        output: PathBuf,
    },
    /// Audit training candidate scoring against the deployed form scorer.
    AuditSemanticContract {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        sample: String,
        #[arg(long)]
        output: PathBuf,
    },
    /// Validate a unified training configuration and report resolved ownership.
    ValidateSupervision {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Admit or reject an executable multi-arm comparison contract.
    ///
    /// Materialises every arm through the real training runtime, hashes the
    /// initial master, optimizer state, source, draw inputs, budget and
    /// effective forward, then rejects the comparison when a declared equality
    /// fails or the declared change did not happen. Exit status is 3 on
    /// rejection so a caller cannot mistake it for an ordinary error.
    AdmitComparison {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Train original Mirage mask or semantic parameters from independent annotations.
    TrainSupervision {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        stop_after: Option<u64>,
    },
    /// Score a fixed original-model specialist on a declared split.
    EvaluateSupervision {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        state: Option<PathBuf>,
        #[arg(long)]
        split: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        composed: Option<PathBuf>,
        /// Score from an original-format composed checkpoint instead of a state.
        /// The configured CQ forward still applies. Disable cq_learning to score
        /// the continuous master without codec emulation.
        #[arg(long, conflicts_with = "state")]
        trained: Option<PathBuf>,
    },
    /// Cache frozen original visual features for supervised tasks.
    PrepareSupervision {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        cache: PathBuf,
    },
    /// Run complete native Mirage perception, or a bounded form in the options file.
    Describe {
        /// FP32 Mirage checkpoint.
        #[arg(long, required_unless_present = "compact")]
        model: Option<PathBuf>,
        /// Execute from the genuine compact archive only, using FP32 activations.
        #[arg(long, conflicts_with = "model")]
        compact: bool,
        /// Checked composition receipt for an adapted original-format archive.
        #[arg(long, requires = "compact")]
        composition: Option<PathBuf>,
        /// Capability-declared specialist contract. Loads only declared components
        /// from a reduced archive and rejects undeclared capability requests.
        #[arg(long, requires_all = ["compact", "specialist"], conflicts_with_all = ["composition", "precision_policy"])]
        contract: Option<PathBuf>,
        /// Reduced specialist archive. Required with --contract.
        #[arg(long, requires = "contract", conflicts_with_all = ["composition", "precision_policy"])]
        specialist: Option<PathBuf>,
        /// In-memory original-FP32 restoration experiment receipt.
        #[arg(long, requires = "compact", conflicts_with = "composition")]
        precision_policy: Option<PathBuf>,
        /// Compatible released Mirage archive carrying the semantic tokenizer.
        ///
        /// Required for the canonical and composed paths. For a --contract/--specialist
        /// deployment it is optional, because a specialist verifies itself against the
        /// identity its own contract declares.
        #[arg(long, required_unless_present = "contract")]
        archive: Option<PathBuf>,
        /// Complete input image; stored raster orientation is retained.
        #[arg(long, conflicts_with = "rgb")]
        image: Option<PathBuf>,
        /// Raw interleaved RGB8 bytes. Used for exact native/browser input identity.
        #[arg(long, requires = "rgb_size", conflicts_with = "image")]
        rgb: Option<PathBuf>,
        /// Raw RGB dimensions as WIDTHxHEIGHT. Required with --rgb.
        #[arg(long, requires = "rgb")]
        rgb_size: Option<String>,
        /// Optional DescribeOptions JSON. Form fields preserve array order.
        #[arg(long)]
        options: Option<PathBuf>,
        /// Structured output path, including raw tokens and model identities.
        #[arg(long)]
        output: PathBuf,
    },
    /// Derive a specialist from its declared original-format source.
    ///
    /// Removed components become zero-byte tombstones. The produced container is a
    /// Paramend-derived artifact, not an original Cactus archive.
    DeriveSpecialist {
        /// Canonical or adapted original-format compact archive named by the contract.
        #[arg(long)]
        source: PathBuf,
        /// Specialist contract JSON.
        #[arg(long)]
        contract: PathBuf,
        /// Destination for the reduced archive.
        #[arg(long)]
        output: PathBuf,
        /// Derivation receipt including removed record ownership.
        #[arg(long)]
        report: PathBuf,
    },
    /// Report a specialist artifact's contract, components and record accounting.
    SpecialistInfo {
        /// Reduced specialist archive.
        #[arg(long)]
        artifact: PathBuf,
        /// Canonical original compact archive, for full retained-payload identity
        /// checks. Optional: without it the artifact is verified against the identity
        /// its own contract declares, which is the deployment path.
        #[arg(long)]
        source: Option<PathBuf>,
        /// Specialist contract JSON.
        #[arg(long)]
        contract: PathBuf,
        /// JSON output path.
        #[arg(long)]
        output: PathBuf,
    },
    /// Compare a specialist with the full compact runtime on identical inputs.
    ///
    /// Runs the original full runtime, the full-weight selective path and the
    /// reduced artifact, and reports field-by-field equality under a frozen rule.
    SpecialistEquivalence {
        /// Canonical original compact archive.
        #[arg(long)]
        source: PathBuf,
        /// Reduced specialist archive.
        #[arg(long)]
        specialist: PathBuf,
        /// Specialist contract JSON.
        #[arg(long)]
        contract: PathBuf,
        /// Space-separated image paths. Each image is compared in every mode.
        #[arg(long, value_delimiter = ' ')]
        images: Vec<PathBuf>,
        /// DescribeOptions JSON applied identically in every mode.
        #[arg(long)]
        options: Option<PathBuf>,
        /// JSON output path.
        #[arg(long)]
        output: PathBuf,
    },
    /// Read one supplied region with a specialist's reader, with no trunk present.
    ///
    /// This is the supplied-crop OCR entry point. It executes the reader directly and
    /// never builds the encoder, the neck, the mask heads or the decoder.
    ReadRegion {
        /// Canonical original compact archive. Optional: supplied only to re-verify
        /// retained payload identity against the canonical source. A specialist with a
        /// contract that carries its own artifact identity runs without it.
        #[arg(long)]
        archive: Option<PathBuf>,
        /// Specialist contract JSON.
        #[arg(long)]
        contract: PathBuf,
        /// Reduced specialist archive.
        #[arg(long)]
        specialist: PathBuf,
        /// Input image.
        #[arg(long)]
        image: PathBuf,
        /// Supplied half-open pixel box `x0,y0,x1,y1`.
        #[arg(long)]
        box_xyxy: String,
        /// Also read the same region with the canonical full runtime and report equality.
        #[arg(long)]
        compare_full: bool,
        /// JSON output path.
        #[arg(long)]
        output: PathBuf,
    },
    /// Report original-format compact model facts and logical tensor ownership.
    ///
    /// This inspects the archive directory and the compiled tensor bindings. It
    /// does not execute the model or claim task quality. Supplying the original
    /// archive also reports the records whose payload differs.
    ModelInfo {
        /// Original-format compact archive to inspect.
        #[arg(long)]
        archive: PathBuf,
        /// Optional original archive for changed-record ownership.
        #[arg(long)]
        original: Option<PathBuf>,
        /// JSON output path.
        #[arg(long)]
        output: PathBuf,
    },
    /// Select a binary operating point from SAVED validation predictions.
    ///
    /// Reads only `runs/<id>/validation_predictions.json` and predictions.json.
    /// Never retrains and never reads the test split. Positive class is index 1.
    #[command(after_help = "Objectives: max-f1, max-fbeta (--beta), \
        recall-at-precision (--min-precision), precision-at-recall (--min-recall), \
        max-utility (--cost-fp, --cost-fn). Ties resolve to the lowest threshold.")]
    Threshold {
        /// Existing run directory containing the saved predictions.
        run: PathBuf,
        /// Declared selection objective, recorded in the artifact.
        #[arg(long, value_parser = parse_objective)]
        objective: ThresholdObjective,
        /// F-beta beta parameter (`max-fbeta` only).
        #[arg(long, allow_hyphen_values = true)]
        beta: Option<f64>,
        /// Minimum precision constraint in `[0,1]` (`recall-at-precision` only).
        #[arg(long, allow_hyphen_values = true)]
        min_precision: Option<f64>,
        /// Minimum recall constraint in `[0,1]` (`precision-at-recall` only).
        #[arg(long, allow_hyphen_values = true)]
        min_recall: Option<f64>,
        /// False-positive cost (`max-utility` only).
        #[arg(long, allow_hyphen_values = true)]
        cost_fp: Option<f64>,
        /// False-negative cost (`max-utility` only).
        #[arg(long, allow_hyphen_values = true)]
        cost_fn: Option<f64>,
        /// Artifact destination; defaults to `<run>/operating_point.json`.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Persist one curve point per stride; the selected point is always kept.
        #[arg(long)]
        curve_stride: Option<usize>,
    },
    /// Recover stale RUNNING rows as INTERRUPTED. Rows are preserved, never deleted.
    #[command(
        after_help = "A RUNNING row is stale once its last activity (newest of \
        the run directory, its direct children, and the run-id start timestamp) is at least \
        --older-than seconds old. COMPLETED rows are never touched."
    )]
    #[cfg(feature = "study")]
    Recover {
        /// SQLite database holding the run rows.
        #[arg(long, default_value = "runs/experiments.sqlite")]
        db: PathBuf,
        /// Staleness threshold in seconds; must be positive.
        #[arg(long, value_parser = parse_older_than)]
        older_than: u64,
        /// Print what would change without writing anything.
        #[arg(long)]
        dry_run: bool,
    },
    /// Verify the artifacts a completed run must have.
    #[cfg(feature = "study")]
    Verify {
        /// Existing run directory.
        run: PathBuf,
    },
    /// Train a supported Mirage task from a TOML config.
    Train {
        config: PathBuf,
        /// Stop at this absolute update and save a resumable pair.
        #[arg(long)]
        stop_after: Option<u64>,
        /// Validate the config, images, annotations and splits without training.
        #[arg(long)]
        validate_only: bool,
    },
    /// Resolve selective-adaptation groups and report trainable/frozen parameter counts.
    ///
    /// Read-only: validates the config and the group names without reading images or touching a
    /// checkpoint. An unknown or ambiguous group is refused with the valid options.
    Adaptation {
        config: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Evaluate a saved localization checkpoint in a fresh process.
    EvaluateDetection {
        config: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Evaluate a reader projection checkpoint on the declared validation crops.
    EvaluateRecognition {
        config: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Select confidence by validation F1 and store model-linked deployment settings.
    SelectDetectionThreshold {
        run: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Named predictions from a saved detector specialization.
    InferDetection {
        config: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        confidence: f32,
        #[arg(long)]
        output: PathBuf,
    },
    /// Detect and transcribe text from a complete image on CPU.
    InferOcr {
        #[arg(long, required_unless_present_any = ["config", "package"], conflicts_with_all = ["config", "package"])]
        model: Option<PathBuf>,
        #[arg(long, conflicts_with_all = ["model", "config", "state"])]
        package: Option<PathBuf>,
        #[arg(long, requires = "state")]
        config: Option<PathBuf>,
        #[arg(long, requires = "config")]
        state: Option<PathBuf>,
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, conflicts_with_all = ["config", "package"])]
        canvas: Option<usize>,
        #[arg(long, default_value_t = 0.3)]
        confidence: f32,
        #[arg(long, default_value_t = 128)]
        max_regions: usize,
        #[arg(long, conflicts_with = "package")]
        reader_state: Option<PathBuf>,
        /// Opt into zeroing subnormal reader weights for CPU inference.
        #[arg(long)]
        flush_reader_subnormals: bool,
        /// Recognition crop expansion at each edge, chosen on validation.
        #[arg(long, default_value_t = 0.0)]
        crop_padding: f32,
    },
    /// Build an offline native OCR package from a verified text detector.
    PackageOcr {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        reader_state: Option<PathBuf>,
    },
    /// Score a fixed model once on a new, independently prepared test manifest.
    ///
    /// Requires --sealed-final and a test split. Records the training and external manifest
    /// hashes. It cannot select a checkpoint or tune a threshold.
    ScoreExternal {
        config: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long, default_value = "test")]
        split: String,
        #[arg(long)]
        confidence: f32,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        sealed_final: bool,
    },
    /// Evaluate a declared split without checkpoint selection. Test requires --sealed-final.
    ScoreDetection {
        config: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long, default_value = "validation")]
        split: String,
        #[arg(long)]
        confidence: f32,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        sealed_final: bool,
    },
    /// Regenerate the portable HTML experiment report.
    Report {
        run: PathBuf,
    },
    #[cfg(feature = "study")]
    Evaluate {
        run: PathBuf,
    },
    #[cfg(feature = "study")]
    Sweep {
        config: PathBuf,
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "0.00001,0.0001,0.001,0.01"
        )]
        learning_rates: Vec<f64>,
    },
    Inspect {
        checkpoint: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Validate {
        features: PathBuf,
    },
    #[cfg(feature = "study")]
    Compare {
        runs: Vec<PathBuf>,
    },
    /// Verify staged body, attention or complete encoder parity.
    Encoder {
        fixture: PathBuf,
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    NativeStem {
        fixture: PathBuf,
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Measure Mirage.letterbox preprocessing parity against the pinned reference.
    ///
    /// public Oasis reference and is verified against the frozen dataset hashes
    /// before any number is trusted. Preprocessing parity only: no encoder, no
    /// training, no model-quality claim.
    PreprocessParity {
        #[arg(long)]
        fixture: PathBuf,
        /// Frozen feature artifact whose hashes gate the fixture.
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Supervised stem training: train a differentiable subnetwork of real Mirage parameters.
    TrainNative {
        #[arg(long)]
        fixture: PathBuf,
        /// Public Mirage checkpoint the fixture's parameters are read from.
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 12)]
        epochs: usize,
        #[arg(long, default_value_t = 0.01)]
        learning_rate: f64,
    },
    /// Verify one complete Mirage body block against the pinned public reference fixture.
    Body {
        #[arg(long)]
        fixture: PathBuf,
        /// Public Mirage checkpoint the fixture's parameters are read from.
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Use the natural-order Walsh transform instead of the pinned sequency default.
        #[arg(long)]
        natural_walsh: bool,
    },
    /// Verify the complete Mirage stem against the pinned public reference fixture.
    Stem {
        #[arg(long)]
        fixture: PathBuf,
        /// Public Mirage checkpoint the fixture's parameters are read from.
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Verify Mirage HConvGLU against the pinned public reference fixture.
    Hconvglu {
        #[arg(long)]
        fixture: PathBuf,
        /// Public Mirage checkpoint the fixture's parameters are read from.
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    BenchHead {
        features: PathBuf,
        initial: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 100)]
        steps: usize,
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        #[arg(long, default_value_t = 5)]
        warmup: usize,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
    },
    /// Run one image file through the model and emit detected boxes in ORIGINAL-image pixels.
    ///
    /// Decodes a real PNG, then calls the library's end-to-end path
    /// (`paramend::Detector`, i.e. letterbox -> encoder -> neck -> head -> decode) and
    /// restores every box with `pipeline::Frame`, so the coordinate contract in
    /// docs/reference/COORDINATE_CONTRACT.md is the library's, not a second derivation of it.
    #[command(
        after_help = "The JSON record holds, per detection, exactly the nine fields of \
        paramend::pipeline::Detection: class_id, kind, confidence, cell, \
        bbox_canvas_fraction, bbox_canvas_px, bbox_original_px, clipped, in_padding. \
        bbox_original_px is clamped to the source image. `result_sha256` covers the checkpoint \
        hash, the decoded image, the letterbox frame and the detections, so two runs of the same \
        input agree; wall-clock time and memory sit outside it."
    )]
    Infer {
        /// Checkpoint (.safetensors) holding both the encoder and the neck/head.
        #[arg(long)]
        model: PathBuf,
        /// Image to run: PNG, bit depth 8, colour types 0/2/4/6, no interlace.
        #[arg(long)]
        image: PathBuf,
        /// Task to run. Only `detect` has an end-to-end library path today.
        #[arg(long, default_value = "detect", value_parser = deployment::parse_task)]
        task: deployment::Task,
        /// Square canvas side the model runs at; must be a multiple of 32.
        #[arg(long, default_value_t = 64)]
        canvas: usize,
        /// Centre-score threshold in `[0,1]`. A declared input, never selected on any split.
        #[arg(long, default_value_t = 0.3, allow_hyphen_values = true)]
        confidence: f32,
        /// NMS IoU in `[0,1]`.
        #[arg(long, default_value_t = 0.5, allow_hyphen_values = true)]
        nms_iou: f32,
        /// JSON destination; when omitted the record is printed to stdout after the summary.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Fail unless the checkpoint's sha256 is this value (e.g. the `model_sha256` in
        /// datasets/mirage-frozen-v1.json).
        #[arg(long)]
        expect_model_sha256: Option<String>,
    },
    /// Build the deployment package for one checkpoint through tools/onnx-export.
    ///
    /// Drives the existing package exporter (a separate package with its own `[workspace]`,
    /// manifest.json, preprocessing/postprocessing contracts, hashes.json and verify.py.
    #[command(
        after_help = "The exporter is NOT built by this workspace: it is a separate package with \
        its own [workspace], so it must be built once with \
        `cd tools/onnx-export && cargo build --offline --release --bins`. This command \
        requires --export-binary or $PARAMEND_EXPORT_BIN to name that binary."
    )]
    Export {
        /// Checkpoint the package is built from (.safetensors).
        #[arg(long)]
        model: PathBuf,
        /// Package format. `onnx` is the only format the exporter emits.
        #[arg(long, default_value = "onnx", value_parser = deployment::parse_export_format)]
        format: deployment::ExportFormat,
        /// Export precision. Only FP32 has verified runtime support.
        #[arg(long, default_value = "fp32", value_parser = ["fp32"])]
        precision: String,
        /// Deployment canvas. Defaults to the training state's canvas, or 512 without a state.
        #[arg(long)]
        canvas: Option<usize>,
        /// Optional lifecycle state that proves training configuration and weights identity.
        #[arg(long)]
        training_state: Option<PathBuf>,
        /// Validation-selected thresholds with matching checkpoint identity.
        #[arg(long)]
        operating_point: Option<PathBuf>,
        /// Destination directory for the package.
        #[arg(long)]
        output: PathBuf,
        /// Reference image native_reference.json is computed on. Required: the package records
        /// the model's own output on this exact image, so there is no meaningful default.
        #[arg(long, required = true)]
        image: PathBuf,
        /// Package label recorded in manifest.json.
        #[arg(long)]
        package_name: Option<String>,
        /// Frozen base checkpoint to compose --model onto (a trained-subset checkpoint).
        #[arg(long)]
        base_checkpoint: Option<PathBuf>,
        /// The sha256 --base-checkpoint must have; the merge fails closed without it.
        #[arg(long)]
        base_sha256: Option<String>,
        /// Path to the onnx-export binary, overriding discovery.
        #[arg(long)]
        export_binary: Option<PathBuf>,
    },
}
fn parse_objective(value: &str) -> Result<ThresholdObjective> {
    let objective = ThresholdObjective::from_str(value)?;
    ensure!(
        ThresholdObjective::ALL.contains(&objective),
        "unsupported objective"
    );
    Ok(objective)
}
#[cfg(feature = "study")]
fn parse_older_than(value: &str) -> Result<u64> {
    let seconds: u64 = value
        .parse()
        .map_err(|e| anyhow::anyhow!("--older-than must be a non-negative integer: {e}"))?;
    ensure!(seconds > 0, "--older-than must be greater than zero");
    Ok(seconds)
}
/// The edge adapters behind `paramend infer` and `paramend export`.
///
/// Everything model-side is the library's: `paramend::Detector::infer` runs letterbox ->
/// encoder -> neck -> raw head -> decode, and every box in the output is a
/// `paramend::pipeline::Detection` whose `bbox_xyxy_original` the library's own `Frame`
/// produced from the frozen contract. Nothing here re-derives a coordinate, a threshold or a
/// metric. What lives here is only what the library deliberately does not own: turning a file
/// path into decoded RGB bytes (the crate has no image dependency, by design —
/// `crates/paramend/src/pipeline.rs:19-21`), and turning the separate package exporter into a
/// subcommand.
mod deployment {
    use anyhow::{Context, Result, ensure};
    use burn::backend::NdArray;
    use paramend::{BoxKind, Detector, InferConfig, PreprocessMode};
    use serde_json::{Value, json};
    use std::{
        env, fs,
        path::{Path, PathBuf},
        process::Command,
        str::FromStr,
        time::Instant,
    };

    /// The backend `Detector` is instantiated with: the pure-Rust CPU backend.
    type B = NdArray<f32>;

    /// Names the exporter binary explicitly, like `--export-binary` but without an argument.
    const EXPORT_BIN_ENV: &str = "PARAMEND_EXPORT_BIN";

    // =========================================================================================
    // --task and --format values
    // =========================================================================================

    /// What `paramend infer --task` may ask for. Only detection is wired end to end.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Task {
        /// Image -> boxes. The one task `paramend::Detector` implements.
        Detect,
    }

    impl Task {
        /// The identifier accepted on the command line and written into the record.
        pub fn name(self) -> &'static str {
            match self {
                Task::Detect => "detect",
            }
        }
    }

    impl FromStr for Task {
        type Err = anyhow::Error;

        fn from_str(value: &str) -> Result<Self> {
            match value {
                "detect" => Ok(Task::Detect),
                other => anyhow::bail!(
                    "unsupported task `{other}`: `detect` is the only task with an end-to-end \
                     library path (image -> boxes). OCR, segmentation and classification exist \
                     as library modules with no single wired entry point, so this build cannot \
                     run them from one image file"
                ),
            }
        }
    }

    /// clap value parser for `--task`, in the same shape as `parse_objective`.
    pub fn parse_task(value: &str) -> Result<Task> {
        Task::from_str(value)
    }

    /// Package formats `paramend export` accepts. The exporter emits ONNX and nothing else.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ExportFormat {
        /// The exporter's only output: two ONNX graphs plus the documented glue.
        Onnx,
    }

    impl ExportFormat {
        /// The identifier accepted on the command line.
        pub fn name(self) -> &'static str {
            match self {
                ExportFormat::Onnx => "onnx",
            }
        }
    }

    impl FromStr for ExportFormat {
        type Err = anyhow::Error;

        fn from_str(value: &str) -> Result<Self> {
            if value.eq_ignore_ascii_case("onnx") {
                return Ok(ExportFormat::Onnx);
            }
            anyhow::bail!(
                "unsupported format `{value}`: tools/onnx-export emits ONNX only \
                 (encoder.onnx + neck_head.onnx + the package documents). It will not write a \
                 different format under an ONNX name"
            )
        }
    }

    /// clap value parser for `--format`.
    pub fn parse_export_format(value: &str) -> Result<ExportFormat> {
        ExportFormat::from_str(value)
    }

    // =========================================================================================
    // paramend infer
    // =========================================================================================

    /// Everything `paramend infer` was asked for, already parsed by clap.
    pub struct InferRequest {
        /// Checkpoint holding the encoder and the neck/head.
        pub model: PathBuf,
        /// PNG to run.
        pub image: PathBuf,
        /// Task selector; validated by [`parse_task`] before this is built.
        pub task: Task,
        /// Canvas, confidence and NMS IoU, unmodified from the command line.
        pub config: InferConfig,
        /// JSON destination; `None` means "print the record to stdout", as `inspect` does.
        pub output: Option<PathBuf>,
        /// Optional pin on the checkpoint's sha256.
        pub expect_model_sha256: Option<String>,
    }

    /// One image file in, structured detections in original-image pixels out.
    pub fn infer(request: InferRequest) -> Result<()> {
        let started = Instant::now();
        ensure!(
            request.model.is_file(),
            "no checkpoint at {}: --model must name an existing .safetensors file",
            request.model.display()
        );
        ensure!(
            request.image.is_file(),
            "no image at {}: --image must name an existing PNG file",
            request.image.display()
        );
        request
            .config
            .validate()
            .map_err(|error| anyhow::anyhow!("{error}"))?;

        let bytes = fs::read(&request.image)
            .with_context(|| format!("read image {}", request.image.display()))?;
        let decoded = decode_png(&bytes).with_context(|| {
            format!(
                "decode {} (supported: PNG bit depth 8, colour types 0/2/4/6, no interlace)",
                request.image.display()
            )
        })?;

        let model_sha256 = sha256_file(&request.model)?;
        if let Some(expected) = &request.expect_model_sha256 {
            ensure!(
                expected.eq_ignore_ascii_case(&model_sha256),
                "checkpoint hash mismatch: --expect-model-sha256 is {expected} but {} hashes to \
                 {model_sha256}",
                request.model.display()
            );
        }

        // Load once. `Detector::from_checkpoint` reads the encoder and the neck from the SAME
        // file (`NeckParams::from_checkpoint`), so there is no second weights path here.
        let device = <B as burn::tensor::backend::Backend>::Device::default();
        let load_started = Instant::now();
        let detector = Detector::<B>::from_checkpoint(&request.model, device)
            .map_err(|error| anyhow::anyhow!("load {}: {error}", request.model.display()))?;
        let load_seconds = load_started.elapsed().as_secs_f64();

        let inference = detector
            .infer(
                &decoded.rgb,
                [decoded.width, decoded.height],
                &request.config,
            )
            .with_context(|| {
                format!(
                    "infer {}x{} at canvas {}",
                    decoded.width, decoded.height, request.config.canvas
                )
            })?;

        let detections: Vec<Value> = inference.detections.iter().map(detection_json).collect();
        let frame_json = frame_json(&inference.frame);
        let settings = json!({
            "canvas": request.config.canvas,
            "grid": inference.grid[0],
            "confidence": request.config.confidence,
            "nms_iou": request.config.nms_iou,
        });
        let image_json = json!({
            "path": request.image.display().to_string(),
            "sha256": sha256(&bytes),
            "rgb_sha256": sha256(&decoded.rgb),
            "rgb_bytes": decoded.rgb.len(),
            "width": decoded.width,
            "height": decoded.height,
            "mode": decoded.mode.to_string(),
            "png_colour_type": decoded.colour_type,
            "png_bit_depth": decoded.bit_depth,
        });
        let object_count = inference
            .detections
            .iter()
            .filter(|detection| detection.kind == BoxKind::Object)
            .count();
        let clipped_count = inference
            .detections
            .iter()
            .filter(|detection| detection.clipped)
            .count();
        let in_padding_count = inference
            .detections
            .iter()
            .filter(|detection| detection.in_padding)
            .count();

        // The run-stable digest: a function of the input bytes and the declared settings only.
        // Wall-clock time and memory are recorded outside it, so two runs of one input agree.
        let canonical = json!({
            "task": request.task.name(),
            "model_sha256": model_sha256,
            "settings": settings,
            "image": {
                "sha256": image_json["sha256"],
                "rgb_sha256": image_json["rgb_sha256"],
                "width": decoded.width,
                "height": decoded.height,
            },
            "frame": frame_json,
            "detections": detections,
        });
        let result_sha256 = sha256(&serde_json::to_vec(&canonical)?);

        let record = json!({
            "schema_version": 1,
            "command": "paramend infer",
            "task": request.task.name(),
            "mode": "image",
            "model": {
                "path": request.model.display().to_string(),
                "sha256": model_sha256,
                "backend": "burn NdArray<f32> (CPU)",
                "library": "paramend::Detector (crates/paramend/src/pipeline.rs)",
            },
            "settings": settings,
            "image": image_json,
            "frame": frame_json,
            "inference": {
                "image_size": inference.image_size,
                "canvas": inference.canvas,
                "grid": inference.grid,
            },
            "detections": detections,
            "detection_count": inference.detections.len(),
            "object_count": object_count,
            "text_count": inference.detections.len() - object_count,
            "clipped_count": clipped_count,
            "in_padding_count": in_padding_count,
            "covered_area_px2": inference.covered_area(),
            "result_sha256": result_sha256,
            "load_seconds": load_seconds,
            "seconds": started.elapsed().as_secs_f64(),
            "peak_rss_kib": memory_kib("VmHWM:"),
        });

        // Human-readable summary on stdout, then the record: to `--output`, or to stdout when
        // no destination was named (the convention `paramend inspect` already uses).
        println!(
            "infer: task={} model={} (sha256 {}) image={} {}x{} {} canvas={} conf={} nms_iou={}",
            request.task.name(),
            request.model.display(),
            &model_sha256[..16.min(model_sha256.len())],
            request.image.display(),
            decoded.width,
            decoded.height,
            decoded.mode,
            request.config.canvas,
            request.config.confidence,
            request.config.nms_iou,
        );
        println!(
            "  detections={} (object {object_count}, text {}) clipped={clipped_count} \
             in_padding={in_padding_count} covered={:.2} px^2",
            inference.detections.len(),
            inference.detections.len() - object_count,
            inference.covered_area(),
        );
        for detection in inference.detections.iter().take(5) {
            let [x0, y0, x1, y1] = detection.bbox_xyxy_original;
            println!(
                "    {:<6} class={} conf={:.3} cell=[{}, {}] bbox_original_px=[{x0:.2}, \
                 {y0:.2}, {x1:.2}, {y1:.2}]{}",
                kind_name(detection.kind),
                detection.class_id,
                detection.confidence,
                detection.cell[0],
                detection.cell[1],
                if detection.clipped { " (clipped)" } else { "" },
            );
        }
        if inference.detections.len() > 5 {
            println!("    ... {} more", inference.detections.len() - 5);
        }
        println!(
            "result_sha256={result_sha256} load={load_seconds:.1}s total={:.1}s",
            record["seconds"].as_f64().unwrap_or_default(),
        );
        match &request.output {
            Some(path) => {
                atomic_json(path, &record)?;
                println!("record written to {}", path.display());
            }
            None => println!("{}", serde_json::to_string_pretty(&record)?),
        }
        Ok(())
    }

    /// One detection, in exactly the fields `paramend::pipeline::Detection` carries.
    ///
    /// The names match `examples/inference.rs`'s `detection_json`, so a record from either
    /// driver is comparable field for field. `bbox_xyxy_original` is the library's clamped
    /// original-pixel box; the canvas-fraction and canvas-pixel forms are the library's too and
    /// are kept because they are what the head emitted.
    fn detection_json(detection: &paramend::Detection) -> Value {
        json!({
            "class_id": detection.class_id,
            "kind": kind_name(detection.kind),
            "confidence": detection.confidence,
            "cell": detection.cell,
            "bbox_canvas_fraction": detection.bbox_xyxy,
            "bbox_canvas_px": detection.bbox_xyxy_canvas_px,
            "bbox_original_px": detection.bbox_xyxy_original,
            "clipped": detection.clipped,
            "in_padding": detection.in_padding,
        })
    }

    /// The letterbox frame verbatim: every field is `paramend::Frame`'s own.
    fn frame_json(frame: &paramend::Frame) -> Value {
        json!({
            "source": frame.source,
            "canvas": frame.canvas,
            "extent": frame.extent,
            "ratio": frame.ratio,
            "pad": frame.pad,
            "scale": frame.scale(),
        })
    }

    fn kind_name(kind: BoxKind) -> &'static str {
        match kind {
            BoxKind::Object => "object",
            BoxKind::Text => "text",
        }
    }

    // =========================================================================================
    // paramend export
    // =========================================================================================

    /// Everything `paramend export` was asked for, already parsed by clap.
    pub struct ExportRequest {
        /// Checkpoint the package is built from.
        pub model: PathBuf,
        pub training_state: Option<PathBuf>,
        pub operating_point: Option<PathBuf>,
        pub canvas: Option<usize>,
        /// Validated by [`parse_export_format`]: only ONNX exists.
        pub format: ExportFormat,
        /// Destination directory for the package.
        pub output: PathBuf,
        /// Reference image `native_reference.json` is computed on.
        pub image: PathBuf,
        /// Package label recorded in `manifest.json`.
        pub package_name: Option<String>,
        /// Frozen base checkpoint to compose `model` onto.
        pub base_checkpoint: Option<PathBuf>,
        /// sha256 `base_checkpoint` must have.
        pub base_sha256: Option<String>,
        /// Explicit exporter path, overriding discovery.
        pub export_binary: Option<PathBuf>,
    }

    /// Drive `tools/onnx-export` to write a deployment package into `--output`.
    pub fn export(request: ExportRequest) -> Result<()> {
        if let Some(path) = &request.training_state {
            let state = paramend::training_state::TrainingState::load(path)?;
            ensure!(
                !state.config.scope.contains("source=original-compact"),
                "FP32 ONNX export does not support compact-source learning states; use the original-format selected-record compact exporter"
            );
        }

        ensure!(
            request.model.is_file(),
            "no checkpoint at {}: --model must name an existing .safetensors file",
            request.model.display()
        );
        ensure!(
            request.image.is_file(),
            "no reference image at {}: native_reference.json is computed on it, so it must exist \
             (--image is required: native_reference.json is computed on that image)",
            request.image.display()
        );
        if let Some(base) = &request.base_checkpoint {
            ensure!(
                base.is_file(),
                "no base checkpoint at {}: --base-checkpoint must name an existing .safetensors \
                 file",
                base.display()
            );
        }
        ensure!(
            request.base_sha256.is_none() || request.base_checkpoint.is_some(),
            "--base-sha256 needs --base-checkpoint: the hash pins the file being composed onto"
        );
        if request.output.exists() {
            ensure!(
                request.output.is_dir(),
                "--output {} exists and is not a directory",
                request.output.display()
            );
            let mut entries = fs::read_dir(&request.output)
                .with_context(|| format!("read {}", request.output.display()))?;
            ensure!(
                entries.next().is_none(),
                "refusing to write the package into the non-empty directory {}: hashes.json \
                 hashes every file in the package and a stale one would poison the digest. \
                 Delete it first",
                request.output.display()
            );
        }

        let binary = locate_exporter(request.export_binary.as_deref())?;
        let mut command = Command::new(&binary);
        command
            .arg("--checkpoint")
            .arg(&request.model)
            .arg("--image")
            .arg(&request.image)
            .arg("--out")
            .arg(&request.output);
        if let Some(canvas) = request.canvas {
            command.arg("--canvas").arg(canvas.to_string());
        }
        if let Some(point) = &request.operating_point {
            command.arg("--operating-point").arg(point);
        }
        if let Some(state) = &request.training_state {
            command.arg("--training-state").arg(state);
        }
        if let Some(name) = &request.package_name {
            command.arg("--package-name").arg(name);
        }
        if let Some(base) = &request.base_checkpoint {
            command.arg("--base-checkpoint").arg(base);
        }
        if let Some(sha) = &request.base_sha256 {
            command.arg("--base-sha256").arg(sha);
        }
        println!(
            "export: format={} checkpoint={} package={}",
            request.format.name(),
            request.model.display(),
            request.output.display(),
        );
        println!("  exporter {}", binary.display());
        let status = command
            .status()
            .with_context(|| format!("run {}", binary.display()))?;
        ensure!(
            status.success(),
            "{} exited with {status}: the package in {} is incomplete and must not be used",
            binary.display(),
            request.output.display()
        );

        // The exporter writes these. If any is missing the package is not the one its own
        // manifest describes, so say which rather than reporting success.
        const EXPECTED: [&str; 9] = [
            "manifest.json",
            "encoder.onnx",
            "neck_head.onnx",
            "preprocessing.json",
            "postprocessing.json",
            "labels.json",
            "hashes.json",
            "native_reference.json",
            "verify.py",
        ];
        let missing: Vec<&str> = EXPECTED
            .iter()
            .copied()
            .filter(|name| !request.output.join(name).is_file())
            .collect();
        ensure!(
            missing.is_empty(),
            "the exporter reported success but {} does not hold {missing:?}",
            request.output.display()
        );

        let hashes: Value = serde_json::from_slice(&fs::read(request.output.join("hashes.json"))?)?;
        let manifest: Value =
            serde_json::from_slice(&fs::read(request.output.join("manifest.json"))?)?;
        println!(
            "  checkpoint  sha256 {} ({} tensors)",
            manifest["checkpoint"]["sha256"].as_str().unwrap_or("?"),
            manifest["checkpoint"]["tensors_total"],
        );
        println!(
            "  provenance  {}",
            manifest["checkpoint"]["provenance"]["label"]
                .as_str()
                .unwrap_or("?")
        );
        println!(
            "  digest      {}",
            hashes["package_digest"].as_str().unwrap_or("?")
        );
        println!("  files       {} verified present", EXPECTED.len());
        println!(
            "  next        python3 {} --negative-control",
            request.output.join("verify.py").display()
        );
        Ok(())
    }

    /// Find the `onnx-export` binary.
    ///
    /// `tools/onnx-export` is a **separate package with its own `[workspace]`**, exactly
    /// like `tools/external-consumer`; this workspace never builds it. An explicit `--export-binary`
    /// or `$PARAMEND_EXPORT_BIN` must name a real file: a typo there is an error, not a reason to
    /// silently run some other binary. No implicit lookup is allowed.
    fn locate_exporter(explicit: Option<&Path>) -> Result<PathBuf> {
        if let Some(path) = explicit {
            ensure!(
                path.is_file(),
                "--export-binary {} is not a file",
                path.display()
            );
            return Ok(path.to_owned());
        }
        if let Some(path) = env::var_os(EXPORT_BIN_ENV) {
            let path = PathBuf::from(path);
            ensure!(
                path.is_file(),
                "${EXPORT_BIN_ENV} names {}, which is not a file",
                path.display()
            );
            return Ok(path);
        }
        anyhow::bail!(
            "cannot find the onnx-export binary. Build it with cargo build --release --manifest-path tools/onnx-export/Cargo.toml and set --export-binary or ${EXPORT_BIN_ENV}."
        )
    }

    // =========================================================================================
    // PNG decoding: the edge, and why it is here
    // =========================================================================================
    //
    // `crates/paramend/src/pipeline.rs:19-21` states the split: the library takes decoded RGB
    // bytes and "carries its own PNG decoder" only at the edge, so no consumer pays for an image
    // crate. That decoder lives in `examples/inference.rs`, which an example binary cannot
    // be linked into, and `crates/paramend/Cargo.toml` is out of scope for this change. So the
    // edge decoder is here: PNG (RFC 2083) over the zlib/DEFLATE stream a PNG carries, with the
    // CRC32 and Adler-32 checks verified so a corrupt file fails instead of decoding to
    // plausible-looking pixels. Supported: bit depth 8, colour types 0/2/4/6, no interlace —
    // exactly the set the corpus uses. The failure to support 16-bit, palette and interlaced
    // files is a typed error naming the field, never a guess.

    /// A PNG failure. Every variant names the structure and the value that was wrong.
    #[derive(Debug, thiserror::Error)]
    enum PngError {
        #[error("not a PNG: signature {0:02x?}")]
        Signature([u8; 8]),
        #[error("truncated: needed {needed} bytes at offset {offset}, file holds {length}")]
        Truncated {
            offset: usize,
            needed: usize,
            length: usize,
        },
        #[error("chunk {kind}: {problem}")]
        Chunk {
            /// The checkpoint or parameter name involved.
            kind: String,
            /// A human-readable statement of what is wrong.
            problem: String,
        },
        #[error("IHDR: {0}")]
        Header(String),
        #[error("unsupported: {0}")]
        Unsupported(String),
        #[error("zlib: {0}")]
        Zlib(String),
        #[error("deflate: {0}")]
        Deflate(String),
        #[error("adler32 mismatch: stream says {declared}, data is {computed}")]
        Adler {
            /// The checkpoint or parameter name involved.
            declared: u32,
            /// A human-readable statement of what is wrong.
            computed: u32,
        },
        #[error("crc32 mismatch on chunk {kind}: file says {declared:08x}, data is {computed:08x}")]
        Crc {
            kind: String,
            declared: u32,
            computed: u32,
        },
        #[error("scanline filter {filter} is not in 0..=4")]
        Filter { filter: u8 },
        #[error("image: {0}")]
        Image(String),
    }

    /// A decoded image: interleaved 8-bit RGB plus what the record needs to describe it.
    struct DecodedImage {
        /// Interleaved 8-bit RGB, `width * height * 3` bytes: what `Detector::infer` wants.
        rgb: Vec<u8>,
        width: usize,
        height: usize,
        /// PNG colour type of the source (0, 2, 4 or 6).
        colour_type: u8,
        /// PNG bit depth of the source; only 8 is accepted.
        bit_depth: u8,
        /// The `preprocess::Mode` this decode corresponds to, i.e. the Pillow mode.
        mode: PreprocessMode,
    }

    /// CRC32 (ISO-HDLC, the polynomial PNG uses), bitwise: no table to get wrong.
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    /// Adler-32, the zlib stream checksum.
    fn adler32(bytes: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for byte in bytes {
            a = (a + u32::from(*byte)) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    }

    /// LSB-first bit reader over a byte slice, which is the order DEFLATE packs bits in.
    struct Bits<'a> {
        data: &'a [u8],
        position: usize,
        buffer: u64,
        count: u32,
    }

    impl<'a> Bits<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                position: 0,
                buffer: 0,
                count: 0,
            }
        }

        /// The next `width` bits, least-significant first. `width <= 16`.
        fn take(&mut self, width: u32) -> Result<u32, PngError> {
            debug_assert!(width <= 16);
            while self.count < width {
                let byte = *self.data.get(self.position).ok_or_else(|| {
                    PngError::Deflate(format!(
                        "ran out of input after {} bytes reading {width} bits",
                        self.position
                    ))
                })?;
                self.position += 1;
                self.buffer |= u64::from(byte) << self.count;
                self.count += 8;
            }
            let value = (self.buffer & ((1u64 << width) - 1)) as u32;
            self.buffer >>= width;
            self.count -= width;
            Ok(value)
        }

        /// Drop the bits up to the next byte boundary, for a stored block's header.
        fn align(&mut self) {
            let drop = self.count % 8;
            self.buffer >>= drop;
            self.count -= drop;
        }
    }

    /// A canonical Huffman table, decoded with the single-bit walk from zlib's `puff.c`.
    struct Huffman {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl Huffman {
        /// Build from code lengths. Rejects over-subscribed codes.
        fn new(lengths: &[u8]) -> Result<Self, PngError> {
            let mut counts = [0u16; 16];
            for length in lengths {
                if *length as usize >= 16 {
                    return Err(PngError::Deflate(format!(
                        "code length {length} is beyond 15"
                    )));
                }
                counts[*length as usize] += 1;
            }
            if counts[0] as usize == lengths.len() {
                // No codes at all: legal for a distance table in a block with no matches.
                return Ok(Self {
                    counts,
                    symbols: Vec::new(),
                });
            }
            // Kraft: sum(count[len] * 2^(15-len)) must be <= 2^15, and equal for a complete code.
            let mut left = 1i64;
            for count in counts.iter().skip(1) {
                left = (left << 1) - i64::from(*count);
                if left < 0 {
                    return Err(PngError::Deflate("over-subscribed Huffman code".to_owned()));
                }
            }
            let mut offsets = [0u16; 16];
            for length in 1..15 {
                offsets[length + 1] = offsets[length] + counts[length];
            }
            let mut symbols = vec![0u16; lengths.len()];
            for (symbol, length) in lengths.iter().enumerate() {
                if *length != 0 {
                    symbols[offsets[*length as usize] as usize] = u16::try_from(symbol)
                        .map_err(|_| PngError::Deflate("symbol index exceeds u16".to_owned()))?;
                    offsets[*length as usize] += 1;
                }
            }
            Ok(Self { counts, symbols })
        }

        /// One symbol: accumulate bits until the prefix is a complete code.
        fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, PngError> {
            let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
            for length in 1..16 {
                code |= bits.take(1)? as i32;
                let count = i32::from(self.counts[length]);
                if code - first < count {
                    let slot = index + (code - first);
                    return self.symbols.get(slot as usize).copied().ok_or_else(|| {
                        PngError::Deflate(format!("symbol slot {slot} is missing"))
                    });
                }
                index += count;
                first = (first + count) << 1;
                code <<= 1;
            }
            Err(PngError::Deflate(
                "no Huffman code matched within 15 bits".to_owned(),
            ))
        }
    }

    /// DEFLATE length codes 257..=285: base length and extra bits.
    const LENGTH_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LENGTH_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    /// DEFLATE distance codes 0..=29.
    const DISTANCE_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DISTANCE_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    /// The order the code-length alphabet is stored in.
    const CODE_LENGTH_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    /// Inflate a raw DEFLATE stream (RFC 1951).
    fn inflate(data: &[u8], expected: Option<usize>) -> Result<Vec<u8>, PngError> {
        let mut bits = Bits::new(data);
        let mut output: Vec<u8> = Vec::with_capacity(expected.unwrap_or(1 << 16));
        loop {
            let last = bits.take(1)?;
            let kind = bits.take(2)?;
            match kind {
                0 => {
                    // Stored: byte-align, then LEN/NLEN and the bytes.
                    bits.align();
                    let len = bits.take(16)?;
                    let nlen = bits.take(16)?;
                    if len != !nlen & 0xffff {
                        return Err(PngError::Deflate(format!(
                            "stored block length {len} does not complement {nlen}"
                        )));
                    }
                    for _ in 0..len {
                        output.push(bits.take(8)? as u8);
                    }
                }
                1 | 2 => {
                    let (literals, distances) = if kind == 1 {
                        // Fixed: the table the standard hard-codes.
                        let mut lengths = [0u8; 288];
                        for (index, slot) in lengths.iter_mut().enumerate() {
                            *slot = match index {
                                0..=143 => 8,
                                144..=255 => 9,
                                256..=279 => 7,
                                _ => 8,
                            };
                        }
                        let mut distance_lengths = [0u8; 30];
                        distance_lengths.fill(5);
                        (Huffman::new(&lengths)?, Huffman::new(&distance_lengths)?)
                    } else {
                        // Dynamic: the block carries its own code lengths.
                        let literal_count = bits.take(5)? as usize + 257;
                        let distance_count = bits.take(5)? as usize + 1;
                        let code_length_count = bits.take(4)? as usize + 4;
                        if literal_count > 286 || distance_count > 30 {
                            return Err(PngError::Deflate(format!(
                                "dynamic block declares {literal_count} literal and \
                                 {distance_count} distance codes, beyond 286/30"
                            )));
                        }
                        let mut code_lengths = [0u8; 19];
                        for slot in CODE_LENGTH_ORDER.iter().take(code_length_count) {
                            code_lengths[*slot] = bits.take(3)? as u8;
                        }
                        let alphabet = Huffman::new(&code_lengths)?;
                        let total = literal_count + distance_count;
                        let mut lengths = Vec::with_capacity(total);
                        while lengths.len() < total {
                            match alphabet.decode(&mut bits)? {
                                value @ 0..=15 => lengths.push(value as u8),
                                16 => {
                                    let previous = *lengths.last().ok_or_else(|| {
                                        PngError::Deflate(
                                            "code-length repeat 16 with no previous length"
                                                .to_owned(),
                                        )
                                    })?;
                                    let repeat = 3 + bits.take(2)? as usize;
                                    lengths.extend(std::iter::repeat_n(previous, repeat));
                                }
                                17 => {
                                    let repeat = 3 + bits.take(3)? as usize;
                                    lengths.extend(std::iter::repeat_n(0u8, repeat));
                                }
                                other => {
                                    let repeat = 11 + bits.take(7)? as usize;
                                    if other != 18 || lengths.len() + repeat > total {
                                        return Err(PngError::Deflate(format!(
                                            "code-length symbol {other} with repeat {repeat}"
                                        )));
                                    }
                                    lengths.extend(std::iter::repeat_n(0u8, repeat));
                                }
                            }
                        }
                        if lengths.len() != total {
                            return Err(PngError::Deflate(format!(
                                "code-length run produced {} of {total}",
                                lengths.len()
                            )));
                        }
                        let (literal_lengths, distance_lengths) = lengths.split_at(literal_count);
                        if literal_lengths[256] == 0 {
                            return Err(PngError::Deflate(
                                "dynamic block has no end-of-block code".to_owned(),
                            ));
                        }
                        (
                            Huffman::new(literal_lengths)?,
                            Huffman::new(distance_lengths)?,
                        )
                    };
                    loop {
                        let symbol = literals.decode(&mut bits)?;
                        match symbol {
                            0..=255 => output.push(symbol as u8),
                            256 => break,
                            257..=285 => {
                                let slot = symbol as usize - 257;
                                let length = usize::from(LENGTH_BASE[slot])
                                    + bits.take(u32::from(LENGTH_EXTRA[slot]))? as usize;
                                let distance_symbol = distances.decode(&mut bits)?;
                                let slot = distance_symbol as usize;
                                if slot >= 30 {
                                    return Err(PngError::Deflate(format!(
                                        "distance symbol {distance_symbol} is reserved"
                                    )));
                                }
                                let distance = usize::from(DISTANCE_BASE[slot])
                                    + bits.take(u32::from(DISTANCE_EXTRA[slot]))? as usize;
                                if distance > output.len() {
                                    return Err(PngError::Deflate(format!(
                                        "back-reference {distance} reaches before the {}-byte output",
                                        output.len()
                                    )));
                                }
                                let start = output.len() - distance;
                                for step in 0..length {
                                    let byte = output[start + step];
                                    output.push(byte);
                                }
                            }
                            other => {
                                return Err(PngError::Deflate(format!(
                                    "literal symbol {other} is reserved"
                                )));
                            }
                        }
                    }
                }
                other => {
                    return Err(PngError::Deflate(format!("block type {other} is reserved")));
                }
            }
            if last == 1 {
                break;
            }
        }
        Ok(output)
    }

    /// Inflate a zlib stream (RFC 1950): two header bytes, the DEFLATE payload, Adler-32.
    fn inflate_zlib(data: &[u8], expected: Option<usize>) -> Result<Vec<u8>, PngError> {
        if data.len() < 6 {
            return Err(PngError::Zlib(format!(
                "stream is {} bytes, at least 6 are needed",
                data.len()
            )));
        }
        let (cmf, flg) = (data[0], data[1]);
        if cmf & 0x0f != 8 {
            return Err(PngError::Zlib(format!(
                "compression method {} is not deflate",
                cmf & 0x0f
            )));
        }
        if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 {
            return Err(PngError::Zlib(
                "header check bits do not make the pair a multiple of 31".to_owned(),
            ));
        }
        if flg & 0x20 != 0 {
            return Err(PngError::Zlib(
                "a preset dictionary is not used by PNG".to_owned(),
            ));
        }
        let tail = data.len() - 4;
        let body = data
            .get(2..tail)
            .ok_or_else(|| PngError::Zlib("stream is shorter than its header".to_owned()))?;
        let declared =
            u32::from_be_bytes([data[tail], data[tail + 1], data[tail + 2], data[tail + 3]]);
        let output = inflate(body, expected)?;
        let computed = adler32(&output);
        if computed != declared {
            return Err(PngError::Adler { declared, computed });
        }
        Ok(output)
    }

    /// The `IHDR` fields this decoder reads.
    struct PngHeader {
        width: usize,
        height: usize,
        bit_depth: u8,
        colour_type: u8,
        interlace: u8,
    }

    /// Walk the chunk list, verifying every CRC, and collect `IHDR` fields and the `IDAT` bytes.
    fn parse_chunks(file: &[u8]) -> Result<(PngHeader, Vec<u8>), PngError> {
        const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        if file.len() < 8 || file[..8] != SIGNATURE {
            let mut signature = [0u8; 8];
            let copy = file.len().min(8);
            signature[..copy].copy_from_slice(&file[..copy]);
            return Err(PngError::Signature(signature));
        }
        let mut offset = 8usize;
        let mut header: Option<PngHeader> = None;
        let mut compressed = Vec::new();
        let mut saw_end = false;
        while offset < file.len() {
            let length = be_u32(file, offset)? as usize;
            let kind_bytes = file
                .get(offset + 4..offset + 8)
                .ok_or(PngError::Truncated {
                    offset,
                    needed: 4,
                    length: file.len(),
                })?;
            let kind = String::from_utf8_lossy(kind_bytes).into_owned();
            let body_start = offset + 8;
            let body_end = body_start
                .checked_add(length)
                .ok_or_else(|| PngError::Chunk {
                    kind: kind.clone(),
                    problem: format!("length {length} overflows"),
                })?;
            let body = file.get(body_start..body_end).ok_or(PngError::Truncated {
                offset: body_start,
                needed: length,
                length: file.len(),
            })?;
            let declared = be_u32(file, body_end)?;
            // The CRC covers the type and the body, not the length.
            let mut covered = Vec::with_capacity(4 + body.len());
            covered.extend_from_slice(kind_bytes);
            covered.extend_from_slice(body);
            let computed = crc32(&covered);
            if computed != declared {
                return Err(PngError::Crc {
                    kind,
                    declared,
                    computed,
                });
            }
            match kind.as_str() {
                "IHDR" => {
                    if body.len() != 13 {
                        return Err(PngError::Header(format!(
                            "IHDR is {} bytes, 13 expected",
                            body.len()
                        )));
                    }
                    let dimension = |slot: &[u8]| -> Result<usize, PngError> {
                        let value = u32::from_be_bytes(
                            slot.try_into()
                                .map_err(|_| PngError::Header("dimension".to_owned()))?,
                        ) as usize;
                        if value == 0 {
                            return Err(PngError::Header("a dimension is zero".to_owned()));
                        }
                        Ok(value)
                    };
                    if body[10] != 0 || body[11] != 0 {
                        return Err(PngError::Header(format!(
                            "compression {} / filter {} must both be 0",
                            body[10], body[11]
                        )));
                    }
                    header = Some(PngHeader {
                        width: dimension(&body[0..4])?,
                        height: dimension(&body[4..8])?,
                        bit_depth: body[8],
                        colour_type: body[9],
                        interlace: body[12],
                    });
                }
                "IDAT" => compressed.extend_from_slice(body),
                "IEND" => {
                    saw_end = true;
                    break;
                }
                _ => {}
            }
            offset = body_end + 4;
        }
        let header = header.ok_or_else(|| PngError::Header("no IHDR chunk".to_owned()))?;
        if !saw_end {
            return Err(PngError::Chunk {
                kind: "IEND".to_owned(),
                problem: "no IEND chunk: the file is truncated".to_owned(),
            });
        }
        if compressed.is_empty() {
            return Err(PngError::Chunk {
                kind: "IDAT".to_owned(),
                problem: "no image data".to_owned(),
            });
        }
        Ok((header, compressed))
    }

    /// A big-endian `u32` at `offset`, or a typed truncation.
    fn be_u32(file: &[u8], offset: usize) -> Result<u32, PngError> {
        let bytes = file.get(offset..offset + 4).ok_or(PngError::Truncated {
            offset,
            needed: 4,
            length: file.len(),
        })?;
        Ok(u32::from_be_bytes(bytes.try_into().map_err(|_| {
            PngError::Chunk {
                kind: "length".to_owned(),
                problem: "not four bytes".to_owned(),
            }
        })?))
    }

    /// Bytes per pixel of a full PNG pixel, before any reduction to RGB.
    fn png_bpp(colour_type: u8) -> Result<usize, PngError> {
        Ok(match colour_type {
            0 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            other => {
                return Err(PngError::Unsupported(format!(
                    "colour type {other} (palette types 3 are not supported)"
                )));
            }
        })
    }

    /// Undo the per-scanline filter (PNG spec §9.2).
    fn unfilter(raw: &[u8], height: usize, stride: usize, bpp: usize) -> Result<Vec<u8>, PngError> {
        let expected = height * (stride + 1);
        if raw.len() != expected {
            return Err(PngError::Image(format!(
                "{} bytes of scanlines, {expected} expected for {height} rows of {stride} bytes",
                raw.len()
            )));
        }
        let mut out = vec![0u8; height * stride];
        for y in 0..height {
            let filter = raw[y * (stride + 1)];
            let source = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
            let (before, after) = out.split_at_mut(y * stride);
            let row = &mut after[..stride];
            let previous: Option<&[u8]> = if y == 0 {
                None
            } else {
                Some(&before[(y - 1) * stride..])
            };
            for x in 0..stride {
                let a = if x >= bpp { i32::from(row[x - bpp]) } else { 0 };
                let b = previous.map_or(0, |line| i32::from(line[x]));
                let c = if x >= bpp {
                    previous.map_or(0, |line| i32::from(line[x - bpp]))
                } else {
                    0
                };
                let predictor = match filter {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => (a + b) / 2,
                    4 => {
                        // Paeth: whichever of a, b, c is closest to a + b - c.
                        let p = a + b - c;
                        let pa = (p - a).abs();
                        let pb = (p - b).abs();
                        let pc = (p - c).abs();
                        if pa <= pb && pa <= pc {
                            a
                        } else if pb <= pc {
                            b
                        } else {
                            c
                        }
                    }
                    other => return Err(PngError::Filter { filter: other }),
                };
                // Modulo 256 is applied by the cast; a byte plus a byte never overflows i32.
                row[x] = (i32::from(source[x]) + predictor).rem_euclid(256) as u8;
            }
        }
        Ok(out)
    }

    /// Decode a PNG file to interleaved 8-bit RGB, the way `Image.convert("RGB")` does.
    fn decode_png(bytes: &[u8]) -> Result<DecodedImage, PngError> {
        let (header, compressed) = parse_chunks(bytes)?;
        if header.bit_depth != 8 {
            return Err(PngError::Unsupported(format!(
                "bit depth {} (only 8 is supported)",
                header.bit_depth
            )));
        }
        if header.interlace != 0 {
            return Err(PngError::Unsupported(format!(
                "interlace method {} (only 0, none, is supported)",
                header.interlace
            )));
        }
        let bpp = png_bpp(header.colour_type)?;
        let stride = header
            .width
            .checked_mul(bpp)
            .ok_or_else(|| PngError::Image("row stride overflows".to_owned()))?;
        let scanline_bytes = header
            .height
            .checked_mul(stride + 1)
            .ok_or_else(|| PngError::Image("scanline buffer overflows".to_owned()))?;
        let raw = inflate_zlib(&compressed, Some(scanline_bytes))?;
        let scanlines = unfilter(&raw, header.height, stride, bpp)?;
        // `Image.convert("RGB")` for the supported modes, exactly as `preprocess::Mode` defines
        // it: RGB unchanged, RGBA and LA drop alpha, L and LA replicate grey.
        let pixel_count = header.width * header.height;
        let mut rgb = Vec::with_capacity(pixel_count * 3);
        for pixel in scanlines.chunks_exact(bpp) {
            match header.colour_type {
                0 | 4 => rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]),
                2 | 6 => rgb.extend_from_slice(&pixel[..3]),
                other => {
                    return Err(PngError::Unsupported(format!("colour type {other}")));
                }
            }
        }
        if rgb.len() != pixel_count * 3 {
            return Err(PngError::Image(format!(
                "produced {} RGB bytes, {} expected",
                rgb.len(),
                pixel_count * 3
            )));
        }
        let mode = match header.colour_type {
            0 => PreprocessMode::L,
            4 => PreprocessMode::La,
            6 => PreprocessMode::Rgba,
            _ => PreprocessMode::Rgb,
        };
        Ok(DecodedImage {
            rgb,
            width: header.width,
            height: header.height,
            colour_type: header.colour_type,
            bit_depth: header.bit_depth,
            mode,
        })
    }

    // =========================================================================================
    // io helpers
    // =========================================================================================

    /// SHA-256, lowercase hex. The library's own function, not a second implementation.
    fn sha256(bytes: &[u8]) -> String {
        paramend::export::sha256(bytes)
    }

    fn sha256_file(path: &Path) -> Result<String> {
        Ok(sha256(&fs::read(path)?))
    }

    /// Peak resident set size, read from `/proc/self/status` when the platform has it.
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

    /// Write JSON atomically: a temporary sibling then a rename, so a reader never sees half.
    fn atomic_json(path: &Path, value: &Value) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temporary = path.with_extension("json.tmp");
        fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
        fs::rename(&temporary, path)?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A fixed 8-bit PNG built here, so the decoder is tested on bytes whose pixels are
        /// known independently of any file on disk. Every scanline is a DEFLATE *stored* block,
        /// which is legal and exercises the stored path plus the filter path with no Huffman
        /// coding involved; real corpus files exercise fixed and dynamic blocks through
        /// `paramend infer` itself.
        fn build_png(width: usize, height: usize, colour_type: u8, pixels: &[u8]) -> Vec<u8> {
            let bpp = png_bpp(colour_type).unwrap_or(1);
            let stride = width * bpp;
            let mut raw = Vec::with_capacity(height * (stride + 1));
            for y in 0..height {
                raw.push(0u8); // filter 0
                raw.extend_from_slice(&pixels[y * stride..(y + 1) * stride]);
            }
            let mut deflate = Vec::new();
            let chunks: Vec<&[u8]> = raw.chunks(65_535).collect();
            for (index, chunk) in chunks.iter().enumerate() {
                let last = index + 1 == chunks.len();
                deflate.push(if last { 0x01 } else { 0x00 });
                let length = u16::try_from(chunk.len()).unwrap_or(65_535);
                deflate.extend_from_slice(&length.to_le_bytes());
                deflate.extend_from_slice(&(!length).to_le_bytes());
                deflate.extend_from_slice(chunk);
            }
            let mut zlib = vec![0x78, 0x01];
            zlib.extend_from_slice(&deflate);
            zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

            let mut file = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
            let mut ihdr = Vec::new();
            ihdr.extend_from_slice(&(width as u32).to_be_bytes());
            ihdr.extend_from_slice(&(height as u32).to_be_bytes());
            ihdr.extend_from_slice(&[8, colour_type, 0, 0, 0]);
            for (kind, body) in [(*b"IHDR", ihdr), (*b"IDAT", zlib), (*b"IEND", Vec::new())] {
                file.extend_from_slice(&(body.len() as u32).to_be_bytes());
                file.extend_from_slice(&kind);
                file.extend_from_slice(&body);
                let mut covered = Vec::from(kind);
                covered.extend_from_slice(&body);
                file.extend_from_slice(&crc32(&covered).to_be_bytes());
            }
            file
        }

        #[test]
        fn crc32_and_adler32_match_the_reference_vectors() {
            assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
            assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
            assert_eq!(adler32(b""), 1);
        }

        #[test]
        fn a_png_round_trips_through_the_decoder() -> Result<()> {
            let (width, height) = (7usize, 5usize);
            let pixels: Vec<u8> = (0..width * height * 3)
                .map(|index| u8::try_from((index * 31 + 7) % 256).unwrap_or_default())
                .collect();
            let decoded = decode_png(&build_png(width, height, 2, &pixels))?;
            assert_eq!((decoded.width, decoded.height), (width, height));
            assert_eq!(decoded.rgb, pixels, "RGB round trip");
            assert_eq!(decoded.mode, PreprocessMode::Rgb);
            Ok(())
        }

        #[test]
        fn grey_and_rgba_become_the_pixels_convert_rgb_produces() -> Result<()> {
            let grey = [0u8, 40, 128, 200, 255, 1];
            let decoded = decode_png(&build_png(3, 2, 0, &grey))?;
            assert_eq!(
                decoded.rgb,
                vec![
                    0, 0, 0, 40, 40, 40, 128, 128, 128, 200, 200, 200, 255, 255, 255, 1, 1, 1
                ]
            );
            assert_eq!(decoded.mode, PreprocessMode::L);
            let rgba = [10u8, 20, 30, 255, 40, 50, 60, 0];
            let decoded = decode_png(&build_png(2, 1, 6, &rgba))?;
            assert_eq!(decoded.rgb, vec![10, 20, 30, 40, 50, 60]);
            assert_eq!(decoded.mode, PreprocessMode::Rgba);
            Ok(())
        }

        #[test]
        fn a_corrupt_png_fails_instead_of_decoding_to_garbage() {
            let png = build_png(4, 4, 2, &[9u8; 4 * 4 * 3]);
            // Flip a payload byte: the chunk CRC must catch it.
            let mut broken = png.clone();
            let position = broken.len() - 20;
            broken[position] ^= 0xff;
            assert!(matches!(
                decode_png(&broken),
                Err(PngError::Crc { .. } | PngError::Adler { .. } | PngError::Deflate(_))
            ));
            // A truncated file must be rejected rather than yielding short pixels.
            assert!(decode_png(&png[..png.len() - 6]).is_err());
            // Non-PNG bytes must be rejected by signature.
            assert!(matches!(
                decode_png(b"not a png at all"),
                Err(PngError::Signature(_))
            ));
        }

        #[test]
        fn unsupported_png_forms_are_named_not_guessed() {
            let mut png = build_png(4, 4, 2, &[0u8; 4 * 4 * 3]);
            // IHDR's bit-depth byte: signature 8 + length 4 + type 4 + 8 (w, h) = 24.
            assert_eq!(png[24], 8, "IHDR bit depth lives at offset 24");
            png[24] = 16;
            // Re-checksum IHDR so the failure is the bit depth, not the CRC.
            let mut covered = Vec::from(&b"IHDR"[..]);
            covered.extend_from_slice(&png[16..16 + 13]);
            png[29..33].copy_from_slice(&crc32(&covered).to_be_bytes());
            assert!(matches!(
                decode_png(&png),
                Err(PngError::Unsupported(ref problem)) if problem.contains("bit depth 16")
            ));
        }

        #[test]
        fn the_task_parser_names_what_is_unsupported() {
            assert_eq!(
                parse_task("detect").map(Task::name).unwrap_or_default(),
                "detect"
            );
            let error = parse_task("ocr").err().map(|error| format!("{error:#}"));
            let message = error.unwrap_or_default();
            assert!(message.contains("unsupported task `ocr`"), "{message}");
            assert!(message.contains("detect"), "{message}");
        }

        #[test]
        fn the_format_parser_refuses_anything_but_onnx() {
            assert_eq!(
                parse_export_format("onnx")
                    .map(ExportFormat::name)
                    .unwrap_or_default(),
                "onnx"
            );
            assert_eq!(
                parse_export_format("ONNX")
                    .map(ExportFormat::name)
                    .unwrap_or_default(),
                "onnx"
            );
            let error = parse_export_format("tflite")
                .err()
                .map(|error| format!("{error:#}"))
                .unwrap_or_default();
            assert!(error.contains("unsupported format `tflite`"), "{error}");
        }
    }
}

/// Write a JSON document through a temporary sibling and rename, so a partial file
/// is never left in place of a receipt.
fn write_json(path: &std::path::Path, value: &impl serde::Serialize) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&temporary, path)?;
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_target(false).init();
    match Cli::parse().command {
        Command::ComposeSupervision {
            config,
            state,
            zero_update,
            output,
            report,
        } => {
            let c = paramend::supervision::Config::load(&config)?;
            match (state, zero_update) {
                (Some(state), false) => {
                    paramend::supervision::compose(&c, &state, &output, &report)?;
                }
                (None, true) => {
                    paramend::supervision::compose_zero_update(&c, &output, &report)?;
                }
                _ => anyhow::bail!("give exactly one of --state or --zero-update"),
            }
        }
        Command::ControlSupervision {
            config,
            state,
            split,
            output,
        } => {
            let c = paramend::supervision::Config::load(&config)?;
            paramend::supervision::controls(&c, state.as_deref(), &split, &output)?;
        }
        Command::DiagnoseSupervision {
            config,
            state,
            objective,
            sample,
            fd_limit,
            output,
        } => {
            let c = paramend::supervision::Config::load(&config)?;
            let task = objective.map(|name| {
                if name == "mask" {
                    paramend::supervision::Task::Mask
                } else if name == "detection" {
                    paramend::supervision::Task::Detection
                } else if name == "text" {
                    paramend::supervision::Task::Text
                } else if name == "reader" {
                    paramend::supervision::Task::Reader
                } else if name == "count" {
                    paramend::supervision::Task::Count
                } else if name == "text_value" {
                    paramend::supervision::Task::TextValue
                } else if name == "box_reference" {
                    paramend::supervision::Task::BoxReference
                } else {
                    paramend::supervision::Task::Semantic
                }
            });
            paramend::supervision::gradients_with_limit(
                &c,
                &sample,
                state.as_deref(),
                task,
                fd_limit,
                &output,
            )?;
        }
        Command::AuxGradients {
            config,
            state,
            sample,
            output,
        } => {
            let c = paramend::supervision::Config::load(&config)?;
            paramend::supervision::aux_gradients(&c, &sample, state.as_deref(), &output)?;
        }
        Command::AuditSemanticContract {
            config,
            sample,
            output,
        } => {
            let c = paramend::supervision::Config::load(&config)?;
            paramend::supervision::semantic_contract(&c, &sample, &output)?;
        }
        Command::ValidateSupervision { config, output } => {
            let c = paramend::supervision::Config::load(&config)?;
            let report = paramend::supervision::describe(&c)?;
            std::fs::write(output, serde_json::to_vec_pretty(&report)?)?;
        }
        Command::AdmitComparison { protocol, output } => {
            let p: paramend::supervision::comparison::Protocol =
                serde_json::from_slice(&fs::read(&protocol)?)?;
            let verdict = paramend::supervision::comparison::admit(&p)?;
            paramend::supervision::comparison::write_verdict(&verdict, &output)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "admitted": verdict.admitted,
                    "changed_observed": verdict.changed_observed,
                    "mismatches": verdict.mismatches.len(),
                }))?
            );
            if !verdict.admitted {
                std::process::exit(3);
            }
        }
        Command::TrainSupervision {
            config,
            resume,
            stop_after,
        } => {
            let c = paramend::supervision::Config::load(&config)?;
            let state = paramend::supervision::train(&c, resume.as_deref(), stop_after)?;
            println!("{}", state.display());
        }
        Command::EvaluateSupervision {
            config,
            state,
            split,
            output,
            composed,
            trained,
        } => {
            let c = paramend::supervision::Config::load(&config)?;
            paramend::supervision::evaluate_weights(
                &c,
                state.as_deref(),
                trained.as_deref(),
                &split,
                &output,
                composed.as_deref(),
            )?;
        }
        Command::PrepareSupervision {
            model,
            manifest,
            cache,
        } => {
            paramend::supervision::prepare(&model, &manifest, &cache)?;
        }
        Command::Describe {
            model,
            compact,
            composition,
            contract,
            specialist,
            precision_policy,
            archive,
            image,
            rgb,
            rgb_size,
            options,
            output,
        } => {
            let options = if let Some(path) = options {
                serde_json::from_slice(&fs::read(path)?)?
            } else {
                paramend::perception::DescribeOptions::default()
            };
            let (rgb, size) = match (image, rgb, rgb_size) {
                (Some(path), None, None) => {
                    let image = image::open(path)?.into_rgb8();
                    (
                        image.as_raw().to_vec(),
                        [image.width() as usize, image.height() as usize],
                    )
                }
                (None, Some(path), Some(size)) => {
                    let (width, height) = size
                        .split_once('x')
                        .ok_or_else(|| anyhow::anyhow!("--rgb-size must be WIDTHxHEIGHT"))?;
                    let width: usize = width.parse()?;
                    let height: usize = height.parse()?;
                    let bytes = fs::read(path)?;
                    anyhow::ensure!(
                        width > 0
                            && height > 0
                            && width.checked_mul(height).and_then(|n| n.checked_mul(3))
                                == Some(bytes.len()),
                        "raw RGB extent differs from --rgb-size"
                    );
                    (bytes, [width, height])
                }
                _ => anyhow::bail!("provide either --image or --rgb with --rgb-size"),
            };
            let model = if compact {
                if let (Some(contract_path), Some(specialist)) = (&contract, &specialist) {
                    let contract: paramend::specialist::Contract =
                        serde_json::from_slice(&fs::read(contract_path)?)?;
                    let reduced = fs::read(specialist)?;
                    match &archive {
                        Some(source) => paramend::perception::Mirage::load_specialist(
                            reduced,
                            &fs::read(source)?,
                            &contract,
                        )?,
                        None => paramend::perception::Mirage::open_specialist(reduced, &contract)?,
                    }
                } else if let Some(receipt) = composition.or(precision_policy) {
                    let source = archive
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("--archive is required here"))?;
                    paramend::perception::Mirage::load_compact_receipt(source, &receipt)?
                } else {
                    let source = archive
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("--archive is required here"))?;
                    paramend::perception::Mirage::load_compact(source)?
                }
            } else {
                let source = archive
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("--archive is required for the FP32 path"))?;
                paramend::perception::Mirage::load(
                    &model.ok_or_else(|| anyhow::anyhow!("FP32 model required"))?,
                    source,
                )?
            };
            let result = model.describe(&rgb, size, &options)?;
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(output, serde_json::to_vec_pretty(&result)?)?;
        }
        Command::DeriveSpecialist {
            source,
            contract,
            output,
            report,
        } => {
            let contract: paramend::specialist::Contract =
                serde_json::from_slice(&fs::read(&contract)?)?;
            let source_bytes = fs::read(&source)?;
            let reduction = paramend::specialist::reduce(&source_bytes, &contract)?;
            let bound_path = output.with_extension("contract.json");
            anyhow::ensure!(
                output != report && bound_path != report,
                "specialist output paths overlap"
            );
            for path in [&output, &report, &bound_path] {
                anyhow::ensure!(!path.exists(), "refusing to overwrite {}", path.display());
            }
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&output)?
                .write_all(&reduction.bytes)?;
            let mut bound = contract.clone();
            bound.artifact_sha256 = Some(reduction.artifact_sha256.clone());
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&bound_path)?
                .write_all(&serde_json::to_vec_pretty(&bound)?)?;
            let partition = paramend::specialist::Partition::canonical()?;
            let mut owners = Vec::new();
            for record in &reduction.removed {
                owners.push(serde_json::json!({
                    "record": record,
                    "owner": partition.owner(*record),
                }));
            }
            let receipt = serde_json::json!({
                "schema_version": 1,
                "kind": "paramend-specialist-derivation",
                "contract": bound,
                "bound_contract_path": bound_path,
                "source": {
                    "path": source,
                    "sha256": reduction.source_sha256,
                    "bytes": reduction.source_bytes,
                },
                "artifact": {
                    "path": output,
                    "sha256": reduction.artifact_sha256,
                    "bytes": reduction.artifact_bytes,
                },
                "retained_records": reduction.retained_records,
                "removed_records": reduction.removed_records,
                "retained_payload_bytes": reduction.retained_bytes,
                "removed_payload_bytes": reduction.removed_bytes,
                "removed_ownership": owners,
                "contract_identity_superseded": reduction.contract_identity_superseded,
                "next_step": "deploy the artifact with the generated bound_contract_path; the input contract is unchanged",
                "container": "original 806-slot directory, header and codebook preserved; removed payloads are zero-byte RAW tombstones",
                "compatibility": "Paramend-derived artifact. Not an original Cactus archive and no original-runtime compatibility is claimed.",
            });
            if let Some(parent) = report.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&report)?
                .write_all(&serde_json::to_vec_pretty(&receipt)?)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "artifact_sha256": receipt["artifact"]["sha256"],
                    "artifact_bytes": receipt["artifact"]["bytes"],
                    "removed_records": receipt["removed_records"],
                    "retained_records": receipt["retained_records"],
                }))?
            );
        }
        Command::SpecialistInfo {
            artifact,
            source,
            contract,
            output,
        } => {
            let contract: paramend::specialist::Contract =
                serde_json::from_slice(&fs::read(&contract)?)?;
            let specialist = match &source {
                Some(source) => paramend::specialist::Specialist::load(
                    fs::read(&artifact)?,
                    &fs::read(source)?,
                    &contract,
                )?,
                None => paramend::specialist::Specialist::open(fs::read(&artifact)?, &contract)?,
            };
            let partition = paramend::specialist::Partition::canonical()?;
            // A reduced archive generally has no tokenizer and no reader charset, so the
            // canonical-archive inspector refuses it by design. Report the directory facts
            // this command needs instead of weakening that inspector.
            let bytes = fs::read(&artifact)?;
            let archive = paramend::compact::Archive::parse(&bytes)?;
            let mut dtype_counts: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            for entry in &archive.entries {
                *dtype_counts.entry(entry.dtype.to_string()).or_insert(0) += 1;
            }
            let info = serde_json::json!({
                "records": archive.entries.len(),
                "bytes": bytes.len(),
                "dtype_counts": dtype_counts,
                "payload_bytes": archive.entries.iter().map(|e| e.bytes).sum::<usize>(),
            });
            let required = partition.required(&contract);
            let removed = partition.removed(&contract, archive.entries.len());
            let components: Vec<&str> = contract
                .required_components()
                .into_iter()
                .map(|c| c.name())
                .collect();
            let report = serde_json::json!({
                "schema_version": 1,
                "kind": "paramend-specialist-info",
                "contract": contract,
                "artifact_sha256": specialist.artifact_sha256(),
                "retained_records": specialist.retained_records(),
                "removed_records": specialist.removed_records(),
                "components": components,
                "retained_record_ids": required,
                "removed_record_ids": removed,
                "archive": info,
                "unsupported_request_behaviour": "describe returns an explicit error naming the absent capability; it never returns an empty successful result",
            });
            write_json(&output, &report)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::SpecialistEquivalence {
            source,
            specialist,
            contract,
            images,
            options,
            output,
        } => {
            let contract: paramend::specialist::Contract =
                serde_json::from_slice(&fs::read(&contract)?)?;
            let options: paramend::perception::DescribeOptions = match options {
                Some(path) => serde_json::from_slice(&fs::read(path)?)?,
                None => paramend::perception::DescribeOptions::default(),
            };
            let source_bytes = fs::read(&source)?;
            let reduced = fs::read(&specialist)?;
            anyhow::ensure!(!images.is_empty(), "no comparison images");
            let full = paramend::perception::Mirage::load_compact(&source)?;
            let scoped = paramend::perception::Mirage::load_specialist(
                reduced.clone(),
                &source_bytes,
                &contract,
            )?;
            let mut rows = Vec::new();
            for path in &images {
                let image = image::open(path)?.into_rgb8();
                let size = [image.width() as usize, image.height() as usize];
                let rgb = image.as_raw();
                let reference = full.describe(rgb, size, &options)?;
                let selective = scoped.describe(rgb, size, &options)?;
                let boxes = |r: &paramend::perception::PerceptionResult| {
                    r.regions
                        .iter()
                        .map(|x| {
                            serde_json::json!({
                                "kind": x.kind,
                                "reference": x.reference,
                                "box_pixels": x.box_pixels,
                                "box_canvas": x.box_canvas,
                                "cell": x.cell,
                                "score": x.score,
                            })
                        })
                        .collect::<Vec<_>>()
                };
                let a = boxes(&reference);
                let b = boxes(&selective);
                let count_equal = reference.regions.len() == selective.regions.len();
                let order_equal = a == b;
                let max_abs = if count_equal {
                    reference
                        .regions
                        .iter()
                        .zip(&selective.regions)
                        .flat_map(|(x, y)| {
                            x.box_pixels
                                .iter()
                                .chain(x.box_canvas.iter())
                                .zip(y.box_pixels.iter().chain(y.box_canvas.iter()))
                                .map(|(p, q)| (p - q).abs())
                        })
                        .fold(0f32, f32::max)
                } else {
                    f32::INFINITY
                };
                let masks_equal = reference
                    .regions
                    .iter()
                    .zip(&selective.regions)
                    .all(|(x, y)| x.mask == y.mask && x.mask_outlines == y.mask_outlines)
                    && count_equal;
                rows.push(serde_json::json!({
                    "image": path,
                    "size": size,
                    "reference_regions": reference.regions.len(),
                    "specialist_regions": selective.regions.len(),
                    "count_equal": count_equal,
                    "regions_identical": order_equal,
                    "max_absolute_box_difference": max_abs,
                    "masks_identical": masks_equal,
                    "reference_tokens": reference.tokens.len(),
                    "specialist_tokens": selective.tokens.len(),
                    "reference_architecture": reference.architecture,
                    "specialist_architecture": selective.architecture,
                    "reference_seconds": reference.seconds,
                    "specialist_seconds": selective.seconds,
                }));
            }
            let all_equal = rows.iter().all(|r| {
                r["count_equal"] == true
                    && r["regions_identical"] == true
                    && r["max_absolute_box_difference"]
                        .as_f64()
                        .is_some_and(|v| v == 0.)
            });
            let report = serde_json::json!({
                "schema_version": 1,
                "kind": "paramend-specialist-equivalence",
                "contract": contract,
                "source_sha256": paramend::semantic::paramend_sha256(&source_bytes),
                "specialist_sha256": paramend::semantic::paramend_sha256(&reduced),
                "options": options,
                "rule": "identical proposal count, identical proposal order and reference IDs, identical canvas and pixel geometry to zero absolute difference, identical masks when the mask component is retained",
                "modes": {
                    "reference": "canonical compact archive, every component present",
                    "specialist": "reduced archive, only declared components materialised",
                },
                "images": rows,
                "all_images_equal": all_equal,
            });
            write_json(&output, &report)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "all_images_equal": all_equal,
                    "images": report["images"].as_array().map(|v| v.len()),
                }))?
            );
            anyhow::ensure!(all_equal, "specialist differs from the full runtime");
        }
        Command::ReadRegion {
            archive,
            contract,
            specialist,
            image,
            box_xyxy,
            compare_full,
            output,
        } => {
            let contract: paramend::specialist::Contract =
                serde_json::from_slice(&fs::read(&contract)?)?;
            let coords: Vec<f32> = box_xyxy
                .split(',')
                .map(|v| v.trim().parse::<f32>())
                .collect::<std::result::Result<_, _>>()?;
            anyhow::ensure!(coords.len() == 4, "--box-xyxy needs four numbers");
            let bbox: [f32; 4] = [coords[0], coords[1], coords[2], coords[3]];
            let model = match &archive {
                Some(source) => paramend::perception::Mirage::load_specialist(
                    fs::read(&specialist)?,
                    &fs::read(source)?,
                    &contract,
                )?,
                None => paramend::perception::Mirage::open_specialist(
                    fs::read(&specialist)?,
                    &contract,
                )?,
            };
            let image = image::open(image)?.into_rgb8();
            let size = [image.width() as usize, image.height() as usize];
            let reading = model.read_region(image.as_raw(), size, bbox)?;
            let mut report = serde_json::json!({
                "schema_version": 1,
                "kind": "paramend-specialist-read-region",
                "contract": contract,
                "specialist_sha256": model.model_sha256(),
                "size": size,
                "box_pixels": bbox,
                "text": reading.text.text,
                "confidence": reading.text.confidence,
                "frames": reading.text.frames,
                "strip_width": reading.strip_width,
                "components_present": contract.required_components().into_iter().map(|c| c.name()).collect::<Vec<_>>(),
            });
            if compare_full {
                let source = archive.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("--compare-full requires --archive to load the reference model")
                })?;
                let full = paramend::perception::Mirage::load_compact(source)?;
                let reference = full.read_region(image.as_raw(), size, bbox)?;
                report["reference"] = serde_json::json!({
                    "text": reference.text.text,
                    "confidence": reference.text.confidence,
                    "frames": reference.text.frames,
                    "strip_width": reference.strip_width,
                });
                report["identical"] = serde_json::json!(
                    reference.text.text == reading.text.text
                        && reference.text.confidence.to_bits() == reading.text.confidence.to_bits()
                        && reference.text.frames == reading.text.frames
                        && reference.strip_width == reading.strip_width
                );
            }
            write_json(&output, &report)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::ModelInfo {
            archive,
            original,
            output,
        } => {
            let data = fs::read(&archive)?;
            let base = original.as_ref().map(fs::read).transpose()?;
            let info = paramend::compact::inspect_archive(&data, base.as_deref())?;
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(output, serde_json::to_vec_pretty(&info)?)?;
        }
        Command::Threshold {
            run,
            objective,
            beta,
            min_precision,
            min_recall,
            cost_fp,
            cost_fn,
            output,
            curve_stride,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::select_threshold(
                paramend::ThresholdRequest {
                    run,
                    objective,
                    parameters: ThresholdParameters {
                        beta,
                        min_precision,
                        min_recall,
                        cost_fp,
                        cost_fn,
                    },
                    output,
                    curve_stride,
                }
            )?)?
        ),
        #[cfg(feature = "study")]
        Command::Recover {
            db,
            older_than,
            dry_run,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::recover_stale_runs(
                &paramend::RecoveryOptions {
                    db,
                    older_than_seconds: older_than,
                    dry_run,
                }
            )?)?
        ),
        #[cfg(feature = "study")]
        Command::Verify { run } => println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "run":run,
                "verified_artifacts":paramend::verify_artifacts(&run)?,
            }))?
        ),
        Command::Train {
            config,
            stop_after,
            validate_only,
        } => {
            let text = fs::read_to_string(&config)?;
            let value: toml::Value = toml::from_str(&text)?;
            if value.get("task").is_some() {
                let c = paramend::training::Config::load(&config)?;
                if validate_only {
                    let manifest = paramend::training::validate_dataset(&c)?;
                    println!(
                        "validated {} records in {}",
                        manifest.records.len(),
                        c.manifest.display()
                    );
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&paramend::training::adaptation_summary(&c)?)?
                    );
                } else {
                    println!("{}", paramend::training::train(c, stop_after)?.display());
                }
            } else {
                ensure!(
                    !validate_only && stop_after.is_none(),
                    "legacy feature training does not support these flags"
                );
                #[cfg(feature = "study")]
                println!(
                    "{}",
                    paramend::train(paramend::load_config(&config)?)?.display()
                );
                #[cfg(not(feature = "study"))]
                anyhow::bail!("legacy feature training requires the study feature");
            }
        }
        Command::Adaptation { config, output } => {
            let c = paramend::training::Config::load(&config)?;
            let summary = paramend::training::adaptation_summary(&c)?;
            match output {
                Some(path) => fs::write(&path, serde_json::to_vec_pretty(&summary)?)?,
                None => println!("{}", serde_json::to_string_pretty(&summary)?),
            }
        }
        Command::EvaluateDetection {
            config,
            state,
            output,
        } => paramend::training::evaluate_checkpoint(&config, &state, &output)?,
        Command::EvaluateRecognition {
            config,
            state,
            output,
        } => {
            ensure!(
                paramend::training::Config::load(&config)?.task == "text-recognition",
                "evaluate-recognition requires a reader task"
            );
            paramend::training::evaluate_checkpoint(&config, &state, &output)?;
        }
        Command::SelectDetectionThreshold { run, output } => {
            paramend::training::select_operating_point(&run, &output)?
        }
        Command::ScoreExternal {
            config,
            state,
            split,
            confidence,
            output,
            sealed_final,
        } => paramend::training::score_external(
            &config,
            &state,
            &split,
            confidence,
            &output,
            sealed_final,
        )?,
        Command::PackageOcr {
            config,
            state,
            output,
            reader_state,
        } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&paramend::ocr_pipeline::package_native_ocr(
                    &config,
                    &state,
                    reader_state.as_deref(),
                    &output
                )?)?
            );
        }
        Command::InferOcr {
            model,
            package,
            config,
            state,
            image,
            output,
            canvas,
            confidence,
            max_regions,
            reader_state,
            flush_reader_subnormals,
            crop_padding,
        } => {
            let ocr = if let Some(package) = package {
                paramend::ocr_pipeline::AutomaticOcr::from_native_package(&package)?
            } else if let (Some(config), Some(state)) = (config, state) {
                paramend::ocr_pipeline::AutomaticOcr::from_specialization(&config, &state)?
            } else {
                paramend::ocr_pipeline::AutomaticOcr::from_checkpoint(
                    &model.ok_or_else(|| anyhow::anyhow!("model is required"))?,
                    canvas.unwrap_or(512),
                )?
            };
            let ocr = if let Some(state) = reader_state {
                ocr.with_reader_state(&state)?
            } else {
                ocr
            };
            let ocr = if flush_reader_subnormals {
                ocr.with_reader_subnormals_flushed()?
            } else {
                ocr
            };
            let ocr = ocr.with_crop_padding(crop_padding)?;
            let im = image::open(image)?.to_rgb8();
            let result = ocr.infer(
                im.as_raw(),
                [im.width() as usize, im.height() as usize],
                confidence,
                max_regions,
            )?;
            fs::write(output, serde_json::to_vec_pretty(&result)?)?;
        }
        Command::InferDetection {
            config,
            state,
            image,
            confidence,
            output,
        } => {
            let im = image::open(&image)?.to_rgb8();
            let model = paramend::training::DetectionModel::load(&config, &state)?;
            let predictions = model.infer(
                im.as_raw(),
                [im.width() as usize, im.height() as usize],
                confidence,
            )?;
            fs::write(output, serde_json::to_vec_pretty(&predictions)?)?;
        }
        Command::ScoreDetection {
            config,
            state,
            split,
            confidence,
            output,
            sealed_final,
        } => paramend::training::evaluate_selected(
            &config,
            &state,
            &split,
            confidence,
            &output,
            sealed_final,
        )?,
        Command::Report { run } => paramend::training::report(&run)?,
        #[cfg(feature = "study")]
        Command::Evaluate { run } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::evaluate(&run)?)?
        ),
        Command::Validate { features } => println!("{}", paramend::inspect_features(&features)?),
        Command::Encoder {
            fixture,
            checkpoint,
            output,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::encoder::verify(
                &fixture,
                &checkpoint,
                &output
            )?)?
        ),
        Command::NativeStem {
            fixture,
            checkpoint,
            output,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::verify_native_stem(
                &fixture,
                &checkpoint,
                &output
            )?)?
        ),
        Command::PreprocessParity {
            fixture,
            dataset,
            output,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::verify_preprocessing(
                &fixture, &dataset, &output
            )?)?
        ),
        Command::TrainNative {
            fixture,
            checkpoint,
            output,
            epochs,
            learning_rate,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::train_native_subnetwork(
                &fixture,
                &checkpoint,
                &output,
                epochs,
                learning_rate
            )?)?
        ),
        Command::Body {
            fixture,
            checkpoint,
            output,
            natural_walsh,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::verify_body(
                &fixture,
                &checkpoint,
                &output,
                natural_walsh
            )?)?
        ),
        Command::Stem {
            fixture,
            checkpoint,
            output,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::verify_stem(&fixture, &checkpoint, &output)?)?
        ),
        Command::Hconvglu {
            fixture,
            checkpoint,
            output,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::verify_hconvglu(
                &fixture,
                &checkpoint,
                &output
            )?)?
        ),
        Command::BenchHead {
            features,
            initial,
            output,
            steps,
            repeats,
            warmup,
            learning_rate,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&paramend::benchmark_head(paramend::BenchmarkOptions {
                features,
                initial,
                output,
                steps,
                repeats,
                warmup,
                learning_rate
            })?)?
        ),
        Command::Inspect { checkpoint, output } => {
            let report = paramend::inspect_checkpoint(&checkpoint, output.as_deref())?;
            if output.is_none() {
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
        }
        #[cfg(feature = "study")]
        Command::Sweep {
            config,
            learning_rates,
        } => {
            ensure!(
                !learning_rates.is_empty() && learning_rates.len() <= 32,
                "sweep budget is 1..32 trials"
            );
            let c = paramend::load_config(&config)?;
            let mut trials = Vec::new();
            for lr in learning_rates {
                let mut trial = c.clone();
                trial.learning_rate = lr;
                trial.validate()?;
                match paramend::train(trial){Ok(path)=>trials.push(serde_json::json!({"learning_rate":lr,"run":path,"status":"COMPLETED"})),Err(e)=>trials.push(serde_json::json!({"learning_rate":lr,"status":"FAILED","reason":format!("{e:#}")}))}
            }
            println!("{}", serde_json::to_string_pretty(&trials)?);
        }
        #[cfg(feature = "study")]
        Command::Compare { runs } => {
            ensure!(runs.len() >= 2, "need at least two runs");
            let mut rows = Vec::new();
            let mut hash = None;
            for path in runs {
                let s: paramend::RunSummary =
                    serde_json::from_slice(&fs::read(path.join("summary.json"))?)?;
                if let Some(h) = &hash {
                    ensure!(h == &s.feature_sha256, "datasets differ");
                }
                hash = Some(s.feature_sha256.clone());
                rows.push(s);
            }
            println!("{}", serde_json::to_string_pretty(&rows)?);
        }
        Command::Infer {
            model,
            image,
            task,
            canvas,
            confidence,
            nms_iou,
            output,
            expect_model_sha256,
        } => deployment::infer(deployment::InferRequest {
            model,
            image,
            task,
            config: paramend::InferConfig {
                confidence,
                nms_iou,
                canvas,
            },
            output,
            expect_model_sha256,
        })?,
        Command::Export {
            model,
            precision: _,
            training_state,
            operating_point,
            canvas,
            format,
            output,
            image,
            package_name,
            base_checkpoint,
            base_sha256,
            export_binary,
        } => deployment::export(deployment::ExportRequest {
            model,
            training_state,
            operating_point,
            canvas,
            format,
            output,
            image,
            package_name,
            base_checkpoint,
            base_sha256,
            export_binary,
        })?,
    }
    Ok(())
}
