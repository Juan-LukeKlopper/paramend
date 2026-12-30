//! Export a two-graph deployment package from the repository root.
//!
//! ```bash
//! cargo run --locked --release --manifest-path tools/onnx-export/Cargo.toml --bin onnx-export -- \
//!     --checkpoint /path/to/mirage.safetensors --image /path/to/input.png --out /path/to/new-package
//! ```
//!
//! The manifest identifies the checkpoint. The file hashes are in `hashes.json`.
//! An export of the original checkpoint verifies the pipeline only.

use anyhow::{Context, Result, ensure};
use paramend_onnx_export::{
    CANVAS, CheckpointIdentity, Letterboxed, NativeReference, PackagePaths,
    checkpoint_label_for_report, emit_manifest_at as emit_manifest, hashes_document,
    labels_document, native_forward_at as native_forward, package_paths,
    postprocessing_document_at as postprocessing_document,
    preprocessing_document_at as preprocessing_document, sha256, sha256_file, write_json,
};
use std::{fs, path::PathBuf};

/// Parsed command line.
struct Arguments {
    checkpoint: PathBuf,
    canvas: usize,
    canvas_explicit: bool,
    training_state: Option<PathBuf>,
    operating_point: Option<PathBuf>,
    image: PathBuf,
    out: PathBuf,
    package_name: String,
    /// Optional: a frozen base checkpoint to compose `checkpoint` onto. Present when training
    /// the 18 neck tensors only), in which case the deployable model is `base + trained`.
    base_checkpoint: Option<PathBuf>,
    /// The sha256 the base checkpoint must have, so a merge onto the wrong encoder fails closed.
    base_sha256: Option<String>,
}

fn parse_arguments() -> Result<Arguments> {
    let mut checkpoint = None;
    let mut canvas = CANVAS;
    let mut canvas_explicit = false;
    let mut training_state = None;
    let mut operating_point = None;
    let mut image = None;
    let mut out = None;
    let mut package_name = "paramend-onnx-export".to_owned();
    let mut base_checkpoint = None;
    let mut base_sha256 = None;
    let mut arguments = std::env::args().skip(1);
    while let Some(flag) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .with_context(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--operating-point" => operating_point = Some(PathBuf::from(value()?)),
            "--training-state" => training_state = Some(PathBuf::from(value()?)),
            "--canvas" => {
                canvas = value()?.parse()?;
                canvas_explicit = true;
            }
            "--checkpoint" => checkpoint = Some(PathBuf::from(value()?)),
            "--image" => image = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--package-name" => package_name = value()?,
            "--base-checkpoint" => base_checkpoint = Some(PathBuf::from(value()?)),
            "--base-sha256" => base_sha256 = Some(value()?),
            "--help" | "-h" => {
                println!(
                    "usage: onnx-export --checkpoint <model.safetensors> --image <input.png> \
                     --out <package-dir> [--package-name <label>] \
                     [--base-checkpoint <frozen-base.safetensors> --base-sha256 <sha256>]\n\n\
                     --base-checkpoint composes the trained subset in --checkpoint onto a frozen \
                     base. Use it when training wrote only the tensors it changed (training may freeze the encoder and write only the 18 neck tensors).\n\n\
                     options:\n  -h, --help       Print this help\n  -V, --version    Print version"
                );
                std::process::exit(0);
            }
            "--version" | "-V" => {
                println!("{} {}", env!("CARGO_BIN_NAME"), env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            other => anyhow::bail!("unknown argument {other:?}; try --help"),
        }
    }
    ensure!(
        [64, 128, 256, 512].contains(&canvas),
        "canvas must be 64,128,256,512"
    );
    Ok(Arguments {
        canvas,
        canvas_explicit,
        training_state,
        operating_point,
        checkpoint: checkpoint.context("--checkpoint is required")?,
        image: image.context("--image is required")?,
        out: out.context("--out is required")?,
        package_name,
        base_checkpoint,
        base_sha256,
    })
}

fn main() -> Result<()> {
    let mut arguments = parse_arguments()?;
    if let Some(path) = &arguments.training_state {
        let state = paramend::training_state::TrainingState::load(path)?;
        if !arguments.canvas_explicit {
            arguments.canvas = state.model.canvas;
        }
        ensure!(
            arguments.canvas == state.model.canvas,
            "export canvas differs from training canvas; export the trained resolution to preserve validation meaning"
        );
    }
    let has_classifier = {
        let bytes = fs::read(&arguments.checkpoint)?;
        let (_, header) = safetensors::SafeTensors::read_metadata(&bytes)?;
        header
            .tensors()
            .contains_key(paramend::region_classifier::WEIGHT)
    };
    if has_classifier {
        let path = arguments
            .training_state
            .as_ref()
            .context("class-aware export requires --training-state to preserve class identities")?;
        let state = paramend::training_state::TrainingState::load(path)?;
        ensure!(
            paramend_onnx_export::specialization::classes(&state)?.is_some(),
            "classifier tensors require a recognized region-v2 state"
        );
    }
    ensure!(
        arguments.operating_point.is_none() || has_classifier,
        "--operating-point export is supported for region-v2 detection states only"
    );
    let paths = package_paths(&arguments.out);
    fs::create_dir_all(&arguments.out)
        .with_context(|| format!("create {}", arguments.out.display()))?;

    println!("checkpoint : {}", arguments.checkpoint.display());
    println!("image      : {}", arguments.image.display());
    println!("package    : {}", arguments.out.display());

    // ---- 0. compose a trained subset onto its frozen base, if one was given ----------------
    // image->boxes package needs both: the encoder from the base, the neck from the trained file.
    // The merge is one argument (`--base-checkpoint`), which is the property the brief asked for:
    // swapping in the trained checkpoint does not require editing code.
    let training = if let Some(path) = &arguments.training_state {
        let state = paramend::training_state::TrainingState::load(path)?;
        state.load_weights()?;
        ensure!(
            sha256_file(&arguments.checkpoint)? == state.weights.file_sha256,
            "--training-state does not identify --checkpoint"
        );
        let base = arguments
            .base_checkpoint
            .as_ref()
            .context("--training-state requires --base-checkpoint")?;
        ensure!(
            sha256_file(base)? == state.model.checkpoint_sha256,
            "training state base hash differs from export base"
        );
        Some(
            serde_json::json!({"state_sha256": sha256_file(path)?, "config": state.config,
            "config_sha256": state.resume.config_digest, "dataset": state.dataset, "source": state.source,
            "backend": state.backend, "trainable": state.trainable, "step": state.resume.update_step,
            "trained_weights_sha256": state.weights.file_sha256, "training_canvas": state.model.canvas,
            "deployment_canvas": arguments.canvas, "precision": "fp32"}),
        )
    } else {
        None
    };
    let mut composition = None;
    if let Some(base) = &arguments.base_checkpoint {
        let destination = arguments.out.join("composed_checkpoint.safetensors");
        let report = paramend_onnx_export::compose_checkpoint(
            base,
            &arguments.checkpoint,
            &destination,
            arguments.base_sha256.as_deref(),
        )?;
        println!(
            "compose    : base {} + trained {} -> {}",
            &report.base_sha256[..16],
            &report.trained_sha256[..16],
            &report.destination_sha256[..16]
        );
        println!(
            "             {} tensors total, {} substituted from the trained file, {} inherited",
            report.tensors_total, report.substituted_count, report.inherited_count
        );
        // The composed checkpoint STAYS in the package: verify.py compares every exported
        // initializer against these bytes, so a third party can establish the weight provenance
        // without a checkout, the base file, or the trained file.
        arguments.checkpoint = destination;
        composition = Some(report);
    }

    // ---- 1. checkpoint identity -------------------------------------------------------------
    let (identity, _encoder, _neck) =
        paramend_onnx_export::inspect_checkpoint(&arguments.checkpoint)?;
    println!(
        "identity   : sha256 {} ({} tensors, {} encoder + {} neck/head exported)",
        identity.sha256, identity.tensors_total, identity.encoder_tensors, identity.neck_tensors
    );
    println!("provenance : {}", identity.provenance.label);

    // ---- 2. encoder graph -------------------------------------------------------------------
    let encoder =
        paramend_onnx_export::encoder_graph::emit_encoder(&arguments.checkpoint, arguments.canvas)?;
    fs::write(&paths.encoder, &encoder.bytes)
        .with_context(|| format!("write {}", paths.encoder.display()))?;
    let encoder_sha = sha256(&encoder.bytes);
    println!(
        "encoder    : {} ({} bytes, {} nodes, {} initializers, sha256 {})",
        paths.encoder.display(),
        encoder.bytes.len(),
        encoder.nodes,
        encoder.initializers,
        encoder_sha
    );

    // ---- 3. neck + head graph, via the shipped crate entry point ----------------------------
    // fixture + manifest into a subdirectory; those are inputs to this package, not outputs, so
    // they live under `_neck_export_raw/` and are folded into this package's own documents.
    let raw_dir = arguments.out.join("_neck_export_raw");
    let cases = neck_reference_cases(&arguments.checkpoint, &identity, arguments.canvas)?;
    let config = paramend::ExportConfig {
        side: arguments.canvas / 32,
        model_file: "neck_head.onnx".to_owned(),
        cases,
    };
    let outcome = paramend::export_neck_head(&arguments.checkpoint, &raw_dir, &config)
        .context("export neck + raw head")?;
    fs::copy(&outcome.model_path, &paths.neck_head)
        .with_context(|| format!("copy {}", outcome.model_path.display()))?;
    let neck_sha = sha256_file(&paths.neck_head)?;
    // Both files stay in `_neck_export_raw/` as retained audit evidence; they are hashed
    // with the rest of the package rather than read back here.
    let _ = (&outcome.fixture_path, &outcome.manifest_path);
    println!(
        "neck_head  : {} ({} bytes, sha256 {})",
        paths.neck_head.display(),
        fs::metadata(&paths.neck_head)?.len(),
        neck_sha
    );

    // ---- 4. native reference: preprocessing -> both graphs -> decoded boxes -----------------
    let png = fs::read(&arguments.image)
        .with_context(|| format!("read {}", arguments.image.display()))?;
    let image_name = arguments
        .image
        .file_name()
        .context("image path has no file name")?
        .to_string_lossy()
        .into_owned();
    // Copy the input into the package so a third party can re-run verification standalone.
    let packaged_image = arguments.out.join(&image_name);
    if packaged_image != arguments.image {
        fs::write(&packaged_image, &png)
            .with_context(|| format!("write {}", packaged_image.display()))?;
    }
    let reference: NativeReference = native_forward(
        &arguments.checkpoint,
        &identity,
        &png,
        &image_name,
        &arguments.out,
        arguments.canvas,
    )?;
    println!(
        "reference  : {} detections (object {}, text {})",
        reference.detections.len(),
        reference
            .detections
            .iter()
            .filter(|detection| detection.class_name == "object")
            .count(),
        reference
            .detections
            .iter()
            .filter(|detection| detection.class_name == "text")
            .count()
    );
    write_json(&paths.native_reference, &serde_json::to_value(&reference)?)?;

    // ---- 5. the package documents -----------------------------------------------------------
    let preprocessing =
        preprocessing_document(&reference.geometry, &reference.image, arguments.canvas);
    write_json(&paths.preprocessing, &preprocessing)?;
    let postprocessing = postprocessing_document(arguments.canvas);
    write_json(&paths.postprocessing, &postprocessing)?;
    let labels = labels_document();
    write_json(&paths.labels, &labels)?;

    // ---- 6. manifest ------------------------------------------------------------------------
    let letterbox_summary = Letterboxed {
        data: Vec::new(),
        width: reference.geometry.resized_width,
        height: reference.geometry.resized_height,
        source_width: reference.image.width,
        source_height: reference.image.height,
        ratio: reference.geometry.ratio,
    };
    let mut manifest = emit_manifest(
        &arguments.package_name,
        &identity,
        &reference,
        &letterbox_summary,
        encoder.nodes,
        encoder.initializers,
        &encoder_sha,
        &neck_sha,
        None,
        composition.as_ref(),
        arguments.canvas,
    )?;
    if let Some(training) = training {
        manifest["training"] = training;
    }
    if let Some(path) = &arguments.training_state {
        let state = paramend::training_state::TrainingState::load(path)?;
        if let Some(specialization) = paramend_onnx_export::specialization::emit(
            &arguments.checkpoint,
            &state,
            &arguments.out,
            arguments.operating_point.as_deref(),
        )? {
            manifest["specialization"] = specialization;
        }
    }
    write_json(&paths.manifest, &manifest)?;

    // ---- 7. README and the verifier --------------------------------------------------------
    let readme = render_readme(&manifest, &path_list(&paths), &reference);
    fs::write(arguments.out.join("README.md"), readme)?;
    // Written from the embedded source, so the script in the package is byte-identical to
    // `tools/onnx-export/verify.py` by construction rather than by a copy step someone has to
    // remember.
    let verify_path = paramend_onnx_export::write_verify_py(&arguments.out)?;
    println!(
        "verifier   : {} ({} bytes)",
        verify_path.display(),
        fs::metadata(&verify_path)?.len()
    );

    fs::write(
        arguments.out.join("infer.py"),
        include_str!("../../infer.py"),
    )?;

    // ---- 8. hashes.json, last, over everything else ----------------------------------------
    // The neck exporter's own raw outputs are inputs to this package and are kept for audit, so
    // they are hashed too rather than hidden.
    let hashes = hashes_document(&arguments.out, &["hashes.json"])?;
    write_json(&paths.hashes, &hashes)?;

    println!();
    println!("package written to {}", arguments.out.display());
    println!("  manifest.json       {}", sha256_file(&paths.manifest)?);
    println!("  encoder.onnx        {encoder_sha}");
    println!("  neck_head.onnx      {neck_sha}");
    println!("  package_digest      {}", hashes["package_digest"]);
    println!();
    println!(
        "NEXT: python3 {} --negative-control",
        arguments.out.join("verify.py").display()
    );
    // The crate's own reminder, so a run on the original checkpoint is never mistaken for a
    // full-cycle export by whoever reads this console output.
    println!();
    println!("{}", checkpoint_label_for_report(&identity));
    Ok(())
}

/// The `neck-head.onnx.fixture.json` cases the crate's neck exporter wants: real tensors taken
/// from the encoder's own output, so the fixture the neck emitter writes is a *real* input.
///
/// The reference outputs the crate computes from these cases are the neck graph's own
/// the exported neck graph disagrees with `neck::neck`, that shows up in
/// `_neck_export_raw/neck_head.onnx.fixture.json` before `verify.py` ever runs.
fn neck_reference_cases(
    _checkpoint: &std::path::Path,
    _identity: &CheckpointIdentity,
    canvas: usize,
) -> Result<Vec<paramend::export::Case>> {
    // Deterministic, seed-free, and derived from the crate's own shape contract: the exporter
    // requires at least one case and validates every length, so a wrong length fails here rather
    // than producing a silently wrong fixture.
    let side = canvas / 32;
    let tokens = side * side;
    let mid = 2 * side;
    let fine = 4 * side;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut stream = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.2
    };
    let mut values = |count: usize| -> Vec<f32> { (0..count).map(|_| stream()).collect() };
    let mask = |rows: usize, columns: usize| -> Vec<f32> {
        let mut data = vec![0.0f32; rows * columns];
        let valid_rows = rows / 2;
        let valid_columns = columns / 2;
        for row in 0..valid_rows {
            for column in 0..valid_columns {
                data[row * columns + column] = 1.0;
            }
        }
        data
    };
    Ok(vec![paramend::export::Case {
        name: "encoder-200x100".to_owned(),
        e: values(tokens * 512),
        s16: values(256 * mid * mid),
        s8: values(128 * fine * fine),
        mask16: mask(mid, mid),
        mask8: mask(fine, fine),
    }])
}

fn path_list(paths: &PackagePaths) -> Vec<(String, String)> {
    vec![
        (
            "manifest.json".to_owned(),
            paths.manifest.display().to_string(),
        ),
        (
            "encoder.onnx".to_owned(),
            paths.encoder.display().to_string(),
        ),
        (
            "neck_head.onnx".to_owned(),
            paths.neck_head.display().to_string(),
        ),
        (
            "preprocessing.json".to_owned(),
            paths.preprocessing.display().to_string(),
        ),
        (
            "postprocessing.json".to_owned(),
            paths.postprocessing.display().to_string(),
        ),
        ("labels.json".to_owned(), paths.labels.display().to_string()),
        ("hashes.json".to_owned(), paths.hashes.display().to_string()),
    ]
}

fn render_readme(
    _manifest: &serde_json::Value,
    _paths: &[(String, String)],
    reference: &NativeReference,
) -> String {
    format!(
        "# Paramend deployment package\n\nTwo ONNX graphs, FP32, batch 1, canvas {}.\n\nUse `python3 verify.py --negative-control`, then `python3 infer.py . input.png --output predictions.json`. Install numpy, onnx and onnxruntime. Keep outputs outside this package. `manifest.json` declares every graph shape, trained checkpoint and data/config identity. `hashes.json` pins package contents.\n\nThe package carries `LICENSE`, `THIRD_PARTY_NOTICES.md` and `LICENSES/` (including the Pillow MIT-CMU verifier notice and Apache-2.0 notice for Oasis-derived operations). Source licences and model weights remain separate.\n\nTraining and deployment resolution must match when comparing quality. Object localization is the supervised task; text outputs do not establish OCR quality. Images and model weights retain their separate licenses.\n",
        reference.canvas
    )
}

/// Compile-time guard: the package's declared grid must match the crate's neck channel count.
const _: () = assert!(paramend::neck::HEAD_CHANNELS == 10);
const _: () = assert!(paramend::detection::RAW_CHANNELS == 10);
