//! Run native OCR on a declared real-image split. Score saved outputs independently with
use anyhow::{Context, Result, ensure};
use burn::backend::NdArray;
use clap::Parser;
use paramend::ocr_pipeline::{AutomaticOcr, MIRAGE_CHARSET, OcrPipeline};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long, required_unless_present = "compact", conflicts_with = "compact")]
    model: Option<PathBuf>,
    /// Use the complete original Mirage graph rather than the historical OCR slice.
    #[arg(long, requires = "archive")]
    complete: bool,
    /// Genuine compact graph; requires no FP32 checkpoint.
    #[arg(long, requires = "archive")]
    compact: bool,
    #[arg(long)]
    archive: Option<PathBuf>,
    #[arg(long, requires = "compact")]
    composition: Option<PathBuf>,
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long, default_value = "validation")]
    split: String,
    #[arg(long, default_value_t = 512)]
    canvas: usize,
    #[arg(long, default_value_t = 0.3)]
    confidence: f32,
    #[arg(long, requires = "state")]
    config: Option<PathBuf>,
    #[arg(long, requires = "config")]
    state: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    sealed_final: bool,
    #[arg(long)]
    reader_state: Option<PathBuf>,
    /// Read supplied regions only. No localization or spotting quality is measured.
    #[arg(long)]
    known_only: bool,
}
fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        a.split != "test" || a.sealed_final,
        "test requires --sealed-final"
    );
    ensure!(!a.output.exists(), "refuse to overwrite benchmark evidence");
    let bytes = fs::read(&a.dataset)?;
    let dataset: Value = serde_json::from_slice(&bytes)?;
    ensure!(dataset["schema_version"] == 1, "unsupported OCR schema");
    let root = fs::canonicalize(a.dataset.parent().context("dataset parent")?)?;
    let complete = a.complete || a.compact;
    ensure!(
        !complete
            || (a.canvas == 512
                && a.config.is_none()
                && a.state.is_none()
                && a.reader_state.is_none()),
        "complete graph requires original512 geometry and explicit composed model/archive"
    );
    let model = a.model.as_deref();
    let identity = if a.compact {
        a.archive.as_deref().context("archive required")?
    } else {
        model.context("model required")?
    };
    if let Some(config) = &a.config {
        let c = paramend::training::Config::load(config)?;
        ensure!(
            c.canvas == a.canvas,
            "benchmark canvas differs from detector training canvas"
        );
        ensure!(
            c.checkpoint_sha256 == hex::encode(Sha256::digest(fs::read(identity)?)),
            "known-region and detector base checkpoints differ"
        );
    }
    let base_sha = hex::encode(Sha256::digest(fs::read(identity)?));
    let full = if complete {
        let archive = a.archive.as_deref().context("archive required")?;
        Some(if a.compact {
            if let Some(receipt) = &a.composition {
                paramend::Mirage::load_compact_receipt(archive, receipt)?
            } else {
                paramend::Mirage::load_compact(archive)?
            }
        } else {
            paramend::Mirage::load(model.context("model required")?, archive)?
        })
    } else {
        None
    };
    let (ocr, reader) = if complete {
        (None, None)
    } else {
        let model = model.context("model required")?;
        let ocr = match (&a.config, &a.state) {
            (Some(c), Some(s)) => AutomaticOcr::from_specialization(c, s)?,
            _ => AutomaticOcr::from_checkpoint(model, a.canvas)?,
        };
        let ocr = if let Some(state) = &a.reader_state {
            ocr.with_reader_state(state)?
        } else {
            ocr
        };
        let reader = OcrPipeline::<NdArray<f32>>::from_checkpoint(model, MIRAGE_CHARSET)?;
        let reader = if let Some(state) = &a.reader_state {
            reader.with_projection_state(state, &base_sha)?
        } else {
            reader
        };
        (Some(ocr), Some(reader))
    };
    let mut rows = Vec::new();
    let started = Instant::now();
    for r in dataset["records"].as_array().context("records missing")? {
        if r["split"] != a.split {
            continue;
        }
        ensure!(
            r["complete"] == true || a.known_only,
            "partial text annotation is unsupported"
        );
        let relative = std::path::Path::new(r["image"].as_str().context("image path")?);
        ensure!(
            !relative.is_absolute()
                && relative
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_))),
            "invalid dataset path"
        );
        let path = fs::canonicalize(root.join(relative))?;
        ensure!(path.starts_with(&root), "image symlink escapes dataset");
        let data = fs::read(path)?;
        ensure!(
            hex::encode(Sha256::digest(&data)) == r["sha256"].as_str().context("image hash")?,
            "image hash mismatch"
        );
        let im = image::load_from_memory(&data)?.to_rgb8();
        let size = [im.width() as usize, im.height() as usize];
        ensure!(
            Some(size[0] as u64) == r["width"].as_u64()
                && Some(size[1] as u64) == r["height"].as_u64(),
            "dimension mismatch"
        );
        let t = Instant::now();
        let automatic = if a.known_only {
            json!({"regions":[],"scope":"supplied-region diagnostic only"})
        } else if let Some(m) = &full {
            let result = m.describe(
                im.as_raw(),
                size,
                &paramend::DescribeOptions {
                    semantics: false,
                    masks: false,
                    text: true,
                    text_confidence: a.confidence,
                    max_objects: 0,
                    max_text: 32,
                    ..Default::default()
                },
            )?;
            json!({"regions":result.regions.iter().filter(|r|r.kind=="text").map(|r|json!({"box_px":r.box_pixels,"text":r.ocr.as_ref().map(|x|x.text.as_str()).unwrap_or(""),"detection_confidence":r.score,"recognition_confidence":r.ocr.as_ref().map(|x|x.confidence)})).collect::<Vec<_>>()})
        } else {
            serde_json::to_value(ocr.as_ref().context("OCR missing")?.infer(
                im.as_raw(),
                size,
                a.confidence,
                128,
            )?)?
        };
        let automatic_seconds = t.elapsed().as_secs_f64();
        let mut known = Vec::new();
        let t = Instant::now();
        for region in r["regions"].as_array().context("regions missing")? {
            ensure!(
                region["ignore"] == false,
                "ignore regions require explicit evaluation support"
            );
            let bbox: [f32; 4] = serde_json::from_value(region["box"].clone())?;
            let result = if let Some(m) = &full {
                m.read_region(im.as_raw(), size, bbox)?
            } else {
                reader.as_ref().context("reader missing")?.read(
                    im.as_raw(),
                    size[0],
                    size[1],
                    bbox,
                )?
            };
            known.push(json!({"box_px":bbox,"truth":region["text"],"text":result.text.text,"confidence":result.text.confidence,"strip_width":result.strip_width,"windows":result.windows.len(),"frames":result.text.frames}));
        }
        rows.push(json!({"id":r["id"],"image":r["image"],"domain":r["domain"],"truth":r["regions"],"automatic":automatic,"known":known,"automatic_seconds":automatic_seconds,"known_seconds":t.elapsed().as_secs_f64()}));
        eprintln!(
            "{}: {} truth, {} predictions",
            r["id"],
            known.len(),
            rows.last().context("row missing")?["automatic"]["regions"]
                .as_array()
                .context("regions")?
                .len()
        );
    }
    ensure!(!rows.is_empty(), "empty evaluation split");
    fs::write(
        &a.output,
        serde_json::to_vec_pretty(
            &json!({"schema_version":1,"dataset_sha256":hex::encode(Sha256::digest(&bytes)),"model_sha256":base_sha,"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"complete_graph":complete,"compact":a.compact,"known_only":a.known_only,"max_text_regions":if complete {32}else{128},"archive_sha256":a.archive.as_ref().map(|p|fs::read(p).map(|b|hex::encode(Sha256::digest(b)))).transpose()?,"split":a.split,"sealed_final":a.sealed_final,"confidence":a.confidence,"canvas":a.canvas,"seconds":started.elapsed().as_secs_f64(),"records":rows}),
        )?,
    )?;
    Ok(())
}
