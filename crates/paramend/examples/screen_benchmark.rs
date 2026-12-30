//! Batch complete-image OCR with saved per-image profiles. Supports explicitly partial labels.
//! Partial labels are evidence for positive recovery only, never precision or CER denominators.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use paramend::{inference_profile::InferenceProfile, ocr_pipeline::AutomaticOcr};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long, conflicts_with = "package", required_unless_present = "package")]
    model: Option<PathBuf>,
    #[arg(long)]
    package: Option<PathBuf>,
    #[arg(long)]
    dataset: PathBuf,
    /// Opt into the measured CPU reader transformation; source checkpoint stays unchanged.
    #[arg(long)]
    flush_reader_subnormals: bool,
    /// Fraction added at each crop edge. Select on validation; 0 preserves original crops.
    #[arg(long, default_value_t = 0.0)]
    crop_padding: f32,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = "validation")]
    split: String,
    #[arg(long, default_value_t = 0.2)]
    confidence: f32,
    #[arg(long)]
    sealed_final: bool,
    #[arg(long, default_value_t = 1)]
    repeats: usize,
}
fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(!a.output.exists(), "refuse to overwrite evidence");
    ensure!(
        a.split != "test" || a.sealed_final,
        "test requires --sealed-final"
    );
    ensure!((1..=100).contains(&a.repeats), "repeats must be 1..100");
    let bytes = fs::read(&a.dataset)?;
    let dataset: Value = serde_json::from_slice(&bytes)?;
    let root = fs::canonicalize(a.dataset.parent().context("dataset parent")?)?;
    let started = Instant::now();
    let ocr = if let Some(p) = a.package {
        AutomaticOcr::from_native_package(&p)?
    } else {
        AutomaticOcr::from_checkpoint(a.model.as_deref().context("model")?, 512)?
    };
    let ocr = if a.flush_reader_subnormals {
        ocr.with_reader_subnormals_flushed()?
    } else {
        ocr
    };
    let ocr = ocr.with_crop_padding(a.crop_padding)?;
    let load_seconds = started.elapsed().as_secs_f64();
    let mut rows = Vec::new();
    for r in dataset["records"].as_array().context("records")? {
        if r["split"] != a.split {
            continue;
        }
        let path = fs::canonicalize(root.join(r["image"].as_str().context("image")?))?;
        ensure!(path.starts_with(&root), "image path escapes dataset");
        let data = fs::read(path)?;
        ensure!(
            hex::encode(Sha256::digest(&data)) == r["sha256"],
            "image hash mismatch"
        );
        let started = Instant::now();
        let image = image::load_from_memory(&data)?.to_rgb8();
        let decode_seconds = started.elapsed().as_secs_f64();
        ensure!(
            r["width"] == image.width() && r["height"] == image.height(),
            "dimensions"
        );
        for repeat in 0..a.repeats {
            let mut profile = InferenceProfile::default();
            let started = Instant::now();
            let automatic = ocr.infer_profiled(
                image.as_raw(),
                [image.width() as usize, image.height() as usize],
                a.confidence,
                128,
                &mut profile,
            )?;
            let seconds = started.elapsed().as_secs_f64();
            // Same document serializer used by the supported CLI. Keep it outside inference time.
            let started = Instant::now();
            let encoded = serde_json::to_vec_pretty(&automatic)?;
            let serialization_seconds = started.elapsed().as_secs_f64();
            let serialized_bytes = encoded.len();
            let rss = fs::read_to_string("/proc/self/status").unwrap_or_default();
            rows.push(json!({"id":r["id"],"image":r["image"],"domain":r["domain"],"complete":r["complete"],"truth":r["regions"],"known":[],"automatic":automatic,"automatic_seconds":seconds,"decode_seconds":decode_seconds,"serialization_seconds":serialization_seconds,"serialized_bytes":serialized_bytes,"profile":profile,"repeat":repeat,"memory":rss.lines().filter(|l|l.starts_with("VmRSS:")||l.starts_with("VmHWM:")).collect::<Vec<_>>()}));
            eprintln!("{} repeat {}: {:.3}s", r["id"], repeat, seconds);
        }
    }
    ensure!(!rows.is_empty(), "empty split");
    fs::write(
        a.output,
        serde_json::to_vec_pretty(
            &json!({"schema_version":1,"dataset_sha256":hex::encode(Sha256::digest(bytes)),"load_seconds":load_seconds,"confidence":a.confidence,"split":a.split,"records":rows}),
        )?,
    )?;
    Ok(())
}
