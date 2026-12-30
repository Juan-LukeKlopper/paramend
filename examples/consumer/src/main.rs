//! A separate consumer of the Paramend reader deployment API.
//!
//! This crate is not part of the Paramend workspace. It loads one or more
//! original-format archives with `paramend::perception::Mirage`, reads supplied
//! text geometry with the deployed reader, and scores transcripts with its own
//! aligner. No CLI, SQLite, training config, experiment directory or Python is
//! involved.
//!
//! Canonical archives use `Mirage::load_compact`. An adapted archive uses
//! `Mirage::load_compact_receipt` with the export receipt that binds the adapted
//! hash, the origin hash and the changed record list.
//!
//! Usage:
//! `paramend-consumer --manifest M --split validation \
//!    --product canonical=path/mirage.cact \
//!    --product a1=path/export.cact:path/export.json --output out.json`

use anyhow::{Context, Result, ensure};
use paramend::perception::Mirage;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct Product {
    name: String,
    archive: PathBuf,
    receipt: Option<PathBuf>,
}

fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn product(spec: &str) -> Result<Product> {
    let (name, value) = spec
        .split_once('=')
        .ok_or_else(|| anyhow::anyhow!("--product expects name=archive[:receipt]"))?;
    let (archive, receipt) = match value.split_once(':') {
        Some((archive, receipt)) => (PathBuf::from(archive), Some(PathBuf::from(receipt))),
        None => (PathBuf::from(value), None),
    };
    ensure!(archive.is_file(), "missing archive {}", archive.display());
    if let Some(path) = &receipt {
        ensure!(path.is_file(), "missing receipt {}", path.display());
    }
    Ok(Product {
        name: name.to_owned(),
        archive,
        receipt,
    })
}

fn load(product: &Product) -> Result<Mirage> {
    match &product.receipt {
        Some(receipt) => Mirage::load_compact_receipt(&product.archive, receipt)
            .with_context(|| format!("load adapted archive {}", product.archive.display())),
        None => Mirage::load_compact(&product.archive)
            .with_context(|| format!("load canonical archive {}", product.archive.display())),
    }
}

fn edit_distance(reference: &str, hypothesis: &str) -> usize {
    let reference: Vec<char> = reference.chars().collect();
    let hypothesis: Vec<char> = hypothesis.chars().collect();
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    let mut current = vec![0usize; hypothesis.len() + 1];
    for (i, left) in reference.iter().enumerate() {
        current[0] = i + 1;
        for (j, right) in hypothesis.iter().enumerate() {
            current[j + 1] = (previous[j + 1] + 1)
                .min(current[j] + 1)
                .min(previous[j] + usize::from(left != right));
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[hypothesis.len()]
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut manifest, mut split, mut output) = (None, None, None);
    let mut products = Vec::new();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--manifest" => manifest = Some(PathBuf::from(arg(&mut args, "--manifest")?)),
            "--split" => split = Some(arg(&mut args, "--split")?),
            "--product" => products.push(product(&arg(&mut args, "--product")?)?),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let manifest = manifest.ok_or_else(|| anyhow::anyhow!("--manifest is required"))?;
    let split = split.ok_or_else(|| anyhow::anyhow!("--split is required"))?;
    let output = output.ok_or_else(|| anyhow::anyhow!("--output is required"))?;
    ensure!(!products.is_empty(), "at least one --product is required");
    ensure!(!output.exists(), "refusing to overwrite {}", output.display());

    let document: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&manifest).with_context(|| format!("read {}", manifest.display()))?,
    )?;
    let records: Vec<&serde_json::Value> = document["records"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("manifest has no records"))?
        .iter()
        .filter(|record| record["split"].as_str() == Some(split.as_str()))
        .filter(|record| {
            record["texts"]
                .as_array()
                .is_some_and(|texts| texts.iter().any(|text| text["text"].is_string()))
        })
        .collect();
    ensure!(!records.is_empty(), "no reader records on split {split}");

    let mut results = BTreeMap::new();
    for product in &products {
        let model = load(product)?;
        let mut rows = Vec::new();
        let started = std::time::Instant::now();
        for record in &records {
            let text = record["texts"]
                .as_array()
                .and_then(|texts| texts.iter().find(|text| text["text"].is_string()))
                .ok_or_else(|| anyhow::anyhow!("record has no text"))?;
            let truth = text["text"].as_str().unwrap_or_default().to_owned();
            let bbox: Vec<f32> = text["bbox"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("text has no bbox"))?
                .iter()
                .map(|value| value.as_f64().map(|v| v as f32).unwrap_or(f32::NAN))
                .collect();
            ensure!(bbox.len() == 4, "text bbox needs four coordinates");
            let image = image::open(Path::new(
                record["image"].as_str().ok_or_else(|| anyhow::anyhow!("record image"))?,
            ))?
            .into_rgb8();
            let size = [image.width() as usize, image.height() as usize];
            let reading = model.read_region(image.as_raw(), size, [bbox[0], bbox[1], bbox[2], bbox[3]])?;
            let edits = edit_distance(&truth, &reading.text.text);
            rows.push(serde_json::json!({
                "id": record["id"],
                "group": record["group"],
                "truth": truth,
                "text": reading.text.text,
                "confidence": reading.text.confidence,
                "edits": edits,
            }));
        }
        let seconds = started.elapsed().as_secs_f64();
        let characters: usize = rows.iter().map(|row| row["truth"].as_str().unwrap_or("").chars().count()).sum();
        let errors: usize = rows.iter().map(|row| row["edits"].as_u64().unwrap_or(0) as usize).sum();
        let exact = rows.iter().filter(|row| row["truth"] == row["text"]).count();
        results.insert(product.name.clone(), serde_json::json!({
            "archive": product.archive.display().to_string(),
            "receipt": product.receipt.as_ref().map(|path| path.display().to_string()),
            "model_sha256": model.model_sha256(),
            "archive_sha256": model.archive_sha256(),
            "samples": rows.len(),
            "seconds": seconds,
            "summary": {
                "cer": errors as f64 / characters as f64,
                "char_errors": errors,
                "reference_chars": characters,
                "exact_match": exact as f64 / rows.len() as f64,
            },
            "predictions": rows,
        }));
    }

    let payload = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-external-consumer-reader-eval",
        "manifest": manifest.display().to_string(),
        "split": split,
        "metric_identity": "per-crop deployed reader transcript, consumer aligner, CER over reference characters",
        "products": results,
    });
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&output, serde_json::to_vec_pretty(&payload)?)?;
    println!("{}", serde_json::to_string_pretty(&payload["products"])?);
    Ok(())
}
