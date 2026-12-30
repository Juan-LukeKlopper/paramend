//! Spurious-detection scan on an explicitly labelled out-of-domain negative set.
//!
//! ```bash
//! cargo run --offline --release --example negative_scan -- \
//! ```
//!
//! The input list marks each image's domain. These are synthetic shape renders and text crops, not
//! natural background photographs; absence of annotation was not used as a negative label. The
//! result measures whether the detector emits animal-head boxes on content with no animal, and is
//! reported as an out-of-domain challenge, not as a background-photo benchmark.
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::path::Path;

#[derive(Deserialize)]
struct Entry {
    path: String,
    kind: String,
}

#[derive(Deserialize)]
struct List {
    images: Vec<Entry>,
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let config = Path::new(args.first().context("config")?);
    let state = Path::new(&args[1]);
    let list_path = Path::new(&args[2]);
    let confidence: f32 = args.get(3).map(|v| v.parse()).transpose()?.unwrap_or(0.2);
    let output = Path::new(&args[4]);
    let list: List = serde_json::from_slice(&std::fs::read(list_path)?)?;
    let model = paramend::training::DetectionModel::load(config, state)?;
    let mut rows = Vec::new();
    for entry in &list.images {
        let path = Path::new(&entry.path);
        let image = image::open(path)
            .with_context(|| format!("open {}", path.display()))?
            .to_rgb8();
        let predictions = model.infer(
            image.as_raw(),
            [image.width() as usize, image.height() as usize],
            confidence,
        )?;
        rows.push(json!({
            "path": entry.path,
            "kind": entry.kind,
            "detections": predictions.len(),
            "max_confidence": predictions.iter().map(|p| p.confidence).fold(0f32, f32::max),
            "classes": predictions.iter().map(|p| p.class_name.clone()).collect::<Vec<_>>(),
        }));
    }
    let mut by_kind = std::collections::BTreeMap::<String, (usize, usize, usize, f32)>::new();
    for row in &rows {
        let kind = row["kind"].as_str().unwrap_or("unknown").to_owned();
        let detections = row["detections"].as_u64().unwrap_or(0) as usize;
        let max = row["max_confidence"].as_f64().unwrap_or(0.) as f32;
        let entry = by_kind.entry(kind).or_insert((0, 0, 0, 0.));
        entry.0 += 1;
        entry.1 += detections;
        entry.2 += usize::from(detections > 0);
        entry.3 = entry.3.max(max);
    }
    let document = json!({
        "config": config.display().to_string(),
        "state": state.display().to_string(),
        "confidence": confidence,
        "images": rows.len(),
        "emitted_detections": rows.iter().map(|r| r["detections"].as_u64().unwrap_or(0)).sum::<u64>(),
        "images_with_any_detection": rows.iter().filter(|r| r["detections"].as_u64().unwrap_or(0) > 0).count(),
        "by_kind": by_kind.into_iter().map(|(kind, (images, detections, with_any, max))| json!({
            "kind": kind, "images": images, "detections": detections, "images_with_any_detection": with_any, "max_confidence": max
        })).collect::<Vec<_>>(),
        "rows": rows,
        "scope": "Explicitly out-of-domain negatives (synthetic shapes and text crops). Not a natural background-photo benchmark; absence of annotation was not used as a negative label.",
    });
    std::fs::write(output, serde_json::to_vec_pretty(&document)?)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "images": document["images"], "emitted_detections": document["emitted_detections"],
            "images_with_any_detection": document["images_with_any_detection"], "by_kind": document["by_kind"]
        }))?
    );
    Ok(())
}
