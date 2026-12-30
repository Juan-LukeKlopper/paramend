//! Native inference latency and memory retention for a selected detector.
//!
//! ```bash
//! cargo run --offline --release --example latency_measure -- \
//!   <run>/config.toml <run>/checkpoints/state-step001500.json <image.png> 128 <output.json>
//! ```
//!
//! Loads the model once, warms up, times calls, and samples RSS before and after. The model is
//! `DetectionModel`, i.e. the same forward-only NdArray path the CLI uses; no autodiff graph is
//! created. A rising RSS across calls would indicate retained tensors.
use anyhow::{Context, Result};
use serde_json::json;
use std::path::Path;
use std::time::Instant;

fn rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse().ok())
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index]
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let config = Path::new(args.first().context("config")?);
    let state = Path::new(&args[1]);
    let image = Path::new(&args[2]);
    let calls: usize = args.get(3).map(|v| v.parse()).transpose()?.unwrap_or(128);
    let output = Path::new(&args[4]);
    let rgb = image::open(image)?.to_rgb8();
    let size = [rgb.width() as usize, rgb.height() as usize];
    let load_started = Instant::now();
    let model = paramend::training::DetectionModel::load(config, state)?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    for _ in 0..8 {
        model.infer(rgb.as_raw(), size, 0.2)?;
    }
    let before = rss_kib();
    let mut samples = Vec::with_capacity(calls);
    let mut detections = 0usize;
    for _ in 0..calls {
        let started = Instant::now();
        detections = model.infer(rgb.as_raw(), size, 0.2)?.len();
        samples.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    let after = rss_kib();
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let document = json!({
        "config": config.display().to_string(),
        "state": state.display().to_string(),
        "image": image.display().to_string(),
        "calls": calls,
        "detections_on_last_call": detections,
        "load_seconds": load_seconds,
        "mean_ms": mean,
        "median_ms": percentile(&sorted, 0.5),
        "p95_ms": percentile(&sorted, 0.95),
        "min_ms": sorted.first().copied(),
        "max_ms": sorted.last().copied(),
        "rss_before_kib": before,
        "rss_after_kib": after,
        "rss_growth_kib": match (before, after) {
            (Some(a), Some(b)) => Some(b as i64 - a as i64),
            _ => None,
        },
        "scope": "Native forward-only NdArray inference, model already loaded; excludes image decode and process start.",
    });
    std::fs::write(output, serde_json::to_vec_pretty(&document)?)?;
    println!("{}", serde_json::to_string_pretty(&document)?);
    Ok(())
}
