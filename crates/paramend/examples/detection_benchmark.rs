//! Native named-inference latency over validation photos. No sealed model selection.
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let confidence: f32 = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0.3);
    let c = paramend::training::Config::load(Path::new(&a[0]))?;
    let manifest: Value = serde_json::from_slice(&std::fs::read(&c.manifest)?)?;
    let start = Instant::now();
    let model = paramend::training::DetectionModel::load(Path::new(&a[0]), Path::new(&a[1]))?;
    let load_seconds = start.elapsed().as_secs_f64();
    let mut ms = vec![];
    let mut count = 0;
    for r in manifest["records"]
        .as_array()
        .context("records")?
        .iter()
        .filter(|r| r["split"] == "validation")
        .take(32)
    {
        let path = c.dataset_root.join(r["image"].as_str().context("image")?);
        let im = image::open(path)?.to_rgb8();
        let size = [im.width() as usize, im.height() as usize];
        if ms.is_empty() {
            for _ in 0..3 {
                model.infer(im.as_raw(), size, confidence)?;
            }
        }
        let start = Instant::now();
        let p = model.infer(im.as_raw(), size, confidence)?;
        ms.push(start.elapsed().as_secs_f64() * 1000.);
        count += p.len();
    }
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    let result = json!({"images":n,"load_seconds":load_seconds,"mean_inference_ms":ms.iter().sum::<f64>()/n as f64,"median_inference_ms":ms[n/2],"p95_inference_ms":ms[(n*95/100).min(n-1)],"canvas":c.canvas,"confidence":confidence,"predictions":count,"includes":"RGB letterbox, encoder, neck, decode, pooling, class head, filtering; cached model; excludes image file decoding and model load","backend":"CPU NdArray f32","rss_status":std::fs::read_to_string("/proc/self/status")?.lines().filter(|s|s.starts_with("VmRSS:")||s.starts_with("VmHWM:")).collect::<Vec<_>>()});
    std::fs::write(&a[2], serde_json::to_vec_pretty(&result)?)?;
    println!("{result}");
    Ok(())
}
