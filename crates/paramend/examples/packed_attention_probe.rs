//! Verify a connected original cross-attention block from genuine compact records.
use anyhow::{Result, ensure};
use paramend::compact::Archive;
use serde::Deserialize;
use std::{fs, time::Instant};
#[derive(Deserialize)]
struct Case {
    layer: usize,
    input_source: Option<String>,
    input: Vec<f32>,
    memory: Vec<Vec<f32>>,
    valid: Vec<bool>,
    output: Vec<f32>,
    fp32_output: Vec<f32>,
    records: Vec<usize>,
}
#[derive(Deserialize)]
struct Fixture {
    archive_sha256: String,
    cases: Vec<Case>,
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() == 3,
        "packed_attention_probe ARCHIVE FIXTURE OUTPUT"
    );
    let bytes = fs::read(&a[0])?;
    let f: Fixture = serde_json::from_slice(&fs::read(&a[1])?)?;
    ensure!(
        paramend::semantic::paramend_sha256(&bytes) == f.archive_sha256,
        "archive differs"
    );
    let arc = Archive::parse(&bytes)?;
    let mut rows = Vec::new();
    for c in f.cases {
        let start = Instant::now();
        let memory: Vec<_> = c.memory.into_iter().flatten().collect();
        let output = arc.cross_attention(c.layer, &c.input, &memory, &c.valid)?;
        let seconds = start.elapsed().as_secs_f64();
        let error = |b: &[f32]| {
            let max = output
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let peak = b.iter().map(|v| v.abs()).fold(0f32, f32::max);
            (max, max / peak.max(1e-20))
        };
        let (max, scaled) = error(&c.output);
        ensure!(scaled < 0.00002, "packed subgraph differs {scaled}");
        let (fp32_max, fp32_scaled) = error(&c.fp32_output);
        let packed_bytes: usize = c.records.iter().map(|i| arc.entries[*i].bytes).sum();
        rows.push(serde_json::json!({"layer":c.layer,"input_source":c.input_source,"records":c.records,"max_absolute":max,"peak_scaled":scaled,"fp32_max_absolute":fp32_max,"fp32_peak_scaled":fp32_scaled,"seconds":seconds,"packed_weight_bytes":packed_bytes,"unpacked_cq_weight_bytes":0,"floating_weight_bytes":(512+48+48+512+1)*4,"memory_kv_bytes":c.valid.len()*(384+512)*4,"scope":"one complete cross-attention residual; FP32 activations; no official hidden-logit comparison"}));
        ensure!(
            arc.cross_attention(8, &c.input, &memory, &c.valid).is_err(),
            "invalid layer control"
        );
        ensure!(
            arc.cross_attention(c.layer, &c.input, &memory, &vec![false; c.valid.len()])
                .is_err(),
            "invalid memory control"
        );
    }
    fs::write(&a[2], serde_json::to_vec_pretty(&rows)?)?;
    Ok(())
}
