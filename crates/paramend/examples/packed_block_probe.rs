//! Independent fixtures for the original packed non-Engram decoder block.
use anyhow::{Result, ensure};
use paramend::compact::Archive;
use serde::Deserialize;
use std::{fs, time::Instant};
#[derive(Deserialize)]
struct Case {
    layer: usize,
    input_source: Option<String>,
    length: usize,
    input: Vec<f32>,
    memory: Vec<f32>,
    valid: Vec<bool>,
    output: Vec<f32>,
    fp32_output: Vec<f32>,
}
#[derive(Deserialize)]
struct Fixture {
    archive_sha256: String,
    cases: Vec<Case>,
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(a.len() == 3, "packed_block_probe ARCHIVE FIXTURE OUTPUT");
    let bytes = fs::read(&a[0])?;
    let f: Fixture = serde_json::from_slice(&fs::read(&a[1])?)?;
    ensure!(
        paramend::semantic::paramend_sha256(&bytes) == f.archive_sha256,
        "archive differs"
    );
    let arc = Archive::parse(&bytes)?;
    let mut rows = Vec::new();
    for c in f.cases {
        let mut short = Archive::parse(&bytes)?;
        short.entries.truncate(2);
        ensure!(
            short
                .decoder_block(c.layer, &c.input, &c.memory, &c.valid)
                .is_err(),
            "short mapping must fail"
        );
        let start = Instant::now();
        let output = arc.decoder_block(c.layer, &c.input, &c.memory, &c.valid)?;
        let seconds = start.elapsed().as_secs_f64();
        ensure!(
            output.len() == c.output.len() && c.length * 512 == output.len(),
            "shape differs"
        );
        let error = |b: &[f32]| {
            let max = output
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let relative = (output
                .iter()
                .zip(b)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>())
            .sqrt();
            (max, relative)
        };
        let (max, relative) = error(&c.output);
        ensure!(relative < 0.0001, "packed block differs {max} {relative}");
        let (fp32_max, fp32_relative) = error(&c.fp32_output);
        let residual_norm = c
            .fp32_output
            .iter()
            .zip(&c.input)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>();
        let delta_norm = output
            .iter()
            .zip(&c.fp32_output)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>();
        let fp32_residual_relative = (delta_norm / residual_norm.max(1e-30)).sqrt();
        if c.valid.iter().any(|v| !v) {
            let mut changed = c.memory.clone();
            for (i, valid) in c.valid.iter().enumerate() {
                if !valid {
                    changed[i * 512..(i + 1) * 512].fill(100.);
                }
            }
            ensure!(
                arc.decoder_block(c.layer, &c.input, &changed, &c.valid)? == output,
                "invalid memory affects output"
            );
        }
        let start = Instant::now();
        let prepared = arc.prepare_cross_memory(c.layer, &c.memory, &c.valid)?;
        let prepare_s = start.elapsed().as_secs_f64();
        let query = &c.input[..512];
        let expected = arc.cross_attention(c.layer, query, &c.memory, &c.valid)?;
        let start = Instant::now();
        for _ in 0..20 {
            ensure!(
                prepared.execute(query)? == expected,
                "cached output differs"
            );
        }
        let repeated_s = start.elapsed().as_secs_f64() / 20.;
        let mut changed = c.input.clone();
        if c.length > 1 {
            changed[512..].fill(0.);
            let perturb = arc.decoder_block(c.layer, &changed, &c.memory, &c.valid)?;
            ensure!(output[..512] == perturb[..512], "future affects prefix");
        }
        ensure!(
            arc.decoder_block(3, &c.input, &c.memory, &c.valid).is_err(),
            "Engram must fail"
        );
        rows.push(serde_json::json!({"layer":c.layer,"input_source":c.input_source,"length":c.length,"fp32_residual_l2_relative":fp32_residual_relative,"max_absolute":max,"l2_relative":relative,"fp32_max_absolute":fp32_max,"fp32_l2_relative":fp32_relative,"seconds":seconds,"memory_prepare_seconds":prepare_s,"cached_query_seconds":repeated_s,"kv_bytes":prepared.kv_bytes(),"dense_cq_weight_bytes":0,"scope":"full non-Engram block; no mHC wrapper; FP32 activations and KV; no official runtime comparison"}));
    }
    fs::write(&a[2], serde_json::to_vec_pretty(&rows)?)?;
    Ok(())
}
