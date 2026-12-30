//! Compare every vectorized logit with incremental and independent FP32 paths.
use anyhow::{Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::semantic_decoder::{Decoder, DecoderWeights, MAX_CONTEXT};
use serde::Deserialize;
use std::{fs, time::Instant};
type B = NdArray<f32>;
#[derive(Deserialize)]
struct Capture {
    memory: Vec<Vec<f32>>,
    valid: Vec<bool>,
    prefix: Vec<usize>,
    generated: Vec<usize>,
    teacher_tokens: Vec<usize>,
    teacher_logits: Vec<Vec<f32>>,
    checkpoint_sha256: String,
}
fn flat(x: Tensor<B, 2>) -> Result<Vec<f32>> {
    Ok(x.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}
fn errors(a: &[f32], b: &[f32]) -> Result<serde_json::Value> {
    ensure!(a.len() == b.len(), "different lengths");
    ensure!(a.iter().chain(b).all(|v| v.is_finite()), "nonfinite logits");
    let max = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let peak = b.iter().map(|v| v.abs()).fold(0f32, f32::max);
    let sq = a
        .iter()
        .zip(b)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>();
    let den = b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let relative = (sq / den.max(1e-30)).sqrt();
    ensure!(
        max < 0.002 && relative < 0.00002,
        "logit mismatch max={max} relative={relative}"
    );
    Ok(
        serde_json::json!({"elements":a.len(),"max_absolute":max,"l2_relative":relative,"peak_scaled":max/peak.max(1e-30)}),
    )
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() >= 3,
        "teacher_forcing_probe CHECKPOINT CAPTURE OUTPUT [MAX_LENGTH]"
    );
    let bytes = fs::read(&a[0])?;
    let c: Capture = serde_json::from_slice(&fs::read(&a[1])?)?;
    ensure!(
        paramend::semantic::paramend_sha256(&bytes) == c.checkpoint_sha256,
        "checkpoint differs"
    );
    let w = DecoderWeights::<B>::from_bytes(&bytes, &Default::default())?;
    let n = c.memory.len();
    let memory = Tensor::from_data(
        TensorData::new(c.memory.into_iter().flatten().collect::<Vec<_>>(), [n, 512]),
        &Default::default(),
    );
    let mut tokens = c.prefix;
    tokens.extend(c.generated);
    let limit = a
        .get(3)
        .map(|x| x.parse())
        .transpose()?
        .unwrap_or(128usize)
        .min(MAX_CONTEXT);
    while tokens.len() < limit {
        tokens.push(17 + tokens.len() % 300);
    }
    let mut reports = Vec::new();
    for t in [1, 2, 3, 10, 12, 32, 64, 128, 256, 512, 1536]
        .into_iter()
        .filter(|t| *t <= limit)
    {
        let start = Instant::now();
        let actual = flat(w.teacher_force(memory.clone(), &c.valid, &tokens[..t], t)?)?;
        let full_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut decoder = Decoder::new(w.clone(), memory.clone(), &c.valid)?;
        let mut incremental = Vec::new();
        for &token in &tokens[..t] {
            incremental.extend(flat(decoder.step(token)?)?);
        }
        let step_s = start.elapsed().as_secs_f64();
        let comparison = errors(&actual, &incremental)?;
        let mut padded = tokens[..t].to_vec();
        if t < MAX_CONTEXT {
            padded.push(usize::MAX);
            let output = flat(w.teacher_force(memory.clone(), &c.valid, &padded, t)?)?;
            ensure!(
                actual == output[..t * 8299] && output[t * 8299..].iter().all(|v| *v == 0.),
                "padding changed logits"
            );
        }
        if t > 1 {
            let mut changed = tokens[..t].to_vec();
            changed[t - 1] = if changed[t - 1] == 1 { 2 } else { 1 };
            let output = flat(w.teacher_force(memory.clone(), &c.valid, &changed, t)?)?;
            errors(&output[..(t - 1) * 8299], &actual[..(t - 1) * 8299])?;
        }
        reports.push(serde_json::json!({"length":t,"full_seconds":full_s,"incremental_seconds":step_s,"tokens_per_second":t as f64/full_s,"comparison":comparison,"padding_checked":t<MAX_CONTEXT,"causality_checked":t>1}));
        eprintln!(
            "{}",
            reports.last().ok_or_else(|| anyhow::anyhow!("report"))?
        );
    }
    let actual =
        flat(w.teacher_force(memory, &c.valid, &c.teacher_tokens, c.teacher_tokens.len())?)?;
    let reference = c.teacher_logits.into_iter().flatten().collect::<Vec<_>>();
    let independent = errors(&actual, &reference)?;
    fs::write(
        &a[2],
        serde_json::to_vec_pretty(
            &serde_json::json!({"sequences":reports,"independent_fp32":independent,"scope":"one capture; CPU FP32; no training or quality claim"}),
        )?,
    )?;
    Ok(())
}
