//! Compare complete pretrained parameter and memory gradients with independent autograd.
use anyhow::{Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData},
};
use paramend::semantic_decoder::{DecoderWeights, token_loss};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::{fs, time::Instant};
type A = Autodiff<NdArray<f32>>;
#[derive(Deserialize)]
struct Fixture {
    checkpoint_sha256: String,
    gradient_sha256: String,
    tokens: Vec<usize>,
    targets: Vec<usize>,
    memory: Vec<Vec<f32>>,
    valid: Vec<bool>,
    loss: f64,
    #[serde(default)]
    supervised: Vec<bool>,
    #[serde(default)]
    allowed: Vec<bool>,
    #[serde(default)]
    parameter_overrides: std::collections::BTreeMap<String, Vec<f32>>,
    features: Option<String>,
    features_sha256: Option<String>,
    metadata: Option<serde_json::Value>,
}
fn values<B: burn::tensor::backend::Backend, const D: usize>(x: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(x.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}
fn compare(name: &str, a: &[f32], b: &[f32]) -> Result<serde_json::Value> {
    ensure!(a.len() == b.len(), "{name}: shape mismatch");
    ensure!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "{name}: nonfinite"
    );
    let max = a
        .iter()
        .zip(b)
        .map(|(a, b)| f64::from(a - b).abs())
        .fold(0f64, f64::max);
    let peak = b.iter().map(|v| f64::from(*v).abs()).fold(0f64, f64::max);
    let norm = b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
    let relative = a
        .iter()
        .zip(b)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        .sqrt()
        / norm.max(1e-30);
    let scaled = max / peak.max(1e-30);
    let ok = (relative < 0.003 && scaled < 0.003) || max < 1e-7;
    Ok(
        serde_json::json!({"name":name,"parameters":a.len(),"nonzero_gradients":a.iter().filter(|v|**v!=0.).count(),"gradient_norm":a.iter().map(|v|f64::from(*v).powi(2)).sum::<f64>().sqrt(),"reference_norm":norm,"max_absolute":max,"l2_relative":relative,"peak_scaled":scaled,"verified":ok}),
    )
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() == 4,
        "decoder_backward_probe CHECKPOINT FIXTURE GRADIENTS OUTPUT"
    );
    let bytes = fs::read(&a[0])?;
    let f: Fixture = serde_json::from_slice(&fs::read(&a[1])?)?;
    let reference_bytes = fs::read(&a[2])?;
    ensure!(
        paramend::semantic::paramend_sha256(&bytes) == f.checkpoint_sha256,
        "checkpoint differs"
    );
    ensure!(
        paramend::semantic::paramend_sha256(&reference_bytes) == f.gradient_sha256,
        "gradient identity differs"
    );
    let reference = SafeTensors::deserialize(&reference_bytes)?;
    let expected = |name: &str| -> Result<Vec<f32>> {
        Ok(reference
            .tensor(name)?
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };
    let device = Default::default();
    let mut w = DecoderWeights::<A>::from_bytes(&bytes, &device)?;
    for (name, values) in &f.parameter_overrides {
        ensure!(
            [
                "stack/layers/block/attn_gate",
                "stack/layers/block/cross_gate"
            ]
            .contains(&name.as_str())
                && values.len() == 8
                && values.iter().all(|v| v.is_finite()),
            "invalid explicit gate derivative control"
        );
        w.tensors.insert(
            name.clone(),
            Tensor::from_data(TensorData::new(values.clone(), [8]), &device),
        );
    }
    for leaf in w.tensors.values_mut() {
        *leaf = leaf.clone().require_grad();
    }
    let n = f.memory.len();
    let mut connected = None;
    let (memory, memory_valid) = if let Some(path) = &f.features {
        use paramend::semantic::{self, SemanticParams};
        ensure!(
            Some(paramend::semantic::paramend_sha256(&fs::read(path)?)) == f.features_sha256,
            "feature identity differs"
        );
        let arrays = paramend::resume::load_model_weights(std::path::Path::new(path))?;
        let e = Tensor::<A, 2>::from_data(
            TensorData::new(arrays["E"].values.clone(), [256, 512]),
            &device,
        )
        .require_grad();
        let d = Tensor::<A, 3>::from_data(
            TensorData::new(arrays["D"].values.clone(), [128, 64, 64]),
            &device,
        )
        .require_grad();
        let meta = f
            .metadata
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("metadata missing"))?;
        let h = meta["h"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("height"))? as usize;
        let width = meta["w"].as_u64().ok_or_else(|| anyhow::anyhow!("width"))? as usize;
        let mut p = SemanticParams::<A>::from_bytes(&bytes, &device)?;
        p.embeddings = w.tensors["embedding/embedding"]
            .clone()
            .reshape([8299, 512]);
        let instances = |key: &str| -> Result<Vec<semantic::Instance>> {
            meta[key]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("proposals"))?
                .iter()
                .map(|x| {
                    Ok(semantic::Instance {
                        canvas_box: serde_json::from_value(x["bbox"].clone())?,
                        cell: serde_json::from_value(x["cell"].clone())?,
                    })
                })
                .collect()
        };
        let valid: Vec<bool> = (0..256)
            .map(|i| i / 16 < h.div_ceil(32) && i % 16 < width.div_ceil(32))
            .collect();
        let memory = semantic::memory(
            e.clone(),
            d.clone(),
            &valid,
            &instances("objects")?,
            &instances("texts")?,
            &p,
        )?;
        let matrix = memory.matrix();
        connected = Some((p, e, d));
        (matrix, memory.mvalid)
    } else {
        (
            Tensor::<A, 2>::from_data(
                TensorData::new(f.memory.into_iter().flatten().collect::<Vec<_>>(), [n, 512]),
                &device,
            )
            .require_grad(),
            f.valid,
        )
    };
    let start = Instant::now();
    let logits = w.teacher_force(memory.clone(), &memory_valid, &f.tokens, f.tokens.len())?;
    let forward = compare("logits", &values(logits.clone())?, &expected("logits")?)?;
    let loss = token_loss(
        logits,
        &f.targets,
        &if f.supervised.is_empty() {
            vec![true; f.tokens.len()]
        } else {
            f.supervised
        },
        &if f.allowed.is_empty() {
            vec![true; 8299]
        } else {
            f.allowed
        },
        0.,
    )?;
    let actual_loss = values(loss.clone())?[0];
    let forward_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let grads = loss.backward();
    let backward_s = start.elapsed().as_secs_f64();
    let mut reports = Vec::new();
    for (name, leaf) in &w.tensors {
        let gradient = leaf
            .grad(&grads)
            .ok_or_else(|| anyhow::anyhow!("disconnected parameter {name}"))?;
        let report = compare(name, &values(gradient)?, &expected(name)?)?;
        eprintln!("{report}");
        reports.push(report);
    }
    if let Some((p, e, d)) = connected {
        let mut append = |name: &str, actual: Vec<f32>| -> Result<()> {
            reports.push(compare(name, &actual, &expected(name)?)?);
            Ok(())
        };
        append(
            "pe_gate",
            values(
                p.pe_gate
                    .grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("pe_gate"))?,
            )?,
        )?;
        append(
            "slot_norm/scale",
            values(
                p.slot_norm
                    .grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("slot_norm"))?,
            )?,
        )?;
        append(
            "slot_pool/kernel",
            values(
                p.slot_pool
                    .grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("slot_pool"))?,
            )?,
        )?;
        append(
            "slot_proj/kernel",
            values(
                p.slot_proj
                    .grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("slot_proj"))?,
            )?,
        )?;
        append(
            "E",
            values(e.grad(&grads).ok_or_else(|| anyhow::anyhow!("E"))?)?,
        )?;
        append(
            "D",
            values(d.grad(&grads).ok_or_else(|| anyhow::anyhow!("D"))?)?,
        )?;
    } else {
        let gradient = memory
            .grad(&grads)
            .ok_or_else(|| anyhow::anyhow!("disconnected memory"))?;
        reports.push(compare("memory", &values(gradient)?, &expected("memory")?)?);
    }
    if !f.parameter_overrides.is_empty() {
        for name in f.parameter_overrides.keys() {
            let row = reports
                .iter()
                .find(|r| r["name"] == *name)
                .ok_or_else(|| anyhow::anyhow!("gate report is missing"))?;
            ensure!(
                row["nonzero_gradients"].as_u64() == Some(8),
                "unsaturated gate derivative is zero"
            );
        }
    }
    let verified = reports.iter().all(|v| v["verified"] == true)
        && forward["verified"] == true
        && (f64::from(actual_loss) - f.loss).abs() < 0.001;
    fs::write(
        &a[3],
        serde_json::to_vec_pretty(
            &serde_json::json!({"verified":verified,"loss":actual_loss,"reference_loss":f.loss,"forward":forward,"forward_seconds":forward_s,"backward_seconds":backward_s,"groups":reports,"explicit_gate_control":!f.parameter_overrides.is_empty(),"scope":if !f.parameter_overrides.is_empty() {"explicit unsaturated gate derivative control; original equations with changed gate values; no pretrained forward claim"} else if f.features.is_some() {"independent species loss through decoder, tied embedding, region projections, E and D; no full encoder backward proof"} else {"full pretrained decoder parameter and input gradients; controlled targets; no upstream region-memory or encoder proof"}}),
        )?,
    )?;
    ensure!(verified, "backward comparison failed; inspect report");
    Ok(())
}
