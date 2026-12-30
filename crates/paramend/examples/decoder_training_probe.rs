//! Narrow real decoder loss, gradient, finite-difference and frozen-weight proof.
use anyhow::{Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, activation},
};
use paramend::semantic_decoder::{Decoder, DecoderWeights};
use serde::Deserialize;
use std::{fs, path::PathBuf};
type B = NdArray<f32>;
type A = Autodiff<B>;
const GROUP: &str = "stack/final_norm/scale";
#[derive(Deserialize)]
struct Capture {
    memory: Vec<Vec<f32>>,
    valid: Vec<bool>,
    prefix: Vec<usize>,
    generated: Vec<usize>,
}
fn values<C: burn::tensor::backend::Backend, const D: usize>(x: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(x.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}
fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(
        args.len() == 3,
        "decoder_training_probe CHECKPOINT CAPTURE OUTPUT"
    );
    let bytes = fs::read(&args[0])?;
    let c: Capture = serde_json::from_slice(&fs::read(&args[1])?)?;
    let device = Default::default();
    let n = c.memory.len();
    let data = c.memory.into_iter().flatten().collect::<Vec<_>>();
    let mut weights = DecoderWeights::<A>::from_bytes(&bytes, &device)?;
    let leaf = weights.tensors[GROUP].clone().require_grad();
    weights.tensors.insert(GROUP.into(), leaf.clone());
    let mut dec = Decoder::new(
        weights.clone(),
        Tensor::from_data(TensorData::new(data.clone(), [n, 512]), &device),
        &c.valid,
    )?;
    let mut logits = None;
    for &tok in &c.prefix {
        logits = Some(dec.step(tok)?);
    }
    let target = c.generated[0];
    let loss = activation::log_softmax(logits.ok_or_else(|| anyhow::anyhow!("empty prefix"))?, 1)
        .slice([0..1, target..target + 1])
        .neg()
        .mean();
    let initial = values(loss.clone())?[0];
    let grads = loss.backward();
    let gradient = leaf
        .grad(&grads)
        .ok_or_else(|| anyhow::anyhow!("disconnected gradient"))?;
    let grad = values(gradient.clone())?;
    ensure!(
        grad.iter().all(|v| v.is_finite()) && grad.iter().any(|v| *v != 0.),
        "invalid gradient"
    );
    let index = grad
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(i, _)| i)
        .ok_or_else(|| anyhow::anyhow!("empty gradient"))?;
    let eval = |w: DecoderWeights<B>, input: Vec<f32>| -> Result<(f64, Vec<f32>)> {
        let mut d = Decoder::new(
            w,
            Tensor::from_data(TensorData::new(input, [n, 512]), &device),
            &c.valid,
        )?;
        let mut logits = None;
        for &t in &c.prefix {
            logits = Some(d.step(t)?);
        }
        let out = logits.ok_or_else(|| anyhow::anyhow!("empty prefix"))?;
        let logits = values(out)?;
        // A nearly certain token has loss ~2.8e-5. FP32 log-softmax
        // cancellation obscures a local finite difference at that scale.
        let max = logits
            .iter()
            .map(|v| f64::from(*v))
            .fold(f64::NEG_INFINITY, f64::max);
        let loss = logits
            .iter()
            .map(|v| (f64::from(*v) - max).exp())
            .sum::<f64>()
            .ln()
            + max
            - f64::from(logits[target]);
        Ok((loss, logits))
    };
    let base = DecoderWeights::<B>::from_bytes(&bytes, &device)?;
    let original = values(base.tensors[GROUP].clone())?;
    let epsilon = 0.0002f32;
    let mut differences = Vec::new();
    for sign in [-1., 1.] {
        let mut w = base.clone();
        let mut p = original.clone();
        p[index] += sign * epsilon;
        w.tensors.insert(
            GROUP.into(),
            Tensor::from_data(TensorData::new(p, [512]), &device),
        );
        differences.push(eval(w, data.clone())?.0);
    }
    let numerical = (differences[1] - differences[0]) / (2. * f64::from(epsilon));
    eprintln!(
        "initial={initial} index={index} analytic={} losses={differences:?} numerical={numerical} original_scale={}",
        grad[index], original[index]
    );
    let relative =
        (numerical - f64::from(grad[index])).abs() / f64::from(grad[index].abs().max(1e-6));
    ensure!(
        relative < 0.03,
        "finite difference mismatch {numerical} {}",
        grad[index]
    );
    let learning_rate = 0.01f32;
    let updated: Vec<f32> = original
        .iter()
        .zip(&grad)
        .map(|(p, g)| p - learning_rate * g)
        .collect();
    let mut trained = base.clone();
    trained.tensors.insert(
        GROUP.into(),
        Tensor::from_data(TensorData::new(updated.clone(), [512]), &device),
    );
    let (after, trained_logits) = eval(trained.clone(), data.clone())?;
    ensure!(
        after < f64::from(initial),
        "controlled update did not reduce loss"
    );
    let mut frozen = 0;
    for (name, p) in &base.tensors {
        if name != GROUP {
            ensure!(
                values(p.clone())? == values(trained.tensors[name].clone())?,
                "frozen parameter changed: {name}"
            );
            frozen += 1;
        }
    }
    let state = serde_json::to_vec(&updated)?;
    let restored: Vec<f32> = serde_json::from_slice(&state)?;
    let mut resumed = base.clone();
    resumed.tensors.insert(
        GROUP.into(),
        Tensor::from_data(TensorData::new(restored, [512]), &device),
    );
    ensure!(
        eval(resumed, data.clone())?.1 == trained_logits,
        "SGD parameter-state replay differs"
    );
    let (_, baseline_logits) = eval(base.clone(), data.clone())?;
    let (_, zero_logits) = eval(base.clone(), vec![0.; data.len()])?;
    let zero_delta = baseline_logits
        .iter()
        .zip(zero_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    ensure!(zero_delta > 0.1, "missing-memory control failed");
    let mut corrupted = base;
    corrupted
        .tensors
        .insert(GROUP.into(), Tensor::zeros([512], &device));
    let (_, wrong_logits) = eval(corrupted, data)?;
    let corrupt_delta = baseline_logits
        .iter()
        .zip(wrong_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    ensure!(corrupt_delta > 0.1, "corrupt-weight control failed");
    fs::write(
        &args[2],
        serde_json::to_vec_pretty(
            &serde_json::json!({"group":GROUP,"trainable_parameters":512,"frozen_tensors":frozen,"loss_before":initial,"loss_after":after,"finite_difference_index":index,"analytic":grad[index],"numerical":numerical,"relative_error":relative,"learning_rate":learning_rate,"parameter_state_replay_exact":true,"missing_memory_logit_delta":zero_delta,"corrupt_weight_logit_delta":corrupt_delta,"scope":"one teacher-forced prefix; final norm only; not whole-decoder training or production optimizer resume"}),
        )?,
    )?;
    Ok(())
}
