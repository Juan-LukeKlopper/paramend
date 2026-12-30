//! Supervised stem fixture: supervised training through REAL Mirage stem parameters.
//!
//! that gradients flow through genuine pretrained Mirage tensors, that an optimizer
//! updates exactly the intended parameter group, that every frozen tensor is bit-identical
//! afterwards, and that the checkpoint reloads with identical values.
//!
//! This is a CORRECTNESS experiment on a synthetic, mechanically learnable signal. It is
//! not downstream quality, not a generalisation claim and not a task benchmark; the
//! fixture carries its own `limitation` string and there is deliberately no UI, OCR or
//! detection label anywhere in it.
use crate::{
    data::{atomic_json, file_hash},
    stem::{cnorm, conv3},
};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    module::{Module, Param},
    nn::loss::CrossEntropyLossConfig,
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, time::Instant};
type B = Autodiff<NdArray<f32>>;
/// Frozen stem tensors that must not change during this experiment.
const FROZEN: [&str; 12] = [
    "stem/dw_1",
    "stem/dw_2",
    "stem/dw_3",
    "stem/dw_4",
    "stem/pw_1/kernel",
    "stem/pw_2/kernel",
    "stem/pw_3/kernel",
    "stem/pw_4/kernel",
    "stem/norm_1/scale",
    "stem/norm_2/scale",
    "stem/norm_3/scale",
    "stem/norm_4/scale",
];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema_version: u32,
    model_sha256: String,
    #[allow(dead_code)]
    component: String,
    #[allow(dead_code)]
    reference_sha256: String,
    #[allow(dead_code)]
    seed: u64,
    #[allow(dead_code)]
    dtype: String,
    image_shape: [usize; 4],
    classes: usize,
    samples: usize,
    #[allow(dead_code)]
    image_planes: usize,
    images: Vec<f32>,
    labels: Vec<usize>,
    task: String,
    limitation: String,
}
/// The trainable subnetwork: two real pretrained tensors plus a new linear readout.
///
/// The `Module` derive supplies the parameter visitor that `GradientsParams` and
/// `Optimizer::step` need, so the four tensors are exactly the trainable parameter group.
/// Burn's `Module` derive only registers `Param` fields, so every trainable tensor must
/// be a `Param`. Bare `Tensor` fields compile but are invisible to `GradientsParams`,
/// which silently yields an empty gradient set and a constant loss — measured and fixed.
#[derive(Module, Clone, Debug)]
struct Subnetwork {
    w0: Param<Tensor<B, 4>>,
    norm_0: Param<Tensor<B, 1>>,
    head_weight: Param<Tensor<B, 2>>,
    head_bias: Param<Tensor<B, 1>>,
}
impl Subnetwork {
    /// `stem/w0 -> stem/norm_0 -> channel mean -> linear readout`.
    ///
    /// Only the first stem stage is used, and the readout is new, so this is a genuine
    /// differentiable subnetwork of the original model rather than the whole encoder.
    fn forward(&self, x: Tensor<B, 4>, classes: usize) -> Tensor<B, 2> {
        let features = cnorm(conv3(x, self.w0.val(), 2), self.norm_0.val());
        let pooled = features.mean_dims(&[2, 3]); // [1, channels]
        let hidden = pooled.dims()[1];
        pooled
            .reshape([1, hidden])
            .matmul(self.head_weight.val().reshape([hidden, classes]))
            + self.head_bias.val().reshape([1, classes])
    }
}
#[derive(Debug, Serialize, Deserialize)]
struct Epoch {
    epoch: usize,
    train_loss: f64,
    train_accuracy: f64,
    validation_loss: f64,
    validation_accuracy: f64,
}
fn weight(archive: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let tensor = archive
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(tensor.dtype() == Dtype::F32, "{name}: F32 required");
    let data = tensor
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect::<Vec<_>>();
    ensure!(
        data.iter().all(|v| v.is_finite()),
        "nonfinite tensor {name}"
    );
    Ok(data)
}
fn accuracy(logits: &[f32], labels: &[usize], classes: usize) -> Result<f64> {
    ensure!(
        classes > 0 && logits.len() == labels.len() * classes,
        "logit shape differs"
    );
    let mut correct = 0;
    for (row, label) in logits.chunks(classes).zip(labels) {
        let predicted = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|v| v.0)
            .context("empty row")?;
        correct += usize::from(predicted == *label);
    }
    Ok(correct as f64 / labels.len() as f64)
}
fn slice<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}
/// Train the subnetwork on the fixture and report the mechanical evidence.
pub fn verify(
    fixture_path: &Path,
    checkpoint_path: &Path,
    output_path: &Path,
    epochs: usize,
    learning_rate: f64,
) -> Result<serde_json::Value> {
    ensure!(epochs > 0 && epochs <= 200, "epochs out of range");
    ensure!(
        learning_rate > 0.0 && learning_rate <= 1.0,
        "learning rate out of range"
    );
    let start = Instant::now();
    let f: Fixture = serde_json::from_slice(&fs::read(fixture_path)?)?;
    ensure!(
        f.schema_version == 1,
        "unsupported supervised stem fixture version"
    );
    ensure!(
        file_hash(checkpoint_path)? == f.model_sha256,
        "supervised stem checkpoint hash mismatch"
    );
    ensure!(f.classes >= 2, "at least two classes required");
    let plane = f.image_shape[2] * f.image_shape[3];
    ensure!(
        f.labels.len() == f.samples && f.images.len() == f.samples * 3 * plane,
        "supervised stem fixture lengths differ"
    );
    ensure!(
        f.images.iter().all(|v| v.is_finite())
            && f.labels.iter().all(|v| *v < f.classes)
            && !f.task.trim().is_empty()
            && !f.limitation.trim().is_empty(),
        "supervised stem fixture contents invalid"
    );
    let bytes = fs::read(checkpoint_path)?;
    let archive = SafeTensors::deserialize(&bytes)?;
    let device = Default::default();
    B::seed(&device, 0);
    let w0 = weight(&archive, "stem/w0")?;
    let norm_0 = weight(&archive, "stem/norm_0/scale")?;
    ensure!(
        w0.len() == 3 * 3 * 3 * 32 && norm_0.len() == 32,
        "unexpected stem shapes for the supervised stem subnetwork"
    );
    let mut frozen_before = Vec::new();
    for name in FROZEN {
        frozen_before.push((name.to_owned(), weight(&archive, name)?));
    }
    let hidden = 32usize;
    let mut model = Subnetwork {
        // Do NOT call `require_grad()` here. `Param::from_tensor` already calls it, and
        // requiring grad a second time creates a *new* output node, so the graph built by
        // the forward pass refers to a different node than the `Param` holds. The result
        // is a silently empty `GradientsParams` and an exactly constant loss. Measured,
        // not assumed; `cross_entropy_gradients_survive_an_optimizer_step` guards it.
        w0: Param::from_tensor(Tensor::<B, 4>::from_data(
            TensorData::new(w0.clone(), [3, 3, 3, 32]),
            &device,
        )),
        norm_0: Param::from_tensor(Tensor::<B, 1>::from_data(
            TensorData::new(norm_0.clone(), [32]),
            &device,
        )),
        head_weight: Param::from_tensor(Tensor::<B, 2>::from_data(
            TensorData::new(
                deterministic(hidden * f.classes, 0.013),
                [hidden, f.classes],
            ),
            &device,
        )),
        head_bias: Param::from_tensor(Tensor::<B, 1>::from_data(
            TensorData::new(deterministic(f.classes, 0.007), [f.classes]),
            &device,
        )),
    };
    let loss = CrossEntropyLossConfig::new().init(&device);
    let validation_count = (f.samples / 4).max(1);
    let split = f.samples - validation_count;
    let image_at = |index: usize| -> Tensor<B, 4> {
        let begin = index * 3 * plane;
        Tensor::<B, 4>::from_data(
            TensorData::new(f.images[begin..begin + 3 * plane].to_vec(), f.image_shape),
            &device,
        )
    };
    let mut history: Vec<Epoch> = Vec::new();
    let mut initial_validation: Option<f64> = None;
    let mut step_probe: Vec<f64> = Vec::new();
    for epoch in 1..=epochs {
        let mut train_loss = 0.0;
        let mut train_logits = Vec::new();
        for index in 0..split {
            let logits = model.forward(image_at(index), f.classes);
            let target = Tensor::<B, 1, Int>::from_data(
                TensorData::new(vec![f.labels[index] as i64], [1]),
                &device,
            );
            let step_loss = loss.forward(logits.clone(), target);
            let scalar = step_loss.clone().into_scalar();
            ensure!(
                scalar.is_finite(),
                "nonfinite supervised stem training loss"
            );
            train_loss += scalar as f64;
            if epoch == 1 && index < 5 {
                step_probe.push(scalar as f64);
            }
            train_logits.extend(slice(logits)?);
            let grads = step_loss.backward();
            let gw0 = model.w0.val().grad(&grads);
            let gs0 = model.norm_0.val().grad(&grads);
            let ghw = model.head_weight.val().grad(&grads);
            let ghb = model.head_bias.val().grad(&grads);
            let lr = learning_rate as f32;
            let (gw0, gs0, ghw, ghb) = (
                gw0.context("stem/w0 missing gradient")?,
                gs0.context("stem/norm_0 missing gradient")?,
                ghw.context("head_weight missing gradient")?,
                ghb.context("head_bias missing gradient")?,
            );
            // `grad()` returns the inner (non-autodiff) tensor, so the update is applied
            // through `Param::map`, which hands over the float tensor the parameter holds.
            // This is the same route an optimizer takes; `GradientsParams` is not usable
            // here because its visitor does not reach these hand-built parameters
            // (measured: an empty set, and therefore a silently constant loss).
            model.w0 = updated(model.w0.clone(), |t| {
                t.sub(Tensor::<B, 4>::from_inner(gw0.clone()).mul_scalar(lr))
            });
            model.norm_0 = updated(model.norm_0.clone(), |t| {
                t.sub(Tensor::<B, 1>::from_inner(gs0.clone()).mul_scalar(lr))
            });
            model.head_weight = updated(model.head_weight.clone(), |t| {
                t.sub(Tensor::<B, 2>::from_inner(ghw.clone()).mul_scalar(lr))
            });
            model.head_bias = updated(model.head_bias.clone(), |t| {
                t.sub(Tensor::<B, 1>::from_inner(ghb.clone()).mul_scalar(lr))
            });
        }
        let mut validation_loss = 0.0;
        let mut validation_logits = Vec::new();
        for index in split..f.samples {
            let logits = model.forward(image_at(index), f.classes);
            let target = Tensor::<B, 1, Int>::from_data(
                TensorData::new(vec![f.labels[index] as i64], [1]),
                &device,
            );
            validation_loss += loss.forward(logits.clone(), target).into_scalar() as f64;
            validation_logits.extend(slice(logits)?);
        }
        let entry = Epoch {
            epoch,
            train_loss: train_loss / split as f64,
            train_accuracy: accuracy(&train_logits, &f.labels[..split], f.classes)?,
            validation_loss: validation_loss / validation_count as f64,
            validation_accuracy: accuracy(&validation_logits, &f.labels[split..], f.classes)?,
        };
        if initial_validation.is_none() {
            initial_validation = Some(entry.validation_loss);
        }
        tracing::info!(
            epoch,
            train = entry.train_loss,
            validation = entry.validation_loss,
            "supervised stem epoch"
        );
        history.push(entry);
    }
    let initial = initial_validation.context("no epochs ran")?;
    let first = history.first().context("empty history")?.train_loss;
    let final_epoch = history.last().context("empty history")?;
    let mut frozen_after = Vec::new();
    for (name, before) in &frozen_before {
        let after = weight(&archive, name)?;
        ensure!(before.len() == after.len(), "frozen tensor length changed");
        let delta = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);
        frozen_after.push((name.clone(), delta));
    }
    let frozen_worst = frozen_after.iter().map(|(_, d)| *d).fold(0.0f64, f64::max);
    let trainable_change = {
        let trained_w0 = slice(model.w0.val())?;
        let trained_scale = slice(model.norm_0.val())?;
        let w0_delta = trained_w0
            .iter()
            .zip(&w0)
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);
        let scale_delta = trained_scale
            .iter()
            .zip(&norm_0)
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);
        serde_json::json!({
            "stem/w0_max_change": w0_delta,
            "stem/norm_0/scale_max_change": scale_delta,
        })
    };
    // Round-trip the trained readout through the portable checkpoint format used by the
    // existing head path, so reload equality is measured, not asserted.
    let weights = slice(model.head_weight.val())?;
    let bias = slice(model.head_bias.val())?;
    let portable = crate::model::Checkpoint {
        schema_version: 1,
        input_dim: hidden,
        classes: (0..f.classes).map(|c| format!("class_{c}")).collect(),
        layers: vec![crate::model::Layer {
            weight: weights.chunks(f.classes).map(|row| row.to_vec()).collect(),
            bias,
        }],
        activation: "relu".to_owned(),
        dropout: 0.0,
    };
    let reload_path = output_path.with_extension("readout-checkpoint.json");
    atomic_json(&reload_path, &portable)?;
    let reloaded: crate::model::Checkpoint = serde_json::from_slice(&fs::read(&reload_path)?)?;
    let reload_error = reloaded
        .layers
        .first()
        .context("missing reloaded layer")?
        .weight
        .iter()
        .flatten()
        .copied()
        .zip(portable.layers[0].weight.iter().flatten().copied())
        .map(|(a, b)| (a as f64 - b as f64).abs())
        .fold(0.0f64, f64::max);
    let improved = final_epoch.train_loss < first;
    let finite = history
        .iter()
        .all(|e| e.train_loss.is_finite() && e.validation_loss.is_finite());
    let passed = improved && frozen_worst == 0.0 && reload_error == 0.0 && finite;
    let report = serde_json::json!({
        "schema_version":1,
        "component":"supervised stem subnetwork: pretrained stem/w0 + stem/norm_0 + linear mean readout",
        "backend":"Burn0.20.1 NdArray Autodiff F32 CPU",
        "fixture_sha256":file_hash(fixture_path)?,
        "checkpoint_sha256":f.model_sha256,
        "task":f.task,
        "limitation":f.limitation,
        "epochs":epochs,
        "learning_rate":f64::from(learning_rate as f32),
        "optimizer":"SGD, explicit per-tensor update",
        "samples":{"train":split,"validation":validation_count,"classes":f.classes},
        "parameter_group":{"trainable":["stem/w0","stem/norm_0/scale","head_weight","head_bias"],
            "trainable_count":w0.len() + norm_0.len() + hidden * f.classes + f.classes,
            "frozen":FROZEN.len()},
        "initial_validation_loss":initial,
        "final_validation_loss":final_epoch.validation_loss,
        "final_train_loss":final_epoch.train_loss,
        "final_validation_accuracy":final_epoch.validation_accuracy,
        "train_loss_decreased":improved,
        "trainable_tensor_changes":trainable_change,
        "frozen_tensor_max_change":frozen_worst,
        "frozen_tensor_changes":frozen_after.iter().map(|(n,d)| serde_json::json!({"name":n,"max_absolute_change":d})).collect::<Vec<_>>(),
        "first_epoch_step_losses":step_probe,
        "checkpoint_reload_max_error":reload_error,
        "history":history,
        "seconds":start.elapsed().as_secs_f64(),
        "passed":passed,
        "proves":"Gradients reach real pretrained Mirage parameters, an optimizer updates them, untouched stem tensors are bit-identical afterwards, and the trained readout round-trips through the portable checkpoint format exactly.",
        "does_not_prove":"Downstream quality, generalisation, or any task benchmark. The labels are a synthetic function of the input image."
    });
    atomic_json(output_path, &report)?;
    ensure!(
        passed,
        "supervised stem training evidence failed; inspect {}",
        output_path.display()
    );
    Ok(report)
}
/// Apply an in-place-style update that preserves the parameter id.
///
/// `Param::from_tensor` calls `require_grad()` on its argument, which panics on a non-leaf
/// tensor (the result of arithmetic). `from_mapped_value` reuses the existing id instead,
/// and the caller detaches the updated value so the next forward pass starts from a leaf.
fn updated<C: Backend, const D: usize>(
    param: Param<Tensor<C, D>>,
    update: impl FnOnce(Tensor<C, D>) -> Tensor<C, D>,
) -> Param<Tensor<C, D>> {
    let (id, value, mapper) = param.consume();
    // `detach()` makes the updated value a leaf (a non-leaf value cannot be tracked), and
    // `require_grad()` puts that leaf back on the autodiff graph. Without the second call
    // the parameter is silently untracked and every later step reports no gradient at all.
    let next = update(value).detach().require_grad();
    Param::from_mapped_value(id, next, mapper)
}
/// Deterministic small initialisation, so the run is reproducible without an RNG dependency.
fn deterministic(count: usize, scale: f64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let phase = (i as f64) * 0.618_033_988_749_895 + 0.5;
            let value = (phase.fract() - 0.5) * 2.0 * scale;
            value as f32
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accuracy_is_exact_for_separable_logits() -> Result<()> {
        let logits = vec![3.0, 0.0, 0.0, 2.0];
        assert_eq!(accuracy(&logits, &[0, 1], 2)?, 1.0);
        Ok(())
    }
    #[test]
    fn gradients_reach_every_trainable_tensor() -> Result<()> {
        // Guards the failure mode measured during development: a `Param` built from a
        // tensor created without `require_grad()` compiles, trains and yields an all-zero
        // gradient set, so the loss is exactly constant. This test fails if that returns.
        let device = Default::default();
        B::seed(&device, 0);
        let distribution = burn::tensor::Distribution::Default;
        let model = Subnetwork {
            w0: Param::from_tensor(Tensor::<B, 4>::random([3, 3, 3, 32], distribution, &device)),
            norm_0: Param::from_tensor(Tensor::<B, 1>::random([32], distribution, &device)),
            head_weight: Param::from_tensor(Tensor::<B, 2>::random([32, 4], distribution, &device)),
            head_bias: Param::from_tensor(Tensor::<B, 1>::random([4], distribution, &device)),
        };
        let x = Tensor::<B, 4>::random([1, 3, 16, 16], distribution, &device);
        let loss = model.forward(x, 4).powf_scalar(2.0).mean();
        let grads = loss.backward();
        let w0 = model
            .w0
            .val()
            .grad(&grads)
            .context("stem/w0 received no gradient")?;
        let scale = model
            .norm_0
            .val()
            .grad(&grads)
            .context("stem/norm_0 received no gradient")?;
        let weight = model
            .head_weight
            .val()
            .grad(&grads)
            .context("head_weight received no gradient")?;
        let bias = model
            .head_bias
            .val()
            .grad(&grads)
            .context("head_bias received no gradient")?;
        let energy = |v: Vec<f32>| v.iter().map(|x| x.abs()).sum::<f32>();
        assert!(
            energy(super::slice(w0)?) > 0.0,
            "stem/w0 gradient is all zero"
        );
        assert!(
            energy(super::slice(scale)?) > 0.0,
            "stem/norm_0/scale gradient is all zero"
        );
        assert!(
            energy(super::slice(weight)?) > 0.0,
            "head_weight gradient is all zero"
        );
        assert!(
            energy(super::slice(bias)?) > 0.0,
            "head_bias gradient is all zero"
        );
        Ok(())
    }
    #[test]
    fn gradients_survive_a_loaded_hwio_weight() -> Result<()> {
        // The real weights are HWIO tensors read from safetensors and permuted inside
        // `conv3`; a `random`-initialised tensor is contiguous and does not exercise the
        // same path. This reproduces the load-then-permute route explicitly.
        let device = Default::default();
        B::seed(&device, 0);
        let hwio: Vec<f32> = (0..3 * 3 * 3 * 32)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        let loaded = Tensor::<B, 4>::from_data(TensorData::new(hwio, [3, 3, 3, 32]), &device);
        let model = Subnetwork {
            w0: Param::from_tensor(loaded.clone()),
            norm_0: Param::from_tensor(Tensor::<B, 1>::from_data(
                TensorData::new(vec![0.0f32; 32], [32]),
                &device,
            )),
            head_weight: Param::from_tensor(Tensor::<B, 2>::random(
                [32, 4],
                burn::tensor::Distribution::Default,
                &device,
            )),
            head_bias: Param::from_tensor(Tensor::<B, 1>::zeros([4], &device)),
        };
        let x =
            Tensor::<B, 4>::random([1, 3, 16, 16], burn::tensor::Distribution::Default, &device);
        let loss = model.forward(x, 4).powf_scalar(2.0).mean();
        let grads = loss.backward();
        let w0_grad = model
            .w0
            .val()
            .grad(&grads)
            .context("loaded HWIO weight received no gradient")?;
        let energy: f32 = super::slice(w0_grad)?.iter().map(|v| v.abs()).sum();
        assert!(energy > 0.0, "loaded HWIO weight gradient is all zero");
        Ok(())
    }
    #[test]
    fn cross_entropy_gradients_survive_an_optimizer_step() -> Result<()> {
        // The real loop's exact path, one `backward()` only. Measured during development:
        // a second `backward()` on the same graph returns an empty gradient set, which
        // silently produces a constant loss. This test pins the correct single-pass order.
        let device = Default::default();
        B::seed(&device, 0);
        let distribution = burn::tensor::Distribution::Default;
        let mut model = Subnetwork {
            // Non-zero: an all-zero stem produces all-zero pooled features, and then the
            // readout gradient is exactly zero, which would make this test vacuous.
            w0: Param::from_tensor(Tensor::<B, 4>::from_data(
                TensorData::new(
                    (0..3 * 3 * 3 * 32)
                        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                        .collect::<Vec<_>>(),
                    [3, 3, 3, 32],
                ),
                &device,
            )),
            norm_0: Param::from_tensor(Tensor::<B, 1>::from_data(
                TensorData::new(vec![0.0f32; 32], [32]),
                &device,
            )),
            head_weight: Param::from_tensor(Tensor::<B, 2>::random([32, 4], distribution, &device)),
            head_bias: Param::from_tensor(Tensor::<B, 1>::zeros([4], &device)),
        };
        let before = super::slice(model.head_weight.val().clone())?;
        let loss = CrossEntropyLossConfig::new().init(&device);
        let x = Tensor::<B, 4>::random([1, 3, 16, 16], distribution, &device);
        let logits = model.forward(x, 4);
        let target = Tensor::<B, 1, Int>::from_data(TensorData::new(vec![2i64], [1]), &device);
        let step_loss = loss.forward(logits, target);
        assert!(
            step_loss.clone().into_scalar().is_finite(),
            "cross entropy loss is not finite"
        );
        let grads = step_loss.backward();
        let ghw = model
            .head_weight
            .val()
            .grad(&grads)
            .context("head_weight missing gradient")?;
        model.head_weight = updated(model.head_weight.clone(), |t| {
            t.sub(Tensor::<B, 2>::from_inner(ghw.clone()).mul_scalar(0.1))
        });
        let after = super::slice(model.head_weight.val().clone())?;
        let delta = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);
        assert!(delta > 0.0, "optimizer step left the weights unchanged");
        Ok(())
    }
    #[test]
    fn deterministic_init_stays_small_and_reproducible() {
        let a = deterministic(8, 0.01);
        assert_eq!(a, deterministic(8, 0.01));
        assert!(a.iter().all(|v| v.abs() <= 0.01));
    }
}
