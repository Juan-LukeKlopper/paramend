//! **One manual training step, public API only.** The smallest honest proof of the developer-tool
//! guarantee: an outside application loads a model, selects what trains, brings its own data and
//! its own objective, picks an optimizer and a learning-rate schedule, runs exactly one
//! `loss.backward()`-style update, and saves the weights — with no `paramend` CLI, no SQLite, no
//! `runs/` directory, no dataset format and no research recipe.
//!
//! This file is written the way a *different* Rust application would use the crate. It names
//! `paramend::encoder`, `paramend::optim`, `paramend::resume` and the crate root, and
//! nothing else.
//!
//! # What one step here actually is
//!
//! ```text
//! input  ──Encoder::forward_dense──▶ E [1,T,512] ──mean over tokens──▶ pooled [1,512]
//!                                                                        │
//!                     consumer-owned 2-class linear readout (its own params)
//!                                                                        ▼
//!                                   consumer objective: mean squared error
//!                                                                        ▼
//!                                  loss.backward()  (Burn autodiff)
//!                                   │                    │
//!        Encoder::step_sgd ─────────┘                    └───── AdamW::step
//!        (selected encoder tensors)                    (consumer readout, with a schedule)
//! ```
//!
//! Two independent optimizers in the same step is deliberate: it is the composition a real
//! application needs (a pretrained trunk on a small learning rate under plain SGD, a fresh head on
//! a larger one under AdamW) and it exercises both public update paths at once.
//!
//! # Why an example and not just the test
//!
//! `crates/paramend/tests/external_api*.rs` prove reachability and contract stability, and
//! `examples/external_consumer.rs` proves a nine-step workflow. Neither is a *one-step* reference
//! a developer can read and adapt: the consumer example trains a readout through 30 warmup steps
//! and clips by a global norm it computes itself. This one is the minimal worked example, and it
//! carries a `#[test]` so `cargo test --offline --examples` **executes** the step rather than only
//! compiling it (note: root `cargo test` does not build `examples/` at all).
//!
//! Usage: `cargo run --offline --example external_one_step [CHECKPOINT]`
//!
//! `CHECKPOINT` defaults to `$PARAMEND_CHECKPOINT`, then to the pinned pretrained Mirage
//! checkpoint, then to a synthetic checkpoint written into `target/external-one-step/`.
//! `PARAMEND_ONE_STEP_SYNTHETIC=1` forces the synthetic path, so any machine can run it.

#[cfg(test)]
#[path = "../src/test_support.rs"]
mod test_support;

use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{
        Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
};
use paramend::encoder::{Encoder, TrainableGroups};
use paramend::optim::{
    AdamW, ClipConfig, FlatTensor, GroupConfig, ParamMap, ParameterUpdate, Scheduler,
};
use safetensors::tensor::{Dtype, TensorView};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;
type Device = <B as Backend>::Device;

/// Cheapest legal canvas: a positive multiple of 32, one stride-32 token in `E`.
const CANVAS: usize = 32;
/// Encoder output width, asserted against the real feature length below.
const FEATURES: usize = 512;
/// The consumer's two classes.
const CLASSES: usize = 2;
/// Encoder step size, chosen by this application. Small: the trunk is pretrained.
const TRUNK_LR: f64 = 2e-3;
/// Readout step size, chosen by this application. Large: the head is fresh.
const HEAD_LR: f64 = 0.05;

/// Where the pretrained checkpoint is looked for when no path is given, relative to the
/// repository root. Override with `PARAMEND_CHECKPOINT`; if the file is absent the synthetic
/// fixture runs instead, so this example never requires a download.
const PINNED_CHECKPOINT: &str = "datasets/mirage/mirage.safetensors";

fn main() -> Result<()> {
    let report = run_one_step()?;
    // Print the measured outcome from the returned value, so the example's `main` and its
    // `#[test]` consume exactly the same evidence rather than each re-deriving it.
    println!(
        "\n[report]   loss {:.6e} -> {:.6e}; |grad| {:.6e}; encoder {} tensors moved (max {:.6e}), \
         frozen max {:.1e}; readout max {:.6e}; optimizer step {} at schedule factor {:.6}",
        report.loss_before,
        report.loss_after,
        report.gradient_norm,
        report.encoder_tensors_changed,
        report.encoder_max_change,
        report.frozen_max_change,
        report.readout_max_change,
        report.optimizer_step,
        report.schedule_factor,
    );
    Ok(())
}

/// The whole example, callable from `main` and from the test below.
fn run_one_step() -> Result<Report> {
    let started = Instant::now();
    let device = Device::default();
    let arguments: Vec<String> = std::env::args().collect();
    #[cfg(not(test))]
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/external-one-step");
    #[cfg(test)]
    let scratch = crate::test_support::scratch_root("external-one-step")?;
    #[cfg(test)]
    let out = scratch.path().to_owned();
    fs::create_dir_all(&out).with_context(|| format!("create {}", out.display()))?;
    let (checkpoint, provenance) =
        resolve_checkpoint(if cfg!(test) { None } else { arguments.get(1) }, &out)?;

    println!("Paramend external one-step example — public library surface only.");
    println!("  model:    {} [{provenance}]", checkpoint.display());
    println!("  backend:  Burn 0.20.1 Autodiff<NdArray<f32>>, F32, CPU (chosen by this consumer)");
    println!("  workspace: {}", out.display());
    println!();

    // ---- 1. choose what trains -----------------------------------------------------------
    // This application trains the stem and freezes the other 403 tensors. The selection is a
    // plain prefix list over the checkpoint's public tensor names — no builder, no registry.
    let groups = TrainableGroups {
        prefixes: vec!["stem/".to_owned()],
    };
    let mut encoder = Encoder::<B>::from_checkpoint(&checkpoint, &device, groups.clone())
        .with_context(|| format!("load {}", checkpoint.display()))?;
    let shapes = paramend::encoder::parameter_shapes();
    let trainable: Vec<String> = encoder
        .weights
        .keys()
        .filter(|name| groups.matches(name))
        .cloned()
        .collect();
    ensure!(
        !trainable.is_empty(),
        "the prefix selection matched no encoder tensor"
    );
    let frozen_count = shapes.len() - trainable.len();
    println!(
        "[load]     {} encoder tensors; {} trainable ({} parameters), {frozen_count} frozen",
        encoder.weights.len(),
        trainable.len(),
        encoder.trainable_parameters()
    );
    let frozen_probe = "registers";

    // ---- 2. the consumer's own dataset ----------------------------------------------------
    let dataset = toy_dataset();
    let labels: Vec<usize> = dataset.iter().map(|sample| sample.label).collect();
    let target = one_hot(&labels, &device);
    println!(
        "[data]     {} samples this file generated, labels {labels:?}, [1,3,{CANVAS},{CANVAS}] each",
        dataset.len()
    );

    // ---- 3. forward ----------------------------------------------------------------------
    let mut pooled = Vec::with_capacity(dataset.len());
    for sample in &dataset {
        let (e, s16, s8) = encoder
            .forward_dense(sample.tensor(&device), CANVAS, CANVAS)
            .context("Encoder::forward_dense")?;
        ensure!(
            e.dims()[2] == FEATURES,
            "encoder emitted {} features, expected {FEATURES}",
            e.dims()[2]
        );
        ensure!(
            s16.dims()[1] == 256 && s8.dims()[1] == 128,
            "skip shapes changed: S16 {:?}, S8 {:?}",
            s16.dims(),
            s8.dims()
        );
        // A consumer-side pooling rule: mean over stride-32 tokens, then unit-normalise.
        let token = e.mean_dim(1).reshape([1, FEATURES]);
        let norm = token.clone().powf_scalar(2.0).sum_dim(1).sqrt();
        pooled.push(token / norm);
    }
    let features = Tensor::cat(pooled, 0);
    println!(
        "[forward]  pooled features {:?} (one row per sample)",
        features.dims()
    );

    // ---- 4. the consumer's own objective --------------------------------------------------
    // A 2-class linear readout whose parameters live in this file, not in the library. `AdamW`
    // from `paramend::optim` owns the update rule; the readout below only owns the numbers.
    let mut readout = Readout::new(&device);
    let loss = mse(readout.forward(features.clone()), target);
    let before = scalar(loss.clone())?;
    ensure!(before.is_finite(), "non-finite loss before the step");
    println!("[loss]     consumer MSE before the step: {before:.6e}");

    // ---- 5. one backward ------------------------------------------------------------------
    let grads = loss.backward();
    let mut missing = Vec::new();
    let mut squared = 0.0f64;
    for name in &trainable {
        match encoder.weights[name].grad(&grads) {
            Some(gradient) => {
                for value in floats(gradient)? {
                    squared += f64::from(value) * f64::from(value);
                }
            }
            None => missing.push(name.clone()),
        }
    }
    ensure!(
        missing.is_empty(),
        "no gradient reached {} of {} trainable tensors: {:?}",
        missing.len(),
        trainable.len(),
        missing
    );
    ensure!(
        encoder.weights[frozen_probe].grad(&grads).is_none(),
        "a frozen tensor (`{frozen_probe}`) carries a gradient"
    );
    let grad_norm = squared.sqrt();
    ensure!(
        grad_norm.is_finite() && grad_norm > 0.0,
        "empty or non-finite gradient over the trainable set"
    );
    println!(
        "[backward] {}/{} trainable tensors carry a gradient (L2 {grad_norm:.6e}); \
         frozen `{frozen_probe}` carries none",
        trainable.len(),
        trainable.len()
    );

    // ---- 6. choose the optimizer and the schedule -----------------------------------------
    // Two groups so the two learning rates are visible in the report rather than hard-coded in
    // the arithmetic. `CosineDecay` is a pure function of the step index, which is what makes a
    // schedule safe to recompute after a restart.
    let schedule = Scheduler::CosineDecay {
        total_steps: 100,
        min_ratio: 0.0,
    };
    let readout_group = GroupConfig::new("readout", HEAD_LR, &["readout/"])
        .with_weight_decay(0.01)
        .with_clip(ClipConfig::global(1.0));
    let mut head_optimizer = AdamW::new(vec![readout_group.clone()]);
    let mut head_params = readout.param_map()?;
    let head_grads = readout.grad_map(&grads)?;
    println!(
        "[setup]    encoder: SGD lr {TRUNK_LR:e} over {} tensors; readout: AdamW lr {HEAD_LR:e}, \
         wd 0.01, global clip 1.0; schedule CosineDecay(100 steps)",
        trainable.len()
    );

    // ---- 7. the step ----------------------------------------------------------------------
    let trunk_before = snapshot(&encoder)?;
    let head_before = head_params.clone();

    // The library's explicit encoder update. It returns one gradient L2 norm per tensor and
    // renews each leaf, so a second step would keep accumulating instead of silently stopping.
    let norms = encoder
        .step_sgd(&grads, TRUNK_LR)
        .context("Encoder::step_sgd")?;
    ensure!(
        norms.len() == trainable.len(),
        "step_sgd updated {} of {} trainable tensors",
        norms.len(),
        trainable.len()
    );

    // The consumer's optimizer, over a name -> flat-tensor map of the consumer's own params.
    let report = head_optimizer
        .step(&mut head_params, &head_grads, &schedule)
        .map_err(|error| anyhow::anyhow!("AdamW::step: {error}"))?;
    ensure!(
        report.step == 1,
        "the optimizer reports step {} after one step",
        report.step
    );
    ensure!(
        report.initialised_slots.len() == report.tensors.len(),
        "the first AdamW step must initialise a slot for every tensor"
    );
    readout.load(&head_params, &device)?;

    let trunk_after = snapshot(&encoder)?;
    let trunk_change = change(&trunk_before, &trunk_after, &groups)?;
    let head_change = change(
        &flat_values(&head_before),
        &flat_values(&head_params),
        &readout_group,
    )?;
    ensure!(
        trunk_change.trainable_max > 0.0,
        "the encoder step changed no trainable parameter"
    );
    ensure!(
        trunk_change.frozen_max == 0.0,
        "a frozen encoder parameter moved by {:e}",
        trunk_change.frozen_max
    );
    ensure!(
        head_change.trainable_max > 0.0,
        "the readout step changed no parameter"
    );
    println!(
        "[step]     1 step. encoder: {} tensors moved, max |dtheta| {:.6e}, frozen max {:.1e}; \
         readout: max |dtheta| {:.6e}; schedule factor {:.6}",
        trunk_change.changed,
        trunk_change.trainable_max,
        trunk_change.frozen_max,
        head_change.trainable_max,
        report.schedule_factor
    );

    // ---- 8. re-measure the same objective -------------------------------------------------
    let mut after_features = Vec::with_capacity(dataset.len());
    for sample in &dataset {
        let (e, _, _) = encoder
            .forward_dense(sample.tensor(&device), CANVAS, CANVAS)
            .context("post-step Encoder::forward_dense")?;
        let token = e.mean_dim(1).reshape([1, FEATURES]);
        let norm = token.clone().powf_scalar(2.0).sum_dim(1).sqrt();
        after_features.push(token / norm);
    }
    let after = scalar(mse(
        readout.forward(Tensor::cat(after_features, 0)),
        one_hot(&labels, &device),
    ))?;
    ensure!(after.is_finite(), "non-finite loss after the step");
    println!("[metrics]  consumer MSE after one step: {after:.6e} (was {before:.6e})");

    // ---- 9. save model weights, with no optimizer state -----------------------------------
    // `save_model_weights` takes the parameter map and a path, and has no optimizer parameter.
    // The separation is structural: weights cannot accidentally require optimizer state.
    let weights_path = out.join("readout-weights.json");
    remove_if_present(&weights_path)?;
    paramend::resume::save_model_weights(&head_params, &weights_path)
        .map_err(|error| anyhow::anyhow!("save_model_weights: {error}"))?;
    let digest = paramend::resume::model_tensor_sha256(&head_params)
        .map_err(|error| anyhow::anyhow!("model_tensor_sha256: {error}"))?;
    let bytes = fs::metadata(&weights_path)?.len();
    println!(
        "[save]     readout weights -> {} ({bytes} bytes), digest {}",
        weights_path.display(),
        &digest[..16.min(digest.len())]
    );

    // An encoder checkpoint is a *separate* artifact with its own public call.
    let encoder_path = out.join("encoder-after-one-step.safetensors");
    remove_if_present(&encoder_path)?;
    encoder
        .save_checkpoint(&checkpoint, &encoder_path)
        .with_context(|| format!("save encoder to {}", encoder_path.display()))?;
    let encoder_bytes = fs::metadata(&encoder_path)?.len();
    println!(
        "[save]     encoder checkpoint -> {} ({encoder_bytes} bytes, all {} tensors preserved)",
        encoder_path.display(),
        shapes.len()
    );

    let mut written: Vec<String> = fs::read_dir(&out)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    written.sort();
    ensure!(
        !written.iter().any(|name| name.ends_with(".sqlite")),
        "a SQLite file appeared: {written:?}"
    );
    println!(
        "\n[done]     one optimizer step completed in {:.2}s. Workspace contains {written:?} — \
         no `runs/`, no `experiments.sqlite`, no `paramend` CLI invocation.",
        started.elapsed().as_secs_f64()
    );

    Ok(Report {
        loss_before: before,
        loss_after: after,
        gradient_norm: grad_norm,
        encoder_tensors_changed: trunk_change.changed,
        encoder_max_change: trunk_change.trainable_max,
        frozen_max_change: trunk_change.frozen_max,
        readout_max_change: head_change.trainable_max,
        optimizer_step: report.step,
        schedule_factor: report.schedule_factor,
    })
}

/// What one measured step produced, so the test can assert on it instead of scraping stdout.
#[derive(Debug, Clone, Copy)]
struct Report {
    loss_before: f64,
    loss_after: f64,
    gradient_norm: f64,
    encoder_tensors_changed: usize,
    encoder_max_change: f64,
    frozen_max_change: f64,
    readout_max_change: f64,
    optimizer_step: u64,
    schedule_factor: f64,
}

/// `cargo test --offline --examples` runs this. Root `cargo test` does **not** build `examples/`,
/// which is exactly how a wrong assertion in another example stayed green.
#[cfg(test)]
mod tests {
    use super::*;

    /// One step must actually move the selected tensors, leave the frozen ones untouched, take
    /// exactly one optimizer step, and keep the objective finite.
    #[test]
    fn one_public_api_step_updates_the_model() {
        let report = match run_one_step() {
            Ok(report) => report,
            Err(error) => panic!("one step failed: {error:#}"),
        };
        assert!(
            report.loss_before.is_finite() && report.loss_after.is_finite(),
            "non-finite loss: {report:?}"
        );
        assert!(
            report.gradient_norm > 0.0,
            "no gradient reached the trainable set: {report:?}"
        );
        assert!(
            report.encoder_tensors_changed > 0,
            "the encoder step changed nothing: {report:?}"
        );
        assert!(
            report.encoder_max_change > 0.0,
            "the encoder's largest change is zero: {report:?}"
        );
        assert_eq!(
            report.frozen_max_change, 0.0,
            "a frozen parameter moved: {report:?}"
        );
        assert!(
            report.readout_max_change > 0.0,
            "the readout did not move: {report:?}"
        );
        assert_eq!(
            report.optimizer_step, 1,
            "exactly one optimizer step must have run: {report:?}"
        );
        // `CosineDecay::factor(0)` is exactly 1.0, and only step 0 has run.
        assert!(
            (report.schedule_factor - 1.0).abs() < 1e-12,
            "the first step must evaluate the schedule at step 0: {report:?}"
        );
    }

    /// A frozen selection must still run a full forward/backward and change nothing, which
    /// distinguishes "the step is correct" from "the step happened to touch a frozen tensor".
    #[test]
    fn a_fully_frozen_selection_steps_nothing() -> Result<()> {
        let device = Device::default();
        let scratch = crate::test_support::scratch_root("external-one-step")?;
        let out = scratch.path().to_owned();
        fs::create_dir_all(&out)?;
        let (checkpoint, _) = resolve_checkpoint(None, &out)?;
        let mut frozen =
            Encoder::<B>::from_checkpoint(&checkpoint, &device, TrainableGroups::default())?;
        assert_eq!(
            frozen.trainable_parameters(),
            0,
            "TrainableGroups::default() must select nothing"
        );
        let sample = toy_dataset().remove(0);
        let loss = frozen
            .forward_dense(sample.tensor(&device), CANVAS, CANVAS)?
            .0
            .powf_scalar(2.0)
            .mean();
        let grads = loss.backward();
        let norms = frozen.step_sgd(&grads, 1e-3)?;
        assert!(
            norms.is_empty(),
            "a frozen encoder stepped {} tensors",
            norms.len()
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Consumer-owned pieces: data, readout, objective, optimiser plumbing.
// ---------------------------------------------------------------------------------------------

/// A deterministic 64-bit LCG. No RNG crate, no OS entropy, so every number is reproducible.
struct Stream(u64);

impl Stream {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as f32 / (1u64 << 31) as f32
    }

    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
}

/// One consumer sample: a bright square whose quadrant is the only class signal.
struct ToySample {
    label: usize,
    pixels: Vec<f32>,
}

impl ToySample {
    fn tensor(&self, device: &Device) -> Tensor<B, 4> {
        Tensor::from_data(
            TensorData::new(self.pixels.clone(), [1, 3, CANVAS, CANVAS]),
            device,
        )
    }
}

fn toy_dataset() -> Vec<ToySample> {
    let mut samples = Vec::new();
    for (variant, label) in [(0usize, 0usize), (1, 1)] {
        let mut stream =
            Stream::new(0x9e37_79b9_7f4a_7c15 ^ ((variant as u64) << 17) ^ ((label as u64) << 3));
        let mut pixels = Vec::with_capacity(3 * CANVAS * CANVAS);
        for channel in 0..3 {
            for row in 0..CANVAS {
                for column in 0..CANVAS {
                    let inside = if label == 0 {
                        (4..12).contains(&row) && (4..12).contains(&column)
                    } else {
                        (20..28).contains(&row) && (20..28).contains(&column)
                    };
                    let value = if inside { 1.0 } else { -0.5 };
                    pixels.push(value + stream.between(-0.1, 0.1) + 0.02 * channel as f32);
                }
            }
        }
        samples.push(ToySample { label, pixels });
    }
    samples
}

fn one_hot(labels: &[usize], device: &Device) -> Tensor<B, 2> {
    let mut values = Vec::with_capacity(labels.len() * CLASSES);
    for label in labels {
        for class in 0..CLASSES {
            values.push(f32::from(u8::from(class == *label)));
        }
    }
    Tensor::from_data(TensorData::new(values, [labels.len(), CLASSES]), device)
}

/// The consumer's head: a 2-class linear readout over pooled encoder features.
struct Readout {
    weight: Tensor<B, 2>,
    bias: Tensor<B, 2>,
}

impl Readout {
    fn new(device: &Device) -> Self {
        let mut stream = Stream::new(0x2545_f491_4f6c_dd1d);
        let weight: Vec<f32> = (0..FEATURES * CLASSES)
            .map(|_| stream.between(-0.02, 0.02))
            .collect();
        let bias: Vec<f32> = (0..CLASSES).map(|_| stream.between(-0.02, 0.02)).collect();
        Self {
            weight: Tensor::from_data(TensorData::new(weight, [FEATURES, CLASSES]), device)
                .require_grad(),
            bias: Tensor::from_data(TensorData::new(bias, [1, CLASSES]), device).require_grad(),
        }
    }

    fn forward(&self, features: Tensor<B, 2>) -> Tensor<B, 2> {
        features.matmul(self.weight.clone()) + self.bias.clone()
    }

    /// The readout's parameters as the rank-agnostic map `paramend::optim` consumes.
    fn param_map(&self) -> Result<ParamMap> {
        let mut map = ParamMap::new();
        map.insert(
            "readout/weight".to_owned(),
            FlatTensor::new(vec![FEATURES, CLASSES], floats(self.weight.clone())?)
                .map_err(|error| anyhow::anyhow!("readout/weight: {error}"))?,
        );
        map.insert(
            "readout/bias".to_owned(),
            FlatTensor::new(vec![1, CLASSES], floats(self.bias.clone())?)
                .map_err(|error| anyhow::anyhow!("readout/bias: {error}"))?,
        );
        Ok(map)
    }

    /// The readout's gradients in the same layout, so one call can consume both.
    fn grad_map(&self, grads: &<B as AutodiffBackend>::Gradients) -> Result<ParamMap> {
        let weight = self
            .weight
            .grad(grads)
            .context("readout weight has no gradient")?;
        let bias = self
            .bias
            .grad(grads)
            .context("readout bias has no gradient")?;
        let mut map = ParamMap::new();
        map.insert(
            "readout/weight".to_owned(),
            FlatTensor::new(vec![FEATURES, CLASSES], floats(weight)?)
                .map_err(|error| anyhow::anyhow!("readout/weight gradient: {error}"))?,
        );
        map.insert(
            "readout/bias".to_owned(),
            FlatTensor::new(vec![1, CLASSES], floats(bias)?)
                .map_err(|error| anyhow::anyhow!("readout/bias gradient: {error}"))?,
        );
        Ok(map)
    }

    /// Write the optimizer's result back into this consumer's Burn tensors, renewing the leaves
    /// so the next `backward()` sees them.
    fn load(&mut self, params: &ParamMap, device: &Device) -> Result<()> {
        let weight = params.get("readout/weight").context("readout/weight")?;
        let bias = params.get("readout/bias").context("readout/bias")?;
        self.weight = Tensor::from_data(
            TensorData::new(weight.values.clone(), [FEATURES, CLASSES]),
            device,
        )
        .require_grad();
        self.bias = Tensor::from_data(TensorData::new(bias.values.clone(), [1, CLASSES]), device)
            .require_grad();
        Ok(())
    }
}

/// The consumer's objective: mean squared error against one-hot targets.
fn mse(prediction: Tensor<B, 2>, target: Tensor<B, 2>) -> Tensor<B, 1> {
    (prediction - target).powf_scalar(2.0).mean()
}

// ---------------------------------------------------------------------------------------------
// Small helpers: value extraction, snapshots, change reports.
// ---------------------------------------------------------------------------------------------

fn floats<Bk: Backend, const D: usize>(tensor: Tensor<Bk, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("tensor data: {error:?}"))?
        .to_vec())
}

fn scalar(tensor: Tensor<B, 1>) -> Result<f64> {
    let value = f64::from(tensor.into_scalar());
    ensure!(value.is_finite(), "non-finite scalar");
    Ok(value)
}

fn snapshot(encoder: &Encoder<B>) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in &encoder.weights {
        map.insert(name.clone(), floats(tensor.clone())?);
    }
    Ok(map)
}

/// `paramend::optim::ParamMap` -> `name -> values`, so the same change report can compare the
/// encoder snapshot and the readout's optimizer map.
fn flat_values(params: &ParamMap) -> BTreeMap<String, Vec<f32>> {
    params
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor.values.clone()))
        .collect()
}

struct Change {
    trainable_max: f64,
    frozen_max: f64,
    changed: usize,
}

/// Largest absolute and count-of-changed per tensor, split into the selected and frozen sets.
trait Matches {
    fn matches(&self, name: &str) -> bool;
}

impl Matches for TrainableGroups {
    fn matches(&self, name: &str) -> bool {
        TrainableGroups::matches(self, name)
    }
}

impl Matches for GroupConfig {
    fn matches(&self, name: &str) -> bool {
        GroupConfig::matches(self, name)
    }
}

fn change<M: Matches>(
    before: &BTreeMap<String, Vec<f32>>,
    after: &BTreeMap<String, Vec<f32>>,
    selection: &M,
) -> Result<Change> {
    let mut out = Change {
        trainable_max: 0.0,
        frozen_max: 0.0,
        changed: 0,
    };
    for (name, previous) in before {
        let current = after
            .get(name)
            .with_context(|| format!("tensor {name} disappeared"))?;
        ensure!(
            previous.len() == current.len(),
            "tensor {name} changed length"
        );
        let mut maximum = 0.0f64;
        for (left, right) in previous.iter().zip(current) {
            maximum = maximum.max(f64::from((left - right).abs()));
        }
        if selection.matches(name) {
            out.trainable_max = out.trainable_max.max(maximum);
            if maximum > 0.0 {
                out.changed += 1;
            }
        } else {
            out.frozen_max = out.frozen_max.max(maximum);
        }
    }
    Ok(out)
}

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("remove {}", path.display())),
    }
}

/// The pretrained checkpoint if present, otherwise a synthetic encoder-only one written here from
/// the crate's own public shape map — so this example needs no 216 MB artifact and no network.
fn resolve_checkpoint(argument: Option<&String>, out: &Path) -> Result<(PathBuf, &'static str)> {
    if let Some(path) = argument {
        return Ok((PathBuf::from(path), "argument"));
    }
    if let Some(path) = std::env::var_os("PARAMEND_CHECKPOINT") {
        return Ok((PathBuf::from(path), "PARAMEND_CHECKPOINT"));
    }
    if std::env::var_os("PARAMEND_ONE_STEP_SYNTHETIC").is_none_or(|value| value == "0")
        && Path::new(PINNED_CHECKPOINT).exists()
    {
        return Ok((
            PathBuf::from(PINNED_CHECKPOINT),
            "pinned pretrained Mirage encoder",
        ));
    }
    let path = out.join("synthetic-encoder.safetensors");
    if path.exists() {
        return Ok((path, "synthetic encoder, generated in-process"));
    }
    write_synthetic_checkpoint(&path)?;
    Ok((path, "synthetic encoder, generated in-process"))
}

fn write_synthetic_checkpoint(path: &Path) -> Result<()> {
    let mut shapes: Vec<(String, Vec<usize>)> =
        paramend::encoder::parameter_shapes().into_iter().collect();
    shapes.sort();
    let mut stream = Stream::new(0x5eed_0000_0000_0001);
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(shapes.len());
    for (name, shape) in &shapes {
        let count = shape.iter().product::<usize>();
        // Small weights keep the untrained deep graph finite.
        let bytes: Vec<u8> = (0..count)
            .flat_map(|_| stream.between(-0.05, 0.05).to_le_bytes())
            .collect();
        owned.push((name.clone(), shape.clone(), bytes));
    }
    let views: Result<Vec<(&str, TensorView<'_>)>> = owned
        .iter()
        .map(|(name, shape, bytes)| {
            Ok((
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes)
                    .map_err(|error| anyhow::anyhow!("tensor view {name}: {error}"))?,
            ))
        })
        .collect();
    safetensors::tensor::serialize_to_file(views?, &None, path)
        .map_err(|error| anyhow::anyhow!("serialize {}: {error}", path.display()))?;
    Ok(())
}
