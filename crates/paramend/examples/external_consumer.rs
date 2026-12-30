//! External-consumer proof: Paramend is a toolkit, not a workflow.
//!
//! This binary is written the way a *different* Rust application would use the crate. It touches
//! only the public surface (`paramend::encoder`, `paramend::neck`, `paramend::spatial_mask`)
//! and never the `paramend` CLI, SQLite, `runs/`, the experiment lifecycle, `Config` or `train`.
//!
//! Nine steps, each printed:
//!
//! 1. **load** a model component: `Encoder::from_checkpoint` on the pretrained Mirage encoder
//!    (or on an in-process synthetic checkpoint when no pretrained one is available).
//! 2. **select** trainable parameters: `TrainableGroups` (two prefixes), with the trainable and
//!    frozen parameter counts derived from the same public shape map.
//! 3. **data**: two 32x32 RGB toy images built in this file; no dataset file, no download.
//! 4. **forward**: `Encoder::forward_dense` -> `(E, S16, S8)`, pooled over tokens to one
//!    512-vector per sample.
//! 5. **loss**: this consumer's own objective, mean squared error against one-hot targets on a
//!    2-class readout the consumer owns. It is *not* `detection_loss` and not cross-entropy.
//! 6. **backward**: `loss.backward()`, with gradient presence asserted tensor by tensor and
//!    gradient absence asserted for a frozen tensor.
//! 7. **optimizer step**: `Encoder::step_sgd` for the component plus a hand-written update of the
//!    consumer's readout; the parameter delta is measured and asserted non-zero.
//! 8. **metrics**: loss and accuracy before vs after, plus the per-tensor delta report.
//! 9. **save**: `Encoder::save_checkpoint`, reload with `TrainableGroups::default()`, then the
//!    weights and outputs of the trained and reloaded encoder compared bit for bit.
//!
//! An extra section **[10]** composes the dense neck and raw head from the same checkpoint, to
//! show a second component and its own `NeckParams::step_sgd`.
//!
//! Usage: `cargo run --offline --example external_consumer [CHECKPOINT] [OUTPUT_DIR]`
//!
//! `CHECKPOINT` defaults to `$PARAMEND_CHECKPOINT`, then to the pinned pretrained Mirage
//! checkpoint, then to a synthetic encoder+neck checkpoint written into `OUTPUT_DIR`.
//! `OUTPUT_DIR` defaults to `<repo>/target/external-consumer`; the only bytes this process writes
//! are the saved weights and (on the synthetic path) the generated checkpoint.
//!
//! Canvas 32 is the smallest legal canvas (a positive multiple of 32) and the cheapest
//! full-encoder execution: `E [1,1,512]`, `S16 [1,256,2,2]`, `S8 [1,128,4,4]`. The whole run is
//! six full-encoder executions and one joint backward, so it finishes in seconds in a debug build
//! on the CPU-only `NdArray` backend.

use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{
        Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
};
use paramend::encoder::{Encoder, TrainableGroups};
use safetensors::tensor::{Dtype, TensorView};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;
type Device = <B as Backend>::Device;

/// The smallest legal canvas, and therefore the cheapest full-encoder execution.
const CANVAS: usize = 32;
/// Stride-32 tokens in `E` at this canvas.
const TOKENS: usize = (CANVAS / 32) * (CANVAS / 32);
/// Encoder output width, asserted against the actual feature length at runtime.
const FEATURES: usize = 512;
/// Two toy classes: a square in the top-left quadrant vs the bottom-right quadrant.
const CLASSES: usize = 2;
/// Consumer-chosen encoder step size, before this consumer's own global-norm clipping.
const ENCODER_LR: f64 = 2e-3;
/// Consumer-chosen readout step size, valid because the features are unit length.
const READOUT_LR: f64 = 0.05;
/// Readout-only warmup steps on cached features: consumer policy, not library policy.
const WARMUP_STEPS: usize = 30;

/// Where the pinned Mirage checkpoint is looked for when no path is given, relative to the
/// repository root. Override with `PARAMEND_CHECKPOINT` or a command-line argument; if the file
/// is absent the synthetic fixture path below runs instead, so this example never requires a
/// 216 MB download.
const PINNED_CHECKPOINT: &str = "datasets/mirage/mirage.safetensors";

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    let out = arguments
        .get(2)
        .map_or_else(default_output_dir, PathBuf::from);
    fs::create_dir_all(&out).with_context(|| format!("create {}", out.display()))?;
    let (checkpoint, provenance) = resolve_checkpoint(arguments.get(1), &out)?;
    let device = Device::default();

    println!("Paramend external consumer: public library surface only, no CLI, no SQLite.");
    println!("backend:    Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU (selected by the consumer)");
    println!("checkpoint: {} [{provenance}]", checkpoint.display());
    println!("output dir: {}\n", out.display());

    // ---- 1. load -------------------------------------------------------------------------
    // Two prefixes, chosen by this consumer: the complete stem and the last body block. Nothing
    // else in the encoder is trainable, so the other 390 tensors stay frozen.
    let groups = TrainableGroups {
        prefixes: vec!["stem/".to_owned(), "body_15/".to_owned()],
    };
    let mut encoder = Encoder::<B>::from_checkpoint(&checkpoint, &device, groups.clone())
        .with_context(|| format!("load encoder from {}", checkpoint.display()))?;
    let shapes = paramend::encoder::parameter_shapes();
    println!(
        "[1] load        {} tensors loaded from the checkpoint; the public shape map has {} entries \
         ({:.0}ms)",
        encoder.weights.len(),
        shapes.len(),
        started.elapsed().as_secs_f64() * 1e3
    );

    // ---- 2. select -----------------------------------------------------------------------
    let trainable_names: Vec<String> = encoder
        .weights
        .keys()
        .filter(|name| groups.matches(name))
        .cloned()
        .collect();
    ensure!(
        !trainable_names.is_empty(),
        "TrainableGroups selected no tensor"
    );
    let trainable_by_shape: usize = shapes
        .iter()
        .filter(|(name, _)| groups.matches(name))
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum();
    ensure!(
        encoder.trainable_parameters() == trainable_by_shape,
        "trainable_parameters() disagrees with the public shape map"
    );
    let frozen_parameters: usize = shapes
        .iter()
        .filter(|(name, _)| !groups.matches(name))
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum();
    println!(
        "[2] select      {} trainable tensors ({} parameters) via {:?}; {} frozen parameters in {} tensors",
        trainable_names.len(),
        encoder.trainable_parameters(),
        groups.prefixes,
        frozen_parameters,
        shapes.len() - trainable_names.len()
    );

    // ---- 3. data -------------------------------------------------------------------------
    let dataset = toy_dataset();
    let labels: Vec<usize> = dataset.iter().map(|sample| sample.label).collect();
    let targets = target_batch(&dataset, &device);
    println!(
        "[3] data        {} consumer-generated samples, {} classes, [1,3,{CANVAS},{CANVAS}] each, labels {labels:?}",
        dataset.len(),
        CLASSES
    );

    // ---- 4. forward ----------------------------------------------------------------------
    let mut pooled = Vec::with_capacity(dataset.len());
    let mut skip_shapes = None;
    for sample in &dataset {
        let (e, s16, s8) = encoder
            .forward_dense(sample.tensor(&device), CANVAS, CANVAS)
            .context("Encoder::forward_dense")?;
        ensure!(
            e.dims() == [1, TOKENS, FEATURES],
            "E extent {:?} is not [1,{TOKENS},{FEATURES}]",
            e.dims()
        );
        skip_shapes = Some((s16.dims(), s8.dims()));
        let token = e.mean_dim(1).reshape([1, FEATURES]);
        // This consumer normalises each pooled vector to unit length before its readout. That is
        // consumer design, not a library operation: it keeps the two-class logits in a range where
        // one honest learning rate is finite for the whole run.
        let norm = token.clone().powf_scalar(2.0).sum_dim(1).sqrt();
        pooled.push(token / norm);
    }
    let (s16_shape, s8_shape) = skip_shapes.context("no forward executed")?;
    let tracked = Tensor::cat(pooled.clone(), 0);
    println!(
        "[4] forward     E [1,{TOKENS},{FEATURES}] -> pooled {:?}; skips S16 {s16_shape:?}, S8 {s8_shape:?}",
        tracked.dims()
    );

    // ---- 5. loss -------------------------------------------------------------------------
    // This consumer's head: a 2-class linear readout owned and optimized here.
    let mut readout = Readout::new(&device);
    let cached = Tensor::cat(pooled.iter().map(|row| row.clone().detach()).collect(), 0);
    let initial = score(&readout, &cached, &labels)?;
    // Head-only warmup on cached (detached) features: ordinary consumer policy, no extra encoder
    // execution, and it makes the post-step metrics informative instead of readout noise.
    let mut warmup = Vec::with_capacity(WARMUP_STEPS);
    for _ in 0..WARMUP_STEPS {
        let warmup_loss = mse(readout.forward(cached.clone()), targets.clone());
        warmup.push(scalar_of(warmup_loss.clone())?);
        let grads = warmup_loss.backward();
        readout.step(&grads, READOUT_LR)?;
    }
    let warmup_first = warmup.first().copied().context("empty warmup")?;
    let warmup_last = warmup.last().copied().context("empty warmup")?;
    let loss = mse(readout.forward(tracked), targets.clone());
    let scalar = scalar_of(loss.clone())?;
    ensure!(scalar.is_finite(), "nonfinite consumer loss");
    println!(
        "[5] loss        consumer MSE over the {}-sample batch after {WARMUP_STEPS} readout-only steps: \
         {scalar:.6e} (warmup {warmup_first:.4e} -> {warmup_last:.4e})",
        dataset.len()
    );

    // ---- 6. backward ---------------------------------------------------------------------
    let grads = loss.backward();
    let (present, missing, norm) = gradient_stats(&encoder, &grads, &trainable_names)?;
    ensure!(
        missing.is_empty(),
        "no gradient for {} of {} trainable tensors: {:?}",
        missing.len(),
        trainable_names.len(),
        missing
    );
    ensure!(
        present == trainable_names.len(),
        "gradient count mismatch: {present}"
    );
    ensure!(
        norm.is_finite() && norm > 0.0,
        "zero or nonfinite gradient norm"
    );
    ensure!(
        encoder.weights["registers"].grad(&grads).is_none(),
        "a frozen tensor carries a gradient"
    );
    println!(
        "[6] backward    {present}/{} trainable tensors carry a gradient, global L2 norm {norm:.6e}; \
         frozen `registers` carries none",
        trainable_names.len()
    );

    // ---- 7. optimizer step ---------------------------------------------------------------
    let before = snapshot(&encoder)?;
    // The consumer owns the step size; global-norm clipping is this application's policy.
    let encoder_lr = ENCODER_LR / norm.max(1.0);
    let norms = encoder
        .step_sgd(&grads, encoder_lr)
        .context("Encoder::step_sgd on the selected groups")?;
    ensure!(
        norms.len() == trainable_names.len(),
        "step_sgd updated {} of {} trainable tensors",
        norms.len(),
        trainable_names.len()
    );
    readout.step(&grads, READOUT_LR)?;
    let after = snapshot(&encoder)?;
    let delta = changes(&before, &after, &encoder.groups)?;
    ensure!(
        delta.trainable_max > 0.0,
        "the optimizer step changed nothing"
    );
    ensure!(
        delta.frozen_max == 0.0,
        "a frozen parameter moved by {:e}",
        delta.frozen_max
    );
    let (proof_name, proof_before, proof_after) = delta
        .worst
        .as_ref()
        .and_then(|(name, _)| {
            Some((
                name,
                before.get(name)?.first().copied()?,
                after.get(name)?.first().copied()?,
            ))
        })
        .context("no changed tensor to report")?;
    println!(
        "[7] step        1 SGD step over the batch: encoder lr {encoder_lr:.3e} (global-norm clipped), \
         readout lr {READOUT_LR:e}; {} of {} trainable tensors changed, max |dtheta| {:.6e}, total L1 {:.6e}",
        delta.changed,
        trainable_names.len(),
        delta.trainable_max,
        delta.trainable_l1
    );
    println!(
        "               proof: `{proof_name}` element 0 moved {proof_before:.8} -> {proof_after:.8} ({:+.3e})",
        f64::from(proof_after - proof_before)
    );

    // ---- 8. metrics ----------------------------------------------------------------------
    let mut post = Vec::with_capacity(dataset.len());
    let mut post_first = None;
    for (index, sample) in dataset.iter().enumerate() {
        let (e, s16, s8) = encoder
            .forward_dense(sample.tensor(&device), CANVAS, CANVAS)
            .context("post-step Encoder::forward_dense")?;
        let token = e.mean_dim(1).reshape([1, FEATURES]);
        let features = token.clone() / token.clone().powf_scalar(2.0).sum_dim(1).sqrt();
        if index == 0 {
            post_first = Some((features.clone(), token, s16, s8));
        }
        post.push(features);
    }
    let (trained_features, trained_e, post_s16, post_s8) =
        post_first.context("no post-step forward recorded")?;
    let final_metrics = score(&readout, &Tensor::cat(post, 0), &labels)?;
    println!(
        "[8] metrics     consumer MSE {:.6e} -> {:.6e}, accuracy {:.3} -> {:.3} over {} samples",
        initial.mean_squared_error,
        final_metrics.mean_squared_error,
        initial.accuracy,
        final_metrics.accuracy,
        dataset.len()
    );
    println!(
        "               per-sample MSE [{}] -> [{}]; predicted {:?} vs truth {labels:?}",
        join(&initial),
        join(&final_metrics),
        final_metrics
            .per_sample
            .iter()
            .map(|(_, predicted)| *predicted)
            .collect::<Vec<_>>()
    );
    println!(
        "               delta since load: L1 {:.6e}, max {:.6e}, {} of {} trainable tensors moved, \
         frozen max {:.1e}",
        delta.trainable_l1,
        delta.trainable_max,
        delta.changed,
        trainable_names.len(),
        delta.frozen_max
    );

    // ---- 9. save + reload ----------------------------------------------------------------
    let saved = out.join("external-consumer-encoder.safetensors");
    remove_if_present(&saved)?;
    encoder
        .save_checkpoint(&checkpoint, &saved)
        .with_context(|| format!("save encoder to {}", saved.display()))?;
    let reloaded = Encoder::<B>::from_checkpoint(&saved, &device, TrainableGroups::default())?;
    ensure!(
        reloaded.trainable_parameters() == 0,
        "a reload with TrainableGroups::default() has trainable parameters"
    );
    // Weights: every one of the 417 tensors, trained vs reloaded.
    let reloaded_snapshot = snapshot(&reloaded)?;
    let weight_error = max_absolute(&flatten(&after), &flatten(&reloaded_snapshot))?;
    // Outputs: the same sample, trained vs reloaded, on the same graph. The raw stride-32 tokens
    // are compared, not the consumer's normalised version, so nothing in this file can mask a
    // difference.
    let (restored, _, _) = reloaded
        .forward_dense(dataset[0].tensor(&device), CANVAS, CANVAS)
        .context("reloaded Encoder::forward_dense")?;
    let restored = restored.mean_dim(1).reshape([1, FEATURES]);
    let reload_error = max_absolute(&values(trained_e)?, &values(restored)?)?;
    ensure!(
        reload_error == 0.0,
        "reload changed the encoder output by {reload_error:e}"
    );
    ensure!(
        weight_error == 0.0,
        "reload changed the weights by {weight_error:e}"
    );
    let bytes = fs::metadata(&saved)?.len();
    println!(
        "[9] save        {} ({bytes} bytes); reload with TrainableGroups::default() -> 0 trainable \
         parameters; weights max |difference| {weight_error:e}, output max |difference| {reload_error:e}",
        saved.display()
    );

    // ---- 10. a second component: the dense neck + raw head -------------------------------
    let mut neck_params = paramend::neck::NeckParams::from_checkpoint(&checkpoint, &device)
        .map_err(|error| anyhow::anyhow!("neck parameters: {error}"))?;
    let (features, s16, s8) = (trained_features, post_s16, post_s8);
    let dense = paramend::mirage_neck(
        features.reshape([1, TOKENS, FEATURES]).detach(),
        s16.detach(),
        s8.detach(),
        paramend::spatial_mask(CANVAS, CANVAS, CANVAS, CANVAS, 16, &device),
        paramend::spatial_mask(CANVAS, CANVAS, CANVAS, CANVAS, 8, &device),
        &neck_params,
    )
    .map_err(|error| anyhow::anyhow!("mirage_neck: {error}"))?;
    let dense_shape = dense.dims();
    let raw = paramend::raw_head(
        dense,
        neck_params.head_out.clone(),
        neck_params.head_bias.clone(),
    )
    .map_err(|error| anyhow::anyhow!("raw_head: {error}"))?;
    let raw_shape = raw.dims();
    // The neck is a separate component with its own step. The objective here is the mean of the
    // squared raw logits, used only to show the composed path is differentiable end to end.
    let dense_loss = raw.powf_scalar(2.0).mean();
    let dense_loss_value = scalar_of(dense_loss.clone())?;
    let grads = dense_loss.backward();
    let neck_norms = neck_params
        .step_sgd(&grads, 1e-4)
        .map_err(|error| anyhow::anyhow!("NeckParams::step_sgd: {error}"))?;
    println!(
        "[10] compose    neck D {dense_shape:?} -> raw head {raw_shape:?}; {} neck/head tensors stepped \
         with their own step_sgd (largest gradient norm {:.6e}); loss {dense_loss_value:.6e}",
        neck_norms.len(),
        neck_norms.values().copied().fold(0.0f64, f64::max)
    );

    // ---- evidence that nothing else was touched -----------------------------------------
    let mut written: Vec<String> = fs::read_dir(&out)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    written.sort();
    ensure!(
        !written.iter().any(|name| name.ends_with(".sqlite")),
        "a SQLite file appeared in the output directory: {written:?}"
    );
    println!(
        "\nfiles written: {written:?} (under the output dir only; no `runs/`, no `experiments.sqlite`, \
         no `paramend` CLI invocation)"
    );
    println!(
        "all nine steps completed and every assertion passed in {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `[0.0000e0, 0.0000e0]` for a metrics report: the format string is not repeatable per element.
fn join(metrics: &Metrics) -> String {
    metrics
        .per_sample
        .iter()
        .map(|(loss, _)| format!("{loss:.4e}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// A deterministic 64-bit linear congruential stream: no RNG crate and no OS entropy, so every
/// number this example prints is reproducible on any platform.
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

    /// A value in `[low, high)`.
    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
}

/// One consumer-owned toy image: a bright square whose quadrant encodes the class.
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

/// One image per class: the square's quadrant is the only class signal, everything else is noise.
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

/// The consumer's readout: a 2-class linear head over the pooled encoder features, owned and
/// optimized here, not by the library.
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

    /// This consumer's optimizer: plain SGD with the same explicit leaf renewal the library
    /// documents, applied to tensors the consumer owns.
    fn step(&mut self, grads: &<B as AutodiffBackend>::Gradients, lr: f64) -> Result<()> {
        let weight = self
            .weight
            .grad(grads)
            .context("readout weight gradient missing")?;
        let bias = self
            .bias
            .grad(grads)
            .context("readout bias gradient missing")?;
        self.weight = (self.weight.clone() - Tensor::<B, 2>::from_inner(weight) * lr)
            .detach()
            .require_grad();
        self.bias = (self.bias.clone() - Tensor::<B, 2>::from_inner(bias) * lr)
            .detach()
            .require_grad();
        Ok(())
    }
}

/// This consumer's loss: mean squared error against one-hot targets. Deliberately not the
/// library's `detection_loss` and not a Burn cross-entropy module.
fn mse(prediction: Tensor<B, 2>, target: Tensor<B, 2>) -> Tensor<B, 1> {
    (prediction - target).powf_scalar(2.0).mean()
}

fn target_batch(dataset: &[ToySample], device: &Device) -> Tensor<B, 2> {
    let mut values = Vec::with_capacity(dataset.len() * CLASSES);
    for sample in dataset {
        for class in 0..CLASSES {
            values.push(f32::from(u8::from(class == sample.label)));
        }
    }
    Tensor::from_data(TensorData::new(values, [dataset.len(), CLASSES]), device)
}

/// Loss and accuracy of the consumer readout on pooled features, with no optimizer involved.
struct Metrics {
    mean_squared_error: f64,
    accuracy: f64,
    per_sample: Vec<(f64, usize)>,
}

fn score(readout: &Readout, features: &Tensor<B, 2>, labels: &[usize]) -> Result<Metrics> {
    ensure!(
        features.dims()[0] == labels.len() && !labels.is_empty(),
        "rows {} differ from labels {}",
        features.dims()[0],
        labels.len()
    );
    let logits = values(readout.forward(features.clone()))?;
    let rows = logits.chunks_exact(CLASSES);
    let mut per_sample = Vec::with_capacity(labels.len());
    for (row, label) in rows.zip(labels) {
        let predicted = (0..CLASSES)
            .max_by(|&left, &right| {
                row[left]
                    .total_cmp(&row[right])
                    .then_with(|| right.cmp(&left))
            })
            .unwrap_or(0);
        let loss = row
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let target = f64::from(u8::from(index == *label));
                (f64::from(*value) - target).powi(2)
            })
            .sum::<f64>()
            / CLASSES as f64;
        per_sample.push((loss, predicted));
    }
    let count = labels.len() as f64;
    Ok(Metrics {
        mean_squared_error: per_sample.iter().map(|(loss, _)| *loss).sum::<f64>() / count,
        accuracy: per_sample
            .iter()
            .zip(labels)
            .filter(|((_, predicted), label)| predicted == *label)
            .count() as f64
            / count,
        per_sample,
    })
}

/// Per-tensor gradient presence and the global L2 norm over the selected tensors.
fn gradient_stats(
    encoder: &Encoder<B>,
    grads: &<B as AutodiffBackend>::Gradients,
    names: &[String],
) -> Result<(usize, Vec<String>, f64)> {
    let mut present = 0usize;
    let mut missing = Vec::new();
    let mut squared = 0.0f64;
    for name in names {
        match encoder.weights[name].grad(grads) {
            Some(gradient) => {
                present += 1;
                for value in values(gradient)? {
                    squared += f64::from(value) * f64::from(value);
                }
            }
            None => missing.push(name.clone()),
        }
    }
    Ok((present, missing, squared.sqrt()))
}

/// A value snapshot of every encoder tensor, keyed by checkpoint name.
fn snapshot(encoder: &Encoder<B>) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in &encoder.weights {
        map.insert(name.clone(), values(tensor.clone())?);
    }
    Ok(map)
}

fn flatten(map: &BTreeMap<String, Vec<f32>>) -> Vec<f32> {
    let mut out = Vec::new();
    for values in map.values() {
        out.extend_from_slice(values);
    }
    out
}

/// Per-tensor change between two snapshots, split into the trainable and frozen sets.
struct Changes {
    trainable_max: f64,
    trainable_l1: f64,
    frozen_max: f64,
    changed: usize,
    worst: Option<(String, f64)>,
}

fn changes(
    before: &BTreeMap<String, Vec<f32>>,
    after: &BTreeMap<String, Vec<f32>>,
    groups: &TrainableGroups,
) -> Result<Changes> {
    let mut out = Changes {
        trainable_max: 0.0,
        trainable_l1: 0.0,
        frozen_max: 0.0,
        changed: 0,
        worst: None,
    };
    for (name, previous) in before {
        let current = after
            .get(name)
            .with_context(|| format!("tensor {name} disappeared"))?;
        ensure!(
            previous.len() == current.len(),
            "tensor {name} changed length"
        );
        let mut max = 0.0f64;
        let mut l1 = 0.0f64;
        for (left, right) in previous.iter().zip(current) {
            let difference = f64::from((left - right).abs());
            max = max.max(difference);
            l1 += difference;
        }
        if groups.matches(name) {
            out.trainable_max = out.trainable_max.max(max);
            out.trainable_l1 += l1;
            if max > 0.0 {
                out.changed += 1;
            }
            if out.worst.as_ref().is_none_or(|(_, worst)| max > *worst) {
                out.worst = Some((name.clone(), max));
            }
        } else {
            out.frozen_max = out.frozen_max.max(max);
        }
    }
    Ok(out)
}

fn values<Bk: Backend, const D: usize>(tensor: Tensor<Bk, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|error| anyhow::anyhow!("tensor data {error:?}"))?
        .to_vec())
}

fn scalar_of(tensor: Tensor<B, 1>) -> Result<f64> {
    let value = f64::from(tensor.into_scalar());
    ensure!(value.is_finite(), "nonfinite scalar");
    Ok(value)
}

fn max_absolute(left: &[f32], right: &[f32]) -> Result<f64> {
    ensure!(
        left.len() == right.len() && !left.is_empty(),
        "comparison lengths differ: {} vs {}",
        left.len(),
        right.len()
    );
    Ok(left
        .iter()
        .zip(right)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0f64, f64::max))
}

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("remove {}", path.display())),
    }
}

fn default_output_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/external-consumer")
}

/// Real checkpoint if one is available, otherwise an encoder+neck-only synthetic one generated
/// here from the crate's own public shape maps.
fn resolve_checkpoint(argument: Option<&String>, out: &Path) -> Result<(PathBuf, &'static str)> {
    if let Some(path) = argument {
        return Ok((PathBuf::from(path), "argument"));
    }
    if let Some(path) = std::env::var_os("PARAMEND_CHECKPOINT") {
        return Ok((PathBuf::from(path), "PARAMEND_CHECKPOINT"));
    }
    // `PARAMEND_CONSUMER_SYNTHETIC=1` forces the no-pretrained-artifact path, so CI and any
    // machine without the 216 MB checkpoint can still run every step of this file.
    if std::env::var_os("PARAMEND_CONSUMER_SYNTHETIC").is_none_or(|value| value == "0")
        && Path::new(PINNED_CHECKPOINT).exists()
    {
        return Ok((
            PathBuf::from(PINNED_CHECKPOINT),
            "pinned pretrained Mirage checkpoint",
        ));
    }
    let path = out.join("synthetic-encoder-plus-neck.safetensors");
    remove_if_present(&path)?;
    write_synthetic_checkpoint(&path)?;
    Ok((
        path,
        "synthetic: encoder + neck tensors generated in-process",
    ))
}

/// Write every encoder and neck tensor with small deterministic values.
///
/// This is the external consumer's own fixture: it needs no pretrained artifact and no checked-in
/// weights, and it proves that `parameter_shapes()` from both public modules is enough to build a
/// loadable checkpoint.
fn write_synthetic_checkpoint(path: &Path) -> Result<()> {
    let mut shapes: Vec<(String, Vec<usize>)> =
        paramend::encoder::parameter_shapes().into_iter().collect();
    for (name, shape) in paramend::neck::parameter_shapes() {
        shapes.push((name.to_owned(), shape));
    }
    shapes.sort();
    let mut stream = Stream::new(0x5eed_0000_0000_0001);
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(shapes.len());
    for (name, shape) in &shapes {
        let count = shape.iter().product::<usize>();
        // Small weights keep the untrained deep graph finite, exactly as the crate's own
        // synthetic-encoder test does.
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
