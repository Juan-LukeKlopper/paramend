//! Matched CPU head-step benchmark. All data and model I/O stays outside timing.
use crate::{
    config::Config,
    data::{Features, Metrics, atomic_json, file_hash, metrics},
    model::{Checkpoint, Head, batch},
};
use anyhow::{Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    nn::loss::CrossEntropyLossConfig,
    optim::{GradientsParams, Optimizer, SgdConfig},
};
use serde::Serialize;
use std::{fs, path::PathBuf, time::Instant};
type B = Autodiff<NdArray<f32>>;
/// Parameters of a matched head benchmark. Every path is an input or an output; nothing
/// is read from the environment.
pub struct Options {
    /// Feature manifest to train on.
    pub features: PathBuf,
    /// Starting checkpoint.
    pub initial: PathBuf,
    /// Destination for the benchmark result.
    pub output: PathBuf,
    /// Optimizer steps per repetition.
    pub steps: usize,
    /// Measured repetitions.
    pub repeats: usize,
    /// Repetitions excluded before timing starts.
    pub warmup: usize,
    /// Step size for the measured step.
    pub learning_rate: f64,
}
#[derive(Default, Serialize)]
struct Stages {
    forward_seconds: f64,
    loss_seconds: f64,
    backward_seconds: f64,
    optimizer_seconds: f64,
}
#[derive(Serialize)]
struct Trial {
    repeat: usize,
    total_seconds: f64,
    #[serde(flatten)]
    stages: Stages,
    train: Metrics,
    validation: Metrics,
}
fn step<O: Optimizer<Head<B>, B>>(
    model: Head<B>,
    optimizer: &mut O,
    input: &burn::tensor::Tensor<B, 2>,
    labels: &burn::tensor::Tensor<B, 1, burn::tensor::Int>,
    config: &Config,
    stages: &mut Stages,
) -> Head<B> {
    let tick = Instant::now();
    let logits = model.forward(input.clone(), config, true);
    stages.forward_seconds += tick.elapsed().as_secs_f64();
    let tick = Instant::now();
    let loss = CrossEntropyLossConfig::new()
        .init(&Default::default())
        .forward(logits, labels.clone());
    stages.loss_seconds += tick.elapsed().as_secs_f64();
    let tick = Instant::now();
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    stages.backward_seconds += tick.elapsed().as_secs_f64();
    let tick = Instant::now();
    let model = optimizer.step(config.learning_rate, model, grads);
    stages.optimizer_seconds += tick.elapsed().as_secs_f64();
    model
}
pub fn run(options: Options) -> Result<serde_json::Value> {
    ensure!(
        options.steps > 0
            && options.steps <= 10000
            && options.repeats > 0
            && options.repeats <= 20
            && options.warmup <= 1000,
        "invalid benchmark budget"
    );
    ensure!(
        options.learning_rate.is_finite()
            && options.learning_rate > 0.0
            && options.learning_rate <= 1.0,
        "invalid benchmark learning rate"
    );
    let data = Features::load(&options.features)?;
    let initial: Checkpoint = serde_json::from_slice(&fs::read(&options.initial)?)?;
    ensure!(
        initial.layers.len() == 1 && initial.dropout == 0.0,
        "benchmark requires a linear head with zero dropout"
    );
    let config = Config {
        schema_version: 1,
        features: options.features.to_string_lossy().into_owned(),
        output: "runs".into(),
        hidden: vec![],
        activation: initial.activation.clone(),
        dropout: 0.0,
        learning_rate: options.learning_rate,
        optimizer: "sgd".into(),
        weight_decay: 0.0,
        epochs: 1,
        batch_size: data.samples("train").len(),
        seed: 42,
        gradient_clip: 1e9,
    };
    config.validate()?;
    let device = Default::default();
    let training = data.samples("train");
    let validation = data.samples("validation");
    let (input, labels) = batch::<B>(&training, &device);
    let mut warm_model = Head::<B>::restore(&config, &data, &initial, &device)?;
    let initial_train = metrics(
        &warm_model.predict(&config, &training, &device)?,
        data.classes.len(),
    )?;
    let mut warm_optimizer = SgdConfig::new().init();
    let tick = Instant::now();
    for _ in 0..options.warmup {
        warm_model = step(
            warm_model,
            &mut warm_optimizer,
            &input,
            &labels,
            &config,
            &mut Stages::default(),
        );
    }
    let warmup_seconds = tick.elapsed().as_secs_f64();
    drop(warm_model);
    drop(warm_optimizer);
    let mut trials = Vec::new();
    let mut checkpoint_hash = None;
    for repeat in 0..options.repeats {
        let mut model = Head::<B>::restore(&config, &data, &initial, &device)?;
        let mut optimizer = SgdConfig::new().init();
        let mut stages = Stages::default();
        let tick = Instant::now();
        for _ in 0..options.steps {
            model = step(model, &mut optimizer, &input, &labels, &config, &mut stages);
        }
        let total_seconds = tick.elapsed().as_secs_f64();
        let train = metrics(
            &model.predict(&config, &training, &device)?,
            data.classes.len(),
        )?;
        let val = metrics(
            &model.predict(&config, &validation, &device)?,
            data.classes.len(),
        )?;
        let checkpoint = model.export(&config, &data)?;
        let bytes = serde_json::to_vec(&checkpoint)?;
        let digest = crate::data::hash(&bytes);
        if let Some(expected) = &checkpoint_hash {
            ensure!(
                expected == &digest,
                "benchmark repeats produced different weights"
            );
        }
        checkpoint_hash = Some(digest);
        if repeat + 1 == options.repeats {
            atomic_json(
                &options.output.with_extension("checkpoint.json"),
                &checkpoint,
            )?;
            let all = data.samples.iter().collect::<Vec<_>>();
            atomic_json(
                &options.output.with_extension("predictions.json"),
                &model.predict(&config, &all, &device)?,
            )?;
        }
        trials.push(Trial {
            repeat,
            total_seconds,
            stages,
            train,
            validation: val,
        });
    }
    let checkpoint_path = options.output.with_extension("checkpoint.json");
    let report = serde_json::json!({"schema_version":1,"backend":"Burn0.20.1 NdArray F32 CPU","feature_sha256":file_hash(&options.features)?,"initial_sha256":file_hash(&options.initial)?,"steps":options.steps,"repeats":options.repeats,"warmup_steps":options.warmup,"warmup_seconds":warmup_seconds,"learning_rate":options.learning_rate,"batch_size":training.len(),"optimizer":"SGD without momentum, clipping, or decay","dropout":0.0,"order":"manifest train rows; static fullbatch","thread_policy":"CPU quota2; NdArray default implementation, no explicit pool or BLAS","initial_train":initial_train,"trials":trials,"final_checkpoint_sha256":file_hash(&checkpoint_path)?,"timing_scope":"Resident CPU tensors; forward/loss/backward/optimizer only; stage timer overhead included; I/O, metrics, initialization excluded"});
    atomic_json(&options.output, &report)?;
    Ok(report)
}
