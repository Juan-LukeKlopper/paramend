use crate::{
    config::Config,
    data::{Features, Metrics, atomic_json, file_hash, hash, metrics},
    lifecycle::{complete, fail, guard_completion, open},
    model::{Checkpoint, Head, batch},
};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    grad_clipping::GradientClippingConfig,
    nn::loss::CrossEntropyLossConfig,
    optim::{
        AdamConfig, AdamWConfig, GradientsParams, Optimizer, SgdConfig, decay::WeightDecayConfig,
    },
    tensor::backend::Backend,
};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
type B = Autodiff<NdArray<f32>>;
#[derive(Debug, Serialize, Deserialize)]
pub struct Epoch {
    pub epoch: usize,
    pub steps: usize,
    pub train: Metrics,
    pub validation: Metrics,
    pub seconds: f64,
}
#[derive(Debug, Serialize, Deserialize)]
/// Summary of a completed feature-head run, written next to the run directory.
pub struct Summary {
    /// Identifier of the run, also its directory name.
    pub run_id: String,
    /// Hash of the feature file the run trained on.
    pub feature_sha256: String,
    /// Hash of the configuration, so a changed config is detectable.
    pub config_sha256: String,
    /// Metrics before the first update.
    pub initial_validation: Metrics,
    /// Metrics at the selected epoch.
    pub best_validation: Metrics,
    /// Epoch chosen by validation.
    pub selected_epoch: usize,
    /// Optimizer updates actually performed.
    pub completed_steps: usize,
    /// Number of trained parameters.
    pub parameter_count: usize,
    /// L1 distance between initial and final weights.
    pub weight_change_l1: f64,
    /// Largest absolute difference after save and reload. Zero means the save is exact.
    pub reload_max_error: f64,
    /// A recorded statistic for one tensor.
    pub total_seconds: f64,
    /// Wall time spent training, excluding setup and evaluation.
    pub training_seconds: f64,
    /// A recorded statistic for one tensor.
    pub checkpoint_sha256: String,
    /// A recorded statistic for one tensor.
    pub peak_rss_kib: Option<u64>,
    /// Backend the run used.
    pub backend: String,
    /// Whether this optimizer exposes the state needed for an exact resume.
    pub optimizer_resume_supported: bool,
}
fn database(root: &Path) -> Result<Connection> {
    open(&root.join("experiments.sqlite"))
}
pub fn train(c: Config) -> Result<PathBuf> {
    c.validate()?;
    let start = Instant::now();
    let d = Features::load(Path::new(&c.features))?;
    let feature_hash = file_hash(Path::new(&c.features))?;
    let config_hash = hash(&serde_json::to_vec(&c)?);
    let root = Path::new(&c.output);
    fs::create_dir_all(root)?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let id = format!("{now}-{}", &config_hash[..10]);
    let path = root.join(&id);
    fs::create_dir(&path)?;
    let db = database(root)?;
    db.execute(
        "INSERT INTO runs(id,status,config_hash,feature_hash,path) VALUES(?1,'CREATED',?2,?3,?4)",
        params![id, config_hash, feature_hash, path.to_string_lossy()],
    )?;
    atomic_json(&path.join("config.json"), &c)?;
    atomic_json(
        &path.join("environment.json"),
        &serde_json::json!({"schema_version":2,"source_fingerprint":crate::source::legacy(),"source_fingerprint_v2":crate::source::complete(),"source_fingerprint_v2_coverage":crate::source::covered(),"package_version":env!("CARGO_PKG_VERSION"),"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"start_unix_nanoseconds":now.to_string(),"model_sha256":d.model_sha256,"reference_sha256":d.reference_sha256,"source_manifest_sha256":d.source_manifest_sha256,"split_sha256":d.split_sha256,"feature_dim":d.feature_dim,"classes":d.classes,"training_scope":"new-head-only; frozen precomputed Mirage features","precision":"f32","seed":c.seed,"optimizer_resume_supported":false}),
    )?;
    db.execute("UPDATE runs SET status='RUNNING' WHERE id=?1", [&id])?;
    let result = (|| {
        let device = Default::default();
        B::seed(&device, c.seed);
        let m = Head::<B>::new(&c, &d, &device);
        let clip = Some(GradientClippingConfig::Norm(c.gradient_clip));
        let decay = Some(WeightDecayConfig::new(c.weight_decay));
        let report = match c.optimizer.as_str() {
            "adam" => fit(
                &c,
                &d,
                m,
                AdamConfig::new()
                    .with_weight_decay(decay)
                    .with_grad_clipping(clip)
                    .init(),
                RunContext {
                    path: &path,
                    id: &id,
                    feature_hash: &feature_hash,
                    config_hash: &config_hash,
                    start,
                },
            )?,
            "adamw" => fit(
                &c,
                &d,
                m,
                AdamWConfig::new()
                    .with_weight_decay(c.weight_decay)
                    .with_grad_clipping(clip)
                    .init(),
                RunContext {
                    path: &path,
                    id: &id,
                    feature_hash: &feature_hash,
                    config_hash: &config_hash,
                    start,
                },
            )?,
            "sgd" => fit(
                &c,
                &d,
                m,
                SgdConfig::new()
                    .with_weight_decay(decay)
                    .with_gradient_clipping(clip)
                    .init(),
                RunContext {
                    path: &path,
                    id: &id,
                    feature_hash: &feature_hash,
                    config_hash: &config_hash,
                    start,
                },
            )?,
            _ => anyhow::bail!("unsupported optimizer"),
        };
        atomic_json(&path.join("summary.json"), &report)?;
        // Contract: COMPLETED requires verified outputs. The guard marks the run
        // INVALID (never COMPLETED) when an expected artifact is missing.
        guard_completion(&db, &path, &id)?;
        complete(&db, &id, &report)?;
        Ok::<_, anyhow::Error>(())
    })();
    if let Err(e) = result {
        fail(&db, &id, &format!("{e:#}"))?;
        atomic_json(
            &path.join("failure.json"),
            &serde_json::json!({"error":format!("{e:#}")}),
        )?;
        return Err(e);
    }
    Ok(path)
}
struct RunContext<'a> {
    path: &'a Path,
    id: &'a str,
    feature_hash: &'a str,
    config_hash: &'a str,
    start: Instant,
}
fn fit<O: Optimizer<Head<B>, B>>(
    c: &Config,
    d: &Features,
    mut model: Head<B>,
    mut opt: O,
    context: RunContext<'_>,
) -> Result<Summary> {
    let RunContext {
        path,
        id,
        feature_hash,
        config_hash,
        start,
    } = context;
    use burn::record::{FullPrecisionSettings, Record};
    let device = Default::default();
    let training = d.samples("train");
    let validation = d.samples("validation");
    let initial = model.export(c, d)?;
    atomic_json(&path.join("initial_checkpoint.json"), &initial)?;
    let initial_validation = metrics(&model.predict(c, &validation, &device)?, d.classes.len())?;
    let mut best_loss = f64::INFINITY;
    let mut selected_epoch = 0;
    let mut steps = 0;
    let mut history = Vec::new();
    let mut best: Option<Checkpoint> = None;
    let mut best_predictions = None;
    let training_start = Instant::now();
    for epoch in 1..=c.epochs {
        let tick = Instant::now();
        let mut order = training.clone();
        let mut rng = ChaCha8Rng::seed_from_u64(c.seed.wrapping_add(epoch as u64));
        order.shuffle(&mut rng);
        for chunk in order.chunks(c.batch_size) {
            let (x, y) = batch::<B>(chunk, &device);
            let logits = model.forward(x, c, true);
            let loss = CrossEntropyLossConfig::new()
                .init(&device)
                .forward(logits, y);
            let scalar = loss.clone().into_scalar();
            ensure!(scalar.is_finite(), "nonfinite training loss");
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = opt.step(c.learning_rate, model, grads);
            steps += 1;
        }
        let train = metrics(&model.predict(c, &training, &device)?, d.classes.len())?;
        let val = metrics(&model.predict(c, &validation, &device)?, d.classes.len())?;
        if val.loss < best_loss {
            best_loss = val.loss;
            selected_epoch = epoch;
            best = Some(model.export(c, d)?);
            best_predictions = Some(model.predict(c, &validation, &device)?);
            atomic_json(
                &path.join("optimizer_selected.json"),
                &opt.to_record().into_item::<FullPrecisionSettings>(),
            )?;
        }
        tracing::info!(
            epoch,
            steps,
            train_loss = train.loss,
            validation_loss = val.loss,
            validation_f1 = val.macro_f1,
            "epoch complete"
        );
        history.push(Epoch {
            epoch,
            steps,
            train,
            validation: val,
            seconds: tick.elapsed().as_secs_f64(),
        });
        atomic_json(&path.join("history.json"), &history)?;
    }
    let training_seconds = training_start.elapsed().as_secs_f64();
    let selected = best.context("no completed epoch")?;
    atomic_json(&path.join("checkpoint.json"), &selected)?;
    atomic_json(&path.join("last_checkpoint.json"), &model.export(c, d)?)?;
    let expected = best_predictions.context("missing selected live predictions")?;
    let loaded: Checkpoint = serde_json::from_slice(&fs::read(path.join("checkpoint.json"))?)?;
    let restored = Head::<B>::restore(c, d, &loaded, &device)?;
    let actual = restored.predict(c, &validation, &device)?;
    let reload_max_error = expected
        .probabilities
        .iter()
        .flatten()
        .zip(actual.probabilities.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    ensure!(reload_max_error <= 1e-7, "checkpoint prediction mismatch");
    atomic_json(&path.join("validation_predictions.json"), &actual)?;
    let all: Vec<_> = d.samples.iter().collect();
    atomic_json(
        &path.join("predictions.json"),
        &restored.predict(c, &all, &device)?,
    )?;
    let best_validation = metrics(&actual, d.classes.len())?;
    let weight_change_l1 = initial
        .layers
        .iter()
        .flat_map(|l| l.weight.iter().flatten().chain(&l.bias))
        .zip(
            selected
                .layers
                .iter()
                .flat_map(|l| l.weight.iter().flatten().chain(&l.bias)),
        )
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .sum();
    ensure!(weight_change_l1 > 0.0, "parameters did not change");
    let parameter_count = selected
        .layers
        .iter()
        .map(|l| l.weight.iter().map(Vec::len).sum::<usize>() + l.bias.len())
        .sum();
    atomic_json(
        &path.join("progress.json"),
        &serde_json::json!({"selected_epoch":selected_epoch,"completed_steps":steps,"shuffle":"ChaCha8 seed+epoch","seed":c.seed,"scheduler":"none","resume_supported":false}),
    )?;
    let peak_rss_kib = fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines()
            .find(|l| l.starts_with("VmHWM:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|n| n.parse().ok())
    });
    Ok(Summary {
        run_id: id.into(),
        feature_sha256: feature_hash.into(),
        config_sha256: config_hash.into(),
        initial_validation,
        best_validation,
        selected_epoch,
        completed_steps: steps,
        parameter_count,
        weight_change_l1,
        reload_max_error,
        total_seconds: start.elapsed().as_secs_f64(),
        training_seconds,
        checkpoint_sha256: file_hash(&path.join("checkpoint.json"))?,
        peak_rss_kib,
        backend: "Burn0.20.1 Autodiff NdArray F32 CPU".into(),
        optimizer_resume_supported: false,
    })
}
pub fn evaluate(run: &Path) -> Result<Metrics> {
    let c: Config = serde_json::from_slice(&fs::read(run.join("config.json"))?)?;
    c.validate()?;
    let d = Features::load(Path::new(&c.features))?;
    let summary: Summary = serde_json::from_slice(&fs::read(run.join("summary.json"))?)?;
    ensure!(
        hash(&serde_json::to_vec(&c)?) == summary.config_sha256,
        "configuration changed"
    );
    ensure!(
        file_hash(Path::new(&c.features))? == summary.feature_sha256,
        "features changed"
    );
    ensure!(
        file_hash(&run.join("checkpoint.json"))? == summary.checkpoint_sha256,
        "checkpoint changed"
    );
    let cp: Checkpoint = serde_json::from_slice(&fs::read(run.join("checkpoint.json"))?)?;
    let device = Default::default();
    let head = Head::<B>::restore(&c, &d, &cp, &device)?;
    metrics(
        &head.predict(&c, &d.samples("validation"), &device)?,
        d.classes.len(),
    )
}
