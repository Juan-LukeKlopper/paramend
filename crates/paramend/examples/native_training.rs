//! Controlled shape fine-tuning through the complete native Mirage encoder.
//!
//! Generalised over the dataset's class count and made disk-safe: one checkpoint is
//! retained per arm (the validation-loss-selected epoch) and only files written by the
//! same run are ever removed. The frozen arm writes no checkpoint at all because its
//! encoder state is bit-identical to the pinned original, which is asserted.
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    nn::loss::CrossEntropyLossConfig,
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use paramend::encoder::{Encoder, TrainableGroups};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
type B = Autodiff<NdArray<f32>>;

/// Encoder feature width. The example pools the encoder output over tokens, so the
/// readout is `[512, classes]`. Asserted against the actual feature length at runtime.
const FEATURE_CHANNELS: usize = 512;
const PINNED_CHECKPOINT_SHA256: &str =
    "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd";

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn file_hash(path: &Path) -> Result<String> {
    Ok(hash(&fs::read(path)?))
}

fn memory_kib(field: &str) -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix(field)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

fn atomic_json(path: &Path, value: &serde_json::Value) -> Result<()> {
    let temporary = path.with_extension("pending");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(temporary, path)?;
    Ok(())
}

fn parse_arg<T>(args: &[String], index: usize) -> Result<Option<T>>
where
    T: std::str::FromStr,
{
    args.get(index)
        .map(|raw| {
            raw.parse::<T>()
                .map_err(|_| anyhow::anyhow!("invalid positional argument {index}: {raw}"))
        })
        .transpose()
}

#[derive(Deserialize)]
struct Sample {
    id: String,
    split: String,
    label: usize,
    group: String,
    image_sha256: String,
    image_nchw: Vec<f32>,
}

#[derive(Deserialize)]
struct Dataset {
    classes: Vec<String>,
    image_shape: [usize; 4],
    samples: Vec<Sample>,
    rights: serde_json::Value,
    #[serde(default)]
    protocol: serde_json::Value,
}

fn values<const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(t.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}

fn image(s: &Sample, shape: [usize; 4]) -> Tensor<B, 4> {
    Tensor::from_data(
        TensorData::new(s.image_nchw.clone(), shape),
        &Default::default(),
    )
}

fn feature(e: &Encoder<B>, s: &Sample, shape: [usize; 4]) -> Result<Tensor<B, 2>> {
    let pooled = e
        .forward(image(s, shape), shape[2], shape[3])?
        .mean_dim(1)
        .reshape([1, FEATURE_CHANNELS]);
    ensure!(
        pooled.dims()[1] == FEATURE_CHANNELS,
        "encoder feature width changed"
    );
    Ok(pooled)
}

fn target(y: usize) -> Tensor<B, 1, Int> {
    Tensor::from_data(TensorData::new(vec![y as i64], [1]), &Default::default())
}

fn metrics(logits: &[Vec<f32>], labels: &[usize], classes: usize) -> Result<serde_json::Value> {
    ensure!(!labels.is_empty(), "no samples to score");
    ensure!(logits.len() == labels.len(), "logit/label length mismatch");
    ensure!(classes >= 2, "need at least two classes");
    let mut loss = 0.;
    let mut correct = 0;
    let mut confusion = vec![vec![0usize; classes]; classes];
    for (v, &y) in logits.iter().zip(labels) {
        ensure!(
            v.len() == classes && y < classes,
            "logit/label class mismatch"
        );
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z = v.iter().map(|x| f64::from(*x - m).exp()).sum::<f64>();
        loss += z.ln() + f64::from(m - v[y]);
        let p = (0..classes)
            .max_by(|&a, &b| v[a].total_cmp(&v[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
        correct += usize::from(p == y);
        confusion[y][p] += 1;
    }
    let mut per_class = Vec::new();
    for (index, row) in confusion.iter().enumerate() {
        let support = row.iter().sum::<usize>();
        let hits = row[index];
        let recall = if support == 0 {
            serde_json::Value::Null
        } else {
            json!(hits as f64 / support as f64)
        };
        per_class.push(json!({
            "class_index": index,
            "support": support,
            "correct": hits,
            "recall": recall,
        }));
    }
    Ok(json!({
        "loss": loss / labels.len() as f64,
        "accuracy": correct as f64 / labels.len() as f64,
        "confusion": confusion,
        "per_class": per_class,
        "samples": labels.len(),
        "classes": classes,
    }))
}

fn evaluate(
    e: &Encoder<B>,
    w: &Tensor<B, 2>,
    b: &Tensor<B, 2>,
    samples: &[&Sample],
    shape: [usize; 4],
    classes: usize,
) -> Result<(serde_json::Value, Vec<Vec<f32>>)> {
    let mut logits = Vec::new();
    for s in samples {
        logits.push(values(feature(e, s, shape)?.matmul(w.clone()) + b.clone())?);
    }
    Ok((
        metrics(
            &logits,
            &samples.iter().map(|s| s.label).collect::<Vec<_>>(),
            classes,
        )?,
        logits,
    ))
}

fn max_delta(after: &[f32], before: &[f32]) -> f64 {
    after
        .iter()
        .zip(before)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0f64, f64::max)
}

fn snapshot(e: &Encoder<B>) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in &e.weights {
        map.insert(name.clone(), values(tensor.clone())?);
    }
    Ok(map)
}

struct Changes {
    trainable: BTreeMap<String, f64>,
    frozen_worst: f64,
    trainable_worst: f64,
}

impl Changes {
    fn changed(&self) -> usize {
        self.trainable.values().filter(|d| **d > 0.).count()
    }
    fn unchanged_names(&self) -> Vec<&String> {
        self.trainable
            .iter()
            .filter(|(_, d)| **d == 0.)
            .map(|(n, _)| n)
            .collect()
    }
}

/// Per-tensor max absolute change since the pristine encoder, split into the tensors the
/// arm is allowed to train and every other (must-stay-frozen) tensor.
fn change_map(
    weights: &BTreeMap<String, Tensor<B, 1>>,
    groups: &TrainableGroups,
    before: &BTreeMap<String, Vec<f32>>,
) -> Result<Changes> {
    let mut trainable = BTreeMap::new();
    let mut frozen_worst = 0f64;
    let mut trainable_worst = 0f64;
    for (name, tensor) in weights {
        let base = before
            .get(name)
            .with_context(|| format!("missing pristine baseline for {name}"))?;
        let delta = max_delta(&values(tensor.clone())?, base);
        if groups.matches(name) {
            trainable_worst = trainable_worst.max(delta);
            trainable.insert(name.clone(), delta);
        } else {
            frozen_worst = frozen_worst.max(delta);
        }
    }
    Ok(Changes {
        trainable,
        frozen_worst,
        trainable_worst,
    })
}

fn head(
    w0: &[f32],
    b0: &[f32],
    classes: usize,
    device: &<B as Backend>::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    (
        Tensor::from_data(
            TensorData::new(w0.to_vec(), [FEATURE_CHANNELS, classes]),
            device,
        )
        .require_grad(),
        Tensor::from_data(TensorData::new(b0.to_vec(), [1, classes]), device).require_grad(),
    )
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(
        args.len() >= 4,
        "usage: native_training CHECKPOINT DATASET OUTPUT [EPOCHS] [MODE|all] \
         [TRAIN_PER_CLASS] [VALIDATION_PER_CLASS] [SEED] [WARMUP_STEPS] [PERSIST] [BACKBONE_LR]\n\
         PERSIST is `checkpoint` (default) or `none`; `none` also skips reload verification \
         and is intended only for development-set difficulty calibration.\n\
         When TRAIN_PER_CLASS or VALIDATION_PER_CLASS is omitted every balanced sample of \
         that split is used."
    );
    ensure!(
        args.get(5)
            .is_none_or(|m| matches!(m.as_str(), "all" | "frozen" | "last" | "more" | "full")),
        "unknown training mode"
    );
    let checkpoint = Path::new(&args[1]);
    let checkpoint_sha256 = file_hash(checkpoint)?;
    ensure!(
        checkpoint_sha256 == PINNED_CHECKPOINT_SHA256,
        "original checkpoint hash mismatch"
    );
    let dataset_path = Path::new(&args[2]);
    let out = PathBuf::from(&args[3]);
    ensure!(!out.exists(), "refuse overwrite run");
    fs::create_dir_all(&out)?;
    let epochs = parse_arg::<usize>(&args, 4)?.unwrap_or(5);
    ensure!((1..=30).contains(&epochs), "invalid budget");
    let requested_train = parse_arg::<usize>(&args, 6)?;
    let requested_val = parse_arg::<usize>(&args, 7)?;
    let seed = parse_arg::<u64>(&args, 8)?.unwrap_or(42);
    let warmup_steps = parse_arg::<usize>(&args, 9)?.unwrap_or(250);
    ensure!((1..=4000).contains(&warmup_steps), "invalid warmup budget");
    let persist = args.get(10).map(String::as_str).unwrap_or("checkpoint");
    ensure!(
        matches!(persist, "checkpoint" | "none"),
        "PERSIST must be checkpoint or none"
    );
    let backbone_lr = parse_arg::<f64>(&args, 11)?.unwrap_or(1e-3);
    ensure!(
        backbone_lr.is_finite() && backbone_lr > 0. && backbone_lr <= 1.,
        "invalid backbone learning rate"
    );
    for budget in [requested_train, requested_val].into_iter().flatten() {
        ensure!((1..=200).contains(&budget), "invalid sample budget");
    }

    let dataset: Dataset = serde_json::from_slice(&fs::read(dataset_path)?)?;
    let [batch, channels, height, width] = dataset.image_shape;
    ensure!(
        batch == 1 && channels == 3 && height == width && height >= 32 && height.is_multiple_of(32),
        "need batch1 RGB square canvas multiple32"
    );
    let class_names = dataset.classes.clone();
    let classes = class_names.len();
    ensure!(
        (2..=32).contains(&classes),
        "dataset must declare between 2 and 32 classes"
    );
    ensure!(
        class_names.iter().all(|c| !c.trim().is_empty()),
        "class names must be non-empty"
    );
    let unique_names = class_names.iter().collect::<HashSet<_>>();
    ensure!(unique_names.len() == classes, "duplicate class names");
    ensure!(
        dataset.rights["training_eligible"] == true
            && dataset.rights["evaluation_eligible"] == true,
        "rights invalid: dataset must be training and evaluation eligible"
    );
    ensure!(
        dataset.rights["license"].is_string(),
        "rights invalid: license must be declared"
    );
    let mut ids = HashSet::new();
    let mut images = HashSet::new();
    let mut groups = BTreeMap::new();
    for s in &dataset.samples {
        ensure!(
            matches!(s.split.as_str(), "train" | "validation"),
            "loader accepts train/validation only"
        );
        ensure!(
            s.label < classes && ids.insert(&s.id) && images.insert(&s.image_sha256),
            "invalid/duplicate sample"
        );
        ensure!(
            s.image_nchw.len() == dataset.image_shape.iter().product::<usize>()
                && s.image_nchw.iter().all(|v| v.is_finite()),
            "invalid image"
        );
        if let Some(p) = groups.insert(&s.group, &s.split) {
            ensure!(p == &s.split, "group crosses split");
        }
    }
    let head_parameters = FEATURE_CHANNELS * classes + classes;
    // Balanced bounded subset. Original identities and partitions remain fixed; when no
    // explicit per-class budget is given every balanced sample of the split is used.
    let balanced_available = |split: &str| {
        (0..classes)
            .map(|label| {
                dataset
                    .samples
                    .iter()
                    .filter(|s| s.split == split && s.label == label)
                    .count()
            })
            .min()
            .unwrap_or(0)
    };
    let train_per_class = requested_train.unwrap_or_else(|| balanced_available("train"));
    let val_per_class = requested_val.unwrap_or_else(|| balanced_available("validation"));
    ensure!(
        train_per_class > 0 && val_per_class > 0,
        "empty train or validation split"
    );
    let take = |split: &str, per_class: usize, label: usize| {
        dataset
            .samples
            .iter()
            .filter(|s| s.split == split && s.label == label)
            .take(per_class)
            .collect::<Vec<_>>()
    };
    let mut train = Vec::new();
    let mut val = Vec::new();
    for label in 0..classes {
        train.extend(take("train", train_per_class, label));
        val.extend(take("validation", val_per_class, label));
    }
    ensure!(
        train.len() == classes * train_per_class && val.len() == classes * val_per_class,
        "missing requested sample counts"
    );
    for label in 0..classes {
        ensure!(
            train.iter().filter(|s| s.label == label).count() == train_per_class
                && val.iter().filter(|s| s.label == label).count() == val_per_class,
            "subset class counts must match requested counts"
        );
    }
    let shape = dataset.image_shape;
    let device = Default::default();
    B::seed(&device, seed);
    let ce = CrossEntropyLossConfig::new().init(&device);
    let started = Instant::now();
    let base =
        Encoder::<B>::from_checkpoint(checkpoint, &device, TrainableGroups { prefixes: vec![] })?;
    let mut cached = Vec::new();
    for s in &train {
        cached.push(feature(&base, s, shape)?.detach());
    }
    let x = Tensor::cat(cached, 0);
    let y = Tensor::<B, 1, Int>::from_data(
        TensorData::new(
            train.iter().map(|s| s.label as i64).collect::<Vec<_>>(),
            [train.len()],
        ),
        &device,
    );
    let mut w = Tensor::<B, 2>::zeros([FEATURE_CHANNELS, classes], &device).require_grad();
    let mut b = Tensor::<B, 2>::zeros([1, classes], &device).require_grad();
    // Same optimized head initialization for all arms. Native encoder stays frozen here.
    let mut warmup_losses = Vec::new();
    for _ in 0..warmup_steps {
        let loss = ce.forward(x.clone().matmul(w.clone()) + b.clone(), y.clone());
        warmup_losses.push(f64::from(loss.clone().into_scalar()));
        let g = loss.backward();
        let gw = w.grad(&g).context("warmup weight gradient")?;
        let gb = b.grad(&g).context("warmup bias gradient")?;
        w = (w - Tensor::<B, 2>::from_inner(gw) * 0.03)
            .detach()
            .require_grad();
        b = (b - Tensor::<B, 2>::from_inner(gb) * 0.03)
            .detach()
            .require_grad();
    }
    let w0 = values(w)?;
    let b0 = values(b)?;
    let (w_tensor, b_tensor) = head(&w0, &b0, classes, &device);
    let initial_validation = evaluate(&base, &w_tensor, &b_tensor, &val, shape, classes)?.0;
    drop(base);
    drop(w_tensor);
    drop(b_tensor);
    let driver_sha256 = hash(include_bytes!("native_training.rs"));
    let driver_binary_sha256 = fs::read_link("/proc/self/exe")
        .ok()
        .and_then(|path| fs::read(path).ok())
        .map(|bytes| hash(&bytes));
    let class_mapping = (0..classes)
        .map(|index| (index.to_string(), class_names[index].clone()))
        .collect::<BTreeMap<_, _>>();
    let protocol = json!({
        "classes": class_names,
        "class_count": classes,
        "class_mapping": class_mapping,
        "dataset_path": dataset_path.display().to_string(),
        "dataset_sha256": file_hash(dataset_path)?,
        "dataset_generator": dataset.protocol.get("generator").cloned().unwrap_or(serde_json::Value::Null),
        "dataset_generator_sha256": dataset.protocol.get("generator_sha256").cloned().unwrap_or(serde_json::Value::Null),
        "dataset_protocol": dataset.protocol,
        "dataset_rights": dataset.rights,
        "checkpoint_sha256": checkpoint_sha256,
        "encoder_source_sha256": hash(include_bytes!("../src/encoder.rs")),
        "driver_sha256": driver_sha256,
        "driver_binary_sha256": driver_binary_sha256,
        "initial_head_sha256": hash(&serde_json::to_vec(&json!({"weight":w0,"bias":b0}))?),
        "initial_head_parameters": head_parameters,
        "train_ids": train.iter().map(|s|&s.id).collect::<Vec<_>>(),
        "validation_ids": val.iter().map(|s|&s.id).collect::<Vec<_>>(),
        "train_counts": {"total": train.len(), "per_class": train_per_class},
        "validation_counts": {"total": val.len(), "per_class": val_per_class},
        "epochs": epochs,
        "updates_per_epoch": train.len(),
        "updates_per_arm": epochs * train.len(),
        "seed": seed,
        "warmup_full_batch_steps": warmup_steps,
        "warmup_lr": 0.03,
        "head_lr": 0.003,
        "backbone_lr": backbone_lr,
        "backbone_gradient_normalisation": "per-step global trainable-gradient L2 norm clipped to 1 before the step",
        "head_gradient_normalisation": "per-step head gradient L2 norm clipped to 1",
        "selection_metric": "validation_loss",
        "selection_rule": "lowest validation cross-entropy over the epoch checkpoints; declared before the run",
        "persistence": persist,
        "retained_checkpoints_per_arm": if persist == "none" { 0 } else { 1 },
        "warmup_losses": warmup_losses,
        "warmup_validation": initial_validation,
        "canvas": shape,
        "limitation": "Controlled synthetic resized-canvas diagnostic; no real-world quality claim; validation-loss checkpoint selection is not untouched evaluation",
    });
    atomic_json(&out.join("protocol.json"), &protocol)?;
    let modes = [
        ("frozen", vec![]),
        ("last", vec!["top_11/".into()]),
        (
            "more",
            vec!["top_10/".into(), "top_11/".into(), "body_15/".into()],
        ),
        ("full", vec![String::new()]),
    ];
    let mut reports = Vec::new();
    for (mode, prefixes) in modes {
        if args.get(5).is_some_and(|m| m != mode && m != "all") {
            continue;
        }
        let tick = Instant::now();
        let mut e = Encoder::<B>::from_checkpoint(
            checkpoint,
            &device,
            TrainableGroups {
                prefixes: prefixes.clone(),
            },
        )?;
        let trainable_tensor_count = e.weights.keys().filter(|n| e.groups.matches(n)).count();
        if mode == "frozen" {
            ensure!(
                trainable_tensor_count == 0,
                "frozen arm has trainable tensors"
            );
        } else {
            ensure!(
                trainable_tensor_count > 0,
                "unfrozen arm has no trainable tensors"
            );
        }
        let (mut w, mut b) = head(&w0, &b0, classes, &device);
        let before = snapshot(&e)?;
        let frozen_encoder_parameters = before
            .iter()
            .filter(|(name, _)| !e.groups.matches(name))
            .map(|(_, v)| v.len())
            .sum::<usize>();
        let mut history = Vec::new();
        let mut gradient_probes = Vec::new();
        let mut best = f64::INFINITY;
        let mut selected = 0usize;
        let mut selected_predictions: Vec<Vec<f32>> = Vec::new();
        let mut selected_files: Vec<PathBuf> = Vec::new();
        let mut deleted_superseded: Vec<PathBuf> = Vec::new();
        let mut selected_checkpoint: Option<PathBuf> = None;
        let mut min_backbone_norm = f64::INFINITY;
        let mut min_backbone_update_norm = f64::INFINITY;
        let mut gradient_updates = 0usize;
        for epoch in 1..=epochs {
            let mut losses = Vec::new();
            let mut order = train.clone();
            order.shuffle(&mut ChaCha8Rng::seed_from_u64(
                seed.wrapping_add(epoch as u64),
            ));
            for s in &order {
                let f = feature(&e, s, shape)?;
                let loss = ce.forward(f.matmul(w.clone()) + b.clone(), target(s.label));
                losses.push(f64::from(loss.clone().into_scalar()));
                let g = loss.backward();
                let gw = w.grad(&g).context("head weight gradient missing")?;
                let gb = b.grad(&g).context("head bias gradient missing")?;
                let hn = f64::from(
                    (gw.clone().powf_scalar(2.).sum() + gb.clone().powf_scalar(2.).sum())
                        .sqrt()
                        .into_scalar(),
                );
                ensure!(hn.is_finite(), "nonfinite head gradient");
                let clip = 1. / hn.max(1.);
                w = (w - Tensor::<B, 2>::from_inner(gw) * (0.003 * clip))
                    .detach()
                    .require_grad();
                b = (b - Tensor::<B, 2>::from_inner(gb) * (0.003 * clip))
                    .detach()
                    .require_grad();
                let mut bn = 0.;
                let mut present = 0usize;
                for (name, t) in &e.weights {
                    if e.groups.matches(name) {
                        let grad = t
                            .grad(&g)
                            .with_context(|| format!("missing gradient {name}"))?;
                        present += 1;
                        bn += f64::from(grad.powf_scalar(2.).sum().into_scalar());
                    }
                }
                ensure!(
                    bn.is_finite(),
                    "nonfinite backbone gradient norm in mode {mode}"
                );
                ensure!(
                    present == trainable_tensor_count,
                    "gradient tensor count {present} != trainable tensor count {trainable_tensor_count}"
                );
                let norms = e.step_sgd(&g, backbone_lr / bn.sqrt().max(1.))?;
                ensure!(
                    norms.len() == trainable_tensor_count,
                    "updated tensor count {} != trainable tensor count {trainable_tensor_count}",
                    norms.len()
                );
                let update_norm = norms.values().map(|v| v * v).sum::<f64>().sqrt();
                if mode != "frozen" {
                    ensure!(bn.sqrt() > 0., "zero backbone gradient norm");
                    ensure!(update_norm > 0., "zero backbone update norm");
                    min_backbone_norm = min_backbone_norm.min(bn.sqrt());
                    min_backbone_update_norm = min_backbone_update_norm.min(update_norm);
                    gradient_updates += 1;
                }
                gradient_probes.push(json!({
                    "epoch": epoch,
                    "id": s.id,
                    "head_norm": hn,
                    "backbone_norm": bn.sqrt(),
                    "backbone_gradient_tensors": present,
                    "backbone_update_norm": update_norm,
                    "rss_kib": memory_kib("VmRSS:"),
                }));
            }
            let (validation, predictions) = evaluate(&e, &w, &b, &val, shape, classes)?;
            let epoch_changes = change_map(&e.weights, &e.groups, &before)?;
            ensure!(
                epoch_changes.frozen_worst == 0.,
                "non-trainable parameter changed during training"
            );
            let entry = json!({
                "epoch": epoch,
                "online_train_loss": losses.iter().sum::<f64>() / losses.len() as f64,
                "validation": validation,
                "pretrained_max_delta_since_init": epoch_changes.trainable_worst,
                "pretrained_tensors_changed_since_init": epoch_changes.changed(),
                "frozen_max_delta_since_init": epoch_changes.frozen_worst,
            });
            let vl = validation["loss"].as_f64().context("loss")?;
            if vl < best {
                best = vl;
                selected = epoch;
                selected_predictions = predictions;
                let mut fresh = Vec::new();
                if mode == "frozen" {
                    // The frozen encoder is bit-identical to the pinned original, so the
                    // original file is the selected checkpoint; no 216 MB duplicate.
                    selected_checkpoint = Some(checkpoint.to_path_buf());
                    let head_path = out.join(format!("{mode}-epoch{epoch}-head.json"));
                    atomic_json(
                        &head_path,
                        &json!({"weight":values(w.clone())?,"bias":values(b.clone())?,"checkpoint":checkpoint}),
                    )?;
                    fresh.push(head_path);
                } else if persist == "checkpoint" {
                    let path = out.join(format!("{mode}-epoch{epoch}.safetensors"));
                    e.save_checkpoint(checkpoint, &path)?;
                    let head_path = out.join(format!("{mode}-epoch{epoch}-head.json"));
                    atomic_json(
                        &head_path,
                        &json!({"weight":values(w.clone())?,"bias":values(b.clone())?,"checkpoint":path}),
                    )?;
                    selected_checkpoint = Some(path.clone());
                    fresh.push(path);
                    fresh.push(head_path);
                }
                // Remove only what this run wrote for this arm, and only now that its
                // replacement exists.
                for stale in std::mem::take(&mut selected_files) {
                    ensure!(
                        stale.parent() == Some(out.as_path()),
                        "refuse to delete outside the run directory"
                    );
                    ensure!(
                        stale
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with(&format!("{mode}-epoch"))),
                        "refuse to delete a file this arm did not write"
                    );
                    fs::remove_file(&stale)?;
                    deleted_superseded.push(stale);
                }
                selected_files = fresh;
            }
            history.push(entry);
            atomic_json(
                &out.join(format!("{mode}-progress.json")),
                &json!({"history":history,"gradient_probes":gradient_probes}),
            )?;
        }
        if mode != "frozen" {
            ensure!(
                gradient_updates == epochs * train.len(),
                "backbone received gradients on {gradient_updates} of {} updates",
                epochs * train.len()
            );
        }
        let changes = change_map(&e.weights, &e.groups, &before)?;
        ensure!(changes.frozen_worst == 0., "frozen parameter changed");
        if mode != "frozen" {
            ensure!(
                changes.trainable_worst > 0. && changes.changed() > 0,
                "pretrained parameters unchanged"
            );
            let first_epoch = history
                .first()
                .and_then(|h| h["pretrained_max_delta_since_init"].as_f64())
                .context("missing first-epoch change")?;
            ensure!(
                first_epoch > 0.,
                "pretrained parameters did not change during the first epoch"
            );
            ensure!(
                changes.changed() * 2 >= trainable_tensor_count,
                "only {} of {trainable_tensor_count} trainable tensors changed",
                changes.changed()
            );
        }
        ensure!(selected >= 1, "no checkpoint selected");
        let selected_validation = history
            .get(selected - 1)
            .and_then(|h| h.get("validation"))
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let mut reload_max_error: Option<f64> = None;
        let mut reload_verified = false;
        let mut selected_train = serde_json::Value::Null;
        let mut selected_changes: BTreeMap<String, f64> = BTreeMap::new();
        let selected_checkpoint =
            selected_checkpoint.context("selected checkpoint not recorded")?;
        let selected_head_path = out.join(format!("{mode}-epoch{selected}-head.json"));
        if persist == "checkpoint" {
            let selected_head: serde_json::Value =
                serde_json::from_slice(&fs::read(&selected_head_path)?)?;
            let ww: Vec<f32> = serde_json::from_value(selected_head["weight"].clone())?;
            let bb: Vec<f32> = serde_json::from_value(selected_head["bias"].clone())?;
            ensure!(
                ww.len() == FEATURE_CHANNELS * classes && bb.len() == classes,
                "selected head shape mismatch"
            );
            let reload = Encoder::<B>::from_checkpoint(
                &selected_checkpoint,
                &device,
                TrainableGroups { prefixes: vec![] },
            )?;
            let (w_reload, b_reload) = head(&ww, &bb, classes, &device);
            let (_, predictions) = evaluate(&reload, &w_reload, &b_reload, &val, shape, classes)?;
            let error = predictions
                .iter()
                .flatten()
                .zip(selected_predictions.iter().flatten())
                .map(|(a, b)| f64::from((a - b).abs()))
                .fold(0f64, f64::max);
            ensure!(error == 0., "checkpoint prediction reload mismatch");
            reload_max_error = Some(error);
            reload_verified = true;
            selected_train = evaluate(&reload, &w_reload, &b_reload, &train, shape, classes)?.0;
            let reload_changes = change_map(&reload.weights, &e.groups, &before)?;
            ensure!(
                reload_changes.frozen_worst == 0.,
                "reloaded frozen parameter changed"
            );
            selected_changes = reload_changes.trainable;
        }
        let final_train = evaluate(&e, &w, &b, &train, shape, classes)?.0;
        let retained = if mode == "frozen" || persist == "none" {
            0
        } else {
            1
        };
        let report = json!({
            "mode": mode,
            "mode_prefixes": prefixes,
            "trainable_tensor_count": trainable_tensor_count,
            "trainable_encoder_parameters": e.trainable_parameters(),
            "frozen_encoder_parameters": frozen_encoder_parameters,
            "head_parameters": head_parameters,
            "trainable_parameters": e.trainable_parameters() + head_parameters,
            "history": history,
            "selected_epoch": selected,
            "selected_validation": selected_validation,
            "selected_train": selected_train,
            "final_train": final_train,
            "gradient_probes": gradient_probes,
            "gradient_probe_summary": {
                "updates": gradient_probes.len(),
                "backbone_updates_with_gradients": gradient_updates,
                "min_backbone_norm": if mode == "frozen" { 0. } else { min_backbone_norm },
                "min_backbone_update_norm": if mode == "frozen" { 0. } else { min_backbone_update_norm },
                "gradient_tensors_per_update": trainable_tensor_count,
                "head_norm_min": gradient_probes.iter().filter_map(|p| p["head_norm"].as_f64()).fold(f64::INFINITY, f64::min),
            },
            "last_pretrained_changes": changes.trainable,
            "unchanged_pretrained_tensors": changes.unchanged_names(),
            "selected_pretrained_changes": selected_changes,
            "pretrained_tensors_changed": changes.changed(),
            "pretrained_max_delta": changes.trainable_worst,
            "frozen_max_change": changes.frozen_worst,
            "reload_max_error": reload_max_error,
            "reload_verified": reload_verified,
            "selected_validation_logits": selected_predictions,
            "selected_checkpoint": selected_checkpoint.display().to_string(),
            "selected_checkpoint_sha256": file_hash(&selected_checkpoint)?,
            "selected_checkpoint_is_pinned_original": selected_checkpoint.as_path() == checkpoint,
            "selected_head_path": selected_head_path.display().to_string(),
            "deleted_superseded_artifacts": deleted_superseded.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "retained_new_checkpoints": retained,
            "seconds": tick.elapsed().as_secs_f64(),
            "peak_rss_kib_so_far": memory_kib("VmHWM:"),
        });
        atomic_json(&out.join(format!("{mode}-result.json")), &report)?;
        reports.push(report);
    }
    let all_reload_zero = reports
        .iter()
        .all(|r| match r["reload_max_error"].as_f64() {
            Some(error) => error == 0.,
            None => persist == "none",
        });
    let frozen_unchanged = reports.iter().all(|r| r["frozen_max_change"] == 0.);
    let unfrozen_changed = reports.iter().all(|r| {
        r["mode"] == "frozen" || r["pretrained_max_delta"].as_f64().is_some_and(|v| v > 0.)
    });
    let every_update_had_gradients = reports.iter().all(|r| {
        let probes = r["gradient_probes"].as_array().map_or(0, |p| p.len());
        let expected = epochs * train.len();
        let with_gradients = r["gradient_probe_summary"]["backbone_updates_with_gradients"]
            .as_u64()
            .unwrap_or(0);
        if r["mode"] == "frozen" {
            probes == expected && with_gradients == 0
        } else {
            probes == expected && with_gradients as usize == expected
        }
    });
    ensure!(all_reload_zero, "a checkpoint failed reload verification");
    ensure!(frozen_unchanged, "a frozen tensor changed");
    ensure!(
        unfrozen_changed,
        "an unfrozen arm left the encoder untouched"
    );
    ensure!(
        every_update_had_gradients,
        "gradients were not present at every update"
    );
    let tensor_counts = reports
        .iter()
        .map(|r| json!({"mode": r["mode"], "gradient_tensors": r["trainable_tensor_count"], "trainable_parameters": r["trainable_parameters"]}))
        .collect::<Vec<_>>();
    atomic_json(
        &out.join("result.json"),
        &json!({
            "arms": reports,
            "seconds": started.elapsed().as_secs_f64(),
            "peak_rss_kib": memory_kib("VmHWM:"),
            "task": "original synthetic shape recognition with crossed nuisances",
            "class_count": classes,
            "classes": class_names,
            "dataset_sha256": protocol["dataset_sha256"],
            "dataset_generator_sha256": protocol["dataset_generator_sha256"],
            "checkpoint_sha256": checkpoint_sha256,
            "driver_sha256": protocol["driver_sha256"],
            "driver_binary_sha256": protocol["driver_binary_sha256"],
            "selection_metric": "validation_loss",
            "persistence": persist,
            "verification": {
                "reload_max_error_zero": all_reload_zero,
                "frozen_max_change_zero": frozen_unchanged,
                "pretrained_weights_changed": unfrozen_changed,
                "gradients_present_every_update": every_update_had_gradients,
                "updates_per_arm": epochs * train.len(),
                "trainable_parameters_by_arm": tensor_counts,
            },
            // Derived, not asserted: every term is a measured quantity above, so this flag
            // cannot read true for a run whose checks failed. (An unconditional `true` here
            "passed": all_reload_zero
                && frozen_unchanged
                && unfrozen_changed
                && every_update_had_gradients,
        }),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_is_stable_for_large_logits_and_resolves_ties_to_first_class() -> Result<()> {
        let m = metrics(
            &[vec![10000., -10000., -10000.], vec![0., 0., 0.]],
            &[0, 1],
            3,
        )?;
        assert_eq!(m["accuracy"], json!(0.5));
        assert_eq!(m["confusion"], json!([[1, 0, 0], [1, 0, 0], [0, 0, 0]]));
        assert_eq!(m["samples"], json!(2));
        let expected = 3f64.ln() / 2.;
        assert!((m["loss"].as_f64().unwrap_or(f64::NAN) - expected).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn five_class_confusion_and_recall_follow_the_declared_class_count() -> Result<()> {
        let logits = vec![
            vec![5., 0., 0., 0., 0.],
            vec![0., 5., 0., 0., 0.],
            vec![0., 0., 0., 0., 5.],
        ];
        let m = metrics(&logits, &[0, 1, 4], 5)?;
        assert_eq!(m["confusion"][0], json!([1, 0, 0, 0, 0]));
        // Row 4 is the label, column 4 the prediction: argmax of [0,0,0,0,5] is 4, so the
        // hit is on the diagonal and accuracy is 3/3. Earlier revisions of this test
        // asserted an off-diagonal hit AND 2/3 here, which contradicts per_class[4]
        // recall == 1.0 below; the gate never compiled examples/, so it went unnoticed
        assert_eq!(m["confusion"][4], json!([0, 0, 0, 0, 1]));
        assert_eq!(m["accuracy"], json!(1.0));
        assert_eq!(m["per_class"][2]["support"], json!(0));
        assert_eq!(m["per_class"][2]["recall"], serde_json::Value::Null);
        assert_eq!(m["per_class"][4]["recall"], json!(1.0));
        // A genuine misclassification must land off the diagonal in [label][prediction].
        let wrong = vec![vec![0., 0., 0., 5., 0.], vec![5., 0., 0., 0., 0.]];
        let w = metrics(&wrong, &[4, 0], 5)?;
        assert_eq!(w["confusion"][4], json!([0, 0, 0, 1, 0]));
        assert_eq!(w["confusion"][0], json!([1, 0, 0, 0, 0]));
        assert_eq!(w["accuracy"], json!(0.5));
        assert_eq!(w["per_class"][4]["recall"], json!(0.0));
        assert_eq!(w["per_class"][0]["recall"], json!(1.0));
        Ok(())
    }

    #[test]
    fn metrics_rejects_out_of_range_labels_and_empty_input() {
        assert!(metrics(&[vec![1., 0.]], &[2], 2).is_err());
        assert!(metrics(&[], &[], 2).is_err());
    }
}
