//! Gradient gate: a real selectively adapted encoder group on the real checkpoint.
//!
//! ```bash
//! cargo run --offline --release --example selective_gradient -- \
//!   /path/to/mirage.safetensors \
//!   /path/to/dataset-root \
//!   /path/to/dataset-root/manifest.json \
//!   /path/to/selective-gradient.json attention_last 128
//! ```
//!
//! Establishes, without the training loop:
//!   1. every selected encoder tensor receives a finite, nonzero gradient through the region
//!      classifier's differentiable pooling;
//!   2. frozen encoder tensors receive none;
//!   3. the analytic gradient of one small selected tensor matches a central finite difference;
//!   4. a deliberately host-copied ("detached") feature path yields no encoder gradient;
//!   5. one optimizer step moves every selected tensor and lowers the loss on the same input.
use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray, ndarray::NdArrayDevice};
use burn::tensor::{ElementConversion, Tensor, TensorData};
use paramend::{
    Encoder, TrainableGroups,
    encoder::{AdaptationSelection, resolve_adaptation},
    optim::{AdamW, ClipConfig, FlatTensor, GroupConfig, ParamMap, ParameterUpdate, Scheduler},
    region_classifier::{self, Head, WIDTH},
    training::Manifest,
};
use serde_json::json;
use std::path::Path;

type B = Autodiff<NdArray<f32>>;

struct Sample {
    id: String,
    data: Vec<f32>,
    shape: [usize; 4],
    extent: [usize; 2],
    boxes: Vec<[f32; 4]>,
    class_id: usize,
}

fn load_samples(root: &Path, manifest: &Path, canvas: usize) -> Result<(Vec<Sample>, [f32; 2])> {
    let m: Manifest = serde_json::from_slice(&std::fs::read(manifest)?)?;
    let mut samples = Vec::new();
    let mut valid = [0f32; 2];
    for record in m
        .records
        .iter()
        .filter(|r| r.split == "validation" && !r.boxes.is_empty())
    {
        if samples
            .first()
            .is_some_and(|first: &Sample| first.class_id == record.class_ids[0])
        {
            continue;
        }
        let image = image::open(root.join(&record.image))?.to_rgb8();
        let p = paramend::pipeline::letterbox_at(
            canvas,
            image.as_raw(),
            [record.width, record.height],
        )?;
        valid = [
            p.frame.extent[0] as f32 / canvas as f32,
            p.frame.extent[1] as f32 / canvas as f32,
        ];
        samples.push(Sample {
            id: record.id.clone(),
            data: p.data,
            shape: p.shape,
            extent: p.frame.extent,
            boxes: record.boxes.iter().map(|b| p.frame.forward(*b)).collect(),
            class_id: record.class_ids[0],
        });
        if samples.len() == 2 {
            break;
        }
    }
    ensure!(samples.len() == 2, "need one annotated record per class");
    Ok((samples, valid))
}

fn head_map(classes: usize) -> Result<ParamMap> {
    let mut map = ParamMap::new();
    region_classifier::initialize(&mut map, classes, 11)?;
    Ok(map)
}

fn selected_map(encoder: &Encoder<B>, selection: &AdaptationSelection) -> Result<ParamMap> {
    let mut map = ParamMap::new();
    for name in &selection.tensor_names {
        let data = encoder.weights[name].clone().into_data();
        map.insert(
            name.clone(),
            FlatTensor::new(
                encoder.shapes[name].clone(),
                data.as_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("encoder value {name}: {e:?}"))?
                    .to_vec(),
            )?,
        );
    }
    Ok(map)
}

/// Classification loss over both samples. `host` copies features into a constant, which is the
/// failure mode the gate must reject.
fn classification_loss(
    encoder: &Encoder<B>,
    head: &Head<B>,
    samples: &[Sample],
    canvas: usize,
    valid: [f32; 2],
    host: bool,
) -> Result<Tensor<B, 1>> {
    let device = NdArrayDevice::Cpu;
    let mut rows = Vec::new();
    for sample in samples {
        let (e, _s16, _s8) = encoder.forward_dense(
            Tensor::from_data(TensorData::new(sample.data.clone(), sample.shape), &device),
            sample.extent[1],
            sample.extent[0],
        )?;
        let pooled = if host {
            let host_values = e.into_data();
            let host_values = host_values
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("encoder values: {e:?}"))?
                .to_vec();
            let mut flattened = Vec::with_capacity(WIDTH);
            let region =
                region_classifier::pool(&host_values, canvas / 32, sample.boxes[0], valid)?;
            flattened.extend_from_slice(&region);
            Tensor::<B, 2>::from_data(TensorData::new(flattened, [1, WIDTH]), &device)
        } else {
            region_classifier::pooled_tensor_regions(e, canvas / 32, &sample.boxes[..1], valid)?
        };
        rows.push(pooled);
    }
    let features = Tensor::cat(rows, 0);
    let labels = samples.iter().map(|s| s.class_id).collect::<Vec<_>>();
    head.loss_tensor(region_classifier::rms_normalize(features), &labels)
}

fn value(loss: Tensor<B, 1>) -> Result<f64> {
    Ok(loss.into_scalar().elem::<f64>())
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let checkpoint = Path::new(args.first().context("checkpoint")?);
    let root = Path::new(&args[1]);
    let manifest = Path::new(&args[2]);
    let output = Path::new(&args[3]);
    let group = args.get(4).map(String::as_str).unwrap_or("attention_last");
    let canvas: usize = args.get(5).map(|v| v.parse()).transpose()?.unwrap_or(128);
    let selection = resolve_adaptation(&[group.to_owned()])?;
    let (samples, valid) = load_samples(root, manifest, canvas)?;
    let classes = 2;
    let head_params = head_map(classes)?;
    let device = NdArrayDevice::Cpu;
    let groups = TrainableGroups {
        prefixes: selection.prefixes.clone(),
    };
    let encoder = Encoder::<B>::from_checkpoint(checkpoint, &device, groups.clone())?;
    let head = Head::<B>::load(&head_params, classes)?;
    let loss = classification_loss(&encoder, &head, &samples, canvas, valid, false)?;
    let before = value(loss.clone())?;
    let grads = loss.backward();

    // A pretrained attention gate can be saturated: `top_11/attn_gate` is 65.6, so
    // sigmoid(65.6) is exactly 1.0 in f32 and sigmoid'(65.6) is exactly 0.0. That is a property
    // of the weights, not a disconnected graph, so it is reported separately from tensors that
    // must show a real gradient.
    let saturated = |name: &str, encoder: &Encoder<B>| -> Option<f32> {
        let is_gate = name.ends_with("/attn_gate") || name == "top_11/attn_gate";
        if !is_gate {
            return None;
        }
        let data = encoder.weights[name].clone().into_data();
        let value = data.as_slice::<f32>().ok()?[0];
        (value.abs() > 18.0).then_some(value)
    };
    let mut selected_norms = Vec::new();
    let mut saturated_gates = Vec::new();
    let mut live_selected = 0usize;
    for name in &selection.tensor_names {
        let gradient = encoder.weights[name]
            .grad(&grads)
            .with_context(|| format!("selected tensor {name} has no gradient"))?
            .into_data();
        let values = gradient
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("gradient {name}: {e:?}"))?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite gradient {name}"
        );
        let norm = values
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            .sqrt();
        match saturated(name, &encoder) {
            Some(value) => {
                ensure!(norm == 0., "saturated gate {name} has a nonzero gradient");
                saturated_gates.push(json!({
                    "tensor": name,
                    "value": value,
                    "sigmoid_derivative_f32": 0.0,
                    "reason": "pretrained gate is saturated; sigmoid(65.6) rounds to 1.0 in f32",
                }));
            }
            None => {
                ensure!(norm > 0., "selected tensor {name} has a zero gradient");
                live_selected += 1;
            }
        }
        selected_norms.push(json!({"tensor": name, "l2": norm, "elements": values.len()}));
    }
    ensure!(
        live_selected > 0,
        "no selected tensor carried a live gradient"
    );
    let mut frozen_with_gradient = Vec::new();
    let mut frozen_checked = 0usize;
    for name in encoder.shapes.keys() {
        if selection.tensor_names.contains(name) {
            continue;
        }
        frozen_checked += 1;
        if encoder.weights[name].grad(&grads).is_some() {
            frozen_with_gradient.push(name.clone());
        }
    }
    ensure!(
        frozen_with_gradient.is_empty(),
        "frozen tensors received gradients: {frozen_with_gradient:?}"
    );
    let encoder_gradients = encoder.gradient_map(&grads)?;
    ensure!(
        encoder_gradients.len() == selection.tensor_names.len(),
        "gradient map does not cover exactly the selected tensors"
    );

    // ---- the detached control: host-copied features must sever the encoder graph ----------
    let detached_loss = classification_loss(&encoder, &head, &samples, canvas, valid, true)?;
    let detached_grads = detached_loss.backward();
    let mut detached_with_gradient = Vec::new();
    for name in &selection.tensor_names {
        if encoder.weights[name].grad(&detached_grads).is_some() {
            detached_with_gradient.push(name.clone());
        }
    }
    ensure!(
        detached_with_gradient.is_empty(),
        "the host-copy control leaked gradients: {detached_with_gradient:?}"
    );
    // The encoder is rebuilt below anyway; the assert above is the gate.
    drop(encoder);

    // ---- central finite difference on one small selected tensor ----------------------------
    let base = {
        let encoder = Encoder::<B>::from_checkpoint(checkpoint, &device, groups.clone())?;
        selected_map(&encoder, &selection)?
    };
    let fd_tensor = "enc_norm/scale";
    ensure!(
        selection.tensor_names.iter().any(|n| n == fd_tensor),
        "finite-difference tensor {fd_tensor} is not in the selected group"
    );
    let base_element = base[fd_tensor].values[0];
    let epsilon = 1e-2f64;
    let perturbed = |delta: f32| -> Result<f64> {
        let mut map = base.clone();
        map.get_mut(fd_tensor).context("fd tensor")?.values[0] = base_element + delta;
        let encoder = Encoder::<B>::from_checkpoint_with_overrides(
            checkpoint,
            &device,
            groups.clone(),
            &map,
        )?;
        let head = Head::<B>::load(&head_params, classes)?;
        let loss = classification_loss(&encoder, &head, &samples, canvas, valid, false)?;
        value(loss)
    };
    let plus = perturbed(epsilon as f32)?;
    let minus = perturbed(-(epsilon as f32))?;
    let finite_difference = (plus - minus) / (2.0 * epsilon);
    let analytic = encoder_gradients[fd_tensor].values[0] as f64;
    let fd_error = (finite_difference - analytic).abs();
    let fd_bound = 0.05 * analytic.abs().max(1e-3) + 1e-5;
    ensure!(
        fd_error <= fd_bound,
        "finite difference {finite_difference} vs analytic {analytic} exceeds {fd_bound}"
    );

    // ---- one optimizer step: selected tensors move, frozen do not ------------------------
    let mut params = base.clone();
    params.extend(head_params.clone());
    let mut optimizer = AdamW::new(vec![
        GroupConfig::new(
            "encoder",
            args.get(6).map(|v| v.parse()).transpose()?.unwrap_or(1e-5),
            &selection
                .prefixes
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )
        .with_weight_decay(0.0001)
        .with_clip(ClipConfig::global(1.0)),
        GroupConfig::all(1e-3)
            .with_weight_decay(0.0001)
            .with_clip(ClipConfig::global(1.0)),
    ]);
    let mut all_gradients = encoder_gradients.clone();
    all_gradients.extend(head.gradients(&grads)?);
    let report = optimizer.step(&mut params, &all_gradients, &Scheduler::Constant)?;
    let encoder_after =
        Encoder::<B>::from_checkpoint_with_overrides(checkpoint, &device, groups.clone(), &params)?;
    let head_after = Head::<B>::load(&params, classes)?;
    let mut moved = 0usize;
    let mut unmoved = Vec::new();
    for name in &selection.tensor_names {
        if params[name] != base[name] {
            moved += 1;
        } else {
            unmoved.push(name.clone());
        }
    }
    // Only a saturated gate may legitimately not move: its gradient is exactly zero and AdamW's
    // decoupled decay at 1e-5 x 1e-4 is below one f32 ULP of 65.6.
    for name in &unmoved {
        ensure!(
            saturated(name, &encoder_after).is_some(),
            "selected tensor {name} did not move and is not a saturated gate"
        );
    }
    ensure!(
        moved == live_selected,
        "moved {moved} selected tensors, expected the {live_selected} with live gradients"
    );
    let after = value(classification_loss(
        &encoder_after,
        &head_after,
        &samples,
        canvas,
        valid,
        false,
    )?)?;
    ensure!(
        after < before,
        "one conservative step did not reduce the loss: {before} -> {after}"
    );

    let document = json!({
        "checkpoint": checkpoint.display().to_string(),
        "dataset_root": root.display().to_string(),
        "manifest": manifest.display().to_string(),
        "canvas": canvas,
        "group": group,
        "selection": {
            "groups": selection.groups,
            "prefixes": selection.prefixes,
            "trainable_tensors": selection.tensor_names.len(),
            "trainable_parameters": selection.parameters,
            "frozen_tensors": selection.frozen_tensors,
            "frozen_parameters": selection.frozen_parameters,
        },
        "samples": samples.iter().map(|s| json!({"id": s.id, "class_id": s.class_id, "boxes": s.boxes, "extent": s.extent})).collect::<Vec<_>>(),
        "classification_loss": before,
        "selected_gradient_norms": selected_norms,
        "saturated_gates": saturated_gates,
        "live_selected_tensors": live_selected,
        "frozen_tensors_checked": frozen_checked,
        "frozen_with_gradient": frozen_with_gradient,
        "detached_control_with_gradient": detached_with_gradient,
        "finite_difference": {
            "tensor": fd_tensor,
            "element": 0,
            "epsilon": epsilon,
            "analytic": analytic,
            "numeric": finite_difference,
            "absolute_error": fd_error,
            "bound": fd_bound,
        },
        "optimizer_step": {
            "learning_rate_encoder": args.get(6).map(|v| v.parse::<f64>()).transpose()?.unwrap_or(1e-5),
            "learning_rate_head": 1e-3,
            "selected_tensors_moved": moved,
            "selected_tensors_unmoved": unmoved,
            "loss_before": before,
            "loss_after": after,
            "loss_delta": after - before,
            "global_gradient_norm_before": report.global_norm_before,
            "global_gradient_norm_after": report.global_norm_after,
        },
        "verdict": "selected encoder tensors train through differentiable region pooling; frozen tensors do not",
    });
    std::fs::write(output, serde_json::to_vec_pretty(&document)?)?;
    println!("{}", serde_json::to_string_pretty(&document)?);
    Ok(())
}
