//! Native Mirage detection supervision on the frozen raw-output contract.
//!
//! This example compiles `src/detection.rs` with `#[path]` exactly as
//! `neck_probe` compiles `src/neck.rs`. The module addresses the letterbox geometry
//! through `crate::preprocess`, which in the library is `src/preprocess.rs`; an example crate root
//! is not the library root, so the two names this module uses are aliased in `mod preprocess`
//! below. The types and constants are the library's, not copies.
//!
//! What this does, and nothing more:
//!
//! 1. Builds the frozen contract shape `[1, 8, 8, 10]` (canvas 64, stride 8) as
//!    `feature * weight + bias`, all three marked for gradients, so the backward pass has a real
//!    parameter path and not just a leaf tensor.
//! 2. Encodes three annotated boxes (two object, one text) through `encode_targets`, the frozen
//!    original-pixels -> letterbox -> stride-8-grid target path.
//! 3. Computes `detection_loss` with the default config and calls `backward()`.
//! 4. Reports every gradient: presence, element count, finiteness, and a per-channel
//!    nonzero/max-absolute summary of the raw-output gradient. The evidence file is `passed` only
//!    when every gradient is present and finite and all ten raw channels carry a nonzero entry.
//! 5. Re-decodes the raw tensor through `decode` and scores a hand-built perfect and a disjoint
//!    prediction through `evaluate`, so the metric path is exercised on the same numbers.
//!
//! The loss is the owner's **historical design**, not the public Mirage objective: the pinned
//! reference ships no assignment function and no detection loss. This is also not a training run
//! and makes no detection-quality claim.
//!
#[path = "../src/detection.rs"]
#[allow(dead_code)]
mod detection;
/// `src/detection.rs` imports the letterbox geometry through `crate::preprocess`. This example root
/// is not the library root, so the two names it uses are aliased here.
mod preprocess {
    pub use paramend::{PREPROCESS_CANVAS as CANVAS, PreprocessGeometry as Geometry};
}
/// `src/detection.rs` also imports the wall clock through `crate::clock`. Alias the same
/// module so the compiled source is the library's, not a copy.
mod clock {
    pub use paramend::clock::Instant;
}

use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray};
use burn::tensor::{ElementConversion, Tensor, TensorData};
use detection::{
    BoxKind, BoxTarget, DetectedBox, DetectionConfig, boxes_to_grid, decode, detection_loss,
    encode_targets, evaluate, intersection_over_union,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;

/// The frozen contract grid for this probe: canvas 64 -> stride 8 -> an 8x8 grid.
const GRID: usize = 8;
/// Raw channels of the contract.
const CHANNELS: usize = 10;

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    ensure!(arguments.len() <= 2, "usage: detection_probe [output.json]");
    let output = PathBuf::from(
        arguments
            .get(1)
            .map(String::as_str)
            .unwrap_or("detection-probe.json"),
    );
    let device = Default::default();

    // ---------------------------------------------------------------- targets
    // A square 512x512-source letterbox at the 64 canvas: the valid extent is the whole 8x8 grid.
    let geometry = preprocess::Geometry {
        source_width: 512,
        source_height: 512,
        width: 512,
        height: 512,
        ratio: 1.0,
    };
    let annotations = [
        ([32.0f32, 32.0, 160.0, 160.0], BoxKind::Object),
        ([320.0f32, 64.0, 480.0, 224.0], BoxKind::Object),
        ([192.0f32, 352.0, 448.0, 448.0], BoxKind::Text),
    ];
    let mut boxes = Vec::with_capacity(annotations.len());
    for (pixels, kind) in annotations {
        boxes.push(
            BoxTarget::from_pixels(pixels, kind, &geometry)
                .with_context(|| format!("box {pixels:?}"))?,
        );
    }
    let grid_boxes = boxes_to_grid(&annotations.map(|(pixels, _)| pixels), &geometry, GRID)
        .context("pixel boxes -> grid units")?;
    let targets =
        encode_targets(&boxes, &geometry, GRID, &device).context("encoding detection targets")?;
    ensure!(
        targets.object_centres.len() == 2 && targets.text_centres.len() == 1,
        "expected two object and one text positive, found {} and {}",
        targets.object_centres.len(),
        targets.text_centres.len()
    );

    // ---------------------------------------------------------------- raw head
    // The raw tensor is a leaf so its gradient is directly observable: `Tensor::grad` reports the
    // gradient of a leaf node. A separate parameter-path block below proves the same loss also
    // reaches an input, a weight and a bias through a composition, which is what a real head does.
    let mut raw_field = vec![0.0f32; GRID * GRID * CHANNELS];
    for flat in 0..GRID * GRID {
        for channel in 0..CHANNELS {
            raw_field[flat * CHANNELS + channel] =
                ((flat as f32 + 1.0) * 0.41 + (channel as f32 + 1.0) * 0.29).sin() * 0.9;
        }
    }
    let raw = Tensor::<B, 4>::from_data(
        TensorData::new(raw_field, [1, GRID, GRID, CHANNELS]),
        &device,
    )
    .require_grad();
    let raw_shape = raw.dims();
    ensure!(
        raw_shape == [1, GRID, GRID, CHANNELS],
        "raw shape {raw_shape:?} is not the frozen contract"
    );

    // ---------------------------------------------------------------- loss
    let config = DetectionConfig::default();
    let (loss, parts) = detection_loss(raw.clone(), &targets, &config).context("detection loss")?;
    let loss_value = scalar(loss.clone())?;
    ensure!(loss_value.is_finite(), "loss {loss_value} is not finite");
    println!(
        "loss {loss_value:.9} = focal {:.9} + size {:.9} + offset {:.9} | positives {} (object {}, text {}) collisions {}",
        parts.focal,
        parts.size,
        parts.offset,
        parts.positives,
        parts.object_positives,
        parts.text_positives,
        parts.collisions
    );

    // ---------------------------------------------------------------- backward
    let gradients = loss.backward();
    let raw_summary = summarise(raw.grad(&gradients), GRID * GRID * CHANNELS)?;
    let all_present = raw_summary.present;
    let all_finite = raw_summary.finite;
    println!(
        "gradient raw: present {}, {} of {} elements, finite {}, nonzero {}, |g| {:.9e}, max|g| {:.9e}",
        raw_summary.present,
        raw_summary.elements,
        raw_summary.expected,
        raw_summary.finite,
        raw_summary.nonzero,
        raw_summary.l2,
        raw_summary.max_absolute
    );
    let mut gradient_report = serde_json::Map::new();
    gradient_report.insert("raw".to_owned(), raw_summary.to_json());
    let raw_gradient = gradient_values(
        raw.grad(&gradients)
            .context("the raw-output gradient must exist after backward()")?,
    )?;
    ensure!(
        raw_gradient.len() == GRID * GRID * CHANNELS,
        "raw gradient has {} elements",
        raw_gradient.len()
    );
    let mut channels = Vec::with_capacity(CHANNELS);
    let mut every_channel_moved = true;
    for channel in 0..CHANNELS {
        let mut nonzero = 0usize;
        let mut maximum = 0.0f64;
        for flat in 0..GRID * GRID {
            let value = raw_gradient[flat * CHANNELS + channel];
            if value != 0.0 {
                nonzero += 1;
            }
            maximum = maximum.max(f64::from(value).abs());
        }
        every_channel_moved &= nonzero > 0;
        channels.push(json!({
            "channel": channel,
            "nonzero": nonzero,
            "max_absolute": maximum,
        }));
    }
    // A gradient of one repeated value would still be "finite"; distinct values prove the backward
    // pass produced real per-cell structure rather than a broadcast constant.
    let distinct = raw_gradient
        .iter()
        .map(|value| value.to_bits())
        .collect::<std::collections::BTreeSet<u32>>()
        .len();
    let channel_summary: Vec<u64> = channels
        .iter()
        .map(|channel| channel["nonzero"].as_u64().unwrap_or(0))
        .collect();
    println!("raw gradient: {distinct} distinct values, nonzero per channel {channel_summary:?}");

    // ------------------------------------------------- parameter path
    // `Tensor::grad` only reports leaf tensors, so the head is rebuilt as a composition and the
    // gradient of each of its three leaves is checked. This is the property a trainable head needs:
    // the loss reaches `feature`, `weight` and `bias`, not only the raw output.
    let mut feature_field = vec![0.0f32; GRID * GRID];
    for (index, value) in feature_field.iter_mut().enumerate() {
        *value = ((index as f32 + 1.0) * 0.37).sin() * 0.8;
    }
    let feature =
        Tensor::<B, 4>::from_data(TensorData::new(feature_field, [1, GRID, GRID, 1]), &device)
            .require_grad();
    let weight = Tensor::<B, 4>::from_data(
        TensorData::new(
            (0..CHANNELS)
                .map(|channel| ((channel as f32 + 1.0) * 0.21).cos() * 0.5)
                .collect::<Vec<f32>>(),
            [1, 1, 1, CHANNELS],
        ),
        &device,
    )
    .require_grad();
    let bias = Tensor::<B, 4>::from_data(
        TensorData::new(
            (0..CHANNELS)
                .map(|channel| (channel as f32 - 4.5) * 0.1)
                .collect::<Vec<f32>>(),
            [1, 1, 1, CHANNELS],
        ),
        &device,
    )
    .require_grad();
    let composed = feature.clone() * weight.clone() + bias.clone();
    ensure!(
        composed.dims() == [1, GRID, GRID, CHANNELS],
        "composed raw shape {:?} is not the frozen contract",
        composed.dims()
    );
    let (composed_loss, composed_parts) =
        detection_loss(composed, &targets, &config).context("composed detection loss")?;
    let composed_value = scalar(composed_loss.clone())?;
    ensure!(
        composed_value.is_finite(),
        "composed loss {composed_value} is not finite"
    );
    let composed_gradients = composed_loss.backward();
    let mut parameter_report = serde_json::Map::new();
    let mut parameters_ok = true;
    for (name, tensor, expected) in [
        ("feature", feature.clone(), GRID * GRID),
        ("weight", weight.clone(), CHANNELS),
        ("bias", bias.clone(), CHANNELS),
    ] {
        let summary = summarise(tensor.grad(&composed_gradients), expected)?;
        let ok = summary.present && summary.finite && summary.nonzero > 0;
        parameters_ok &= ok;
        println!(
            "parameter gradient {name}: present {}, {} of {expected} elements, finite {}, nonzero {}, |g| {:.9e}, max|g| {:.9e}",
            summary.present,
            summary.elements,
            summary.finite,
            summary.nonzero,
            summary.l2,
            summary.max_absolute
        );
        parameter_report.insert(name.to_owned(), summary.to_json());
    }
    println!(
        "parameter path: composed loss {composed_value:.9}, all three leaves have a finite nonzero gradient {parameters_ok}"
    );

    // ---------------------------------------------------------------- decode
    let decoded = decode(raw.clone(), &config).context("decoding the raw contract")?;
    println!(
        "decode: {} candidates from the synthetic raw logits at confidence {:.2}",
        decoded.len(),
        detection::DEFAULT_CONFIDENCE
    );

    // ---------------------------------------------------------------- metrics
    let truth = scored_truth(&boxes);
    let perfect = evaluate(&truth, &truth, config.iou_threshold);
    let disjoint: Vec<DetectedBox> = truth
        .iter()
        .map(|box_| DetectedBox {
            canvas_box: [
                box_.canvas_box[0] + 0.9,
                box_.canvas_box[1] + 0.9,
                box_.canvas_box[2] + 0.9,
                box_.canvas_box[3] + 0.9,
            ],
            ..*box_
        })
        .collect();
    for (prediction, target) in disjoint.iter().zip(&truth) {
        ensure!(
            intersection_over_union(prediction.canvas_box, target.canvas_box) == 0.0,
            "the disjoint control still overlaps its truth box"
        );
    }
    let missed = evaluate(&disjoint, &truth, config.iou_threshold);
    ensure!(
        perfect.precision == 1.0
            && perfect.recall == 1.0
            && perfect.f1 == 1.0
            && perfect.mean_average_precision == 1.0,
        "a perfect prediction must score exactly 1.0: {perfect:?}"
    );
    ensure!(
        missed.precision == 0.0 && missed.recall == 0.0 && missed.f1 == 0.0,
        "a disjoint prediction must score exactly 0.0: {missed:?}"
    );
    println!(
        "metrics: perfect P {:.3} R {:.3} F1 {:.3} mAP {:.3} | disjoint P {:.3} R {:.3} F1 {:.3} mAP {:.3}",
        perfect.precision,
        perfect.recall,
        perfect.f1,
        perfect.mean_average_precision,
        missed.precision,
        missed.recall,
        missed.f1,
        missed.mean_average_precision
    );

    // ---------------------------------------------------------------- report
    let passed = all_present && all_finite && every_channel_moved && distinct > 1 && parameters_ok;
    let report = json!({
        "schema_version": 1,
        "component": "native Mirage detection supervision: target encoding, focal + smooth-L1 loss, decoding, metrics",
        "generated_by": "crates/paramend/examples/detection_probe.rs",
        "backend": "Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU",
        "contract": {
            "raw_shape": raw_shape,
            "grid": [GRID, GRID],
            "stride": 8,
            "canvas": preprocess::CANVAS,
            "channels": CHANNELS,
            "channel_meaning": [
                "0 object centre logit", "1 text centre logit",
                "2 object width (abs, grid units)", "3 object height (abs, grid units)",
                "4 text width (abs, grid units)", "5 text height (abs, grid units)",
                "6 object cx offset from the cell", "7 object cy offset from the cell",
                "8 text cx offset from the cell", "9 text cy offset from the cell",
            ],
        },
        "config": {
            "object_weight": config.object_weight,
            "text_weight": config.text_weight,
            "size_weight": config.size_weight,
            "offset_weight": config.offset_weight,
            "focal_alpha": config.focal_alpha,
            "focal_gamma": config.focal_gamma,
            "iou_threshold": config.iou_threshold,
        },
        "targets": {
            "valid_extent": targets.valid_extent,
            "clipped": targets.clipped,
            "collisions": targets.collisions,
            "object_centres": targets.object_centres,
            "text_centres": targets.text_centres,
            "grid_boxes": grid_boxes,
            "annotations": annotations
                .iter()
                .map(|(pixels, kind)| json!({"pixels": pixels, "kind": kind.name()}))
                .collect::<Vec<Value>>(),
        },
        "loss": parts,
        "loss_scalar": loss_value,
        "composed_loss": composed_value,
        "composed_loss_parts": composed_parts,
        "gradients": gradient_report,
        "parameter_gradients": parameter_report,
        "parameter_path_passed": parameters_ok,
        "raw_gradient_channels": channels,
        "raw_gradient_distinct_values": distinct,
        "all_gradients_present": all_present,
        "all_gradients_finite": all_finite,
        "every_channel_has_a_nonzero_gradient": every_channel_moved,
        "decode": {
            "confidence": detection::DEFAULT_CONFIDENCE,
            "candidates": decoded.len(),
            "boxes": decoded,
        },
        "metrics": {
            "iou_threshold": config.iou_threshold,
            "perfect_prediction": perfect,
            "disjoint_prediction": missed,
            "truth_boxes": truth,
        },
        "objective_provenance": "This loss is a project-specific diagnostic design, not the public Mirage training objective. The pinned public reference ships no assignment function and no detection loss.",
        "limitations": [
            "synthetic fixed raw field on the frozen [1,8,8,10] contract: no real image, no dataset, no training run",
            "a single forward/backward pass: no optimizer step and no convergence claim",
            "decode and metrics run on an untrained raw tensor, so the candidate list is a plumbing check and not a detection-quality measurement",
            "the confidence threshold used here is the reference default 0.3; a real operating point must be selected on validation data",
        ],
        "seconds": started.elapsed().as_secs_f64(),
        "passed": passed,
    });
    atomic_json(&output, &report)?;
    println!(
        "{} -> {}",
        if passed { "PASSED" } else { "FAILED" },
        output.display()
    );
    ensure!(
        passed,
        "detection probe failed; inspect {}",
        output.display()
    );
    Ok(())
}

/// Truth boxes for the metric check, scored 1.0 and tagged so `cell` cannot affect matching.
fn scored_truth(boxes: &[BoxTarget]) -> Vec<DetectedBox> {
    boxes
        .iter()
        .map(|box_| DetectedBox {
            canvas_box: box_.canvas_box,
            score: 1.0,
            kind: box_.kind,
            cell: [0, 0],
        })
        .collect()
}

/// `Tensor::grad` returns the inner backend (`NdArray`), not the autodiff wrapper.
fn gradient_values<const D: usize>(tensor: Tensor<NdArray<f32>, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|error| anyhow::anyhow!("gradient read: {error:?}"))
}

/// One gradient's evidence: presence, extent, finiteness, movement and magnitude.
///
/// `expected` is the leaf's element count; a present gradient of the wrong length is reported as
/// non-finite rather than accepted, so a shape bug cannot pass as evidence.
#[derive(Debug, Clone, Copy)]
struct GradientSummary {
    present: bool,
    elements: usize,
    expected: usize,
    finite: bool,
    nonzero: usize,
    l2: f64,
    max_absolute: f64,
}

impl GradientSummary {
    fn to_json(self) -> Value {
        json!({
            "present": self.present,
            "elements": self.elements,
            "expected_elements": self.expected,
            "finite": self.finite,
            "nonzero": self.nonzero,
            "l2": self.l2,
            "max_absolute": self.max_absolute,
        })
    }
}

fn summarise<const D: usize>(
    gradient: Option<Tensor<NdArray<f32>, D>>,
    expected: usize,
) -> Result<GradientSummary> {
    let present = gradient.is_some();
    let values = match gradient {
        Some(gradient) => gradient_values(gradient)?,
        None => Vec::new(),
    };
    Ok(GradientSummary {
        present,
        elements: values.len(),
        expected,
        finite: values.len() == expected && values.iter().all(|value| value.is_finite()),
        nonzero: values.iter().filter(|value| **value != 0.0).count(),
        max_absolute: values
            .iter()
            .map(|value| f64::from(*value).abs())
            .fold(0.0f64, f64::max),
        l2: values
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            .sqrt(),
    })
}

fn scalar(tensor: Tensor<B, 1>) -> Result<f64> {
    let value: f32 = tensor.into_scalar().elem();
    Ok(f64::from(value))
}

fn atomic_json(path: &Path, value: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let pending: PathBuf = path.with_extension("pending");
    fs::write(&pending, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&pending, path)?;
    Ok(())
}
