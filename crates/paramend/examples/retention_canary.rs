//! Stage I: narrow inherited-capability canaries for a selectively adapted encoder.
//!
//! ```bash
//! # representation drift + inherited object/text readout at the training canvas
//! cargo run --offline --release --example retention_canary -- \
//!   /path/to/mirage.safetensors /path/to/weights.safetensors \
//!   /path/to/dataset-root \
//!   /path/to/dataset-root/manifest.json \
//!   /path/to/retention-128.json 8 128
//! # inherited mask pathway (the shipped mask head is defined at the 512 canvas)
//! cargo run --offline --release --example retention_canary -- ... retention-512.json 2 512
//! ```
//!
//! The adapted encoder is compared with the original on fixed validation images using the
//! **original** pretrained readouts (neck, raw head, mask head) and the checkpoint's own weights.
//! That isolates representation drift from the specialist head:
//!   * representation drift: relative L2 and cosine similarity of E (and the unchanged skips);
//!   * inherited object/text readout: counts, peaks and object localization AP against the
//!     annotated head;
//!   * inherited mask pathway at 512: gold-box prototype masks, mask IoU and probability drift.
//!
//! These are canaries. They detect obvious destructive side effects; they do not establish
//! multi-task retention, and representation drift alone is not forgetting.
use anyhow::{Context, Result};
use burn::backend::{NdArray, ndarray::NdArrayDevice};
use burn::tensor::{Tensor, TensorData};
use paramend::{
    BoxKind, DetectedBox, Encoder, TrainableGroups, decode_with_confidence, evaluate_detection,
    mask::{self, MaskParams},
    mirage_detection_head, mirage_neck,
    neck::NeckParams,
    training::Manifest,
};
use serde_json::json;
use std::path::Path;

type B = NdArray<f32>;
type Forward = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn values<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(|v| v.to_vec())
        .map_err(|e| anyhow::anyhow!("tensor data {e:?}"))
}

fn relative_l2(adapted: &[f32], base: &[f32]) -> f64 {
    let mut difference = 0.0;
    let mut reference = 0.0;
    for (x, y) in adapted.iter().zip(base) {
        difference += f64::from(x - y).powi(2);
        reference += f64::from(*y).powi(2);
    }
    difference.sqrt() / reference.sqrt().max(1e-12)
}

fn cosine_tokens(adapted: &[f32], base: &[f32], channels: usize) -> f64 {
    let mut total = 0.0f64;
    let mut count = 0.0f64;
    for (x, y) in adapted.chunks(channels).zip(base.chunks(channels)) {
        let dot: f64 = x
            .iter()
            .zip(y)
            .map(|(p, q)| f64::from(*p) * f64::from(*q))
            .sum();
        let nx: f64 = x.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
        let ny: f64 = y.iter().map(|q| f64::from(*q).powi(2)).sum::<f64>().sqrt();
        total += dot / (nx * ny).max(1e-12);
        count += 1.0;
    }
    total / count.max(1.0)
}

fn mask_iou(a: &[f32], b: &[f32], threshold: f32) -> f64 {
    let mut intersection = 0.0;
    let mut union = 0.0;
    for (x, y) in a.iter().zip(b) {
        let p = *x >= threshold;
        let q = *y >= threshold;
        if p && q {
            intersection += 1.0;
        }
        if p || q {
            union += 1.0;
        }
    }
    if union == 0.0 {
        1.0
    } else {
        intersection / union
    }
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let checkpoint = Path::new(args.first().context("base checkpoint")?);
    let weights = Path::new(&args[1]);
    let root = Path::new(&args[2]);
    let manifest = Path::new(&args[3]);
    let output = Path::new(&args[4]);
    let limit: usize = args.get(5).map(|v| v.parse()).transpose()?.unwrap_or(8);
    let canvas: usize = args.get(6).map(|v| v.parse()).transpose()?.unwrap_or(128);
    let device = NdArrayDevice::Cpu;
    let m: Manifest = serde_json::from_slice(&std::fs::read(manifest)?)?;
    let trained = paramend::resume::load_model_weights(weights)?;
    let base_encoder =
        Encoder::<B>::from_checkpoint(checkpoint, &device, TrainableGroups::default())?;
    let adapted_encoder = Encoder::<B>::from_checkpoint_with_overrides(
        checkpoint,
        &device,
        TrainableGroups::default(),
        &trained,
    )?;
    let neck = NeckParams::<B>::from_checkpoint(checkpoint, &device)?;
    let mask_params = if canvas == 512 {
        Some(MaskParams::<B>::from_checkpoint(checkpoint, &device)?)
    } else {
        None
    };
    let mut rows = Vec::new();
    for record in m
        .records
        .iter()
        .filter(|r| r.split == "validation" && !r.boxes.is_empty())
        .take(limit)
    {
        let image = image::open(root.join(&record.image))?.to_rgb8();
        let p = paramend::pipeline::letterbox_at(
            canvas,
            image.as_raw(),
            [record.width, record.height],
        )?;
        let forward = |encoder: &Encoder<B>| -> Result<Forward> {
            let (e, s16, s8) = encoder.forward_dense(
                Tensor::from_data(TensorData::new(p.data.clone(), p.shape), &device),
                p.frame.extent[1],
                p.frame.extent[0],
            )?;
            let mask16 = paramend::spatial_mask(
                canvas,
                canvas,
                p.frame.extent[1],
                p.frame.extent[0],
                16,
                &device,
            );
            let mask8 = paramend::spatial_mask(
                canvas,
                canvas,
                p.frame.extent[1],
                p.frame.extent[0],
                8,
                &device,
            );
            let (stages, _) = encoder.stem_stages_from(
                Tensor::from_data(TensorData::new(p.data.clone(), p.shape), &device),
                p.frame.extent[1],
                p.frame.extent[0],
            )?;
            let s4 = burn::tensor::activation::silu(stages[1].clone());
            let dense = mirage_neck(e.clone(), s16.clone(), s8.clone(), mask16, mask8, &neck)?;
            Ok((
                values(e)?,
                values(s16)?,
                values(s8)?,
                values(dense)?,
                values(s4)?,
            ))
        };
        let (base_e, base_s16, base_s8, base_dense, base_s4) = forward(&base_encoder)?;
        let (adapted_e, adapted_s16, adapted_s8, adapted_dense, adapted_s4) =
            forward(&adapted_encoder)?;
        let readout = |dense: &[f32]| -> Result<(Vec<DetectedBox>, Vec<DetectedBox>, f32, f32)> {
            let dense = Tensor::<B, 4>::from_data(
                TensorData::new(dense.to_vec(), [1, 128, canvas / 8, canvas / 8]),
                &device,
            );
            let raw = mirage_detection_head(dense, &neck)?;
            let decoded = decode_with_confidence(raw, 0.05, 0.5)?;
            let objects = decoded
                .iter()
                .filter(|b| b.kind == BoxKind::Object)
                .copied()
                .collect::<Vec<_>>();
            let text = decoded
                .iter()
                .filter(|b| b.kind == BoxKind::Text)
                .copied()
                .collect::<Vec<_>>();
            let object_max = objects.iter().map(|b| b.score).fold(0f32, f32::max);
            let text_max = text.iter().map(|b| b.score).fold(0f32, f32::max);
            Ok((objects, text, object_max, text_max))
        };
        let (base_objects, base_text, base_object_max, base_text_max) = readout(&base_dense)?;
        let (adapted_objects, adapted_text, adapted_object_max, adapted_text_max) =
            readout(&adapted_dense)?;
        let truth = record
            .boxes
            .iter()
            .map(|b| DetectedBox {
                canvas_box: p.frame.forward(*b),
                score: 1.0,
                kind: BoxKind::Object,
                cell: [0, 0],
            })
            .collect::<Vec<_>>();
        let ap = |objects: &[DetectedBox]| {
            evaluate_detection(objects, &truth, 0.5).mean_average_precision
        };
        let inherited_mask = if let Some(params) = &mask_params {
            let mask4 = paramend::spatial_mask(
                canvas,
                canvas,
                p.frame.extent[1],
                p.frame.extent[0],
                4,
                &device,
            );
            let mask8 = paramend::spatial_mask(
                canvas,
                canvas,
                p.frame.extent[1],
                p.frame.extent[0],
                8,
                &device,
            );
            let gold = p.frame.forward(record.boxes[0]);
            let cell = mask::centre_cell(gold);
            let run = |dense: &[f32], s4: &[f32]| -> Result<(Vec<f32>, Vec<f32>)> {
                let dense = Tensor::<B, 4>::from_data(
                    TensorData::new(dense.to_vec(), [1, 128, canvas / 8, canvas / 8]),
                    &device,
                );
                let s4 = Tensor::<B, 4>::from_data(
                    TensorData::new(s4.to_vec(), [1, 64, canvas / 4, canvas / 4]),
                    &device,
                );
                let masks = mask::masks(dense, s4, mask4.clone(), mask8.clone(), params)?;
                let instance = mask::instance(masks.proto, masks.coef, gold, cell)?;
                let logits = values(instance.logits)?;
                let probability = values(instance.probability)?;
                Ok((logits, probability))
            };
            let (base_logits, base_probability) = run(&base_dense, &base_s4)?;
            let (adapted_logits, adapted_probability) = run(&adapted_dense, &adapted_s4)?;
            let mean_absolute = base_probability
                .iter()
                .zip(&adapted_probability)
                .map(|(a, b)| f64::from((a - b).abs()))
                .sum::<f64>()
                / base_probability.len() as f64;
            json!({
                "gold_box": gold,
                "cell": cell,
                "mask_iou_at_0_5": mask_iou(&base_probability, &adapted_probability, 0.5),
                "mean_absolute_probability_change": mean_absolute,
                "logit_relative_l2": relative_l2(&adapted_logits, &base_logits),
            })
        } else {
            json!({"reason": "the shipped mask head is defined at the 512 canvas; run this canary at 512"})
        };
        rows.push(json!({
            "id": record.id,
            "encoder": {
                "e_relative_l2": relative_l2(&adapted_e, &base_e),
                "e_cosine_tokens": cosine_tokens(&adapted_e, &base_e, 512),
                "s16_relative_l2": relative_l2(&adapted_s16, &base_s16),
                "s8_relative_l2": relative_l2(&adapted_s8, &base_s8),
            },
            "inherited_readout": {
                "base_object_count": base_objects.len(),
                "adapted_object_count": adapted_objects.len(),
                "base_object_max": base_object_max,
                "adapted_object_max": adapted_object_max,
                "base_object_ap50": ap(&base_objects),
                "adapted_object_ap50": ap(&adapted_objects),
                "base_text_count": base_text.len(),
                "adapted_text_count": adapted_text.len(),
                "base_text_max": base_text_max,
                "adapted_text_max": adapted_text_max,
            },
            "inherited_mask": inherited_mask,
        }));
    }
    let mean = |key: &str, sub: &str| -> f64 {
        let list = rows
            .iter()
            .filter_map(|r| r[key][sub].as_f64())
            .collect::<Vec<_>>();
        list.iter().sum::<f64>() / list.len().max(1) as f64
    };
    let document = json!({
        "base_checkpoint": checkpoint.display().to_string(),
        "trained_weights": weights.display().to_string(),
        "images": rows.len(),
        "canvas": canvas,
        "readout_weights": "original pretrained neck/head/mask parameters from the base checkpoint",
        "aggregate": {
            "mean_e_relative_l2": mean("encoder", "e_relative_l2"),
            "mean_e_cosine_tokens": mean("encoder", "e_cosine_tokens"),
            "mean_s16_relative_l2": mean("encoder", "s16_relative_l2"),
            "mean_s8_relative_l2": mean("encoder", "s8_relative_l2"),
            "mean_base_object_ap50": mean("inherited_readout", "base_object_ap50"),
            "mean_adapted_object_ap50": mean("inherited_readout", "adapted_object_ap50"),
            "mean_base_text_max": mean("inherited_readout", "base_text_max"),
            "mean_adapted_text_max": mean("inherited_readout", "adapted_text_max"),
            "mean_mask_iou_at_0_5": mean("inherited_mask", "mask_iou_at_0_5"),
            "mean_absolute_probability_change": mean("inherited_mask", "mean_absolute_probability_change"),
        },
        "rows": rows,
        "scope": "Canary only: fixed images, original readouts, no claim of multi-task retention.",
    });
    std::fs::write(output, serde_json::to_vec_pretty(&document)?)?;
    println!("{}", serde_json::to_string_pretty(&document["aggregate"])?);
    Ok(())
}
