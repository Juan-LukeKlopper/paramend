//! Stage B: dump region representations for the selected frozen detector.
//!
//! ```bash
//! cargo run --offline --release --example region_dataset -- \
//! ```
//!
//! One row per image. Every annotated head and every decoded proposal carries the four
//! representations Stage B compares:
//!   * `fine16`    — area-pooled stride-16 dense-neck skip (256 channels);
//!   * `fine8`     — area-pooled stride-8 dense-neck skip (128 channels), GT rows only;
//!   * `center16`  — the stride-16 token containing the box centre, Mirage's region-centre form;
//!   * `box`       — the canvas-fraction box, for an optional coordinate encoding.
//!
//! Proposals also carry objectness, the classifier's probability vector and the decoded cell, so
//! accuracy can be conditioned on IoU, score, scale, species and confidence.
use anyhow::{Context, Result};
use burn::backend::{NdArray, ndarray::NdArrayDevice};
use burn::tensor::{Tensor, TensorData};
use paramend::{
    BoxKind, DetectionConfig, Encoder, TrainableGroups,
    detection::{decode_objects, detection_loss},
    mirage_detection_head, mirage_neck,
    optim::ParamMap,
    region_classifier::{self, Head, WIDTH},
    training::{Config, Manifest, Record},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;

type B = NdArray<f32>;

/// Rebuild the trained dense neck from the saved weights, in the canonical parameter order.
fn neck_from_weights(map: &ParamMap) -> Result<paramend::neck::NeckParams<B>> {
    let device = NdArrayDevice::Cpu;
    let shapes = paramend::neck::parameter_shapes();
    let mut flat = Vec::with_capacity(shapes.len());
    for (name, shape) in &shapes {
        let tensor = map
            .get(*name)
            .with_context(|| format!("parameter map is missing {name}"))?;
        anyhow::ensure!(
            &tensor.shape == shape,
            "{name}: shape {:?} is not {shape:?}",
            tensor.shape
        );
        flat.push(tensor.values.clone());
    }
    let tensor = |index: usize| -> Tensor<B, 1> {
        let elements = flat[index].len();
        Tensor::from_data(TensorData::new(flat[index].clone(), [elements]), &device)
    };
    let two = |index: usize| -> Result<Tensor<B, 2>> {
        let shape: [usize; 2] = shapes[index]
            .1
            .clone()
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck tensor {} is not rank 2", shapes[index].0))?;
        Ok(Tensor::from_data(
            TensorData::new(flat[index].clone(), shape),
            &device,
        ))
    };
    let four = |index: usize| -> Result<Tensor<B, 4>> {
        let shape: [usize; 4] = shapes[index]
            .1
            .clone()
            .try_into()
            .map_err(|_| anyhow::anyhow!("neck tensor {} is not rank 4", shapes[index].0))?;
        Ok(Tensor::from_data(
            TensorData::new(flat[index].clone(), shape),
            &device,
        ))
    };
    Ok(paramend::neck::NeckParams {
        project: [two(0)?, two(1)?, two(2)?],
        norm: [tensor(3), tensor(4), tensor(5), tensor(6), tensor(7)],
        dw: [four(8)?, four(9)?, four(10)?, four(11)?],
        pw: [two(12)?, two(13)?, two(14)?, two(15)?],
        head_out: two(16)?,
        head_bias: tensor(17),
    })
}

fn file_sha256(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

fn host<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .as_slice::<f32>()
        .map(|v| v.to_vec())
        .map_err(|e| anyhow::anyhow!("tensor data {e:?}"))
}

fn fine(
    grid: &[f32],
    side: usize,
    channels: usize,
    bbox: [f32; 4],
    valid: [f32; 2],
) -> Result<Vec<f32>> {
    let (weights, total) = region_classifier::overlap_weights(side, bbox, valid)?;
    let mut out = vec![0f32; channels];
    for (token, weight) in weights.iter().enumerate() {
        if *weight == 0. {
            continue;
        }
        for c in 0..channels {
            out[c] += grid[token * channels + c] * weight;
        }
    }
    out.iter_mut().for_each(|v| *v /= total);
    Ok(out)
}

fn center(grid: &[f32], side: usize, channels: usize, bbox: [f32; 4], valid: [f32; 2]) -> Vec<f32> {
    let centre_x = ((bbox[0] + bbox[2]) * 0.5).clamp(0., valid[0]);
    let centre_y = ((bbox[1] + bbox[3]) * 0.5).clamp(0., valid[1]);
    let x = ((centre_x * side as f32) as usize).min(side - 1);
    let y = ((centre_y * side as f32) as usize).min(side - 1);
    let start = (y * side + x) * channels;
    grid[start..start + channels].to_vec()
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let config = Path::new(args.first().context("config")?);
    let state = Path::new(&args[1]);
    let split = args.get(2).map(String::as_str).unwrap_or("validation");
    let output = Path::new(&args[3]);
    let c = Config::load(config)?;
    let m: Manifest = serde_json::from_slice(&std::fs::read(&c.manifest)?)?;
    let weights = paramend::training_state::TrainingState::load(state)?.load_weights()?;
    let encoder = Encoder::<B>::from_checkpoint_with_overrides(
        &c.checkpoint,
        &NdArrayDevice::Cpu,
        TrainableGroups::default(),
        &weights,
    )?;
    let neck = neck_from_weights(&weights)?;
    let classes = c.classes.len();
    let head = Head::<B>::load(&weights, classes)?;
    let side32 = c.canvas / 32;
    let side16 = c.canvas / 16;
    let side8 = c.canvas / 8;
    let mut rows = Vec::new();
    for record in m.records.iter().filter(|r| r.split == split) {
        let row = dump_image(
            &c, &encoder, &neck, &head, record, side32, side16, side8, classes,
        )?;
        rows.push(row);
    }
    let document = json!({
        "config": c,
        "manifest_sha256": file_sha256(&c.manifest)?,
        "state": state.display().to_string(),
        "split": split,
        "images": rows.len(),
        "canvas": c.canvas,
        "representation": {
            "coarse": {"source": "stride-32 encoder E [1,n,512], area-pooled", "channels": WIDTH},
            "fine16": {"source": "stride-16 dense skip S16 [1,256,n16,n16], area-pooled", "channels": 256},
            "fine8": {"source": "stride-8 dense skip S8 [1,128,n8,n8], area-pooled", "channels": 128},
            "center16": {"source": "S16 token containing the box centre", "channels": 256},
            "box": {"source": "canvas-fraction half-open box", "channels": 4},
        },
        "rows": rows,
    });
    std::fs::write(output, serde_json::to_vec(&document)?)?;
    println!(
        "wrote {} rows to {}",
        m.records.iter().filter(|r| r.split == split).count(),
        output.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dump_image(
    c: &Config,
    encoder: &Encoder<B>,
    neck: &paramend::neck::NeckParams<B>,
    head: &Head<B>,
    record: &Record,
    side32: usize,
    side16: usize,
    side8: usize,
    classes: usize,
) -> Result<serde_json::Value> {
    let _ = classes;
    let image = image::open(c.dataset_root.join(&record.image))?.to_rgb8();
    let p =
        paramend::pipeline::letterbox_at(c.canvas, image.as_raw(), [record.width, record.height])?;
    let device = NdArrayDevice::Cpu;
    let (e, s16, s8) = encoder.forward_dense(
        Tensor::from_data(TensorData::new(p.data, p.shape), &device),
        p.frame.extent[1],
        p.frame.extent[0],
    )?;
    let valid = [
        p.frame.extent[0] as f32 / c.canvas as f32,
        p.frame.extent[1] as f32 / c.canvas as f32,
    ];
    let coarse_grid = host(e.clone())?;
    let fine16_grid = host(s16.clone())?;
    let fine8_grid = host(s8.clone())?;
    let mask16 = paramend::spatial_mask(
        c.canvas,
        c.canvas,
        p.frame.extent[1],
        p.frame.extent[0],
        16,
        &device,
    );
    let mask8 = paramend::spatial_mask(
        c.canvas,
        c.canvas,
        p.frame.extent[1],
        p.frame.extent[0],
        8,
        &device,
    );
    let dense = mirage_neck(e, s16, s8, mask16, mask8, neck)?;
    let raw = mirage_detection_head(dense, neck)?;
    let _ = detection_loss(
        raw.clone(),
        &paramend::encode_detection_targets(
            &record
                .boxes
                .iter()
                .map(|b| paramend::BoxTarget {
                    canvas_box: p.frame.forward(*b),
                    kind: BoxKind::Object,
                })
                .collect::<Vec<_>>(),
            &paramend::PreprocessGeometry {
                source_width: record.width,
                source_height: record.height,
                width: p.frame.extent[0] * 512 / c.canvas,
                height: p.frame.extent[1] * 512 / c.canvas,
                ratio: 512.0 / record.width.max(record.height) as f64,
            },
            c.canvas / 8,
            &device,
        )?,
        &DetectionConfig::default(),
    );
    let valid_cells = [p.frame.extent[1].div_ceil(8), p.frame.extent[0].div_ceil(8)];
    let proposals = decode_objects(raw, 0.0, c.nms_iou, valid_cells)?
        .into_iter()
        .filter(|b| b.kind == BoxKind::Object && !p.frame.in_padding(b.canvas_box))
        .filter(|b| {
            let restored = p.frame.restore(b.canvas_box);
            restored[2] > restored[0] && restored[3] > restored[1]
        })
        .collect::<Vec<_>>();

    let gt_coarse = record
        .boxes
        .iter()
        .map(|bbox| region_classifier::pool(&coarse_grid, side32, p.frame.forward(*bbox), valid))
        .collect::<Result<Vec<_>>>()?;
    let gt_probabilities = head.probabilities(&gt_coarse)?;
    let gt = record
        .boxes
        .iter()
        .enumerate()
        .map(|(index, bbox)| {
            let canvas_box = p.frame.forward(*bbox);
            let best = gt_probabilities[index]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .context("empty class probabilities")?;
            Ok(json!({
                "box": canvas_box,
                "original_box": bbox,
                "class_id": record.class_ids[index],
                "predicted_class_id": best.0,
                "class_probability": best.1,
                "class_probabilities": gt_probabilities[index],
                "coarse": gt_coarse[index],
                "fine16": fine(&fine16_grid, side16, 256, canvas_box, valid)?,
                "fine8": fine(&fine8_grid, side8, 128, canvas_box, valid)?,
                "center16": center(&fine16_grid, side16, 256, canvas_box, valid),
            }))
        })
        .collect::<Result<Vec<_>>>()?;

    let coarse_rows = proposals
        .iter()
        .map(|b| region_classifier::pool(&coarse_grid, side32, b.canvas_box, valid))
        .collect::<Result<Vec<_>>>()?;
    let probabilities = head.probabilities(&coarse_rows)?;
    let proposal_rows = proposals
        .iter()
        .enumerate()
        .map(|(index, b)| {
            let canvas_box = b.canvas_box;
            let restored = p.frame.restore(canvas_box);
            let best = probabilities[index]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .context("empty class probabilities")?;
            Ok(json!({
                "box": canvas_box,
                "original_box": restored,
                "objectness": b.score,
                "cell": b.cell,
                "class_id": best.0,
                "class_probability": best.1,
                "class_probabilities": probabilities[index],
                "coarse": coarse_rows[index],
                "fine16": fine(&fine16_grid, side16, 256, canvas_box, valid)?,
                "center16": center(&fine16_grid, side16, 256, canvas_box, valid),
            }))
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(json!({
        "id": record.id,
        "image": record.image,
        "source": [record.width, record.height],
        "extent": p.frame.extent,
        "valid": valid,
        "gt": gt,
        "proposals": proposal_rows,
    }))
}
