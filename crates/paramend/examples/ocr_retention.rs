//! Measure inherited object localization before and after text specialization on fixed labels.
use anyhow::{Context, Result, ensure};
use burn::backend::NdArray;
use paramend::{
    BoxKind, Detector, InferConfig,
    training::{Config, Manifest},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};
fn main() -> Result<()> {
    let args = std::env::args()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let c = Config::load(
        args.first()
            .context("usage: ocr_retention CONFIG COMPOSED OUTPUT")?,
    )?;
    let adapted = args.get(1).context("composed checkpoint required")?;
    let output = args.get(2).context("output required")?;
    let m: Manifest = serde_json::from_slice(&fs::read(&c.manifest)?)?;
    let mut result = Vec::new();
    for model in [&c.checkpoint, adapted] {
        let detector = Detector::<NdArray<f32>>::from_checkpoint(model, Default::default())?;
        let mut rows = Vec::new();
        for r in m
            .records
            .iter()
            .filter(|r| r.split == c.validation_split)
            .take(8)
        {
            let bytes = fs::read(c.dataset_root.join(&r.image))?;
            ensure!(
                hex::encode(Sha256::digest(&bytes)) == r.sha256,
                "retention image hash mismatch"
            );
            let image = image::load_from_memory(&bytes)?.to_rgb8();
            let prediction = detector.infer(
                image.as_raw(),
                [r.width, r.height],
                &InferConfig {
                    canvas: 512,
                    confidence: 0.05,
                    nms_iou: 0.5,
                },
            )?;
            rows.push(json!({"id":r.id,"truth":r.boxes.iter().map(|b|json!({"box":b,"text":"object"})).collect::<Vec<_>>(),"known":[],"automatic_seconds":0,"automatic":{"regions":prediction.detections.iter().filter(|d|d.kind==BoxKind::Object && !d.in_padding).map(|d|json!({"box_px":d.bbox_xyxy_original,"text":"","detection_confidence":d.confidence})).collect::<Vec<_>>()}}));
        }
        result.push(
            json!({"model_sha256":hex::encode(Sha256::digest(fs::read(model)?)),"records":rows}),
        );
    }
    fs::write(
        output,
        serde_json::to_vec_pretty(
            &json!({"scope":"eight fixed annotated Oxford pet validation images; inherited raw object localization only; not class-aware or broad multi-task retention","models":result}),
        )?,
    )?;
    Ok(())
}
