//! Capture one original frozen-source detection step and independent deployment bridge.
//! Usage: compact_learning_probe CONFIG SAMPLE NEW_DIRECTORY
use anyhow::{Context, Result, ensure};
use paramend::deployment_eval::{BoxModel, ModelSource, Policy};
use std::{fs, io::Write, path::Path};
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 3,
        "usage: compact_learning_probe CONFIG SAMPLE NEW_DIRECTORY"
    );
    let config = Path::new(&args[0]);
    let output = Path::new(&args[2]);
    paramend::training::diagnose_learning(config, &args[1], output)?;
    let c = paramend::training::Config::load(config)?;
    let manifest = paramend::training::validate_dataset(&c)?;
    let record = manifest
        .records
        .iter()
        .find(|r| r.id == args[1])
        .context("sample absent")?;
    let rgb = image::open(c.dataset_root.join(&record.image))?.to_rgb8();
    let model = BoxModel::load(&ModelSource {
        kind: if c.checkpoint_format == "compact" {
            "compact"
        } else {
            "dense"
        }
        .into(),
        path: c.checkpoint,
        sha256: c.checkpoint_sha256,
        composition: None,
    })?;
    let result = model.infer(
        rgb.as_raw(),
        [record.width, record.height],
        &Policy {
            canvas: c.canvas,
            task: "object".into(),
            decoder: "valid".into(),
            confidence: 0.,
            nms_iou: c.nms_iou,
            max_predictions: None,
            retain_arrays: true,
        },
    )?;
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output.join("deployment-bridge.json"))?;
    serde_json::to_writer_pretty(&mut file, &result)?;
    file.write_all(b"\n")?;
    Ok(())
}
