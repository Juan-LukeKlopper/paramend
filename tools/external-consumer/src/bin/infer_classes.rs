//! External consumer of the public named-detection API. Decode images in the caller.
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        a.len() == 6,
        "usage: infer_classes CONFIG STATE RGB_FILE WIDTH HEIGHT CONFIDENCE"
    );
    let model = paramend::training::DetectionModel::load(Path::new(&a[0]), Path::new(&a[1]))?;
    let config = paramend::training::Config::load(Path::new(&a[0]))?;
    let predictions = model.infer(
        &fs::read(&a[2])?,
        [a[3].parse()?, a[4].parse()?],
        a[5].parse()?,
    )?;
    ensure!(
        !predictions.is_empty(),
        "nonempty predictions required for this consumer proof"
    );
    for p in predictions {
        let name = config
            .classes
            .get(p.class_id)
            .context("class ID outside mapping")?;
        ensure!(name == &p.class_name, "class-name alignment");
        println!(
            "class_id={} name={} confidence={} bbox={:?}",
            p.class_id, p.class_name, p.confidence, p.bbox
        );
    }
    Ok(())
}
