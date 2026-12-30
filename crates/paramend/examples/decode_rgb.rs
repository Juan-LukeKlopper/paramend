//! Save native RGB as lossless PNG or packed `.rgb` plus dimension metadata.
//! This does not run a model or change image coordinates.
use anyhow::{Context, Result};
use std::path::PathBuf;
fn main() -> Result<()> {
    let args = std::env::args()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let input = args.first().context("usage: decode_rgb INPUT OUTPUT.png")?;
    let output = args.get(1).context("output PNG path required")?;
    let image = image::open(input)?.to_rgb8();
    if output.extension().is_some_and(|ext| ext == "rgb") {
        std::fs::write(output, image.as_raw())?;
        std::fs::write(
            output.with_extension("json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "format":"rgb8-interleaved-row-major", "width":image.width(), "height":image.height(),
                "orientation":"stored raster; EXIF not applied", "bytes":image.as_raw().len()
            }))?,
        )?;
    } else {
        image.save_with_format(output, image::ImageFormat::Png)?;
    }
    Ok(())
}
