//! Emit native crop inputs and reader logits for independent deployment checks.
use anyhow::{Context, Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::{
    ocr_pipeline::{MIRAGE_CHARSET, OcrPipeline, crop, crop_window},
    reader,
};
use serde_json::json;
use std::{fs, path::PathBuf};
fn main() -> Result<()> {
    let args = std::env::args()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let model = args
        .first()
        .context("usage: ocr_reader_check MODEL IMAGE OUTPUT")?;
    let image = image::open(args.get(1).context("image required")?)?.to_rgb8();
    let output = args.get(2).context("output required")?;
    fs::create_dir_all(output)?;
    let params = reader::ReaderParams::<NdArray<f32>>::from_checkpoint(model, &Default::default())?;
    let pipeline = OcrPipeline::new(params.clone(), MIRAGE_CHARSET);
    ensure!(
        args.len() <= 4 && args.get(3).is_none_or(|v| v == "--flush-reader-subnormals"),
        "unknown reader check argument"
    );
    let (pipeline, changed) = if args.len() == 4 {
        pipeline.with_subnormal_weights_flushed()?
    } else {
        (pipeline, 0)
    };
    let params = pipeline.params().clone();
    fs::write(
        output.join("numeric-contract.json"),
        serde_json::to_vec_pretty(&json!({"reader_subnormal_weights_zeroed":changed}))?,
    )?;
    let mut rows = Vec::new();
    for (i, bbox) in [
        [299., 15., 433., 31.],
        [26., 190., 59., 211.],
        [130., 299., 617., 315.],
    ]
    .into_iter()
    .enumerate()
    {
        let crop = crop(
            image.as_raw(),
            image.width() as usize,
            image.height() as usize,
            bbox,
        )?;
        let input = crop_window(&crop.strip, 0)?;
        let logits = reader::reader_frames(
            Tensor::<NdArray<f32>, 4>::from_data(
                TensorData::new(input.clone(), [1, 3, 48, 320]),
                &Default::default(),
            ),
            &params,
            false,
        )?
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        fs::write(
            output.join(format!("input-{i}.bin")),
            input
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        fs::write(
            output.join(format!("logits-{i}.bin")),
            logits
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let reading = pipeline.read(
            image.as_raw(),
            image.width() as usize,
            image.height() as usize,
            bbox,
        )?;
        rows.push(json!({"index":i,"box":bbox,"strip_width":crop.strip.width,"text":reading.text.text,"frames":reading.text.frames}));
    }
    fs::write(
        output.join("reference.json"),
        serde_json::to_vec_pretty(&rows)?,
    )?;
    Ok(())
}
