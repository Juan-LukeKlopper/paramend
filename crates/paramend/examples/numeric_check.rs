//! One-image numeric diagnostic. Forward-only NdArray, no model update.
use anyhow::{Context, Result};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::{
    Encoder, NeckParams, TrainableGroups, mirage_detection_head, mirage_neck, spatial_mask,
};
use std::path::Path;
fn save<const D: usize>(out: &Path, name: &str, t: Tensor<NdArray<f32>, D>) -> Result<()> {
    let d = t.into_data();
    let v = d.as_slice::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    std::fs::write(
        out.join(format!("{name}.bin")),
        v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    Ok(())
}
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let c = paramend::training::Config::load(Path::new(&a[0]))?;
    let out = Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    let im = image::open(&a[2])?.to_rgb8();
    let p = paramend::pipeline::letterbox_at(
        c.canvas,
        im.as_raw(),
        [im.width() as usize, im.height() as usize],
    )?;
    let input = Tensor::from_data(TensorData::new(p.data, p.shape), &Default::default());
    save(out, "input", input.clone())?;
    let encoder = Encoder::<NdArray<f32>>::from_checkpoint(
        &c.checkpoint,
        &Default::default(),
        TrainableGroups::default(),
    )?;
    let (e, s16, s8) = encoder.forward_dense(input, p.frame.extent[1], p.frame.extent[0])?;
    save(out, "E", e.clone())?;
    save(out, "S16", s16.clone())?;
    save(out, "S8", s8.clone())?;
    let neck = NeckParams::<NdArray<f32>>::from_checkpoint(Path::new(&a[1]), &Default::default())?;
    let dense = mirage_neck(
        e,
        s16,
        s8,
        spatial_mask(
            c.canvas,
            c.canvas,
            p.frame.extent[1],
            p.frame.extent[0],
            16,
            &Default::default(),
        ),
        spatial_mask(
            c.canvas,
            c.canvas,
            p.frame.extent[1],
            p.frame.extent[0],
            8,
            &Default::default(),
        ),
        &neck,
    )?;
    save(out, "dense", dense.clone())?;
    save(out, "raw", mirage_detection_head(dense, &neck)?)?;
    println!("{}", p.frame.extent.first().context("extent")?);
    Ok(())
}
