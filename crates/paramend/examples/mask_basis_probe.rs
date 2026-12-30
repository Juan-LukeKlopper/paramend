//! Export original fixed mask bases from verified native open-image features.
//! This diagnostic does not fit coefficients, update a model, or open test data.
use anyhow::{Context, Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::{
    mask,
    optim::{FlatTensor, ParamMap},
    supervision::Manifest,
};
use std::{fs, io::Write, path::Path};
type B = NdArray<f32>;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 5,
        "mask_basis_probe MODEL MANIFEST CACHE NEW_OUTPUT train|validation"
    );
    let split = &args[4];
    ensure!(
        ["train", "validation"].contains(&split.as_str()),
        "sealed or unknown split refused"
    );
    let manifest = Manifest::load(Path::new(&args[1]))?;
    let digest = |path: &Path| -> Result<String> {
        Ok(paramend::semantic::paramend_sha256(&fs::read(path)?))
    };
    let model_hash = digest(Path::new(&args[0]))?;
    let manifest_hash = digest(Path::new(&args[1]))?;
    let device = Default::default();
    let params = mask::MaskParams::<B>::from_checkpoint(Path::new(&args[0]), &device)?;
    let output = Path::new(&args[3]);
    fs::create_dir(output)?;
    let mut rows = Vec::new();
    for record in manifest.records.iter().filter(|r| r.split == *split) {
        let cache = Path::new(&args[2]);
        let metadata_path = cache.join(format!("{}.json", record.id));
        let meta: serde_json::Value = serde_json::from_slice(&fs::read(&metadata_path)?)?;
        let feature_path = cache.join(format!("{}.safetensors", record.id));
        ensure!(
            meta["model_sha256"] == model_hash
                && meta["manifest_sha256"] == manifest_hash
                && meta["image_sha256"] == record.image_sha256
                && meta["features_sha256"] == digest(&feature_path)?,
            "native feature identity differs"
        );
        let features = paramend::resume::load_model_weights(&feature_path)?;
        let d = features.get("D").context("D absent")?;
        let s4 = features.get("S4").context("S4 absent")?;
        ensure!(
            d.shape == [1, 128, 64, 64] && s4.shape == [1, 64, 128, 128],
            "native feature dimensions differ"
        );
        let h = meta["h"].as_u64().context("height absent")? as usize;
        let w = meta["w"].as_u64().context("width absent")? as usize;
        ensure!(
            (1..=512).contains(&h) && (1..=512).contains(&w),
            "invalid canvas extent"
        );
        let result = mask::masks(
            Tensor::<B, 4>::from_data(TensorData::new(d.values.clone(), [1, 128, 64, 64]), &device),
            Tensor::<B, 4>::from_data(
                TensorData::new(s4.values.clone(), [1, 64, 128, 128]),
                &device,
            ),
            paramend::encoder::spatial_mask(512, 512, h, w, 4, &device),
            paramend::encoder::spatial_mask(512, 512, h, w, 8, &device),
            &params,
        )?;
        let mut tensors = ParamMap::new();
        for (name, tensor) in [("proto", result.proto), ("coef", result.coef)] {
            let shape = tensor.dims().to_vec();
            let data = tensor.into_data();
            let values = data
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?
                .to_vec();
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite original mask basis"
            );
            tensors.insert(name.into(), FlatTensor::new(shape, values)?);
        }
        let path = output.join(format!("{}.safetensors", record.id));
        paramend::resume::save_model_weights(&tensors, &path)?;
        rows.push(
            serde_json::json!({"id":record.id,"group":record.group,"split":record.split,
            "features_sha256":meta["features_sha256"],"basis_sha256":digest(&path)?}),
        );
        eprintln!("native fixed mask basis {}", record.id);
    }
    ensure!(!rows.is_empty(), "empty native mask basis split");
    let mut receipt = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("receipt.json"))?;
    writeln!(
        receipt,
        "{}",
        serde_json::json!({"model_sha256":model_hash,"manifest_sha256":manifest_hash,
        "source_sha256":env!("PARAMEND_SOURCE_SHA256"),"probe_source_sha256":paramend::semantic::paramend_sha256(include_bytes!("mask_basis_probe.rs")),
        "prototype_count":32,"prototype_grid":[128,128],"coefficient_grid":[64,64],"split":split,"rows":rows,
        "scope":"maintained original mask head on verified native features; fixed FP32 basis; no fitted coefficients or packed-runtime claim"})
    )?;
    Ok(())
}
