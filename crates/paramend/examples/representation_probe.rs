//! Measure original shared-scale representation drift on hash-checked images.
use anyhow::{Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::{
    encoder::{Encoder, TrainableGroups, spatial_mask},
    neck, resume,
    supervision::Manifest,
};
use std::{fs, time::Instant};
type B = NdArray<f32>;
fn file_hash(path: &std::path::Path) -> Result<String> {
    Ok(paramend::semantic::paramend_sha256(&fs::read(path)?))
}
fn values<const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(t.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}
fn compare(a: Vec<f32>, b: Vec<f32>) -> Result<serde_json::Value> {
    ensure!(
        a.len() == b.len() && a.iter().chain(&b).all(|v| v.is_finite()),
        "invalid features"
    );
    let aa = a.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let bb = b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let delta = a
        .iter()
        .zip(&b)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>();
    let dot = a
        .iter()
        .zip(&b)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum::<f64>();
    Ok(
        serde_json::json!({"values":a.len(),"l2_relative":(delta/aa.max(1e-30)).sqrt(),"cosine":dot/(aa*bb).sqrt().max(1e-30),"changed_bits":a.iter().zip(&b).filter(|(a,b)|a.to_bits()!=b.to_bits()).count(),"max_absolute":a.iter().zip(&b).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max)}),
    )
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.first().is_some_and(|s| s == "--stages") {
        return stages(&a[1..]);
    }
    ensure!(
        a.len() == 4 || a.len() == 5,
        "representation_probe MODEL SELECTED MANIFEST OUTPUT [SPLIT]"
    );
    let split = a.get(4).map_or("train", String::as_str);
    ensure!(
        ["train", "validation", "test"].contains(&split),
        "invalid split"
    );
    let m = Manifest::load(a[2].as_ref())?;
    let selected = resume::load_model_weights(a[1].as_ref())?;
    ensure!(
        !selected.is_empty()
            && selected
                .iter()
                .all(|(n, p)| (n == "enc_norm/scale" && p.shape == [512])
                    || (n == "dense/fine/kernel" && p.shape == [128, 128])),
        "probe supports original shared encoder scale and verified fine projection only"
    );
    ensure!(!std::path::Path::new(&a[3]).exists(), "output exists");
    let original = Encoder::<B>::from_checkpoint(
        a[0].as_ref(),
        &Default::default(),
        TrainableGroups { prefixes: vec![] },
    )?;
    let mut adapted = Encoder::<B>::from_checkpoint(
        a[0].as_ref(),
        &Default::default(),
        TrainableGroups { prefixes: vec![] },
    )?;
    if let Some(p) = selected.get("enc_norm/scale") {
        adapted.weights.insert(
            "enc_norm/scale".into(),
            Tensor::from_data(
                TensorData::new(p.values.clone(), [512]),
                &Default::default(),
            ),
        );
    }
    let neck = neck::NeckParams::<B>::from_bytes(&fs::read(&a[0])?, &Default::default())?;
    let mut adapted_neck =
        neck::NeckParams::<B>::from_bytes(&fs::read(&a[0])?, &Default::default())?;
    if let Some(p) = selected.get("dense/fine/kernel") {
        adapted_neck.project[2] = Tensor::from_data(
            TensorData::new(p.values.clone(), [128, 128]),
            &Default::default(),
        );
    }
    let mut groups = std::collections::BTreeSet::new();
    let mut rows = Vec::new();
    for record in m.records.iter().filter(|r| r.split == split) {
        if !groups.insert(&record.group) {
            continue;
        }
        let start = Instant::now();
        let im = image::open(&record.image)?.to_rgb8();
        let input = paramend::preprocess_letterbox(
            paramend::PreprocessMode::Rgb,
            im.as_raw(),
            record.size,
        )?;
        let (h, w) = (input.geometry.height, input.geometry.width);
        let x = Tensor::from_data(
            TensorData::new(input.data, input.shape),
            &Default::default(),
        );
        let f = original.forward_perception(x.clone(), h, w)?;
        let g = adapted.forward_perception(x, h, w)?;
        let d = neck::neck(
            f.encoded.clone(),
            f.s16,
            f.s8,
            spatial_mask(512, 512, h, w, 16, &Default::default()),
            spatial_mask(512, 512, h, w, 8, &Default::default()),
            &neck,
        )?;
        let e = neck::neck(
            g.encoded.clone(),
            g.s16,
            g.s8,
            spatial_mask(512, 512, h, w, 16, &Default::default()),
            spatial_mask(512, 512, h, w, 8, &Default::default()),
            &adapted_neck,
        )?;
        rows.push(serde_json::json!({"id":record.id,"group":record.group,"encoder":compare(values(f.encoded)?,values(g.encoded)?)?,"neck":compare(values(d)?,values(e)?)?,"stride4":compare(values(f.s4)?,values(g.s4)?)?,"seconds":start.elapsed().as_secs_f64()}));
    }
    fs::write(
        &a[3],
        serde_json::to_vec_pretty(
            &serde_json::json!({"origin_sha256":file_hash(a[0].as_ref())?,"selected_sha256":file_hash(a[1].as_ref())?,"manifest_sha256":file_hash(a[2].as_ref())?,"images":rows,"scope":"one first manifest image per group in requested split; original body/skips; selected encoder scale and/or fine neck projection; descriptive drift, not forgetting quality"}),
        )?,
    )?;
    Ok(())
}

// This mode records the existing operators, not a second encoder implementation.
fn stages(a: &[String]) -> Result<()> {
    use burn::tensor::activation;
    use paramend::optim::{FlatTensor, ParamMap};
    use std::{path::Path, sync::Arc};
    ensure!(
        [4, 5].contains(&a.len()),
        "representation_probe --stages MODEL_OR_- ARCHIVE IMAGE NEW_DIRECTORY [PRECISION_POLICY]"
    );
    let output = Path::new(&a[3]);
    fs::create_dir(output)?;
    let source = if a[0] == "-" {
        let bytes: Arc<[u8]> = fs::read(&a[1])?.into();
        Some(Arc::new(if let Some(policy) = a.get(4) {
            let p: serde_json::Value = serde_json::from_slice(&fs::read(policy)?)?;
            ensure!(
                p["schema_version"] == 1 && p["kind"] == "restore_fp32",
                "invalid restoration policy"
            );
            paramend::compact::VisualWeights::restored(
                bytes,
                Path::new(
                    p["origin"]
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("origin absent"))?,
                ),
                &serde_json::from_value::<Vec<String>>(p["tensors"].clone())?,
            )?
        } else {
            paramend::compact::VisualWeights::new(bytes)?
        }))
    } else {
        ensure!(a.len() == 4, "FP32 does not accept restoration");
        None
    };
    let enc = if let Some(source) = &source {
        Encoder::<B>::from_compact(source.clone(), &Default::default())?
    } else {
        Encoder::<B>::from_checkpoint(
            Path::new(&a[0]),
            &Default::default(),
            TrainableGroups::default(),
        )?
    };
    let rgb = image::open(&a[2])?.to_rgb8();
    let input = paramend::preprocess_letterbox(
        paramend::PreprocessMode::Rgb,
        rgb.as_raw(),
        [rgb.width() as usize, rgb.height() as usize],
    )?;
    let (height, width) = (input.geometry.height, input.geometry.width);
    let mut arrays = ParamMap::new();
    arrays.insert(
        "decoded_rgb".into(),
        FlatTensor::new(
            vec![rgb.height() as usize, rgb.width() as usize, 3],
            rgb.as_raw().iter().map(|v| f32::from(*v)).collect(),
        )?,
    );
    arrays.insert(
        "canvas".into(),
        FlatTensor::new(input.shape.to_vec(), input.data.clone())?,
    );
    fn capture<const D: usize>(arrays: &mut ParamMap, name: &str, t: Tensor<B, D>) -> Result<()> {
        arrays.insert(name.into(), FlatTensor::new(t.dims().to_vec(), values(t)?)?);
        Ok(())
    }
    let t = Instant::now();
    let (stem, masks) = enc.stem_stages_from(
        Tensor::from_data(
            TensorData::new(input.data, input.shape),
            &Default::default(),
        ),
        height,
        width,
    )?;
    for (i, x) in stem.iter().enumerate() {
        capture(&mut arrays, &format!("stem_{i}"), x.clone())?;
    }
    let mut x = activation::silu(stem[4].clone());
    for i in 0..16 {
        x = paramend::encoder::body_block_observed(
            x,
            &enc.body_params(i),
            masks[4].clone(),
            paramend::WalshOrder::Sequency,
            i,
            enc.hconv_selector(),
            enc.dwconv_selector(),
            |stage, _, y| {
                if [0, 2, 7, 15].contains(&i) {
                    capture(&mut arrays, &format!("body_{i}_{stage}"), y.clone())?;
                }
                Ok(y)
            },
        )?;
    }
    let body = x.clone();
    let valid = Tensor::cat(
        vec![
            masks[4].clone().reshape([256]),
            Tensor::ones([4], &Default::default()),
        ],
        0,
    );
    let mut z = Tensor::cat(
        vec![
            x.reshape([1, 512, 256]).swap_dims(1, 2),
            enc.tensor::<2>("registers").unsqueeze(),
        ],
        1,
    );
    for i in 0..12 {
        z = enc.top_block(z, i, valid.clone(), 16, 16)?;
        capture(&mut arrays, &format!("top_{i}"), z.clone())?;
    }
    let encoded = enc.attention_from(body, masks[4].clone())?;
    capture(&mut arrays, "encoded", encoded.clone())?;
    let neckbytes = if let Some(source) = &source {
        source.component(
            neck::parameter_shapes()
                .into_iter()
                .map(|(n, s)| (n.into(), s)),
        )?
    } else {
        fs::read(&a[0])?
    };
    let neckp = neck::NeckParams::<B>::from_bytes(&neckbytes, &Default::default())?;
    let d = neck::neck(
        encoded,
        activation::silu(stem[3].clone()),
        activation::silu(stem[2].clone()),
        masks[3].clone(),
        masks[2].clone(),
        &neckp,
    )?;
    capture(&mut arrays, "neck", d.clone())?;
    capture(&mut arrays, "raw", neck::head(d, &neckp)?)?;
    capture(&mut arrays, "s4", activation::silu(stem[1].clone()))?;
    resume::save_model_weights(&arrays, &output.join("stages.safetensors"))?;
    let receipt = serde_json::json!({"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"probe_sha256":paramend::semantic::paramend_sha256(include_bytes!("representation_probe.rs")),"model_sha256":file_hash(Path::new(if source.is_some(){&a[1]}else{&a[0]}))?,"image_sha256":file_hash(Path::new(&a[2]))?,"policy_sha256":a.get(4).map(|p|file_hash(Path::new(p))).transpose()?,"restoration":source.as_ref().and_then(|s|s.restoration()),"arrays_sha256":file_hash(&output.join("stages.safetensors"))?,"seconds":t.elapsed().as_secs_f64(),"canvas_extent":[height,width],"scope":"original shared operators; body normalized/HConv/output anchors at0/2/7/15, all top outputs; no altered preprocessing"});
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output.join("receipt.json"))?;
    std::io::Write::write_all(&mut f, &serde_json::to_vec_pretty(&receipt)?)?;
    Ok(())
}
