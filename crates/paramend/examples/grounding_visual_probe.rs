//! Bounded trained-auxiliary visual control on continuous reader features.
//!
//! Arguments: COMPOSED_MASTER SELECTED_WEIGHTS MANIFEST SAMPLE OUTPUT.
//! This diagnostic does not resume training or emulate the compact codec.
use anyhow::{Result, ensure};
use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Tensor, TensorData};
use paramend::{aux_sequence as aux, reader};
use std::path::Path;

type A = Autodiff<NdArray<f32>>;

fn file_hash(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    Ok(format!("{:x}", Sha256::digest(std::fs::read(path)?)))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 5,
        "expected MASTER WEIGHTS MANIFEST SAMPLE OUTPUT"
    );
    let output = Path::new(&args[4]);
    ensure!(!output.exists(), "output already exists");
    let device = Default::default();
    let reader = reader::ReaderParams::<A>::from_checkpoint(Path::new(&args[0]), &device)?;
    let weights = paramend::resume::load_model_weights(Path::new(&args[1]))?;
    let columns = aux::parameter_shapes()
        .into_iter()
        .map(|(name, shape)| {
            let value = weights
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
            ensure!(value.shape == shape, "shape differs for {name}");
            Ok(value.values.clone())
        })
        .collect::<Result<Vec<_>>>()?;
    let manifest = paramend::supervision::Manifest::load(Path::new(&args[2]))?;
    let record = manifest
        .records
        .iter()
        .find(|r| r.id == args[3])
        .ok_or_else(|| anyhow::anyhow!("sample absent"))?;
    ensure!(record.split != "test", "sealed sample refused");
    let text = record
        .texts
        .first()
        .ok_or_else(|| anyhow::anyhow!("no text"))?;
    let truth = text
        .text
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("no transcript"))?;
    let target = truth
        .chars()
        .map(|c| {
            paramend::ocr_pipeline::MIRAGE_CHARSET
                .chars()
                .position(|x| x == c)
                .map(|i| (i + 1) as u32)
                .ok_or_else(|| anyhow::anyhow!("unsupported {c}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let image = image::open(&record.image)?.to_rgb8();
    let crop =
        paramend::ocr_pipeline::crop(image.as_raw(), record.size[0], record.size[1], text.bbox)?;
    let frames = crop.strip.width.div_ceil(4);
    ensure!(
        crop.strip.width <= reader::READER_WINDOW,
        "crop exceeds window"
    );
    let input = reader::window_input(&crop.strip, 0)?;
    let sequence = reader::reader_sequence(
        Tensor::<A, 4>::from_data(TensorData::new(input, [1, 3, 48, 320]), &device),
        &reader,
        false,
    )?;
    let row = aux::teacher_forcing_row(&target)?;
    let lengths = [row.len()];
    let mut cases = Vec::new();
    for condition in [aux::VisualCondition::Original, aux::VisualCondition::Blank] {
        // Rebuild graphs between backward calls. Host values are intentional here:
        // only the visual-input derivative is measured by this read-only probe.
        let visual =
            Tensor::<A, 3>::from_data(sequence.clone().into_data(), &device).require_grad();
        let decoder = aux::AuxDecoder::<A>::from_columns(columns.clone(), &device)?;
        let result = decoder.forward(
            visual.clone(),
            &[frames],
            std::slice::from_ref(&row),
            &lengths,
            condition,
        )?;
        let peak: Vec<f32> = result.visual_peak_mass.into_data().to_vec()?;
        let (loss, detail) =
            aux::aux_sequence_loss_graph(result.logits, std::slice::from_ref(&row), &lengths)?;
        let grads = loss.backward();
        let gradient = visual
            .grad(&grads)
            .map(|g| g.into_data().to_vec::<f32>())
            .transpose()?;
        let l2 = gradient.map(|g| g.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt());
        cases.push(
            serde_json::json!({"condition":condition,"loss":detail.mean,"peak_attention":peak,
                                     "visual_gradient_l2":l2}),
        );
    }
    let report = serde_json::json!({"scope":"one reused training crop; continuous composed reader features; trained auxiliary checkpoint; no quality claim",
        "sample":record.id,"truth":truth,"frames":frames,"cases":cases,
        "master_sha256":file_hash(Path::new(&args[0]))?,
        "weights_sha256":file_hash(Path::new(&args[1]))?});
    use std::io::Write;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?
        .write_all(&serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
