//! Evaluate the native CPU reader from a `.cact` archive.
//!
//! reconstructed through the maintained `VisualWeights` decoder from the archive
//! itself. The loader decodes payloads into FP32 reader tensors. This measures
//! archive-loaded native execution, not an independent packed arithmetic kernel
//! or official Cactus execution. Both product types use the same reader graph.
//!
//! Usage:

use burn::backend::NdArray;
use burn::tensor::{Tensor, TensorData};
use paramend::compact::VisualWeights;
use paramend::reader::{self, PARAM_NAMES, PARAM_SHAPES, READER_CLASSES};
use paramend::supervision::Manifest;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

type B = NdArray<f32>;

/// One required argument value. A missing value fails instead of panicking.
fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut archive = None;
    let mut manifest = None;
    let mut split = None;
    let mut output = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--archive" => archive = Some(PathBuf::from(arg(&mut args, "--archive")?)),
            "--manifest" => manifest = Some(PathBuf::from(arg(&mut args, "--manifest")?)),
            "--split" => split = Some(arg(&mut args, "--split")?),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (archive, manifest, split, output) = (
        archive.ok_or_else(|| anyhow::anyhow!("--archive"))?,
        manifest.ok_or_else(|| anyhow::anyhow!("--manifest"))?,
        split.ok_or_else(|| anyhow::anyhow!("--split"))?,
        output.ok_or_else(|| anyhow::anyhow!("--output"))?,
    );
    anyhow::ensure!(
        !output.exists(),
        "refusing to overwrite {}",
        output.display()
    );

    let bytes = std::fs::read(&archive)?;
    // `VisualWeights::validated` accepts an adapted original-format archive, so a
    // trained reader export can be measured without claiming it is canonical.
    let weights = VisualWeights::adapted(Arc::from(bytes.clone()))?;
    let device = Default::default();
    let mut columns = Vec::with_capacity(PARAM_NAMES.len());
    for (name, shape) in PARAM_NAMES.iter().zip(PARAM_SHAPES) {
        let flat = weights.parameter(name)?;
        anyhow::ensure!(
            flat.shape == shape,
            "{name}: archive shape {:?} differs from {shape:?}",
            flat.shape
        );
        columns.push(flat.values);
    }
    let params = reader::ReaderParams::<B>::from_columns(columns, &device)?;
    let charset = paramend::ocr_pipeline::MIRAGE_CHARSET;
    let ids: BTreeMap<char, u32> = charset
        .chars()
        .enumerate()
        .map(|(i, c)| (c, i as u32 + 1))
        .collect();

    let m = Manifest::load(&manifest)?;
    let mut rows = Vec::new();
    let mut excluded = 0usize;
    let (mut errors, mut characters, mut exact, mut crops) = (0usize, 0usize, 0usize, 0usize);
    let started = std::time::Instant::now();
    for record in m
        .records
        .iter()
        .filter(|r| r.split == split && r.texts.iter().any(|t| t.text.is_some()))
    {
        let image = image::open(&record.image)?.to_rgb8();
        for text in record.texts.iter().filter(|t| t.text.is_some()) {
            let truth = text.text.clone().unwrap_or_default();
            let target: Vec<u32> = truth
                .chars()
                .map(|c| {
                    ids.get(&c)
                        .copied()
                        .ok_or_else(|| anyhow::anyhow!("unsupported {c:?}"))
                })
                .collect::<anyhow::Result<_>>()?;
            let crop = paramend::ocr_pipeline::crop(
                image.as_raw(),
                record.size[0],
                record.size[1],
                text.bbox,
            )?;
            let frames = crop.strip.width.div_ceil(4);
            if crop.strip.width > reader::READER_WINDOW
                || paramend::ctc::minimum_frames(&target) > frames
            {
                excluded += 1;
                continue;
            }
            let input = reader::window_input(&crop.strip, 0)?;
            let logits = reader::reader_frames(
                Tensor::<B, 4>::from_data(TensorData::new(input, [1, 3, 48, 320]), &device),
                &params,
                false,
            )?;
            let flat: Vec<f32> = logits.into_data().to_vec()?;
            let path =
                reader::argmax_frames(&flat[..frames * READER_CLASSES], frames, READER_CLASSES)?;
            let text_out = reader::ctc_text(&path, charset)?;
            let logits = Tensor::<B, 3>::from_data(
                TensorData::new(flat, [1, reader::READER_TOKENS, READER_CLASSES]),
                &device,
            );
            let targets = paramend::ctc::CtcTargets::from_rows(&[&target], &[frames])?;
            let (_, parts) = paramend::ctc::ctc_loss_graph(
                logits,
                &targets,
                paramend::ctc::CtcOptions::new()
                    .with_infeasibility(paramend::ctc::Infeasibility::Reject),
            )?;
            let e = edit_distance(&truth, &text_out);
            errors += e;
            characters += truth.chars().count();
            exact += usize::from(truth == text_out);
            crops += 1;
            rows.push(serde_json::json!({
                "id": record.id,
                "crop": text.id,
                "group": record.group,
                "truth": truth,
                "text": text_out,
                "edits": e,
                "ctc": parts.total,
                "frames": frames,
                "strip_width": crop.strip.width,
            }));
        }
    }
    anyhow::ensure!(crops > 0, "no feasible crops on split {split}");
    let out = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-packed-reader-eval",
        "archive": archive.display().to_string(),
        "model_sha256": paramend::semantic::paramend_sha256(&bytes),
        "archive_sha256": paramend::semantic::paramend_sha256(&bytes),
        "manifest_sha256": paramend::semantic::paramend_sha256(&std::fs::read(&manifest)?),
        "probe_source_sha256": paramend::semantic::paramend_sha256(include_bytes!("packed_reader_eval.rs")),
        "runtime": "native CPU reader; archive payloads decoded into FP32 tensors; no packed-kernel or official-runtime claim",
        "archive_bytes": bytes.len(),
        "manifest": manifest.display().to_string(),
        "split": split,
        "samples": crops,
        "excluded_infeasible": excluded,
        "seconds": started.elapsed().as_secs_f64(),
        "summary": {
            "cer": errors as f64 / characters as f64,
            "char_errors": errors,
            "reference_chars": characters,
            "exact_match": exact as f64 / crops as f64,
        },
        "predictions": rows,
    });
    use std::io::Write;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output)?
        .write_all(&serde_json::to_vec_pretty(&out)?)?;
    println!("{}", serde_json::to_string_pretty(&out["summary"])?);
    Ok(())
}

fn edit_distance(reference: &str, hypothesis: &str) -> usize {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hypothesis.chars().collect();
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rc) in r.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, hc) in h.iter().enumerate() {
            cur.push(
                (prev[j + 1] + 1)
                    .min(cur[j] + 1)
                    .min(prev[j] + usize::from(rc != hc)),
            );
        }
        prev = cur;
    }
    prev[h.len()]
}
