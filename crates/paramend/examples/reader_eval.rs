//!
//! This is the reusable per-example prediction interface Primary A needs. It
//! loads one checkpoint, builds the original reader group, and reports raw
//! reference/hypothesis pairs plus the CTC loss for every feasible crop. It does
//! not train, does not score, and does not decide a threshold: the independent
//! Python analyser does that.
//!
//! Usage:
//!    --model <safetensors> --manifest <manifest.json> --split validation \
//!    --output <result.json> [--selected <state.json>]`

use burn::backend::NdArray;
use burn::tensor::{Tensor, TensorData};
use paramend::reader::{self, READER_CLASSES};
use paramend::supervision::Manifest;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// One required argument value. A missing value fails instead of panicking.
fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn value<T: serde::Serialize>(v: T) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::to_value(v)?)
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut manifest = None;
    let mut split = None;
    let mut output = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(arg(&mut args, "--model")?)),
            "--manifest" => manifest = Some(PathBuf::from(arg(&mut args, "--manifest")?)),
            "--split" => split = Some(arg(&mut args, "--split")?),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (model, manifest, split, output) = (
        model.ok_or_else(|| anyhow::anyhow!("--model"))?,
        manifest.ok_or_else(|| anyhow::anyhow!("--manifest"))?,
        split.ok_or_else(|| anyhow::anyhow!("--split"))?,
        output.ok_or_else(|| anyhow::anyhow!("--output"))?,
    );
    anyhow::ensure!(
        !output.exists(),
        "refusing to overwrite {}",
        output.display()
    );

    let device = Default::default();
    let params = reader::ReaderParams::<NdArray<f32>>::from_checkpoint(&model, &device)?;
    let m = Manifest::load(&manifest)?;
    let charset = paramend::ocr_pipeline::MIRAGE_CHARSET;
    let ids: BTreeMap<char, u32> = charset
        .chars()
        .enumerate()
        .map(|(i, c)| (c, i as u32 + 1))
        .collect();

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
                Tensor::<NdArray<f32>, 4>::from_data(
                    TensorData::new(input, [1, 3, 48, 320]),
                    &device,
                ),
                &params,
                false,
            )?;
            // `reader_frames` always emits the full 80-frame window; `frames` is
            // the crop's own sub-window used for decoding and feasibility, and
            // the CTC loss covers all 80 frames exactly as the trainer does.
            let flat: Vec<f32> = logits.clone().into_data().to_vec()?;
            let path =
                reader::argmax_frames(&flat[..frames * READER_CLASSES], frames, READER_CLASSES)?;
            let text_out = reader::ctc_text(&path, charset)?;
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
        "kind": "paramend-reader-eval",
        "model": model.display().to_string(),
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
    std::fs::write(&output, serde_json::to_vec_pretty(&out)?)?;
    println!("{}", serde_json::to_string_pretty(&out["summary"])?);
    let _ = value(0u8)?;
    Ok(())
}

fn edit_distance(reference: &str, hypothesis: &str) -> usize {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hypothesis.chars().collect();
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rc) in r.iter().enumerate() {
        // `cur[0]` is the cost of deleting the whole reference prefix.
        let mut cur = vec![i + 1];
        for (j, hc) in h.iter().enumerate() {
            // The three predecessor cells of d[i+1][j+1] are d[i][j+1] (deletion),
            // d[i+1][j] (insertion) and d[i][j] (diagonal). `prev` holds row i and
            // `cur` holds row i+1, so the deletion term reads `prev[j + 1]`.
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
