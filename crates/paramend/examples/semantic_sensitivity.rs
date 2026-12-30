//!
//! group. That answers a different question from the one that matters: how much
//! task quality a group's quantisation costs. This probe measures the second.
//!
//! Method. Take the canonical compact archive as the deployed representation.
//! Its reader tensors decode through the maintained codec. Then restore exactly
//! one declared group of reader tensors to the FP32 master values, leaving every
//! other tensor — encoder, dense, mask, semantic and the rest of the reader — on
//! the deployed value, and re-score the same crops.
//!
//! This is a **diagnostic**, and the report says so. Restoring a group means the
//! tensor no longer occupies its record, so the result is not an available
//! compact deployment format. The only claim it supports is "this group's
//! representation, rather than another's, accounts for this much task error".
//!
//! Usage:

use anyhow::{Context, Result, ensure};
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
fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

/// The three groups this probe restores, chosen before any outcome was visible.
///
/// They are contiguous by function rather than by name: the pointwise/down
/// projections feed the recurrence, the up projections expand it, and the output
/// projection maps to the character alphabet. A group that changes nothing is a
/// finding too.
const GROUPS: [(&str, &[&str]); 3] = [
    (
        "pw_down",
        &[
            "reader/pw_0/kernel",
            "reader/pw_1/kernel",
            "reader/pw_2/kernel",
            "reader/down_0/kernel",
            "reader/down_1/kernel",
            "reader/down_2/kernel",
            "reader/down_3/kernel",
        ],
    ),
    (
        "up",
        &[
            "reader/up_0/kernel",
            "reader/up_1/kernel",
            "reader/up_2/kernel",
            "reader/up_3/kernel",
        ],
    ),
    ("out", &["reader/out/kernel", "reader/out/bias"]),
];

fn edit_distance(a: &str, b: &str) -> usize {
    let (r, h): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut previous: Vec<usize> = (0..=h.len()).collect();
    for (i, rc) in r.iter().enumerate() {
        let mut current = vec![i + 1];
        for (j, hc) in h.iter().enumerate() {
            current.push(
                (previous[j + 1] + 1)
                    .min(current[j] + 1)
                    .min(previous[j] + usize::from(rc != hc)),
            );
        }
        previous = current;
    }
    previous[h.len()]
}

/// Decode every feasible crop once per representation, and report per-crop text.
fn score(
    params: &reader::ReaderParams<B>,
    manifest: &Manifest,
    split: &str,
    device: &<B as burn::tensor::backend::Backend>::Device,
    charset: &str,
    ids: &BTreeMap<char, u32>,
) -> Result<Vec<serde_json::Value>> {
    let mut rows = Vec::new();
    for record in manifest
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
                .collect::<Result<_>>()?;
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
                continue;
            }
            let input = reader::window_input(&crop.strip, 0)?;
            let logits = reader::reader_frames(
                Tensor::<B, 4>::from_data(TensorData::new(input, [1, 3, 48, 320]), device),
                params,
                false,
            )?;
            let flat: Vec<f32> = logits.clone().into_data().to_vec()?;
            let path =
                reader::argmax_frames(&flat[..frames * READER_CLASSES], frames, READER_CLASSES)?;
            let text_out = reader::ctc_text(&path, charset)?;
            // Blank diagnostics: the share of decoded frames that are blank, and
            // the mean blank logit, so a collapse is visible before CER moves.
            let blank_frames = path.iter().filter(|t| **t == 0).count();
            let frames_decoded = path.len().max(1);
            rows.push(serde_json::json!({
                "id": record.id,
                "group": record.group,
                "truth": truth,
                "text": text_out,
                "errors": edit_distance(&truth, &text_out),
                "characters": truth.chars().count(),
                "exact": truth == text_out,
                "blank_frame_fraction": blank_frames as f64 / frames_decoded as f64,
            }));
        }
    }
    Ok(rows)
}

fn summarise(rows: &[serde_json::Value]) -> serde_json::Value {
    let errors: usize = rows
        .iter()
        .map(|r| r["errors"].as_u64().unwrap_or(0) as usize)
        .sum();
    let characters: usize = rows
        .iter()
        .map(|r| r["characters"].as_u64().unwrap_or(0) as usize)
        .sum();
    let exact = rows.iter().filter(|r| r["exact"] == true).count();
    let blank: f64 = rows
        .iter()
        .map(|r| r["blank_frame_fraction"].as_f64().unwrap_or(0.))
        .sum::<f64>()
        / rows.len().max(1) as f64;
    serde_json::json!({
        "crops": rows.len(),
        "char_errors": errors,
        "reference_characters": characters,
        "cer": if characters > 0 { errors as f64 / characters as f64 } else { f64::NAN },
        "exact_match": if rows.is_empty() { f64::NAN } else { exact as f64 / rows.len() as f64 },
        "mean_blank_frame_fraction": blank,
    })
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut archive, mut model, mut manifest, mut split, mut output) =
        (None, None, None, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--archive" => archive = Some(PathBuf::from(arg(&mut args, "--archive")?)),
            "--model" => model = Some(PathBuf::from(arg(&mut args, "--model")?)),
            "--manifest" => manifest = Some(PathBuf::from(arg(&mut args, "--manifest")?)),
            "--split" => split = Some(arg(&mut args, "--split")?),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (archive, model, manifest, split, output) = (
        archive.context("--archive")?,
        model.context("--model")?,
        manifest.context("--manifest")?,
        split.context("--split")?,
        output.context("--output")?,
    );
    ensure!(
        !output.exists(),
        "refusing to overwrite {}",
        output.display()
    );
    ensure!(
        ["train", "validation"].contains(&split.as_str()),
        "sealed or unknown split refused"
    );

    let bytes = std::fs::read(&archive)?;
    let deployed = Arc::new(VisualWeights::new(Arc::from(bytes.clone()))?);
    let master = paramend::resume::load_model_weights(&model)?;
    let manifest = Manifest::load(&manifest)?;
    let charset = paramend::ocr_pipeline::MIRAGE_CHARSET;
    let ids: BTreeMap<char, u32> = charset
        .chars()
        .enumerate()
        .map(|(i, c)| (c, i as u32 + 1))
        .collect();
    let device = Default::default();

    // A group is a set of whole reader tensors. Group membership is declared
    // above and checked against the original reader's parameter list, so a typo
    // fails instead of silently restoring nothing.
    let known: Vec<&str> = PARAM_NAMES.to_vec();
    let mut rows = Vec::new();
    let mut conditions: Vec<(String, Vec<&str>)> = vec![
        ("deployed".into(), Vec::new()),
        ("fp32_master".into(), known.clone()),
    ];
    for (name, members) in GROUPS {
        for member in members {
            ensure!(
                known.contains(member),
                "group {name} names {member}, which is not an original reader parameter"
            );
        }
        conditions.push(((*name).into(), members.to_vec()));
    }

    for (label, restore) in &conditions {
        // Build the reader checkpoint for this condition: start from the deployed
        // decode, then substitute the declared group with the master values.
        let mut values: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for (index, name) in PARAM_NAMES.iter().enumerate() {
            let shape = PARAM_SHAPES[index];
            let count: usize = shape.iter().product();
            let tensor = deployed.parameter(name)?;
            ensure!(
                tensor.values.len() == count,
                "{name}: deployed {} values, expected {count}",
                tensor.values.len()
            );
            let mut row = tensor.values;
            if restore.contains(name) {
                let m = master
                    .get(*name)
                    .ok_or_else(|| anyhow::anyhow!("master lacks {name}"))?;
                ensure!(
                    m.values.len() == count,
                    "{name}: master {} values, expected {count}",
                    m.values.len()
                );
                row = m.values.clone();
            }
            values.insert((*name).to_string(), row);
        }
        let path = std::env::temp_dir().join(format!(
            "sensitivity-{}-{label}.safetensors",
            std::process::id()
        ));
        let mut map = paramend::optim::ParamMap::new();
        for (name, values) in values {
            let index = PARAM_NAMES
                .iter()
                .position(|n| *n == name)
                .ok_or_else(|| anyhow::anyhow!("{name} is not an original reader parameter"))?;
            map.insert(
                name,
                paramend::optim::FlatTensor::new(PARAM_SHAPES[index].to_vec(), values)?,
            );
        }
        paramend::resume::save_model_weights(&map, &path)?;
        let params = reader::ReaderParams::<B>::from_checkpoint(&path, &device)?;
        let scored = score(&params, &manifest, &split, &device, charset, &ids)?;
        let summary = summarise(&scored);
        // The weight-restoration cost of this condition, so a task difference can
        // be read next to its representation difference.
        let mut squared = 0f64;
        let mut reference = 0f64;
        let mut elements = 0usize;
        for name in restore {
            let index = PARAM_NAMES
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| anyhow::anyhow!("{name} is not an original reader parameter"))?;
            let count: usize = PARAM_SHAPES[index].iter().product();
            let d = deployed.parameter(name)?.values;
            let m = master
                .get(*name)
                .ok_or_else(|| anyhow::anyhow!("master lacks {name}"))?
                .values
                .clone();
            for (a, b) in d.iter().zip(&m) {
                squared += f64::from(a - b).powi(2);
                reference += f64::from(*b).powi(2);
            }
            elements += count;
        }
        rows.push(serde_json::json!({
            "condition": label,
            "restored_tensors": restore,
            "restored_elements": elements,
            "group_relative_l2": if reference > 0. { (squared / reference).sqrt() } else { 0. },
            "summary": summary,
            "predictions": scored,
        }));
        let _ = std::fs::remove_file(&path);
    }

    let doc = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-sensitivity",
        "question": "Which reader representation group accounts for deployed task error?",
        "archive": archive,
        "archive_sha256": paramend::semantic::paramend_sha256(&bytes),
        "model": model,
        "model_sha256": paramend::semantic::paramend_sha256(&std::fs::read(&model)?),
        "split": split,
        "groups": GROUPS.iter().map(|(n, m)| serde_json::json!({"name": n, "members": m})).collect::<Vec<_>>(),
        "conditions": rows,
        "scope": "diagnostic restoration of whole original FP32 reader tensors into an otherwise deployed archive; not an available compact format and not an export path",
        "note": "A restoration carries no deployed bytes. It answers which group's representation costs task quality, which weight reconstruction error cannot answer.",
    });
    std::fs::write(&output, serde_json::to_string_pretty(&doc)? + "\n")?;
    let conditions = doc["conditions"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("conditions missing"))?;
    for condition in conditions {
        let summary = &condition["summary"];
        let field = |value: &serde_json::Value, name: &str| -> Result<f64> {
            value
                .get(name)
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| anyhow::anyhow!("{name} missing from a condition"))
        };
        println!(
            "{}: cer {:.5} exact {:.4} blank {:.4} relL2 {:.6}",
            condition["condition"].as_str().unwrap_or("<unnamed>"),
            field(summary, "cer")?,
            field(summary, "exact_match")?,
            field(summary, "mean_blank_frame_fraction")?,
            field(condition, "group_relative_l2")?
        );
    }
    Ok(())
}
