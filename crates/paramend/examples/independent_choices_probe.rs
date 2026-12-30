//! Controlled original-decoder scoring on the preserved failed species benchmark.
use anyhow::{Context, Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{Tensor, TensorData},
};
use paramend::{
    compact::{Archive, Vocabulary},
    perception::{DescribeOptions, Mirage},
    semantic_decoder::{Decoder, DecoderWeights},
    supervision::Manifest,
};
use std::{fs, io::Write, path::Path};
type B = NdArray<f32>;
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.get(4).is_some_and(|s| s == "manifest") {
        return manifest_choices(&a);
    }
    ensure!(
        [4, 5].contains(&a.len()),
        "independent_choices_probe MODEL ARCHIVE MANIFEST NEW_OUTPUT [balanced]"
    );
    let balanced = a.get(4).is_some_and(|s| s == "balanced");
    ensure!(a.len() == 4 || balanced, "unknown sample policy");
    let m = Manifest::load(Path::new(&a[2]))?;
    let model = Mirage::load(Path::new(&a[0]), Path::new(&a[1]))?;
    let bytes = fs::read(&a[1])?;
    let vocab = Vocabulary::from_archive(&Archive::parse(&bytes)?)?;
    let weights = DecoderWeights::<B>::from_bytes(&fs::read(&a[0])?, &Default::default())?;
    if m.schema_version == 2 {
        return region_controls(&a, &m, &model, &vocab, &weights);
    }
    let table = weights.tensors["embedding/embedding"]
        .clone()
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut context = vec![vocab.bos, vocab.id("<|en|>")?];
    context.extend(vocab.encode("? animal\nanimal=")?);
    let options = DescribeOptions {
        semantics: true,
        text: false,
        masks: false,
        max_tokens: 0,
        max_text: 0,
        trace: true,
        ..Default::default()
    };
    let mut memories = Vec::new();
    let mut counts = std::collections::BTreeMap::new();
    let selected = m
        .records
        .iter()
        .filter(|r| r.split == "validation")
        .filter(|r| {
            if !balanced {
                return true;
            }
            let Some(label) = r.answer.as_deref() else {
                return false;
            };
            if !["cat", "dog"].contains(&label) {
                return false;
            }
            let count = counts.entry(label.to_string()).or_insert(0usize);
            if *count >= 4 {
                return false;
            }
            *count += 1;
            true
        })
        .take(8)
        .collect::<Vec<_>>();
    ensure!(
        !balanced || (counts.get("cat") == Some(&4) && counts.get("dog") == Some(&4)),
        "balanced independent labels absent"
    );
    for r in selected {
        let image = image::open(&r.image)?.to_rgb8();
        let result = model.describe(image.as_raw(), r.size, &options)?;
        let trace = result.trace.context("trace absent")?;
        let allowed = vocab.generation_mask(
            &result
                .regions
                .iter()
                .map(|r| r.reference)
                .collect::<Vec<_>>(),
        )?;
        memories.push((
            r.id.clone(),
            r.answer.clone().context("label absent")?,
            trace.memory,
            trace.valid,
            allowed,
        ));
    }
    let blank = vec![0u8; 64 * 64 * 3];
    let blank_result = model.describe(&blank, [64, 64], &options)?;
    let blank_mask = vocab.generation_mask(
        &blank_result
            .regions
            .iter()
            .map(|r| r.reference)
            .collect::<Vec<_>>(),
    )?;
    let trace = blank_result.trace.context("blank trace absent")?;
    memories.push((
        "verified_uniform_blank".into(),
        "-".into(),
        trace.memory,
        trace.valid,
        blank_mask,
    ));
    let mut rows = Vec::new();
    for (i, (id, label, memory, valid, allowed)) in memories.iter().enumerate() {
        for control in [
            "correct",
            "wrong_image",
            "blank_memory",
            "corrupt_memory",
            "no_region_memory",
            "swap_region_features",
            "swap_reference_identities",
            "equivalent_wording",
        ] {
            let donor_id = if control == "wrong_image" {
                &memories
                    .iter()
                    .find(|x| x.1 != *label && (!balanced || x.1 != "-"))
                    .context("opposite animal donor absent")?
                    .0
            } else {
                id
            };
            let (mut memory, mut valid) = if control == "wrong_image" {
                let other = memories
                    .iter()
                    .find(|x| x.1 != *label && (!balanced || x.1 != "-"))
                    .context("opposite label absent")?;
                (other.2.clone(), other.3.clone())
            } else {
                (memory.clone(), valid.clone())
            };
            if control == "blank_memory" {
                memory.fill(0.);
            }
            if control == "corrupt_memory" {
                for (j, v) in memory.iter_mut().enumerate() {
                    *v = ((j * 31 + i) % 101) as f32 / 10.;
                }
            }
            if control == "no_region_memory" {
                memory.truncate(256 * 512);
                valid.truncate(256);
            }
            let references = (8203..8299).filter(|r| allowed[*r]).collect::<Vec<_>>();
            let mut context_used = context.clone();
            if control == "equivalent_wording" {
                context_used = vec![vocab.bos, vocab.id("<|en|>")?];
                context_used.extend(vocab.encode("? species\nspecies=")?);
            }
            if control == "swap_region_features" || control == "swap_reference_identities" {
                ensure!(
                    valid.len() == 256 + references.len(),
                    "reference row identity differs"
                );
                let old = memory.clone();
                for (j, &reference) in references.iter().enumerate() {
                    let donor = references.len() - 1 - j;
                    let other = references[donor];
                    for c in 0..512 {
                        memory[(256 + j) * 512 + c] = if control == "swap_region_features" {
                            old[(256 + donor) * 512 + c] - 512f32.sqrt() * table[other * 512 + c]
                                + 512f32.sqrt() * table[reference * 512 + c]
                        } else {
                            old[(256 + j) * 512 + c] - 512f32.sqrt() * table[reference * 512 + c]
                                + 512f32.sqrt() * table[other * 512 + c]
                        };
                    }
                }
            }
            let session = || {
                Decoder::new(
                    weights.clone(),
                    Tensor::from_data(
                        TensorData::new(memory.clone(), [valid.len(), 512]),
                        &Default::default(),
                    ),
                    &valid,
                )
            };
            let answers = vec!["cat".into(), "dog".into(), "-".into()];
            let scores = paramend::forms::independent_sequences(
                session()?,
                &vocab,
                &context_used,
                &answers,
                allowed,
            )?;
            let mut reversed = answers.clone();
            reversed.reverse();
            let reverse = paramend::forms::independent_sequences(
                session()?,
                &vocab,
                &context_used,
                &reversed,
                allowed,
            )?;
            for s in &scores {
                let other = reverse
                    .iter()
                    .find(|x| x.value == s.value)
                    .context("reverse absent")?;
                ensure!(
                    s.log_probability == other.log_probability,
                    "order changes independent score"
                );
            }
            let prediction = scores
                .iter()
                .max_by(|a, b| a.log_probability.total_cmp(&b.log_probability))
                .context("scores absent")?;
            rows.push(serde_json::json!({"visual_source":donor_id,"context":context_used,"region_swap_applied":references.len()>1 && control.starts_with("swap_"),"id":id,"label":label,"control":control,"prediction":prediction.value,"correct":prediction.value==*label,"scores":scores,"order_score_bits_equal":true,"memory":if control=="correct" {Some(memory.clone())} else {None},"valid":if control=="correct" {Some(valid.clone())} else {None},"allowed":if control=="correct" {Some(allowed.clone())} else {None}}));
        }
    }
    let mut out = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&a[3])?;
    writeln!(
        out,
        "{}",
        serde_json::json!({"sample_policy":if balanced {"four independently labeled cats and four dogs; real opposite-label animal donors"} else {"legacy first eight validation images; wrong donor may be the blank"},"probe_source_sha256":paramend::semantic::paramend_sha256(include_bytes!("independent_choices_probe.rs")),"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"scorer":"independent_sequence_v1","context":context,"scope":"paired validation diagnostics; blank memory retains geometry/reference availability; verified_uniform_blank is a separate actual blank image","manifest_sha256":paramend::semantic::paramend_sha256(&fs::read(&a[2])?),"rows":rows})
    )?;
    Ok(())
}

// Whole-image native execution is distinct from supplied-region supervision.
// Preserve the historical animal diagnostic above as its own invocation mode.
fn manifest_choices(a: &[String]) -> Result<()> {
    ensure!(
        a.len() == 5 || a.len() == 6,
        "MODEL_OR_DASH ARCHIVE MANIFEST NEW_OUTPUT manifest [RECEIPT]"
    );
    let m = Manifest::load(Path::new(&a[2]))?;
    ensure!(m.fields.len() == 1, "one bounded choice field required");
    ensure!(
        matches!(m.fields[0], paramend::forms::FormField::Choice { .. }),
        "choice field required"
    );
    ensure!(!Path::new(&a[3]).exists(), "output already exists");
    let model = if a[0] == "-" {
        if let Some(receipt) = a.get(5) {
            Mirage::load_compact_receipt(Path::new(&a[1]), Path::new(receipt))?
        } else {
            Mirage::load_compact(Path::new(&a[1]))?
        }
    } else {
        ensure!(a.len() == 5, "FP32 mode does not accept a compact receipt");
        Mirage::load(Path::new(&a[0]), Path::new(&a[1]))?
    };
    let mut rows = Vec::new();
    for record in m
        .records
        .iter()
        .filter(|r| r.split == "validation" && r.semantic_supervised())
    {
        let image = image::open(&record.image)?.to_rgb8();
        for reversed in [false, true] {
            let mut form = m.fields.clone();
            if reversed && let paramend::forms::FormField::Choice { choices, .. } = &mut form[0] {
                choices.reverse();
            }
            let options = DescribeOptions {
                form,
                masks: false,
                text: false,
                max_text: 0,
                max_tokens: 0,
                ..Default::default()
            };
            let result = model.describe(image.as_raw(), record.size, &options)?;
            ensure!(result.fields.len() == 1, "field contract differs");
            let prediction = result.fields[0].value.as_str().unwrap_or("-");
            rows.push(
                serde_json::json!({"id":record.id,"group":record.group,"target":record.answer,
                "choice_order":if reversed {"reversed"}else{"original"},"prediction":prediction,
                "correct":Some(prediction)==record.answer.as_deref(),"abstained":prediction=="-",
                "fields":result.fields,"regions":result.regions.len(),"seconds":result.seconds,
                "model_sha256":result.model_sha256,"archive_sha256":result.archive_sha256}),
            );
        }
    }
    let result = serde_json::json!({"source_sha256":env!("PARAMEND_SOURCE_SHA256"),
        "manifest_sha256":paramend::semantic::paramend_sha256(&fs::read(&a[2])?),"predictions":rows,
        "scope":"whole-image native original form scoring; detected regions; not supplied-region evaluation"});
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&a[3])?;
    serde_json::to_writer_pretty(&mut output, &result)?;
    output.write_all(b"\n")?;
    Ok(())
}

fn region_controls(
    a: &[String],
    m: &Manifest,
    model: &Mirage,
    vocab: &Vocabulary,
    weights: &DecoderWeights<B>,
) -> Result<()> {
    let source: serde_json::Value = serde_json::from_slice(&fs::read(&a[2])?)?;
    let ids = source["region_control_ids"]
        .as_array()
        .context("prespecified region_control_ids required")?;
    ensure!(!ids.is_empty() && ids.len() <= 8, "region control budget");
    let table = weights.tensors["embedding/embedding"]
        .clone()
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let options = DescribeOptions {
        semantics: true,
        text: false,
        masks: false,
        max_tokens: 0,
        max_text: 0,
        trace: true,
        ..Default::default()
    };
    let mut rows = Vec::new();
    for id in ids {
        let record = m
            .records
            .iter()
            .find(|r| r.id == id.as_str().unwrap_or(""))
            .context("unknown control image")?;
        ensure!(record.split != "test", "sealed test refused");
        let labels = source["records"]
            .as_array()
            .context("records absent")?
            .iter()
            .find(|r| r["id"] == *id)
            .context("source labels absent")?;
        let im = image::open(&record.image)?.to_rgb8();
        let result = model.describe(im.as_raw(), record.size, &options)?;
        let targets = record
            .instances
            .iter()
            .filter(|i| !i.crowd && !i.ignored)
            .map(|i| paramend::supervision::grounding::Target {
                id: i.id.clone(),
                bbox: i.bbox,
            })
            .collect::<Vec<_>>();
        let predictions = result
            .regions
            .iter()
            .map(|r| paramend::supervision::grounding::Prediction {
                reference: r.reference,
                bbox: r.box_pixels,
            })
            .collect::<Vec<_>>();
        let assignment =
            paramend::supervision::grounding::assign(&targets, &predictions, 0.5, 0.05)?;
        let known = assignment
            .matches
            .iter()
            .filter(|r| !r.ambiguous)
            .collect::<Vec<_>>();
        ensure!(known.len() >= 2, "multi-region coverage gate failed");
        let trace = result.trace.context("trace absent")?;
        let refs = result
            .regions
            .iter()
            .map(|r| r.reference)
            .collect::<Vec<_>>();
        for matched in &known {
            let instance = labels["instances"]
                .as_array()
                .context("instances absent")?
                .iter()
                .find(|i| i["id"] == matched.target)
                .context("publisher ID absent")?;
            let category = instance["category"]
                .as_str()
                .context("independent category absent")?;
            if labels["instances"]
                .as_array()
                .context("instances absent")?
                .iter()
                .filter(|i| i["category"] == category)
                .count()
                != 1
            {
                continue;
            }
            // The original box-field protocol after independently supplied text.
            // No class list, varying field name or slot rank enters the prompt.
            let mut prefix = vec![vocab.bos, vocab.id("<|en|>")?];
            prefix
                .extend(vocab.encode(&format!("? item$32; where@item\nitem={category}\nwhere="))?);
            for control in [
                "correct",
                "zero_memory",
                "swap_region_features",
                "swap_reference_identities",
            ] {
                let mut memory = trace.memory.clone();
                let old = memory.clone();
                if control == "zero_memory" {
                    memory.fill(0.);
                }
                if control.starts_with("swap_") {
                    for (j, &reference) in refs.iter().enumerate() {
                        let donor = refs.len() - 1 - j;
                        let other = refs[donor];
                        for c in 0..512 {
                            memory[(256 + j) * 512 + c] = if control == "swap_region_features" {
                                old[(256 + donor) * 512 + c]
                                    - 512f32.sqrt() * table[other * 512 + c]
                                    + 512f32.sqrt() * table[reference * 512 + c]
                            } else {
                                old[(256 + j) * 512 + c]
                                    - 512f32.sqrt() * table[reference * 512 + c]
                                    + 512f32.sqrt() * table[other * 512 + c]
                            };
                        }
                    }
                }
                let mut decoder = Decoder::new(
                    weights.clone(),
                    Tensor::from_data(
                        TensorData::new(memory, [trace.valid.len(), 512]),
                        &Default::default(),
                    ),
                    &trace.valid,
                )?;
                let mut logits = Vec::new();
                for &token in &prefix {
                    logits = decoder
                        .step(token)?
                        .into_data()
                        .to_vec::<f32>()
                        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                }
                let selected = refs
                    .iter()
                    .copied()
                    .max_by(|x, y| logits[*x].total_cmp(&logits[*y]))
                    .context("no reference")?;
                let other = refs
                    .iter()
                    .filter(|r| **r != matched.prediction)
                    .map(|r| logits[*r])
                    .fold(f32::NEG_INFINITY, f32::max);
                rows.push(serde_json::json!({"id":record.id,"instance_id":matched.target,"independent_category":category,"target_reference":matched.prediction,"control":control,"selected_reference":selected,"correct":selected==matched.prediction,"margin":logits[matched.prediction]-other,"references":refs,"reference_logits":refs.iter().map(|r|logits[*r]).collect::<Vec<_>>(),"prefix":prefix}));
            }
        }
    }
    ensure!(
        !rows.is_empty(),
        "no independently identified region queries"
    );
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&a[3])?;
    writeln!(
        file,
        "{}",
        serde_json::json!({"probe_source_sha256":paramend::semantic::paramend_sha256(include_bytes!("independent_choices_probe.rs")),"source_sha256":env!("PARAMEND_SOURCE_SHA256"),"manifest_sha256":paramend::semantic::paramend_sha256(&fs::read(&a[2])?),"scorer":"original box-field reference argmax after independently teacher-forced category text","scope":"conditional matched unambiguous unique-category regions; prior proposal-based image selection; post-normalization payload swaps retain reference embeddings; swaps include pooled geometry content; no population or capacity claim","rows":rows})
    )?;
    Ok(())
}
