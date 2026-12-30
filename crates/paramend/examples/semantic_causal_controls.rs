//!
//! label. That established only that a frozen teacher-forced decoder can express
//! either answer. It did not read image memory, did not use the deployed
//! generation mask, and did not execute incremental candidate ranking.
//!
//! This probe does what that one did not:
//!
//! 1. runs the real pipeline on a paired scene and captures the actual
//!    region-conditioned memory `[256+regions, 512]` from `PerceptionTrace`;
//! 2. scores every candidate through the maintained `forms::fill` path, which
//!    applies the real `Vocabulary::generation_mask`, a real incremental decoder
//!    session, and the real per-token masked log-probability;
//! 3. compares real memory against the opposite image's memory, a blank memory
//!    and the reversed candidate order;
//!
//! This probe does not optimise memory or validate gradients. Those prerequisites
//! require a separate experiment before any causal optimisation claim.
//!
//! A correct answer at blank memory is the decoder's prior and is reported as
//! such, never as a visual success.
//!
//! Usage:
//!       --split validation --output O [--max-pairs N]

use burn::backend::NdArray;
use burn::tensor::{Tensor, TensorData};
use paramend::compact::{Archive, Vocabulary};
use paramend::forms::{self, FormField};
use paramend::perception::{DescribeOptions, Mirage, Region};
use paramend::semantic_decoder::{Decoder, DecoderWeights};
use std::collections::BTreeMap;
use std::path::PathBuf;

type B = NdArray<f32>;

fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

/// Score every CHOICE candidate against one memory, through the deployed scorer.
///
/// `forms::fill` is the maintained path: the same prompt, terminator, candidate
/// list and generation mask the deployed runtime uses. It returns the candidate
/// log-probabilities and the selected value, so no scoring rule is reimplemented.
fn score(
    fp32: &[u8],
    memory: &Tensor<B, 2>,
    valid: &[bool],
    language: &str,
    fields: &[FormField],
    regions: &[Region],
    vocab: &Vocabulary,
) -> anyhow::Result<serde_json::Value> {
    let weights = DecoderWeights::<B>::from_bytes(fp32, &Default::default())?;
    let decoder = Decoder::new(weights, memory.clone(), valid)?;
    let filled = forms::fill(decoder, vocab, language, fields, regions)?;
    // Keep candidate token IDs and region references, as well as scores.
    Ok(serde_json::to_value(filled)?)
}

fn prompt_contract(
    vocab: &Vocabulary,
    language: &str,
    fields: &[FormField],
    regions: &[Region],
) -> anyhow::Result<serde_json::Value> {
    let prompt = forms::prompt(fields)?;
    let mut prefix = vec![vocab.bos, vocab.id(&format!("<|{language}|>"))?];
    prefix.extend(vocab.encode(&prompt)?);
    let mut scoring_prefix = prefix.clone();
    scoring_prefix.extend(vocab.encode(&format!("{}=", fields[0].name()))?);
    let references: Vec<_> = regions.iter().map(|region| region.reference).collect();
    let allowed = vocab.generation_mask(&references)?;
    Ok(serde_json::json!({
        "language": language,
        "fields": fields,
        "prompt": prompt,
        "request_prefix_tokens": prefix,
        "scoring_prefix_tokens": scoring_prefix,
        "region_references": references,
        "allowed_token_ids": allowed.iter().enumerate().filter_map(|(id, allowed)| allowed.then_some(id)).collect::<Vec<_>>(),
    }))
}

fn memory_tensor(values: &[f32]) -> anyhow::Result<Tensor<B, 2>> {
    anyhow::ensure!(
        !values.is_empty() && values.len().is_multiple_of(512),
        "invalid memory: {} values is not a multiple of 512",
        values.len()
    );
    anyhow::ensure!(
        values.iter().all(|value| value.is_finite()),
        "non-finite memory value"
    );
    Ok(Tensor::from_data(
        TensorData::new(values.to_vec(), [values.len() / 512, 512]),
        &Default::default(),
    ))
}

fn memory_norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut archive, mut manifest, mut split, mut output) =
        (None, None, None, None, None);
    let mut max_pairs = 6usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(arg(&mut args, "--model")?)),
            "--archive" => archive = Some(PathBuf::from(arg(&mut args, "--archive")?)),
            "--manifest" => manifest = Some(PathBuf::from(arg(&mut args, "--manifest")?)),
            "--split" => split = Some(arg(&mut args, "--split")?),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            "--max-pairs" => max_pairs = arg(&mut args, "--max-pairs")?.parse()?,
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (model, archive, manifest, split, output) = (
        model.ok_or_else(|| anyhow::anyhow!("--model"))?,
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

    let fp32 = std::fs::read(&model)?;
    let cact = std::fs::read(&archive)?;
    let m = paramend::supervision::Manifest::load(&manifest)?;
    anyhow::ensure!(
        m.fields.len() == 1,
        "this probe requires exactly one CHOICE field"
    );
    anyhow::ensure!(max_pairs > 0, "--max-pairs must be positive");
    let vocab = Vocabulary::from_archive(&Archive::parse(&cact)?)?;
    let (field_name, choices) = match m
        .fields
        .first()
        .ok_or_else(|| anyhow::anyhow!("manifest declares no field"))?
    {
        FormField::Choice { name, choices } => (name.clone(), choices.clone()),
        _ => anyhow::bail!("this probe requires one CHOICE field"),
    };
    anyhow::ensure!(
        choices.len() == 2 && choices[0] != choices[1],
        "this paired probe requires two distinct choices"
    );
    forms::prompt(&m.fields)?;
    let mirage = Mirage::load(&model, &archive)?;
    // Region memory is only constructed when a semantic request needs it. Asking
    // for the form makes the pipeline build the real memory through the real
    // region path, so the captured matrix is the one the deployed scorer reads.
    let options = DescribeOptions {
        semantics: false,
        masks: false,
        text: false,
        max_objects: 8,
        max_text: 0,
        trace: true,
        form: m.fields.clone(),
        ..Default::default()
    };

    let mut by_family: BTreeMap<String, Vec<&paramend::supervision::Record>> = BTreeMap::new();
    for record in m.records.iter().filter(|r| r.split == split) {
        by_family
            .entry(record.group.clone())
            .or_default()
            .push(record);
    }
    let first = choices.first().cloned().unwrap_or_default();
    let last = choices.last().cloned().unwrap_or_default();
    let mut pairs = Vec::new();
    for (family, records) in by_family {
        if pairs.len() >= max_pairs {
            break;
        }
        let primary = records
            .iter()
            .find(|r| r.answer.as_deref() == Some(first.as_str()));
        let secondary = records
            .iter()
            .find(|r| r.answer.as_deref() == Some(last.as_str()));
        let (Some(primary), Some(secondary)) = (primary, secondary) else {
            continue;
        };
        let mut captured = Vec::new();
        let mut memories = Vec::new();
        let mut captured_regions = Vec::new();
        for record in [primary, secondary] {
            let bytes = std::fs::read(&record.image)?;
            let rgb = image::load_from_memory(&bytes)?.to_rgb8();
            let result = mirage.describe(
                rgb.as_raw(),
                [rgb.width() as usize, rgb.height() as usize],
                &options,
            )?;
            let trace = result
                .trace
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("trace missing"))?;
            anyhow::ensure!(
                trace.memory.len() == (256 + result.regions.len()) * 512,
                "{}: memory does not match 256 encoder rows plus region rows",
                record.id
            );
            anyhow::ensure!(
                trace.valid.len() * 512 == trace.memory.len(),
                "{}: validity flags do not match memory rows",
                record.id
            );
            let direct = score(
                &fp32,
                &memory_tensor(&trace.memory)?,
                &trace.valid,
                &options.language,
                &m.fields,
                &result.regions,
                &vocab,
            )?;
            anyhow::ensure!(
                direct == serde_json::to_value(&result.fields)?,
                "{}: direct real-memory scores differ from deployed fields",
                record.id
            );
            captured.push(serde_json::json!({
                "id": record.id,
                "declared_answer": record.answer,
                "memory": trace.memory,
                "valid": trace.valid,
                "rows": trace.memory.len() / 512,
                "regions": result.regions,
                "image_size": result.size,
                "canvas_extent": trace.canvas_extent,
                "prompt_contract": prompt_contract(&vocab, &options.language, &m.fields, &result.regions)?,
                "deployed_fields": result.fields,
                "direct_real_scores_match": true,
                "memory_norm": memory_norm(&trace.memory),
                "norm_per_row": trace.memory.chunks_exact(512).map(memory_norm).collect::<Vec<_>>(),
            }));
            memories.push((trace.memory.clone(), trace.valid.clone()));
            captured_regions.push(result.regions.clone());
        }
        anyhow::ensure!(
            memories[0].0.len() == memories[1].0.len()
                && memories[0].1 == memories[1].1
                && captured[0]["image_size"] == captured[1]["image_size"]
                && captured[0]["canvas_extent"] == captured[1]["canvas_extent"]
                && captured_regions[0]
                    .iter()
                    .map(|r| r.reference)
                    .eq(captured_regions[1].iter().map(|r| r.reference)),
            "{family}: paired memories have incompatible geometry, validity or region references"
        );
        // Real memory, per image, in the original candidate order.
        let mut controls = Vec::new();
        for (index, (values, flags)) in memories.iter().enumerate() {
            let tensor = memory_tensor(values)?;
            let scored = score(
                &fp32,
                &tensor,
                flags,
                &options.language,
                &m.fields,
                &captured_regions[index],
                &vocab,
            )?;
            controls.push(serde_json::json!({
                "role": if index == 0 { "real_primary" } else { "real_secondary" },
                "memory_source": captured[index]["id"],
                "declared_answer": captured[index]["declared_answer"],
                "filled": scored,
            }));
        }
        // Swapped: each image's declared answer scored against the other memory.
        for (target, donor) in [(0usize, 1usize), (1, 0)] {
            let (values, flags) = &memories[donor];
            let tensor = memory_tensor(values)?;
            let scored = score(
                &fp32,
                &tensor,
                flags,
                &options.language,
                &m.fields,
                &captured_regions[donor],
                &vocab,
            )?;
            controls.push(serde_json::json!({
                "role": "swapped",
                "memory_source": captured[donor]["id"],
                "declared_answer": captured[target]["declared_answer"],
                "filled": scored,
            }));
        }
        // Blank memory: same geometry, all zeros. Isolates the prior.
        {
            let rows = memories[0].0.len() / 512;
            let blank = Tensor::<B, 2>::zeros([rows, 512], &Default::default());
            let flags = &memories[0].1;
            let scored = score(
                &fp32,
                &blank,
                flags,
                &options.language,
                &m.fields,
                &captured_regions[0],
                &vocab,
            )?;
            controls.push(serde_json::json!({
                "role": "blank_memory",
                "memory_source": null,
                "declared_answer": null,
                "filled": scored,
            }));
        }
        // Matched corruption control: the real memory with its row order reversed
        // and its values negated in the second half. Same norm and shape; this
        // transformation does not prove that all image information is removed.
        {
            let (values, flags) = &memories[0];
            let rows = values.len() / 512;
            let mut corrupted = values.clone();
            corrupted.reverse();
            for row in 0..rows {
                for column in 256..512 {
                    corrupted[row * 512 + column] = -corrupted[row * 512 + column];
                }
            }
            let tensor = memory_tensor(&corrupted)?;
            let scored = score(
                &fp32,
                &tensor,
                flags,
                &options.language,
                &m.fields,
                &captured_regions[0],
                &vocab,
            )?;
            controls.push(serde_json::json!({
                "role": "corrupted_memory",
                "memory_source": captured[0]["id"],
                "declared_answer": captured[0]["declared_answer"],
                "matched_norm": memory_norm(values),
                "corrupted_norm": memory_norm(&corrupted),
                "filled": scored,
            }));
        }
        // Reversed candidate order. `forms::fill` builds the candidate list from
        // the field, so the field itself is reversed here: the prompt names the
        // same field, and the candidate vector order is genuinely reversed rather
        // than the argmax traversal. The serialized prompt changes as well.
        {
            let mut reversed_fields = m.fields.clone();
            if let Some(FormField::Choice { choices, .. }) = reversed_fields.first_mut() {
                choices.reverse();
            }
            let (values, flags) = &memories[0];
            let tensor = memory_tensor(values)?;
            let scored = score(
                &fp32,
                &tensor,
                flags,
                &options.language,
                &reversed_fields,
                &captured_regions[0],
                &vocab,
            )?;
            let (values_b, flags_b) = &memories[1];
            let tensor_b = memory_tensor(values_b)?;
            let scored_b = score(
                &fp32,
                &tensor_b,
                flags_b,
                &options.language,
                &reversed_fields,
                &captured_regions[1],
                &vocab,
            )?;
            controls.push(serde_json::json!({
                "role": "reversed_candidate_order",
                "memory_source": captured[0]["id"],
                "declared_answer": captured[0]["declared_answer"],
                "filled": scored,
                "filled_secondary": scored_b,
                "prompt_contract_primary": prompt_contract(&vocab, &options.language, &reversed_fields, &captured_regions[0])?,
                "prompt_contract_secondary": prompt_contract(&vocab, &options.language, &reversed_fields, &captured_regions[1])?,
            }));
        }
        pairs.push(serde_json::json!({
            "family": family,
            "field": field_name,
            "choices": choices,
            "primary": captured[0],
            "secondary": captured[1],
            "controls": controls,
        }));
    }
    anyhow::ensure!(
        !pairs.is_empty(),
        "no compatible opposite-label pairs found in split {split}"
    );
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output)?;
    use std::io::Write;
    writeln!(
        out,
        "{}",
        serde_json::json!({
            "schema_version": 2,
            "kind": "paramend-semantic-causal",
            "probe_source_sha256": paramend::semantic::paramend_sha256(
                include_bytes!("semantic_causal_controls.rs")),
            "model_sha256": paramend::semantic::paramend_sha256(&fp32),
            "archive_sha256": paramend::semantic::paramend_sha256(&cact),
            "manifest_sha256": paramend::semantic::paramend_sha256(
                &std::fs::read(&manifest)?),
            "split": split,
            "scoring": "maintained forms::fill: real generation mask, incremental session, masked per-token log-probability",
            "candidate_order_control": "the CHOICE list and serialized prompt are reversed; candidate tokens are recorded",
            "scope": "real image memory and region-associated deployed candidate contract; direct real scores must match deployed fields. Blank-memory success is the prior. Gradients and bounded target optimisation are not executed",
            "pairs": pairs,
        })
    )?;
    Ok(())
}
