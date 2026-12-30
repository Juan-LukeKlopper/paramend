//!
//! The decoder is built once on an autodiff backend and never wrapped as a leaf.
//! The only differentiable quantity is the semantic memory matrix `M`, which the
//! deployed decoder consumes through `teacher_force(memory, valid, tokens, len)`.
//!
//! The question is narrow and restated in the output: does the frozen decoder
//! admit *some* memory, inside an explicit norm cap, that makes it answer the
//! paired visual question correctly? A success locates the failure above the
//! decoder. It does not show the encoder can produce such a memory.
//!
//! Usage:
//!       --pairs PAIRS.json --split validation --output O \
//!       [--steps 150] [--lr 0.02] [--norm-cap 5.0] [--max-pairs 6]

use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Tensor, TensorData, activation};
use paramend::compact::{Archive, Vocabulary};
use paramend::semantic_decoder::DecoderWeights;
use std::path::PathBuf;

type B = NdArray<f32>;
type A = Autodiff<B>;

fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut archive, mut manifest, mut pairs_path, mut split, mut output) =
        (None, None, None, None, None, None);
    let (mut steps, mut lr, mut norm_cap, mut max_pairs) = (150usize, 0.02f32, 5.0f32, 6usize);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(arg(&mut args, "--model")?)),
            "--archive" => archive = Some(PathBuf::from(arg(&mut args, "--archive")?)),
            "--manifest" => manifest = Some(PathBuf::from(arg(&mut args, "--manifest")?)),
            "--pairs" => pairs_path = Some(PathBuf::from(arg(&mut args, "--pairs")?)),
            "--split" => split = Some(arg(&mut args, "--split")?),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            "--steps" => steps = arg(&mut args, "--steps")?.parse()?,
            "--lr" => lr = arg(&mut args, "--lr")?.parse()?,
            "--norm-cap" => norm_cap = arg(&mut args, "--norm-cap")?.parse()?,
            "--max-pairs" => max_pairs = arg(&mut args, "--max-pairs")?.parse()?,
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (model, archive, manifest, pairs_path, split, output) = (
        model.ok_or_else(|| anyhow::anyhow!("--model"))?,
        archive.ok_or_else(|| anyhow::anyhow!("--archive"))?,
        manifest.ok_or_else(|| anyhow::anyhow!("--manifest"))?,
        pairs_path.ok_or_else(|| anyhow::anyhow!("--pairs"))?,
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
    let vocab = Vocabulary::from_archive(&Archive::parse(&cact)?)?;

    let (field_name, choices) = match m
        .fields
        .first()
        .ok_or_else(|| anyhow::anyhow!("manifest declares no field"))?
    {
        paramend::forms::FormField::Choice { name, choices } => (name.clone(), choices.clone()),
        _ => anyhow::bail!("this probe requires one CHOICE field"),
    };
    let prompt = paramend::forms::prompt(&m.fields)?;
    let mut family_split = std::collections::BTreeMap::new();
    for r in &m.records {
        family_split.insert(r.group.clone(), r.split.clone());
    }

    // Pair selection uses the MANIFEST's own answers, not `pairs.json` truth.
    // The two label spaces differ: pairs.json records the on-screen button text
    // (START/EXIT) while the decoder predicts the declared candidate
    // (primary/secondary). Scoring a label the candidate set does not contain
    // would be a category error, so the pairs file is used only to identify which
    // records are paired and under what request.
    let pairs_doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&pairs_path)?)?;
    let mut paired_records: Vec<(String, String)> = Vec::new();
    for p in pairs_doc["pairs"].as_array().into_iter().flatten() {
        if p["kind"].as_str() != Some("state") || p["request"].as_str() != Some("choice:selected") {
            continue;
        }
        let family = p["family"].as_str().unwrap_or_default().to_string();
        if family_split.get(&family).map(String::as_str) != Some(split.as_str()) {
            continue;
        }
        for image in p["images"].as_array().into_iter().flatten() {
            if let Some(id) = image.as_str() {
                paired_records.push((family.clone(), id.to_string()));
            }
        }
    }
    let answers: std::collections::BTreeMap<&str, &str> = m
        .records
        .iter()
        .filter(|r| r.split == split)
        .filter_map(|r| r.answer.as_deref().map(|a| (r.id.as_str(), a)))
        .collect();
    let mut by_family: std::collections::BTreeMap<String, Vec<(&str, &str)>> =
        std::collections::BTreeMap::new();
    for (family, id) in &paired_records {
        if let Some(answer) = answers.get(id.as_str()) {
            by_family
                .entry(family.clone())
                .or_default()
                .push((id.as_str(), answer));
        }
    }
    // A usable pair needs both label values present inside one family.
    let mut pairs = Vec::new();
    for (family, rows) in by_family {
        let mut primary = None;
        let mut secondary = None;
        for (id, answer) in rows {
            match answer {
                "primary" => primary = Some(id.to_string()),
                "secondary" => secondary = Some(id.to_string()),
                _ => {}
            }
        }
        if let (Some(a), Some(b)) = (primary, secondary) {
            pairs.push((family, a, b));
        }
        if pairs.len() >= max_pairs {
            break;
        }
    }
    anyhow::ensure!(
        !pairs.is_empty(),
        "no eligible paired state cases on {split}"
    );

    let device: <A as burn::tensor::backend::Backend>::Device = Default::default();
    let decoder = DecoderWeights::<A>::from_bytes(&fp32, &device)?;
    let rows = 256usize;
    let cols = 512usize;
    let valid: Vec<bool> = (0..rows).map(|_| true).collect();

    let mut prefix = vec![vocab.bos, vocab.id("<|en|>")?];
    prefix.extend(vocab.encode(&prompt)?);
    prefix.extend(vocab.encode(&format!("{field_name}="))?);
    let mut candidates = choices.clone();
    if !candidates.iter().any(|c| c == "-") {
        candidates.push("-".into());
    }
    // Full candidate sequences, terminated by decoder EOS, exactly as the
    // deployed candidate scorer builds them. A "primary" option is two tokens,
    // so single-token scoring would be wrong here.
    let candidate_tokens: Vec<Vec<usize>> = candidates
        .iter()
        .map(|c| {
            let mut t = vocab.encode(c)?;
            t.push(vocab.eos);
            Ok(t)
        })
        .collect::<anyhow::Result<_>>()?;
    let length = prefix.len();

    let mut report = Vec::new();
    let mut moved = 0usize;
    let mut stable = 0usize;
    let mut correct_any = 0usize;

    for (family, id_primary, id_secondary) in &pairs {
        // Memory is a PER-IMAGE quantity in the real model: `semantic::memory`
        // builds one matrix from one image's features and regions. The question
        // this probe asks is therefore per record, not one memory for a pair:
        // can the frozen decoder reach the correct answer for each member, and do
        // the two optimised memories then disagree in the right direction?
        //
        // Optimising a single memory for both opposite answers would be the wrong
        // experiment: it demands that one image representation encode two
        // contradictory facts, which the deployed model never does.
        let mut members = Vec::new();
        for (record_id, target) in [(id_primary, "primary"), (id_secondary, "secondary")] {
            let mut adam = Adam::new(rows * cols, lr);
            let mut mem = vec![0f32; rows * cols];
            let mut history = Vec::new();
            let target_index = candidates
                .iter()
                .position(|c| c == target)
                .ok_or_else(|| anyhow::anyhow!("declared candidate {target} absent"))?;
            for step in 0..steps {
                let memory =
                    Tensor::<A, 2>::from_data(TensorData::new(mem.clone(), [rows, cols]), &device)
                        .require_grad();
                // Teacher-forced over prefix + candidate + EOS; the loss is the
                // negative log probability of exactly the candidate's own tokens,
                // which is the deployed candidate score.
                let mut tokens = prefix.clone();
                tokens.extend_from_slice(&candidate_tokens[target_index]);
                let supervised = tokens.len() - 1;
                let logits = decoder.teacher_force(memory.clone(), &valid, &tokens, supervised)?;
                let loss = -candidate_logprob(logits, prefix.len(), &tokens, 8299, &device);
                let value: f32 = loss.clone().into_scalar();
                let grads = loss.backward();
                let g = memory
                    .grad(&grads)
                    .ok_or_else(|| anyhow::anyhow!("memory gradient absent"))?;
                let grad: Vec<f32> = g.into_data().to_vec()?;
                adam.step(&mut mem, &grad);
                let n = l2(&mem);
                if n > norm_cap && n > 0.0 {
                    let scale = norm_cap / n;
                    for v in mem.iter_mut() {
                        *v *= scale;
                    }
                }
                if step % 25 == 0 || step + 1 == steps {
                    history
                        .push(serde_json::json!({"step": step, "loss": value, "norm": l2(&mem)}));
                }
            }
            let zero = vec![0f32; rows * cols];
            let order: Vec<usize> = (0..candidates.len()).collect();
            let mut reversed = order.clone();
            reversed.reverse();
            let fwd = argmax(
                &decoder,
                &mem,
                &valid,
                &prefix,
                &candidates,
                &candidate_tokens,
                &order,
                length,
                &device,
            )?;
            let rev = argmax(
                &decoder,
                &mem,
                &valid,
                &prefix,
                &candidates,
                &candidate_tokens,
                &reversed,
                length,
                &device,
            )?;
            let zero_choice = argmax(
                &decoder,
                &zero,
                &valid,
                &prefix,
                &candidates,
                &candidate_tokens,
                &order,
                length,
                &device,
            )?;
            members.push(serde_json::json!({
                "record": record_id,
                "target": target,
                "chosen": fwd,
                "chosen_reversed_order": rev,
                "zero_memory_choice": zero_choice,
                "correct": fwd == target,
                "order_stable": fwd == rev,
                "moved_from_zero_memory": fwd != zero_choice,
                "final_norm": l2(&mem),
                "history": history,
            }));
        }
        let p_ok = members[0]["correct"].as_bool().unwrap_or(false);
        let s_ok = members[1]["correct"].as_bool().unwrap_or(false);
        let opposite = members[0]["chosen"] != members[1]["chosen"];
        if members
            .iter()
            .any(|m| m["moved_from_zero_memory"].as_bool().unwrap_or(false))
        {
            moved += 1;
        }
        if members
            .iter()
            .all(|m| m["order_stable"].as_bool().unwrap_or(false))
        {
            stable += 1;
        }
        if p_ok && s_ok && opposite {
            correct_any += 1;
        }
        report.push(serde_json::json!({
            "family": family,
            "primary_ok": p_ok,
            "secondary_ok": s_ok,
            "answers_opposite": opposite,
            "both_correct_and_opposite": p_ok && s_ok && opposite,
            "members": members,
        }));
    }

    let out = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-conditional-c-memory-probe",
        "model": model.display().to_string(),
        "archive": archive.display().to_string(),
        "manifest": manifest.display().to_string(),
        "split": split,
        "pairs_attempted": report.len(),
        "pairs_moved_from_zero_memory": moved,
        "pairs_order_stable": stable,
        "pairs_chose_a_valid_answer": correct_any,
        "steps": steps, "learning_rate": lr, "norm_cap": norm_cap,
        "decoder_parameters_frozen": true,
        "optimised_quantity": "semantic memory matrix only",
        "memory_shape": [rows, cols],
        "candidate_set": candidates,
        "field": field_name,
        "establishes_if_successful": "the frozen decoder can express a decision from some memory inside the norm cap",
        "does_not_establish": "that the encoder produces such a memory, nor that it matches encoder statistics beyond the norm cap",
        "pairs": report,
    });
    std::fs::write(&output, serde_json::to_vec_pretty(&out)?)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "pairs": out["pairs_attempted"],
            "moved": out["pairs_moved_from_zero_memory"],
            "order_stable": out["pairs_order_stable"],
        }))?
    );
    Ok(())
}

/// Select one decoder row and restrict it to the declared candidate columns.
/// Summed log probability of `tokens[from..]` under `logits`.
///
/// Row `i` predicts token `i + 1`, so the supervised rows are `from-1 .. len-1`
/// and the labels are `tokens[from..]`. This is the same contract the maintained
/// candidate scorer uses.
fn candidate_logprob<Bk: burn::tensor::backend::Backend>(
    logits: Tensor<Bk, 2>,
    from: usize,
    tokens: &[usize],
    classes: usize,
    device: &Bk::Device,
) -> Tensor<Bk, 1> {
    let rows: Vec<i64> = (from - 1..tokens.len() - 1).map(|i| i as i64).collect();
    let labels: Vec<i64> = tokens[from..].iter().map(|t| *t as i64).collect();
    let r = Tensor::<Bk, 1, burn::tensor::Int>::from_data(
        TensorData::new(rows.clone(), [rows.len()]),
        device,
    );
    let logp = activation::log_softmax(logits.select(0, r), 1);
    let _ = classes;
    let l = Tensor::<Bk, 2, burn::tensor::Int>::from_data(
        TensorData::new(labels.clone(), [labels.len(), 1]),
        device,
    );
    logp.gather(1, l).sum()
}

#[allow(clippy::too_many_arguments)]
fn argmax(
    decoder: &DecoderWeights<A>,
    mem: &[f32],
    valid: &[bool],
    prefix: &[usize],
    candidates: &[String],
    candidate_tokens: &[Vec<usize>],
    order: &[usize],
    _length: usize,
    device: &<A as burn::tensor::backend::Backend>::Device,
) -> anyhow::Result<String> {
    let memory = Tensor::<A, 2>::from_data(TensorData::new(mem.to_vec(), [256, 512]), device);
    let mut scores = Vec::with_capacity(candidates.len());
    for cand in candidate_tokens {
        let mut tokens = prefix.to_vec();
        tokens.extend_from_slice(cand);
        let supervised = tokens.len() - 1;
        let logits = decoder.teacher_force(memory.clone(), valid, &tokens, supervised)?;
        let score = candidate_logprob(logits, prefix.len(), &tokens, 8299, device);
        let v: f32 = score.into_scalar();
        scores.push(v);
    }
    let mut best = order[0];
    for &i in order.iter().skip(1) {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    Ok(candidates[best].clone())
}

fn l2(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    lr: f32,
    t: u32,
}

impl Adam {
    fn new(n: usize, lr: f32) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            lr,
            t: 0,
        }
    }
    fn step(&mut self, p: &mut [f32], g: &[f32]) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let c1 = 1.0 - b1.powi(self.t as i32);
        let c2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..p.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            p[i] -= self.lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + eps);
        }
    }
}
