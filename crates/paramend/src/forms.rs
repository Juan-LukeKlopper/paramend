//! Adapted from the pinned Oasis `oasis.cpp` `fill_form` protocol
//! (<https://huggingface.co/phanerozoic/oasis>, revision
//! 3d7967510c10fcdbca48a6ab325287ce3307d9fb, oasis.cpp lines 3318-3446,
//! SHA-256 23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f).
//! Licensed under Apache-2.0; see LICENSES/Apache-2.0.txt and
//! THIRD_PARTY_NOTICES.md.
//! Changes: rewritten in Rust/Burn with bounded fields, typed errors,
//! candidate/abstention scoring and a packed session path; scoring order
//! follows the upstream protocol. File-level mapping is in
//! docs/reference/PROVENANCE.md.
//! Original bounded Mirage form grammar and image-conditioned candidate scoring.
//!
//! A score is the sum of token log probabilities, including the field terminator.
//! Enum probabilities are conditional on supplied alternatives plus abstention.
//! They are not calibrated probabilities of real-world correctness.
use crate::{compact::Vocabulary, perception::Region, semantic_decoder::Decoder};
use anyhow::{Result, ensure};
use burn::{backend::NdArray, tensor::Tensor};
use serde::{Deserialize, Serialize};
type B = NdArray<f32>;
/// One ordered field in the released form request grammar.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum FormField {
    /// Candidate strings. Abstention `-` is always added.
    Choice {
        /// Field name.
        name: String,
        /// Distinct alternatives.
        choices: Vec<String>,
    },
    /// Inclusive bounded integer range. Counts have no extra abstention candidate.
    Count {
        /// Field name.
        name: String,
        /// Minimum inclusive.
        minimum: i32,
        /// Maximum inclusive.
        maximum: i32,
    },
    /// Greedy short-text generation, measured in Unicode scalars.
    Text {
        /// Field name.
        name: String,
        /// Maximum decoded characters.
        max_length: usize,
    },
    /// Select one occupied region reference. `of` names an earlier field.
    Box {
        /// Field name.
        name: String,
        /// Earlier field whose answer conditions this selection.
        of: String,
    },
}
impl FormField {
    /// Field identifier as written in the model prompt.
    pub fn name(&self) -> &str {
        match self {
            Self::Choice { name, .. }
            | Self::Count { name, .. }
            | Self::Text { name, .. }
            | Self::Box { name, .. } => name,
        }
    }
}
/// Raw and normalized score for one complete candidate answer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateScore {
    /// Candidate surface, `-` means enum abstention.
    pub value: String,
    /// Exact candidate plus terminator IDs.
    pub tokens: Vec<usize>,
    /// Unnormalized sequence log probability.
    pub log_probability: f64,
    /// Softmax across this field's candidates.
    pub conditional_probability: f64,
}
/// One actual model-filled field.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldResult {
    /// Field name.
    pub name: String,
    /// Choice/count/text or original-pixel box. Null means abstention.
    pub value: serde_json::Value,
    /// Occupied reference ID for a box field.
    pub reference: Option<usize>,
    /// Conditional candidate scores, when applicable.
    pub candidates: Vec<CandidateScore>,
    /// Conditional confidence or raw text sequence probability.
    pub probability: Option<f64>,
}

/// Validate the bounded form and build its exact original request line.
pub fn prompt(fields: &[FormField]) -> Result<String> {
    ensure!(
        !fields.is_empty() && fields.len() <= 8,
        "form requires 1..8 fields"
    );
    let mut names = std::collections::BTreeSet::new();
    let mut parts = Vec::new();
    for f in fields {
        let name = f.name();
        ensure!(
            !name.is_empty()
                && name.len() <= 40
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "invalid field name"
        );
        ensure!(!names.contains(name), "duplicate field name");
        let part = match f {
            FormField::Choice { choices, .. } => {
                ensure!(!choices.is_empty() && choices.len() <= 32, "choice budget");
                let unique: std::collections::BTreeSet<_> = choices.iter().collect();
                ensure!(
                    unique.len() == choices.len()
                        && choices.iter().all(|s| !s.is_empty()
                            && s.len() <= 128
                            && s != "-"
                            && !s.contains(['|', ';', '\n', '<', '>'])),
                    "invalid alternatives"
                );
                format!("{name}={}", choices.join("|"))
            }
            FormField::Count {
                minimum, maximum, ..
            } => {
                ensure!(
                    maximum >= minimum && i64::from(*maximum) - i64::from(*minimum) <= 31,
                    "count budget"
                );
                format!("{name}#{minimum}..{maximum}")
            }
            FormField::Text { max_length, .. } => {
                ensure!((1..=128).contains(max_length), "text budget");
                format!("{name}${max_length}")
            }
            FormField::Box { of, .. } => {
                ensure!(
                    names.contains(of.as_str()),
                    "box must name an earlier field"
                );
                format!("{name}@{of}")
            }
        };
        names.insert(name);
        parts.push(part);
    }
    Ok(format!("? {}\n", parts.join("; ")))
}
fn flat(x: Tensor<B, 2>) -> Result<Vec<f32>> {
    Ok(x.into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .to_vec())
}
pub(crate) fn logprob(logits: &[f32], allowed: &[bool], id: usize) -> f64 {
    if !allowed[id] {
        return f64::NEG_INFINITY;
    }
    let m = logits
        .iter()
        .zip(allowed)
        .filter(|(_, a)| **a)
        .map(|(v, _)| f64::from(*v))
        .fold(f64::NEG_INFINITY, f64::max);
    let den = logits
        .iter()
        .zip(allowed)
        .filter(|(_, a)| **a)
        .map(|(v, _)| (f64::from(*v) - m).exp())
        .sum::<f64>();
    f64::from(logits[id]) - m - den.ln()
}
/// Fill validated fields with the actual decoder. The caller supplies an empty
/// image-conditioned session. Earlier selected answers condition later fields.
pub fn fill(
    decoder: Decoder<B>,
    vocab: &Vocabulary,
    language: &str,
    fields: &[FormField],
    regions: &[Region],
) -> Result<Vec<FieldResult>> {
    fill_with(
        decoder,
        |d, t| flat(d.step(t)?),
        vocab,
        language,
        fields,
        regions,
    )
}

/// Fill bounded original forms with an empty packed image-conditioned session.
///
/// This shares the exact prompt, candidate, terminator and region-mask policy
/// with [`fill`]. The session retains packed decoder records and FP32 caches.
/// It does not reconstruct a dense decoder. Earlier answers condition later fields.
///
/// # Errors
/// Rejects a nonempty session, invalid fields, unavailable language or reference
/// tokens, context overflow and invalid decoder arithmetic. Field count, names,
/// candidate counts and token lengths follow [`prompt`] and [`fill`].
pub fn fill_packed(
    decoder: crate::compact::Session<'_, '_>,
    vocab: &Vocabulary,
    language: &str,
    fields: &[FormField],
    regions: &[Region],
) -> Result<Vec<FieldResult>> {
    ensure!(
        decoder.tokens().is_empty(),
        "packed form requires empty session"
    );
    fill_with(decoder, |d, t| d.step(t), vocab, language, fields, regions)
}

pub(crate) fn fill_with<D: Clone>(
    mut decoder: D,
    step: impl Fn(&mut D, usize) -> Result<Vec<f32>> + Copy,
    vocab: &Vocabulary,
    language: &str,
    fields: &[FormField],
    regions: &[Region],
) -> Result<Vec<FieldResult>> {
    let line = prompt(fields)?;
    let mut prefix = vec![vocab.bos, vocab.id(&format!("<|{language}|>"))?];
    prefix.extend(vocab.encode(&line)?);
    ensure!(prefix.len() <= 1024, "form prefix exceeds context");
    let allowed =
        vocab.generation_mask(&regions.iter().map(|r| r.reference).collect::<Vec<_>>())?;
    let mut no_refs = allowed.clone();
    no_refs[8203..].fill(false);
    let mut logits = Vec::new();
    for token in prefix {
        logits = step(&mut decoder, token)?;
    }
    let mut results = Vec::new();
    for (i, f) in fields.iter().enumerate() {
        let last = i + 1 == fields.len();
        let term = field_terminator(vocab, last)?;
        for token in vocab.encode(&format!("{}=", f.name()))? {
            logits = step(&mut decoder, token)?;
        }
        let mut result = FieldResult {
            name: f.name().into(),
            value: serde_json::Value::Null,
            reference: None,
            candidates: vec![],
            probability: None,
        };
        let mut answer = Vec::new();
        match f {
            FormField::Choice { .. } | FormField::Count { .. } => {
                let candidates = if let FormField::Count {
                    minimum, maximum, ..
                } = f
                {
                    (*minimum..=*maximum)
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                } else if let FormField::Choice { choices, .. } = f {
                    let mut c = choices.clone();
                    c.push("-".into());
                    c
                } else {
                    unreachable!()
                };
                for value in candidates {
                    let mut tokens = vocab.encode(&value)?;
                    tokens.extend(&term);
                    ensure!(tokens.len() <= 256, "candidate token budget");
                    let mut fork = decoder.clone();
                    let mut lg = logits.clone();
                    let mut score = 0.;
                    for (k, &token) in tokens.iter().enumerate() {
                        score += logprob(&lg, &allowed, token);
                        if k + 1 < tokens.len() {
                            lg = step(&mut fork, token)?;
                        }
                    }
                    result.candidates.push(CandidateScore {
                        value,
                        tokens,
                        log_probability: score,
                        conditional_probability: 0.,
                    });
                }
                let best = result
                    .candidates
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.log_probability.total_cmp(&b.1.log_probability))
                    .map(|(i, _)| i)
                    .ok_or_else(|| anyhow::anyhow!("no candidates"))?;
                let max = result.candidates[best].log_probability;
                ensure!(max.is_finite(), "all candidates masked");
                let den = result
                    .candidates
                    .iter()
                    .map(|c| (c.log_probability - max).exp())
                    .sum::<f64>();
                for c in &mut result.candidates {
                    c.conditional_probability = (c.log_probability - max).exp() / den;
                }
                let selected = &result.candidates[best];
                answer = selected.tokens.clone();
                result.probability = Some(selected.conditional_probability);
                result.value = match f {
                    FormField::Count { .. } => serde_json::json!(selected.value.parse::<i32>()?),
                    _ => {
                        if selected.value == "-" {
                            serde_json::Value::Null
                        } else {
                            serde_json::json!(selected.value)
                        }
                    }
                };
            }
            FormField::Text { max_length, .. } => {
                let (value, score) = decode_text_with(
                    &mut decoder,
                    step,
                    vocab,
                    logits.clone(),
                    &no_refs,
                    &term,
                    *max_length,
                )?;
                result.value = serde_json::json!(value);
                result.probability = Some(score.exp());
                answer = term.clone();
            }
            FormField::Box { .. } => {
                if let Some(best) = regions
                    .iter()
                    .max_by(|a, b| logits[a.reference].total_cmp(&logits[b.reference]))
                {
                    let max = f64::from(logits[best.reference]);
                    let den = regions
                        .iter()
                        .map(|r| (f64::from(logits[r.reference]) - max).exp())
                        .sum::<f64>();
                    result.value = serde_json::json!(best.box_pixels);
                    result.reference = Some(best.reference);
                    result.probability = Some(1. / den);
                    answer.push(best.reference);
                } else {
                    answer = vocab.encode("-")?;
                }
                answer.extend(&term);
            }
        }
        if !last {
            for token in answer {
                logits = step(&mut decoder, token)?;
            }
        }
        results.push(result);
    }
    Ok(results)
}

/// Original field separator: newline between fields, EOS after the last field.
pub(crate) fn field_terminator(vocab: &Vocabulary, last: bool) -> Result<Vec<usize>> {
    if last {
        Ok(vec![vocab.eos])
    } else {
        vocab.encode("\n")
    }
}

/// Shared deployed TEXT loop. Length is decoded Unicode characters, not tokens.
pub(crate) fn decode_text_with<D>(
    decoder: &mut D,
    step: impl Fn(&mut D, usize) -> Result<Vec<f32>>,
    vocab: &Vocabulary,
    mut logits: Vec<f32>,
    allowed: &[bool],
    term: &[usize],
    max_length: usize,
) -> Result<(String, f64)> {
    ensure!(
        !term.is_empty() && (1..=128).contains(&max_length),
        "invalid text field budget"
    );
    let newline = vocab.encode("\n")?;
    let mut generated = Vec::new();
    let mut score = 0.;
    let mut ended = false;
    for _ in 0..4 * max_length + 8 {
        ensure!(
            logits.len() == allowed.len(),
            "text logits/mask lengths differ"
        );
        let token = logits
            .iter()
            .enumerate()
            .filter(|(i, _)| allowed[*i])
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .ok_or_else(|| anyhow::anyhow!("all tokens masked"))?;
        score += logprob(&logits, allowed, token);
        if token == term[0] || token == vocab.eos || token == newline[0] {
            ended = true;
            break;
        }
        generated.push(token);
        logits = step(decoder, token)?;
        if vocab.decode(&generated)?.chars().count() >= max_length {
            break;
        }
    }
    if !ended {
        score += logprob(&logits, allowed, term[0]);
    }
    Ok((vocab.decode(&generated)?, score))
}

/// Score each complete answer against an identical caller-declared token context.
///
/// This experimental rule (`independent_sequence_v1`) does not insert candidate
/// lists into the prompt. It uses the original decoder, allowed-token mask and
/// EOS. Returns one score per input answer in input order. The log probability
/// includes every answer token and EOS; conditional probabilities normalize only
/// over the supplied answers. They are not calibrated visual confidence.
///
/// `decoder` must be an empty image-conditioned session. `context` contains the
/// complete original token prefix, including BOS/language if required. Answers
/// must be distinct, nonempty strings. An explicit `-` may represent abstention.
/// Rejects invalid tokens, empty masks, nonfinite logits or context overflow.
/// Candidate order invariance follows from construction and is not grounding proof.
/// Session clones own bounded caches; no model weights or global state are changed.
pub fn independent_sequences(
    mut decoder: Decoder<B>,
    vocab: &Vocabulary,
    context: &[usize],
    answers: &[String],
    allowed: &[bool],
) -> Result<Vec<CandidateScore>> {
    ensure!(
        decoder.tokens().is_empty() && !context.is_empty() && context.len() <= 1024,
        "independent scorer requires empty session and bounded context"
    );
    ensure!(
        allowed.len() == 8299 && allowed.iter().any(|v| *v),
        "invalid output mask"
    );
    ensure!(
        !answers.is_empty()
            && answers.len() <= 32
            && answers.iter().all(|a| !a.is_empty() && a.len() <= 128)
            && answers
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == answers.len(),
        "invalid independent answers"
    );
    let mut logits = Vec::new();
    for &token in context {
        logits = flat(decoder.step(token)?)?;
    }
    let mut results = Vec::new();
    for answer in answers {
        let mut tokens = vocab.encode(answer)?;
        tokens.push(vocab.eos);
        ensure!(
            context.len() + tokens.len() <= crate::semantic_decoder::MAX_CONTEXT,
            "answer exceeds context"
        );
        let mut branch = decoder.clone();
        let mut next = logits.clone();
        let mut score = 0.;
        for &token in &tokens {
            ensure!(
                token < allowed.len() && allowed[token] && next.iter().all(|v| v.is_finite()),
                "invalid candidate token/logits"
            );
            score += logprob(&next, allowed, token);
            next = flat(branch.step(token)?)?;
        }
        results.push(CandidateScore {
            value: answer.clone(),
            tokens,
            log_probability: score,
            conditional_probability: 0.,
        });
    }
    let peak = results
        .iter()
        .map(|r| r.log_probability)
        .fold(f64::NEG_INFINITY, f64::max);
    let den = results
        .iter()
        .map(|r| (r.log_probability - peak).exp())
        .sum::<f64>();
    ensure!(
        den.is_finite() && den > 0.,
        "nonfinite candidate normalization"
    );
    for r in &mut results {
        r.conditional_probability = (r.log_probability - peak).exp() / den;
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_prompt_keeps_field_order_and_terminator() -> Result<()> {
        let fields = vec![
            FormField::Choice {
                name: "kind".into(),
                choices: vec!["cup".into(), "bowl".into()],
            },
            FormField::Count {
                name: "n".into(),
                minimum: 0,
                maximum: 3,
            },
            FormField::Text {
                name: "note".into(),
                max_length: 12,
            },
            FormField::Box {
                name: "where".into(),
                of: "kind".into(),
            },
        ];
        assert_eq!(
            prompt(&fields)?,
            "? kind=cup|bowl; n#0..3; note$12; where@kind\n"
        );
        Ok(())
    }
    #[test]
    fn invalid_forms_fail_before_model_execution() {
        assert!(prompt(&[]).is_err());
        assert!(
            prompt(&[FormField::Box {
                name: "where".into(),
                of: "missing".into()
            }])
            .is_err()
        );
        assert!(
            prompt(&[FormField::Choice {
                name: "kind".into(),
                choices: vec!["-".into()]
            }])
            .is_err()
        );
        assert!(
            prompt(&[FormField::Count {
                name: "n".into(),
                minimum: i32::MIN,
                maximum: i32::MAX
            }])
            .is_err()
        );
    }
}
