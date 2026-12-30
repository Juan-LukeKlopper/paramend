//! Tracked short CTC controls. The full optional fixture is a separate gate.
//!
//! External asset: `short_ctc` (verified short fixture or the verified named projection of
//! `full_ctc` cases 0..13). This test is selected explicitly with `--ignored --exact`; it never
//! returns early, and a missing or mismatched asset is a failure.
#[path = "../src/test_support.rs"]
mod test_support;

use anyhow::{Context, Result, ensure};
use paramend::ctc::{CtcOptions, CtcTargets, Infeasibility, ctc_loss_backward_f64};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const EXPECTED_CASES: [&str; 14] = [
    "single_frame_one_class",
    "single_frame_empty_target",
    "short_two_frames",
    "repeat_needs_blank_tight",
    "repeat_infeasible",
    "three_symbols_six_frames",
    "brute_force_limit_8_frames",
    "empty_target_seven_frames",
    "two_repeated_pairs",
    "batch_three_mixed_lengths",
    "batch_three_short_seven",
    "batch_four_same_length",
    "blank_peaked_repeat",
    "all_blank_frames_low_others",
];

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
#[ignore = "external asset: short_ctc"]
fn tracked_independent_short_ctc() -> Result<()> {
    let loaded = test_support::load_short_ctc()?;
    let f = &loaded.value;
    let cases = f["cases"].as_array().context("cases absent")?;
    ensure!(
        cases.len() == EXPECTED_CASES.len(),
        "short fixture has {} cases, expected {}",
        cases.len(),
        EXPECTED_CASES.len()
    );
    let mut observed = Vec::with_capacity(cases.len());
    let mut assertions = 0u64;
    let mut comparisons = 0u64;
    for c in cases {
        let name = c["name"].as_str().context("case name absent")?.to_owned();
        observed.push(name.clone());
        assertions += 1;
        let shape: Vec<usize> = serde_json::from_value(c["shape"].clone())?;
        ensure!(shape.len() == 3, "{name}: bad rank");
        let expected_len = shape.iter().product::<usize>();
        let mut logits_bytes = Vec::with_capacity(expected_len * 8);
        let mut logits = Vec::with_capacity(expected_len);
        for s in c["logits_hex"].as_array().context("logits absent")? {
            let text = s.as_str().context("hex absent")?;
            ensure!(
                text.len() == 16 && text.chars().all(|ch| ch.is_ascii_hexdigit()),
                "{name}: logit hex {text:?} is not 16 hex digits"
            );
            let value = f64::from_bits(u64::from_str_radix(text, 16)?);
            logits.push(value);
            logits_bytes.extend_from_slice(&value.to_le_bytes());
        }
        ensure!(
            logits.len() == expected_len,
            "{name}: {} logits for shape {shape:?}",
            logits.len()
        );
        assertions += 2;
        let digest = sha256_hex(&logits_bytes);
        ensure!(
            digest == c["logits_sha256"].as_str().unwrap_or(""),
            "{name}: logits digest {digest} is not the recorded value"
        );
        assertions += 1;
        let rows: Vec<Vec<u32>> = serde_json::from_value(c["targets"].clone())?;
        let lengths: Vec<usize> = serde_json::from_value(c["input_lengths"].clone())?;
        let targets = CtcTargets::from_rows(
            &rows.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &lengths,
        )?;
        let result = ctc_loss_backward_f64(
            &logits,
            shape.try_into().map_err(|_| anyhow::anyhow!("bad rank"))?,
            &targets,
            CtcOptions::new().with_infeasibility(Infeasibility::Natural),
        )?;
        assertions += 1;
        if c["feasible"] == false {
            ensure!(result.loss.total.is_infinite(), "infeasible accepted");
            assertions += 1;
            comparisons += 1;
            continue;
        }
        let expected = c["torch_loss_none"]
            .as_array()
            .context("loss absent")?
            .iter()
            .map(|v| v.as_f64().context("loss not finite"))
            .collect::<Result<Vec<_>>>()?
            .iter()
            .sum::<f64>();
        ensure!(
            (result.loss.total - expected).abs() < 1e-10 * expected.abs().max(1.),
            "loss differs"
        );
        assertions += 1;
        comparisons += 1;
    }
    ensure!(
        observed == EXPECTED_CASES,
        "short case names/order differ: {observed:?}"
    );
    assertions += 1;
    let mut fixture_sha256 = BTreeMap::new();
    if let Some(sha) = &loaded.short_sha256 {
        fixture_sha256.insert("short_ctc".to_owned(), sha.clone());
    }
    if let Some(sha) = &loaded.full_sha256 {
        fixture_sha256.insert("full_ctc".to_owned(), sha.clone());
    }
    ensure!(
        !fixture_sha256.is_empty(),
        "short CTC resolution recorded no verified fixture digest"
    );
    test_support::finish_check(&test_support::CheckReceipt {
        check_id: "short.ctc.tracked_independent_short_ctc".to_owned(),
        fixture_ids: fixture_sha256.keys().cloned().collect(),
        fixture_sha256,
        comparator: "relative_abs".to_owned(),
        precision: "f64".to_owned(),
        tolerances: serde_json::json!({"loss_relative": 1e-10}),
        expected_case_ids: EXPECTED_CASES
            .iter()
            .map(|name| (*name).to_owned())
            .collect(),
        observed_case_ids: observed,
        assertion_count: assertions,
        comparison_count: comparisons,
    })?;
    println!(
        "short CTC: {comparisons} case comparisons, resolution {}, assertions {assertions}",
        loaded.resolution
    );
    Ok(())
}
