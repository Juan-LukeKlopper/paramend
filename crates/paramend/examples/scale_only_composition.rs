//! zero-norm-free reader records.
//!
//! "implemented, unit-verified, blocked by 5,073 exactly-zero norms". That is
//! true for the full twelve-record set, but *seven* records have no zero norm at
//! all. This driver trains those seven under `CqLearning::ScaleOnly` and reports
//! what the representation actually moved.
//!
//! The distinction this file exists to preserve:
//!
//! * the trainable variable is one log group norm per `(row, 128-column group)`,
//!   not one weight;
//! * the stored codes must be bit-identical before and after;
//! * changed norms and changed artifact bytes are counted separately;
//! * the effective affected weight count is at most `groups * 128`.
//!
//! Usage:
//!
//! It reads the trained state, recomputes every declared record through the real
//! codec, and writes a report. It does not train.

use anyhow::{Context, Result, ensure};
use paramend::compact::Archive;
use std::path::PathBuf;

/// One required argument value. A missing value fails instead of panicking.
fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut config, mut state, mut archive, mut output) = (None, None, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" => config = Some(PathBuf::from(arg(&mut args, "--config")?)),
            "--state" => state = Some(PathBuf::from(arg(&mut args, "--state")?)),
            "--archive" => archive = Some(PathBuf::from(arg(&mut args, "--archive")?)),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (config, state, archive, output) = (
        config.context("--config")?,
        state.context("--state")?,
        archive.context("--archive")?,
        output.context("--output")?,
    );
    ensure!(
        !output.exists(),
        "refusing to overwrite {}",
        output.display()
    );

    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(&config)?)?;
    ensure!(
        cfg["cq_learning"] == "scale_only",
        "config is not a scale-only run"
    );
    let selected: std::collections::BTreeSet<_> = cfg["parameters"]
        .as_array()
        .context("parameters")?
        .iter()
        .map(|p| p["name"].as_str().context("parameter name"))
        .collect::<Result<_>>()?;
    let declared: std::collections::BTreeSet<_> = cfg["cq_records"]
        .as_array()
        .context("cq_records")?
        .iter()
        .map(|p| p["name"].as_str().context("CQ name"))
        .collect::<Result<_>>()?;
    ensure!(
        selected == declared && !declared.is_empty(),
        "pure scale-only report requires every selected tensor to be a declared CQ norm tensor; mixed ordinary-weight learning is not norm-only"
    );
    let bytes = std::fs::read(&archive)?;
    let arc = Archive::parse(&bytes)?;
    let run: serde_json::Value = serde_json::from_slice(&std::fs::read(&state)?)?;
    ensure!(
        run["cq_learning"] == "scale_only",
        "state was not written by a scale-only run"
    );

    // The trained checkpoint holds one log-norm per group for each declared
    // record, in the declaration order. Verify that extent rather than assume it:
    // a full-weight checkpoint here would mean the run silently trained weights.
    let trained = run["weights"].as_str().context("weights")?;
    let weights = paramend::resume::load_model_weights(std::path::Path::new(trained))?;
    let mut rows = Vec::new();
    let (mut variables, mut groups, mut zero_before, mut changed_norms) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut affected_weights, mut code_mismatches, mut value_moves) = (0usize, 0usize, 0usize);
    for record in cfg["cq_records"].as_array().context("cq_records")? {
        let name = record["name"].as_str().context("name")?;
        let index = record["record"].as_u64().context("record")? as usize;
        let original = arc.inspect_cq(index)?;
        let group_count = original.scales.len();
        let learned = weights
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("{name}: trained checkpoint lacks the variable"))?;
        ensure!(
            learned.values.len() == group_count,
            "{name}: trained variable has {} values but the record has {group_count} groups. \
             Expected one log norm per group; this looks like a full-weight selection.",
            learned.values.len()
        );
        let scales: Vec<f32> = learned.values.iter().map(|s| s.exp()).collect();
        let zeros = original.scales.iter().filter(|s| **s == 0.).count();
        ensure!(zeros == 0, "{name}: record has {zeros} zero norms");
        let encoded = arc.scale_cq(index, &scales)?;
        ensure!(
            encoded.codes == original.codes,
            "{name}: scale-only encoding changed a code"
        );
        let moved = encoded
            .scales
            .iter()
            .zip(&original.scales)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max_relative = encoded
            .scales
            .iter()
            .zip(&original.scales)
            .map(|(a, b)| if *b == 0. { 0. } else { ((a - b) / b).abs() })
            .fold(0f32, f32::max);
        let value_delta = encoded
            .values
            .iter()
            .zip(&original.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        variables += learned.values.len();
        groups += group_count;
        zero_before += zeros;
        changed_norms += moved;
        affected_weights += group_count * 128;
        code_mismatches += usize::from(encoded.codes != original.codes);
        value_moves += usize::from(value_delta > 0.);
        rows.push(serde_json::json!({
            "record": index,
            "name": name,
            "groups": group_count,
            "zero_norms_before": zeros,
            "changed_norms": moved,
            "codes_identical": encoded.codes == original.codes,
            "max_relative_norm_change": max_relative,
            "max_absolute_value_change": value_delta,
            "min_scale": encoded.scales.iter().fold(f32::INFINITY, |a, b| a.min(*b)),
            "max_scale": encoded.scales.iter().fold(0f32, |a, b| a.max(*b)),
        }));
    }

    let report = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-scale-only-report",
        "config": config,
        "config_sha256": paramend::semantic::paramend_sha256(&std::fs::read(&config)?),
        "state": state,
        "state_sha256": paramend::semantic::paramend_sha256(&std::fs::read(&state)?),
        "archive": archive,
        "archive_sha256": paramend::semantic::paramend_sha256(&bytes),
        "records": rows,
        "totals": {
            "trainable_variables": variables,
            "groups": groups,
            "effective_affected_weights_upper_bound": affected_weights,
            "zero_norms_before": zero_before,
            "changed_norms": changed_norms,
            "records_with_code_changes": code_mismatches,
            "records_with_value_changes": value_moves,
        },
        "scope": "seven declared reader CQ records with no exactly-zero stored norm; codes held fixed; norms are the only trainable variable",
        "note": "A norm count is not a weight count. Each of the trainable variables scales one 128-weight group, so the effective affected weight count is at most groups*128 and is reported separately.",
    });
    std::fs::write(&output, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
