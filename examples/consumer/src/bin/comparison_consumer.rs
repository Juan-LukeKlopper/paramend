//! A separate consumer of the Paramend executable-comparison API.
//!
//! This crate is not part of the Paramend workspace. It reads a protocol with
//! `paramend::supervision::comparison`, admits it, and prints the verdict. No
//! CLI, no config schema knowledge and no Python are involved: the whole
//! workflow is the public library surface plus one JSON document.
//!
//! Usage:
//! `comparison-consumer --protocol protocol.json [--require-admitted]`
//!
//! Exit status is 0 when admission passes, 3 when it fails and
//! `--require-admitted` was given, and 1 for an ordinary error.

use anyhow::{Context, Result};
use paramend::supervision::comparison::{self, Protocol};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut protocol = None;
    let mut require = false;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--protocol" => {
                protocol = Some(PathBuf::from(
                    args.next().context("--protocol requires a value")?,
                ));
            }
            "--require-admitted" => require = true,
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let path = protocol.context("--protocol is required")?;
    let bytes = std::fs::read(&path)?;
    let declared: Protocol = serde_json::from_slice(&bytes)
        .with_context(|| format!("{} is not a comparison protocol", path.display()))?;
    let verdict = comparison::admit(&declared)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "name": verdict.name,
            "intervention": verdict.intervention,
            "changed": verdict.changed,
            "admitted": verdict.admitted,
            "changed_observed": verdict.changed_observed,
            "mismatches": verdict.mismatches,
            "arms": verdict.arms.iter().map(|arm| serde_json::json!({
                "name": arm.name,
                "initial_master": arm.initial_master,
                "effective_forward": arm.effective_forward,
                "effective_forward_equals_master": arm.effective_forward_equals_master,
                "budget": [arm.steps, arm.accumulation],
                "cq_learning": arm.cq_learning,
            })).collect::<Vec<_>>(),
        }))?
    );
    if require && !verdict.admitted {
        std::process::exit(3);
    }
    Ok(())
}
