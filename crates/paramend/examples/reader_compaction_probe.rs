//!
//! Compares, for every named tensor, the FP32 master against the value the
//! deployed archive reconstructs through the maintained `VisualWeights` decoder.
//! This is the real compaction error: it includes the codebook, the Hadamard
//! rotation, the FP16 group norms and the float16 rounding of non-CQ records.
//!

use paramend::compact::{Archive, VisualWeights};
use std::path::PathBuf;

/// One required argument value. A missing value fails instead of panicking.
fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut archive = None;
    let mut origin = None;
    let mut group = None;
    let mut output = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--archive" => archive = Some(PathBuf::from(arg(&mut args, "--archive")?)),
            "--origin" => origin = Some(PathBuf::from(arg(&mut args, "--origin")?)),
            "--group" => group = Some(arg(&mut args, "--group")?),
            "--output" => output = Some(PathBuf::from(arg(&mut args, "--output")?)),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (archive, origin, group, output) = (
        archive.ok_or_else(|| anyhow::anyhow!("--archive"))?,
        origin.ok_or_else(|| anyhow::anyhow!("--origin"))?,
        group.ok_or_else(|| anyhow::anyhow!("--group"))?,
        output.ok_or_else(|| anyhow::anyhow!("--output"))?,
    );
    anyhow::ensure!(
        !output.exists(),
        "refusing to overwrite {}",
        output.display()
    );

    let bytes = std::fs::read(&archive)?;
    let arc = Archive::parse(&bytes)?;
    let weights = VisualWeights::adapted(std::sync::Arc::from(bytes.clone()))?;
    let master = paramend::resume::load_model_weights(&origin)?;

    let names: Vec<String> = match group.as_str() {
        "reader" => paramend::reader::PARAM_NAMES
            .iter()
            .map(|s| s.to_string())
            .collect(),
        other => anyhow::bail!("unsupported group {other}"),
    };

    let mut rows = Vec::new();
    let (mut total_sq, mut master_sq, mut elements) = (0f64, 0f64, 0usize);
    let (mut max_abs, mut dead) = (0f32, 0usize);
    for name in &names {
        let m = master
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("origin lacks {name}"))?;
        let d = weights.parameter(name)?;
        anyhow::ensure!(
            d.values.len() == m.values.len(),
            "{name}: decoded {} values, master {}",
            d.values.len(),
            m.values.len()
        );
        let mut sq = 0f64;
        let mut local_max = 0f32;
        let mut local_dead = 0usize;
        for (a, b) in d.values.iter().zip(&m.values) {
            let diff = f64::from(a - b);
            sq += diff * diff;
            local_max = local_max.max((a - b).abs());
            if *a == 0. && *b == 0. {
                local_dead += 1;
            }
        }
        let norm = m
            .values
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>();
        rows.push(serde_json::json!({
            "name": name,
            "elements": m.values.len(),
            "master_l2": norm.sqrt(),
            "error_l2": sq.sqrt(),
            "relative_l2": if norm > 0. { (sq / norm).sqrt() } else { 0. },
            "max_abs_error": local_max,
            "both_zero_elements": local_dead,
        }));
        total_sq += sq;
        master_sq += norm;
        elements += m.values.len();
        max_abs = max_abs.max(local_max);
        dead += local_dead;
    }
    let out = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-compaction-probe",
        "archive": archive.display().to_string(),
        "origin": origin.display().to_string(),
        "group": group,
        "archive_records": arc.entries.len(),
        "tensors": rows.len(),
        "elements": elements,
        "relative_l2": (total_sq / master_sq).sqrt(),
        "max_abs_error": max_abs,
        "both_zero_elements": dead,
        "per_tensor": rows,
        "note": "decoded through the maintained VisualWeights path; includes codebook, Hadamard rotation, FP16 group norms and float16 storage of non-CQ records",
    });
    std::fs::write(&output, serde_json::to_vec_pretty(&out)?)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "group": out["group"], "tensors": out["tensors"], "elements": out["elements"],
            "relative_l2": out["relative_l2"], "max_abs_error": out["max_abs_error"],
            "both_zero_elements": out["both_zero_elements"],
        }))?
    );
    Ok(())
}
