//!
//! Compares the archive's decoded reader tensors against two candidate masters:
//! the canonical FP32 checkpoint and a trained composed checkpoint. It reports,
//! per tensor, which master is closer and by how much. A silent export that
//! wrote nothing shows up as "closer to canonical on every tensor".
//!

use paramend::compact::VisualWeights;
use paramend::reader::PARAM_NAMES;
use std::sync::Arc;

/// One required argument value. A missing value fails instead of panicking.
fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut archive = None;
    let mut canonical = None;
    let mut trained = None;
    let mut output = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--archive" => archive = Some(arg(&mut args, "--archive")?),
            "--canonical" => canonical = Some(arg(&mut args, "--canonical")?),
            "--trained" => trained = Some(arg(&mut args, "--trained")?),
            "--output" => output = Some(arg(&mut args, "--output")?),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (archive, canonical, trained, output) = (
        archive.ok_or_else(|| anyhow::anyhow!("--archive"))?,
        canonical.ok_or_else(|| anyhow::anyhow!("--canonical"))?,
        trained.ok_or_else(|| anyhow::anyhow!("--trained"))?,
        output.ok_or_else(|| anyhow::anyhow!("--output"))?,
    );
    anyhow::ensure!(
        !std::path::Path::new(&output).exists(),
        "refusing to overwrite"
    );

    let bytes = std::fs::read(&archive)?;
    let weights = VisualWeights::adapted(Arc::from(bytes))?;
    let a = paramend::resume::load_model_weights(std::path::Path::new(&canonical))?;
    let t = paramend::resume::load_model_weights(std::path::Path::new(&trained))?;

    let mut rows = Vec::new();
    let (mut closer_canonical, mut closer_trained) = (0usize, 0usize);
    for name in PARAM_NAMES.iter() {
        let d = weights.parameter(name)?.values;
        let c = &a[*name].values;
        let tr = &t[*name].values;
        anyhow::ensure!(
            d.len() == c.len() && d.len() == tr.len(),
            "{name}: extent differs"
        );
        let l2 = |x: &[f32], y: &[f32]| -> f64 {
            x.iter()
                .zip(y)
                .map(|(p, q)| {
                    let dz = f64::from(p - q);
                    dz * dz
                })
                .sum::<f64>()
                .sqrt()
        };
        let dc = l2(&d, c);
        let dt = l2(&d, tr);
        let n = c
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            .sqrt();
        if dc <= dt {
            closer_canonical += 1;
        } else {
            closer_trained += 1;
        }
        rows.push(serde_json::json!({
            "name": name,
            "distance_to_canonical": dc,
            "distance_to_trained": dt,
            "canonical_l2": n,
            "attribution": if dc <= dt { "canonical" } else { "trained" },
        }));
    }
    let out = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-export-attribution",
        "archive": archive,
        "canonical": canonical,
        "trained": trained,
        "tensors": rows.len(),
        "closer_to_canonical": closer_canonical,
        "closer_to_trained": closer_trained,
        "verdict": if closer_trained == rows.len() {
            "every reader tensor is closer to the trained master: the export applied"
        } else if closer_canonical == rows.len() {
            "every reader tensor is closer to the canonical master: the export did not apply"
        } else {
            "mixed attribution; inspect per-tensor rows before interpreting"
        },
        "per_tensor": rows,
    });
    std::fs::write(&output, serde_json::to_vec_pretty(&out)?)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "closer_to_canonical": closer_canonical,
            "closer_to_trained": closer_trained,
            "verdict": out["verdict"],
        }))?
    );
    Ok(())
}
