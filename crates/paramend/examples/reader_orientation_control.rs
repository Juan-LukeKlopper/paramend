//! logical tensor orientation.
//!
//! A reader that is fed a transposed weight can still run and still produce
//! plausible transcripts, so "both paths ran" is not evidence that they read the
//! same matrix. This probe compares, element by element, the parameters produced
//! by `ReaderParams::from_checkpoint` (the FP32 master) against
//! `VisualWeights::parameter` (the archive), and reports the relative difference
//! for each of the thirty tensors flat in `reader::PARAM_NAMES` order.
//!
//! Expected: the seventeen float16 tensors and the one float32 record agree to
//! float16 rounding, and the twelve Cactus-Quant records differ by their real
//! compaction error. A transposed read would show a large error on a tensor whose
//! shape is not square.

use burn::backend::NdArray;
use paramend::compact::VisualWeights;
use paramend::reader::{self, PARAM_NAMES, PARAM_SHAPES};
use std::sync::Arc;

type B = NdArray<f32>;

/// One required argument value. A missing value fails instead of panicking.
fn arg(args: &mut impl Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut archive = None;
    let mut origin = None;
    let mut output = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--archive" => archive = Some(arg(&mut args, "--archive")?),
            "--origin" => origin = Some(arg(&mut args, "--origin")?),
            "--output" => output = Some(arg(&mut args, "--output")?),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let (archive, origin, output) = (
        archive.ok_or_else(|| anyhow::anyhow!("--archive"))?,
        origin.ok_or_else(|| anyhow::anyhow!("--origin"))?,
        output.ok_or_else(|| anyhow::anyhow!("--output"))?,
    );
    anyhow::ensure!(
        !std::path::Path::new(&output).exists(),
        "refusing to overwrite"
    );

    let bytes = std::fs::read(&archive)?;
    let weights = VisualWeights::adapted(Arc::from(bytes.clone()))?;
    let device = Default::default();
    let packed = reader::ReaderParams::<B>::from_columns(
        PARAM_NAMES
            .iter()
            .map(|n| weights.parameter(n).map(|t| t.values))
            .collect::<anyhow::Result<_>>()?,
        &device,
    )?;
    let fp32 = reader::ReaderParams::<B>::from_checkpoint(std::path::Path::new(&origin), &device)?;

    // `ReaderParams` fields are public, so compare through them in PARAM_NAMES
    // order by rebuilding the same ordered list both sides.
    let per_tensor = |a: Vec<f32>, b: Vec<f32>| -> (f64, f32, usize) {
        let mut sq = 0f64;
        let mut m = 0f32;
        for (x, y) in a.iter().zip(&b) {
            let d = f64::from(x - y);
            sq += d * d;
            m = m.max((x - y).abs());
        }
        (sq.sqrt(), m, a.len())
    };

    let mut rows = Vec::new();
    let mut worst = (String::new(), 0f64);
    let mut total = 0f64;
    let mut nonzero = 0f64;
    for (index, name) in PARAM_NAMES.iter().enumerate() {
        let a = reader_column(&packed, index);
        let b = reader_column(&fp32, index);
        anyhow::ensure!(
            a.len() == b.len() && a.len() == PARAM_SHAPES[index].iter().product::<usize>(),
            "{name}: extent differs between paths"
        );
        let (l2, max, n) = per_tensor(a.to_vec(), b.to_vec());
        let norm = b
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            .sqrt();
        let rel = if norm > 0. { l2 / norm } else { 0. };
        if rel > worst.1 {
            worst = (name.to_string(), rel);
        }
        total += l2 * l2;
        nonzero += norm * norm;
        rows.push(serde_json::json!({
            "name": name, "shape": PARAM_SHAPES[index], "elements": n,
            "difference_l2": l2, "fp32_l2": norm, "relative_l2": rel, "max_abs": max,
        }));
    }
    let out = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-orientation-control",
        "archive": archive, "origin": origin,
        "tensors": rows.len(),
        "group_relative_l2": (total / nonzero).sqrt(),
        "worst_tensor": worst.0,
        "worst_relative_l2": worst.1,
        "per_tensor": rows,
        "expected": "float16 tensors agree to about 2e-4 relative; the twelve CQ2 records differ by their compaction error. A transposed read would show order-one error on a non-square CQ tensor.",
    });
    std::fs::write(&output, serde_json::to_vec_pretty(&out)?)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&out["group_relative_l2"])?
    );
    println!(
        "worst {} {:.4}",
        out["worst_tensor"],
        out["worst_relative_l2"].as_f64().unwrap_or(0.)
    );
    Ok(())
}

/// One reader parameter flattened in `PARAM_NAMES` order.
fn reader_column(p: &reader::ReaderParams<B>, index: usize) -> Vec<f32> {
    let v =
        |t: &burn::tensor::Tensor<B, 1>| t.clone().into_data().to_vec::<f32>().unwrap_or_default();
    let v2 =
        |t: &burn::tensor::Tensor<B, 2>| t.clone().into_data().to_vec::<f32>().unwrap_or_default();
    let v4 =
        |t: &burn::tensor::Tensor<B, 4>| t.clone().into_data().to_vec::<f32>().unwrap_or_default();
    match index {
        0 => v4(&p.w0),
        1 => v(&p.stage_norm[0]),
        2 => v4(&p.dw[0]),
        3 => v2(&p.pw[0]),
        4 => v(&p.stage_norm[1]),
        5 => v4(&p.dw[1]),
        6 => v2(&p.pw[1]),
        7 => v(&p.stage_norm[2]),
        8 => v4(&p.dw[2]),
        9 => v2(&p.pw[2]),
        10 => v(&p.stage_norm[3]),
        11 => v(&p.norm[0]),
        12 => v4(&p.mix[0]),
        13 => v2(&p.up[0]),
        14 => v2(&p.down[0]),
        15 => v(&p.norm[1]),
        16 => v4(&p.mix[1]),
        17 => v2(&p.up[1]),
        18 => v2(&p.down[1]),
        19 => v(&p.norm[2]),
        20 => v4(&p.mix[2]),
        21 => v2(&p.up[2]),
        22 => v2(&p.down[2]),
        23 => v(&p.norm[3]),
        24 => v4(&p.mix[3]),
        25 => v2(&p.up[3]),
        26 => v2(&p.down[3]),
        27 => v(&p.final_norm),
        28 => v2(&p.out_kernel),
        29 => v(&p.out_bias),
        other => panic!("reader index {other} has no accessor"),
    }
}
