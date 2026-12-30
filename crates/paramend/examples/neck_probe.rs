//! Native Mirage dense neck and raw detection head.
//!
//! Runs the operator parity check defined in `src/neck.rs` against the pinned-reference
//! fixture, then the negative-path tests a parity suite needs in order to be believable:
//!
//! 1. `zero_mask` — an all-zero mask must make D exactly zero and the raw head exactly the
//!    bias, at every cell, bitwise.
//! 2. `box_free_cells` — with the reference masks, every cell outside `ms[8]` must carry
//!    D = 0 exactly and raw = bias exactly: no candidate can ever be produced there.
//! 3. `wrong_checkpoint_shape` — a transposed coarse kernel, a reshaped bias and a missing
//!    depthwise kernel must all be rejected by name, not silently accepted.
//! 4. `controls` — the same forward harness with a correct residual block reproduces the
//!    native D bitwise; with TF-"same" padding or with a transposed 128x128 pointwise
//!    kernel it must miss the reference by at least `neck::CONTROL_MINIMUM`. A control that
//!    still passed would prove the tolerances have no discriminating power.
//!
//! Usage: `neck_probe <fixture.json> <mirage.safetensors> <output.json>`.
//! This is operator parity, not detection training and not a selection/NMS/quality claim.
#[path = "../src/neck.rs"]
mod neck;
#[cfg(test)]
#[path = "../src/test_support.rs"]
mod test_support;
/// `src/neck.rs` addresses the stem primitives through `crate::stem` because it is a library
/// module. This probe compiles it as part of an example crate, whose root is not the library
/// root, so the same functions are aliased at the example's root. Nothing else is aliased:
/// the arithmetic is always the library's `stem::` implementation.
mod stem {
    pub use paramend::{stem_cnorm as cnorm, stem_dwconv as dwconv, stem_pw as pw};
}

use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{
        Tensor, TensorData, activation,
        module::conv2d,
        ops::{ConvOptions, PadMode},
    },
};
use neck::{CONTROL_MINIMUM, Case, Fixture, NeckParams, parameter_shapes};
use paramend::{stem_cnorm, stem_dwconv};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    ensure!(
        arguments.len() == 4,
        "usage: neck_probe <fixture.json> <mirage.safetensors> <output.json>"
    );
    let fixture_path = Path::new(&arguments[1]);
    let checkpoint_path = Path::new(&arguments[2]);
    let output_path = Path::new(&arguments[3]);
    let fixture = Fixture::load(fixture_path)?;
    let device = Default::default();
    let params = NeckParams::<B>::from_checkpoint(checkpoint_path, &device)
        .context("loading the neck tensors")?;
    println!(
        "neck: canvas {} side {} cases {} parameters {} elements {}",
        fixture.canvas,
        fixture.side,
        fixture.cases.len(),
        parameter_shapes().len(),
        params.elements()
    );

    let parity = neck::verify_parity(fixture_path, checkpoint_path)?;
    print_parity(&parity)?;

    let checkpoint_bytes = fs::read(checkpoint_path)?;
    let zero_mask = zero_mask_case(&fixture, &params)?;
    let box_free = box_free_cells(&fixture, &params)?;
    let wrong_shape = wrong_checkpoint_shape(&checkpoint_bytes)?;
    let controls = controls(&fixture, &params)?;
    println!(
        "negative: zero_mask={} box_free={} wrong_shape={} controls={}",
        verdict(&zero_mask),
        verdict(&box_free),
        verdict(&wrong_shape),
        verdict(&controls)
    );
    let passed = parity["passed"].as_bool() == Some(true)
        && verdict(&zero_mask)
        && verdict(&box_free)
        && verdict(&wrong_shape)
        && verdict(&controls);
    let report = json!({
        "schema_version": 1,
        "component": "Mirage dense neck + raw detection head",
        "generated_by": "crates/paramend/examples/neck_probe.rs",
        "backend": "Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU",
        "checkpoint": checkpoint_path,
        "fixture": fixture_path,
        "parity": parity,
        "negative_tests": {
            "zero_mask": zero_mask,
            "box_free_cells": box_free,
            "wrong_checkpoint_shape": wrong_shape,
            "controls": controls,
        },
        "passed": passed,
        "seconds": started.elapsed().as_secs_f64(),
        "limitations": [
            "neck and raw-head operator parity only",
            "no target assignment, no focal or smooth-L1 loss, no training claim",
            "no sigmoid, local maxima, thresholds, NMS or the 64/32 candidate caps: selection is inference and not differentiable",
            "no detection quality claim",
        ],
    });
    atomic_json(output_path, &report)?;
    println!(
        "{} -> {}",
        if passed { "PASSED" } else { "FAILED" },
        output_path.display()
    );
    ensure!(
        passed,
        "neck parity probe failed; inspect {}",
        output_path.display()
    );
    Ok(())
}

fn verdict(value: &serde_json::Value) -> bool {
    value["passed"].as_bool() == Some(true)
}

fn values<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}

fn maximum_absolute(actual: &[f32], expected: &[f32]) -> Result<f64> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "comparison lengths differ: {} vs {}",
        actual.len(),
        expected.len()
    );
    ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "nonfinite comparison"
    );
    Ok(actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (*a as f64 - *e as f64).abs())
        .fold(0.0f64, f64::max))
}

fn rank<const M: usize>(shape: &[usize]) -> Result<[usize; M]> {
    shape
        .try_into()
        .map_err(|_| anyhow::anyhow!("shape {shape:?} has rank {}, expected {M}", shape.len()))
}

fn atomic_json(path: &Path, value: &serde_json::Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let pending: PathBuf = path.with_extension("pending");
    fs::write(&pending, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&pending, path)?;
    Ok(())
}

/// One line per case and comparison, so the log alone carries the verdict.
fn print_parity(parity: &serde_json::Value) -> Result<()> {
    let cases = parity["cases"]
        .as_object()
        .context("parity report has no cases")?;
    for (name, case) in cases {
        let forward = &case["forward"];
        let raw = &case["raw_head"];
        println!(
            "case {name}: D max|Δ| {:.3e} (tol {:.1e}, ratio {:.3}) | raw max|Δ| {:.3e} (ratio {:.3}) | loss |Δ| {:.3e}",
            number(&forward["max_absolute"]),
            number(&forward["absolute_tolerance"]),
            number(&forward["absolute_ratio"]),
            number(&raw["max_absolute"]),
            number(&raw["absolute_ratio"]),
            number(&case["loss"]["absolute_error"]),
        );
        for input in ["e", "s16", "s8"] {
            let gradient = &case["input_gradients"][input];
            println!(
                "  d{input}: max|Δ| {:.3e} ratio {:.3} l2 delta {:.3e} relative ratio {:.3} passed {}",
                number(&gradient["max_absolute"]),
                number(&gradient["absolute_ratio"]),
                number(&gradient["l2_delta"]),
                number(&gradient["relative_ratio"]),
                gradient["passed"],
            );
        }
        let gradients = case["parameter_gradients"]
            .as_object()
            .context("case has no parameter gradients")?;
        let mut worst: (String, f64, f64) = (String::new(), 0.0, 0.0);
        let mut failed = Vec::new();
        for (tensor, comparison) in gradients {
            let ratio = number(&comparison["absolute_ratio"]);
            if ratio > worst.2 {
                worst = (
                    tensor.clone(),
                    number(&comparison["sample_max_absolute"]),
                    ratio,
                );
            }
            if comparison["passed"].as_bool() != Some(true) {
                failed.push(tensor.clone());
            }
        }
        println!(
            "  parameter gradients: {} tensors | worst {} sample max|Δ| {:.3e} ratio {:.3} | failed {:?}",
            gradients.len(),
            worst.0,
            worst.1,
            worst.2,
            failed
        );
    }
    Ok(())
}

fn number(value: &serde_json::Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

/// Tensors of one fixture case, rebuilt on the requested backend.
struct CaseInputs {
    e: Tensor<B, 3>,
    s16: Tensor<B, 4>,
    s8: Tensor<B, 4>,
    mask16: Tensor<B, 4>,
    mask8: Tensor<B, 4>,
}

fn case_inputs(case: &Case) -> Result<CaseInputs> {
    let device = Default::default();
    let (mask16_values, mask16_shape) = case
        .mask(false)
        .map_err(|e| anyhow::anyhow!("mask16: {e}"))?;
    let (mask8_values, mask8_shape) = case.mask(true).map_err(|e| anyhow::anyhow!("mask8: {e}"))?;
    Ok(CaseInputs {
        e: Tensor::<B, 3>::from_data(
            TensorData::new(case.e.clone(), rank::<3>(&case.e_shape)?),
            &device,
        ),
        s16: Tensor::<B, 4>::from_data(
            TensorData::new(case.s16.clone(), rank::<4>(&case.s16_shape)?),
            &device,
        ),
        s8: Tensor::<B, 4>::from_data(
            TensorData::new(case.s8.clone(), rank::<4>(&case.s8_shape)?),
            &device,
        ),
        mask16: Tensor::<B, 4>::from_data(
            TensorData::new(mask16_values.to_vec(), mask16_shape),
            &device,
        ),
        mask8: Tensor::<B, 4>::from_data(
            TensorData::new(mask8_values.to_vec(), mask8_shape),
            &device,
        ),
    })
}

/// An all-zero mask must annihilate the neck and leave the raw head at its bias exactly.
fn zero_mask_case(fixture: &Fixture, params: &NeckParams<B>) -> Result<serde_json::Value> {
    let device = Default::default();
    let mut cases = serde_json::Map::new();
    let mut passed = true;
    for (name, case) in &fixture.cases {
        let inputs = case_inputs(case)?;
        let mask16_shape: [usize; 4] = rank(&case.mask16_shape)?;
        let mask8_shape: [usize; 4] = rank(&case.mask8_shape)?;
        let d = neck::neck(
            inputs.e,
            inputs.s16,
            inputs.s8,
            Tensor::<B, 4>::zeros(mask16_shape, &device),
            Tensor::<B, 4>::zeros(mask8_shape, &device),
            params,
        )
        .map_err(|e| anyhow::anyhow!("zero-mask neck: {e}"))?;
        let d_shape = d.dims();
        let d_values = values(d.clone())?;
        let raw = neck::head(d, params).map_err(|e| anyhow::anyhow!("zero-mask head: {e}"))?;
        let raw_values = values(raw)?;
        let bias = values(params.head_bias.clone())?;
        let cells = raw_values.len() / bias.len();
        let d_zero = d_values.iter().all(|v| *v == 0.0);
        let raw_bias = raw_values
            .chunks_exact(bias.len())
            .all(|cell| cell == bias.as_slice());
        println!(
            "  zero_mask {name}: D{d_shape:?} exactly zero {d_zero} | raw {cells} cells equal bias {raw_bias}"
        );
        passed &= d_zero && raw_bias;
        cases.insert(
            name.clone(),
            json!({
                "d_shape": d_shape,
                "raw_cells": cells,
                "d_exactly_zero": d_zero,
                "raw_equals_bias_exactly": raw_bias,
                "passed": d_zero && raw_bias,
            }),
        );
    }
    Ok(json!({
        "description": "all-zero ms[16] and ms[8]: D must be exactly zero and raw exactly dense/bias",
        "cases": cases,
        "passed": passed,
    }))
}

/// Cells outside `ms[8]` carry no candidate: D is exactly zero and raw is exactly the bias.
fn box_free_cells(fixture: &Fixture, params: &NeckParams<B>) -> Result<serde_json::Value> {
    let mut cases = serde_json::Map::new();
    let mut passed = true;
    let mut masked_cells = 0usize;
    for (name, case) in &fixture.cases {
        let inputs = case_inputs(case)?;
        let mask8_values = case
            .mask(true)
            .map_err(|e| anyhow::anyhow!("mask8: {e}"))?
            .0
            .to_vec();
        let d = neck::neck(
            inputs.e,
            inputs.s16,
            inputs.s8,
            inputs.mask16,
            inputs.mask8,
            params,
        )
        .map_err(|e| anyhow::anyhow!("box-free neck: {e}"))?;
        let raw =
            neck::head(d.clone(), params).map_err(|e| anyhow::anyhow!("box-free head: {e}"))?;
        let [_, channels, height, width] = d.dims();
        ensure!(
            mask8_values.len() == height * width,
            "case {name}: ms[8] holds {} values for a {height}x{width} D",
            mask8_values.len()
        );
        let d_values = values(d)?;
        let raw_values = values(raw)?;
        let bias = values(params.head_bias.clone())?;
        let (mut cells, mut d_violation, mut raw_violation) = (0usize, 0.0f64, 0.0f64);
        for cell in 0..height * width {
            if mask8_values[cell] != 0.0 {
                continue;
            }
            cells += 1;
            for channel in 0..channels {
                let value = (d_values[channel * height * width + cell] as f64).abs();
                d_violation = d_violation.max(value);
            }
            for index in 0..bias.len() {
                let value =
                    (raw_values[cell * bias.len() + index] as f64 - bias[index] as f64).abs();
                raw_violation = raw_violation.max(value);
            }
        }
        // A case whose mask covers every cell has no box-free cell; that is not a failure, but
        // at least one case in the fixture must exercise the path.
        let ok = d_violation == 0.0 && raw_violation == 0.0;
        masked_cells += cells;
        println!(
            "  box_free {name}: {cells} cells outside ms[8], |D| max {d_violation:.3e}, |raw - bias| max {raw_violation:.3e}, clean {ok}"
        );
        passed &= ok;
        cases.insert(
            name.clone(),
            json!({
                "cells_outside_mask8": cells,
                "d_max_absolute": d_violation,
                "raw_minus_bias_max_absolute": raw_violation,
                "clean": ok,
            }),
        );
    }
    passed &= masked_cells > 0;
    Ok(json!({
        "description": "cells outside ms[8] must give D = 0 and raw = dense/bias exactly: the box-free path",
        "cells_outside_mask8_total": masked_cells,
        "cases": cases,
        "passed": passed,
    }))
}

type TensorMap = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

fn extract(bytes: &[u8]) -> Result<TensorMap> {
    let archive =
        SafeTensors::deserialize(bytes).map_err(|e| anyhow::anyhow!("checkpoint parse: {e:?}"))?;
    let mut map = TensorMap::new();
    for (name, _) in parameter_shapes() {
        let view = archive
            .tensor(name)
            .map_err(|e| anyhow::anyhow!("missing {name}: {e:?}"))?;
        map.insert(
            name.to_owned(),
            (view.dtype(), view.shape().to_vec(), view.data().to_vec()),
        );
    }
    Ok(map)
}

fn reassemble(map: &TensorMap) -> Result<Vec<u8>> {
    let views: Vec<(String, TensorView<'_>)> = map
        .iter()
        .map(|(name, (dtype, shape, data))| {
            Ok((
                name.clone(),
                TensorView::new(*dtype, shape.clone(), data)
                    .map_err(|e| anyhow::anyhow!("view {name}: {e:?}"))?,
            ))
        })
        .collect::<Result<_>>()?;
    safetensors::tensor::serialize(views, &None).map_err(|e| anyhow::anyhow!("serialize: {e:?}"))
}

/// Deliberately wrong checkpoints must be rejected by name.
fn wrong_checkpoint_shape(bytes: &[u8]) -> Result<serde_json::Value> {
    let device = Default::default();
    let base = extract(bytes)?;
    let mut mutations: Vec<(&str, String, TensorMap)> = Vec::new();

    let mut transposed = base.clone();
    if let Some(entry) = transposed.get_mut("dense/coarse/kernel") {
        entry.1 = vec![128, 512];
    }
    mutations.push((
        "dense/coarse/kernel",
        "transposed coarse kernel [128,512], same element count".to_owned(),
        transposed,
    ));

    let mut reshaped = base.clone();
    if let Some(entry) = reshaped.get_mut("dense/bias") {
        entry.1 = vec![5, 2];
    }
    mutations.push((
        "dense/bias",
        "reshaped bias [5,2], same element count".to_owned(),
        reshaped,
    ));

    let mut missing = base.clone();
    missing.remove("dense/neck_dw");
    mutations.push((
        "dense/neck_dw",
        "missing depthwise kernel".to_owned(),
        missing,
    ));

    let mut cases = serde_json::Map::new();
    let mut passed = true;
    for (name, description, map) in mutations {
        let changed = reassemble(&map)?;
        let outcome = NeckParams::<B>::from_bytes(&changed, &device);
        let (rejected, message) = match outcome {
            Ok(_) => (false, "accepted".to_owned()),
            Err(error) => {
                let names_the_tensor = matches!(
                    &error,
                    neck::NeckError::Parameter { name: reported, .. } if reported.as_str() == name
                ) || matches!(
                    &error,
                    neck::NeckError::Shape { context, .. } if context.as_str() == name
                );
                (names_the_tensor, format!("{error}"))
            }
        };
        println!("  wrong_shape {name}: rejected by name {rejected} | {message}");
        passed &= rejected;
        cases.insert(
            name.to_owned(),
            json!({
                "mutation": description,
                "rejected_by_name": rejected,
                "message": message,
                "bytes": changed.len(),
            }),
        );
    }
    Ok(json!({
        "description": "wrong checkpoint tensor shapes must fail closed and name the tensor",
        "cases": cases,
        "passed": passed,
    }))
}

/// The neck forward with a caller-supplied residual block, otherwise identical to `neck::neck`.
fn neck_with_blocks<F>(
    fixture: &Fixture,
    case: &Case,
    params: &NeckParams<B>,
    mut block: F,
) -> Result<Tensor<B, 4>>
where
    F: FnMut(Tensor<B, 4>, usize, Tensor<B, 4>) -> Result<Tensor<B, 4>>,
{
    let inputs = case_inputs(case)?;
    let side = fixture.side;
    let channels = *case.e_shape.get(2).context("e_shape has no channel axis")?;
    let eg = inputs.e.swap_dims(1, 2).reshape([1, channels, side, side]);
    let upsampled = neck::nearest_upsample(
        neck::pw(eg, params.project[0].clone())
            .map_err(|e| anyhow::anyhow!("coarse projection: {e}"))?,
        2,
    )
    .map_err(|e| anyhow::anyhow!("coarse upsample: {e}"))?;
    let mid = neck::pw(inputs.s16, params.project[1].clone())
        .map_err(|e| anyhow::anyhow!("mid projection: {e}"))?;
    let t = inputs.mask16.clone() * (upsampled + mid);
    let t = block(t, 0, inputs.mask16)?;
    let upsampled =
        neck::nearest_upsample(t, 2).map_err(|e| anyhow::anyhow!("fine upsample: {e}"))?;
    let fine = neck::pw(inputs.s8, params.project[2].clone())
        .map_err(|e| anyhow::anyhow!("fine projection: {e}"))?;
    let mut d = inputs.mask8.clone() * (upsampled + fine);
    for index in 1..4 {
        d = block(d, index, inputs.mask8.clone())?;
    }
    Ok(inputs.mask8 * activation::silu(stem_cnorm(d, params.norm[4].clone())))
}

/// `dwconv` with a misplaced 3x3 window: pad (2,0,2,0) instead of the reference's (1,1,1,1).
///
/// This keeps the output extent (4 + 2 - 3 + 1 = 4) so the surrounding graph still runs,
/// which is exactly why it is a useful control: it is shape-valid and numerically wrong.
fn dwconv_misaligned(x: Tensor<B, 4>, hw1c: Tensor<B, 4>) -> Tensor<B, 4> {
    let channels = x.dims()[1];
    conv2d(
        x.pad((2, 0, 2, 0), PadMode::Constant(0.0)),
        hw1c.permute([3, 2, 0, 1]),
        None,
        ConvOptions::new([1, 1], [0, 0], [1, 1], channels),
    )
}

fn dwconv_symmetric(x: Tensor<B, 4>, hw1c: Tensor<B, 4>) -> Tensor<B, 4> {
    stem_dwconv(x, hw1c, 1)
}

/// One residual block with a swappable depthwise operator and an optional transposed kernel.
fn residual_variant(
    input: Tensor<B, 4>,
    index: usize,
    mask: Tensor<B, 4>,
    params: &NeckParams<B>,
    dwconv: fn(Tensor<B, 4>, Tensor<B, 4>) -> Tensor<B, 4>,
    transpose_pw: bool,
) -> Result<Tensor<B, 4>> {
    let inner = dwconv(
        activation::silu(stem_cnorm(input.clone(), params.norm[index].clone())),
        params.dw[index].clone(),
    );
    let kernel = params.pw[index].clone();
    let kernel = if transpose_pw {
        kernel.transpose()
    } else {
        kernel
    };
    let projected = neck::pw(inner, kernel).map_err(|e| anyhow::anyhow!("projection: {e}"))?;
    Ok(mask * (input + projected))
}

/// Controls that must separate the correct neck from plausible mistakes.
///
/// The two `identity` controls compare against the *native* `neck::neck` output and must be
/// bitwise equal, which proves the harness and the reimplementation are faithful. The two
/// failing controls compare against the pinned-reference fixture D and must miss it by at
/// least `CONTROL_MINIMUM`, which proves the tolerances have discriminating power.
fn controls(fixture: &Fixture, params: &NeckParams<B>) -> Result<serde_json::Value> {
    let case = fixture
        .cases
        .get("masked")
        .context("fixture has no masked case")?;
    let inputs = case_inputs(case)?;
    let native = neck::neck(
        inputs.e,
        inputs.s16,
        inputs.s8,
        inputs.mask16,
        inputs.mask8,
        params,
    )
    .map_err(|e| anyhow::anyhow!("native neck: {e}"))?;
    let native_d = values(native)?;
    let mut results = serde_json::Map::new();
    let mut passed = true;

    // The library block through an equivalent harness must reproduce the native D bitwise.
    let reference = neck_with_blocks(fixture, case, params, |input, index, mask| {
        neck::res_block(
            input,
            params.norm[index].clone(),
            params.dw[index].clone(),
            params.pw[index].clone(),
            mask,
        )
        .map_err(|e| anyhow::anyhow!("residual block: {e}"))
    })?;
    let identity = maximum_absolute(&values(reference)?, &native_d)?;
    let identity_ok = identity == 0.0;
    passed &= identity_ok;
    println!("  control identity: max|Δ| vs native D {identity:.3e}, passed {identity_ok}");
    results.insert(
        "identity".to_owned(),
        json!({"max_absolute_vs_native": identity, "passed": identity_ok,
               "description": "neck::res_block through the control harness must reproduce the native D exactly"}),
    );

    // The same harness with a reimplemented-but-correct block: still bitwise equal.
    let rebuilt = neck_with_blocks(fixture, case, params, |input, index, mask| {
        residual_variant(input, index, mask, params, dwconv_symmetric, false)
    })?;
    let rebuilt_error = maximum_absolute(&values(rebuilt)?, &native_d)?;
    let rebuilt_ok = rebuilt_error == 0.0;
    passed &= rebuilt_ok;
    println!(
        "  control rebuilt_correct: max|Δ| vs native D {rebuilt_error:.3e}, passed {rebuilt_ok}"
    );
    results.insert(
        "rebuilt_correct".to_owned(),
        json!({"max_absolute_vs_native": rebuilt_error, "passed": rebuilt_ok,
               "description": "reimplemented correct block through the same harness must also be exact"}),
    );

    // Wrong padding placement: pad (2,0,2,0) instead of (1,1,1,1), same output extent.
    let wrong_padding = neck_with_blocks(fixture, case, params, |input, index, mask| {
        residual_variant(input, index, mask, params, dwconv_misaligned, false)
    })?;
    let padding = maximum_absolute(&values(wrong_padding)?, &case.d)?;
    let padding_ok = padding >= CONTROL_MINIMUM;
    passed &= padding_ok;
    println!(
        "  control wrong_padding: max|Δ| vs fixture D {padding:.3e} (must be >= {CONTROL_MINIMUM:.0e}), passed {padding_ok}"
    );
    results.insert(
        "wrong_padding".to_owned(),
        json!({"max_absolute_vs_fixture": padding, "minimum": CONTROL_MINIMUM, "passed": padding_ok,
               "description": "depthwise 3x3 window padded (2,0,2,0) instead of symmetric (1,1,1,1); output extent preserved"}),
    );

    // Wrong layout: a transposed 128x128 pointwise kernel is shape-valid and wrong.
    let wrong_layout = neck_with_blocks(fixture, case, params, |input, index, mask| {
        residual_variant(input, index, mask, params, dwconv_symmetric, true)
    })?;
    let layout = maximum_absolute(&values(wrong_layout)?, &case.d)?;
    let layout_ok = layout >= CONTROL_MINIMUM;
    passed &= layout_ok;
    println!(
        "  control transposed_pw: max|Δ| vs fixture D {layout:.3e} (must be >= {CONTROL_MINIMUM:.0e}), passed {layout_ok}"
    );
    results.insert(
        "transposed_pointwise".to_owned(),
        json!({"max_absolute_vs_fixture": layout, "minimum": CONTROL_MINIMUM, "passed": layout_ok,
               "description": "128x128 pointwise kernel transposed: shape-valid, numerically wrong"}),
    );

    // The same two failing controls on every other case, at the same threshold.
    for (name, other) in &fixture.cases {
        if name == "masked" {
            continue;
        }
        let padding = neck_with_blocks(fixture, other, params, |input, index, mask| {
            residual_variant(input, index, mask, params, dwconv_misaligned, false)
        })?;
        let layout = neck_with_blocks(fixture, other, params, |input, index, mask| {
            residual_variant(input, index, mask, params, dwconv_symmetric, true)
        })?;
        let padding_error = maximum_absolute(&values(padding)?, &other.d)?;
        let layout_error = maximum_absolute(&values(layout)?, &other.d)?;
        let ok = padding_error >= CONTROL_MINIMUM && layout_error >= CONTROL_MINIMUM;
        passed &= ok;
        println!(
            "  controls on {name}: wrong_padding {padding_error:.3e}, transposed_pw {layout_error:.3e}, passed {ok}"
        );
        results.insert(
            format!("controls_on_{name}"),
            json!({"wrong_padding_max_absolute": padding_error,
                   "transposed_pointwise_max_absolute": layout_error,
                   "minimum": CONTROL_MINIMUM, "passed": ok}),
        );
    }

    Ok(json!({
        "description": "the correct block must match the native neck bitwise while two plausible mistakes must miss the reference by >= CONTROL_MINIMUM",
        "cases": results,
        "passed": passed,
    }))
}
