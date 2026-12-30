//! Native Mirage mask and prototype pathway at gold boxes.
//!
//! Runs the forward/backward parity check defined in `src/mask.rs` against the pinned-reference
//! fixture, then the checks a mask parity suite needs in order to be believable:
//!
//! 1. `reference_identity` — inside the fixture generator, the exec'd differentiable harness
//!    against the untouched `Mirage.head`/`Mirage.masks`. Reported here as a pass/fail gate so a
//!    drifting harness cannot hide inside the fixture.
//! 2. `gold_box_masks` — every gold box in the fixture: centre pixel, `inside` cell count, the
//!    full composed mask, the logits, both BCE variants and the IoU/Dice pair.
//! 3. `programmatic_masks` — the shapes a mask implementation gets wrong for structural rather
//!    than numerical reasons, at real weights: a solid square, a border-touching box, a
//!    degenerate box, two overlapping instances kept separate, and the centre-cell-forced-true
//!    rule. Each has an exact expected answer computed from the pinned rule, not from the port.
//! 4. `wrong_checkpoint_shape` — a transposed prototype kernel, a reshaped pointwise kernel, the
//!    singular/plural `proto`/`protos` misspelling and a missing edge kernel must all be
//!    rejected by name rather than silently accepted.
//! 5. `controls` — the five wrong compositions and the determinism check from `mask::controls`.
//!
//! Every mask here is evaluated at a **gold box**: the box extent and its centre cell are
//! inputs. Nothing in this file decodes a detection head, chooses a confidence threshold or runs
//! NMS, so no number here is a predicted-box or end-to-end segmentation claim.
//!
//! Usage: `mask_probe <fixture.json> <mirage.safetensors> <report.json> <arrays.json>`.
use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Tensor, TensorData};
use paramend::mask::{
    self, CONTROL_MINIMUM, MASK_ABSOLUTE, MASK_RESOLUTION, MaskParams, PROTO_KERNEL,
    parameter_shapes,
};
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
        arguments.len() == 5,
        "usage: mask_probe <fixture.json> <mirage.safetensors> <report.json> <arrays.json>"
    );
    let fixture_path = Path::new(&arguments[1]);
    let checkpoint_path = Path::new(&arguments[2]);
    let report_path = Path::new(&arguments[3]);
    let arrays_path = Path::new(&arguments[4]);
    let fixture = mask::Fixture::load(fixture_path)?;
    let device = Default::default();
    let params = MaskParams::<B>::from_checkpoint(checkpoint_path, &device)
        .context("loading the mask tensors")?;
    println!(
        "mask: {} cases, {} gold boxes, {} parameters, {} elements",
        fixture.cases.len(),
        fixture
            .cases
            .values()
            .map(|case| case.boxes.len())
            .sum::<usize>(),
        parameter_shapes().len(),
        params.elements()
    );

    let parity = mask::verify_parity(fixture_path, checkpoint_path, Some(arrays_path))?;
    print_parity(&parity)?;

    let checkpoint_bytes = fs::read(checkpoint_path)?;
    let programmatic = programmatic_masks(&fixture)?;
    let wrong_shape = wrong_checkpoint_shape(&checkpoint_bytes)?;
    println!(
        "negative: programmatic={} wrong_shape={}",
        verdict(&programmatic),
        verdict(&wrong_shape)
    );

    let passed =
        parity["passed"].as_bool() == Some(true) && verdict(&programmatic) && verdict(&wrong_shape);
    let report = json!({
        "schema_version": 1,
        "component": "Mirage mask / prototype pathway (gold boxes)",
        "generated_by": "crates/paramend/examples/mask_probe.rs",
        "backend": "Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU",
        "checkpoint": checkpoint_path,
        "fixture": fixture_path,
        "arrays": arrays_path,
        "parity": parity,
        "programmatic_masks": programmatic,
        "wrong_checkpoint_shape": wrong_shape,
        "scope": {
            "evaluated_at": "gold boxes: the box extent [x0,y0,x1,y1] and its stride-8 centre \
                              cell are inputs to every mask here",
            "not_evaluated": [
                "predicted boxes: no raw detection output is decoded",
                "no confidence threshold is chosen and no NMS runs",
                "no end-to-end segmentation claim (encoder -> D/S4 -> masks at a predicted box)",
                "no training run and no quality claim"
            ]
        },
        "passed": passed,
        "seconds": started.elapsed().as_secs_f64(),
    });
    atomic_json(report_path, &report)?;
    println!(
        "{} -> {}",
        if passed { "PASSED" } else { "FAILED" },
        report_path.display()
    );
    ensure!(
        passed,
        "mask parity probe failed; inspect {}",
        report_path.display()
    );
    Ok(())
}

fn verdict(value: &serde_json::Value) -> bool {
    value["passed"].as_bool() == Some(true)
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

fn number(value: &serde_json::Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

/// One line per case and comparison, so the log alone carries the verdict.
fn print_parity(parity: &serde_json::Value) -> Result<()> {
    let cases = parity["cases"]
        .as_object()
        .context("parity report has no cases")?;
    for (name, case) in cases {
        let proto = &case["proto"];
        let coef = &case["coef"];
        println!(
            "case {name}: P max|Δ| {:.3e} (tol {:.1e}, ratio {:.3}) over {} elements | C max|Δ| {:.3e} (ratio {:.3}) over {}",
            number(&proto["max_absolute"]),
            number(&proto["absolute_tolerance"]),
            number(&proto["absolute_ratio"]),
            number(&proto["elements"]),
            number(&coef["max_absolute"]),
            number(&coef["absolute_ratio"]),
            number(&coef["elements"]),
        );
        let boxes = case["boxes"]
            .as_object()
            .context("case has no gold boxes")?;
        for (box_name, entry) in boxes {
            let mask = &entry["mask"];
            let logits = &entry["logits"];
            println!(
                "  {box_name:16} centre {:?} cells {:5} | mask max|Δ| {:.3e} (ratio {:.3}) | logits max|Δ| {} | loss_full |Δ| {:.3e} loss_box |Δ| {:.3e} | IoU {:.6} (ref {:.6}) Dice {:.6} | passed {}",
                entry["centre_pixel"],
                number(&entry["inside_cells"]),
                number(&mask["max_absolute"]),
                number(&mask["absolute_ratio"]),
                match logits.is_null() {
                    true => "n/a".to_owned(),
                    false => format!("{:.3e}", number(&logits["max_absolute"])),
                },
                number(&entry["loss_full"]["absolute_error"]),
                number(&entry["loss_box"]["absolute_error"]),
                number(&entry["metrics"]["rust"]["iou"]),
                number(&entry["metrics"]["reference"]["iou"]),
                number(&entry["metrics"]["rust"]["dice"]),
                entry["passed"],
            );
        }
        for input in ["d", "s4"] {
            let gradient = &case["input_gradients"][input];
            println!(
                "  d{input}: sample max|Δ| {:.3e} ratio {:.3} l2 delta {:.3e}",
                number(&gradient["sample_max_absolute"]),
                number(&gradient["absolute_ratio"]),
                number(&gradient["l2_absolute_error"]),
            );
        }
        let gradients = case["parameter_gradients"]
            .as_object()
            .context("case has no parameter gradients")?;
        let mut worst: (String, f64, f64) = (String::new(), 0.0, 0.0);
        let mut failed = Vec::new();
        let mut total_nonzero = 0usize;
        for (tensor, comparison) in gradients {
            total_nonzero += number(&comparison["nonzero"]) as usize;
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
            "  parameter gradients: {} tensors, {} nonzero entries | worst {} sample max|Δ| {:.3e} ratio {:.3} | failed {:?}",
            gradients.len(),
            total_nonzero,
            worst.0,
            worst.1,
            worst.2,
            failed
        );
        println!(
            "  loss {:.8} vs reference {:.8} (|Δ| {:.3e}) | reference identity worst {:.3e}",
            number(&case["loss"]["rust"]),
            number(&case["loss"]["reference"]),
            number(&case["loss"]["absolute_error"]),
            case["reference_identity"]
                .as_object()
                .map(|map| map.values().map(number).fold(0.0f64, f64::max))
                .unwrap_or(f64::NAN),
        );
    }
    let controls = &parity["controls"];
    for (variant, measurement) in controls["variants"]
        .as_object()
        .context("controls have no per-variant summary")?
    {
        println!(
            "  control {variant:18}: {} boxes scored, {} above the floor | delta {:.3e} .. {:.3e} (floor {:.1e}) passed {}",
            number(&measurement["boxes_scored"]),
            number(&measurement["boxes_above_minimum"]),
            number(&measurement["best_max_absolute"]),
            number(&measurement["worst_max_absolute"]),
            CONTROL_MINIMUM,
            measurement["passed"],
        );
    }
    let mut determinism_worst = 0.0f64;
    let mut determinism_ok = true;
    for entry in controls["cases"]
        .as_object()
        .context("controls have no cases")?
        .values()
    {
        determinism_worst = determinism_worst.max(number(&entry["determinism_max_absolute"]));
        determinism_ok &= entry["determinism_passed"].as_bool() == Some(true);
    }
    println!("  control determinism: worst max|Δ| {determinism_worst:.3e} passed {determinism_ok}");
    Ok(())
}

fn values<const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data: {e:?}"))?
        .to_vec())
}

fn rank<const M: usize>(shape: &[usize]) -> Result<[usize; M]> {
    shape
        .try_into()
        .map_err(|_| anyhow::anyhow!("shape {shape:?} has rank {}, expected {M}", shape.len()))
}

/// Exact answers for the structural cases, computed from the pinned rule and the port's own
/// independent arithmetic on the reference formula.
///
/// Every expected count here is derived by hand from `reference.py:711-718` inside this function
/// (closed-form index arithmetic, not a call into `mask::inside_box`), and the port's answer is
/// then required to equal it. That is the point: an off-by-one at the 128 grid is the most likely
/// defect in this module, and a test that asks the module what the answer is cannot find one.
fn programmatic_masks(fixture: &mask::Fixture) -> Result<serde_json::Value> {
    let device = Default::default();
    let mut results = serde_json::Map::new();
    let mut passed = true;

    // A closed-form extent count straight from the pinned test `(k + 0.5)/128 in [lo, hi]`:
    // the smallest k is ceil(128*lo - 0.5), the largest is floor(128*hi - 0.5).
    let axis = |low: f32, high: f32| -> (usize, usize) {
        let first = (128.0 * f64::from(low) - 0.5).ceil();
        let last = (128.0 * f64::from(high) - 0.5).floor();
        let first = first.clamp(0.0, 127.0) as usize;
        let last = last.clamp(-1.0, 127.0);
        if last < 0.0 || (last as usize) < first {
            (first, 0)
        } else {
            (first, last as usize - first + 1)
        }
    };

    // 1. A solid square: 0.25..0.75 on both axes gives columns 32..=95, so 64x64 cells.
    let (first, count) = axis(0.25, 0.75);
    let region = mask::inside_box([0.25, 0.25, 0.75, 0.75])?;
    let solid_ok =
        first == 32 && count == 64 && region.cells == 64 * 64 && region.centre == [64, 64];
    passed &= solid_ok;
    results.insert(
        "solid_square".to_owned(),
        json!({
            "canvas_box": [0.25, 0.25, 0.75, 0.75],
            "expected_first_index": first,
            "expected_cells": count * count,
            "expected_centre_pixel": [64, 64],
            "rust_cells": region.cells,
            "rust_centre_pixel": region.centre,
            "passed": solid_ok,
        }),
    );

    // 2. A box touching the border: 0..0.42 gives 0..=floor(53.26)=53, i.e. 54 columns; the
    //    origin pixel must be inside, which is the case an off-by-one loses first.
    let (first, count) = axis(0.0, 0.42);
    let region = mask::inside_box([0.0, 0.0, 0.42, 0.37]);
    let (rows_first, rows) = axis(0.0, 0.37);
    let border_ok = match &region {
        Ok(region) => {
            first == 0
                && count == 54
                && rows_first == 0
                && rows == 47
                && region.cells == rows * count
                && region.inside()[0] == 1.0
        }
        Err(_) => false,
    };
    passed &= border_ok;
    results.insert(
        "border_touching".to_owned(),
        json!({
            "canvas_box": [0.0, 0.0, 0.42, 0.37],
            "expected_first_index": [rows_first, first],
            "expected_extent": [rows, count],
            "expected_cells": rows * count,
            "rust_cells": region.as_ref().map(|region| region.cells).unwrap_or(0),
            "origin_inside": region.as_ref().map(|region| region.inside()[0]).unwrap_or(0.0),
            "passed": border_ok,
        }),
    );

    // 3. The unit box covers the whole grid: every one of the 16384 pixels is inside.
    let region = mask::inside_box([0.0, 0.0, 1.0, 1.0])?;
    let unit_ok = region.cells == 128 * 128 && region.inside().iter().all(|v| *v == 1.0);
    passed &= unit_ok;
    results.insert(
        "unit_box".to_owned(),
        json!({
            "canvas_box": [0.0, 0.0, 1.0, 1.0],
            "expected_cells": 128 * 128,
            "rust_cells": region.cells,
            "passed": unit_ok,
        }),
    );

    // 4. An empty/degenerate box: no pixel centre equals 0.5, so the extent test matches nothing
    //    and the forced centre pixel is the entire mask. `int(0.5 * 128) = 64` on both axes.
    let region = mask::inside_box([0.5, 0.5, 0.5, 0.5])?;
    let degenerate_cells = region.inside().iter().filter(|v| **v != 0.0).count();
    let degenerate_index = region
        .inside()
        .iter()
        .enumerate()
        .find(|(_, v)| **v != 0.0)
        .map(|(index, _)| index);
    let degenerate_ok = region.cells == 1
        && degenerate_cells == 1
        && region.centre == [64, 64]
        && degenerate_index == Some(64 * 128 + 64);
    passed &= degenerate_ok;
    results.insert(
        "degenerate_box".to_owned(),
        json!({
            "canvas_box": [0.5, 0.5, 0.5, 0.5],
            "expected_centre_pixel": [64, 64],
            "expected_flat_index": 64 * 128 + 64,
            "rust_centre_pixel": region.centre,
            "rust_flat_index": degenerate_index,
            "rust_cells": region.cells,
            "passed": degenerate_ok,
        }),
    );

    // 5. The centre-cell-forced-true rule at a corner: an inverted, empty box still yields the
    //    single pixel nearest its centre, and the clamp is 127.
    let corner = mask::inside_box([0.999, 0.999, 0.999, 0.999])?;
    let corner_ok =
        corner.cells == 1 && corner.centre == [127, 127] && corner.inside()[127 * 128 + 127] == 1.0;
    let inverted = mask::inside_box([0.7, 0.3, 0.5, 0.6])?;
    // int((0.3+0.6)/2*128) = int(57.6) = 57, int((0.7+0.5)/2*128) = int(76.8) = 76.
    let inverted_ok = inverted.cells == 1 && inverted.centre == [57, 76];
    passed &= corner_ok && inverted_ok;
    results.insert(
        "centre_rule_edges".to_owned(),
        json!({
            "passed": corner_ok && inverted_ok,
            "corner": {"canvas_box": [0.999, 0.999, 0.999, 0.999],
                       "expected_centre_pixel": [127, 127],
                       "rust_centre_pixel": corner.centre,
                       "rust_cells": corner.cells,
                       "passed": corner_ok},
            "inverted": {"canvas_box": [0.7, 0.3, 0.5, 0.6],
                         "expected_centre_pixel": [57, 76],
                         "rust_centre_pixel": inverted.centre,
                         "rust_cells": inverted.cells,
                         "passed": inverted_ok},
        }),
    );

    // 6. Instances are composed independently: the same box at two different centre cells of the
    //    fixture's own C and P must give two different masks, each exactly zero outside the box.
    let case = fixture
        .cases
        .get("signal")
        .context("fixture has no `signal` case")?;
    let prototypes = Tensor::<B, 4>::from_data(
        TensorData::new(case.proto.clone(), rank::<4>(&case.proto_shape)?),
        &device,
    );
    let coefficients = Tensor::<B, 4>::from_data(
        TensorData::new(case.coef.clone(), rank::<4>(&case.coef_shape)?),
        &device,
    );
    let box_coordinates = [0.3, 0.3, 0.7, 0.7];
    let first = mask::instance(
        prototypes.clone(),
        coefficients.clone(),
        box_coordinates,
        [32, 32],
    )?;
    let second = mask::instance(
        prototypes.clone(),
        coefficients.clone(),
        box_coordinates,
        [21, 21],
    )?;
    let first_values = values(first.probability.clone())?;
    let second_values = values(second.probability.clone())?;
    let repeat = mask::instance(prototypes, coefficients, box_coordinates, [32, 32])?;
    let repeat_values = values(repeat.probability)?;
    let outside: Vec<usize> = (0..MASK_RESOLUTION * MASK_RESOLUTION)
        .filter(|index| first.region.inside()[*index] == 0.0)
        .collect();
    let outside_zero = outside
        .iter()
        .all(|index| first_values[*index] == 0.0 && second_values[*index] == 0.0);
    let overlap_ok = first.region.cells == second.region.cells
        && first_values != second_values
        && first_values == repeat_values
        && outside_zero;
    passed &= overlap_ok;
    results.insert(
        "overlapping_instances".to_owned(),
        json!({
            "canvas_box": box_coordinates,
            "cells": [[32, 32], [21, 21]],
            "inside_cells": first.region.cells,
            "max_absolute_between_instances": first_values
                .iter()
                .zip(&second_values)
                .map(|(a, b)| (*a as f64 - *b as f64).abs())
                .fold(0.0f64, f64::max),
            "recomposed_max_absolute": first_values
                .iter()
                .zip(&repeat_values)
                .map(|(a, b)| (*a as f64 - *b as f64).abs())
                .fold(0.0f64, f64::max),
            "pixels_outside_are_exactly_zero": outside_zero,
            "pixels_outside": outside.len(),
            "passed": overlap_ok,
        }),
    );

    // 7. A full-array spread check on the fixture's own masks: the reference mask must be
    //    reproduced at every pixel, not just at the extreme one. The parity report already
    //    carries `max|Δ|`; this records how many pixels are inside `MASK_ABSOLUTE` so a single
    //    out-of-tolerance pixel cannot be read as "one noise spike".
    let mut spread = serde_json::Map::new();
    let mut spread_ok = true;
    for (case_name, case) in &fixture.cases {
        let prototypes = Tensor::<B, 4>::from_data(
            TensorData::new(case.proto.clone(), rank::<4>(&case.proto_shape)?),
            &device,
        );
        let coefficients = Tensor::<B, 4>::from_data(
            TensorData::new(case.coef.clone(), rank::<4>(&case.coef_shape)?),
            &device,
        );
        for entry in &case.boxes {
            let composed = mask::instance(
                prototypes.clone(),
                coefficients.clone(),
                entry.canvas_box,
                entry.cell,
            )?;
            let actual = values(composed.probability)?;
            let differing = actual
                .iter()
                .zip(&entry.mask)
                .filter(|(a, b)| (**a as f64 - **b as f64).abs() > MASK_ABSOLUTE)
                .count();
            spread_ok &= differing == 0;
            spread.insert(
                format!("{case_name}/{}", entry.name),
                json!({"pixels": actual.len(), "pixels_over_tolerance": differing}),
            );
        }
    }
    passed &= spread_ok;
    results.insert(
        "tolerance_spread".to_owned(),
        json!({
            "tolerance": MASK_ABSOLUTE,
            "cases": spread,
            "passed": spread_ok,
        }),
    );

    Ok(json!({
        "description": "structural mask cases with exact answers derived from the pinned rule, \
                        at the fixture's real checkpoint weights",
        "cases": results,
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
            .tensor(&name)
            .map_err(|e| anyhow::anyhow!("missing {name}: {e:?}"))?;
        map.insert(
            name,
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

/// Deliberately wrong checkpoints must be rejected by name, not silently accepted.
///
/// The `protos`/`proto` misspelling is included because the reference's name quirk is exactly the
/// kind of thing a port "fixes" by accident: if the loader quietly accepted `dense/proto/kernel`
/// the checkpoint would be wrong and the port would still run.
fn wrong_checkpoint_shape(bytes: &[u8]) -> Result<serde_json::Value> {
    let device = Default::default();
    let base = extract(bytes)?;
    let mut mutations: Vec<(&str, String, TensorMap)> = Vec::new();

    let mut transposed = base.clone();
    if let Some(entry) = transposed.get_mut(PROTO_KERNEL) {
        entry.1 = vec![32, 128];
    }
    mutations.push((
        PROTO_KERNEL,
        "transposed prototype kernel [32,128], same element count".to_owned(),
        transposed,
    ));

    let mut reshaped = base.clone();
    if let Some(entry) = reshaped.get_mut("dense/coef_pw_0/kernel") {
        entry.1 = vec![64, 256];
    }
    mutations.push((
        "dense/coef_pw_0/kernel",
        "reshaped pointwise kernel [64,256], same element count".to_owned(),
        reshaped,
    ));

    // Swap the singular and plural spelling of the prototype projection.
    let mut misspelled = base.clone();
    if let Some(entry) = misspelled.remove(PROTO_KERNEL) {
        misspelled.insert("dense/proto/kernel".to_owned(), entry);
    }
    mutations.push((
        PROTO_KERNEL,
        "renamed to the singular `dense/proto/kernel`, the spelling the reference does not use"
            .to_owned(),
        misspelled,
    ));

    let mut missing = base.clone();
    missing.remove("dense/edge/kernel");
    mutations.push((
        "dense/edge/kernel",
        "missing stride-4 edge projection".to_owned(),
        missing,
    ));

    let mut cases = serde_json::Map::new();
    let mut passed = true;
    for (label, (name, description, map)) in mutations.into_iter().enumerate() {
        let changed = reassemble(&map)?;
        let outcome = MaskParams::<B>::from_bytes(&changed, &device);
        let (rejected, message) = match outcome {
            Ok(_) => (false, "accepted".to_owned()),
            Err(error) => {
                let names_the_tensor = matches!(
                    &error,
                    mask::MaskError::Parameter { name: reported, .. } if reported == name
                ) || matches!(
                    &error,
                    mask::MaskError::Shape { context, .. } if context == name
                );
                (names_the_tensor, format!("{error}"))
            }
        };
        println!("  wrong_shape {name}: rejected by name {rejected} | {message}");
        passed &= rejected;
        cases.insert(
            format!("{label}: {name}"),
            json!({
                "tensor": name,
                "mutation": description,
                "rejected_by_name": rejected,
                "message": message,
                "bytes": changed.len(),
            }),
        );
    }
    Ok(json!({
        "description": "wrong mask checkpoint tensors must fail closed and name the tensor",
        "cases": cases,
        "passed": passed,
    }))
}
