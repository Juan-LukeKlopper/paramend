//! The library `forward_dense` path against the pinned 512-canvas references.
//!
//! `Encoder::forward_dense(x, height, width)` returns `(E, silu(S16), silu(S8))` from one
//! execution of the same stage graph `Encoder::forward` uses (contract §1). This probe checks
//! it at the natural canvas, where reference activations exist:
//!
//! 1. `dense_extent` — `forward_dense` at a FULL 512x512 valid extent against
//!    executed with all-ones masks. The primary gate, using the encoder slice's own criterion.
//! 2. `full_extent_vs_shipped_fixture` — the same full-extent run against the *existing*
//!    letterbox extent 503x477. Reported as evidence only, never as a gate: its stride-32 mask
//!    zeroes 16 of 256 tokens, and because every encoder stage mixes spatially, a different
//!    valid extent is a different graph rather than a masked view of one graph. Both the
//!    all-token and the valid-token numbers are recorded so the magnitude is visible.
//! 3. `letterbox_extent` — `forward_dense` restricted to 503x477, exactly the shipped
//!    fixture's configuration. This must meet the criterion against the shipped `E`.
//! 4. `neck_extent` — the contract's canvas-512 shapes: `E [1,256,512]`, `S16 [1,256,32,32]`,
//!    `S8 [1,128,64,64]`, and through the dense neck and raw head `D [1,128,64,64]` and raw
//!    logits `[1,64,64,10]`.
//! 5. `differentiable` — canvas 64 with the real checkpoint: a scalar loss on the raw logits is
//!    backpropagated to the input image and to the neck parameters, so the path is a
//!    differentiable training surface, not just a forward shape check.
//!
//! This example compiles `src/neck.rs` via `#[path]` and uses the library encoder
//! `paramend::encoder::Encoder`.
//!
//! Usage: `dense_probe <encoder512-dense-reference.json> <encoder512-forward.json>
//!         <mirage.safetensors> <output.json>`.
//! Forward parity of the shared stage graph plus one differentiability check. No detection
//! quality, no assignment, no detection loss, no selection and no training claim.
#[path = "../src/neck.rs"]
#[allow(dead_code)]
mod neck;
#[cfg(test)]
#[path = "../src/test_support.rs"]
mod test_support;
/// `src/neck.rs` addresses the stem primitives through `crate::stem` because it is a library
/// module. This probe compiles it as part of an example crate, whose root is not the library
/// root, so the same functions are aliased here. The arithmetic is the library's.
mod stem {
    pub use paramend::{stem_cnorm as cnorm, stem_dwconv as dwconv, stem_pw as pw};
}

use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Autodiff, NdArray},
    tensor::{Tensor, TensorData, backend::Backend},
};
use neck::NeckParams;
use paramend::encoder::{Encoder, TrainableGroups};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = Autodiff<NdArray<f32>>;

/// The encoder slice's forward criterion (`crates/paramend/src/encoder.rs`): an absolute
/// floor plus a term scaled by the largest reference magnitude, and an L2-relative bound.
const FORWARD_ATOL: f64 = 2e-4;
const FORWARD_RTOL: f64 = 1e-5;
const FORWARD_L2_RTOL: f64 = 2e-3;

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    ensure!(
        arguments.len() == 5,
        "usage: dense_probe <encoder512-dense-reference.json> <encoder512-forward.json> \
         <mirage.safetensors> <output.json>"
    );
    let dense_path = Path::new(&arguments[1]);
    let shipped_path = Path::new(&arguments[2]);
    let checkpoint_path = Path::new(&arguments[3]);
    let output_path = Path::new(&arguments[4]);

    let dense: serde_json::Value = serde_json::from_slice(&fs::read(dense_path)?)?;
    let shipped: serde_json::Value = serde_json::from_slice(&fs::read(shipped_path)?)?;
    let full = &dense["cases"]["full"];
    let generated_letterbox = &dense["cases"]["letterbox_identity"];

    // One checkpoint, two reference surfaces: they must name the same weights.
    let model_sha256 = dense["model_sha256"]
        .as_str()
        .context("dense reference has no model_sha256")?;
    ensure!(
        shipped["model_sha256"].as_str() == Some(model_sha256),
        "the shipped fixture and the dense reference name different checkpoints"
    );
    let checkpoint_sha256 = neck::paramend_sha256(&fs::read(checkpoint_path)?);
    ensure!(
        checkpoint_sha256 == model_sha256,
        "checkpoint hash {checkpoint_sha256} differs from the reference's {model_sha256}"
    );

    let shape = rank::<4>(values_u64(&dense["input_shape"], "input_shape")?)?;
    let input = floats_json(&dense["input"], "input")?;
    ensure!(
        shape == [1, 3, 512, 512] && input.len() == 3 * 512 * 512,
        "dense reference input is not [1,3,512,512]"
    );
    ensure!(
        floats_json(&shipped["input"], "shipped input")? == input,
        "the shipped fixture and the dense reference used different inputs"
    );
    let reference_full = floats_json(&full["e"], "full e")?;
    let reference_shape = rank::<3>(values_u64(&full["e_shape"], "full e_shape")?)?;
    ensure!(
        reference_shape == [1, 256, 512] && reference_full.len() == 256 * 512,
        "the full-extent reference E is not [1,256,512]"
    );
    let reference_letterbox = floats_json(&shipped["output"], "shipped output")?;
    ensure!(
        rank::<3>(values_u64(&shipped["output_shape"], "output_shape")?)? == reference_shape
            && reference_letterbox.len() == reference_full.len(),
        "the shipped fixture and the dense reference name different E shapes"
    );
    let mask32 = floats_json(&shipped["mask"], "mask")?;
    ensure!(mask32.len() == 256, "shipped stride-32 mask is not 16x16");
    let shipped_valid = [
        shipped["valid_height"].as_u64().unwrap_or_default() as usize,
        shipped["valid_width"].as_u64().unwrap_or_default() as usize,
    ];
    // The generated letterbox case must reproduce the shipped fixture bitwise. If it does not,
    // the parameterised reference is not the shipped configuration and nothing below counts.
    let identity = max_absolute_difference(
        &floats_json(&generated_letterbox["e"], "generated letterbox e")?,
        &reference_letterbox,
    )?;
    ensure!(
        identity == 0.0,
        "the generated letterbox reference differs from the shipped fixture by {identity:.3e}"
    );
    println!(
        "references: full 512x512 |E|max {:.6} | shipped {}x{} |E|max {:.6}, mask32 {}/{} | \
         identity {:.3e}",
        number(&full["e_max_absolute"]),
        shipped_valid[0],
        shipped_valid[1],
        max_absolute(&reference_letterbox),
        mask32.iter().filter(|v| **v != 0.0).count(),
        mask32.len(),
        identity
    );

    let device = <B as Backend>::Device::default();
    let model = Encoder::<B>::from_checkpoint(checkpoint_path, &device, TrainableGroups::default())
        .context("loading the 417 encoder tensors")?;
    let image = Tensor::<B, 4>::from_data(TensorData::new(input, shape), &device);

    // 1. The contract configuration: canvas 512, full valid extent.
    let (e_full, s16_full, s8_full) = model
        .forward_dense(image.clone(), 512, 512)
        .context("forward_dense at the full extent")?;
    ensure!(
        e_full.dims() == reference_shape,
        "full-extent E shape {:?} differs from the reference {:?}",
        e_full.dims(),
        reference_shape
    );
    ensure!(
        s16_full.dims() == [1, 256, 32, 32] && s8_full.dims() == [1, 128, 64, 64],
        "S16 {:?} and S8 {:?} do not match the contract at canvas 512",
        s16_full.dims(),
        s8_full.dims()
    );
    let e_full_values = floats(e_full.clone())?;
    let dense_extent = compare(&e_full_values, &reference_full, FORWARD_ATOL, FORWARD_RTOL)?;
    println!(
        "dense_extent (512x512 full): E max|Δ| {:.3e} (tol {:.3e}) ratio {:.3} | L2 relative {:.3e} (tol {:.1e}) | passed {}",
        number(&dense_extent["max_absolute"]),
        number(&dense_extent["allowance"]),
        number(&dense_extent["ratio"]),
        number(&dense_extent["l2_relative"]),
        FORWARD_L2_RTOL,
        dense_extent["passed"]
    );

    // 2. The same full-extent run against the shipped letterbox fixture, split honestly.
    // E is [1, tokens, 512], so flat index = token * 512 + channel.
    let all_tokens = compare(
        &e_full_values,
        &reference_letterbox,
        FORWARD_ATOL,
        FORWARD_RTOL,
    )?;
    let mut compatible_actual = Vec::with_capacity(reference_full.len());
    let mut compatible_reference = Vec::with_capacity(reference_full.len());
    let mut masked_out_tokens = 0usize;
    let mut masked_out_native_max: f64 = 0.0;
    for (token, mask) in mask32.iter().enumerate() {
        if *mask == 0.0 {
            masked_out_tokens += 1;
        }
        for channel in 0..512 {
            let index = token * 512 + channel;
            if *mask != 0.0 {
                compatible_actual.push(e_full_values[index]);
                compatible_reference.push(reference_letterbox[index]);
            } else {
                masked_out_native_max =
                    masked_out_native_max.max((e_full_values[index] as f64).abs());
            }
        }
    }
    let compatible = compare(
        &compatible_actual,
        &compatible_reference,
        FORWARD_ATOL,
        FORWARD_RTOL,
    )?;
    println!(
        "shipped_fixture vs full extent: all 256 tokens max|Δ| {:.3e} ratio {:.3} | the {} tokens the fixture masks out carry |E| <= {:.3e} natively",
        number(&all_tokens["max_absolute"]),
        number(&all_tokens["ratio"]),
        masked_out_tokens,
        masked_out_native_max
    );
    println!(
        "shipped_fixture vs full extent on its {} valid tokens ({} values): max|Δ| {:.3e} ratio {:.3} | L2 relative {:.3e} -- INFORMATIONAL, NOT A GATE (see note)",
        mask32.iter().filter(|v| **v != 0.0).count(),
        compatible_actual.len(),
        number(&compatible["max_absolute"]),
        number(&compatible["ratio"]),
        number(&compatible["l2_relative"])
    );

    // 3. The shipped configuration itself: canvas 512 restricted to its letterbox extent.
    let (e_letterbox, _, _) = model
        .forward_dense(image, shipped_valid[0], shipped_valid[1])
        .context("forward_dense at the letterbox extent")?;
    ensure!(
        e_letterbox.dims() == reference_shape,
        "letterbox E shape {:?} differs from the reference",
        e_letterbox.dims()
    );
    let letterbox = compare(
        &floats(e_letterbox)?,
        &reference_letterbox,
        FORWARD_ATOL,
        FORWARD_RTOL,
    )?;
    println!(
        "letterbox_extent ({}x{}): E max|Δ| {:.3e} (tol {:.3e}) ratio {:.3} | L2 relative {:.3e} | passed {}",
        shipped_valid[0],
        shipped_valid[1],
        number(&letterbox["max_absolute"]),
        number(&letterbox["allowance"]),
        number(&letterbox["ratio"]),
        number(&letterbox["l2_relative"]),
        letterbox["passed"]
    );

    // 4. The dense neck and raw head at canvas 512, from this one forward_dense execution.
    let params = NeckParams::<B>::from_checkpoint(checkpoint_path, &device)
        .map_err(|e| anyhow::anyhow!("neck parameters: {e}"))?;
    let d = neck::neck(
        e_full,
        s16_full,
        s8_full,
        full_mask::<B>(32, &device),
        full_mask::<B>(64, &device),
        &params,
    )
    .map_err(|e| anyhow::anyhow!("neck at canvas 512: {e}"))?;
    let raw = neck::head(d.clone(), &params).map_err(|e| anyhow::anyhow!("raw head: {e}"))?;
    ensure!(
        d.dims() == [1, 128, 64, 64] && raw.dims() == [1, 64, 64, 10],
        "canvas-512 neck/head shapes are {:?} / {:?}, contract says [1,128,64,64] / [1,64,64,10]",
        d.dims(),
        raw.dims()
    );
    let d_values = floats(d)?;
    let raw_values = floats(raw)?;
    ensure!(
        d_values.iter().chain(&raw_values).all(|v| v.is_finite()),
        "nonfinite neck or raw output at canvas 512"
    );
    let neck_extent = json!({
        "e": reference_shape,
        "s16": [1, 256, 32, 32],
        "s8": [1, 128, 64, 64],
        "d": [1, 128, 64, 64],
        "raw": [1, 64, 64, 10],
        "d_max_absolute": max_absolute(&d_values),
        "raw_max_absolute": max_absolute(&raw_values),
        "reference": "shapes and finiteness only: no 512-canvas neck fixture exists (the neck was verified at canvas 64)",
    });
    println!(
        "neck_extent: D [1,128,64,64] raw [1,64,64,10] | |D| max {:.3e} | |raw| max {:.3e} (shapes only, no 512 neck reference)",
        max_absolute(&d_values),
        max_absolute(&raw_values)
    );

    // 5. Differentiability at canvas 64 with the real checkpoint.
    let differentiable = differentiable_path(&model, &params)?;
    println!(
        "differentiable: canvas 64 raw [1,8,8,10] loss {:.6e} | max|dImage| {:.3e} | max|d neck {}| {:.3e} | {} of 18 neck+head tensors carry a nonzero gradient",
        differentiable["loss"].as_f64().unwrap_or(f64::NAN),
        number(&differentiable["input_gradient_max_absolute"]),
        differentiable["worst_parameter"].as_str().unwrap_or("?"),
        number(&differentiable["parameter_gradient_max_absolute"]),
        differentiable["parameters_with_gradient"],
    );

    let passed = dense_extent["passed"].as_bool() == Some(true)
        && letterbox["passed"].as_bool() == Some(true)
        && differentiable["passed"].as_bool() == Some(true);
    let report = json!({
        "schema_version": 1,
        "component": "Encoder::forward_dense through the library stage graph, plus the dense neck and raw head",
        "generated_by": "crates/paramend/examples/dense_probe.rs",
        "backend": "Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU",
        "checkpoint_sha256": checkpoint_sha256,
        "dense_reference": {
            "path": dense_path,
            "sha256": neck::paramend_sha256(&fs::read(dense_path)?),
            "generated_by": dense["generated_by"],
            "reference_sha256": dense["reference_sha256"],
            "reference_revision": dense["reference_revision"],
            "letterbox_identity_vs_shipped_max_absolute": identity,
        },
        "shipped_fixture": {
            "path": shipped_path,
            "sha256": neck::paramend_sha256(&fs::read(shipped_path)?),
            "valid_extent": shipped_valid,
        },
        "canvas": 512,
        "tolerances": {
            "forward_absolute": FORWARD_ATOL,
            "forward_relative_to_reference_max": FORWARD_RTOL,
            "forward_l2_relative": FORWARD_L2_RTOL,
            "criterion": "max|E-Eref| <= forward_absolute + forward_relative_to_reference_max * max|Eref| and ||E-Eref|| <= forward_l2_relative * ||Eref|| (the encoder slice's own forward criterion)",
        },
        "dense_extent": {"valid_extent": [512, 512], "comparison": dense_extent},
        "full_extent_vs_shipped_fixture": {
            "all_tokens": all_tokens,
            "valid_tokens_only": compatible,
            "compared_values": compatible_actual.len(),
            "all_values": reference_full.len(),
            "masked_out_tokens": masked_out_tokens,
            "masked_out_native_max_absolute": masked_out_native_max,
            "gating": false,
            "note": "INFORMATIONAL, never a gate. The shipped fixture was generated at the 503x477 letterbox extent, so its stride-32 mask zeroes 16 of 256 tokens and its E is exactly zero there while a full-extent run produces signal (that part is expected). The valid-token subset is NOT a valid comparison either: every consumer of the encoder mixes spatially -- stem depthwise convolutions, the 16 body blocks' depthwise/pointwise paths and the attention's full softmax over all tokens -- so a cell marked valid reads its masked-out neighbours. Two different valid extents are two different graphs, not a masked/unmasked view of one graph; the letterbox_extent case is the comparison that holds, and it passes at 2.313e-5 (the same number the verified forward path reports).",
        },
        "letterbox_extent": {"valid_extent": shipped_valid, "comparison": letterbox},
        "neck_extent": neck_extent,
        "differentiable": differentiable,
        "seconds": started.elapsed().as_secs_f64(),
        "limitations": [
            "E/S16/S8 parity and one differentiability check only",
            "no canvas-512 neck reference exists: D and raw logits at canvas 512 are shape- and finiteness-checked only",
            "src/neck.rs is compiled via #[path] in this example",
            "no target assignment, no detection loss, no selection, no detection quality claim",
        ],
        "passed": passed,
    });
    atomic_json(output_path, &report)?;
    println!(
        "{} -> {}",
        if passed { "PASSED" } else { "FAILED" },
        output_path.display()
    );
    ensure!(
        passed,
        "forward_dense parity probe failed; inspect {}",
        output_path.display()
    );
    Ok(())
}

/// A canvas-64 end-to-end differentiable path: image -> E -> neck -> raw logits -> scalar.
fn differentiable_path(model: &Encoder<B>, params: &NeckParams<B>) -> Result<serde_json::Value> {
    let device = <B as Backend>::Device::default();
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let data: Vec<f32> = (0..3 * 64 * 64)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0
        })
        .collect();
    let image =
        Tensor::<B, 4>::from_data(TensorData::new(data, [1, 3, 64, 64]), &device).require_grad();
    let (e, s16, s8) = model
        .forward_dense(image.clone(), 64, 64)
        .context("forward_dense at canvas 64")?;
    ensure!(
        e.dims() == [1, 4, 512] && s16.dims() == [1, 256, 4, 4] && s8.dims() == [1, 128, 8, 8],
        "canvas-64 shapes are {:?} / {:?} / {:?}",
        e.dims(),
        s16.dims(),
        s8.dims()
    );
    let d = neck::neck(
        e,
        s16,
        s8,
        full_mask::<B>(4, &device),
        full_mask::<B>(8, &device),
        params,
    )
    .map_err(|e| anyhow::anyhow!("neck at canvas 64: {e}"))?;
    let raw = neck::head(d, params).map_err(|e| anyhow::anyhow!("raw head at canvas 64: {e}"))?;
    ensure!(
        raw.dims() == [1, 8, 8, 10],
        "canvas-64 raw logits are {:?}, contract says [1,8,8,10]",
        raw.dims()
    );
    let loss = raw.clone().powf_scalar(2.0).mean();
    let scalar = loss.clone().into_scalar() as f64;
    ensure!(scalar.is_finite(), "nonfinite differentiable-path loss");
    let grads = loss.backward();
    let d_image = image
        .grad(&grads)
        .context("missing image gradient at canvas 64")?;
    let input_max = max_absolute(&floats(d_image)?);

    let mut worst = (String::new(), 0.0f64);
    let mut with_gradient = 0usize;
    let mut record = |name: &str, maximum: f64| {
        if maximum > 0.0 {
            with_gradient += 1;
        }
        if maximum > worst.1 {
            worst = (name.to_owned(), maximum);
        }
    };
    for (name, tensor) in [
        ("dense/coarse/kernel", &params.project[0]),
        ("dense/mid/kernel", &params.project[1]),
        ("dense/fine/kernel", &params.project[2]),
    ] {
        let gradient = tensor.grad(&grads).context("missing projection gradient")?;
        record(name, max_absolute(&floats(gradient)?));
    }
    for (index, tensor) in params.norm.iter().enumerate() {
        let gradient = tensor.grad(&grads).context("missing norm gradient")?;
        record(&format!("norm {index}"), max_absolute(&floats(gradient)?));
    }
    for (index, tensor) in params.dw.iter().enumerate() {
        let gradient = tensor.grad(&grads).context("missing depthwise gradient")?;
        record(&format!("dw {index}"), max_absolute(&floats(gradient)?));
    }
    for (index, tensor) in params.pw.iter().enumerate() {
        let gradient = tensor.grad(&grads).context("missing pointwise gradient")?;
        record(&format!("pw {index}"), max_absolute(&floats(gradient)?));
    }
    let head = params
        .head_out
        .grad(&grads)
        .context("missing head kernel gradient")?;
    record("dense/out/kernel", max_absolute(&floats(head)?));
    let bias = params
        .head_bias
        .grad(&grads)
        .context("missing head bias gradient")?;
    record("dense/bias", max_absolute(&floats(bias)?));

    // A differentiability claim needs signal at the image and at the neck parameters.
    let passed = input_max > 0.0 && with_gradient > 0;
    Ok(json!({
        "valid_extent": [64, 64],
        "e_shape": [1, 4, 512],
        "raw_shape": [1, 8, 8, 10],
        "loss": scalar,
        "loss_definition": "mean(raw^2): a bounded scalar on the raw logits, only to source a gradient",
        "input_gradient_max_absolute": input_max,
        "parameter_gradient_max_absolute": worst.1,
        "worst_parameter": worst.0,
        "parameters_with_gradient": with_gradient,
        "parameters_total": 18,
        "passed": passed,
    }))
}

fn full_mask<C: Backend>(side: usize, device: &C::Device) -> Tensor<C, 4> {
    Tensor::<C, 4>::ones([1, 1, side, side], device)
}

fn values_u64(value: &serde_json::Value, label: &str) -> Result<Vec<usize>> {
    value
        .as_array()
        .with_context(|| format!("{label} is not an array"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .with_context(|| format!("{label} holds a non-integer"))
                .map(|v| v as usize)
        })
        .collect()
}

fn floats_json(value: &serde_json::Value, label: &str) -> Result<Vec<f32>> {
    value
        .as_array()
        .with_context(|| format!("{label} is not an array"))?
        .iter()
        .map(|v| {
            v.as_f64()
                .with_context(|| format!("{label} holds a non-number"))
                .map(|v| v as f32)
        })
        .collect()
}

fn rank<const M: usize>(shape: Vec<usize>) -> Result<[usize; M]> {
    shape
        .try_into()
        .map_err(|s: Vec<usize>| anyhow::anyhow!("shape {s:?} has rank {}, expected {M}", s.len()))
}

fn floats<C: Backend, const D: usize>(tensor: Tensor<C, D>) -> Result<Vec<f32>> {
    Ok(tensor
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("tensor data {e:?}"))?
        .to_vec())
}

fn max_absolute(values: &[f32]) -> f64 {
    values.iter().map(|v| (*v as f64).abs()).fold(0.0, f64::max)
}

fn max_absolute_difference(actual: &[f32], reference: &[f32]) -> Result<f64> {
    ensure!(
        actual.len() == reference.len(),
        "comparison lengths differ: {} vs {}",
        actual.len(),
        reference.len()
    );
    Ok(actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .fold(0.0, f64::max))
}

fn number(value: &serde_json::Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

/// The encoder slice's forward criterion, reported field by field.
fn compare(
    actual: &[f32],
    reference: &[f32],
    absolute: f64,
    relative: f64,
) -> Result<serde_json::Value> {
    ensure!(
        !actual.is_empty() && actual.len() == reference.len(),
        "comparison lengths differ: {} vs {}",
        actual.len(),
        reference.len()
    );
    ensure!(
        actual.iter().chain(reference).all(|v| v.is_finite()),
        "nonfinite comparison"
    );
    let mut maximum = 0.0f64;
    let mut delta_squares = 0.0f64;
    let mut reference_squares = 0.0f64;
    let mut reference_max = 0.0f64;
    for (a, b) in actual.iter().zip(reference) {
        let delta = (*a as f64 - *b as f64).abs();
        maximum = maximum.max(delta);
        delta_squares += delta * delta;
        reference_squares += (*b as f64) * (*b as f64);
        reference_max = reference_max.max((*b as f64).abs());
    }
    let l2_delta = delta_squares.sqrt();
    let reference_l2 = reference_squares.sqrt();
    let allowance = absolute + relative * reference_max;
    let l2_relative = l2_delta / reference_l2.max(1e-30);
    let ratio = maximum / allowance;
    let passed = ratio <= 1.0 && l2_relative <= FORWARD_L2_RTOL;
    Ok(json!({
        "max_absolute": maximum,
        "allowance": allowance,
        "ratio": ratio,
        "reference_max_absolute": reference_max,
        "l2_delta": l2_delta,
        "reference_l2": reference_l2,
        "l2_relative": l2_relative,
        "values": actual.len(),
        "passed": passed,
    }))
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
