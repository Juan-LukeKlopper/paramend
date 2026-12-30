//! Native Mirage OCR reader forward path.
//!
//! Runs the forward parity check defined in `src/reader.rs` against the pinned-reference
//! fixture, then the negative-path and control tests a parity suite needs in order to be
//! believable:
//!
//! 1. `checkpoint_shapes` — a transposed pointwise kernel, a reshaped output bias and a missing
//!    mix tensor must all be rejected by name, not silently accepted.
//! 2. `controls` — the same forward harness with one operator replaced by a plausible mistake
//!    (no padding on the token mixing, the tokens averaged instead of the three rows, the value
//!    and gate halves swapped) must miss the reference by at least `reader::CONTROL_MINIMUM`,
//!    otherwise the tolerances have no discriminating power. The identity control — the correct
//!    block through the same harness — must reproduce the native logits bitwise.
//! 3. `act_quant_identity` — with `act_quant = false` the flag really is the identity, comparing
//!    the logits bitwise against the same graph with the flag threaded through `Reader`.
//!
//! Usage: `reader_probe <fixture.json> [<mirage.safetensors>] [<mirage.cact>] <out.json>`.
//! Forward parity of an operator slice. No CTC loss, no training run, no OCR quality claim.
use anyhow::{Context, Result, ensure};
use burn::{
    backend::NdArray,
    tensor::{
        Tensor, TensorData, activation,
        backend::Backend,
        module::conv2d,
        ops::{ConvOptions, PadMode},
    },
};
use paramend::reader::{
    self, CONTROL_MINIMUM, Fixture, Reader, ReaderParams, mix_tokens, parameter_shapes,
    reader_frames,
};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type B = NdArray<f32>;

fn main() -> Result<()> {
    let started = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    ensure!(
        (3..=5).contains(&arguments.len()),
        "usage: reader_probe <fixture.json> [<mirage.safetensors>] [<mirage.cact>] <output.json>"
    );
    let fixture_path = Path::new(&arguments[1]);
    let (checkpoint_path, archive_path, output_path) = match arguments.len() {
        5 => (
            Some(Path::new(&arguments[2])),
            Some(Path::new(&arguments[3])),
            Path::new(&arguments[4]),
        ),
        4 => (
            Some(Path::new(&arguments[2])),
            None,
            Path::new(&arguments[3]),
        ),
        _ => (None, None, Path::new(&arguments[2])),
    };
    let fixture = Fixture::load(fixture_path)?;
    println!(
        "reader: mode {} frames cases {} block cases {} crops {} window widths {} act_quant {}",
        fixture.mode,
        fixture.frames_cases.len(),
        fixture.block_cases.len(),
        fixture.crops.len(),
        fixture.windows.digests.len(),
        fixture.act_quant.cases.len()
    );
    let parity = reader::verify_parity(fixture_path, checkpoint_path, archive_path)?;
    print_parity(&parity)?;

    let device = Default::default();
    let checkpoint_bytes = match checkpoint_path {
        Some(path) => Some(fs::read(path)?),
        None => None,
    };
    let synthetic = fixture.recipes.weights;
    let columns: Vec<Vec<f32>> = parameter_shapes()
        .iter()
        .map(|(_, shape)| {
            let count: usize = shape.iter().product();
            synthetic.values(count).unwrap_or_default()
        })
        .collect();
    let params = ReaderParams::<B>::from_columns(columns, &device)?;

    let checkpoint_shapes =
        wrong_checkpoint_shapes(&fixture, checkpoint_bytes.as_deref(), &device)?;
    let controls = controls(&fixture, &params)?;
    let act_quant = act_quant_identity(&fixture, &params)?;
    println!(
        "negative: checkpoint_shapes={} controls={} act_quant_identity={}",
        verdict(&checkpoint_shapes),
        verdict(&controls),
        verdict(&act_quant)
    );
    let passed = parity["passed"].as_bool() == Some(true)
        && verdict(&checkpoint_shapes)
        && verdict(&controls)
        && verdict(&act_quant);
    let report = json!({
        "schema_version": 1,
        "component": "Mirage OCR reader",
        "generated_by": "crates/paramend/examples/reader_probe.rs",
        "checkpoint": checkpoint_path,
        "archive": archive_path,
        "fixture": fixture_path,
        "parity": parity,
        "negative_tests": {
            "checkpoint_shapes": checkpoint_shapes,
            "controls": controls,
            "act_quant_identity": act_quant,
        },
        "passed": passed,
        "seconds": started.elapsed().as_secs_f64(),
        "limitations": [
            "forward parity only: no CTC loss and no training claim",
            "act_quant is verified as an operator and is off for every forward case, which is the reference's own default",
            "the 2-bit CQ weight fake quantiser is not implemented, so a full forward with act_quant on is out of scope",
            "charset comes from .cact entry 804; without an archive the fixture's own charset is used",
            "no end-to-end OCR claim: no image, no training, no accuracy number",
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
        "reader probe failed; inspect {}",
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

fn number(value: &serde_json::Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

/// One line per case and comparison, so the log alone carries the verdict.
fn print_parity(parity: &serde_json::Value) -> Result<()> {
    if let Some(frames) = parity["frames"].as_object() {
        for (name, case) in frames {
            let logits = &case["logits"];
            println!(
                "  frames {name}: max|Δ| {:.3e} (allowed {:.3e}, ratio {:.3}) l2relative {:.3e} (ratio {:.3}) path {} texts {} passed {}",
                number(&logits["max_absolute"]),
                number(&logits["allowed"]),
                number(&logits["absolute_ratio"]),
                number(&logits["l2_relative"]),
                number(&logits["l2_ratio"]),
                case["label_path_matches"],
                case["texts_match"],
                case["passed"],
            );
            if let Some(probability) = case["probability"].as_object() {
                println!(
                    "    softmax: max|Δ| {:.3e} (allowed {:.3e}) l2relative {:.3e} passed {}",
                    number(&probability["max_absolute"]),
                    number(&probability["allowed"]),
                    number(&probability["l2_relative"]),
                    probability["passed"],
                );
            }
        }
    }
    if let Some(blocks) = parity["blocks"].as_object() {
        for (name, case) in blocks {
            let output = &case["output"];
            println!(
                "  blocks {name}: max|Δ| {:.3e} (allowed {:.3e}, ratio {:.3}) l2relative {:.3e} passed {}",
                number(&output["max_absolute"]),
                number(&output["allowed"]),
                number(&output["absolute_ratio"]),
                number(&output["l2_relative"]),
                case["passed"],
            );
        }
    }
    if let Some(act_quant) = parity["act_quant"].as_object() {
        for (name, case) in act_quant {
            println!(
                "  act_quant {name}: max|Δ| {:.3e} (allowed {:.3e}) codes compared {} match {} passed {}",
                number(&case["output"]["max_absolute"]),
                number(&case["output"]["allowed"]),
                case["codes_compared"],
                case["codes_match"],
                case["passed"],
            );
        }
    }
    if let Some(crops) = parity["crops"].as_object() {
        for (name, case) in crops {
            println!(
                "  crop {name}: rect {} U {}/{} strip matches {} windows {} labels {} passed {}",
                case["rect_matches"],
                case["u"],
                case["reference_u"],
                case["strip_shape_matches"],
                case["windows"],
                case["labels_match"],
                case["passed"],
            );
        }
    }
    println!(
        "  window policy: {} widths, {} retained frames, mismatches {:?} tables {:?} passed {}",
        parity["window_policy"]["widths_compared"],
        parity["window_policy"]["retained_frames_compared"],
        parity["window_policy"]["mismatched_widths"],
        parity["window_policy"]["tables_mismatched"],
        parity["window_policy"]["passed"],
    );
    if let Some(ctc) = parity["ctc"].as_object() {
        let failed: Vec<&String> = ctc
            .iter()
            .filter(|(_, case)| case["passed"].as_bool() != Some(true))
            .map(|(name, _)| name)
            .collect();
        println!("  ctc: {} cases, failed {:?}", ctc.len(), failed);
    }
    println!("  charset: passed {}", parity["charset"]["passed"]);
    Ok(())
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

/// Deliberately wrong reader checkpoints must be rejected by name.
///
/// The synthetic columns stand in when no checkpoint is supplied: the mutation is applied to a
/// reassembled archive of those values, so the check runs in `cargo test` too.
fn wrong_checkpoint_shapes(
    fixture: &Fixture,
    checkpoint: Option<&[u8]>,
    device: &<B as Backend>::Device,
) -> Result<serde_json::Value> {
    let base = match checkpoint {
        Some(bytes) => extract(bytes)?,
        None => {
            let mut map = TensorMap::new();
            for (name, shape) in parameter_shapes() {
                let count: usize = shape.iter().product();
                let values = fixture.recipes.weights.values(count)?;
                let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                map.insert(name.to_owned(), (Dtype::F32, shape, data));
            }
            map
        }
    };
    let mut mutations: Vec<(&str, String, TensorMap)> = Vec::new();

    let mut transposed = base.clone();
    if let Some(entry) = transposed.get_mut("reader/pw_0/kernel") {
        entry.1 = vec![64, 32];
    }
    mutations.push((
        "reader/pw_0/kernel",
        "transposed 32x64 pointwise kernel, same element count".to_owned(),
        transposed,
    ));

    let mut reshaped = base.clone();
    if let Some(entry) = reshaped.get_mut("reader/out/bias") {
        entry.1 = vec![307, 1];
    }
    mutations.push((
        "reader/out/bias",
        "output bias reshaped to [307,1], same element count".to_owned(),
        reshaped,
    ));

    let mut missing = base.clone();
    missing.remove("reader/mix_2");
    mutations.push((
        "reader/mix_2",
        "missing depthwise tap tensor".to_owned(),
        missing,
    ));

    let mut half = base.clone();
    if let Some(entry) = half.get_mut("reader/up_0/kernel") {
        entry.0 = Dtype::F16;
        entry.2 = entry
            .2
            .chunks_exact(4)
            .flat_map(|b| {
                let value = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                // A truncated 16-bit value: still two bytes, so the element count halves.
                let small = (value * 1000.0) as i16;
                small.to_le_bytes()
            })
            .collect();
    }
    mutations.push((
        "reader/up_0/kernel",
        "F16-valued up kernel".to_owned(),
        half,
    ));

    let mut cases = serde_json::Map::new();
    let mut passed = true;
    for (name, description, map) in mutations {
        let changed = reassemble(&map)?;
        let outcome = ReaderParams::<B>::from_bytes(&changed, device);
        let (rejected, message) = match outcome {
            Ok(_) => (false, "accepted".to_owned()),
            Err(error) => {
                let names_the_tensor = matches!(
                    &error,
                    reader::ReaderError::Parameter { name: reported, .. } if reported.as_str() == name
                ) || matches!(
                    &error,
                    reader::ReaderError::Shape { context, .. } if context.as_str() == name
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
        "description": "wrong reader checkpoint tensors must fail closed and name the tensor",
        "cases": cases,
        "passed": passed,
    }))
}

/// The reference's `Reader.forward` transcribed by hand, with one operator optionally replaced by a
/// plausible mistake.
///
/// `variation == "correct"` writes out the whole graph with nothing injected. That transcription is
/// what the three mistake controls perturb, so [`controls`] first has to establish that the
/// transcription *is* the library graph — otherwise a mistake control that "misses the reference"
/// proves nothing about the library.
///
/// The transcription deliberately does not call [`reader::token_input`] or
/// [`reader::token_blocks`]: it spells the same arithmetic out with the individual primitives, so
/// agreeing with them is evidence rather than a tautology.
fn forward_variant(
    fixture: &Fixture,
    params: &ReaderParams<B>,
    variation: &str,
) -> Result<Vec<f32>> {
    let case = fixture
        .frames_cases
        .get("synthetic_single")
        .context("fixture has no synthetic_single frames case")?;
    let count: usize = case.input_shape.iter().product();
    let input = case.input_recipe.values(count)?;
    let device = Default::default();
    let j = Tensor::<B, 4>::from_data(
        TensorData::new(input, rank::<4>(&case.input_shape)?),
        &device,
    );
    let mut g = paramend::stem_cnorm(
        paramend::stem_conv3(j, params.w0.clone(), 2),
        params.stage_norm[0].clone(),
    );
    for index in 0..params.dw.len() {
        let y = if index == 0 {
            paramend::stem_dwconv(activation::silu(g), params.dw[index].clone(), 2)
        } else {
            reader::depthwise_strided(
                activation::silu(g),
                params.dw[index].clone(),
                [(2, 2), (2, 1), (2, 1)][index],
            )
        };
        g = paramend::stem_cnorm(
            paramend::stem_pw(y, params.pw[index].clone())?,
            params.stage_norm[index + 1].clone(),
        );
    }
    let [b, c, _, tokens] = g.dims();
    let z = activation::silu(g)
        .mean_dim(2)
        .reshape([b, c, tokens])
        .swap_dims(1, 2);
    // The four token blocks, with the mistake injected.
    let mut z = z;
    for index in 0..params.norm.len() {
        let h = paramend::stem_zc_norm(z.clone(), params.norm[index].clone(), 2);
        let taps = params.mix[index].clone().reshape([5, params.channels()]);
        let mixed = match variation {
            // Pad only the left of the token axis: a plausible transposition of the pad.
            "one_sided_pad" => mix_tokens_one_sided(h, taps)?,
            // The reference averages the three convolution rows of `G` into one token
            // (`silu(G).mean(2)`). Averaging dim 2 *again* here, over the channels instead of the
            // rows, is the same transposition one step later and is shape-valid only after a
            // re-expansion, so it is applied to the mixed tensor instead: the token axis is
            // replaced by its own mean over tokens.
            "wrong_mean_axis" => {
                let [batch, tokens_here, channels] = h.dims();
                let mean = h.clone().mean_dim(1).reshape([batch, 1, channels]);
                mean.expand([batch, tokens_here, channels])
            }
            _ => mix_tokens(h, taps)?,
        };
        let [batch, tokens_here, channels] = mixed.dims();
        let kernel = params.up[index].clone();
        let vg = mixed
            .reshape([batch * tokens_here, channels])
            .matmul(kernel)
            .reshape([batch, tokens_here, 2 * channels]);
        let (value, gate) = if variation == "swapped_halves" {
            (
                vg.clone().narrow(2, channels, channels),
                vg.narrow(2, 0, channels),
            )
        } else {
            (
                vg.clone().narrow(2, 0, channels),
                vg.narrow(2, channels, channels),
            )
        };
        let gated = value * activation::silu(gate);
        z = z.clone()
            + gated
                .reshape([batch * tokens_here, channels])
                .matmul(params.down[index].clone())
                .reshape([batch, tokens_here, channels]);
    }
    let normalised = paramend::stem_zc_norm(z, params.final_norm.clone(), 2);
    let [batch, tokens_here, channels] = normalised.dims();
    let logits = normalised
        .reshape([batch * tokens_here, channels])
        .matmul(params.out_kernel.clone())
        .reshape([batch, tokens_here, 307])
        + params.out_bias.clone().reshape([1, 1, 307]);
    values(logits)
}

/// `mix_tokens` with the token axis padded on one side only: shape-valid, wrong.
fn mix_tokens_one_sided(x: Tensor<B, 3>, taps: Tensor<B, 2>) -> Result<Tensor<B, 3>> {
    let [batch, tokens, channels] = x.dims();
    let [kernel, tap_channels] = taps.dims();
    ensure!(tap_channels == channels, "tap width");
    let pad = kernel / 2;
    let padded: Tensor<B, 4> = x
        .swap_dims(1, 2)
        .reshape([batch, channels, tokens, 1])
        .pad((0, 0, 0, 2 * pad), PadMode::Constant(0.0));
    let weight: Tensor<B, 4> = taps.transpose().reshape([channels, 1, kernel, 1]);
    let mixed = conv2d(
        padded,
        weight,
        None,
        ConvOptions::new([1, 1], [0, 0], [1, 1], channels),
    );
    Ok(mixed.reshape([batch, channels, tokens]).swap_dims(1, 2))
}

/// The negative controls the parity suite needs in order to be believable.
///
/// Two things are asserted, and they are deliberately different:
///
/// 1. **`transcription`** — the hand-written graph in [`forward_variant`] with nothing injected
///    must be *bitwise* identical to [`reader_frames`]. Both run the same backend on the same
///    input in the same process, so bit-equality is a real requirement here: any difference would
///    mean the transcription is not the library graph, and the mistake controls below would then
///    be measuring the transcription instead of the library. This is the only bitwise assertion in
///    the suite.
/// 2. **`identity`** — that transcription must also match the *reference* within the declared
///    [`reader::LOGITS`] bound. It cannot be bitwise: the reference is PyTorch float32, and the
///    fixture records the reference's own f32-versus-f64 spread (2.6% of the tolerance on this
///    recipe). Demanding `max|Δ| == 0` here would be demanding that a different library, in a
///    different language, in a different process, reproduce PyTorch's rounding bit for bit — a
///    property no correct port has, so the assertion would fail for a correct implementation and
///    pass only by accident.
fn controls(fixture: &Fixture, params: &ReaderParams<B>) -> Result<serde_json::Value> {
    let case = fixture
        .frames_cases
        .get("synthetic_single")
        .context("fixture has no synthetic_single frames case")?;
    let device = Default::default();
    let count: usize = case.input_shape.iter().product();
    let input = case.input_recipe.values(count)?;
    let j = Tensor::<B, 4>::from_data(
        TensorData::new(input, rank::<4>(&case.input_shape)?),
        &device,
    );
    let library = values(reader_frames(j, params, false)?)?;
    let transcribed = forward_variant(fixture, params, "correct")?;

    // 1. Same process, same backend, same graph written twice: this must be exact.
    let transcription = maximum_absolute(&transcribed, &library)?;
    let transcription_ok = transcription == 0.0;

    // 2. Against the reference, the declared bound applies — the same bound `verify_parity` uses.
    let identity = maximum_absolute(&transcribed, &case.logits)?;
    let allowed = reader::LOGITS.absolute
        + reader::LOGITS.relative
            * case
                .logits
                .iter()
                .map(|v| v.abs() as f64)
                .fold(0.0, f64::max);
    let identity_ok = identity <= allowed;

    let mut results = serde_json::Map::new();
    println!(
        "  control transcription: max|Δ| vs library {transcription:.3e} (must be exactly 0), passed {transcription_ok}"
    );
    results.insert(
        "transcription".to_owned(),
        json!({
            "max_absolute_vs_library": transcription,
            "passed": transcription_ok,
            "description": "the hand-written graph with nothing injected must be bitwise identical to reader_frames: same process, same backend, same input",
        }),
    );
    println!(
        "  control identity: max|Δ| vs fixture {identity:.3e} (allowed {allowed:.3e}), passed {identity_ok}"
    );
    results.insert(
        "identity".to_owned(),
        json!({
            "max_absolute_vs_fixture": identity,
            "allowed": allowed,
            "criterion": "logits",
            "passed": identity_ok,
            "description": "the correct graph must reproduce the reference within the declared logits bound, not bitwise: the reference is PyTorch float32 and its own f32-vs-f64 spread is a nonzero fraction of that bound",
        }),
    );
    let mut passed = transcription_ok && identity_ok;
    for variation in ["one_sided_pad", "wrong_mean_axis", "swapped_halves"] {
        let values = forward_variant(fixture, params, variation)?;
        let error = maximum_absolute(&values, &case.logits)?;
        let ok = error >= CONTROL_MINIMUM;
        println!(
            "  control {variation}: max|Δ| vs fixture {error:.3e} (must be >= {CONTROL_MINIMUM:.0e}), passed {ok}"
        );
        passed &= ok;
        results.insert(
            variation.to_owned(),
            json!({
                "max_absolute_vs_fixture": error,
                "minimum": CONTROL_MINIMUM,
                "passed": ok,
            }),
        );
    }
    Ok(json!({
        "description": "the correct graph must be bitwise identical to the library and inside the logits bound against the reference, while three plausible mistakes must miss the reference by >= CONTROL_MINIMUM",
        "cases": results,
        "passed": passed,
    }))
}

/// With `act_quant = false` the flag must be the identity, and the `Reader` surface must agree
/// with the free functions bitwise.
fn act_quant_identity(fixture: &Fixture, params: &ReaderParams<B>) -> Result<serde_json::Value> {
    let device = Default::default();
    let case = fixture
        .frames_cases
        .get("synthetic_single")
        .context("fixture has no synthetic_single frames case")?;
    let count: usize = case.input_shape.iter().product();
    let input = case.input_recipe.values(count)?;
    let j = Tensor::<B, 4>::from_data(
        TensorData::new(input, rank::<4>(&case.input_shape)?),
        &device,
    );
    let free = values(reader_frames(j.clone(), params, false)?)?;
    let off = values(Reader::new(params.clone()).forward(j.clone())?)?;
    let on = values(
        Reader::new(params.clone())
            .with_act_quant(true)
            .forward(j.clone())?,
    )?;
    let identity = maximum_absolute(&free, &off)?;
    // With the flag on and no zero operand the quantiser must change the answer: if it did not,
    // the flag would be silently ignored.
    let applied = maximum_absolute(&on, &free)?;
    let fixture_error = maximum_absolute(&free, &case.logits)?;
    let passed = identity == 0.0
        && applied > f32::EPSILON as f64
        && fixture_error
            <= number(&json!(reader::LOGITS.absolute))
                + reader::LOGITS.relative
                    * case
                        .logits
                        .iter()
                        .map(|v| v.abs() as f64)
                        .fold(0.0, f64::max);
    println!(
        "  act_quant: off-vs-free max|Δ| {identity:.3e}, on-vs-off max|Δ| {applied:.3e}, passed {passed}"
    );
    Ok(json!({
        "description": "with act_quant false the transform is the identity (bitwise); with it true the graph output changes, so the flag is read",
        "off_vs_free_max_absolute": identity,
        "on_vs_off_max_absolute": applied,
        "off_vs_fixture_max_absolute": fixture_error,
        "passed": passed,
    }))
}
