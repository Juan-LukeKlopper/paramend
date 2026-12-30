//! Native Mirage region memory (`Mirage.memory` slot construction).
//!
//! Runs the parity check defined in `src/semantic.rs::verify_parity` against the
//! pinned-reference fixture, plus the checks a semantic parity suite needs to be believable:
//!
//! 1. `checkpoint_mapping` — the inventory's own `sha256` must equal the checkpoint file's,
//!    each of the five slice tensors must be present with exactly the shape the loader requires
//!    and dtype `F32`, and every one of the 101 semantic-side tensors must be classified as
//!    either "read by the reference" (60) or "no reference forward path" (41).
//! 2. `reference_identity` — inside the fixture generator, the de-decorated harness against the
//!    untouched `@torch.inference_mode()` method. Gated here so a drifting harness cannot hide.
//! 3. `wrong_checkpoint_shape` — a transposed `slot_proj`, a reshaped `slot_pool`, a truncated
//!    embedding table, a missing `pe_gate`, a `pe_gate` widened to `[2]`, and an `F16` cast of
//!    `slot_norm` must all be rejected by name rather than silently accepted.
//! 4. `capability_status` — the per-sub-component status list, emitted as data so the report and
//!    the code cannot disagree: implemented / forward-tested / forward-verified /
//!    backward-tested / backward-verified / trainable, each with its evidence.
//! 5. `training_path` — the objective, the data it needs and whether that data exists.
//!
//! Usage: `semantic_probe <fixture.json> <mirage.safetensors> <inventory.json> <report.json>`.
//!
//! This is one bounded operator slice. It is NOT the decoder (which is autoregressive and
//! staged), NOT a semantic-understanding claim, and NOT a training run.
use anyhow::{Context, Result, ensure};
use burn::backend::{Autodiff, NdArray};
use paramend::semantic::{
    self, CELLS_ABSOLUTE, CONTROL_MINIMUM, EMBEDDING_ROWS, FORWARD_PATH_TENSORS, Fixture,
    IMPLEMENTATION_MAP, PATHLESS_TENSORS, REFERENCE_ROW_BASE, SLOTS_ABSOLUTE, SemanticParams,
    TRAINING_PATH, parameter_shapes,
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
        "usage: semantic_probe <fixture.json> <mirage.safetensors> <inventory.json> \
         <report.json>"
    );
    let fixture_path = Path::new(&arguments[1]);
    let checkpoint_path = Path::new(&arguments[2]);
    let inventory_path = Path::new(&arguments[3]);
    let report_path = Path::new(&arguments[4]);

    let fixture = Fixture::load(fixture_path).context("loading the semantic fixture")?;
    let device = Default::default();
    let params = SemanticParams::<B>::from_checkpoint(checkpoint_path, &device)
        .context("loading the semantic tensors")?;
    println!(
        "memory: {} cases, {} instances, {} parameters, {} elements",
        fixture.cases.len(),
        fixture
            .cases
            .values()
            .map(|case| case.boxes.len())
            .sum::<usize>(),
        parameter_shapes().len(),
        params.elements()
    );

    let checkpoint = checkpoint_mapping(inventory_path, checkpoint_path)?;
    println!(
        "checkpoint: inventory_sha {} slice {} forward-path {} pathless {}",
        checkpoint["inventory_sha256_matches_file"],
        checkpoint["slice_parameters_passed"],
        checkpoint["totals"]["forward_path_tensors"],
        checkpoint["totals"]["pathless_tensors"],
    );

    let parity = semantic::verify_parity(fixture_path, checkpoint_path, None)?;
    print_parity(&parity)?;

    let bytes = fs::read(checkpoint_path)?;
    let wrong_shape = wrong_checkpoint_shape(&bytes)?;
    println!("negative: wrong_shape={}", verdict(&wrong_shape));

    let status = capability_status(&parity, &checkpoint);
    for row in status["components"]
        .as_array()
        .context("status has no components")?
    {
        println!(
            "  status {:<38} {:<20} {}",
            row["component"].as_str().unwrap_or_default(),
            row["status"].as_str().unwrap_or_default(),
            row["evidence"].as_str().unwrap_or_default()
        );
    }

    let passed = parity["passed"].as_bool() == Some(true)
        && verdict(&checkpoint)
        && verdict(&wrong_shape)
        && status["passed"].as_bool() == Some(true);
    let report = json!({
        "schema_version": 1,
        "component": "Mirage region memory (`Mirage.memory` slot construction)",
        "generated_by": "crates/paramend/examples/semantic_probe.rs",
        "backend": "Burn 0.20.1 Autodiff<NdArray<f32>> F32 CPU",
        "checkpoint": checkpoint_path,
        "fixture": fixture_path,
        "inventory": inventory_path,
        "checkpoint_mapping": checkpoint,
        "parity": parity,
        "wrong_checkpoint_shape": wrong_shape,
        "capability_status": status,
        "training_path": TRAINING_PATH,
        "scope": {
            "verified": "the region-memory slot construction, forward and backward, on the \
                        pretrained tensors",
            "not_verified": [
                "the autoregressive Decoder (806-1022): 8 stacked _block calls, an engram cache \
                 indexed by previously emitted tokens, a self-attention k/v cache and a \
                 sinkhorn-routed four-lane residual. It is not one forward pass.",
                "decoder logits, generated grammar, or parse_decoded round-tripping",
                "the 41 mtp_*/name_head tensors, which no reference p[...] lookup reads",
                "any semantic-understanding quality metric",
                "any training run, fine-tune or optimiser step"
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
        "semantic parity probe failed; inspect {}",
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
        let cells = &case["cells"];
        let slots = &case["slots"];
        println!(
            "case {name}: {} instances, {} valid tokens | cells max|Δ| {:.3e} (tol {:.1e}, ratio \
             {:.3}) over {} | slots max|Δ| {:.3e} (tol {:.1e}, ratio {:.3}) over {}",
            number(&case["instances"]),
            number(&case["valid_tokens"]),
            number(&cells["max_absolute"]),
            number(&cells["absolute_tolerance"]),
            number(&cells["absolute_ratio"]),
            number(&cells["elements"]),
            number(&slots["max_absolute"]),
            number(&slots["absolute_tolerance"]),
            number(&slots["absolute_ratio"]),
            number(&slots["elements"]),
        );
        for (box_name, region) in case["regions"]
            .as_object()
            .context("case has no regions")?
            .iter()
        {
            println!(
                "  region {box_name:<20} centre {:>3} (ref {:>3}) cells {:>3} (ref {:>3}) forced \
                 {:<5} row {:>4} passed {}",
                number(&region["centre_token"]["rust"]),
                number(&region["centre_token"]["reference"]),
                number(&region["pooled_cells"]["rust"]),
                number(&region["pooled_cells"]["reference"]),
                region["forced_centre"]["rust"].as_bool().unwrap_or(false),
                number(&region["reference_row"]),
                region["passed"],
            );
        }
        for input in ["e", "d"] {
            let gradient = &case["input_gradients"][input];
            println!(
                "  d{input}: max|Δ| {:.3e} (tol {:.1e}, ratio {:.3}) over {} elements | l2 delta \
                 {:.3e} vs {:.3e}",
                number(&gradient["max_absolute"]),
                number(&gradient["absolute_tolerance"]),
                number(&gradient["absolute_ratio"]),
                number(&gradient["elements"]),
                number(&gradient["l2_delta"]),
                number(&gradient["reference_l2"]),
            );
        }
        let gradients = case["parameter_gradients"]
            .as_object()
            .context("case has no parameter gradients")?;
        for (tensor, comparison) in gradients {
            println!(
                "  d{tensor:<22} max|Δ| {:.3e} (tol {:.1e}, ratio {:.3}) | ref |g|max {:.3e} | \
                 passed {}",
                number(&comparison["max_absolute"]),
                number(&comparison["absolute_tolerance"]),
                number(&comparison["absolute_ratio"]),
                number(&comparison["reference_max_absolute"]),
                comparison["passed"],
            );
        }
        println!(
            "  tokenizer embedding rows exactly zero: {} | loss {:.8} vs reference {:.8} (|Δ| \
             {:.3e}) | reference identity worst {:.3e}",
            case["embedding_tokenizer_rows_exactly_zero"],
            number(&case["loss"]["rust"]),
            number(&case["loss"]["reference"]),
            number(&case["loss"]["absolute_error"]),
            number(&case["reference_identity"]["cells"])
                .max(number(&case["reference_identity"]["slots"])),
        );
        println!(
            "  reference conditioning (its own f32 vs f64): cells {:.3e} slots {:.3e} loss {:.3e}",
            number(&case["reference_conditioning"]["cells"]),
            number(&case["reference_conditioning"]["slots"]),
            number(&case["reference_conditioning"]["loss"]),
        );
    }
    let controls = &parity["controls"];
    for (variant, measurement) in controls["variants"]
        .as_object()
        .context("controls have no per-variant summary")?
    {
        println!(
            "  control {variant:<32} delta {:.3e} (floor {:.1e}, ratio {:>6.2}) passed {}",
            number(&measurement["worst_max_absolute"]),
            CONTROL_MINIMUM,
            number(&measurement["ratio_to_floor"]),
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
    println!(
        "  control determinism: two runs of the reference composition differ by {determinism_worst:.3e} \
         passed {determinism_ok}"
    );
    println!(
        "tolerances: cells {CELLS_ABSOLUTE:.1e} slots {SLOTS_ABSOLUTE:.1e} control floor \
         {CONTROL_MINIMUM:.1e}"
    );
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

/// Deliberately wrong checkpoints must be rejected by name, not silently accepted.
///
/// The `[2]`-widened `pe_gate` and the truncated embedding table are included because both are
/// the kind of change that would leave the arithmetic *runnable* while changing which reference
/// row names an instance — exactly the failure a shape check exists to stop.
fn wrong_checkpoint_shape(bytes: &[u8]) -> Result<serde_json::Value> {
    let device = Default::default();
    let base = extract(bytes)?;
    let mut mutations: Vec<(String, String, TensorMap)> = Vec::new();

    let mut transposed = base.clone();
    if let Some(entry) = transposed.get_mut("slot_proj/kernel") {
        entry.1 = vec![512, 192];
    }
    mutations.push((
        "slot_proj/kernel".to_owned(),
        "transposed slot projection [512,192], same element count".to_owned(),
        transposed,
    ));

    let mut reshaped = base.clone();
    if let Some(entry) = reshaped.get_mut("slot_pool/kernel") {
        entry.1 = vec![1024, 256];
    }
    mutations.push((
        "slot_pool/kernel".to_owned(),
        "reshaped pooling kernel [1024,256], same element count".to_owned(),
        reshaped,
    ));

    // A truncated embedding table would move every reference row by `8299 - 8296`... or simply
    // fail the shape check. Either way the loader must refuse it.
    let mut truncated = base.clone();
    if let Some(entry) = truncated.get_mut("embedding/embedding") {
        entry.1 = vec![EMBEDDING_ROWS - 3, 512];
        entry.2.truncate((EMBEDDING_ROWS - 3) * 512 * 4);
    }
    mutations.push((
        "embedding/embedding".to_owned(),
        format!("embedding table truncated to [{} ,512]", EMBEDDING_ROWS - 3),
        truncated,
    ));

    let mut missing = base.clone();
    missing.remove("pe_gate");
    mutations.push((
        "pe_gate".to_owned(),
        "missing positional-encoding gate".to_owned(),
        missing,
    ));

    let mut widened = base.clone();
    if let Some(entry) = widened.get_mut("pe_gate") {
        entry.1 = vec![2];
        entry.2.extend_from_slice(&0.0f32.to_le_bytes());
    }
    mutations.push((
        "pe_gate".to_owned(),
        "positional-encoding gate widened to [2]".to_owned(),
        widened,
    ));

    // A non-F32 dtype: `U32` keeps four bytes per element, so the byte count still matches and
    // only the dtype check stands between this file and a silently reinterpreted gain.
    let mut wrong_dtype = base.clone();
    if let Some(entry) = wrong_dtype.get_mut("slot_norm/scale") {
        entry.0 = Dtype::U32;
    }
    mutations.push((
        "slot_norm/scale".to_owned(),
        "slot norm stored as U32, dtype no longer F32".to_owned(),
        wrong_dtype,
    ));

    let mut cases = serde_json::Map::new();
    let mut passed = true;
    for (label, (name, description, map)) in mutations.into_iter().enumerate() {
        let changed = reassemble(&map)?;
        let outcome = SemanticParams::<B>::from_bytes(&changed, &device);
        let (rejected, message) = match outcome {
            Ok(_) => (false, "accepted".to_owned()),
            Err(error) => {
                let names_the_tensor = matches!(
                    &error,
                    semantic::SemanticError::Parameter { name: reported, .. } if *reported == name
                ) || matches!(
                    &error,
                    semantic::SemanticError::Shape { context, .. } if *context == name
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
        "description": "wrong semantic checkpoint tensors must fail closed and name the tensor",
        "cases": cases,
        "passed": passed,
    }))
}

/// Prove the slice's tensors are the real pretrained values and classify the whole semantic side.
fn checkpoint_mapping(inventory_path: &Path, checkpoint_path: &Path) -> Result<serde_json::Value> {
    let mut mapping = semantic::inventory_map(inventory_path, checkpoint_path)?;
    let file = semantic::paramend_sha256(&fs::read(checkpoint_path)?);
    let inventory: serde_json::Value = serde_json::from_slice(&fs::read(inventory_path)?)?;
    let pinned = inventory["sha256"].as_str().unwrap_or_default().to_owned();
    let slice_passed = mapping["slice_parameters"]
        .as_object()
        .map(|entries| {
            entries
                .values()
                .all(|entry| entry["passed"].as_bool() == Some(true))
        })
        .unwrap_or(false);
    let totals_match = mapping["totals"]["forward_path_tensors"].as_u64()
        == Some(FORWARD_PATH_TENSORS as u64)
        && mapping["totals"]["pathless_tensors"].as_u64() == Some(PATHLESS_TENSORS as u64);
    let map_rows = IMPLEMENTATION_MAP.len();
    mapping["inventory_sha256_matches_file"] = json!(pinned == file);
    mapping["slice_parameters_passed"] = json!(slice_passed);
    mapping["map_rows"] = json!(map_rows);
    mapping["reference_row_base"] = json!(REFERENCE_ROW_BASE);
    mapping["passed"] = json!(pinned == file && slice_passed && totals_match);
    Ok(mapping)
}

/// The per-sub-component status list, as data.
///
/// Six statuses are used, each strictly stronger than the last:
/// `implemented` (code exists) / `forward-tested` (unit tests on constructed inputs) /
/// `forward-verified` (full-array parity against the pinned reference inside a declared
/// tolerance, with a discriminating negative control) / `backward-tested` (a test asserts
/// gradients exist and are finite) / `backward-verified` (every gradient element matches the
/// reference inside a declared tolerance) / `trainable` (supervised by a real objective on real
/// data). A component is listed at exactly one status: the strongest one it has actually
/// reached, with the evidence named.
fn capability_status(
    parity: &serde_json::Value,
    checkpoint: &serde_json::Value,
) -> serde_json::Value {
    let parity_ok = parity["passed"].as_bool() == Some(true);
    let controls_ok = parity["controls"]["passed"].as_bool() == Some(true);
    let checkpoint_ok = checkpoint["passed"].as_bool() == Some(true);
    let mut components = Vec::new();
    let mut passed = true;

    let mut push = |component: &str, status: &str, evidence: String, passed_row: bool| {
        passed &= passed_row;
        components.push(json!({
            "component": component,
            "status": status,
            "evidence": evidence,
            "passed": passed_row,
        }));
    };

    push(
        "memory: region resolution",
        "forward-verified",
        "every case's centre token, extent count, pooled count, forced-centre flag and pooled \
         index list equal the fixture's; neither uses a tolerance because both are exact integers"
            .to_owned(),
        parity_ok,
    );
    push(
        "memory: cells block (E + sigmoid(pe_gate)*sincos_2d)",
        "forward-verified",
        format!(
            "full [256,512] array per case at {CELLS_ABSOLUTE:.1e}; pe_gate is the only parameter \
             on this path, so it is forward-verified but not separately gradient-checkable here"
        ),
        parity_ok,
    );
    push(
        "memory: slots block (slot_proj, slot_pool, slot_norm, embedding rows)",
        "forward-verified",
        format!("full [n,512] array per case at {SLOTS_ABSOLUTE:.1e}"),
        parity_ok,
    );
    push(
        "memory: slot construction",
        "backward-verified",
        "dE, dD and all five parameter gradients compared element-wise against the reference \
         (1e-6 inputs, 1e-7 wide parameters, 1e-9 pe_gate)"
            .to_owned(),
        parity_ok,
    );
    push(
        "memory: embedding reference-row isolation",
        "backward-verified",
        "all 8203 tokenizer rows receive exactly zero gradient, matching the reference; quoted \
         as an exact-zero property, not a tolerance"
            .to_owned(),
        parity_ok,
    );
    push(
        "memory: discrimination",
        "forward-verified",
        format!(
            "8 wrong compositions each miss the reference by >= {CONTROL_MINIMUM:.0e}; the \
             reference composition is bit-identical across repeated runs"
        ),
        controls_ok,
    );
    push(
        "memory: checkpoint provenance",
        "forward-verified",
        "inventory sha256 == checkpoint file sha256; five tensors name+shape+dtype matched"
            .to_owned(),
        checkpoint_ok,
    );
    push(
        "memory: training",
        "not trainable",
        "differentiable and optimiser-reachable, but the only reference-shipped objective \
         (teacher-forced decoder cross-entropy) needs (image -> decoded grammar) pairs, and no \
         local rights-cleared dataset carries them; the dataset contract marks \
         grounding/relations BLOCKED"
            .to_owned(),
        true,
    );
    push(
        "engrams_0/* + engrams_1/* (8 tensors)",
        "not implemented",
        "deferred: Decoder._engram is a per-token cache over previously emitted tokens \
         (engram_index hashes tokens[t-j]); a fixed-input forward is possible but the table \
         lookup is index-based rather than differentiable w.r.t. any input this slice owns"
            .to_owned(),
        true,
    );
    push(
        "stack/* (47 tensors: Decoder._block, _hmlp, step, decoder_forward)",
        "not implemented",
        "deferred: the decoder is autoregressive and staged — 8 _block calls per token, each \
         with self-attention over a k/v cache, cross-attention over M, a Hadamard-MLP, and a \
         sinkhorn-routed four-lane residual. It is a sequence of dependent steps, not one \
         forward pass, and it needs M from this slice plus emitted tokens"
            .to_owned(),
        true,
    );
    push(
        "mtp_block/*, mtp_combine, mtp_emb_norm, mtp_final_norm, name_head (41 tensors)",
        "not verifiable",
        "the pinned reference never reads them: the only three mentions of mtp_/name_head are \
         startswith filters that EXCLUDE them from export and checkpoint writing (reference.py \
         :375, :1732, :1837). No forward parity test is constructible, so none is claimed."
            .to_owned(),
        true,
    );
    json!({
        "description": "per-sub-component status, each at the strongest status it has reached",
        "statuses": [
            "implemented", "forward-tested", "forward-verified", "backward-tested",
            "backward-verified", "trainable"
        ],
        "components": components,
        "passed": passed,
    })
}
