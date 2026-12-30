//! Shared test-only support: mode parser, verified fixture loader, receipts, scratch roots.
//!
//! This module is compiled as `#[cfg(test)] mod test_support;` in `lib.rs` and included by
//! integration tests through `#[path = "../src/test_support.rs"] mod test_support;`. It uses only
//! `std`, `anyhow`, `serde_json` and `sha2`, and never exposes a production API.
//!
//! Invariants enforced here:
//!
//! * `PARAMEND_TEST_MODE` selects exactly `asset-free`, `asset-dependent` or `strict`.
//! * `PARAMEND_REQUIRE_PRETRAINED` is exactly `0` or `1`; conflicting combinations fail.
//! * Canonical environment inputs are validated explicitly; unrelated shell variables are
//!   ignored.
//! * A fixture is read only after its exact byte length and SHA-256 match the reviewed pin in
//!   `test_fixture_pins.json`; parsed JSON is validated against the pin metadata before the test
//!   compares anything. A missing or mismatched input is always an error, never a skip or a
//!   fallback. `asset-free` mode refuses every external fixture.
//! * `finish_check` writes a completion receipt with `create_new(true)` after the last
//!   comparison; an existing receipt is refused. In `strict` mode a receipt path and run nonce
//!   are mandatory.
//! * Scratch directories are isolated below `PARAMEND_TEST_SCRATCH`/`CARGO_TARGET_TMPDIR`/a unique
//!   temporary directory, never a `../../target` parent path, and are removed on drop.
#![allow(dead_code)]

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
pub use std::collections::BTreeMap;
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

/// The reviewed pins file embedded in the crate source (metadata only; no fixture bytes).
pub const PINS_JSON: &str = include_str!("test_fixture_pins.json");
pub const MODE_ENV: &str = "PARAMEND_TEST_MODE";
pub const REQUIRE_ENV: &str = "PARAMEND_REQUIRE_PRETRAINED";
pub const RECEIPT_ENV: &str = "PARAMEND_CHECK_RECEIPT_PATH";
pub const NONCE_ENV: &str = "PARAMEND_RUN_NONCE";
pub const CANDIDATE_ENV: &str = "PARAMEND_CANDIDATE_IDENTITY";
pub const SCRATCH_ENV: &str = "PARAMEND_TEST_SCRATCH";
pub const CHECKPOINT_ENV: &str = "PARAMEND_CHECKPOINT";
pub const LEGACY_CHECKPOINT_ENV: &str = "MIRAGE_CHECKPOINT";

/// Environment variables that carry external fixture or model assets. They must be unset in
/// `asset-free` mode and are rejected by the shared mode parser when they are not.
pub const ASSET_ENV_VARS: &[&str] = &[
    "PARAMEND_CHECKPOINT",
    "MIRAGE_CHECKPOINT",
    "PARAMEND_MIRAGE_ARCHIVE",
    "PARAMEND_CTC_FIXTURE",
    "PARAMEND_CTC_SHORT_FIXTURE",
    "PARAMEND_CTC_SHA256",
    "PARAMEND_READER_FIXTURE",
    "PARAMEND_AUX_REFERENCE",
    "PARAMEND_SEMANTIC_CAPTURE",
    "PARAMEND_SHARED_TEXT_CONFIG",
    "PARAMEND_LEGACY_TEXT_CONFIG",
    "PARAMEND_CQ_MASTER_INPUT",
    "PARAMEND_CLASS_CONFIG",
    "PARAMEND_CLASS_STATE",
    "PARAMEND_CLASS_IMAGE",
    "PARAMEND_GUI_MANIFEST",
    "PARAMEND_CONSUMER_SYNTHETIC",
    "PARAMEND_ONE_STEP_SYNTHETIC",
    "PARAMEND_STEM_FIXTURE",
    "PARAMEND_BODY_FIXTURE",
    "PARAMEND_HCONVGLU_FIXTURE",
    "PARAMEND_SUPERVISED_STEM_FIXTURE",
    "PARAMEND_NATIVE_STEM_FIXTURE",
    "PARAMEND_PREPROCESS_FIXTURE",
    "PARAMEND_FROZEN_FEATURES",
    "PARAMEND_ENCODER_STAGE_FIXTURES",
    "PARAMEND_ENCODER512_DENSE_REFERENCE",
    "PARAMEND_ENCODER512_FORWARD",
    "PARAMEND_NECK_FIXTURE",
    "PARAMEND_MASK_FIXTURE",
    "PARAMEND_SEMANTIC_FIXTURE",
    "PARAMEND_DECODER_BACKWARD_FIXTURE",
    "PARAMEND_PACKED_ATTENTION_FIXTURE",
    "PARAMEND_PACKED_BLOCK_FIXTURE",
    "PARAMEND_ROUTED_DECODER_FIXTURE",
    "PARAMEND_COMPACT_PROBE_FIXTURE",
    "PARAMEND_ONNX_PACKAGE",
    "PARAMEND_OCR_ONNX_PACKAGE",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    AssetFree,
    AssetDependent,
    Strict,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::AssetFree => "asset-free",
            Mode::AssetDependent => "asset-dependent",
            Mode::Strict => "strict",
        }
    }
}

/// Pure mode parser shared in shape with `scripts/verify/verify_common.py`.
///
/// `mode`/`cli` are the raw `PARAMEND_TEST_MODE` and optional `--mode` values; `require_pretrained`
/// is the raw `PARAMEND_REQUIRE_PRETRAINED` value if set; `asset_env_present` lists the non-empty
/// canonical asset variables found in the environment.
pub fn parse_mode_values(
    mode: Option<&str>,
    require_pretrained: Option<&str>,
    cli: Option<&str>,
    asset_env_present: &[String],
) -> Result<Mode> {
    if let Some(value) = cli
        && (value.is_empty() || !matches!(value, "asset-free" | "asset-dependent" | "strict"))
    {
        bail!("INVALID_MODE: --mode {value:?} is not asset-free|asset-dependent|strict");
    }
    let parsed_mode = match mode {
        None => None,
        Some("") => bail!("INVALID_MODE: PARAMEND_TEST_MODE is set to an empty value"),
        Some("asset-free") => Some(Mode::AssetFree),
        Some("asset-dependent") => Some(Mode::AssetDependent),
        Some("strict") => Some(Mode::Strict),
        Some(other) => bail!(
            "INVALID_MODE: PARAMEND_TEST_MODE {other:?} is not asset-free|asset-dependent|strict"
        ),
    };
    if let (Some(env), Some(flag)) = (mode, cli)
        && env != flag
    {
        bail!("MODE_CONFLICT: PARAMEND_TEST_MODE {env:?} disagrees with --mode {flag:?}");
    }
    let parsed_mode = match (parsed_mode, cli) {
        (Some(parsed), _) => Some(parsed),
        (None, Some("asset-free")) => Some(Mode::AssetFree),
        (None, Some("asset-dependent")) => Some(Mode::AssetDependent),
        (None, Some("strict")) => Some(Mode::Strict),
        (None, Some(other)) => {
            bail!("INVALID_MODE: --mode {other:?} is not asset-free|asset-dependent|strict")
        }
        (None, None) => None,
    };
    let require = match require_pretrained {
        None => None,
        Some("0") => Some(false),
        Some("1") => Some(true),
        Some(other) => bail!(
            "INVALID_REQUIRE_PRETRAINED: PARAMEND_REQUIRE_PRETRAINED {other:?} must be 0 or 1"
        ),
    };
    let effective = match parsed_mode {
        Some(Mode::AssetFree) => {
            if require == Some(true) {
                bail!("MODE_CONFLICT: PARAMEND_REQUIRE_PRETRAINED=1 conflicts with asset-free");
            }
            if !asset_env_present.is_empty() {
                bail!(
                    "MODE_CONFLICT: asset environment is set in asset-free mode: {}",
                    asset_env_present.join(", ")
                );
            }
            Mode::AssetFree
        }
        Some(Mode::AssetDependent) => {
            if require == Some(true) {
                bail!(
                    "MODE_CONFLICT: PARAMEND_REQUIRE_PRETRAINED=1 conflicts with asset-dependent; \
                     use strict"
                );
            }
            Mode::AssetDependent
        }
        Some(Mode::Strict) => {
            if require == Some(false) {
                bail!("MODE_CONFLICT: PARAMEND_REQUIRE_PRETRAINED=0 conflicts with strict");
            }
            Mode::Strict
        }
        None => match require {
            Some(true) => Mode::Strict,
            Some(false) | None => Mode::AssetDependent,
        },
    };
    Ok(effective)
}

/// Parse the current process environment through the single documented mode parser.
pub fn current_mode() -> Result<Mode> {
    let mode = match std::env::var(MODE_ENV) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!("INVALID_MODE: PARAMEND_TEST_MODE is not valid Unicode")
        }
    };
    let require = match std::env::var(REQUIRE_ENV) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!("INVALID_REQUIRE_PRETRAINED: PARAMEND_REQUIRE_PRETRAINED is not valid Unicode")
        }
    };
    let mut asset_env_present = Vec::new();
    for (key, value) in std::env::vars_os() {
        let key = key.to_string_lossy();
        let value = value.to_string_lossy();
        if value.is_empty() {
            continue;
        }
        if ASSET_ENV_VARS.contains(&key.as_ref()) {
            asset_env_present.push(key.into_owned());
        }
    }
    parse_mode_values(
        mode.as_deref(),
        require.as_deref(),
        None,
        &asset_env_present,
    )
}

fn env_nonempty(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => Some(value),
        _ => None,
    }
}

/// `PARAMEND_CHECKPOINT` is canonical; `MIRAGE_CHECKPOINT` is accepted alone, and a conflicting
/// simultaneous pair is an error rather than a silent preference.
pub fn canonical_checkpoint_env() -> Result<Option<String>> {
    let primary = env_nonempty(CHECKPOINT_ENV);
    let legacy = env_nonempty(LEGACY_CHECKPOINT_ENV);
    match (primary, legacy) {
        (Some(a), Some(b)) if a != b => bail!(
            "MODE_CONFLICT: PARAMEND_CHECKPOINT and MIRAGE_CHECKPOINT disagree; set only \
             PARAMEND_CHECKPOINT"
        ),
        (Some(a), _) => Ok(Some(a)),
        (None, Some(b)) => Ok(Some(b)),
        (None, None) => Ok(None),
    }
}

fn pins() -> Result<&'static Value> {
    static PINS: OnceLock<std::result::Result<Value, String>> = OnceLock::new();
    let parsed = PINS.get_or_init(|| {
        serde_json::from_str::<Value>(PINS_JSON)
            .map_err(|error| format!("PINS_PARSE_ERROR: {error}"))
    });
    match parsed {
        Ok(value) => Ok(value),
        Err(error) => bail!("{error}"),
    }
}

fn pins_array() -> Result<&'static Vec<Value>> {
    pins()?
        .get("pins")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("PINS_INVALID: pins array missing"))
}

pub fn pin(id: &str) -> Result<&'static Value> {
    pins_array()?
        .iter()
        .find(|entry| entry.get("fixture_id").and_then(Value::as_str) == Some(id))
        .ok_or_else(|| {
            anyhow!("UNKNOWN_FIXTURE_ID: {id} is not declared in test_fixture_pins.json")
        })
}

pub fn pin_sha256(id: &str) -> Result<String> {
    pin(id)?
        .get("sha256")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("FIXTURE_BLOCKED {id}: no reviewed SHA-256 pin"))
}

pub fn pin_env(id: &str) -> Result<String> {
    pin(id)?
        .get("env")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("PINS_INVALID: pin {id} has no env"))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[derive(Debug, Clone)]
pub struct VerifiedFixture {
    pub id: String,
    pub env: String,
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    pub sha256: String,
    pub value: Value,
    pub mode: Mode,
}

#[derive(Debug, Clone)]
pub struct VerifiedAsset {
    pub id: String,
    pub env: String,
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    pub sha256: String,
    pub mode: Mode,
}

#[derive(Debug, Clone)]
pub struct VerifiedFile {
    pub id: String,
    pub env: String,
    pub path: PathBuf,
    pub bytes_len: u64,
    pub sha256: String,
    pub mode: Mode,
}

#[derive(Debug, Clone)]
pub struct ShortCtc {
    pub value: Value,
    pub resolution: &'static str,
    pub short_sha256: Option<String>,
    pub full_sha256: Option<String>,
    pub path: Option<PathBuf>,
    pub mode: Mode,
}

fn ensure_external_allowed(id: &str, mode: Mode) -> Result<()> {
    if mode == Mode::AssetFree {
        bail!("EXTERNAL_FIXTURE_IN_ASSET_FREE: fixture {id} cannot be loaded in asset-free mode");
    }
    Ok(())
}

fn resolve_path(id: &str, pin_value: &Value) -> Result<(PathBuf, String)> {
    let status = pin_value
        .get("status")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("PINS_INVALID: pin {id} has no status"))?;
    if status != "available" {
        let reason = pin_value
            .get("blocked_reason")
            .and_then(Value::as_str)
            .unwrap_or("no reviewed fixture is available");
        bail!("FIXTURE_BLOCKED {id}: {reason}");
    }
    let env_name = pin_value
        .get("env")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("PINS_INVALID: pin {id} has no env"))?;
    let raw = if id == "fp32_checkpoint" {
        canonical_checkpoint_env()?
    } else {
        env_nonempty(env_name)
    };
    let raw = raw.ok_or_else(|| {
        anyhow!(
            "MISSING_REQUIRED_FIXTURE {id} {env_name}: explicit verified path required; in \
             asset-dependent mode preflight must record SKIPPED/BLOCKED before launch"
        )
    })?;
    if id == "full_ctc"
        && let Some(over) = env_nonempty("PARAMEND_CTC_SHA256")
    {
        let pinned = pin_value
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("PINS_INVALID: full_ctc has no sha256"))?;
        ensure!(
            over == pinned,
            "UNTRUSTED_HASH_OVERRIDE full_ctc: PARAMEND_CTC_SHA256 differs from the reviewed pin"
        );
    }
    Ok((PathBuf::from(raw), env_name.to_owned()))
}

fn read_verified_bytes(id: &str, pin_value: &Value, path: &Path) -> Result<(Vec<u8>, String)> {
    let bytes =
        fs::read(path).map_err(|error| anyhow!("BAD_PATH {id}: {}: {error}", path.display()))?;
    let expected_bytes = pin_value
        .get("bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("PINS_INVALID: pin {id} has no byte count"))?;
    ensure!(
        bytes.len() as u64 == expected_bytes,
        "SIZE_MISMATCH {id}: {} bytes, expected {expected_bytes}",
        bytes.len()
    );
    let expected_sha = pin_value
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("PINS_INVALID: pin {id} has no sha256"))?;
    let digest = sha256_hex(&bytes);
    ensure!(
        digest == expected_sha,
        "HASH_MISMATCH {id}: observed {digest}, expected {expected_sha}"
    );
    Ok((bytes, digest))
}

fn ctc_cases(value: &Value) -> Result<&Vec<Value>> {
    value
        .get("cases")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("METADATA_MISMATCH: cases array missing"))
}

fn validate_ctc_cases(id: &str, value: &Value) -> Result<()> {
    let cases = ctc_cases(value)?;
    for case in cases {
        let name = case
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}: case name missing"))?;
        let shape: Vec<usize> = serde_json::from_value(
            case.get("shape")
                .cloned()
                .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: shape missing"))?,
        )
        .with_context(|| format!("METADATA_MISMATCH {id}/{name}: shape"))?;
        ensure!(
            shape.len() == 3,
            "METADATA_MISMATCH {id}/{name}: shape rank {} != 3",
            shape.len()
        );
        let expected_len = shape.iter().product::<usize>();
        let hexes = case
            .get("logits_hex")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: logits_hex missing"))?;
        ensure!(
            hexes.len() == expected_len,
            "METADATA_MISMATCH {id}/{name}: {} logits for shape {shape:?}",
            hexes.len()
        );
        let mut logits_bytes = Vec::with_capacity(expected_len * 8);
        for text in hexes {
            let text = text
                .as_str()
                .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: logit hex not a string"))?;
            ensure!(
                text.len() == 16 && text.chars().all(|c| c.is_ascii_hexdigit()),
                "METADATA_MISMATCH {id}/{name}: logit hex {text:?} is not 16 hex digits"
            );
            let bits = u64::from_str_radix(text, 16)
                .with_context(|| format!("METADATA_MISMATCH {id}/{name}: logit hex {text:?}"))?;
            logits_bytes.extend_from_slice(&f64::from_bits(bits).to_le_bytes());
        }
        let digest = sha256_hex(&logits_bytes);
        ensure!(
            case.get("logits_sha256").and_then(Value::as_str) == Some(digest.as_str()),
            "METADATA_MISMATCH {id}/{name}: logits digest {digest} is not the recorded value"
        );
        let losses = case
            .get("torch_loss_none")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: torch_loss_none missing"))?;
        ensure!(
            losses.len() == shape[0],
            "METADATA_MISMATCH {id}/{name}: {} losses for batch {}",
            losses.len(),
            shape[0]
        );
        if let Some(gradients) = case.get("torch_loss_log_probability_gradients")
            && !gradients.is_null()
        {
            let gradients = gradients
                .as_array()
                .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: gradients not an array"))?;
            ensure!(
                gradients.len() == expected_len,
                "METADATA_MISMATCH {id}/{name}: {} gradient entries for {expected_len} logits",
                gradients.len()
            );
        }
        let targets = case
            .get("targets")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: targets missing"))?;
        let lengths = case
            .get("target_lengths")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: target_lengths missing"))?;
        let input_lengths = case
            .get("input_lengths")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}/{name}: input_lengths missing"))?;
        ensure!(
            targets.len() == shape[0]
                && lengths.len() == shape[0]
                && input_lengths.len() == shape[0],
            "METADATA_MISMATCH {id}/{name}: per-sample arrays disagree with batch {}",
            shape[0]
        );
    }
    Ok(())
}

fn schema_u64(schema: &serde_json::Map<String, Value>, key: &str) -> Option<u64> {
    schema.get(key).and_then(Value::as_u64)
}

/// Validate fixture metadata against the reviewed pin's `schema` object. Generic schema entries
/// compare top-level fixture fields; derived entries check counted structures. No expected value
/// is invented here: every field comes from `test_fixture_pins.json`.
pub fn validate_metadata(id: &str, value: &Value) -> Result<()> {
    let pin_value = pin(id)?;
    let Some(schema) = pin_value.get("schema").and_then(Value::as_object) else {
        return Ok(());
    };
    if id == "full_ctc" || id == "short_ctc" {
        validate_ctc_cases(id, value)?;
    }
    for (key, expected) in schema {
        match key.as_str() {
            // A newly projected cohort comes from the verified public full file.
            // The standalone short file retains its original parent digest.
            "source_fixture_sha256"
                if id == "short_ctc" && value["projection_from_full"] == true =>
            {
                ensure!(
                    value[key] == pin_sha256("full_ctc")?,
                    "METADATA_MISMATCH short_ctc: wrong projection source"
                );
            }
            "case_count" => {
                let actual = ctc_cases(value)?.len() as u64;
                ensure!(
                    Some(actual) == schema_u64(schema, key),
                    "METADATA_MISMATCH {id}: case_count observed {actual}, expected {expected}"
                );
            }
            "case_names" => {
                let expected_names: Vec<String> =
                    serde_json::from_value(expected.clone()).context("pin case_names")?;
                let observed: Vec<String> = ctc_cases(value)?
                    .iter()
                    .map(|case| {
                        case.get("name")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}: case name missing"))
                    })
                    .collect::<Result<_>>()?;
                ensure!(
                    observed == expected_names,
                    "METADATA_MISMATCH {id}: case names/order differ: observed {observed:?}, \
                     expected {expected_names:?}"
                );
            }
            "samples" => {
                if id == "full_ctc" || id == "short_ctc" {
                    let actual: u64 = ctc_cases(value)?
                        .iter()
                        .map(|case| {
                            case.get("shape")
                                .and_then(Value::as_array)
                                .and_then(|shape| shape.first())
                                .and_then(Value::as_u64)
                                .unwrap_or(0)
                        })
                        .sum();
                    ensure!(
                        actual == expected.as_u64().unwrap_or(u64::MAX),
                        "METADATA_MISMATCH {id}: samples observed {actual}, expected {expected}"
                    );
                } else {
                    let actual = value.get(key).ok_or_else(|| {
                        anyhow!("METADATA_MISMATCH {id}: fixture has no field {key}")
                    })?;
                    ensure!(
                        actual == expected,
                        "METADATA_MISMATCH {id}: field {key} observed {actual}, expected {expected}"
                    );
                }
            }
            "feasible_cases" | "infeasible_cases" => {
                let cases = ctc_cases(value)?;
                let feasible = cases
                    .iter()
                    .filter(|case| case.get("feasible").and_then(Value::as_bool) == Some(true))
                    .count() as u64;
                let actual = if key == "feasible_cases" {
                    feasible
                } else {
                    cases.len() as u64 - feasible
                };
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            "gradient_cases" | "gradient_elements" => {
                let mut cases = 0u64;
                let mut elements = 0u64;
                for case in ctc_cases(value)? {
                    if let Some(gradients) = case.get("torch_loss_log_probability_gradients")
                        && let Some(array) = gradients.as_array()
                    {
                        cases += 1;
                        elements += array.len() as u64;
                    }
                }
                let actual = if key == "gradient_cases" {
                    cases
                } else {
                    elements
                };
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            "parameter_shape_count" | "parameter_shapes_count" => {
                let actual = value
                    .get("parameter_shapes")
                    .and_then(Value::as_object)
                    .map(|map| map.len() as u64)
                    .unwrap_or(0);
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            "case_parameter_shapes_count" => {
                let actual = value
                    .get("case")
                    .and_then(|case| case.get("parameter_shapes"))
                    .and_then(Value::as_object)
                    .map(|map| map.len() as u64)
                    .unwrap_or(0);
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            "frames_case_count" | "block_case_count" | "crop_count" | "ctc_case_count" => {
                let field = match key.as_str() {
                    "frames_case_count" => "frames_cases",
                    "block_case_count" => "block_cases",
                    "crop_count" => "crops",
                    _ => "ctc_cases",
                };
                let actual = value
                    .get(field)
                    .and_then(Value::as_object)
                    .map(|map| map.len() as u64)
                    .unwrap_or(0);
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            "act_quant_case_count" | "act_quant_guards_count" => {
                let actual = if key == "act_quant_case_count" {
                    value
                        .get("act_quant")
                        .and_then(|aq| aq.get("cases"))
                        .and_then(Value::as_object)
                        .map(|map| map.len() as u64)
                        .unwrap_or(0)
                } else {
                    value
                        .get("guards")
                        .and_then(|guards| guards.get("act_quant"))
                        .and_then(|aq| aq.get("cases"))
                        .and_then(Value::as_object)
                        .map(|map| map.len() as u64)
                        .unwrap_or(0)
                };
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            "window_digest_count" => {
                let actual = value
                    .get("windows")
                    .and_then(|windows| windows.get("digests"))
                    .and_then(Value::as_array)
                    .map(|arr| arr.len() as u64)
                    .unwrap_or(0);
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            "charset_length" => {
                let charset = value
                    .get("charset")
                    .and_then(|charset| charset.get("charset"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}: charset missing"))?;
                let actual = charset.chars().count() as u64;
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: charset_length observed {actual}, expected {expected}"
                );
                let declared = value
                    .get("charset")
                    .and_then(|charset| charset.get("length"))
                    .and_then(Value::as_u64);
                ensure!(
                    declared == Some(actual),
                    "METADATA_MISMATCH {id}: declared charset length {declared:?} != {actual}"
                );
            }
            "charset_entry" => {
                let actual = value
                    .get("charset")
                    .and_then(|charset| charset.get("charset_entry"))
                    .and_then(Value::as_u64);
                ensure!(
                    actual == expected.as_u64(),
                    "METADATA_MISMATCH {id}: charset_entry {actual:?} != {expected}"
                );
            }
            "guards_passed" => {
                let actual = value
                    .get("guards")
                    .and_then(|guards| guards.get("passed"))
                    .and_then(Value::as_bool);
                ensure!(
                    actual == expected.as_bool(),
                    "METADATA_MISMATCH {id}: guards.passed {actual:?} != {expected}"
                );
            }
            "frames_guards_count" => {
                let actual = value
                    .get("guards")
                    .and_then(|guards| guards.get("frames"))
                    .and_then(Value::as_object)
                    .map(|map| map.len() as u64)
                    .unwrap_or(0);
                ensure!(
                    actual == expected.as_u64().unwrap_or(u64::MAX),
                    "METADATA_MISMATCH {id}: {key} observed {actual}, expected {expected}"
                );
            }
            _ => {
                let actual = value
                    .get(key)
                    .ok_or_else(|| anyhow!("METADATA_MISMATCH {id}: fixture has no field {key}"))?;
                ensure!(
                    actual == expected,
                    "METADATA_MISMATCH {id}: field {key} observed {actual}, expected {expected}"
                );
            }
        }
    }
    Ok(())
}

/// Load a JSON fixture: mode check, explicit env path, exact size/hash, parse and metadata
/// validation all happen before the caller sees the value.
pub fn load_verified_json(id: &str) -> Result<VerifiedFixture> {
    let mode = current_mode()?;
    ensure_external_allowed(id, mode)?;
    let pin_value = pin(id)?;
    let (path, env) = resolve_path(id, pin_value)?;
    let (bytes, sha256) = read_verified_bytes(id, pin_value, &path)?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|error| anyhow!("PARSE_ERROR {id}: {}: {error}", path.display()))?;
    validate_metadata(id, &value).with_context(|| format!("fixture {id}"))?;
    Ok(VerifiedFixture {
        id: id.to_owned(),
        env,
        path,
        bytes,
        sha256,
        value,
        mode,
    })
}

/// Load a binary fixture fully into memory after exact size/hash verification.
pub fn load_verified_bytes(id: &str) -> Result<VerifiedAsset> {
    let mode = current_mode()?;
    ensure_external_allowed(id, mode)?;
    let pin_value = pin(id)?;
    let (path, env) = resolve_path(id, pin_value)?;
    let (bytes, sha256) = read_verified_bytes(id, pin_value, &path)?;
    Ok(VerifiedAsset {
        id: id.to_owned(),
        env,
        path,
        bytes,
        sha256,
        mode,
    })
}

/// Verify a large file by streaming SHA-256 without retaining its bytes.
pub fn load_verified_file(id: &str) -> Result<VerifiedFile> {
    let mode = current_mode()?;
    ensure_external_allowed(id, mode)?;
    let pin_value = pin(id)?;
    let (path, env) = resolve_path(id, pin_value)?;
    let expected_bytes = pin_value
        .get("bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("PINS_INVALID: pin {id} has no byte count"))?;
    let expected_sha = pin_value
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("PINS_INVALID: pin {id} has no sha256"))?;
    let mut file = fs::File::open(&path)
        .map_err(|error| anyhow!("BAD_PATH {id}: {}: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| anyhow!("BAD_PATH {id}: {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        total += read as u64;
        hasher.update(&buffer[..read]);
    }
    ensure!(
        total == expected_bytes,
        "SIZE_MISMATCH {id}: {total} bytes, expected {expected_bytes}"
    );
    let digest: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    ensure!(
        digest == expected_sha,
        "HASH_MISMATCH {id}: observed {digest}, expected {expected_sha}"
    );
    Ok(VerifiedFile {
        id: id.to_owned(),
        env,
        path,
        bytes_len: total,
        sha256: digest,
        mode,
    })
}

pub fn load_verified_checkpoint() -> Result<VerifiedFile> {
    load_verified_file("fp32_checkpoint")
}

fn projected_short_from_full(full: &Value, full_sha: &str, short_pin: &Value) -> Result<Value> {
    let cases = ctc_cases(full)?;
    ensure!(
        cases.len() == 18,
        "COHORT_MISMATCH short_ctc: full fixture has {} cases, expected 18",
        cases.len()
    );
    let expected_names: Vec<String> = short_pin
        .get("schema")
        .and_then(|schema| schema.get("case_names"))
        .cloned()
        .map(serde_json::from_value::<Vec<String>>)
        .transpose()
        .context("short pin case_names")?
        .ok_or_else(|| anyhow!("PINS_INVALID: short_ctc pin has no case_names"))?;
    let observed: Vec<String> = cases
        .iter()
        .take(14)
        .map(|case| {
            case.get("name")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| anyhow!("METADATA_MISMATCH short_ctc: case name missing"))
        })
        .collect::<Result<_>>()?;
    ensure!(
        observed == expected_names,
        "COHORT_MISMATCH short_ctc: first 14 full case names differ from the short pin: {observed:?}"
    );
    let mut projected = full.clone();
    projected["cases"] = Value::Array(cases.iter().take(14).cloned().collect());
    projected["source_fixture_sha256"] = Value::String(full_sha.to_owned());
    if let Some(scope) = short_pin
        .get("schema")
        .and_then(|schema| schema.get("scope"))
        .and_then(Value::as_str)
    {
        projected["scope"] = Value::String(scope.to_owned());
    }
    projected["projection_from_full"] = Value::Bool(true);
    validate_metadata("short_ctc", &projected)?;
    Ok(projected)
}

/// Resolve the short CTC cohort: verified short file, verified named projection of the full
/// fixture, or both (with exact case-object equality). No other cohort or fallback is accepted.
pub fn load_short_ctc() -> Result<ShortCtc> {
    let mode = current_mode()?;
    ensure_external_allowed("short_ctc", mode)?;
    let short_pin = pin("short_ctc")?;
    let full_pin = pin("full_ctc")?;
    let short_env = pin_env("short_ctc")?;
    let full_env = pin_env("full_ctc")?;
    let short_path = env_nonempty(&short_env);
    let full_path = env_nonempty(&full_env);
    let short_pin_sha = pin_sha256("short_ctc")?;
    let full_pin_sha = pin_sha256("full_ctc")?;
    match (short_path, full_path) {
        (None, None) => bail!(
            "MISSING_REQUIRED_FIXTURE short_ctc {short_env}/{full_env}: supply the verified \
             short fixture or the verified full fixture for the named projection"
        ),
        (Some(path), None) => {
            let path = PathBuf::from(path);
            let (bytes, sha) = read_verified_bytes("short_ctc", short_pin, &path)?;
            ensure!(
                sha == short_pin_sha,
                "HASH_MISMATCH short_ctc: {sha} != {short_pin_sha}"
            );
            let value: Value = serde_json::from_slice(&bytes)
                .map_err(|error| anyhow!("PARSE_ERROR short_ctc: {}: {error}", path.display()))?;
            validate_metadata("short_ctc", &value)?;
            Ok(ShortCtc {
                value,
                resolution: "short_file",
                short_sha256: Some(sha),
                full_sha256: None,
                path: Some(path),
                mode,
            })
        }
        (None, Some(path)) => {
            let path = PathBuf::from(path);
            let (bytes, sha) = read_verified_bytes("full_ctc", full_pin, &path)?;
            ensure!(
                sha == full_pin_sha,
                "HASH_MISMATCH full_ctc: {sha} != {full_pin_sha}"
            );
            let full: Value = serde_json::from_slice(&bytes)
                .map_err(|error| anyhow!("PARSE_ERROR full_ctc: {}: {error}", path.display()))?;
            validate_metadata("full_ctc", &full)?;
            let value = projected_short_from_full(&full, &sha, short_pin)?;
            Ok(ShortCtc {
                value,
                resolution: "projection_from_full",
                short_sha256: None,
                full_sha256: Some(sha),
                path: Some(path),
                mode,
            })
        }
        (Some(short_path), Some(full_path)) => {
            let short_path = PathBuf::from(short_path);
            let full_path = PathBuf::from(full_path);
            let (short_bytes, short_sha) =
                read_verified_bytes("short_ctc", short_pin, &short_path)?;
            let (full_bytes, full_sha) = read_verified_bytes("full_ctc", full_pin, &full_path)?;
            ensure!(
                short_sha == short_pin_sha,
                "HASH_MISMATCH short_ctc: {short_sha} != {short_pin_sha}"
            );
            ensure!(
                full_sha == full_pin_sha,
                "HASH_MISMATCH full_ctc: {full_sha} != {full_pin_sha}"
            );
            let short: Value = serde_json::from_slice(&short_bytes)
                .map_err(|error| anyhow!("PARSE_ERROR short_ctc: {error}"))?;
            let full: Value = serde_json::from_slice(&full_bytes)
                .map_err(|error| anyhow!("PARSE_ERROR full_ctc: {error}"))?;
            validate_metadata("short_ctc", &short)?;
            validate_metadata("full_ctc", &full)?;
            let full_cases = ctc_cases(&full)?;
            ensure!(
                full_cases.len() == 18,
                "COHORT_MISMATCH short_ctc: full fixture has {} cases",
                full_cases.len()
            );
            let short_cases = ctc_cases(&short)?;
            ensure!(
                short_cases.len() == 14,
                "COHORT_MISMATCH short_ctc: short fixture has {} cases",
                short_cases.len()
            );
            ensure!(
                short_cases.as_slice() == &full_cases[..14],
                "COHORT_MISMATCH short_ctc: short cases differ from the first 14 full cases"
            );
            Ok(ShortCtc {
                value: short,
                resolution: "both_verified",
                short_sha256: Some(short_sha),
                full_sha256: Some(full_sha),
                path: Some(short_path),
                mode,
            })
        }
    }
}

/// A completion receipt written only after the last comparison of a selected check.
#[derive(Debug, Clone)]
pub struct CheckReceipt {
    pub check_id: String,
    pub fixture_ids: Vec<String>,
    pub fixture_sha256: BTreeMap<String, String>,
    pub comparator: String,
    pub precision: String,
    pub tolerances: Value,
    pub expected_case_ids: Vec<String>,
    pub observed_case_ids: Vec<String>,
    pub assertion_count: u64,
    pub comparison_count: u64,
}

/// Write the per-check completion receipt. Refuses an existing path (stale or duplicate receipt).
/// In `strict` mode missing receipt path or run nonce is an error.
pub fn finish_check(receipt: &CheckReceipt) -> Result<()> {
    let mode = current_mode()?;
    let Some(path) = env_nonempty(RECEIPT_ENV) else {
        if mode == Mode::Strict {
            bail!("RECEIPT_MISSING: PARAMEND_CHECK_RECEIPT_PATH is required in strict mode");
        }
        return Ok(());
    };
    let nonce = env_nonempty(NONCE_ENV);
    if mode == Mode::Strict && nonce.is_none() {
        bail!("RECEIPT_MISSING: PARAMEND_RUN_NONCE is required in strict mode");
    }
    ensure!(
        !receipt.expected_case_ids.is_empty(),
        "EMPTY_CASES: check {} declares no expected case ids",
        receipt.check_id
    );
    ensure!(
        !receipt.observed_case_ids.is_empty(),
        "EMPTY_CASES: check {} observed no case ids",
        receipt.check_id
    );
    ensure!(
        receipt.assertion_count > 0,
        "ASSERTION_COUNT_LOW: check {} performed no assertions",
        receipt.check_id
    );
    ensure!(
        receipt.comparison_count > 0,
        "ASSERTION_COUNT_LOW: check {} performed no comparisons",
        receipt.check_id
    );
    let candidate = env_nonempty(CANDIDATE_ENV).unwrap_or_default();
    let pathbuf = PathBuf::from(&path);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&pathbuf)
        .map_err(|error| {
            anyhow!(
                "STALE_RECEIPT/DUPLICATE_RECEIPT: refusing to overwrite {}: {error}",
                pathbuf.display()
            )
        })?;
    let document = serde_json::json!({
        "schema_version": 1,
        "kind": "paramend-check-receipt",
        "check_id": receipt.check_id,
        "run_nonce": nonce,
        "candidate_identity": candidate,
        "mode": mode.as_str(),
        "fixture_ids": receipt.fixture_ids,
        "fixture_sha256": receipt.fixture_sha256,
        "comparator": receipt.comparator,
        "precision": receipt.precision,
        "tolerances": receipt.tolerances,
        "expected_case_ids": receipt.expected_case_ids,
        "observed_case_ids": receipt.observed_case_ids,
        "assertion_count": receipt.assertion_count,
        "comparison_count": receipt.comparison_count,
        "passed": true,
        "finished_after_last_comparison": true
    });
    let mut bytes = serde_json::to_vec(&document)?;
    bytes.push(b'\n');
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

/// An isolated scratch directory removed on drop.
#[derive(Debug)]
pub struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn join<P: AsRef<Path>>(&self, name: P) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Create a unique scratch directory under `PARAMEND_TEST_SCRATCH`, `CARGO_TARGET_TMPDIR` or a
/// unique temporary directory. Never `../../target` or another parent-relative path.
pub fn scratch_root(name: &str) -> Result<ScratchDir> {
    let base = if let Some(value) = env_nonempty(SCRATCH_ENV) {
        PathBuf::from(value)
    } else if let Some(value) = env_nonempty("CARGO_TARGET_TMPDIR") {
        PathBuf::from(value)
    } else {
        std::env::temp_dir().join("paramend-test-scratch")
    };
    fs::create_dir_all(&base)
        .with_context(|| format!("SCRATCH_CREATE_FAILED: {}", base.display()))?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    for attempt in 0..256u32 {
        let path = base.join(format!("{name}-{}-{stamp}-{attempt}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(ScratchDir { path }),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("SCRATCH_CREATE_FAILED: {}", path.display()));
            }
        }
    }
    bail!(
        "SCRATCH_CREATE_FAILED: no unique name for {name} under {}",
        base.display()
    )
}

/// The tolerate-both convention documented by the fixtures: `< 1e-10 * max(|expected|, 1)`.
pub fn loss_within_tolerance(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-10 * expected.abs().max(1.0)
}

/// Build a receipt from one check's observed case names, preserving exact ordering.
pub fn case_ids(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}
