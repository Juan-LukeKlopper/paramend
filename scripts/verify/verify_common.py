#!/usr/bin/env python3
"""Shared parser, pins, hashing and metadata validation for Paramend verification scripts.

This module mirrors the mode parser and metadata checks in
`crates/paramend/src/test_support.rs` over a truth table checked by `negative_controls.py`.
It performs no network access and never generates expected outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

MODE_ENV = "PARAMEND_TEST_MODE"
REQUIRE_ENV = "PARAMEND_REQUIRE_PRETRAINED"
MODES = ("asset-free", "asset-dependent", "strict")

ASSET_ENV_VARS = (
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
)

PINS_RELATIVE_PATH = "crates/paramend/src/test_fixture_pins.json"


class VerifyError(Exception):
    """A coded verification failure; `code` is part of the stable failure vocabulary."""

    def __init__(self, code: str, message: str = ""):
        self.code = code
        self.message = message or code
        super().__init__(f"{code}: {self.message}" if message else code)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" if self.message else self.code


def parse_mode(env, cli_value=None):
    """Parse `PARAMEND_TEST_MODE`/`--mode`/`PARAMEND_REQUIRE_PRETRAINED` with one truth table.

    Mirrors `test_support::parse_mode_values` in Rust. Raises `VerifyError` for every invalid or
    conflicting setting. Returns `"asset-free"`, `"asset-dependent"` or `"strict"`.
    """
    env = dict(env)
    if cli_value is not None:
        if cli_value == "" or cli_value not in MODES:
            raise VerifyError(
                "INVALID_MODE", f"--mode {cli_value!r} is not asset-free|asset-dependent|strict"
            )
    env_has_mode = MODE_ENV in env
    mode = env.get(MODE_ENV) if env_has_mode else None
    parsed_mode = None
    if env_has_mode:
        if mode is None or mode == "":
            raise VerifyError("INVALID_MODE", f"{MODE_ENV} is set to an empty value")
        if mode not in MODES:
            raise VerifyError(
                "INVALID_MODE",
                f"{MODE_ENV} {mode!r} is not asset-free|asset-dependent|strict",
            )
        parsed_mode = mode
    if env_has_mode and cli_value is not None and mode != cli_value:
        raise VerifyError(
            "MODE_CONFLICT",
            f"{MODE_ENV} {mode!r} disagrees with --mode {cli_value!r}",
        )
    if not env_has_mode and cli_value is not None:
        parsed_mode = cli_value
    require_raw = env.get(REQUIRE_ENV) if REQUIRE_ENV in env else None
    if REQUIRE_ENV in env:
        if require_raw not in ("0", "1"):
            raise VerifyError(
                "INVALID_REQUIRE_PRETRAINED",
                f"{REQUIRE_ENV} {require_raw!r} must be 0 or 1",
            )
        require = require_raw == "1"
    else:
        require = None
    asset_present = sorted(
        key for key in ASSET_ENV_VARS if str(env.get(key, "")) != ""
    )
    if parsed_mode == "asset-free":
        if require is True:
            raise VerifyError(
                "MODE_CONFLICT", f"{REQUIRE_ENV}=1 conflicts with asset-free"
            )
        if asset_present:
            raise VerifyError(
                "MODE_CONFLICT",
                "asset environment is set in asset-free mode: " + ", ".join(asset_present),
            )
        return "asset-free"
    if parsed_mode == "asset-dependent":
        if require is True:
            raise VerifyError(
                "MODE_CONFLICT",
                f"{REQUIRE_ENV}=1 conflicts with asset-dependent; use strict",
            )
        return "asset-dependent"
    if parsed_mode == "strict":
        if require is False:
            raise VerifyError(
                "MODE_CONFLICT", f"{REQUIRE_ENV}=0 conflicts with strict"
            )
        return "strict"
    return "strict" if require is True else "asset-dependent"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_equal(left, right) -> bool:
    """Type-sensitive JSON equality (JSON true is never equal to 1)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(json_equal(left[k], right[k]) for k in left)
    return left == right


class Pins:
    def __init__(self, product_root: Path):
        self.product_root = Path(product_root)
        self.path = self.product_root / PINS_RELATIVE_PATH
        if not self.path.is_file():
            raise VerifyError("PINS_MISSING", f"{self.path} is missing")
        self.raw = self.path.read_bytes()
        self.sha256 = sha256_bytes(self.raw)
        try:
            document = json.loads(self.raw)
        except json.JSONDecodeError as error:
            raise VerifyError("PINS_INVALID", f"{self.path}: {error}") from error
        if document.get("schema_version") != 1 or not isinstance(document.get("pins"), list):
            raise VerifyError("PINS_INVALID", "pins document schema is not version 1")
        self.by_id: dict[str, dict] = {}
        for pin in document["pins"]:
            fixture_id = pin.get("fixture_id")
            if not isinstance(fixture_id, str) or not fixture_id:
                raise VerifyError("PINS_INVALID", "pin has no fixture_id")
            if fixture_id in self.by_id:
                raise VerifyError("PINS_INVALID", f"duplicate pin {fixture_id}")
            if pin.get("status") not in ("available", "blocked"):
                raise VerifyError("PINS_INVALID", f"pin {fixture_id} has invalid status")
            if not isinstance(pin.get("env"), str) or not pin["env"]:
                raise VerifyError("PINS_INVALID", f"pin {fixture_id} has no env")
            if pin["status"] == "available":
                if not isinstance(pin.get("sha256"), str) or len(pin["sha256"]) != 64:
                    raise VerifyError("PINS_INVALID", f"available pin {fixture_id} has no sha256")
                if not isinstance(pin.get("bytes"), int) or pin["bytes"] <= 0:
                    raise VerifyError("PINS_INVALID", f"available pin {fixture_id} has no byte count")
            self.by_id[fixture_id] = pin

    def get(self, fixture_id: str) -> dict:
        if fixture_id not in self.by_id:
            raise VerifyError("UNKNOWN_FIXTURE_ID", fixture_id)
        return self.by_id[fixture_id]


def resolve_input_path(fixture_id: str, pin: dict, inputs: dict, env: dict):
    """Resolve an explicit fixture path from `--inputs`/env. Returns `None` when neither is set.

    Conflicting inputs or env values are rejected. Relative paths are rejected: every external
    asset must be named explicitly and absolutely.
    """
    inputs = inputs or {}
    env = dict(env or {})
    input_value = inputs.get(fixture_id)
    if input_value is not None and (not isinstance(input_value, str) or not input_value):
        raise VerifyError("BAD_PATH", f"--inputs[{fixture_id}] must be a non-empty path string")
    if fixture_id == "fp32_checkpoint":
        primary = env.get("PARAMEND_CHECKPOINT")
        legacy = env.get("MIRAGE_CHECKPOINT")
        primary = primary if primary else None
        legacy = legacy if legacy else None
        if primary and legacy and primary != legacy:
            raise VerifyError(
                "MODE_CONFLICT",
                "PARAMEND_CHECKPOINT and MIRAGE_CHECKPOINT disagree; set only PARAMEND_CHECKPOINT",
            )
        env_value = primary or legacy
    else:
        env_value = env.get(pin["env"]) or None
    if input_value is not None and env_value is not None:
        try:
            same = Path(input_value).resolve(strict=False) == Path(env_value).resolve(strict=False)
        except OSError:
            same = input_value == env_value
        if not same:
            raise VerifyError(
                "INPUT_CONFLICT",
                f"{fixture_id}: --inputs {input_value} disagrees with environment {pin['env']}={env_value}",
            )
    value = input_value if input_value is not None else env_value
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise VerifyError("BAD_PATH", f"{fixture_id}: empty path")
    if not os.path.isabs(value):
        raise VerifyError("BAD_PATH", f"{fixture_id}: path must be absolute: {value}")
    if fixture_id == "full_ctc":
        override = env.get("PARAMEND_CTC_SHA256")
        if override:
            if override != pin.get("sha256"):
                raise VerifyError(
                    "UNTRUSTED_HASH_OVERRIDE",
                    "PARAMEND_CTC_SHA256 differs from the reviewed full_ctc pin",
                )
    return Path(value)


def _require(condition, code, message):
    if not condition:
        raise VerifyError(code, message)


def validate_ctc_cases(fixture_id: str, value) -> None:
    cases = value.get("cases")
    _require(isinstance(cases, list), "METADATA_MISMATCH", f"{fixture_id}: cases array missing")
    for case in cases:
        name = case.get("name")
        _require(
            isinstance(name, str) and name,
            "METADATA_MISMATCH",
            f"{fixture_id}: case name missing",
        )
        shape = case.get("shape")
        _require(
            isinstance(shape, list) and len(shape) == 3 and all(isinstance(x, int) for x in shape),
            "METADATA_MISMATCH",
            f"{fixture_id}/{name}: bad shape rank",
        )
        expected_len = shape[0] * shape[1] * shape[2]
        hexes = case.get("logits_hex")
        _require(
            isinstance(hexes, list) and len(hexes) == expected_len,
            "METADATA_MISMATCH",
            f"{fixture_id}/{name}: {len(hexes) if isinstance(hexes, list) else 'no'} logits for shape {shape}",
        )
        logits_bytes = bytearray()
        for text in hexes:
            if not isinstance(text, str) or len(text) != 16 or any(
                c not in "0123456789abcdefABCDEF" for c in text
            ):
                raise VerifyError(
                    "METADATA_MISMATCH", f"{fixture_id}/{name}: logit hex {text!r} is not 16 hex digits"
                )
            logits_bytes.extend(struct.pack("<Q", int(text, 16)))
        digest = sha256_bytes(bytes(logits_bytes))
        _require(
            digest == case.get("logits_sha256"),
            "METADATA_MISMATCH",
            f"{fixture_id}/{name}: logits digest {digest} is not the recorded value",
        )
        losses = case.get("torch_loss_none")
        _require(
            isinstance(losses, list) and len(losses) == shape[0],
            "METADATA_MISMATCH",
            f"{fixture_id}/{name}: losses disagree with batch {shape[0]}",
        )
        gradients = case.get("torch_loss_log_probability_gradients")
        if gradients is not None:
            _require(
                isinstance(gradients, list) and len(gradients) == expected_len,
                "METADATA_MISMATCH",
                f"{fixture_id}/{name}: gradients disagree with logits length",
            )
        for key in ("targets", "target_lengths", "input_lengths"):
            arr = case.get(key)
            _require(
                isinstance(arr, list) and len(arr) == shape[0],
                "METADATA_MISMATCH",
                f"{fixture_id}/{name}: {key} disagrees with batch {shape[0]}",
            )


def validate_metadata(fixture_id: str, pin: dict, value) -> None:
    schema = pin.get("schema")
    if schema is None:
        return
    if not isinstance(schema, dict):
        raise VerifyError("PINS_INVALID", f"pin {fixture_id} schema is not an object")
    if fixture_id in ("full_ctc", "short_ctc"):
        validate_ctc_cases(fixture_id, value)
    for key, expected in schema.items():
        if key == "case_count":
            actual = len(value.get("cases", [])) if isinstance(value.get("cases"), list) else 0
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: case_count {actual} != {expected}")
        elif key == "case_names":
            cases = value.get("cases")
            observed = [case.get("name") for case in cases] if isinstance(cases, list) else []
            _require(observed == expected, "METADATA_MISMATCH", f"{fixture_id}: case names/order differ: {observed} != {expected}")
        elif key == "samples":
            if fixture_id in ("full_ctc", "short_ctc"):
                cases = value.get("cases") if isinstance(value.get("cases"), list) else []
                actual = sum(case.get("shape", [0])[0] for case in cases)
                _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: samples {actual} != {expected}")
            else:
                _require(key in value, "METADATA_MISMATCH", f"{fixture_id}: fixture has no field samples")
                _require(json_equal(value[key], expected), "METADATA_MISMATCH", f"{fixture_id}: field samples observed {value[key]!r} expected {expected!r}")
        elif key in ("feasible_cases", "infeasible_cases"):
            cases = value.get("cases") if isinstance(value.get("cases"), list) else []
            feasible = sum(1 for case in cases if case.get("feasible") is True)
            actual = feasible if key == "feasible_cases" else len(cases) - feasible
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        elif key in ("gradient_cases", "gradient_elements"):
            cases = value.get("cases") if isinstance(value.get("cases"), list) else []
            count = 0
            elements = 0
            for case in cases:
                grads = case.get("torch_loss_log_probability_gradients")
                if isinstance(grads, list):
                    count += 1
                    elements += len(grads)
            actual = count if key == "gradient_cases" else elements
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        elif key in ("parameter_shape_count", "parameter_shapes_count"):
            actual = len(value.get("parameter_shapes", {})) if isinstance(value.get("parameter_shapes"), dict) else 0
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        elif key == "case_parameter_shapes_count":
            case = value.get("case") if isinstance(value.get("case"), dict) else {}
            actual = len(case.get("parameter_shapes", {})) if isinstance(case.get("parameter_shapes"), dict) else 0
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        elif key in ("frames_case_count", "block_case_count", "crop_count", "ctc_case_count"):
            field = {
                "frames_case_count": "frames_cases",
                "block_case_count": "block_cases",
                "crop_count": "crops",
                "ctc_case_count": "ctc_cases",
            }[key]
            actual = len(value.get(field, {})) if isinstance(value.get(field), dict) else 0
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        elif key in ("act_quant_case_count", "act_quant_guards_count"):
            if key == "act_quant_case_count":
                aq = value.get("act_quant") if isinstance(value.get("act_quant"), dict) else {}
                cases = aq.get("cases")
            else:
                guards = value.get("guards") if isinstance(value.get("guards"), dict) else {}
                aq = guards.get("act_quant") if isinstance(guards.get("act_quant"), dict) else {}
                cases = aq.get("cases")
            actual = len(cases) if isinstance(cases, dict) else 0
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        elif key == "window_digest_count":
            windows = value.get("windows") if isinstance(value.get("windows"), dict) else {}
            digests = windows.get("digests")
            actual = len(digests) if isinstance(digests, list) else 0
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        elif key == "charset_length":
            charset = value.get("charset") if isinstance(value.get("charset"), dict) else {}
            text = charset.get("charset")
            actual = len(text) if isinstance(text, str) else None
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: charset_length {actual} != {expected}")
            _require(charset.get("length") == actual, "METADATA_MISMATCH", f"{fixture_id}: declared charset length differs")
        elif key == "charset_entry":
            charset = value.get("charset") if isinstance(value.get("charset"), dict) else {}
            _require(charset.get("charset_entry") == expected, "METADATA_MISMATCH", f"{fixture_id}: charset_entry differs")
        elif key == "guards_passed":
            guards = value.get("guards") if isinstance(value.get("guards"), dict) else {}
            _require(guards.get("passed") == expected, "METADATA_MISMATCH", f"{fixture_id}: guards.passed differs")
        elif key == "frames_guards_count":
            guards = value.get("guards") if isinstance(value.get("guards"), dict) else {}
            frames = guards.get("frames")
            actual = len(frames) if isinstance(frames, dict) else 0
            _require(actual == expected, "METADATA_MISMATCH", f"{fixture_id}: {key} {actual} != {expected}")
        else:
            _require(key in value, "METADATA_MISMATCH", f"{fixture_id}: fixture has no field {key}")
            _require(json_equal(value[key], expected), "METADATA_MISMATCH", f"{fixture_id}: field {key} observed {value[key]!r} expected {expected!r}")


def verify_fixture_path(fixture_id: str, pin: dict, path) -> dict:
    """Verify one file against its pin: regular file, exact size, exact SHA-256, metadata."""
    path = Path(path)
    if not path.is_file():
        raise VerifyError("BAD_PATH", f"{fixture_id}: {path} is not a regular file")
    if pin.get("status") != "available":
        raise VerifyError("FIXTURE_BLOCKED", f"{fixture_id}: {pin.get('blocked_reason')}")
    raw = path.read_bytes()
    actual_bytes = len(raw)
    if actual_bytes != pin["bytes"]:
        raise VerifyError(
            "SIZE_MISMATCH",
            f"{fixture_id}: {actual_bytes} bytes, expected {pin['bytes']}",
        )
    digest = sha256_bytes(raw)
    if digest != pin["sha256"]:
        raise VerifyError(
            "HASH_MISMATCH", f"{fixture_id}: observed {digest}, expected {pin['sha256']}"
        )
    metadata_verified = False
    value = None
    if pin.get("schema") is not None:
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise VerifyError("PARSE_ERROR", f"{fixture_id}: {error}") from error
        validate_metadata(fixture_id, pin, value)
        metadata_verified = True
    return {
        "fixture_id": fixture_id,
        "path": str(path),
        "bytes": actual_bytes,
        "sha256": digest,
        "metadata_verified": metadata_verified,
        "_value": value,
    }


def within_loss_tolerance(actual: float, expected: float) -> bool:
    """Unchanged CTC loss rule: < 1e-10 * max(|expected|, 1)."""
    return abs(actual - expected) < 1e-10 * max(abs(expected), 1.0)


def within_gradient_tolerance(actual: float, expected: float, scale: float) -> bool:
    """Unchanged CTC per-element gradient rule: <= 1e-9 * max(|expected|, scale * 1e-6)."""
    return abs(actual - expected) <= 1e-9 * max(abs(expected), scale * 1e-6)
