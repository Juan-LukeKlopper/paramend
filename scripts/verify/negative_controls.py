#!/usr/bin/env python3
"""Negative-control driver for the verification stack.

Every control runs against scratch copies only and never modifies a verified original: input
hashes are captured before and after. Controls are split into:
  * synthetic mode/preflight/runner-hash controls (subprocesses, no compiler required);
  * pure helper controls over the strict runner's discovery/receipt/comparator logic with synthetic
    fake test executables (no compiler required);
  * live asset-dependent controls and an explicit valid-restore preflight run over read-only
    verified inputs supplied on the command line.

Live external assets are never hardcoded or invented. Pass them explicitly with
`--full-ctc PATH`, `--short-ctc PATH` and `--reader-fixture PATH` (each optional). A control that
needs an unsupplied path is recorded as SKIPPED, and one whose supplied path is not an existing
file is recorded as BLOCKED; the synthetic controls always run. The protected-original hash check
covers every supplied existing asset path plus the product fixture pins file.

The product root defaults to the repository root derived from this script's location
(`Path(__file__).resolve().parents[2]`) and can be overridden with `--product-root`.

Run strict_runner.py separately for end-to-end compiled checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asset_preflight  # noqa: E402
import strict_runner  # noqa: E402
import verify_common  # noqa: E402
from verify_common import VerifyError, parse_mode  # noqa: E402


def sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ControlResult:
    def __init__(self, name: str):
        self.name = name
        self.passed = False
        self.status = "FAIL"
        self.observed = ""
        self.expected = ""
        self.details = {}

    def as_dict(self):
        return {
            "control": self.name,
            "status": self.status,
            "passed": self.passed,
            "expected": self.expected,
            "observed": self.observed,
            "details": self.details,
        }


def _expect_error(fn, expected_code):
    try:
        fn()
    except VerifyError as error:
        return error.code == expected_code, error.code
    except strict_runner.RunnerError as error:
        return error.code == expected_code, error.code
    return False, "NO_ERROR"


def _make_scratch_pins(root: Path, product_root: Path, mutate=None):
    source = product_root / "crates/paramend/src/test_fixture_pins.json"
    document = json.loads(source.read_text())
    if mutate:
        mutate(document)
    target = root / "crates/paramend/src/test_fixture_pins.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(document, indent=2) + "\n").encode()
    target.write_bytes(raw)
    return document, hashlib.sha256(raw).hexdigest()


def _mini_manifest(root: Path, pins_sha: str, fixture_id: str, mode="strict", checks=None):
    manifest = {
        "schema_version": 1,
        "manifest_id": "negative-control",
        "fixture_pins_path": "crates/paramend/src/test_fixture_pins.json",
        "fixture_pins_sha256": pins_sha,
        "candidate_identity_rule": {"description": "scratch", "files": []},
        "external_declarations": [],
        "profiles": {
            "neg": {
                "mode": mode,
                "required_fixture_ids": [fixture_id] if fixture_id else [],
                "checks": checks
                or [
                    {
                        "check_id": "neg.check",
                        "operation": "rust_test",
                        "target": {
                            "workspace": "root",
                            "package": "paramend",
                            "kind": "lib",
                            "name": "paramend",
                            "selector": "neg_check",
                        },
                        "feature_set": "default",
                        "host": "linux-cpu",
                        "fixture_ids": [fixture_id] if fixture_id else [],
                        "selection": "ignored_exact",
                        "comparator": "c",
                        "precision": "f64",
                        "tolerances": {},
                        "cases": {"expected": ["case"]},
                        "branches": ["b"],
                        "assertions_min": 1,
                        "comparison_min": 1,
                        "requirement": "required",
                    }
                ],
            }
        },
    }
    path = root / "scripts/verify/expected_checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _stage_scripts(root: Path, product_root: Path):
    for name in ("verify_common.py", "asset_preflight.py", "strict_runner.py"):
        destination = root / "scripts/verify" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(product_root / "scripts/verify" / name, destination)


def _run_preflight_control(product_root: Path, work: Path, name: str, fixture_id: str,
                           payload_bytes: bytes, pin_mutate=None, inputs_fixture=None,
                           mode="strict", env_extra=None, expect_exit=3, expect_codes=()):
    root = work / f"root_{name}"
    root.mkdir(parents=True)
    _stage_scripts(root, product_root)
    _make_scratch_pins(root, product_root, pin_mutate)
    pins_doc = json.loads((root / "crates/paramend/src/test_fixture_pins.json").read_text())
    pins_sha = sha_file(root / "crates/paramend/src/test_fixture_pins.json")
    _mini_manifest(root, pins_sha, fixture_id, mode=mode)
    fixture_file = root / "asset.bin"
    fixture_file.write_bytes(payload_bytes)
    inputs = root / "inputs.json"
    inputs.write_text(json.dumps({inputs_fixture or fixture_id: str(fixture_file)}))
    env = dict(os.environ)
    for key in list(env):
        if key in verify_common.ASSET_ENV_VARS:
            env.pop(key, None)
    env["PARAMEND_TEST_MODE"] = mode
    env.pop("PARAMEND_REQUIRE_PRETRAINED", None)
    if env_extra:
        env.update(env_extra)
    command = [
        sys.executable,
        str(root / "scripts/verify/asset_preflight.py"),
        "--product-root",
        str(root),
        "--manifest",
        str(root / "scripts/verify/expected_checks.json"),
        "--profile",
        "neg",
        "--mode",
        mode,
        "--inputs",
        str(inputs),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, env=env)
    expected_hit = completed.returncode == expect_exit
    if expect_codes:
        combined = completed.stdout + completed.stderr
        expected_hit = expected_hit and any(code in combined for code in expect_codes)
    return expected_hit, {
        "exit": completed.returncode,
        "expected_exit": expect_exit,
        "stderr": completed.stderr.strip()[-300:],
        "stdout_tail": completed.stdout.strip()[-500:],
    }


def _update_pin_for_bytes(pin_value: dict, data: bytes):
    pin_value["bytes"] = len(data)
    pin_value["sha256"] = hashlib.sha256(data).hexdigest()


def _modified_short(short_ctc: Path | None, mutate):
    if short_ctc is None:
        return None
    original = Path(short_ctc)
    if not original.is_file():
        return None
    document = json.loads(original.read_text())
    mutate(document)
    data = (json.dumps(document, separators=(",", ":")) + "\n").encode()
    return original.read_bytes(), data


def _make_fake_executable(path: Path, body: str):
    path.write_text("#!/usr/bin/env python3\n" + body + "\n")
    path.chmod(0o755)


def _synthetic_execution_scenario(work: Path, product_root: Path, name: str, fake_body: str,
                                   receipt_setup=None):
    scenario = work / f"exec_{name}"
    scenario.mkdir(parents=True)
    output_dir = scenario / "output"
    for sub in ("logs", "receipts", "scratch", "outputs"):
        (output_dir / sub).mkdir(parents=True)
    fake = scenario / "fake_test.py"
    _make_fake_executable(fake, fake_body)
    check = {
        "check_id": f"neg.{name}",
        "operation": "rust_test",
        "target": {"workspace": "root", "package": "paramend", "kind": "lib",
                   "name": "paramend", "selector": "neg_selector"},
        "feature_set": "default",
        "host": "linux-cpu",
        "fixture_ids": ["fake_fixture"],
        "selection": "ignored_exact",
        "comparator": "relative_abs",
        "precision": "f64",
        "tolerances": {"x": 1.0},
        "cases": {"expected": ["case_a"]},
        "branches": ["b"],
        "assertions_min": 1,
        "comparison_min": 1,
        "requirement": "required",
    }
    profile = {"mode": "strict", "required_fixture_ids": ["fake_fixture"], "checks": [check]}
    manifest = {"profiles": {"synthetic": profile}}
    preflight_report = {
        "fixtures": {
            "fake_fixture": {
                "status": "READY",
                "env": "PARAMEND_FAKE_FIXTURE",
                "path": str(scenario / "fake.bin"),
                "sha256": "a" * 64,
            }
        },
        "checks": [{"check_id": check["check_id"], "status": "READY", "requirement": "required",
                    "fixture_ids": ["fake_fixture"]}],
    }
    executables = {
        ("root", "lib", "paramend", "default"): {
            "path": str(fake),
            "sha256": sha_file(fake),
            "features": ["cpu", "study"],
        }
    }
    if receipt_setup:
        receipt_setup(scenario, output_dir, check)
    result_rows, failure_code, failure_exit = strict_runner.execute_profile(
        SimpleNamespace(timeout_seconds=30),
        manifest,
        profile,
        product_root,
        verify_common.Pins(product_root),
        preflight_report,
        output_dir,
        executables,
        "nonce-" + name,
        "candidate-" + name,
    )
    return result_rows, failure_code, failure_exit


def run_controls(product_root: Path, work: Path, full_ctc: Path | None = None,
                 short_ctc: Path | None = None, reader_fixture: Path | None = None):
    results = []
    full_ctc = Path(full_ctc) if full_ctc is not None else None
    short_ctc = Path(short_ctc) if short_ctc is not None else None
    reader_fixture = Path(reader_fixture) if reader_fixture is not None else None

    def add(name, passed, expected, observed, details=None, status=None):
        row = ControlResult(name)
        row.status = status or ("PASS" if passed else "FAIL")
        row.passed = row.status == "PASS"
        row.expected = expected
        row.observed = str(observed)
        row.details = details or {}
        results.append(row)

    def require_assets(*paths):
        """Return (status, message) for the supplied live asset paths."""
        states = []
        for path in paths:
            if path is None:
                states.append(("SKIPPED", "asset path not supplied"))
            elif not path.is_file():
                states.append(("BLOCKED", f"supplied asset path is not an existing file: {path}"))
            else:
                states.append(("READY", str(path)))
        for wanted in ("BLOCKED", "SKIPPED"):
            for state, message in states:
                if state == wanted:
                    return state, message
        return "READY", ", ".join(message for _, message in states)

    def skip_if_unavailable(name, expected, *assets):
        state, message = require_assets(*assets)
        if state == "READY":
            return False
        add(name, False, expected, f"{state}: {message}", status=state)
        return True

    # Snapshot protected original hashes before any control; re-checked at the end.
    protected = []
    for candidate in (full_ctc, short_ctc, reader_fixture):
        if candidate is not None and candidate.is_file() and candidate not in protected:
            protected.append(candidate)
    protected.append(product_root / "crates/paramend/src/test_fixture_pins.json")
    before = {str(p): sha_file(p) for p in protected if p.is_file()}

    # ---- mode parser truth table ----
    cases = [
        ({"PARAMEND_TEST_MODE": "asset-free"}, None, "asset-free"),
        ({"PARAMEND_TEST_MODE": "asset-dependent"}, None, "asset-dependent"),
        ({"PARAMEND_TEST_MODE": "strict"}, None, "strict"),
        ({"PARAMEND_REQUIRE_PRETRAINED": "1"}, None, "strict"),
        ({"PARAMEND_REQUIRE_PRETRAINED": "0"}, None, "asset-dependent"),
        ({}, "strict", "strict"),
        ({"PARAMEND_TEST_MODE": "strict", "UNRELATED_SHELL_VARIABLE": "1"}, None, "strict"),
    ]
    parser_ok = True
    for env, cli, expected in cases:
        try:
            parser_ok = parser_ok and parse_mode(env, cli) == expected
        except VerifyError:
            parser_ok = False
    add("mode.valid_truth_table", parser_ok, "valid modes parsed", "see table")
    conflicts = [
        ({"PARAMEND_TEST_MODE": "bogus"}, None, "INVALID_MODE"),
        ({"PARAMEND_TEST_MODE": "asset-free", "PARAMEND_REQUIRE_PRETRAINED": "1"}, None, "MODE_CONFLICT"),
        ({"PARAMEND_TEST_MODE": "asset-dependent", "PARAMEND_REQUIRE_PRETRAINED": "1"}, None, "MODE_CONFLICT"),
        ({"PARAMEND_TEST_MODE": "strict", "PARAMEND_REQUIRE_PRETRAINED": "0"}, None, "MODE_CONFLICT"),
        ({"PARAMEND_REQUIRE_PRETRAINED": "2"}, None, "INVALID_REQUIRE_PRETRAINED"),
        ({"PARAMEND_TEST_MODE": "asset-free", "PARAMEND_CHECKPOINT": "/x"}, None, "MODE_CONFLICT"),
        ({"PARAMEND_TEST_MODE": ""}, None, "INVALID_MODE"),
        ({"PARAMEND_REQUIRE_PRETRAINED": ""}, None, "INVALID_REQUIRE_PRETRAINED"),
        ({"PARAMEND_TEST_MODE": "strict"}, "asset-free", "MODE_CONFLICT"),
    ]
    for index, (env, cli, expected) in enumerate(conflicts):
        ok, code = _expect_error(lambda env=env, cli=cli: parse_mode(env, cli), expected)
        add(f"mode.reject[{index}]", ok, expected, code)

    # ---- live preflight controls ----
    short_bytes = short_ctc.read_bytes() if short_ctc is not None and short_ctc.is_file() else None
    ok, detail = _run_preflight_control(
        product_root, work, "missing", "short_ctc", b"", inputs_fixture=None,
        expect_codes=("MISSING_REQUIRED_ASSET",),
    )
    # missing control above supplied no file; it still supplied a path, so ensure truly absent
    root = work / "root_missing"
    inputs = root / "inputs.json"
    inputs.write_text("{}")
    env = dict(os.environ)
    for key in list(env):
        if key in verify_common.ASSET_ENV_VARS:
            env.pop(key, None)
    env["PARAMEND_TEST_MODE"] = "strict"
    completed = subprocess.run(
        [sys.executable, str(root / "scripts/verify/asset_preflight.py"), "--product-root", str(root),
         "--manifest", str(root / "scripts/verify/expected_checks.json"), "--profile", "neg",
         "--mode", "strict", "--inputs", str(inputs)],
        capture_output=True, text=True, env=env,
    )
    add("preflight.missing_asset", completed.returncode == 3 and "MISSING_REQUIRED_ASSET" in completed.stdout,
        "exit 3 MISSING_REQUIRED_ASSET", f"exit {completed.returncode}")

    if not skip_if_unavailable("preflight.truncated_asset", "exit 3 SIZE_MISMATCH", short_ctc):
        ok, detail = _run_preflight_control(
            product_root, work, "truncated", "short_ctc", short_bytes[:-100],
            expect_codes=("SIZE_MISMATCH",),
        )
        add("preflight.truncated_asset", ok, "exit 3 SIZE_MISMATCH", detail["exit"], detail)

    if not skip_if_unavailable("preflight.corrupt_byte", "exit 3 HASH_MISMATCH", short_ctc):
        corrupt = bytearray(short_bytes)
        corrupt[len(corrupt) // 2] ^= 0xFF
        ok, detail = _run_preflight_control(
            product_root, work, "corrupt", "short_ctc", bytes(corrupt),
            expect_codes=("HASH_MISMATCH",),
        )
        add("preflight.corrupt_byte", ok, "exit 3 HASH_MISMATCH", detail["exit"], detail)

    if not skip_if_unavailable("preflight.wrong_metadata_revision", "exit 3 METADATA_MISMATCH", short_ctc):
        def mutate_pin_short(document):
            for pin in document["pins"]:
                if pin["fixture_id"] == "short_ctc":
                    _update_pin_for_bytes(pin, modified_bytes)

        original_bytes, modified_bytes = _modified_short(
            short_ctc, lambda d: d.__setitem__("torch_version", "9.9.9"))
        ok, detail = _run_preflight_control(
            product_root, work, "wrong_metadata", "short_ctc", modified_bytes,
            pin_mutate=mutate_pin_short, expect_codes=("METADATA_MISMATCH",),
        )
        add("preflight.wrong_metadata_revision", ok, "exit 3 METADATA_MISMATCH", detail["exit"], detail)

    if not skip_if_unavailable("preflight.wrong_layout_shape", "exit 3 METADATA_MISMATCH", short_ctc):
        def mutate_shape(document):
            document["cases"][0]["shape"] = [1, 1, 3]

        _, shape_bytes = _modified_short(short_ctc, mutate_shape)

        def pin_shape(document):
            for pin in document["pins"]:
                if pin["fixture_id"] == "short_ctc":
                    _update_pin_for_bytes(pin, shape_bytes)
        ok, detail = _run_preflight_control(
            product_root, work, "wrong_shape", "short_ctc", shape_bytes,
            pin_mutate=pin_shape, expect_codes=("METADATA_MISMATCH",),
        )
        add("preflight.wrong_layout_shape", ok, "exit 3 METADATA_MISMATCH", detail["exit"], detail)

    if not skip_if_unavailable("preflight.wrong_component", "exit 3 METADATA_MISMATCH", short_ctc):
        _, component_bytes = _modified_short(
            short_ctc, lambda d: d.__setitem__("component", "body"))

        def pin_component(document):
            for pin in document["pins"]:
                if pin["fixture_id"] == "short_ctc":
                    _update_pin_for_bytes(pin, component_bytes)
        ok, detail = _run_preflight_control(
            product_root, work, "wrong_component", "short_ctc", component_bytes,
            pin_mutate=pin_component, expect_codes=("METADATA_MISMATCH",),
        )
        add("preflight.wrong_component", ok, "exit 3 METADATA_MISMATCH", detail["exit"], detail)

    if not skip_if_unavailable("preflight.wrong_precision", "exit 3 METADATA_MISMATCH", short_ctc):
        _, dtype_bytes = _modified_short(
            short_ctc, lambda d: d.__setitem__("dtype", "float32"))

        def pin_dtype(document):
            for pin in document["pins"]:
                if pin["fixture_id"] == "short_ctc":
                    _update_pin_for_bytes(pin, dtype_bytes)
        ok, detail = _run_preflight_control(
            product_root, work, "wrong_precision", "short_ctc", dtype_bytes,
            pin_mutate=pin_dtype, expect_codes=("METADATA_MISMATCH",),
        )
        add("preflight.wrong_precision", ok, "exit 3 METADATA_MISMATCH", detail["exit"], detail)

    # cohort check on the short projection helper directly
    pins = verify_common.Pins(product_root)
    if not skip_if_unavailable("preflight.wrong_cohort_projection", "COHORT_MISMATCH", full_ctc):
        short_pin = pins.get("short_ctc")
        full_value = json.loads(full_ctc.read_text())
        mutated_full = json.loads(json.dumps(full_value))
        mutated_full["cases"][0]["name"] = "wrong_cohort_case"
        try:
            asset_preflight._validate_short_projection(mutated_full, short_pin)
            cohort_code = "NO_ERROR"
        except VerifyError as error:
            cohort_code = error.code
        add("preflight.wrong_cohort_projection", cohort_code == "COHORT_MISMATCH",
            "COHORT_MISMATCH", cohort_code)

    # ---- asset-free leak controls ----
    root = work / "root_assetfree_leak"
    root.mkdir(parents=True)
    _stage_scripts(root, product_root)
    _make_scratch_pins(root, product_root)
    pins_sha = sha_file(root / "crates/paramend/src/test_fixture_pins.json")
    _mini_manifest(root, pins_sha, None, mode="asset-free", checks=[])
    env_leak = dict(os.environ)
    for key in list(env_leak):
        if key in verify_common.ASSET_ENV_VARS:
            env_leak.pop(key, None)
    env_leak["PARAMEND_TEST_MODE"] = "asset-free"
    env_leak["PARAMEND_CHECKPOINT"] = "/nonexistent"
    completed = subprocess.run(
        [sys.executable, str(root / "scripts/verify/asset_preflight.py"), "--product-root", str(root),
         "--manifest", str(root / "scripts/verify/expected_checks.json"), "--profile", "neg",
         "--mode", "asset-free"],
        capture_output=True, text=True, env=env_leak,
    )
    add("asset_free.leak_env_rejected", completed.returncode == 2 and "MODE_CONFLICT" in completed.stderr,
        "exit 2 MODE_CONFLICT", completed.returncode)
    ok, code = _expect_error(
        lambda: strict_runner.reconcile_target(
            ("root", "lib", "paramend"),
            [],
            ["external_test"],
            [],
            [],
            [{"selector": "external_test"}],
        ),
        "UNEXPECTED_DISCOVERED",
    )
    add("asset_free.external_visible_rejected", ok, "UNEXPECTED_DISCOVERED", code)

    # ---- discovery/receipt/comparator pure controls ----
    try:
        strict_runner.parse_libtest_summary("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.0s\n" * 2)
        dup_code = "NO_ERROR"
    except strict_runner.RunnerError as error:
        dup_code = error.code
    add("discovery.duplicate_summary", dup_code == "PARTIAL_OUTPUT", "PARTIAL_OUTPUT", dup_code)
    for label, summary, exit_code, expected in [
        ("empty", {"status": "ok", "passed": 0, "failed": 0, "ignored": 0, "measured": 0, "filtered": 0}, 0, "NO_EXECUTION"),
        ("skipped", {"status": "ok", "passed": 1, "failed": 0, "ignored": 1, "measured": 0, "filtered": 0}, 0, "SKIPPED_RESULT"),
        ("filtered_no_match", {"status": "ok", "passed": 0, "failed": 0, "ignored": 0, "measured": 0, "filtered": 1}, 0, "NO_EXECUTION"),
        ("failed_exit", {"status": "ok", "passed": 1, "failed": 0, "ignored": 0, "measured": 0, "filtered": 0}, 1, "TEST_FAILED"),
    ]:
        try:
            strict_runner.validate_libtest_result(summary, exit_code)
            code = "NO_ERROR"
        except strict_runner.RunnerError as error:
            code = error.code
        add(f"result.{label}", code == expected, expected, code)

    check = {
        "check_id": "neg.receipt",
        "selection": "ignored_exact",
        "fixture_ids": ["fake_fixture"],
        "comparator": "relative_abs",
        "precision": "f64",
        "tolerances": {"x": 1.0},
        "cases": {"expected": ["case_a"]},
        "assertions_min": 1,
        "comparison_min": 1,
    }
    fixtures = {"fake_fixture": {"status": "READY", "sha256": "a" * 64, "env": "PARAMEND_FAKE_FIXTURE", "path": "/tmp/x"}}
    valid_receipt = {
        "check_id": "neg.receipt", "run_nonce": "n", "candidate_identity": "c", "mode": "strict",
        "fixture_ids": ["fake_fixture"], "fixture_sha256": {"fake_fixture": "a" * 64},
        "comparator": "relative_abs", "precision": "f64", "tolerances": {"x": 1.0},
        "expected_case_ids": ["case_a"], "observed_case_ids": ["case_a"],
        "assertion_count": 1, "comparison_count": 1, "passed": True,
        "finished_after_last_comparison": True,
    }
    strict_runner.validate_check_receipt(valid_receipt, check, fixtures, "n", "c", "strict")
    add("receipt.valid_passes", True, "valid receipt accepted", "accepted")
    receipt_mutations = [
        ("empty_cases", lambda r: r.update(observed_case_ids=[]), "EMPTY_CASES"),
        ("shortened_cases", lambda r: r.update(observed_case_ids=["case_a", "case_b"]), "CASE_SET_MISMATCH"),
        ("expected_shortened", lambda r: r.update(expected_case_ids=["case_b"]), "SHORTENED_CASES"),
        ("assertion_low", lambda r: r.update(assertion_count=0), "ASSERTION_COUNT_LOW"),
        ("stale_nonce", lambda r: r.update(run_nonce="old"), "STALE_RECEIPT"),
        ("candidate_mismatch", lambda r: r.update(candidate_identity="other"), "CANDIDATE_MISMATCH"),
    ]
    for label, mutate, expected in receipt_mutations:
        receipt = json.loads(json.dumps(valid_receipt))
        mutate(receipt)
        try:
            strict_runner.validate_check_receipt(receipt, check, fixtures, "n", "c", "strict")
            code = "NO_ERROR"
        except strict_runner.RunnerError as error:
            code = error.code
        add(f"receipt.{label}", code == expected, expected, code)

    # duplicate receipt output
    duplicate_dir = work / "receipt_duplicate"
    duplicate_dir.mkdir()
    existing = duplicate_dir / "exists.json"
    existing.write_text("{}")
    try:
        strict_runner._write_json_new(existing, {})
        dup_receipt_code = "NO_ERROR"
    except strict_runner.RunnerError as error:
        dup_receipt_code = error.code
    add("output.duplicate_receipt_refused", dup_receipt_code == "DUPLICATE_RECEIPT", "DUPLICATE_RECEIPT", dup_receipt_code)

    # reconciliation negative controls
    reconcile_cases = [
        ("undiscovered", [{"selection": "ignored_exact", "target": {"selector": "ext"}}], [], [], [], [{"selector": "ext"}], "UNDISCOVERED"),
        ("wrongly_ignored", [{"selection": "ordinary", "target": {"selector": "ordinary_test"}}], ["ordinary_test"], ["ordinary_test"], [{"selector": "ordinary_test"}], [], "WRONGLY_IGNORED"),
        ("externally_visible", [{"selection": "ignored_exact", "target": {"selector": "ext"}}], ["ext"], [], [], [{"selector": "ext"}], "EXTERNALLY_VISIBLE"),
        ("unexpected_discovered", [], ["extra"], [], [], [], "UNEXPECTED_DISCOVERED"),
    ]
    for label, expected_checks, all_tests, ignored_tests, ordinary_reg, external_reg, expected in reconcile_cases:
        try:
            strict_runner.reconcile_target(("root", "lib", "paramend"), expected_checks, all_tests, ignored_tests, ordinary_reg, external_reg)
            code = "NO_ERROR"
        except strict_runner.RunnerError as error:
            code = error.code
        add(f"reconcile.{label}", code == expected, expected, code)

    # manifest duplicate/empty controls
    manifest = json.loads((product_root / "scripts/verify/expected_checks.json").read_text())
    dup_manifest = json.loads(json.dumps(manifest))
    profile = dup_manifest["profiles"]["strict-ctc-reader"]
    profile["checks"].append(json.loads(json.dumps(profile["checks"][0])))
    try:
        strict_runner.validate_manifest(dup_manifest, pins, "strict-ctc-reader", "strict")
        code = "NO_ERROR"
    except strict_runner.RunnerError as error:
        code = error.code
    add("manifest.duplicate_check_id", code == "DUPLICATE_CHECK_ID", "DUPLICATE_CHECK_ID", code)
    empty_manifest = json.loads(json.dumps(manifest))
    empty_manifest["profiles"]["strict-ctc-reader"]["checks"] = []
    try:
        strict_runner.validate_manifest(empty_manifest, pins, "strict-ctc-reader", "strict")
        code = "NO_ERROR"
    except strict_runner.RunnerError as error:
        code = error.code
    add("manifest.empty_profile", code == "EMPTY_REQUIRED_SET", "EMPTY_REQUIRED_SET", code)
    wrong_mode = json.loads(json.dumps(manifest))
    try:
        strict_runner.validate_manifest(wrong_mode, pins, "strict-ctc-reader", "asset-dependent")
        code = "NO_ERROR"
    except strict_runner.RunnerError as error:
        code = error.code
    add("manifest.profile_mode_mismatch", code == "MODE_CONFLICT", "MODE_CONFLICT", code)

    # execute_profile synthetic fake executable controls (early success, etc.)
    summary_line = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.001s"
    valid_receipt_payload = json.dumps(valid_receipt)
    fake_valid = f"""
import json, os, sys
path = os.environ['PARAMEND_CHECK_RECEIPT_PATH']
with open(path, 'x') as f:
    f.write({valid_receipt_payload!r})
print({summary_line!r})
"""
    # The fake test writes the receipt from the environment's real nonce/candidate/check id.
    def fake_receipt_script(check_id: str, overrides=None):
        payload = dict(valid_receipt)
        payload["check_id"] = check_id
        payload.update(overrides or {})
        return f"""
import json, os, sys
path = os.environ['PARAMEND_CHECK_RECEIPT_PATH']
payload = json.loads({json.dumps(payload)!r})
payload['run_nonce'] = os.environ['PARAMEND_RUN_NONCE']
payload['candidate_identity'] = os.environ['PARAMEND_CANDIDATE_IDENTITY']
if payload.get('run_nonce_override') is not None:
    payload['run_nonce'] = payload.pop('run_nonce_override')
with open(path, 'x') as f:
    f.write(json.dumps(payload))
print({summary_line!r})
"""
    fake_valid = fake_receipt_script("neg.valid")
    rows, failure_code, failure_exit = _synthetic_execution_scenario(work, product_root, "valid", fake_valid)
    add("execute.valid_passes", failure_code is None and rows[0]["status"] == "PASS",
        "PASS", f"failure {failure_code} status {rows[0]['status']}")

    fake_early = f"import sys\nprint({summary_line!r})\n"
    rows, failure_code, failure_exit = _synthetic_execution_scenario(work, product_root, "early_success", fake_early)
    add("execute.early_success_rejected", failure_code == "RECEIPT_MISSING",
        "RECEIPT_MISSING", failure_code)

    fake_stale = fake_receipt_script("neg.stale_receipt", {"run_nonce_override": "old-nonce"})
    rows, failure_code, failure_exit = _synthetic_execution_scenario(work, product_root, "stale_receipt", fake_stale)
    add("execute.stale_receipt_rejected", failure_code == "STALE_RECEIPT", "STALE_RECEIPT", failure_code)

    fake_shortened = fake_receipt_script("neg.empty_cases", {"observed_case_ids": []})
    rows, failure_code, failure_exit = _synthetic_execution_scenario(work, product_root, "empty_cases", fake_shortened)
    add("execute.empty_cases_rejected", failure_code == "EMPTY_CASES", "EMPTY_CASES", failure_code)

    fake_skipped = "print('test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.001s')\n"
    rows, failure_code, failure_exit = _synthetic_execution_scenario(work, product_root, "skipped", fake_skipped)
    add("execute.skipped_rejected", failure_code == "SKIPPED_RESULT", "SKIPPED_RESULT", failure_code)

    fake_filtered = "print('test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.001s')\n"
    rows, failure_code, failure_exit = _synthetic_execution_scenario(work, product_root, "filtered", fake_filtered)
    add("execute.filter_empty_rejected", failure_code == "NO_EXECUTION", "NO_EXECUTION", failure_code)

    # pre-existing receipt path -> stale/duplicate rejection
    def precreate(scenario, output_dir, check):
        (output_dir / "receipts" / f"{strict_runner._safe_name(check['check_id'])}.json").write_text("{}")
    rows, failure_code, failure_exit = _synthetic_execution_scenario(
        work, product_root, "stale_path", fake_valid, receipt_setup=precreate
    )
    add("execute.preexisting_receipt_rejected", failure_code == "DUPLICATE_RECEIPT",
        "DUPLICATE_RECEIPT", failure_code)

    # omitted required check -> NOT_RUN via execute_profile (stop after first failure)
    rows, failure_code, failure_exit = _synthetic_execution_scenario(work, product_root, "omitted", fake_early)
    add("execute.omitted_or_unrun_not_counted",
        all(row["status"] != "PASS" for row in rows), "no pass counted", failure_code)

    # perturbed expected beyond unchanged tolerance
    tolerance_unchanged = (
        verify_common.within_loss_tolerance(1.0, 1.0 + 1e-9) is False
        and verify_common.within_loss_tolerance(1.0, 1.0 + 1e-12) is True
        and verify_common.within_gradient_tolerance(1.0, 1.0 + 1e-8, 1.0) is False
        and verify_common.within_gradient_tolerance(1.0, 1.0 + 1e-10, 1.0) is True
    )
    manifest_core = manifest["profiles"]["strict-ctc-reader"]["checks"]
    loss_tol = next(c for c in manifest_core if c["check_id"] == "full.ctc.per_sample_losses_match_torch")["tolerances"]
    grad_tol = next(c for c in manifest_core if c["check_id"] == "full.ctc.gradients_match_torch_autograd")["tolerances"]
    tolerance_unchanged = tolerance_unchanged and loss_tol == {"loss_relative": 1e-10} and grad_tol == {"gradient_absolute": 1e-9}
    add("tolerance.perturbed_expected_rejected", tolerance_unchanged,
        "perturbation past 1e-10/1e-9 rejected; text unchanged", tolerance_unchanged)

    # ---- manifest hash + candidate identity via subprocess on a scratch product copy ----
    scratch_product = work / "product_copy"
    if not scratch_product.exists():
        shutil.copytree(product_root, scratch_product)
    manifest_path = scratch_product / "scripts/verify/expected_checks.json"
    original_manifest_bytes = manifest_path.read_bytes()
    manifest_path.write_bytes(original_manifest_bytes + b"\n")
    scratch_sha_path = scratch_product / "scripts/verify/expected_checks.sha256"
    output = work / "runner_manifest_mismatch_out"
    completed = subprocess.run(
        [sys.executable, str(scratch_product / "scripts/verify/strict_runner.py"),
         "--profile", "strict-ctc-reader", "--mode", "strict",
         "--product-root", str(scratch_product),
         "--candidate-identity", "0" * 64,
         "--output-dir", str(output)],
        capture_output=True, text=True, cwd=str(scratch_product),
    )
    add("runner.manifest_hash_mismatch", completed.returncode == 9 and "MANIFEST_HASH_MISMATCH" in completed.stderr,
        "exit 9 MANIFEST_HASH_MISMATCH", f"exit {completed.returncode}: {completed.stderr.strip()[:120]}")
    manifest_path.write_bytes(original_manifest_bytes)

    # candidate identity mismatch (use real manifest, wrong supplied identity)
    output = work / "runner_candidate_mismatch_out"
    env_runner = dict(os.environ)
    for key in list(env_runner):
        if key in verify_common.ASSET_ENV_VARS:
            env_runner.pop(key, None)
    completed = subprocess.run(
        [sys.executable, str(scratch_product / "scripts/verify/strict_runner.py"),
         "--profile", "strict-ctc-reader", "--mode", "strict",
         "--product-root", str(scratch_product),
         "--candidate-identity", "0" * 64,
         "--output-dir", str(output)],
        capture_output=True, text=True, cwd=str(scratch_product), env=env_runner,
    )
    add("runner.candidate_mismatch", completed.returncode == 8 and "CANDIDATE_MISMATCH" in completed.stderr,
        "exit 8 CANDIDATE_MISMATCH", f"exit {completed.returncode}: {completed.stderr.strip()[:120]}")

    # valid restore: real preflight over the read-only verified inputs (full + reader)
    if not skip_if_unavailable("restore.valid_preflight",
                               "exit 0, full/reader READY, short projection READY",
                               full_ctc, reader_fixture):
        inputs_path = work / "valid_restore_inputs.json"
        inputs_path.write_text(json.dumps({
            "full_ctc": str(full_ctc),
            "reader_synthetic": str(reader_fixture),
        }))
        env_restore = dict(os.environ)
        for key in list(env_restore):
            if key in verify_common.ASSET_ENV_VARS:
                env_restore.pop(key, None)
        env_restore["PARAMEND_TEST_MODE"] = "strict"
        report, code = asset_preflight.run_preflight(
            product_root,
            mode="strict",
            profile="strict-ctc-reader",
            inputs_path=str(inputs_path),
            env=env_restore,
            cli_mode="strict",
        )
        restore_ok = (
            code == 0
            and report["profile_ready"] is True
            and report["fixtures"].get("full_ctc", {}).get("status") == "READY"
            and report["fixtures"].get("reader_synthetic", {}).get("status") == "READY"
            and report["fixtures"].get("short_ctc", {}).get("resolution") == "projection_from_full"
            and report["fixtures"].get("short_ctc", {}).get("status") == "READY"
            and not report["hard_failures"]
        )
        add("restore.valid_preflight", restore_ok,
            "exit 0, full/reader READY, short projection READY",
            f"exit {code}, ready {report.get('profile_ready')}",
            {"counts": report.get("counts")})

    # ---- originals unchanged ----
    after = {str(p): sha_file(p) for p in protected if p.is_file()}
    add("safety.originals_unchanged", before == after, "all protected hashes unchanged",
        "unchanged" if before == after else "CHANGED")

    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-root", default=str(Path(__file__).resolve().parents[2]),
                        help="Paramend product root; defaults to the tree this script belongs to")
    parser.add_argument("--work-dir", required=True,
                        help="fresh scratch working directory; never inside the product tree")
    parser.add_argument("--full-ctc", default=None,
                        help="verified full CTC fixture for live asset controls; omitted -> SKIPPED")
    parser.add_argument("--short-ctc", default=None,
                        help="verified short CTC fixture for live asset controls; omitted -> SKIPPED")
    parser.add_argument("--reader-fixture", default=None,
                        help="verified reader fixture for the valid-restore control; omitted -> SKIPPED")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    product_root = Path(args.product_root).resolve()
    work = Path(args.work_dir).resolve()
    full_ctc = Path(args.full_ctc).resolve() if args.full_ctc else None
    short_ctc = Path(args.short_ctc).resolve() if args.short_ctc else None
    reader_fixture = Path(args.reader_fixture).resolve() if args.reader_fixture else None
    if work.exists():
        print(f"refusing to reuse existing work dir: {work}", file=sys.stderr)
        return 2
    if product_root in work.parents or product_root == work:
        print("work dir must be outside the product tree", file=sys.stderr)
        return 2
    work.mkdir(parents=True)
    results = run_controls(product_root, work, full_ctc=full_ctc, short_ctc=short_ctc,
                           reader_fixture=reader_fixture)
    failures = [row for row in results if row.status == "FAIL"]
    skipped = [row for row in results if row.status == "SKIPPED"]
    blocked = [row for row in results if row.status == "BLOCKED"]
    report = {
        "schema_version": 1,
        "kind": "paramend-negative-controls",
        "product_root": str(product_root),
        "total": len(results),
        "passed": sum(1 for row in results if row.status == "PASS"),
        "failed": len(failures),
        "skipped": len(skipped),
        "blocked": len(blocked),
        "controls": [row.as_dict() for row in results],
    }
    text = json.dumps(report, indent=2)
    if args.json_out:
        out = Path(args.json_out)
        if out.exists():
            print(f"refusing to overwrite {out}", file=sys.stderr)
            return 2
        out.write_text(text + "\n")
    print(text)
    return 0 if not failures and not blocked else 1


if __name__ == "__main__":
    raise SystemExit(main())
