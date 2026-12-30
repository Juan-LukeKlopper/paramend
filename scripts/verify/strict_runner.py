#!/usr/bin/env python3
"""Strict, profile-only verification runner for Paramend.

The runner never infers its expected set from discovery, available files or command filters. It
checks the reviewed `expected_checks.json` digest, verifies the reviewed fixture pins, builds and
discovers each target, reconciles exact selectors, executes checks serially one exact name at a
time, validates per-check completion receipts, and writes an aggregate completion receipt only
after the last comparison. Any gap (missing/blocked asset, absent/duplicate/misqualified
selector, wrong feature, ignored ordinary test, skipped/empty/shortened result, stale or
duplicate receipt, count mismatch, candidate/manifest mismatch) exits nonzero.

Exit codes: 0 success; 2 invalid mode/config/profile/manifest; 3 preflight missing/mismatch/
blocked required; 4 discovery/qualification/feature failure; 5 test/command failure; 6 receipt
missing/invalid/empty/shortened/count mismatch; 7 stale/duplicate output/receipt or pre-existing
output; 8 candidate identity mismatch; 9 manifest hash mismatch; 10 internal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asset_preflight  # noqa: E402
from verify_common import (  # noqa: E402
    ASSET_ENV_VARS,
    Pins,
    VerifyError,
    json_equal,
    parse_mode,
    sha256_bytes,
    sha256_file,
)

PINNED_MANIFEST_SHA256 = "2080d2f1465ca757ecb4195de92402ac5e49223311351638c7bd82eee49e1e9f"

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_PREFLIGHT = 3
EXIT_DISCOVERY = 4
EXIT_TEST = 5
EXIT_RECEIPT = 6
EXIT_STALE = 7
EXIT_CANDIDATE = 8
EXIT_MANIFEST = 9
EXIT_INTERNAL = 10


class RunnerError(Exception):
    def __init__(self, code: str, exit_code: int, message: str = ""):
        self.code = code
        self.exit_code = exit_code
        self.message = message or code
        super().__init__(f"{code}: {message}" if message else code)

    def __str__(self):
        return f"{self.code}: {self.message}" if self.message else self.code


TOP_LEVEL_KEYS = {
    "schema_version", "manifest_id", "fixture_pins_path", "fixture_pins_sha256",
    "candidate_identity_rule", "external_declarations", "profiles",
}
PROFILE_KEYS = {"mode", "required_fixture_ids", "checks"}
CHECK_KEYS = {
    "check_id", "operation", "target", "feature_set", "host", "fixture_ids", "selection",
    "comparator", "precision", "tolerances", "cases", "branches", "assertions_min",
    "comparison_min", "requirement", "source", "fixture_selector", "argv_template",
    "report_component", "expected_report", "control_note",
}
TARGET_KEYS = {"workspace", "package", "kind", "name", "selector"}


def _reject_unknown(mapping, allowed, label):
    if not isinstance(mapping, dict):
        raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{label} is not an object")
    extra = set(mapping) - allowed
    if extra:
        raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{label} has unknown keys {sorted(extra)}")


def load_manifest(product_root: Path, pins: Pins):
    path = product_root / "scripts/verify/expected_checks.json"
    digest_path = product_root / "scripts/verify/expected_checks.sha256"
    if not path.is_file():
        raise RunnerError("MANIFEST_MISSING", EXIT_CONFIG, str(path))
    raw = path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if actual_sha != PINNED_MANIFEST_SHA256:
        raise RunnerError(
            "MANIFEST_HASH_MISMATCH",
            EXIT_MANIFEST,
            f"manifest sha256 {actual_sha} != pinned {PINNED_MANIFEST_SHA256}",
        )
    if not digest_path.is_file():
        raise RunnerError("MANIFEST_HASH_MISMATCH", EXIT_MANIFEST, "expected_checks.sha256 missing")
    digest_fields = digest_path.read_text().split()
    if not digest_fields or digest_fields[0] != actual_sha:
        raise RunnerError(
            "MANIFEST_HASH_MISMATCH", EXIT_MANIFEST, "expected_checks.sha256 disagrees with bytes"
        )
    try:
        manifest = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, str(error)) from error
    _reject_unknown(manifest, TOP_LEVEL_KEYS, "manifest")
    if manifest.get("schema_version") != 1:
        raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, "schema_version != 1")
    if manifest.get("fixture_pins_sha256") != pins.sha256:
        raise RunnerError("PIN_HASH_MISMATCH", EXIT_CONFIG, "manifest fixture_pins_sha256 differs")
    for fixture_id, pin in pins.by_id.items():
        expected = pin.get("producer_script_sha256")
        if expected is not None:
            recipe = product_root / pin["producer_script"]
            if not recipe.is_file() or sha256_file(recipe) != expected:
                raise RunnerError("PRODUCER_MISMATCH", EXIT_CONFIG, fixture_id)
    return manifest, actual_sha


def validate_manifest(manifest, pins: Pins, profile_name: str, requested_mode: str):
    profiles = manifest.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise RunnerError("EMPTY_REQUIRED_SET", EXIT_CONFIG, "manifest has no profiles")
    if profile_name not in profiles:
        raise RunnerError("PROFILE_UNKNOWN", EXIT_CONFIG, f"profile {profile_name!r} is absent")
    profile = profiles[profile_name]
    _reject_unknown(profile, PROFILE_KEYS, f"profile {profile_name}")
    if profile.get("mode") != requested_mode:
        raise RunnerError(
            "MODE_CONFLICT",
            EXIT_CONFIG,
            f"--mode {requested_mode!r} disagrees with profile mode {profile.get('mode')!r}",
        )
    checks = profile.get("checks")
    if not isinstance(checks, list) or not checks:
        raise RunnerError("EMPTY_REQUIRED_SET", EXIT_CONFIG, "profile has no checks")
    for fixture_id in profile.get("required_fixture_ids", []):
        pins.get(fixture_id)
    seen_ids = set()
    seen_selectors = set()
    for check in checks:
        _reject_unknown(check, CHECK_KEYS, "check")
        for key in ("check_id", "operation", "target", "feature_set", "host", "fixture_ids",
                    "selection", "comparator", "precision", "tolerances", "cases", "branches",
                    "assertions_min", "comparison_min", "requirement"):
            if key not in check:
                raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"check missing {key}")
        check_id = check["check_id"]
        if not isinstance(check_id, str) or not check_id:
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, "check_id invalid")
        if check_id in seen_ids:
            raise RunnerError("DUPLICATE_CHECK_ID", EXIT_CONFIG, f"duplicate check_id {check_id}")
        seen_ids.add(check_id)
        target = check["target"]
        _reject_unknown(target, TARGET_KEYS, f"target of {check_id}")
        for key in TARGET_KEYS:
            if not isinstance(target.get(key), str) or not target[key]:
                raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{check_id}: target.{key} invalid")
        selector_key = (
            target["workspace"], target["kind"], target["name"], target["selector"]
        )
        if selector_key in seen_selectors:
            raise RunnerError("DUPLICATE_SELECTOR", EXIT_CONFIG, f"duplicate target selector {selector_key}")
        seen_selectors.add(selector_key)
        if check["operation"] not in ("rust_test", "cli_command"):
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{check_id}: bad operation")
        if check["feature_set"] not in ("default", "tool-default"):
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{check_id}: bad feature_set")
        if check["requirement"] not in ("required", "optional"):
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{check_id}: bad requirement")
        if not isinstance(check["fixture_ids"], list) or not all(
            isinstance(fid, str) for fid in check["fixture_ids"]
        ):
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{check_id}: bad fixture_ids")
        for fixture_id in check["fixture_ids"]:
            pins.get(fixture_id)
        cases = check["cases"]
        if not isinstance(cases, dict) or not isinstance(cases.get("expected"), list) or not cases["expected"]:
            raise RunnerError("EMPTY_CASES", EXIT_CONFIG, f"{check_id}: expected cases empty")
        if len(set(cases["expected"])) != len(cases["expected"]):
            raise RunnerError("DUPLICATE_CASE", EXIT_CONFIG, f"{check_id}: duplicate expected case id")
        if check["operation"] == "rust_test":
            if check["selection"] not in ("ordinary", "ignored_exact"):
                raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{check_id}: bad selection")
        elif check["selection"] != "cli_argv":
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"{check_id}: bad CLI selection")
    return profile


def compute_candidate_identity(product_root: Path, manifest) -> str:
    rule = manifest.get("candidate_identity_rule")
    _reject_unknown(rule, {"description", "files"}, "candidate_identity_rule")
    files = rule.get("files")
    if not isinstance(files, list) or not files:
        raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, "candidate identity files missing")
    digest = hashlib.sha256()
    for relpath in files:
        path = product_root / relpath
        if not path.is_file():
            raise RunnerError("CANDIDATE_MISMATCH", EXIT_CANDIDATE, f"identity file missing: {relpath}")
        digest.update(relpath.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def parse_libtest_summary(text: str):
    pattern = re.compile(
        r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; "
        r"(\d+) measured; (\d+) filtered out; finished in .*$"
    )
    summaries = []
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            summaries.append(
                {
                    "status": match.group(1),
                    "passed": int(match.group(2)),
                    "failed": int(match.group(3)),
                    "ignored": int(match.group(4)),
                    "measured": int(match.group(5)),
                    "filtered": int(match.group(6)),
                }
            )
    if len(summaries) != 1:
        raise RunnerError("PARTIAL_OUTPUT", EXIT_RECEIPT, f"expected one libtest summary, found {len(summaries)}")
    return summaries[0]


def validate_libtest_result(summary, exit_code: int):
    if exit_code != 0:
        raise RunnerError("TEST_FAILED", EXIT_TEST, f"test process exited {exit_code}")
    if summary["status"] != "ok" or summary["failed"] != 0:
        raise RunnerError("TEST_FAILED", EXIT_TEST, "test process reported failures")
    if summary["passed"] == 0:
        raise RunnerError("NO_EXECUTION", EXIT_RECEIPT, "zero tests passed")
    if summary["ignored"] > 0:
        raise RunnerError("SKIPPED_RESULT", EXIT_RECEIPT, f"ignored count {summary['ignored']}")
    if summary["measured"] > 0:
        raise RunnerError("MEASURED_RESULT", EXIT_RECEIPT, f"measured count {summary['measured']}")
    if summary["passed"] != 1:
        raise RunnerError("COUNT_MISMATCH", EXIT_RECEIPT, f"expected exactly one passed test, got {summary['passed']}")


def validate_check_receipt(receipt, check, preflight_fixtures, nonce, candidate, mode):
    if not isinstance(receipt, dict):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt is not an object")
    if receipt.get("check_id") != check["check_id"]:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt check_id differs")
    if receipt.get("run_nonce") != nonce:
        raise RunnerError("STALE_RECEIPT", EXIT_STALE, "receipt run_nonce differs")
    if receipt.get("candidate_identity") != candidate:
        raise RunnerError("CANDIDATE_MISMATCH", EXIT_CANDIDATE, "receipt candidate identity differs")
    if receipt.get("mode") != mode:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt mode differs")
    receipt_fids = receipt.get("fixture_ids")
    if not isinstance(receipt_fids, list) or not all(isinstance(fid, str) for fid in receipt_fids):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt fixture_ids invalid")
    declared = check["fixture_ids"]
    if check.get("fixture_selector") == "any":
        if not receipt_fids or not set(receipt_fids).issubset(set(declared)):
            raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt fixture_ids outside allowed set")
    elif set(receipt_fids) != set(declared):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"receipt fixture_ids {receipt_fids} != {declared}")
    sha_map = receipt.get("fixture_sha256")
    if not isinstance(sha_map, dict) or not sha_map or set(sha_map) != set(receipt_fids):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt fixture_sha256 missing")
    for fixture_id, observed in sha_map.items():
        if fixture_id not in receipt_fids:
            raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"receipt sha for undeclared {fixture_id}")
        fixture_row = preflight_fixtures.get(fixture_id, {})
        expected = fixture_row.get("sha256")
        if fixture_row.get("status") != "READY" or expected is None or observed != expected:
            raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"receipt sha mismatch for {fixture_id}")
    if receipt.get("comparator") != check["comparator"]:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt comparator differs")
    if receipt.get("precision") != check["precision"]:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt precision differs")
    if not json_equal(receipt.get("tolerances"), check["tolerances"]):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt tolerances differ from manifest")
    expected_cases = check["cases"]["expected"]
    receipt_expected = receipt.get("expected_case_ids")
    receipt_observed = receipt.get("observed_case_ids")
    if not isinstance(receipt_expected, list) or not isinstance(receipt_observed, list):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt case id lists invalid")
    if not receipt_observed:
        raise RunnerError("EMPTY_CASES", EXIT_RECEIPT, "observed case list empty")
    if len(set(receipt_observed)) != len(receipt_observed):
        raise RunnerError("CASE_SET_MISMATCH", EXIT_RECEIPT, "duplicate observed case id")
    if receipt_expected != expected_cases:
        raise RunnerError("SHORTENED_CASES", EXIT_RECEIPT, "receipt expected cases differ from manifest")
    if receipt_observed != expected_cases:
        raise RunnerError("CASE_SET_MISMATCH", EXIT_RECEIPT, "observed cases differ from manifest")
    assertions = receipt.get("assertion_count")
    comparisons = receipt.get("comparison_count")
    if type(assertions) is not int or type(comparisons) is not int:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt counts invalid")
    if assertions < max(1, int(check["assertions_min"])) or comparisons < max(1, int(check["comparison_min"])):
        raise RunnerError("ASSERTION_COUNT_LOW", EXIT_RECEIPT, "assertion/comparison count below minimum")
    if receipt.get("passed") is not True:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt passed is not true")
    if receipt.get("finished_after_last_comparison") is not True:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "receipt not marked finished after last comparison")


def validate_cli_report(report, check, preflight_fixtures, pins: Pins):
    if not isinstance(report, dict):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "CLI report is not an object")
    if report.get("passed") is not True or report.get("schema_version") != 1:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "CLI report did not pass")
    fixture_id = check["fixture_ids"][0]
    fixture_row = preflight_fixtures.get(fixture_id, {})
    expected_fixture_sha = fixture_row.get("sha256")
    if fixture_row.get("status") != "READY" or report.get("fixture_sha256") != expected_fixture_sha:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "CLI fixture_sha256 differs")
    checkpoint_id = check["fixture_ids"][1]
    checkpoint_sha = preflight_fixtures.get(checkpoint_id, {}).get("sha256")
    if report.get("checkpoint_sha256") != checkpoint_sha or pins.get(checkpoint_id)["sha256"] != checkpoint_sha:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "CLI checkpoint_sha256 differs")
    reference_sha = (pins.get(fixture_id).get("schema") or {}).get("reference_sha256")
    if reference_sha and report.get("reference_sha256") != reference_sha:
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "CLI reference_sha256 differs")
    if report.get("component") != check.get("report_component"):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "CLI report component differs")
    if not json_equal(report.get("tolerances"), check["tolerances"]):
        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, "CLI report tolerances differ")
    for key in ("rust_loss", "reference_loss", "tolerances", "passed"):
        if key not in report:
            raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report missing {key}")
    for key, expected in check.get("expected_report", {}).items():
        if key not in report:
            raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report missing {key}")
        actual = report[key]
        if isinstance(expected, bool):
            if key == "second_shape":
                valid = (isinstance(actual, dict) and actual.get("input_shape") == [1, 2, 512]
                         and all(isinstance(actual.get(k), dict) and "max_absolute" in actual[k]
                                 for k in ("forward_errors", "input_gradient_errors")))
            elif key == "walsh_matrix_errors":
                valid = (isinstance(actual, dict) and actual.get("row_permutation_identity") is True
                         and all(isinstance(actual.get(k), dict) and "max_absolute" in actual[k]
                                 for k in ("natural", "sequency")))
            else:
                valid = actual is expected
            if not valid:
                raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report {key} structure differs")
        elif isinstance(expected, int) and not isinstance(expected, bool):
            if isinstance(actual, list):
                if len(actual) != expected:
                    raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report {key} length differs")
            elif isinstance(actual, dict):
                if len(actual) != expected:
                    raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report {key} count differs")
            elif actual != expected:
                raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report {key} differs")
        elif not json_equal(actual, expected):
            raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report {key} differs")

    # Count observed comparison groups, independently of the required minima.
    # Mirror the acceptance predicates in stem.rs, body.rs and hconvglu.rs.
    limits = check["tolerances"]
    observed = []
    comparisons = 0

    def require(ok, label):
        if not ok:
            raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI comparison failed: {label}")

    def compare(value, limit, label):
        nonlocal comparisons
        require(type(value) in (float, int) and 0 <= value <= limit, label)
        comparisons += 1

    def metric(data, key, limit):
        item = data.get(key)
        require(isinstance(item, dict), key)
        compare(item.get("max_absolute"), limit, key)

    def loss():
        a, b = report["rust_loss"], report["reference_loss"]
        require(type(a) in (int, float) and type(b) in (int, float), "loss")
        compare(abs(a - b), limits["loss_absolute"], "loss")

    forward = limits["forward_absolute"]
    gradient = limits["input_gradient_absolute"]
    if check["check_id"] == "cli.hconvglu":
        matrices = report["walsh_matrix_errors"]
        for order in ("natural", "sequency"):
            metric(matrices, order, limits["walsh_absolute"])
        observed.append("walsh")
        bands = report["band_unit_errors"]
        require(isinstance(bands, list) and len(bands) == 2, "band")
        for band in bands:
            require(isinstance(band, dict), "band")
            compare(band.get("max_absolute"), forward, "band")
        observed.append("band")
        metric(report, "gelu_error", 1e-6)
        observed.append("gelu")
        metric(report, "forward_errors", forward)
        metric(report, "input_gradient_errors", gradient)
        for part in ("gate", "value", "out"):
            metric(report, part + "_conv_gradient_errors", limits[part + "_gradient_absolute"])
        metric(report, "gate_bias_gradient_errors", limits["bias_gradient_absolute"])
        loss()
        observed.append("full_operator")
        metric(report["second_shape"], "forward_errors", forward)
        metric(report["second_shape"], "input_gradient_errors", gradient)
        observed.append("second_shape")
        metric(report, "walsh_variant_cross_check", limits["variant_absolute"])
        observed.append("walsh_variant")
    else:
        if check["check_id"] == "cli.stem":
            require(report["stage_shapes"] == [
                {"name": f"stem_stage{i}", "shape": [1, 32 << i, 16 >> i, 16 >> i]}
                for i in range(5)], "stem stages")
            observed.append("stem_5_stages")
        else:
            require(check["check_id"] == "cli.body" and report.get("walsh_order") == "sequency",
                    "body block")
            observed.append("body_block")
        metric(report, "forward_errors", forward)
        observed.append("forward")
        metric(report, "input_gradient_errors", gradient)
        observed.append("input_gradient")
        errors = report["gradient_errors"]
        require(isinstance(errors, dict), "parameter gradients")
        # A matching count can conceal a missing parameter and an unrelated key.
        raw = Path(fixture_row["path"]).read_bytes()
        require(sha256_bytes(raw) == expected_fixture_sha, "gradient fixture identity")
        require(errors.keys() == json.loads(raw)["gradients"].keys(), "parameter gradient names")
        for name in errors:
            metric(errors, name, limits["parameter_gradient_absolute"])
        compare(report.get("parameter_gradient_worst_absolute"),
                limits["parameter_gradient_absolute"], "worst gradient")
        observed.append("parameter_gradients")
        loss()
        observed.append("loss")
    require(observed == check["cases"]["expected"], "case set")
    require(comparisons >= max(check["comparison_min"], check["assertions_min"]), "count")
    return observed, comparisons


def reconcile_target(target_key, expected_checks, discovered_all, discovered_ignored,
                     ordinary_registry, external_registry, require_complete_ordinary=False):
    """Reconcile discovery for one built target against predeclared declarations."""
    all_set = set(discovered_all)
    ignored_set = set(discovered_ignored)
    if not ignored_set.issubset(all_set):
        raise RunnerError("DUPLICATE_DISCOVERY", EXIT_DISCOVERY, "ignored list is not a subset of all tests")
    non_ignored = all_set - ignored_set
    ordinary_sel = {entry["selector"] for entry in ordinary_registry}
    external_sel = {entry["selector"] for entry in external_registry}
    for check in expected_checks:
        selector = check["target"]["selector"]
        if check["selection"] == "ignored_exact":
            if selector in non_ignored:
                raise RunnerError("EXTERNALLY_VISIBLE", EXIT_DISCOVERY, f"{selector} is not ignored")
            if selector not in ignored_set:
                raise RunnerError("UNDISCOVERED", EXIT_DISCOVERY, f"required external test {selector} absent")
        else:
            if selector in ignored_set:
                raise RunnerError("WRONGLY_IGNORED", EXIT_DISCOVERY, f"ordinary test {selector} is ignored")
            if selector not in non_ignored:
                raise RunnerError("UNDISCOVERED", EXIT_DISCOVERY, f"required ordinary test {selector} absent")
    for selector in non_ignored:
        if selector not in ordinary_sel:
            raise RunnerError("UNEXPECTED_DISCOVERED", EXIT_DISCOVERY, f"unexpected non-ignored test {selector}")
    for selector in ignored_set:
        if selector not in external_sel:
            raise RunnerError("UNEXPECTED_IGNORED", EXIT_DISCOVERY, f"unexpected ignored test {selector}")
    for selector in external_sel:
        if selector not in ignored_set:
            raise RunnerError("UNDISCOVERED", EXIT_DISCOVERY, f"declared external test {selector} absent/visible")
    if require_complete_ordinary:
        for selector in ordinary_sel:
            if selector not in non_ignored:
                raise RunnerError("UNDISCOVERED", EXIT_DISCOVERY, f"ordinary declaration {selector} absent")
    return {"discovered": len(all_set), "non_ignored": len(non_ignored), "ignored": len(ignored_set)}


def _safe_name(check_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", check_id)


def _clean_base_env():
    env = dict(os.environ)
    for key in list(env):
        if key in ASSET_ENV_VARS:
            env.pop(key, None)
    env["RUST_TEST_THREADS"] = "1"
    env["CARGO_TERM_COLOR"] = "never"
    return env


def _run(cmd, cwd, env, stdout_path, stderr_path, timeout):
    with open(stdout_path, "x", encoding="utf-8") as out, open(stderr_path, "x", encoding="utf-8") as err:
        try:
            completed = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=out,
                stderr=err,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RunnerError("TIMEOUT", EXIT_TEST, f"command timed out: {cmd}") from error
    return completed.returncode, Path(stdout_path).read_text(errors="replace"), Path(stderr_path).read_text(errors="replace")


def _select_artifact(messages, expected_kind, expected_name, feature_set, is_test, workspace_manifest):
    candidates = []
    for message in messages:
        if message.get("reason") != "compiler-artifact":
            continue
        if not message.get("executable"):
            continue
        profile = message.get("profile") or {}
        if profile.get("test") != is_test:
            continue
        target = message.get("target") or {}
        kinds = target.get("kind") or []
        if expected_kind not in kinds and not (expected_kind == "lib" and "rlib" in kinds):
            continue
        if target.get("name") != expected_name:
            continue
        manifest_path = message.get("manifest_path")
        if manifest_path:
            try:
                resolved = Path(manifest_path).resolve()
            except OSError:
                resolved = Path(manifest_path)
            workspace_root = workspace_manifest.resolve().parent
            try:
                resolved.relative_to(workspace_root)
            except ValueError:
                continue
        candidates.append(message)
    if not candidates:
        raise RunnerError("TARGET_MISSING", EXIT_DISCOVERY, f"{expected_kind} {expected_name} artifact missing")
    executables = {message["executable"] for message in candidates}
    if len(executables) > 1:
        raise RunnerError("DUPLICATE_TARGET", EXIT_DISCOVERY, f"multiple executables for {expected_kind} {expected_name}")
    message = candidates[0]
    features = set(message.get("features") or [])
    if feature_set == "default":
        if not {"cpu", "study"}.issubset(features) or "gpu-wgpu" in features:
            raise RunnerError("WRONG_FEATURE", EXIT_DISCOVERY, f"unexpected features {sorted(features)}")
    elif feature_set == "tool-default":
        if "gpu-wgpu" in features:
            raise RunnerError("WRONG_FEATURE", EXIT_DISCOVERY, f"unexpected features {sorted(features)}")
    return message


def build_and_discover(checks, profile_mode, product_root, cargo, output_dir, manifest, ordinary_registry, external_registry):
    """Build every needed target serially, discover tests, and reconcile declarations."""
    ordinary_by_target = {}
    for entry in ordinary_registry:
        key = (entry["workspace"], entry["kind"], entry["name"])
        ordinary_by_target.setdefault(key, []).append(entry)
    external_by_target = {}
    for entry in external_registry:
        key = (entry["workspace"], entry["kind"], entry["name"])
        external_by_target.setdefault(key, []).append(entry)
    checks_by_target = {}
    for check in checks:
        if check["operation"] != "rust_test":
            continue
        target = check["target"]
        key = (target["workspace"], target["kind"], target["name"], check["feature_set"])
        checks_by_target.setdefault(key, []).append(check)
    executables = {}
    discovered = {}
    base_env = _clean_base_env()
    build_logs = []
    for index, ((workspace, kind, name, feature_set), target_checks) in enumerate(sorted(checks_by_target.items())):
        cwd = product_root if workspace == "root" else product_root / workspace
        manifest_path = cwd / "Cargo.toml"
        if not manifest_path.is_file():
            raise RunnerError("TARGET_MISSING", EXIT_DISCOVERY, f"workspace manifest missing: {manifest_path}")
        command = [cargo, "test", "--locked", "--offline", "--no-run", "--message-format=json",
                   "--manifest-path", str(manifest_path)]
        if kind == "lib":
            command.append("--lib")
        elif kind == "test":
            command += ["--test", name]
        elif kind == "bin":
            command += ["--bin", name]
        elif kind == "example":
            command += ["--example", name]
        else:
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, f"unsupported target kind {kind}")
        label = f"build_{index}_{_safe_name(workspace)}_{kind}_{_safe_name(name)}"
        out_log = output_dir / "logs" / f"{label}.out"
        err_log = output_dir / "logs" / f"{label}.err"
        code, stdout, stderr = _run(command, cwd, base_env, out_log, err_log, 3600)
        build_logs.append(str(out_log))
        if code != 0:
            raise RunnerError("BUILD_FAILED", EXIT_DISCOVERY, f"cargo build failed for {kind} {name}")
        messages = []
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        artifact = _select_artifact(messages, kind, name, feature_set, True, manifest_path)
        executable = Path(artifact["executable"])
        if not executable.is_file():
            raise RunnerError("TARGET_MISSING", EXIT_DISCOVERY, f"artifact executable missing: {executable}")
        target_key = (workspace, kind, name, feature_set)
        executables[target_key] = {
            "path": str(executable),
            "sha256": sha256_file(executable),
            "features": sorted(artifact.get("features") or []),
        }
        list_out = output_dir / "logs" / f"{label}_list.out"
        list_err = output_dir / "logs" / f"{label}_list.err"
        code, stdout, stderr = _run([str(executable), "--list"], cwd, base_env, list_out, list_err, 600)
        if code != 0:
            raise RunnerError("DISCOVERY_FAILED", EXIT_DISCOVERY, f"--list failed for {kind} {name}")
        all_names = []
        for line in stdout.splitlines():
            match = re.match(r"^(.*): test$", line.strip())
            if match:
                all_names.append(match.group(1).strip())
        if len(all_names) != len(set(all_names)):
            raise RunnerError("DUPLICATE_DISCOVERY", EXIT_DISCOVERY, f"duplicate test names in {kind} {name}")
        ignored_out = output_dir / "logs" / f"{label}_ignored.out"
        ignored_err = output_dir / "logs" / f"{label}_ignored.err"
        code, stdout, stderr = _run([str(executable), "--list", "--ignored"], cwd, base_env, ignored_out, ignored_err, 600)
        if code != 0:
            raise RunnerError("DISCOVERY_FAILED", EXIT_DISCOVERY, f"--list --ignored failed for {kind} {name}")
        ignored_names = []
        for line in stdout.splitlines():
            match = re.match(r"^(.*): test$", line.strip())
            if match:
                ignored_names.append(match.group(1).strip())
        if len(ignored_names) != len(set(ignored_names)):
            raise RunnerError("DUPLICATE_DISCOVERY", EXIT_DISCOVERY, f"duplicate ignored names in {kind} {name}")
        base_key = (workspace, kind, name)
        result = reconcile_target(
            base_key,
            target_checks,
            all_names,
            ignored_names,
            ordinary_by_target.get(base_key, []),
            external_by_target.get(base_key, []),
            require_complete_ordinary=(profile_mode == "asset-free"),
        )
        discovered[target_key] = result
    # CLI binaries are built separately
    cli_targets = {}
    for check in checks:
        if check["operation"] != "cli_command":
            continue
        target = check["target"]
        key = (target["workspace"], target["kind"], target["name"], check["feature_set"])
        cli_targets.setdefault(key, []).append(check)
    for index, ((workspace, kind, name, feature_set), target_checks) in enumerate(sorted(cli_targets.items())):
        if kind != "bin":
            raise RunnerError("MANIFEST_INVALID", EXIT_CONFIG, "CLI check target must be a bin")
        cwd = product_root if workspace == "root" else product_root / workspace
        manifest_path = cwd / "Cargo.toml"
        command = [cargo, "build", "--locked", "--offline", "--message-format=json",
                   "--manifest-path", str(manifest_path), "--bin", name]
        label = f"bin_{index}_{_safe_name(name)}"
        out_log = output_dir / "logs" / f"{label}.out"
        err_log = output_dir / "logs" / f"{label}.err"
        code, stdout, stderr = _run(command, cwd, base_env, out_log, err_log, 3600)
        if code != 0:
            raise RunnerError("BUILD_FAILED", EXIT_DISCOVERY, f"cargo build failed for bin {name}")
        messages = []
        for line in stdout.splitlines():
            if line.strip().startswith("{"):
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        artifact = _select_artifact(messages, "bin", name, feature_set, False, manifest_path)
        executable = Path(artifact["executable"])
        if not executable.is_file():
            raise RunnerError("TARGET_MISSING", EXIT_DISCOVERY, f"binary missing: {executable}")
        executables[(workspace, kind, name, feature_set)] = {
            "path": str(executable),
            "sha256": sha256_file(executable),
            "features": sorted(artifact.get("features") or []),
        }
    return executables, discovered


def _check_env(check, profile_mode, preflight_report, nonce, candidate, output_dir):
    env = _clean_base_env()
    env["PARAMEND_TEST_MODE"] = profile_mode
    env["PARAMEND_REQUIRE_PRETRAINED"] = "1" if profile_mode == "strict" else "0"
    scratch = output_dir / "scratch" / _safe_name(check["check_id"])
    scratch.mkdir(parents=True, exist_ok=True)
    env["PARAMEND_TEST_SCRATCH"] = str(scratch)
    env["PARAMEND_RUN_NONCE"] = nonce
    env["PARAMEND_CANDIDATE_IDENTITY"] = candidate
    fixtures = preflight_report["fixtures"]
    for fixture_id in check.get("fixture_ids", []):
        row = fixtures.get(fixture_id, {})
        if row.get("status") != "READY":
            continue
        pin_env = row.get("env")
        if fixture_id == "short_ctc" and row.get("resolution") == "projection_from_full":
            continue
        if pin_env and row.get("path"):
            env[pin_env] = row["path"]
    if "full_ctc" in check.get("fixture_ids", []):
        row = fixtures.get("full_ctc", {})
        if row.get("status") == "READY" and row.get("path"):
            env["PARAMEND_CTC_FIXTURE"] = row["path"]
    if "short_ctc" in check.get("fixture_ids", []):
        row = fixtures.get("short_ctc", {})
        if row.get("status") == "READY" and row.get("resolution") in ("short_file", "both_verified"):
            env["PARAMEND_CTC_SHORT_FIXTURE"] = row["path"]
    if "fp32_checkpoint" in check.get("fixture_ids", []):
        row = fixtures.get("fp32_checkpoint", {})
        if row.get("status") == "READY":
            env["PARAMEND_CHECKPOINT"] = row["path"]
    return env


def _write_json_new(path: Path, payload):
    if path.exists():
        raise RunnerError("DUPLICATE_RECEIPT", EXIT_STALE, f"refusing to overwrite {path}")
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _resolve_argv(template, binary_path, preflight_fixtures, output_path):
    argv = []
    for item in template:
        if item == "{bin}":
            argv.append(binary_path)
        elif item == "{output}":
            argv.append(str(output_path))
        elif item.startswith("{fixture:") and item.endswith("}"):
            fixture_id = item[len("{fixture:"):-1]
            row = preflight_fixtures.get(fixture_id, {})
            if row.get("status") != "READY" or not row.get("path"):
                raise RunnerError("MISSING_REQUIRED_ASSET", EXIT_PREFLIGHT, f"CLI fixture {fixture_id} not ready")
            argv.append(row["path"])
        else:
            argv.append(item)
    return argv


def execute_profile(args, manifest, profile, product_root, pins, preflight_report, output_dir,
                    executables, nonce, candidate):
    mode = profile["mode"]
    checks = profile["checks"]
    preflight_by_check = {row["check_id"]: row for row in preflight_report["checks"]}
    fixtures = preflight_report["fixtures"]
    rows = []
    failure_code = None
    failure_exit = None
    for index, check in enumerate(checks):
        check_id = check["check_id"]
        preflight_check = preflight_by_check.get(check_id, {})
        if mode == "asset-dependent" and preflight_check.get("status") != "READY":
            status = preflight_check.get("status", "NOT_READY")
            rows.append({"check_id": check_id, "status": status, "requirement": check["requirement"],
                         "reason": preflight_check.get("reason", "preflight did not mark this optional check READY")})
            continue
        if failure_code is not None:
            rows.append({"check_id": check_id, "status": "NOT_RUN", "requirement": check["requirement"],
                         "reason": f"stopped after {failure_code}"})
            continue
        safe = _safe_name(check_id)
        receipt_path = output_dir / "receipts" / f"{safe}.json"
        if receipt_path.exists():
            failure_code, failure_exit = "DUPLICATE_RECEIPT", EXIT_STALE
            rows.append({"check_id": check_id, "status": "FAIL", "reason": failure_code})
            break
        stdout_path = output_dir / "logs" / f"check_{index}_{safe}.out"
        stderr_path = output_dir / "logs" / f"check_{index}_{safe}.err"
        if stdout_path.exists() or stderr_path.exists():
            failure_code, failure_exit = "STALE_OUTPUT", EXIT_STALE
            rows.append({"check_id": check_id, "status": "FAIL", "reason": failure_code})
            break
        env = _check_env(check, mode, preflight_report, nonce, candidate, output_dir)
        env["PARAMEND_CHECK_RECEIPT_PATH"] = str(receipt_path)
        target_key = (check["target"]["workspace"], check["target"]["kind"],
                      check["target"]["name"], check["feature_set"])
        binary = executables.get(target_key)
        if binary is None:
            failure_code, failure_exit = "TARGET_MISSING", EXIT_DISCOVERY
            rows.append({"check_id": check_id, "status": "FAIL", "reason": failure_code})
            break
        started = time.time()
        try:
            if check["operation"] == "rust_test":
                selector = check["target"]["selector"]
                command = [binary["path"], "--exact", selector, "--test-threads=1", "--nocapture"]
                if check["selection"] == "ignored_exact":
                    command = [binary["path"], "--ignored", "--exact", selector,
                               "--test-threads=1", "--nocapture"]
                code, stdout, stderr = _run(command, product_root, env, stdout_path, stderr_path, args.timeout_seconds)
                summary = parse_libtest_summary(stdout)
                validate_libtest_result(summary, code)
                if check["selection"] == "ignored_exact":
                    if not receipt_path.is_file():
                        raise RunnerError("RECEIPT_MISSING", EXIT_RECEIPT, "completion receipt missing")
                    try:
                        receipt = json.loads(receipt_path.read_text())
                    except json.JSONDecodeError as error:
                        raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"receipt JSON invalid: {error}") from error
                    validate_check_receipt(receipt, check, fixtures, nonce, candidate, mode)
                row = {
                    "check_id": check_id,
                    "status": "PASS",
                    "command": command,
                    "binary_sha256": binary["sha256"],
                    "exit_code": code,
                    "stdout": str(stdout_path),
                    "stdout_sha256": sha256_file(stdout_path),
                    "stderr": str(stderr_path),
                    "stderr_sha256": sha256_file(stderr_path),
                    "summary": summary,
                    "assertion_count": None,
                    "comparison_count": None,
                    "receipt": str(receipt_path) if check["selection"] == "ignored_exact" else None,
                    "receipt_sha256": sha256_file(receipt_path) if check["selection"] == "ignored_exact" else None,
                    "seconds": time.time() - started,
                }
            else:
                output_path = output_dir / "outputs" / f"{safe}.json"
                if output_path.exists():
                    raise RunnerError("STALE_OUTPUT", EXIT_STALE, f"pre-existing CLI output {output_path}")
                argv = _resolve_argv(check["argv_template"], binary["path"], fixtures, output_path)
                code, stdout, stderr = _run(argv, product_root, env, stdout_path, stderr_path, args.timeout_seconds)
                if code != 0:
                    raise RunnerError("TEST_FAILED", EXIT_TEST, f"CLI exited {code}")
                if not output_path.is_file():
                    raise RunnerError("RECEIPT_MISSING", EXIT_RECEIPT, "CLI output report missing")
                try:
                    report = json.loads(output_path.read_text())
                except json.JSONDecodeError as error:
                    raise RunnerError("RECEIPT_INVALID", EXIT_RECEIPT, f"CLI report invalid JSON: {error}") from error
                observed, comparisons = validate_cli_report(report, check, fixtures, pins)
                receipt = {
                    "schema_version": 1,
                    "kind": "paramend-cli-check-receipt",
                    "check_id": check_id,
                    "run_nonce": nonce,
                    "candidate_identity": candidate,
                    "mode": mode,
                    "fixture_ids": check["fixture_ids"],
                    "fixture_sha256": {
                        fid: fixtures[fid]["sha256"] for fid in check["fixture_ids"]
                        if fixtures.get(fid, {}).get("status") == "READY"
                    },
                    "comparator": check["comparator"],
                    "precision": check["precision"],
                    "tolerances": check["tolerances"],
                    "expected_case_ids": check["cases"]["expected"],
                    "observed_case_ids": observed,
                    "assertion_count": comparisons,
                    "comparison_count": comparisons,
                    "passed": True,
                    "finished_after_last_comparison": True,
                }
                _write_json_new(receipt_path, receipt)
                row = {
                    "check_id": check_id,
                    "status": "PASS",
                    "command": argv,
                    "binary_sha256": binary["sha256"],
                    "exit_code": 0,
                    "stdout": str(stdout_path),
                    "stdout_sha256": sha256_file(stdout_path),
                    "stderr": str(stderr_path),
                    "stderr_sha256": sha256_file(stderr_path),
                    "assertion_count": comparisons,
                    "comparison_count": comparisons,
                    "receipt": str(receipt_path),
                    "receipt_sha256": sha256_file(receipt_path),
                    "output": str(output_path) if check["operation"] == "cli_command" else None,
                    "output_sha256": sha256_file(output_path) if check["operation"] == "cli_command" else None,
                    "seconds": time.time() - started,
                }
            rows.append(row)
        except RunnerError as error:
            failure_code, failure_exit = error.code, error.exit_code
            rows.append({
                "check_id": check_id,
                "status": "FAIL",
                "reason": error.code,
                "message": error.message,
                "stdout": str(stdout_path) if stdout_path.exists() else None,
                "stderr": str(stderr_path) if stderr_path.exists() else None,
                "exit_code": error.exit_code,
            })
            break
    # Mark remaining checks NOT_RUN after break
    processed = {row["check_id"] for row in rows}
    for check in checks:
        if check["check_id"] not in processed:
            rows.append({"check_id": check["check_id"], "status": "NOT_RUN",
                         "requirement": check["requirement"], "reason": "not reached"})
    return rows, failure_code, failure_exit


def run(args):
    product_root = Path(args.product_root).resolve()
    if not product_root.is_dir():
        raise RunnerError("PRODUCT_ROOT_MISSING", EXIT_CONFIG, str(product_root))
    if os.environ.get("PARAMEND_RUNNER_FILTER"):
        raise RunnerError("FILTERED_SELECTION", EXIT_CONFIG, "runner filters are not accepted")
    env = dict(os.environ)
    cli_mode = args.mode
    if cli_mode is None and "PARAMEND_TEST_MODE" not in env:
        raise RunnerError("INVALID_MODE", EXIT_CONFIG, "specify --mode or PARAMEND_TEST_MODE")
    try:
        effective_mode = parse_mode(env, cli_mode)
    except VerifyError as error:
        raise RunnerError(error.code, EXIT_CONFIG, error.message) from error
    pins = Pins(product_root)
    manifest, manifest_sha = load_manifest(product_root, pins)
    profile = validate_manifest(manifest, pins, args.profile, effective_mode)
    candidate = compute_candidate_identity(product_root, manifest)
    if args.candidate_identity != candidate:
        raise RunnerError(
            "CANDIDATE_MISMATCH",
            EXIT_CANDIDATE,
            f"supplied candidate identity {args.candidate_identity} != computed {candidate}",
        )
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise RunnerError("STALE_OUTPUT", EXIT_STALE, f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_dir.mkdir()
    except FileExistsError as error:
        raise RunnerError("STALE_OUTPUT", EXIT_STALE, str(output_dir)) from error
    for sub in ("logs", "receipts", "scratch", "outputs"):
        (output_dir / sub).mkdir()
    nonce = secrets.token_hex(16)
    try:
        preflight_report, preflight_code = asset_preflight.run_preflight(
            product_root,
            mode=effective_mode,
            profile=args.profile,
            inputs_path=args.inputs,
            env=env,
            cli_mode=effective_mode,
        )
    except VerifyError as error:
        _write_json_new(output_dir / "failure_receipt.json",
                        {"schema_version": 1, "kind": "paramend-run-failure", "reason": error.code,
                         "message": error.message, "profile": args.profile})
        raise RunnerError(error.code, EXIT_CONFIG, error.message) from error
    if effective_mode == "asset-dependent":
        # Asset readiness alone cannot authorize a withheld operation or establish
        # parity for a CLI whose report contract has not yet been specified.
        controls = {c["check_id"]: c for c in profile["checks"]}
        for row in preflight_report["checks"]:
            control = controls[row["check_id"]]
            if control["operation"] == "cli_command" and not control.get("expected_report"):
                row.update(status="BLOCKED", reason="No admitted CLI comparison contract")
            elif row["status"] == "NOT_READY" and not preflight_report.get("hard_failures"):
                row.update(status="SKIPPED", reason="Incomplete optional asset set")
        preflight_report["counts"]["checks_ready"] = sum(
            row["status"] == "READY" for row in preflight_report["checks"]
        )
    _write_json_new(output_dir / "preflight.json", preflight_report)
    if preflight_code != 0 or preflight_report.get("hard_failures"):
        _write_json_new(
            output_dir / "failure_receipt.json",
            {
                "schema_version": 1,
                "kind": "paramend-run-failure",
                "reason": "PREFLIGHT_FAILED",
                "profile": args.profile,
                "hard_failures": preflight_report.get("hard_failures"),
            },
        )
        raise RunnerError("PREFLIGHT_FAILED", EXIT_PREFLIGHT, "preflight did not mark the profile ready")
    # Determine which checks will execute (asset-dependent skips non-READY optional checks)
    preflight_by_check = {row["check_id"]: row for row in preflight_report["checks"]}
    executable_checks = []
    for check in profile["checks"]:
        if effective_mode == "asset-dependent":
            if preflight_by_check.get(check["check_id"], {}).get("status") != "READY":
                continue
        executable_checks.append(check)
    ordinary_registry = [
        {**entry["target"], "fixture_ids": entry["fixture_ids"]}
        for entry in manifest["profiles"]["asset-free-ordinary"]["checks"]
    ]
    external_registry = [
        {**entry["target"], "fixture_ids": entry["fixture_ids"]}
        for entry in manifest["external_declarations"]
    ]
    try:
        executables, discovered = build_and_discover(
            executable_checks,
            effective_mode,
            product_root,
            args.cargo,
            output_dir,
            manifest,
            ordinary_registry,
            external_registry,
        )
    except RunnerError as error:
        _write_json_new(
            output_dir / "failure_receipt.json",
            {"schema_version": 1, "kind": "paramend-run-failure", "reason": error.code,
             "message": error.message, "profile": args.profile},
        )
        raise
    rows, failure_code, failure_exit = execute_profile(
        args, manifest, profile, product_root, pins, preflight_report, output_dir,
        executables, nonce, candidate,
    )
    counts = {
        "discovered": sum(row.get("discovered", 0) for row in discovered.values()),
        "selected": len(profile["checks"]),
        "started": sum(1 for row in rows if row["status"] in ("PASS", "FAIL")),
        "completed": sum(1 for row in rows if row["status"] == "PASS"),
        "passed": sum(1 for row in rows if row["status"] == "PASS"),
        "failed": sum(1 for row in rows if row["status"] == "FAIL"),
        "skipped": sum(1 for row in rows if row["status"] == "SKIPPED"),
        "blocked": sum(1 for row in rows if row["status"] == "BLOCKED"),
        "not_run": sum(1 for row in rows if row["status"] == "NOT_RUN"),
    }
    required_rows = [row for row in rows if row.get("requirement", "required") == "required"]
    all_required_passed = bool(required_rows) and all(row["status"] == "PASS" for row in required_rows)
    run_receipt = {
        "schema_version": 1,
        "kind": "paramend-run-receipt",
        "run_nonce": nonce,
        "profile": args.profile,
        "mode": effective_mode,
        "candidate_identity": candidate,
        "manifest_sha256": manifest_sha,
        "fixture_pins_sha256": pins.sha256,
        "started_at": None,
        "finished_at": time.time(),
        "counts": counts,
        "checks": rows,
        "discovery": {f"{k[0]}:{k[1]}:{k[2]}:{k[3]}": v for k, v in discovered.items()},
        "parity_claim": effective_mode == "strict" and all_required_passed and failure_code is None,
        "completion_receipt": False,
    }
    _write_json_new(output_dir / "run_receipt.json", run_receipt)
    if failure_code is not None:
        _write_json_new(
            output_dir / "failure_receipt.json",
            {
                "schema_version": 1,
                "kind": "paramend-run-failure",
                "reason": failure_code,
                "profile": args.profile,
                "counts": counts,
                "checks": rows,
            },
        )
        raise RunnerError(failure_code, failure_exit or EXIT_TEST, "check failed")
    if effective_mode == "asset-dependent":
        # Not a parity pass claim: optional checks may be skipped/blocked.
        return 0
    if not all_required_passed or counts["not_run"] or counts["failed"] or counts["skipped"] or counts["blocked"]:
        _write_json_new(
            output_dir / "failure_receipt.json",
            {"schema_version": 1, "kind": "paramend-run-failure", "reason": "INCOMPLETE_PROFILE",
             "profile": args.profile, "counts": counts},
        )
        raise RunnerError("INCOMPLETE_PROFILE", EXIT_RECEIPT, "not every required check passed")
    completion = {
        "schema_version": 1,
        "kind": "paramend-completion-receipt",
        "run_nonce": nonce,
        "profile": args.profile,
        "mode": effective_mode,
        "candidate_identity": candidate,
        "manifest_sha256": manifest_sha,
        "fixture_pins_sha256": pins.sha256,
        "counts": counts,
        "required_checks": len(required_rows),
        "all_required_passed": True,
        "emitted_after_last_comparison": True,
    }
    _write_json_new(output_dir / "completion.receipt", completion)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--mode")
    parser.add_argument("--product-root", required=True)
    parser.add_argument("--inputs")
    parser.add_argument("--candidate-identity", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--cargo", default="cargo")
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        return EXIT_CONFIG if error.code != 0 else 0
    try:
        return run(args)
    except RunnerError as error:
        print(str(error), file=sys.stderr)
        return error.exit_code
    except Exception as error:  # pragma: no cover - defensive internal code
        print(f"INTERNAL: {error}", file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
