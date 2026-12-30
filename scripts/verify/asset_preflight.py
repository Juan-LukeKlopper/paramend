#!/usr/bin/env python3
"""Preflight external assets and test modes for Paramend verification.

Preflight is a *precondition* check, never test execution or parity evidence: the output always
records `test_execution_proven: false`. It uses one mode parser (`verify_common.parse_mode`), the
reviewed pins in `crates/paramend/src/test_fixture_pins.json`, and verifies each supplied asset's
exact size and SHA-256 before parsing JSON metadata. A supplied bad path/parse/mismatch is always
a failure. Absent optional assets are SKIPPED/BLOCKED in asset-dependent mode; in strict mode any
unresolved asset is a hard failure. No network access is performed and no expected output is ever
generated here.

Exit codes: 0 ready/recorded, 2 invalid configuration/manifest/pins, 3 preflight failure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_common import (  # noqa: E402
    PINS_RELATIVE_PATH,
    Pins,
    VerifyError,
    parse_mode,
    resolve_input_path,
    sha256_file,
    validate_metadata,
    verify_fixture_path,
)

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_PREFLIGHT = 3

HARD_STATUSES = ("BAD_PATH", "SIZE_MISMATCH", "HASH_MISMATCH", "PARSE_ERROR", "METADATA_MISMATCH", "COHORT_MISMATCH", "INPUT_CONFLICT", "UNTRUSTED_HASH_OVERRIDE", "FIXTURE_BLOCKED")


def _load_inputs(path):
    if path is None:
        return {}
    input_path = Path(path)
    if not input_path.is_file():
        raise VerifyError("BAD_PATH", f"--inputs {input_path} is missing")
    try:
        document = json.loads(input_path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise VerifyError("PARSE_ERROR", f"--inputs {input_path}: {error}") from error
    if isinstance(document, dict) and "fixtures" in document and isinstance(document["fixtures"], dict):
        document = document["fixtures"]
    if not isinstance(document, dict):
        raise VerifyError("PINS_INVALID", "--inputs must be a JSON object of fixture_id -> path")
    for key, value in document.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value:
            raise VerifyError("BAD_PATH", "--inputs values must be non-empty path strings")
    return document


def _load_manifest(product_root: Path, manifest_path, profile, pins: Pins):
    path = Path(manifest_path) if manifest_path else product_root / "scripts/verify/expected_checks.json"
    if not path.is_file():
        if manifest_path or profile:
            raise VerifyError("MANIFEST_MISSING", f"{path} is missing")
        return None, path
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise VerifyError("MANIFEST_INVALID", f"{path}: {error}") from error
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("profiles"), dict):
        raise VerifyError("MANIFEST_INVALID", f"{path} is not a version-1 expected-check manifest")
    if manifest.get("fixture_pins_sha256") != pins.sha256:
        raise VerifyError(
            "PIN_HASH_MISMATCH",
            f"manifest pins sha256 {manifest.get('fixture_pins_sha256')} != observed {pins.sha256}",
        )
    return manifest, path


def _public(result):
    return {key: value for key, value in result.items() if not key.startswith("_")}


def _env_set_fixture_ids(pins: Pins, env) -> set[str]:
    found = set()
    for fixture_id, pin in pins.by_id.items():
        if env.get(pin["env"]):
            found.add(fixture_id)
    if env.get("MIRAGE_CHECKPOINT"):
        found.add("fp32_checkpoint")
    return found


def _evaluate_available(fixture_id, pin, path, mode):
    """Evaluate a supplied available fixture path, mapping VerifyError to a recorded status."""
    if path is None:
        status = "MISSING_REQUIRED_ASSET" if mode == "strict" else "SKIPPED"
        return {
            "status": status,
            "fixture_id": fixture_id,
            "env": pin["env"],
            "allowed": mode != "strict",
            "reason": "no explicit verified path supplied",
        }, None
    try:
        info = verify_fixture_path(fixture_id, pin, path)
    except VerifyError as error:
        status = error.code if error.code in HARD_STATUSES else "BAD_PATH"
        return {
            "status": status,
            "fixture_id": fixture_id,
            "env": pin["env"],
            "path": str(path),
            "allowed": False,
            "error_code": error.code,
            "error": error.message,
        }, None
    public = _public(info)
    public.update(
        {
            "status": "READY",
            "fixture_id": fixture_id,
            "env": pin["env"],
            "producer": pin.get("producer"),
            "producer_script": pin.get("producer_script"),
            "precision": pin.get("precision"),
            "cohort": pin.get("cohort"),
            "allowed": True,
        }
    )
    return public, info


def _validate_short_projection(full_value, short_pin):
    cases = full_value.get("cases")
    if not isinstance(cases, list) or len(cases) != 18:
        raise VerifyError(
            "COHORT_MISMATCH",
            f"full fixture has {len(cases) if isinstance(cases, list) else 'no'} cases, expected 18",
        )
    schema = short_pin.get("schema") or {}
    expected_names = schema.get("case_names")
    if not isinstance(expected_names, list):
        raise VerifyError("PINS_INVALID", "short_ctc pin has no case_names")
    observed = [case.get("name") for case in cases[:14]]
    if observed != expected_names:
        raise VerifyError(
            "COHORT_MISMATCH",
            f"first 14 full case names differ from the short pin: {observed}",
        )


def run_preflight(
    product_root,
    mode=None,
    profile=None,
    inputs_path=None,
    inputs_map=None,
    manifest_path=None,
    env=None,
    cli_mode=None,
):
    """Run the shared preflight and return `(report, exit_code)`. Config errors raise VerifyError."""
    env = dict(os.environ if env is None else env)
    effective_mode = parse_mode(env, cli_mode if cli_mode is not None else mode)
    if profile and mode and profile:
        pass
    product_root = Path(product_root)
    pins = Pins(product_root)
    manifest, manifest_file = _load_manifest(product_root, manifest_path, profile, pins)
    manifest_sha256 = None
    profile_document = None
    if manifest is not None:
        manifest_sha256 = sha256_file(manifest_file)
        if profile:
            profiles = manifest.get("profiles", {})
            if profile not in profiles:
                raise VerifyError("PROFILE_UNKNOWN", f"profile {profile!r} is not in the manifest")
            profile_document = profiles[profile]
            profile_mode = profile_document.get("mode")
            if profile_mode not in ("asset-free", "asset-dependent", "strict"):
                raise VerifyError("MANIFEST_INVALID", f"profile {profile} has invalid mode {profile_mode!r}")
            if mode is not None and mode != profile_mode and cli_mode is None:
                raise VerifyError(
                    "MODE_CONFLICT",
                    f"--mode {mode!r} disagrees with profile mode {profile_mode!r}",
                )
            if effective_mode != profile_mode:
                raise VerifyError(
                    "MODE_CONFLICT",
                    f"effective mode {effective_mode!r} disagrees with profile mode {profile_mode!r}",
                )
    inputs = dict(inputs_map) if inputs_map is not None else _load_inputs(inputs_path)
    if effective_mode == "asset-free" and inputs:
        raise VerifyError("MODE_CONFLICT", "asset-free preflight does not accept external inputs")

    required_ids = list(profile_document.get("required_fixture_ids", [])) if profile_document else []
    check_fixture_ids = set()
    checks = []
    if profile_document:
        for check in profile_document.get("checks", []):
            for fixture_id in check.get("fixture_ids", []):
                check_fixture_ids.add(fixture_id)
            checks.append(check)
    fixture_ids = set(required_ids) | check_fixture_ids | set(inputs) | _env_set_fixture_ids(pins, env)
    if effective_mode == "asset-free" and (required_ids or check_fixture_ids or inputs):
        raise VerifyError("MODE_CONFLICT", "asset-free profile must not require external fixtures")
    # Validate unknown fixture ids before evaluation
    for fixture_id in fixture_ids:
        pins.get(fixture_id)

    fixtures = {}
    hard_failures = []
    full_info = None
    full_path = None

    def record_failure(error, fixture_id=None):
        hard_failures.append({"code": error.code, "message": error.message, "fixture_id": fixture_id})

    ordered = sorted(fixture_ids - {"short_ctc"})
    if "full_ctc" in fixture_ids and "short_ctc" in fixture_ids and "full_ctc" not in ordered:
        ordered.append("full_ctc")
    for fixture_id in ordered:
        pin = pins.get(fixture_id)
        try:
            path = resolve_input_path(fixture_id, pin, inputs, env)
        except VerifyError as error:
            record_failure(error, fixture_id)
            fixtures[fixture_id] = {
                "status": error.code,
                "fixture_id": fixture_id,
                "env": pin["env"],
                "allowed": False,
                "error_code": error.code,
                "error": error.message,
            }
            continue
        if pin["status"] != "available":
            supplied = path is not None
            record = {
                "status": "BLOCKED",
                "fixture_id": fixture_id,
                "env": pin["env"],
                "blocked_reason": pin.get("blocked_reason"),
                "supplied_path_rejected": supplied,
                "allowed": effective_mode != "strict" and not supplied,
            }
            if supplied:
                record["path"] = str(path)
                record["error_code"] = "FIXTURE_BLOCKED"
                record_failure(
                    VerifyError(
                        "FIXTURE_BLOCKED",
                        f"{fixture_id}: supplied path is not accepted while the pin is blocked",
                    ),
                    fixture_id,
                )
            elif effective_mode == "strict":
                record["error_code"] = "FIXTURE_BLOCKED"
                record_failure(
                    VerifyError("FIXTURE_BLOCKED", f"{fixture_id}: {pin.get('blocked_reason')}"),
                    fixture_id,
                )
            fixtures[fixture_id] = record
            continue
        record, info = _evaluate_available(fixture_id, pin, path, effective_mode)
        fixtures[fixture_id] = record
        if fixture_id == "full_ctc" and info is not None:
            full_info = info
            full_path = path
        if record["status"] in HARD_STATUSES:
            error = VerifyError(record["status"], record.get("error", record["status"]))
            record_failure(error, fixture_id)
        elif record["status"] == "MISSING_REQUIRED_ASSET":
            record_failure(
                VerifyError(record["status"], f"{fixture_id}: {record['reason']}"), fixture_id
            )

    if "short_ctc" in fixture_ids:
        short_pin = pins.get("short_ctc")
        try:
            short_path = resolve_input_path("short_ctc", short_pin, inputs, env)
        except VerifyError as error:
            record_failure(error, "short_ctc")
            fixtures["short_ctc"] = {
                "status": error.code,
                "fixture_id": "short_ctc",
                "env": short_pin["env"],
                "allowed": False,
                "error_code": error.code,
                "error": error.message,
            }
            short_path = None
        if "short_ctc" not in fixtures:
            if short_path is not None:
                record, info = _evaluate_available("short_ctc", short_pin, short_path, effective_mode)
                if info is not None:
                    if full_info is not None:
                        try:
                            if json.dumps(info["_value"].get("cases"), sort_keys=True) != json.dumps(
                                (full_info["_value"].get("cases") or [])[:14], sort_keys=True
                            ):
                                raise VerifyError(
                                    "COHORT_MISMATCH",
                                    "short cases differ from the first 14 full cases",
                                )
                            record["resolution"] = "both_verified"
                        except VerifyError as error:
                            record["status"] = error.code
                            record["error_code"] = error.code
                            record["error"] = error.message
                            record["allowed"] = False
                            record_failure(error, "short_ctc")
                    else:
                        record["resolution"] = "short_file"
                fixtures["short_ctc"] = record
                if record["status"] in HARD_STATUSES:
                    record_failure(
                        VerifyError(record["status"], record.get("error", record["status"])),
                        "short_ctc",
                    )
                elif record["status"] == "MISSING_REQUIRED_ASSET":
                    record_failure(
                        VerifyError(record["status"], f"short_ctc: {record['reason']}"),
                        "short_ctc",
                    )
            elif full_info is not None:
                try:
                    _validate_short_projection(full_info["_value"], short_pin)
                    fixtures["short_ctc"] = {
                        "status": "READY",
                        "fixture_id": "short_ctc",
                        "env": short_pin["env"],
                        "resolution": "projection_from_full",
                        "projected_from": "full_ctc",
                        "sha256": full_info["sha256"],
                        "bytes": full_info["bytes"],
                        "path": full_info["path"],
                        "metadata_verified": True,
                        "allowed": True,
                        "producer": short_pin.get("producer"),
                        "precision": short_pin.get("precision"),
                        "cohort": short_pin.get("cohort"),
                    }
                except VerifyError as error:
                    fixtures["short_ctc"] = {
                        "status": error.code,
                        "fixture_id": "short_ctc",
                        "env": short_pin["env"],
                        "allowed": False,
                        "error_code": error.code,
                        "error": error.message,
                    }
                    record_failure(error, "short_ctc")
            else:
                status = "MISSING_REQUIRED_ASSET" if effective_mode == "strict" else "SKIPPED"
                fixtures["short_ctc"] = {
                    "status": status,
                    "fixture_id": "short_ctc",
                    "env": short_pin["env"],
                    "allowed": effective_mode != "strict",
                    "reason": "neither the short fixture nor the full fixture was supplied",
                }
                if effective_mode == "strict":
                    record_failure(
                        VerifyError("MISSING_REQUIRED_ASSET", "short_ctc: no short or full fixture"),
                        "short_ctc",
                    )

    check_rows = []
    for check in checks:
        fixture_ids_in_check = check.get("fixture_ids", [])
        statuses = [fixtures.get(fid, {}).get("status", "NOT_EVALUATED") for fid in fixture_ids_in_check]
        # A verified standalone short CTC file needs no full file in optional
        # mode. A supplied invalid alternative must still fail preflight.
        alternative_ready = (
            effective_mode == "asset-dependent"
            and check.get("fixture_selector") == "any"
            and "READY" in statuses
            and all(status in ("READY", "SKIPPED") for status in statuses)
        )
        if alternative_ready or all(status == "READY" for status in statuses):
            status = "READY"
        elif "BLOCKED" in statuses:
            status = "BLOCKED"
        elif all(status == "SKIPPED" for status in statuses) and statuses:
            status = "SKIPPED"
        elif not statuses:
            status = "READY"
        else:
            status = "NOT_READY"
        requirement = check.get("requirement", "required")
        check_rows.append(
            {
                "check_id": check.get("check_id"),
                "requirement": requirement,
                "fixture_ids": fixture_ids_in_check,
                "status": status,
            }
        )

    if effective_mode == "strict":
        profile_ready = not hard_failures and all(
            row["status"] == "READY" for row in check_rows if row["requirement"] == "required"
        ) and all(
            fixtures.get(fid, {}).get("status") == "READY" for fid in required_ids
        )
    elif effective_mode == "asset-dependent":
        profile_ready = not hard_failures
    else:
        profile_ready = not hard_failures

    counts = {
        "ready": sum(1 for row in fixtures.values() if row["status"] == "READY"),
        "skipped": sum(1 for row in fixtures.values() if row["status"] == "SKIPPED"),
        "blocked": sum(1 for row in fixtures.values() if row["status"] == "BLOCKED"),
        "failed": sum(1 for row in fixtures.values() if row["status"] in HARD_STATUSES or row["status"] == "MISSING_REQUIRED_ASSET"),
        "checks_ready": sum(1 for row in check_rows if row["status"] == "READY"),
        "checks_total": len(check_rows),
        "hard_failures": len(hard_failures),
    }
    resolved_env = {}
    for fixture_id, row in fixtures.items():
        if row["status"] != "READY":
            continue
        pin = pins.get(fixture_id)
        if fixture_id == "short_ctc" and row.get("resolution") == "projection_from_full":
            continue
        resolved_env[pin["env"]] = row.get("path")
    report = {
        "schema_version": 1,
        "kind": "paramend-asset-preflight",
        "mode": effective_mode,
        "profile": profile,
        "product_root": str(product_root),
        "fixture_pins_path": str(pins.path),
        "fixture_pins_sha256": pins.sha256,
        "manifest_path": str(manifest_file) if manifest is not None else None,
        "manifest_sha256": manifest_sha256,
        "test_execution_proven": False,
        "fixtures": fixtures,
        "resolved_env": resolved_env,
        "checks": check_rows,
        "counts": counts,
        "hard_failures": hard_failures,
        "profile_ready": profile_ready,
    }
    exit_code = EXIT_OK if profile_ready and not hard_failures else EXIT_PREFLIGHT
    return report, exit_code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("asset-free", "asset-dependent", "strict"))
    parser.add_argument("--strict", action="store_true", help="compatibility alias for --mode strict")
    parser.add_argument("--profile")
    parser.add_argument("--product-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--inputs")
    parser.add_argument("--manifest")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    if args.strict and args.mode not in (None, "strict"):
        print("MODE_CONFLICT: --strict disagrees with --mode", file=sys.stderr)
        return EXIT_CONFIG
    cli_mode = args.mode if args.mode is not None else ("strict" if args.strict else None)
    try:
        report, code = run_preflight(
            args.product_root,
            mode=args.mode,
            profile=args.profile,
            inputs_path=args.inputs,
            manifest_path=args.manifest,
            cli_mode=cli_mode,
        )
    except VerifyError as error:
        print(str(error), file=sys.stderr)
        return EXIT_CONFIG
    text = json.dumps(report, indent=2)
    if args.json_out:
        out = Path(args.json_out)
        if out.exists():
            print(f"refusing to overwrite existing preflight output: {out}", file=sys.stderr)
            return EXIT_CONFIG
        with out.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
