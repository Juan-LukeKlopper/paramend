#!/usr/bin/env python3
"""Verify package-local source-fingerprint snapshots against the frozen source.

Two modes:

  workspace  (default)  Compare the frozen snapshots under
             `crates/paramend/src/source_inputs/` byte-for-byte with the product
             root `Cargo.toml` and `Cargo.lock`, and check that `source.rs` uses
             only package-local includes. Optionally write a freeze receipt.

  package    (`--package-root DIR --receipt FILE`)  Check an unpacked `.crate`
             without reading any parent directory: snapshots must match the
             receipt hashes and `Cargo.toml.orig` must match the member manifest
             hash recorded at freeze.

Exit: 0 clean, 1 mismatch/missing input, 2 setup error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

SNAPSHOTS = {
    "src/source_inputs/workspace_Cargo.toml": "Cargo.toml",
    "src/source_inputs/workspace_Cargo.lock": "Cargo.lock",
}
REQUIRED_SOURCE_INCLUDES = (
    'include_str!("source_inputs/workspace_Cargo.toml")',
    'include_str!("source_inputs/workspace_Cargo.lock")',
)
FORBIDDEN_SOURCE_INCLUDES = (
    'include_str!("../../../',
    'include_str!("../Cargo.lock")',
)


def digest(path: pathlib.Path) -> tuple[str, int]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"not a regular file: {path}")
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def check_source_rs(package_root: pathlib.Path) -> list[str]:
    source = package_root / "src" / "source.rs"
    if not source.is_file():
        return [f"missing {source}"]
    text = source.read_text()
    problems = []
    for token in REQUIRED_SOURCE_INCLUDES:
        if token not in text:
            problems.append(f"source.rs does not include package snapshot {token}")
    for token in FORBIDDEN_SOURCE_INCLUDES:
        if token in text:
            problems.append(f"source.rs still contains parent include {token}")
    return problems


def workspace_mode(root: pathlib.Path, receipt_path: pathlib.Path | None) -> int:
    package_root = root / "crates" / "paramend"
    if not package_root.is_dir():
        print(f"error: not a Paramend product root: {root}", file=sys.stderr)
        return 2
    problems: list[str] = []
    rows = []
    snapshot_dir = package_root / "src" / "source_inputs"
    if not snapshot_dir.is_dir():
        problems.append(f"missing snapshot directory: {snapshot_dir}")
    else:
        present = sorted(p.name for p in snapshot_dir.iterdir())
        expected = sorted(pathlib.Path(rel).name for rel in SNAPSHOTS)
        if present != expected:
            problems.append(
                f"snapshot directory must contain exactly {expected}, found {present}"
            )
    for rel, workspace_rel in SNAPSHOTS.items():
        snap = package_root / rel
        source = root / workspace_rel
        try:
            snap_sha, snap_bytes = digest(snap)
        except FileNotFoundError as error:
            problems.append(str(error))
            continue
        try:
            src_sha, src_bytes = digest(source)
        except FileNotFoundError as error:
            problems.append(str(error))
            continue
        equal = snap_sha == src_sha and snap_bytes == src_bytes
        rows.append(
            {
                "snapshot": f"crates/paramend/{rel}",
                "workspace_input": workspace_rel,
                "sha256": snap_sha,
                "bytes": snap_bytes,
                "equal": equal,
            }
        )
        if not equal:
            problems.append(
                f"snapshot differs from workspace input: {rel} ({snap_sha}) != {workspace_rel} ({src_sha})"
            )
    problems += check_source_rs(package_root)
    member = package_root / "Cargo.toml"
    try:
        member_sha, member_bytes = digest(member)
    except FileNotFoundError as error:
        problems.append(str(error))
        member_sha, member_bytes = None, None
    print(f"workspace root: {root}")
    for row in rows:
        state = "OK" if row["equal"] else "MISMATCH"
        print(
            f"  {state} {row['snapshot']} == {row['workspace_input']} "
            f"({row['bytes']} bytes, sha256 {row['sha256']})"
        )
    if member_sha:
        print(f"  member manifest (not snapshotted): {member_bytes} bytes, sha256 {member_sha}")
    for problem in problems:
        print("FAIL " + problem)
    if problems:
        print("RESULT: FAIL - frozen source snapshots do not match the workspace", file=sys.stderr)
        return 1
    if receipt_path is not None:
        if receipt_path.exists():
            print(f"refusing to overwrite existing receipt: {receipt_path}", file=sys.stderr)
            return 2
        receipt = {
            "schema_version": 1,
            "kind": "paramend.source-snapshot-receipt",
            "snapshots": {
                f"crates/paramend/{rel}": {
                    "workspace_input": workspace_rel,
                    "sha256": digest(package_root / rel)[0],
                    "bytes": digest(package_root / rel)[1],
                }
                for rel, workspace_rel in SNAPSHOTS.items()
            },
            "member_manifest": {
                "package_path": "crates/paramend/Cargo.toml",
                "sha256": member_sha,
                "bytes": member_bytes,
                "packaged_check": "Cargo.toml.orig must equal this member manifest",
            },
        }
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=1) + "\n")
        print(f"wrote receipt: {receipt_path}")
    print("RESULT: PASS - snapshots equal the frozen workspace inputs")
    return 0


def package_mode(package_root: pathlib.Path, receipt_path: pathlib.Path) -> int:
    if not package_root.is_dir():
        print(f"error: not a package root: {package_root}", file=sys.stderr)
        return 2
    if not receipt_path.is_file():
        print(f"error: frozen receipt is required in package mode: {receipt_path}", file=sys.stderr)
        return 2
    receipt = json.loads(receipt_path.read_text())
    problems: list[str] = []
    snaps = receipt.get("snapshots")
    if not isinstance(snaps, dict):
        print("error: receipt has no snapshots table", file=sys.stderr)
        return 2
    for rel in SNAPSHOTS:
        key = f"crates/paramend/{rel}"
        expected = snaps.get(key)
        if not isinstance(expected, dict) or "sha256" not in expected or "bytes" not in expected:
            problems.append(f"receipt missing snapshot entry {key}")
            continue
        target = package_root / rel
        try:
            sha, size = digest(target)
        except FileNotFoundError as error:
            problems.append(str(error))
            continue
        if sha != expected["sha256"] or size != expected["bytes"]:
            problems.append(
                f"packaged snapshot {rel} differs from frozen receipt ({sha}, {size} bytes)"
            )
        else:
            print(f"  OK {rel} matches frozen receipt ({size} bytes, sha256 {sha})")
    member = receipt.get("member_manifest")
    orig = package_root / "Cargo.toml.orig"
    if not isinstance(member, dict) or not member.get("sha256"):
        problems.append("receipt missing member_manifest.sha256")
    else:
        try:
            sha, size = digest(orig)
        except FileNotFoundError as error:
            problems.append(str(error))
        else:
            if sha != member["sha256"]:
                problems.append(
                    f"Cargo.toml.orig ({sha}) differs from frozen member manifest ({member['sha256']})"
                )
            else:
                print(f"  OK Cargo.toml.orig matches frozen member manifest ({size} bytes, sha256 {sha})")
    problems += check_source_rs(package_root)
    for problem in problems:
        print("FAIL " + problem)
    if problems:
        print("RESULT: FAIL - packaged source snapshots do not match the frozen receipt", file=sys.stderr)
        return 1
    print("RESULT: PASS - package snapshots and member manifest match the frozen receipt")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Paramend product root (workspace mode)")
    parser.add_argument("--package-root", help="unpacked crate root (package mode)")
    parser.add_argument("--receipt", help="freeze receipt JSON (write in workspace mode, read in package mode)")
    args = parser.parse_args()
    if args.package_root:
        if not args.receipt:
            print("error: --package-root requires --receipt", file=sys.stderr)
            return 2
        if args.root:
            print("error: choose one of --root or --package-root", file=sys.stderr)
            return 2
        return package_mode(pathlib.Path(args.package_root), pathlib.Path(args.receipt))
    if args.receipt and not args.root:
        # Writing a receipt still requires an explicit workspace root.
        print("error: --receipt requires --root in workspace mode", file=sys.stderr)
        return 2
    root = pathlib.Path(args.root).resolve() if args.root else pathlib.Path(__file__).resolve().parents[1]
    receipt = pathlib.Path(args.receipt) if args.receipt else None
    return workspace_mode(root, receipt)


if __name__ == "__main__":
    sys.exit(main())
