#!/usr/bin/env python3
"""Release-content safety checks for the Paramend source candidate.

Walks the supplied product/extraction root directly (never `git ls-files`), so it
works on an extracted candidate, inside an unrelated parent Git worktree, and on a
source tree with no `.git` at all. Blocks:

  * model weights, compact archives and raster images by suffix,
  * credential-like text (case-insensitive, including private-key headers),
  * owner home paths,
  * files over the size budget,
  * symlinks, non-regular files and dangerous permission bits.

The exact checker/test files that define or exercise the detection patterns are
exempt by exact relative path only; a lookalike filename is not exempt.

Usage: check_release_safety.py [--root DIR] [--report FILE]
Exit: 0 clean, 1 blockers, 2 setup error.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import stat
import sys

HOME_PATH = re.compile(
    rb"(?:"
    + b"/ho"
    + rb"me/[A-Za-z0-9_.-]+/"
    + b"|"
    + b"/Us"
    + rb"ers/[A-Za-z0-9_.-]+/"
    + b"|"
    + rb"[A-Za-z]:\\Us"
    + rb"ers\\"
    + b")"
)
CREDENTIAL = re.compile(
    rb"(api[_-]?key|secret[_-]?key|access[_-]?token|BEGIN [A-Z ]*PRIVATE KEY)",
    re.IGNORECASE,
)
WEIGHT = re.compile(r"\.(safetensors|cact|mpk|pt|pth|gguf|onnx)$", re.IGNORECASE)
RASTER = re.compile(r"\.(png|jpe?g|gif|webp|bmp|tiff?|avif|heic|heif|jxl|ico)$", re.IGNORECASE)
MAX_BYTES = 20 * 1024 * 1024

# The exact files that define or fixture the detection patterns. A matcher is not
# the thing it matches; the exemption is an exact relative path, never a substring.
SCANNER_EXEMPT_FILES = {
    "scripts/check_release_safety.py",
    "scripts/release_candidate.py",
    "scripts/test_release_rules.py",
}
SKIP_DIRS = {".git", "target", "__pycache__", ".pytest_cache"}


def problems_with(path: str, data: bytes, max_bytes: int = MAX_BYTES) -> list[str]:
    """Return release blockers for one file's path and bytes.

    Pure and separately callable so `scripts/test_release_rules.py` drives the rule
    rather than inspecting constants.
    """
    found: list[str] = []
    if WEIGHT.search(path):
        found.append(f"weight/archive file: {path}")
    if RASTER.search(path):
        found.append(f"raster image: {path}")
    if path in SCANNER_EXEMPT_FILES:
        return found
    if HOME_PATH.search(data):
        found.append(f"owner home path: {path}")
    if CREDENTIAL.search(data):
        found.append(f"credential-like text: {path}")
    if len(data) > max_bytes:
        found.append(f"over size budget: {path} ({len(data)} bytes > {max_bytes})")
    return found


def collect_files(root: pathlib.Path):
    """Walk root deterministically; return (files, symlink_or_nonregular_blockers)."""
    files: list[tuple[str, pathlib.Path]] = []
    blockers: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        directory = pathlib.Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            child = directory / name
            if name in SKIP_DIRS:
                continue
            if child.is_symlink():
                rel = child.relative_to(root).as_posix()
                blockers.append(f"symlink directory in candidate: {rel}")
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            child = directory / name
            rel = child.relative_to(root).as_posix()
            try:
                info = os.lstat(child)
            except OSError as error:
                blockers.append(f"unreadable path: {rel} ({error})")
                continue
            if stat.S_ISLNK(info.st_mode):
                blockers.append(f"symlink file in candidate: {rel}")
                continue
            if not stat.S_ISREG(info.st_mode):
                blockers.append(f"non-regular file in candidate: {rel}")
                continue
            files.append((rel, child))
    files.sort(key=lambda item: item[0].encode())
    return files, blockers


def scan_root(root: pathlib.Path) -> dict:
    files, blockers = collect_files(root)
    total = 0
    for rel, path in files:
        try:
            info = os.lstat(path)
            data = path.read_bytes()
        except OSError as error:
            blockers.append(f"unreadable file: {rel} ({error})")
            continue
        mode = info.st_mode
        if mode & 0o7000:
            blockers.append(f"setuid/setgid/sticky mode: {rel}")
        if mode & 0o002:
            blockers.append(f"world-writable file: {rel}")
        total += len(data)
        blockers.extend(problems_with(rel, data))
    return {
        "root": str(root),
        "files_scanned": len(files),
        "total_bytes": total,
        "blockers": blockers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Paramend product/extraction root")
    parser.add_argument("--report", help="write a JSON report here")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve() if args.root else pathlib.Path(__file__).resolve().parents[1]
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    findings = scan_root(root)
    print(f"scanned files: {findings['files_scanned']}  total: {findings['total_bytes']/1e6:.1f} MB")
    print(f"blockers: {len(findings['blockers'])}")
    for blocker in findings["blockers"]:
        print("  BLOCKER " + blocker)
    if args.report:
        report_path = pathlib.Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(findings, indent=1) + "\n")
    if findings["blockers"]:
        print("\nRESULT: FAIL - release blockers present", file=sys.stderr)
        return 1
    print("\nRESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
