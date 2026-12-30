#!/usr/bin/env python3
"""Terminology and boundary gate for the Paramend product.

Five rules are enforced over every admitted text file in the product tree:

  1. Legacy owned brand names, the old CLI word and legacy environment prefixes are
     rejected in any case. There is no protected-token allowlist.
  2. Legacy preview ABI symbols (`ff_*`) are rejected. The genuine upstream feed-forward
     tensor names `ff_up` and `ff_down` stay valid.
  3. Temporary development chronology is rejected: phase identifiers in any case with
     or without separators (including an underscore before `phase`), short `p0NN` /
     `lifecycleNNN` forms and UTC campaign timestamp identifiers.
  4. Private and historical paths are rejected on the product surface.
  5. Semantic identifier format: a `kind` or `component` value beginning with `paramend`
     must use lowercase semantic segments separated by `.`, `_`, `-` or `/`.

Usage:
    check_terminology.py [--root DIR] [--verbose] [--binary PATH] [--skip-exact PATH]...
Exit: 0 clean, 1 leak, 2 setup error.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

# Matcher literals are assembled from pieces so this shipped checker does not itself
# contain the banned contiguous strings it looks for.
BRAND = re.compile("fa" + "cet" + "forge", re.IGNORECASE)
OLD_CLI = re.compile(r"(?<![A-Za-z0-9_])fa" + r"cet(?![A-Za-z0-9_])")
ABI_SYMBOL = re.compile(r"\bff" + r"_[A-Za-z0-9_]+")
# Genuine upstream feed-forward tensor names; not the project's preview ABI.
UPSTREAM_FF = {"ff_up", "ff_down"}

PHASE_IDENT = re.compile(
    r"(?i)(?:"
    r"(?<![a-z0-9])phase[_\- ]?\d+(?!\d)"
    r"|(?<![a-z0-9])p0\d{2,}(?!\d)"
    r"|(?<![a-z0-9])lifecycle\d+(?!\d)"
    r"|(?<![0-9])20\d{6}T\d{6}Z(?!\d)"
    r")"
)

HOME_PATH = re.compile(
    r"(?:"
    + "/ho"
    + r"me/[A-Za-z0-9_.-]+/"
    + "|"
    + "/Us"
    + r"ers/[A-Za-z0-9_.-]+/"
    + "|"
    + r"[A-Za-z]:\\Us"
    + r"ers\\"
    + ")"
)
HISTORICAL_PATH = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "hand"
    + r"offs/"
    + "|"
    + "rep"
    + r"orts/"
    + "|"
    + "evid"
    + r"ence/"
    + "|"
    + "artif"
    + r"acts/phase"
    + "|"
    + "tes"
    + r"ts/fixtures"
    + "|"
    + "doc"
    + r"s/phase"
    + "|"
    + "scri"
    + r"pts/phase"
    + "|"
    + "to"
    + r"ools/phase"
    + "|"
    + "doc"
    + r"s/research/"
    + "|"
    + "doc"
    + r"s/architecture/"
    + ")"
)

# Semantic persisted identifier format, checked for kind/component values.
SEMANTIC_FIELD = re.compile(r'"(?:kind|component)"\s*:\s*"([^"]+)"')
SEMANTIC_DOMAIN = re.compile(r"^paramend(?:[._/-][a-z0-9_]+)+$")

SKIP_DIRS = {".git", "target", "__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = (".pyc",)


def find_leaks(rel_path: str, text: str) -> list[tuple[str, int, str, str]]:
    """Return (path, line, token, context) leaks in one text file."""
    leaks: list[tuple[str, int, str, str]] = []
    lines = text.split("\n")
    for number, line in enumerate(lines, start=1):
        context = line.strip()[:140]
        seen: set[tuple[int, str]] = set()

        def add(position: int, token: str) -> None:
            key = (position, token)
            if key in seen:
                return
            seen.add(key)
            leaks.append((rel_path, number, token, context))

        for regex in (BRAND, OLD_CLI):
            for match in regex.finditer(line):
                add(match.start(), match.group(0))
        for match in ABI_SYMBOL.finditer(line):
            if match.group(0) in UPSTREAM_FF:
                continue
            add(match.start(), match.group(0))
        for regex in (PHASE_IDENT, HOME_PATH, HISTORICAL_PATH):
            for match in regex.finditer(line):
                add(match.start(), match.group(0))
        for match in SEMANTIC_FIELD.finditer(line):
            value = match.group(1)
            if value.startswith("paramend") and not SEMANTIC_DOMAIN.match(value):
                add(match.start(1), value)
    return leaks


def iter_product_files(root: pathlib.Path):
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        parts = rel.parts
        if any(part in SKIP_DIRS for part in parts):
            continue
        if path.is_dir():
            continue
        if rel.as_posix().endswith(SKIP_SUFFIXES):
            continue
        yield rel, path


def scan_root(root: pathlib.Path, verbose: bool = False, skip_exact: set[str] | None = None):
    skip_exact = skip_exact or set()
    leaks = []
    scanned = 0
    skipped = []
    for rel, path in iter_product_files(root):
        rel_text = rel.as_posix()
        if rel_text in skip_exact:
            skipped.append(rel_text)
            continue
        if path.is_symlink() or not path.is_file():
            leaks.append((rel_text, 0, "symlink-or-non-regular", "unsafe candidate path"))
            continue
        path_leaks = find_leaks(rel_text, rel_text)
        if path_leaks:
            for _, _, token, _ in path_leaks:
                leaks.append((rel_text, 0, token, "path name"))
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError) as error:
            leaks.append((rel_text, 0, "non-text-file", str(error)))
            continue
        scanned += 1
        file_leaks = find_leaks(rel_text, text)
        if verbose and file_leaks:
            for item in file_leaks:
                print("leak", item[0], item[1], item[2])
        leaks.extend(file_leaks)
    return scanned, leaks, skipped


def cli_surface(root: pathlib.Path, binary: pathlib.Path | None):
    candidate = binary if binary is not None else root / "target" / "debug" / "paramend"
    if not candidate.is_file():
        return None, []
    leaks = []
    try:
        top = subprocess.run([str(candidate), "--help"], capture_output=True, text=True,
                             timeout=60, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return candidate, [(str(candidate), 0, "cli-error", str(error))]
    commands = re.findall(r"^  ([a-z][a-z0-9-]+)\s{2,}", top.stdout, re.MULTILINE)
    helps = [["--help"]] + [[command, "--help"] for command in commands]
    for args in helps:
        try:
            out = subprocess.run([str(candidate), *args], capture_output=True, text=True,
                                 timeout=120, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        leaks.extend(find_leaks("<cli-help>", out.stdout))
    return candidate, leaks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Paramend product root")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--binary", help="compiled CLI path for help-surface checking")
    parser.add_argument("--skip-exact", action="append", default=[],
                        help="record an exact relative path to skip (pending-owner files)")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve() if args.root else pathlib.Path(__file__).resolve().parents[1]
    if not (root / "crates" / "paramend").is_dir():
        print(f"error: not a Paramend product root: {root}", file=sys.stderr)
        return 2
    scanned, leaks, skipped = scan_root(root, verbose=args.verbose,
                                        skip_exact=set(args.skip_exact))
    binary = pathlib.Path(args.binary) if args.binary else None
    checked_binary, cli_leaks = cli_surface(root, binary)
    leaks.extend(cli_leaks)
    if skipped:
        print(f"skipped exact paths (recorded): {len(skipped)}")
        for item in skipped:
            print("  SKIP " + item)
    if checked_binary is None:
        print("note: compiled CLI not present; skipped CLI help surface check")
    else:
        print(f"checked CLI help surface: {checked_binary}")
    if leaks:
        print("TERMINOLOGY/BOUNDARY GATE FAILED\n")
        for path, number, token, context in leaks:
            where = f"{path}:{number}" if number else str(path)
            print(f"  {where}: {token}")
            if context:
                print(f"      {context}")
        print(f"\nscanned {scanned} text files; {len(leaks)} leak(s)")
        return 1
    print(f"terminology gate: clean over {scanned} text files")
    print("  semantic policy: no legacy brand, preview ABI or continuation chronology")
    return 0


if __name__ == "__main__":
    sys.exit(main())
