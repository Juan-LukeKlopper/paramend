#!/usr/bin/env python3
"""Shared hardening helpers for Paramend reference recipes.

Original Paramend code. Every admitted recipe requires explicit input/output paths, verifies the
pinned Oasis reference/checkpoint/archive bytes BEFORE importing or parsing them, and refuses to
overwrite an existing output. No network access is performed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys

REFERENCE_SHA256 = "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62"
CHECKPOINT_SHA256 = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"
ARCHIVE_SHA256 = "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237"
REFERENCE_REVISION = "3d7967510c10fcdbca48a6ab325287ce3307d9fb"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_path(label: str, value) -> pathlib.Path:
    if value is None or str(value) == "":
        raise SystemExit(f"{label} is required and has no default")
    path = pathlib.Path(value)
    if not path.is_file():
        raise SystemExit(f"{label} {path} is not a readable file")
    return path


def require_sha256(label: str, path, expected: str) -> pathlib.Path:
    path = require_path(label, path)
    observed = sha256_file(path)
    if observed != expected:
        raise SystemExit(f"{label} identity differs: {observed} != {expected}")
    return path


def verify_reference(path) -> pathlib.Path:
    return require_sha256("--reference (reference.py)", path, REFERENCE_SHA256)


def verify_checkpoint(path) -> pathlib.Path:
    return require_sha256("--checkpoint", path, CHECKPOINT_SHA256)


def verify_archive(path) -> pathlib.Path:
    return require_sha256("--archive", path, ARCHIVE_SHA256)


def load_verified_reference(path, module_name: str = "paramend_reference"):
    """Verify reference.py bytes BEFORE importing it under a unique module name."""
    verified = verify_reference(path)
    spec = importlib.util.spec_from_file_location(module_name, str(verified))
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import verified reference {verified}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # The pinned Oasis file also imports its separate evaluation CLI. Fixture
    # recipes use only the independent operators. Omit the CLI path and import
    # in memory, leaving those helpers unavailable. Never load adjacent code
    # or cached bytecode in place of the verified source.
    source = verified.read_bytes()
    if hashlib.sha256(source).hexdigest() != REFERENCE_SHA256:
        raise SystemExit("reference changed before execution")
    lines = source.splitlines(keepends=True)
    for prefix in (b"sys.path.insert(0, HERE)", b"from oasis import "):
        index, = (i for i, line in enumerate(lines) if line.startswith(prefix))
        lines[index] = b"\n"
    exec(compile(b"".join(lines), str(verified), "exec", dont_inherit=True), module.__dict__)
    return module


def require_absent(path, label: str = "output") -> pathlib.Path:
    path = pathlib.Path(path)
    if path.exists() or path.is_symlink():
        raise SystemExit(f"refusing to overwrite existing {label}: {path}")
    return path


def write_exclusive_text(path, text: str) -> pathlib.Path:
    path = require_absent(path)
    if not path.parent.exists():
        raise SystemExit(f"output directory does not exist: {path.parent}")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return path


def write_exclusive_json(path, payload, indent: int = 2) -> pathlib.Path:
    return write_exclusive_text(path, json.dumps(payload, indent=indent) + "\n")


def require_input_file(label: str, value) -> pathlib.Path:
    return require_path(label, value)


def verify_input_file(label: str, value, expected_sha256: str) -> pathlib.Path:
    return require_sha256(label, value, expected_sha256)


def version_of(module) -> str:
    return str(getattr(module, "__version__", "unknown"))


def directory_digest(path) -> str:
    """SHA-256 over sorted `name\\0sha256(file)\\n` lines for a directory's regular files."""
    root = pathlib.Path(path)
    if not root.is_dir():
        raise SystemExit(f"directory does not exist: {root}")
    digest = hashlib.sha256()
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if entry.is_file():
            digest.update(entry.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(sha256_file(entry).encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()
