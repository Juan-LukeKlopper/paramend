#!/usr/bin/env python3
"""Build a deterministic reviewed-source archive for Paramend.

The candidate is the curated public product tree: every regular file under the
supplied root except VCS metadata, build output, Python bytecode caches and
top-level private data/evidence directories (assets, datasets, evidence,
experiments, handoffs, private, reports, runs, work, artifacts). Nested asset
directories such as `docs/site/assets` are public content and stay included. The
command-line build also requires the curated public surface (README, notices,
licences, release docs, guides, recipes and scripts needed by the shipped guides).
An optional reviewed inventory file binds the exact path/mode/size/SHA-256 member
list.

The archive is `paramend-v0.1.0-src.tar.gz`: tar members sorted by path, fixed
uid/gid 0, empty owner names, mtime 0, pinned modes (0644 or 0755), GNU tar format
with no PAX headers, and a gzip container with mtime=0, FLG=0 (empty filename),
XFL=2 and OS=255. The manifest is written separately and never embedded.

Usage:
  release_candidate.py --output OUT.tar.gz [--manifest OUT.json]
                       [--root DIR] [--inventory INVENTORY.json]
                       [--source-revision REV]
Exit: 0 pass, 1 rule/verification failure, 2 setup error.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import stat
import struct
import sys
import tarfile
import zlib

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 200 * 1024 * 1024
RASTER_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif", ".jxl", ".ico")
WEIGHT_SUFFIXES = (".safetensors", ".cact", ".mpk", ".pt", ".pth", ".gguf", ".onnx")
SKIP_DIRS = {".git", "target", "__pycache__", ".pytest_cache"}
# Private working directories that must never enter a public candidate. These are
# matched only at the candidate root, so `docs/site/assets/` remains public content.
TOP_LEVEL_PRIVATE_DIRS = {
    "assets",
    "artifacts",
    "datasets",
    "evidence",
    "experiments",
    "handoffs",
    "private",
    "reports",
    "runs",
    "work",
}
REQUIRED_PUBLIC_PATHS = (
    "Cargo.lock",
    "Cargo.toml",
    "CONTRIBUTING.md",
    "LICENSE",
    "LICENSES/Apache-2.0.txt",
    "LICENSES/Pillow-MIT-CMU.txt",
    "LICENSES/Zlib.txt",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "contracts/mirage-adaptation.md",
    "crates/paramend/Cargo.toml",
    "crates/paramend/README.md",
    "crates/paramend/LICENSE",
    "crates/paramend/THIRD_PARTY_NOTICES.md",
    "crates/paramend/build.rs",
    "crates/paramend/src/lib.rs",
    "crates/paramend/src/main.rs",
    "docs/agents/consumer.md",
    "docs/agents/contributor.md",
    "docs/guides/COMPACT.md",
    "docs/guides/DEPLOYMENT.md",
    "docs/guides/DEVELOPER_JOURNEY.md",
    "docs/guides/PYTHON_INTEROP.md",
    "docs/guides/QUICKSTART.md",
    "docs/guides/TRAINING.md",
    "docs/reference/DEPENDENCIES.md",
    "docs/reference/DEVELOPER_API.md",
    "docs/reference/LIMITATIONS.md",
    "docs/reference/PROVENANCE.md",
    "docs/release/KNOWN_ISSUES.md",
    "docs/release/RELEASE_NOTES_v0.1.0.md",
    "docs/release/REPRODUCTION.md",
    "docs/release/TESTED_ON.md",
    "docs/site/agents/consumer.html",
    "docs/site/agents/contributor.html",
    "docs/site/assets/site.css",
    "docs/site/assets/site.js",
    "docs/site/index.html",
    "docs/site/manifest.json",
    "docs/site/reference/provenance.html",
    "docs/site/reference/status.html",
    "examples/mirage-detection/train.toml",
    "rust-toolchain.toml",
    "scripts/check_candidate_links.py",
    "scripts/check_release_safety.py",
    "scripts/check_source_snapshots.py",
    "scripts/check_terminology.py",
    "scripts/fetch_mirage.py",
    "scripts/prepare_pets.py",
    "scripts/release_candidate.py",
    "scripts/replace_compact_scale.py",
    "scripts/test_release_rules.py",
    "tools/external-consumer/Cargo.toml",
    "tools/onnx-export/Cargo.toml",
    "tools/onnx-export/evaluate.py",
    "tools/onnx-export/verify.py",
    "tools/pybind/examples/external_training/README.md",
    "tools/pybind/examples/external_training/train.py",
)
SCANNER_FILES = {
    "scripts/check_release_safety.py",
    "scripts/release_candidate.py",
    "scripts/test_release_rules.py",
}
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
GZIP_HEADER = b"\x1f\x8b\x08\x00" + b"\x00\x00\x00\x00" + b"\x02" + b"\xff"


class CandidateError(Exception):
    """A candidate selection, safety, or archive-verification failure."""


def problems_with(path: str, data: bytes) -> list[str]:
    """Release blockers in one candidate file's path and bytes."""
    found = []
    if path.lower().endswith(WEIGHT_SUFFIXES):
        found.append(f"weight/archive file: {path}")
    if path.lower().endswith(RASTER_SUFFIXES):
        found.append(f"raster image: {path}")
    if path in SCANNER_FILES:
        return found
    if HOME_PATH.search(data):
        found.append(f"owner home path: {path}")
    if CREDENTIAL.search(data):
        found.append(f"credential-like text: {path}")
    if len(data) > MAX_FILE_BYTES:
        found.append(f"over size budget: {path} ({len(data)} bytes)")
    return found


def validate_path(path: str) -> None:
    if not isinstance(path, str) or not path:
        raise CandidateError("empty path in candidate")
    if len(path.encode("utf-8")) > 4096:
        raise CandidateError(f"path too long: {path[:80]}")
    if any(ch in path for ch in ("\x00", "\r", "\n", "\\")):
        raise CandidateError(f"unsafe character in path: {path!r}")
    if path.startswith("/") or path.endswith("/"):
        raise CandidateError(f"absolute or trailing-slash path: {path}")
    parts = path.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise CandidateError(f"unsafe path component in: {path}")
        if len(part.encode("utf-8")) > 255:
            raise CandidateError(f"path component too long: {path[:80]}")
    if path.lower().endswith(WEIGHT_SUFFIXES):
        raise CandidateError(f"weight/archive file not allowed: {path}")
    if path.lower().endswith(RASTER_SUFFIXES):
        raise CandidateError(f"raster image not allowed: {path}")


def normalise_mode(st_mode: int, rel: str) -> int:
    permissions = stat.S_IMODE(st_mode)
    if permissions & 0o7000:
        raise CandidateError(f"setuid/setgid/sticky mode not allowed: {rel}")
    if permissions & 0o002:
        raise CandidateError(f"world-writable file not allowed: {rel}")
    return 0o755 if permissions & 0o111 else 0o644


def _parse_inventory_mode(value) -> int:
    if isinstance(value, int):
        mode = value
    elif isinstance(value, str):
        text = value.lower().replace("0o", "").strip()
        try:
            mode = int(text, 8)
        except ValueError as error:
            raise CandidateError(f"invalid inventory mode: {value!r}") from error
    else:
        raise CandidateError(f"invalid inventory mode: {value!r}")
    if mode not in (0o644, 0o755):
        raise CandidateError(f"inventory mode must be 0644 or 0755, got {mode:o}")
    return mode


def load_inventory(path: pathlib.Path) -> tuple[dict[str, dict], str]:
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        raise CandidateError(f"cannot read inventory {path}: {error}") from error
    entries = data.get("files") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise CandidateError("inventory must contain a non-empty files list")
    table: dict[str, dict] = {}
    folded: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise CandidateError("inventory entry is not an object")
        rel = entry.get("path")
        if not isinstance(rel, str):
            raise CandidateError("inventory entry missing path")
        validate_path(rel)
        if rel in table:
            raise CandidateError(f"duplicate inventory path: {rel}")
        key = rel.casefold()
        if key in folded:
            raise CandidateError(f"case-fold collision in inventory: {rel}")
        folded.add(key)
        for field in ("bytes", "sha256"):
            if field not in entry:
                raise CandidateError(f"inventory entry missing {field}: {rel}")
        if not isinstance(entry["bytes"], int) or entry["bytes"] < 0:
            raise CandidateError(f"invalid inventory bytes for {rel}")
        if not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64:
            raise CandidateError(f"invalid inventory sha256 for {rel}")
        mode = _parse_inventory_mode(entry.get("mode"))
        table[rel] = {"bytes": entry["bytes"], "sha256": entry["sha256"], "mode": mode}
    return table, hashlib.sha256(raw).hexdigest()


def select_files(root: pathlib.Path, inventory_path: pathlib.Path | None = None) -> tuple[list[dict], str | None]:
    if not root.is_dir():
        raise CandidateError(f"not a directory: {root}")
    selected: list[dict] = []
    folded: dict[str, str] = {}

    def walk(directory: pathlib.Path, prefix: str) -> None:
        for entry in sorted(os.scandir(directory), key=lambda item: item.name):
            rel = f"{prefix}/{entry.name}" if prefix else entry.name
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise CandidateError(f"symlink not allowed in candidate: {rel}")
            if stat.S_ISDIR(info.st_mode):
                if entry.name in SKIP_DIRS:
                    continue
                if prefix == "" and entry.name in TOP_LEVEL_PRIVATE_DIRS:
                    continue
                walk(pathlib.Path(entry.path), rel)
                continue
            if not stat.S_ISREG(info.st_mode):
                raise CandidateError(f"non-regular file in candidate: {rel}")
            validate_path(rel)
            mode = normalise_mode(info.st_mode, rel)
            key = rel.casefold()
            if key in folded:
                raise CandidateError(f"case-fold collision: {rel} and {folded[key]}")
            folded[key] = rel
            try:
                data = pathlib.Path(entry.path).read_bytes()
            except OSError as error:
                raise CandidateError(f"cannot read {rel}: {error}") from error
            if len(data) > MAX_FILE_BYTES:
                raise CandidateError(f"file over size budget: {rel} ({len(data)} bytes)")
            blockers = problems_with(rel, data)
            if blockers:
                raise CandidateError("; ".join(blockers))
            selected.append({
                "path": rel,
                "bytes": len(data),
                "mode": mode,
                "sha256": hashlib.sha256(data).hexdigest(),
                "data": data,
            })

    walk(root, "")
    selected.sort(key=lambda member: member["path"].encode("utf-8"))
    if not selected:
        raise CandidateError("candidate selection is empty")
    total = sum(member["bytes"] for member in selected)
    if total > MAX_TOTAL_BYTES:
        raise CandidateError(f"candidate total size over budget: {total} bytes")
    inventory_sha = None
    if inventory_path is not None:
        inventory, inventory_sha = load_inventory(inventory_path)
        selected_by_path = {member["path"]: member for member in selected}
        missing = sorted(set(inventory) - set(selected_by_path))
        extra = sorted(set(selected_by_path) - set(inventory))
        if missing:
            raise CandidateError(f"inventory lists missing files: {', '.join(missing[:5])}")
        if extra:
            raise CandidateError(f"files absent from inventory: {', '.join(extra[:5])}")
        for path, expected in sorted(inventory.items()):
            actual = selected_by_path[path]
            if actual["bytes"] != expected["bytes"]:
                raise CandidateError(f"inventory size mismatch: {path}")
            if actual["sha256"] != expected["sha256"]:
                raise CandidateError(f"inventory sha256 mismatch: {path}")
            if actual["mode"] != expected["mode"]:
                raise CandidateError(f"inventory mode mismatch: {path}")
    return selected, inventory_sha


def validate_curated_surface(members: list[dict]) -> None:
    """Require the public docs, notices, licences, recipes and scripts by exact path."""
    paths = {member["path"] for member in members}
    missing = sorted(set(REQUIRED_PUBLIC_PATHS) - paths)
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f" (+{len(missing) - 10} more)"
        raise CandidateError(f"curated public candidate is missing required files: {preview}{suffix}")
    private = sorted(
        path for path in paths
        if path.split("/", 1)[0] in TOP_LEVEL_PRIVATE_DIRS
    )
    if private:
        raise CandidateError(
            "private directory content present in public candidate: "
            + ", ".join(private[:5])
        )


def assemble_tar(members: list[dict]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for member in members:
            info = tarfile.TarInfo(member["path"])
            info.type = tarfile.REGTYPE
            info.mode = member["mode"]
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            info.size = member["bytes"]
            info.linkname = ""
            info.pax_headers = {}
            tar.addfile(info, io.BytesIO(member["data"]))
    return buffer.getvalue()


def compress_gzip(tar_bytes: bytes) -> bytes:
    compressor = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
    deflated = compressor.compress(tar_bytes) + compressor.flush()
    trailer = struct.pack(
        "<II",
        zlib.crc32(tar_bytes) & 0xFFFFFFFF,
        len(tar_bytes) & 0xFFFFFFFF,
    )
    payload = GZIP_HEADER + deflated + trailer
    if gzip.decompress(payload) != tar_bytes:
        raise CandidateError("gzip compression is not lossless")
    return payload


def verify_gzip(payload: bytes) -> bytes:
    if len(payload) < 18:
        raise CandidateError("gzip payload is truncated")
    if payload[:10] != GZIP_HEADER:
        raise CandidateError("gzip header is not the pinned mtime=0/FNAME-empty/OS=255 header")
    try:
        tar_bytes = gzip.decompress(payload)
    except (OSError, EOFError, zlib.error) as error:
        raise CandidateError(f"gzip payload is invalid: {error}") from error
    return tar_bytes


def verify_archive(archive_bytes: bytes, expected_members: list[dict]) -> None:
    tar_bytes = verify_gzip(archive_bytes)
    expected = [
        (m["path"], m["mode"], m["bytes"], m["sha256"]) for m in expected_members
    ]
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tar:
            members = tar.getmembers()
            actual = []
            for info in members:
                if info.pax_headers:
                    raise CandidateError(f"PAX headers present for {info.name}")
                if info.name.startswith("PaxHeader") or info.name.endswith("/PaxHeaders"):
                    raise CandidateError(f"PAX member present: {info.name}")
                validate_path(info.name)
                if info.type != tarfile.REGTYPE:
                    raise CandidateError(f"non-regular tar member: {info.name}")
                if info.uid != 0 or info.gid != 0 or info.uname != "" or info.gname != "":
                    raise CandidateError(f"owner metadata not pinned: {info.name}")
                if info.mtime != 0:
                    raise CandidateError(f"mtime not zero: {info.name}")
                if info.linkname != "":
                    raise CandidateError(f"link name not empty: {info.name}")
                if info.mode not in (0o644, 0o755):
                    raise CandidateError(f"unexpected tar mode for {info.name}: {info.mode:o}")
                data = tar.extractfile(info).read()
                actual.append(
                    (info.name, info.mode, len(data), hashlib.sha256(data).hexdigest())
                )
    except (tarfile.TarError, OSError, AttributeError) as error:
        raise CandidateError(f"invalid tar payload: {error}") from error
    if [entry[0] for entry in actual] != sorted(entry[0] for entry in actual):
        raise CandidateError("tar members are not sorted by path")
    if len({entry[0] for entry in actual}) != len(actual):
        raise CandidateError("duplicate tar member path")
    folded: set[str] = set()
    for entry in actual:
        key = entry[0].casefold()
        if key in folded:
            raise CandidateError(f"case-fold duplicate tar member: {entry[0]}")
        folded.add(key)
    if actual != expected:
        raise CandidateError("archive members do not match the expected member manifest")


def extract_archive(archive_bytes: bytes, destination: pathlib.Path) -> dict[str, dict]:
    tar_bytes = verify_gzip(archive_bytes)
    destination.mkdir(parents=True, exist_ok=False)
    extracted: dict[str, dict] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tar:
            for info in tar.getmembers():
                validate_path(info.name)
                if info.type != tarfile.REGTYPE or info.uid != 0 or info.gid != 0:
                    raise CandidateError(f"unsafe tar member: {info.name}")
                if info.uname != "" or info.gname != "" or info.mtime != 0:
                    raise CandidateError(f"unpinned tar metadata: {info.name}")
                if info.mode not in (0o644, 0o755):
                    raise CandidateError(f"unexpected tar mode: {info.name}")
                data = tar.extractfile(info).read()
                target = destination / info.name
                target.parent.mkdir(parents=True, exist_ok=True)
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                fd = os.open(target, flags, 0o600)
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)
                os.chmod(target, info.mode)
                extracted[info.name] = {
                    "bytes": len(data),
                    "mode": info.mode,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
    except CandidateError:
        raise
    except (tarfile.TarError, OSError) as error:
        raise CandidateError(f"cannot extract archive: {error}") from error
    return extracted


def source_identity(members: list[dict]) -> str:
    lines = []
    for member in members:
        lines.append(
            f"{member['path']}\0{member['mode']:04o}\0{member['bytes']}\0{member['sha256']}\n"
        )
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def build_manifest(members: list[dict], archive_bytes: bytes, inventory_sha: str | None,
                   source_revision: str | None) -> dict:
    members_json = [
        {
            "path": member["path"],
            "bytes": member["bytes"],
            "mode": f"{member['mode']:04o}",
            "sha256": member["sha256"],
        }
        for member in members
    ]
    return {
        "schema_version": 1,
        "kind": "paramend.bounded-source-archive",
        "archive": {
            "filename": "paramend-v0.1.0-src.tar.gz",
            "bytes": len(archive_bytes),
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
        },
        "archive_recipe": {
            "tar_format": "GNU_FORMAT",
            "tar_metadata": {
                "uid": 0,
                "gid": 0,
                "uname": "",
                "gname": "",
                "mtime": 0,
                "sorted_paths": True,
                "modes": "0644 or 0755",
                "pax_headers": False,
            },
            "gzip": {
                "level": 9,
                "method": "DEFLATED",
                "wbits": -15,
                "header_hex": GZIP_HEADER.hex(),
                "mtime": 0,
                "filename": "",
                "flg": 0,
                "xfl": 2,
                "os": 255,
            },
            "python": sys.version.split()[0],
            "zlib": zlib.ZLIB_VERSION,
        },
        "source_revision": source_revision or "unknown",
        "source_identity": {
            "method": "sha256 over sorted member lines path\\0mode\\0bytes\\0sha256\\n",
            "sha256": source_identity(members),
        },
        "inventory_sha256": inventory_sha,
        "file_count": len(members),
        "content_bytes": sum(member["bytes"] for member in members),
        "excluded_scope": [
            "VCS metadata directories",
            "build output directories",
            "Python bytecode caches",
            "top-level private directories: "
            + ", ".join(sorted(TOP_LEVEL_PRIVATE_DIRS)),
        ],
        "curated_public_surface": {
            "validator": "validate_curated_surface",
            "required_paths": len(REQUIRED_PUBLIC_PATHS),
        },
        "note": "weights and datasets are acquired separately; this archive is reviewed source only",
        "members": members_json,
    }


def _write_exclusive(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise CandidateError(f"refusing existing output: {path}") from error
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _ensure_outside_root(path: pathlib.Path, root: pathlib.Path, label: str) -> None:
    resolved = path.resolve(strict=False)
    root_resolved = root.resolve(strict=False)
    if resolved == root_resolved or resolved.is_relative_to(root_resolved):
        raise CandidateError(f"{label} must be outside the candidate root: {path}")


def build_candidate(root: pathlib.Path, output: pathlib.Path,
                    manifest_path: pathlib.Path | None = None,
                    inventory_path: pathlib.Path | None = None,
                    source_revision: str | None = None,
                    require_curated: bool = False) -> dict:
    root = root.resolve()
    _ensure_outside_root(output, root, "output")
    if manifest_path is not None:
        _ensure_outside_root(manifest_path, root, "manifest")
        if manifest_path.resolve(strict=False) == output.resolve(strict=False):
            raise CandidateError("output and manifest must be different paths")
    if output.exists():
        raise CandidateError(f"refusing existing output: {output}")
    if manifest_path is not None and manifest_path.exists():
        raise CandidateError(f"refusing existing manifest: {manifest_path}")

    members, inventory_sha = select_files(root, inventory_path)
    if require_curated:
        validate_curated_surface(members)
    total = sum(member["bytes"] for member in members)
    tar_bytes = assemble_tar(members)
    archive_bytes = compress_gzip(tar_bytes)
    verify_archive(archive_bytes, members)
    if output.exists():
        raise CandidateError(f"refusing existing output: {output}")
    _write_exclusive(output, archive_bytes)
    written = output.read_bytes()
    if written != archive_bytes:
        raise CandidateError("written archive bytes differ from built bytes")
    manifest = build_manifest(members, archive_bytes, inventory_sha, source_revision)
    if manifest_path is not None:
        _write_exclusive(
            manifest_path,
            json.dumps(manifest, indent=1).encode("utf-8") + b"\n",
        )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="reviewed product root")
    parser.add_argument("--output", required=True, help="tarball path (must not exist)")
    parser.add_argument("--manifest", help="separate manifest JSON path (must not exist)")
    parser.add_argument("--inventory", help="optional reviewed inventory JSON")
    parser.add_argument("--source-revision", help="optional frozen source revision")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve() if args.root else pathlib.Path(__file__).resolve().parents[1]
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    try:
        manifest = build_candidate(
            root,
            pathlib.Path(args.output),
            pathlib.Path(args.manifest) if args.manifest else None,
            pathlib.Path(args.inventory) if args.inventory else None,
            args.source_revision,
            require_curated=True,
        )
    except CandidateError as error:
        print(f"BLOCKER {error}")
        print("RESULT: FAIL - candidate rejected", file=sys.stderr)
        return 1
    print(
        f"selected {manifest['file_count']} files, "
        f"{manifest['content_bytes']/1e6:.1f} MB source"
    )
    print(
        f"wrote {args.output} ({manifest['archive']['bytes']/1e6:.1f} MB compressed, "
        f"sha256 {manifest['archive']['sha256']})"
    )
    if args.manifest:
        print(f"wrote manifest {args.manifest}")
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
