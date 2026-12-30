#!/usr/bin/env python3
"""Drive the Paramend release/content rules with positive and negative fixtures.

An exit status proves a check ran; it does not prove the check works. Every case
below calls the deciding function or builds a real temporary candidate, so
reintroducing a defect makes the corresponding case fail. No repository files are
modified and no network is used.

Run: python3 scripts/test_release_rules.py
Exit: 0 when every case behaves as declared, 1 otherwise.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent


def load(name: str, relative: str):
    path = ROOT / relative
    if not path.is_file():
        path = SCRIPT_DIR / Path(relative).name
    if not path.is_file():
        raise SystemExit(f"required check module absent: {relative}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


safety = load("check_release_safety", "scripts/check_release_safety.py")
candidate = load("release_candidate", "scripts/release_candidate.py")
terminology = load("check_terminology", "scripts/check_terminology.py")
links = load("check_candidate_links", "scripts/check_candidate_links.py")
snapshots = load("check_source_snapshots", "scripts/check_source_snapshots.py")

CASES: list[tuple[str, bool, object, str]] = []


def run(description: str, expected, function) -> None:
    try:
        actual = function()
    except Exception as error:  # a test exception is a failure, never a pass
        CASES.append((description, expected, f"ERROR: {error}", "exception"))
        return
    CASES.append((description, expected, actual, ""))


def case(description: str, expected, actual) -> None:
    CASES.append((description, expected, actual, ""))


def raises_candidate(function) -> bool:
    try:
        function()
    except candidate.CandidateError:
        return True
    return False


# Fixture strings assembled at runtime so this shipped checker does not carry the
# banned contiguous tokens it tests against.
HOME_SAMPLE = b'path = "/ho' + b'me/someone/project/data"\n'
HOME_JL = b'/ho' + b'me/jl/work/file.rs'
USERS_SAMPLE = b"/Us" + b"ers/someone/file.rs"
SECRET = b'API' + b'_KEY = "abcdef0123456789abcdef"\n'
SECRET_UPPER = b'API' + b'_KEY="abcdef0123456789"\n'
PRIVATE_KEY = b"-----BEGIN RSA " + b"PRIVATE KEY-----\n"
ORDINARY = b"pub fn add(a: u32, b: u32) -> u32 { a + b }\n"


def make_tree(root: Path, files: dict[str, bytes], modes: dict[str, int] | None = None) -> None:
    modes = modes or {}
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, modes.get(rel, 0o644))


def build_inventory(root: Path, target: Path, overrides: dict | None = None,
                    omit: set[str] | None = None, extra: list[dict] | None = None) -> None:
    overrides = overrides or {}
    omit = omit or set()
    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        if rel in omit:
            continue
        data = path.read_bytes()
        info = os.lstat(path)
        entry = {
            "path": rel,
            "bytes": len(data),
            "mode": candidate.normalise_mode(info.st_mode, rel),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        entry.update(overrides.get(rel, {}))
        entries.append(entry)
    if extra:
        entries.extend(extra)
    target.write_text(json.dumps({"schema_version": 1, "files": entries}))


def build_pair(root: Path, work: Path, name: str = "a") -> tuple[Path, Path, dict]:
    out = work / f"{name}.tar.gz"
    manifest_path = work / f"{name}.manifest.json"
    manifest = candidate.build_candidate(root, out, manifest_path)
    return out, manifest_path, manifest


# ---------------------------------------------------------------------------
# check_release_safety.py
# ---------------------------------------------------------------------------
case("safety flags a credential in an ordinary source file", True,
     bool(safety.problems_with("crates/paramend/src/model.rs", SECRET)))
case("safety flags a lookalike-named file (exact path exemption only)", True,
     bool(safety.problems_with("scripts/secrets_check_release_safety_backup.py", SECRET)))
case("safety exempts the exact candidate builder path", True,
     safety.problems_with("scripts/release_candidate.py", SECRET) == [])
case("safety exempts the exact safety checker path", True,
     safety.problems_with("scripts/check_release_safety.py", SECRET) == [])
case("safety exempts the exact rule-test path", True,
     safety.problems_with("scripts/test_release_rules.py", SECRET) == [])
case("safety does not exempt ordinary source", True,
     "crates/paramend/src/model.rs" not in safety.SCANNER_EXEMPT_FILES)
case("safety flags an uppercase credential assignment", True,
     bool(safety.problems_with("crates/paramend/src/model.rs", SECRET_UPPER)))
case("safety flags a private key header", True,
     bool(safety.problems_with("crates/paramend/src/model.rs", PRIVATE_KEY)))
case("safety scans lockfiles for credentials", True,
     bool(safety.problems_with("Cargo.lock", SECRET)))
case("safety flags an owner home path", True,
     bool(safety.problems_with("crates/paramend/src/model.rs", HOME_SAMPLE)))
case("safety flags another home path", True,
     bool(safety.problems_with("crates/paramend/src/model.rs", HOME_JL)))
case("safety flags a macOS user path", True,
     bool(safety.problems_with("crates/paramend/src/model.rs", USERS_SAMPLE)))
case("safety flags a weight file even below fixture size", True,
     bool(safety.problems_with("datasets/model.safetensors", ORDINARY)))
case("safety flags a compact archive", True,
     bool(safety.problems_with("artifacts/model.cact", ORDINARY)))
case("safety flags an ONNX model file", True,
     bool(safety.problems_with("deploy/package/encoder.onnx", ORDINARY)))
for extension in ("PNG", "jpg", "JPEG", "gif", "webp", "bmp", "tif", "tiff", "avif", "heic", "heif", "jxl", "ico"):
    raster = f"docs/sample.{extension}"
    try:
        candidate.validate_path(raster)
        refused = False
    except candidate.CandidateError:
        refused = True
    case(f"both scanners and path validation reject {extension}", True,
         refused and bool(safety.problems_with(raster, ORDINARY)) and
         bool(candidate.problems_with(raster, ORDINARY)))
case("site SVG remains allowed", True,
     not safety.problems_with("docs/site/assets/mark.svg", ORDINARY) and
     not candidate.problems_with("docs/site/assets/mark.svg", ORDINARY))
case("safety ignores ordinary source", False,
     bool(safety.problems_with("crates/paramend/src/model.rs", ORDINARY)))
case("safety flags an over-budget file", True,
     bool(safety.problems_with("crates/paramend/src/model.rs", ORDINARY, max_bytes=4)))


def safety_scan_modes_and_links() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        root.mkdir()
        (root / "ok.rs").write_bytes(ORDINARY)
        os.chmod(root / "ok.rs", 0o666)
        os.symlink(root / "ok.rs", root / "link.rs")
        findings = safety.scan_root(root)
        return any("world-writable" in b for b in findings["blockers"]) and any(
            "symlink" in b for b in findings["blockers"]
        )


run("safety scan rejects world-writable and symlink entries", True, safety_scan_modes_and_links)


def safety_scan_parent_git() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp) / "parent"
        (parent / ".git").mkdir(parents=True)
        (parent / ".git" / "HEAD").write_text("ref: refs/heads/master\n")
        root = parent / "candidate"
        root.mkdir()
        (root / "secret.rs").write_bytes(SECRET)
        findings = safety.scan_root(root)
        if findings["files_scanned"] != 1:
            return False
        if not findings["blockers"]:
            return False
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_release_safety.py"),
             "--root", str(root)],
            cwd=tmp, capture_output=True, text=True,
        )
        return completed.returncode == 1 and "BLOCKER" in completed.stdout


run("safety scans an extracted tree under an unrelated parent .git", True, safety_scan_parent_git)


def safety_report_clean() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        root.mkdir()
        (root / "ok.rs").write_bytes(ORDINARY)
        report = Path(tmp) / "report.json"
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_release_safety.py"),
             "--root", str(root), "--report", str(report)],
            cwd=tmp, capture_output=True, text=True,
        )
        if completed.returncode != 0 or not report.is_file():
            return False
        payload = json.loads(report.read_text())
        return payload["files_scanned"] == 1 and payload["blockers"] == []


run("safety emits a clean JSON report", True, safety_report_clean)

# ---------------------------------------------------------------------------
# release_candidate.py: selection, inventory, archive determinism, verification
# ---------------------------------------------------------------------------
def candidate_selection_cases() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        root.mkdir()
        make_tree(root, {"src/a.rs": ORDINARY, "Cargo.toml": b"[workspace]\n"})
        out = base / "out.tar.gz"
        manifest = base / "manifest.json"
        built = candidate.build_candidate(root, out, manifest)
        if built["file_count"] != 2 or not out.is_file() or not manifest.is_file():
            return False
        # Existing outputs are refused.
        if not raises_candidate(lambda: candidate.build_candidate(root, out, base / "m2.json")):
            return False
        if not raises_candidate(lambda: candidate.build_candidate(root, base / "o2.tar.gz", manifest)):
            return False
        # Output/manifest inside the root are refused.
        if not raises_candidate(lambda: candidate.build_candidate(root, root / "o.tar.gz")):
            return False
        if not raises_candidate(lambda: candidate.build_candidate(root, base / "o3.tar.gz", root / "m3.json")):
            return False
        return True


run("candidate build refuses existing outputs and paths inside the root", True,
    candidate_selection_cases)


def candidate_inventory_cases() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        make_tree(root, {"src/a.rs": ORDINARY, "Cargo.toml": b"[workspace]\n"})
        inv = base / "inventory.json"
        build_inventory(root, inv)
        out = base / "out.tar.gz"
        manifest = base / "manifest.json"
        candidate.build_candidate(root, out, manifest, inv)
        # Missing listed file.
        bad = base / "bad_missing.json"
        build_inventory(root, bad, extra=[{"path": "src/missing.rs", "bytes": 1, "mode": 0o644, "sha256": "0" * 64}])
        if not raises_candidate(lambda: candidate.build_candidate(root, base / "o1.tar.gz", inventory_path=bad)):
            return False
        # Extra unlisted file: inventory omits Cargo.toml.
        bad = base / "bad_extra.json"
        build_inventory(root, bad, omit={"Cargo.toml"})
        if not raises_candidate(lambda: candidate.build_candidate(root, base / "o2.tar.gz", inventory_path=bad)):
            return False
        # Duplicate path in inventory.
        bad = base / "dup.json"
        data = json.loads(inv.read_text())
        data["files"].append(dict(data["files"][0]))
        bad.write_text(json.dumps(data))
        if not raises_candidate(lambda: candidate.build_candidate(root, base / "o3.tar.gz", inventory_path=bad)):
            return False
        # Case-fold duplicate in inventory.
        bad = base / "fold.json"
        data = json.loads(inv.read_text())
        data["files"].append({"path": "Cargo.TOML", "bytes": 1, "mode": 0o644, "sha256": "0" * 64})
        bad.write_text(json.dumps(data))
        if not raises_candidate(lambda: candidate.build_candidate(root, base / "o4.tar.gz", inventory_path=bad)):
            return False
        # Size, hash and mode mismatches.
        for field, value in (("bytes", 999), ("sha256", "f" * 64), ("mode", "0755")):
            bad = base / f"bad_{field}.json"
            build_inventory(root, bad, overrides={"src/a.rs": {field: value}})
            if not raises_candidate(lambda b=bad: candidate.build_candidate(root, base / f"o_{field}.tar.gz", inventory_path=b)):
                return False
        # Empty inventory.
        bad = base / "empty.json"
        bad.write_text(json.dumps({"files": []}))
        if not raises_candidate(lambda: candidate.build_candidate(root, base / "o5.tar.gz", inventory_path=bad)):
            return False
        return True


run("candidate inventory is exhaustive and checks bytes, hash and mode", True,
    candidate_inventory_cases)


def candidate_unsafe_paths() -> bool:
    unsafe = [
        "", "../x", "/abs", "a//b", "a\\b", "a\x00b", "a\nb", "a\rb",
        "trailing/", "./x", "a/../b", ".", "..", "a/" + "x" * 300,
    ]
    for path in unsafe:
        try:
            candidate.validate_path(path)
        except candidate.CandidateError:
            continue
        return False
    for good in ("Cargo.toml", "src/a.rs", "tools/x/README.md"):
        candidate.validate_path(good)
    return True


run("candidate rejects unsafe paths and accepts ordinary relative paths", True,
    candidate_unsafe_paths)


def candidate_symlink_and_fifo() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        root.mkdir()
        (root / "a.rs").write_bytes(ORDINARY)
        os.symlink(root / "a.rs", root / "link.rs")
        if not raises_candidate(lambda: candidate.select_files(root)):
            return False
        root2 = base / "root2"
        (root2 / "target").mkdir(parents=True)
        os.symlink(root2 / "target", root2 / "linkdir")
        if not raises_candidate(lambda: candidate.select_files(root2)):
            return False
        if hasattr(os, "mkfifo"):
            root3 = base / "root3"
            root3.mkdir()
            os.mkfifo(root3 / "fifo")
            if not raises_candidate(lambda: candidate.select_files(root3)):
                return False
        root4 = base / "root4"
        root4.mkdir()
        (root4 / "A.txt").write_bytes(b"a")
        (root4 / "a.txt").write_bytes(b"b")
        if not raises_candidate(lambda: candidate.select_files(root4)):
            return False
        root5 = base / "root5"
        root5.mkdir()
        (root5 / "x.rs").write_bytes(ORDINARY)
        os.chmod(root5 / "x.rs", 0o777)
        if not raises_candidate(lambda: candidate.select_files(root5)):
            return False
        return True


run("candidate rejects symlinks, FIFOs, case-fold collisions and mode 0777", True,
    candidate_symlink_and_fifo)


def candidate_deterministic_and_headers() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root_a = base / "loc-a" / "root"
        root_b = base / "elsewhere" / "deeper" / "root"
        files = {
            "Cargo.toml": b"[workspace]\n",
            "src/a.rs": ORDINARY,
            "scripts/tool.py": b"print('ok')\n",
            "run.sh": b"#!/bin/sh\necho ok\n",
        }
        modes = {"scripts/tool.py": 0o755, "run.sh": 0o644}
        make_tree(root_a, files, modes)
        make_tree(root_b, files, modes)
        # Different mtimes on the two trees must not leak into the archive.
        os.utime(root_a / "src/a.rs", (1000, 1000))
        os.utime(root_b / "src/a.rs", (2000, 2000))
        out_a = base / "one.tar.gz"
        out_b = base / "two-with-another-name.tar.gz"
        manifest_a = candidate.build_candidate(root_a, out_a, base / "one.json")
        manifest_b = candidate.build_candidate(root_b, out_b, base / "two.json")
        bytes_a = out_a.read_bytes()
        bytes_b = out_b.read_bytes()
        if bytes_a != bytes_b or manifest_a["archive"]["sha256"] != manifest_b["archive"]["sha256"]:
            return False
        header = bytes_a[:10]
        if header[:2] != b"\x1f\x8b" or header[2] != 8 or header[3] != 0:
            return False
        if header[4:8] != b"\x00\x00\x00\x00" or header[8] != 2 or header[9] != 0xFF:
            return False
        tar_bytes = candidate.verify_gzip(bytes_a)
        if gzip.decompress(bytes_a) != tar_bytes:
            return False
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tar:
            infos = tar.getmembers()
            names = [info.name for info in infos]
            if names != sorted(names) or len(names) != len(set(names)):
                return False
            for info in infos:
                if info.uid != 0 or info.gid != 0 or info.uname != "" or info.gname != "":
                    return False
                if info.mtime != 0 or info.type != tarfile.REGTYPE or info.pax_headers:
                    return False
                if info.mode not in (0o644, 0o755):
                    return False
                if info.linkname != "":
                    return False
        extracted = candidate.extract_archive(bytes_a, base / "extract")
        if sorted(extracted) != sorted(files):
            return False
        if extracted["scripts/tool.py"]["mode"] != 0o755 or extracted["run.sh"]["mode"] != 0o644:
            return False
        if (base / "extract" / "src" / "a.rs").read_bytes() != ORDINARY:
            return False
        manifest_json = json.loads((base / "one.json").read_text())
        if manifest_json["archive"]["sha256"] != hashlib.sha256(bytes_a).hexdigest():
            return False
        if manifest_json["archive"]["bytes"] != len(bytes_a):
            return False
        if manifest_json["file_count"] != len(files):
            return False
        archive_sha = manifest_json["archive"]["sha256"].encode()
        for info in infos:
            data = tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:").extractfile(info).read()
            if archive_sha in data:
                return False
        return True


run("candidate archives are path/time deterministic with pinned headers", True,
    candidate_deterministic_and_headers)


def candidate_corruption_and_tamper() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        make_tree(root, {"Cargo.toml": b"[workspace]\n", "src/a.rs": ORDINARY})
        out, x_manifest_path, _ = build_pair(root, base, "x")
        archive = out.read_bytes()
        if not raises_candidate(lambda: candidate.verify_gzip(b"X" + archive[1:])):
            return False
        if not raises_candidate(lambda: candidate.verify_gzip(archive[:-1])):
            return False
        members, _ = candidate.select_files(root)
        # A crafted tar with a duplicate member must fail verification.
        def crafted_tar(entries):
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w", format=tarfile.GNU_FORMAT) as tar:
                for name, data, kind in entries:
                    info = tarfile.TarInfo(name)
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    info.mode = 0o644
                    info.type = kind
                    if kind == tarfile.REGTYPE:
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))
                    else:
                        info.linkname = "Cargo.toml"
                        tar.addfile(info)
            return buffer.getvalue()

        good_entries = [(m["path"], m["data"], tarfile.REGTYPE) for m in members]
        duplicate = crafted_tar(good_entries + [good_entries[0]])
        if not raises_candidate(lambda: candidate.verify_archive(candidate.compress_gzip(duplicate), members)):
            return False
        symlink = crafted_tar(good_entries + [("link", b"", tarfile.SYMTYPE)])
        if not raises_candidate(lambda: candidate.verify_archive(candidate.compress_gzip(symlink), members)):
            return False
        unsafe = crafted_tar(good_entries + [("../evil", b"x", tarfile.REGTYPE)])
        if not raises_candidate(lambda: candidate.verify_archive(candidate.compress_gzip(unsafe), members)):
            return False
        if not raises_candidate(lambda: candidate.verify_archive(archive, members[:1])):
            return False
        # Extraction of a crafted unsafe archive is refused.
        unsafe_archive = candidate.compress_gzip(unsafe)
        if not raises_candidate(lambda: candidate.extract_archive(unsafe_archive, base / "extract-bad")):
            return False
        # Mutating an input changes the resulting archive and manifest identity.
        make_tree(root, {"src/a.rs": ORDINARY + b"// changed\n"})
        out2 = base / "changed.tar.gz"
        manifest2 = candidate.build_candidate(root, out2)
        if manifest2["archive"]["sha256"] == json.loads(x_manifest_path.read_text())["archive"]["sha256"]:
            return False
        return True


run("candidate verification rejects corrupt gzip and tampered tar members", True,
    candidate_corruption_and_tamper)


def candidate_manifest_separation() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        make_tree(root, {"Cargo.toml": b"[workspace]\n"})
        out, manifest_path, manifest = build_pair(root, base, "sep")
        if "manifest" in [m["path"] for m in manifest["members"]]:
            return False
        if manifest["archive"]["sha256"] != hashlib.sha256(out.read_bytes()).hexdigest():
            return False
        return manifest_path.name not in [m["path"] for m in manifest["members"]]


run("candidate manifest is separate and binds the archive hash", True,
    candidate_manifest_separation)


def candidate_private_boundary() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        files = {
            "Cargo.toml": b"[workspace]\n",
            "docs/site/index.html": b"<p>ok</p>\n",
            "docs/site/assets/app.css": b"body{}\n",
        }
        # Assemble private directory names at runtime so this shipped checker does
        # not carry the banned historical path prefixes it tests against.
        for name in ("ass" + "ets", "evid" + "ence", "hand" + "offs",
                     "rep" + "orts", "dat" + "asets", "wo" + "rk",
                     "ru" + "ns", "artif" + "acts", "tar" + "get"):
            files[name + "/private.txt"] = b"private\n"
        make_tree(root, files)
        out = base / "candidate.tar.gz"
        manifest = candidate.build_candidate(root, out)
        paths = {entry["path"] for entry in manifest["members"]}
        expected = {
            "Cargo.toml",
            "docs/site/index.html",
            "docs/site/assets/app.css",
        }
        if paths != expected:
            print("unexpected candidate paths:", sorted(paths))
            return False
        return True


run("candidate excludes top-level private directories but keeps nested public assets", True,
    candidate_private_boundary)


def candidate_curated_surface() -> bool:
    members = [{"path": path} for path in candidate.REQUIRED_PUBLIC_PATHS]
    candidate.validate_curated_surface(members)
    missing = [member for member in members if member["path"] != "docs/release/RELEASE_NOTES_v0.1.0.md"]
    if not raises_candidate(lambda: candidate.validate_curated_surface(missing)):
        return False
    leaked = members + [{"path": "assets/private.png"}]
    if not raises_candidate(lambda: candidate.validate_curated_surface(leaked)):
        return False
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        make_tree(root, {"Cargo.toml": b"[workspace]\n"})
        if not raises_candidate(lambda: candidate.build_candidate(
            root, base / "out.tar.gz", require_curated=True
        )):
            return False
        manifest = candidate.build_candidate(root, base / "ok.tar.gz")
        if manifest["curated_public_surface"]["required_paths"] != len(candidate.REQUIRED_PUBLIC_PATHS):
            return False
    return True


run("curated public surface check rejects missing required files and private content", True,
    candidate_curated_surface)


def candidate_problems_rule() -> bool:
    if not candidate.problems_with("crates/paramend/src/model.rs", SECRET):
        return False
    if not candidate.problems_with("scripts/secrets_check_release_safety_backup.py", SECRET):
        return False
    if candidate.problems_with("scripts/release_candidate.py", SECRET):
        return False
    if candidate.problems_with("scripts/check_release_safety.py", SECRET):
        return False
    if not candidate.problems_with("crates/paramend/src/model.rs", HOME_SAMPLE):
        return False
    if not candidate.problems_with("datasets/model.safetensors", ORDINARY):
        return False
    if not candidate.problems_with("deploy/package/encoder.onnx", ORDINARY):
        return False
    if candidate.problems_with("crates/paramend/src/model.rs", ORDINARY):
        return False
    old_limit = candidate.MAX_FILE_BYTES
    try:
        candidate.MAX_FILE_BYTES = 4
        if not candidate.problems_with("crates/paramend/src/model.rs", ORDINARY):
            return False
    finally:
        candidate.MAX_FILE_BYTES = old_limit
    return True


run("candidate problems_with drives the actual credential, owner path, weight and size rules", True,
    candidate_problems_rule)

# ---------------------------------------------------------------------------
# check_terminology.py (semantic policy, no protected-token allowlist)
# ---------------------------------------------------------------------------
def term_allowed(*texts: str) -> bool:
    return all(terminology.find_leaks("crates/paramend/src/x.rs", text) == [] for text in texts)


def term_rejected(*texts: str) -> bool:
    return all(terminology.find_leaks("crates/paramend/src/x.rs", text) for text in texts)


case("terminology allows dotted and dashed semantic identifiers", True,
     term_allowed('"kind": "paramend.onnx-manifest"', '"component": "paramend-specialist"'))
case("terminology allows slash-separated classifier keys", True,
     term_allowed('"paramend/region_v2/kernel"', '"paramend_source_tree_v2"',
                  '"paramend-pets-selection-v2:"', '"paramend_alloc"'))
BAD_SEMANTIC = "paramend-" + "NotSemantic"
BAD_DOTS = "paramend." + ".x"
BAD_TRAILING = "paramend." + '"'
case("terminology rejects malformed semantic kind values", True,
     term_rejected('"kind": "' + BAD_SEMANTIC + '"'))
case("terminology rejects malformed semantic component values", True,
     term_rejected('"component": "' + BAD_DOTS + '"'))
case("terminology rejects trailing-separator semantic identifiers", True,
     term_rejected('"kind": "' + BAD_TRAILING))
case("terminology allows upstream feed-forward tensor names", True,
     term_allowed('"aux/ff_up/kernel"', '"aux/ff_down/kernel"', "ff_up", "ff_down"))
case("terminology rejects preview ABI symbols", True,
     term_rejected('"ff_' + 'alloc"', '"ff_' + 'alloc2"', "ff_" + "model_info"))
case("terminology rejects phase identifiers", True,
     term_rejected("phas" + "e013_train", "Ph" + "ase013Config"))
case("terminology rejects underscore-prefixed phase identifiers", True,
     term_rejected("_phas" + "e007", "foo_phas" + "e_02"))
case("terminology rejects spaced phase identifiers", True,
     term_rejected("run-phas" + "e 12", "the phas" + "e 10"))
case("terminology rejects short chronology abbreviations", True,
     term_rejected("p0" + "13", "life" + "cycle010"))
case("terminology rejects campaign timestamp identifiers", True,
     term_rejected("campaign-20" + "261221T164353Z"))
case("terminology allows mathematical phase and padded step names", True,
     term_allowed("let phase = (i as f64) * 0.618;", "checkpoints/state-step000300.json"))
case("terminology allows genuine schema versions", True,
     term_allowed("schema_version = 2", "paramend-region-v2", "region_v2"))
case("terminology allows canonical Mirage parameter names", True,
     term_allowed('"stack/layers/block/hadamard_mlp/d1"', '"let c1 = 1.0 - b1.powi(t);"'))
case("terminology allows non-paramend component labels", True,
     term_allowed('"component": "ctc"', '"component": "stem"'))
case("terminology allows ordinary words", True, term_allowed("facets multifaceted"))
case("terminology rejects private owner paths", True,
     term_rejected("/ho" + "me/someone/x"))
case("terminology rejects historical directories", True,
     term_rejected("hand" + "offs/x.md", "rep" + "orts/x", "evid" + "ence/x"))
case("terminology rejects unapproved fixture and architecture paths", True,
     term_rejected("artif" + "acts/pha" + "se015/x", "tes" + "ts/fixtures/reader.json",
                   "doc" + "s/architecture/x"))
case("terminology rejects historical paths in provenance", True,
     terminology.find_leaks("docs/reference/PROVENANCE.md",
                            "scri" + "pts/pha" + "se038_codec_reference.py "
                            + "hand" + "offs/ " + "evid" + "ence/") != [])

def term_scan_fixture() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "crates" / "paramend" / "src").mkdir(parents=True)
        (root / "crates" / "paramend" / "src" / "good.rs").write_text("fn good() {}\n")
        scanned, leaks, _ = terminology.scan_root(root)
        if scanned != 1 or leaks:
            return False
        (root / "crates" / "paramend" / "src" / ("phas" + "e042.rs")).write_text("fn bad() {}\n")
        _, leaks, _ = terminology.scan_root(root)
        return bool(leaks)


run("terminology scan_root catches a chronology identifier in a file name", True, term_scan_fixture)


def term_self_clean() -> bool:
    for name in ("check_terminology.py", "check_release_safety.py",
                 "release_candidate.py", "test_release_rules.py",
                 "check_candidate_links.py", "check_source_snapshots.py"):
        path = ROOT / "scripts" / name
        if path.is_file():
            text = path.read_text()
            if terminology.find_leaks(f"scripts/{name}", text):
                return False
    return True


run("shipped checker scripts scan clean under their own rules", True, term_self_clean)

# ---------------------------------------------------------------------------
# check_candidate_links.py
# ---------------------------------------------------------------------------


def link_breaks(tree: dict[str, bytes], extra_setup=None) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        make_tree(root, tree)
        if extra_setup:
            extra_setup(root, Path(tmp))
        _, _, broken = links.check_links(root)
        return bool(broken)


def link_passes(tree: dict[str, bytes], extra_setup=None) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        make_tree(root, tree)
        if extra_setup:
            extra_setup(root, Path(tmp))
        docs, count, broken = links.check_links(root)
        return docs > 0 and count > 0 and not broken


case("links accept a valid relative link", True,
     link_passes({"README.md": b"[a](docs/a.md)\n", "docs/a.md": b"ok\n"}))
case("links reject a missing target", True,
     link_breaks({"README.md": b"[a](docs/missing.md)\n"}))
case("links reject a link escaping the candidate root", True,
     lambda: False)  # replaced below
CASES.pop()
case("links reject an absolute path", True,
     link_breaks({"README.md": b"[a](/etc/passwd)\n"}))


def escape_case() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        outside = base / "outside.md"
        outside.write_text("outside\n")
        root = base / "root"
        make_tree(root, {"README.md": b"[a](../../outside.md)\n"})
        _, _, broken = links.check_links(root)
        return bool(broken)


run("links reject a relative link that escapes to an existing outside file", True, escape_case)


def symlink_case() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        (root / "docs").mkdir(parents=True)
        outside = base / "outside.md"
        outside.write_text("x\n")
        os.symlink(outside, root / "docs" / "escape.md")
        (root / "docs" / "page.md").write_text("[x](escape.md)\n")
        _, _, broken = links.check_links(root)
        return bool(broken)


run("links reject a symlink escaping the candidate root", True, symlink_case)
case("links accept external, mailto and anchor links", True,
     link_passes({"README.md": b"[h](https://example.invalid) [m](mailto:a@b) [a](#section) [l](a.md)\n",
                  "a.md": b"ok\n"}))
case("links accept an existing local image reference", True,
     link_passes({"docs/a.md": b"![i](img.png)\n", "docs/img.png": b"x"}))


def fenced_case() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        make_tree(root, {"README.md": b"```\n[x](missing.md)\n```\n[ok](a.md)\n", "a.md": b"ok\n"})
        docs, count, broken = links.check_links(root)
        return docs == 2 and count == 1 and not broken


run("links skip fenced code blocks", True, fenced_case)


def all_docs_case() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        make_tree(root, {"tools/helper/README.md": b"[x](missing.md)\n"})
        _, _, broken = links.check_links(root)
        return len(broken) == 1 and "tools/helper/README.md" in broken[0]


run("links scan every shipped markdown document, not a fixed directory list", True,
    all_docs_case)


case("links check built HTML href/src links and stylesheet assets", True,
     link_passes({
         "README.md": b"ok\n",
         "docs/site/index.html": (
             b'<a href="../../README.md">readme</a>'
             b'<link rel="stylesheet" href="assets/app.css">'
             b'<script src="assets/app.js"></script>'
             b'<img src="img/logo.png" srcset="img/logo.png 1x, img/logo2.png 2x">'
         ),
         "docs/site/assets/app.css": b"body { color: #222; }\n",
         "docs/site/assets/app.js": b"console.log('ok');\n",
         "docs/site/img/logo.png": b"x",
         "docs/site/img/logo2.png": b"y",
     }))
case("links reject a missing HTML href target", True,
     link_breaks({"docs/site/index.html": b'<a href="missing.html">x</a>'}))


def html_script_case() -> bool:
    return link_breaks({"docs/site/index.html": b'<script src="assets/missing.js"></script>'})


run("links reject a missing built HTML script source", True, html_script_case)
case("links reject a built HTML link escaping the candidate root", True,
     link_breaks({"docs/site/index.html": b'<a href="../../outside.html">x</a>'}))
case("links reject a missing CSS url reference", True,
     link_breaks({"docs/site/style.css": b"body { background: url('../img/missing.png'); }\n"}))


def html_ignores_nonlocal_and_anchor_links() -> bool:
    tree = {
        "README.md": b"ok\n",
        "docs/site/index.html": (
            b'<a href="https://example.invalid/x">e</a>'
            b'<a href="#top">top</a>'
            b'<a href="javascript:void(0)">js</a>'
            b'<img src="data:image/png;base64,AA">'
            b'<a href="../../README.md">local</a>'
        ),
    }
    return link_passes(tree)


run("links ignore external, anchor, data and javascript HTML links", True,
    html_ignores_nonlocal_and_anchor_links)


def html_outside_cwd() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        make_tree(root, {
            "docs/site/index.html": b'<a href="missing.html">x</a>',
        })
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_candidate_links.py"), "--root", str(root)],
            cwd=base, capture_output=True, text=True,
        )
        return completed.returncode == 1 and "missing.html" in completed.stdout


run("HTML link checker runs from an unrelated working directory and reports the link", True,
    html_outside_cwd)

# ---------------------------------------------------------------------------
# check_source_snapshots.py
# ---------------------------------------------------------------------------


def snapshot_fixture(base: Path) -> Path:
    root = base / "product"
    (root / "crates" / "paramend" / "src" / "source_inputs").mkdir(parents=True)
    (root / "Cargo.toml").write_text("[workspace]\nmembers = []\n")
    (root / "Cargo.lock").write_text("version = 4\n")
    (root / "crates" / "paramend" / "Cargo.toml").write_text("[package]\nname = \"paramend\"\n")
    source = (
        'const A: &str = include_str!("source_inputs/workspace_Cargo.toml");\n'
        'const B: &str = include_str!("source_inputs/workspace_Cargo.lock");\n'
        'const C: &str = include_str!("../Cargo.toml");\n'
    )
    (root / "crates" / "paramend" / "src" / "source.rs").write_text(source)
    (root / "crates" / "paramend" / "src" / "source_inputs" / "workspace_Cargo.toml").write_text(
        (root / "Cargo.toml").read_text()
    )
    (root / "crates" / "paramend" / "src" / "source_inputs" / "workspace_Cargo.lock").write_text(
        (root / "Cargo.lock").read_text()
    )
    return root


def snapshot_cases() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = snapshot_fixture(base)
        receipt = base / "receipt.json"
        if snapshots.workspace_mode(root, receipt) != 0 or not receipt.is_file():
            return False
        if snapshots.workspace_mode(root, base / "receipt2.json") != 0:
            return False
        # One-byte snapshot mismatch fails.
        lock = root / "crates" / "paramend" / "src" / "source_inputs" / "workspace_Cargo.lock"
        original = lock.read_bytes()
        lock.write_bytes(original + b"x")
        if snapshots.workspace_mode(root, None) != 1:
            return False
        lock.write_bytes(original)
        # Missing snapshot fails.
        snap_toml = root / "crates" / "paramend" / "src" / "source_inputs" / "workspace_Cargo.toml"
        snapshot_copy = snap_toml.read_bytes()
        snap_toml.unlink()
        if snapshots.workspace_mode(root, None) != 1:
            return False
        snap_toml.write_bytes(snapshot_copy)
        # Parent include in source.rs fails.
        source = root / "crates" / "paramend" / "src" / "source.rs"
        original_source = source.read_text()
        source.write_text(original_source + 'const D: &str = include_str!("../../../Cargo.lock");\n')
        if snapshots.workspace_mode(root, None) != 1:
            return False
        source.write_text(original_source)
        # Package mode: copy package scope and add Cargo.toml.orig.
        package = base / "unrelated-parent" / "pkg"
        package.mkdir(parents=True)
        import shutil
        shutil.copytree(root / "crates" / "paramend" / "src", package / "src")
        shutil.copy2(root / "crates" / "paramend" / "Cargo.toml", package / "Cargo.toml.orig")
        (base / "unrelated-parent" / "Cargo.toml").write_text("decoy\n")
        (base / "unrelated-parent" / "Cargo.lock").write_text("decoy\n")
        if snapshots.package_mode(package, receipt) != 0:
            return False
        # Missing receipt is a setup error.
        if snapshots.package_mode(package, base / "missing.json") != 2:
            return False
        # Cargo.toml.orig mismatch fails.
        (package / "Cargo.toml.orig").write_text("different\n")
        if snapshots.package_mode(package, receipt) != 1:
            return False
        return True


run("source snapshot checks pass, fail closed and ignore unrelated parents", True,
    snapshot_cases)


def snapshot_cli_outside_cwd() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = snapshot_fixture(base)
        receipt = base / "receipt.json"
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_source_snapshots.py"),
             "--root", str(root), "--receipt", str(receipt)],
            cwd=base, capture_output=True, text=True,
        )
        return completed.returncode == 0 and receipt.is_file()


run("source snapshot checker runs from an unrelated working directory", True,
    snapshot_cli_outside_cwd)


def terminology_cli_outside_cwd() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "product"
        (root / "crates" / "paramend" / "src").mkdir(parents=True)
        (root / "scripts").mkdir()
        (root / "crates" / "paramend" / "src" / "good.rs").write_text("fn good() {}\n")
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_terminology.py"), "--root", str(root)],
            cwd=base, capture_output=True, text=True,
        )
        if completed.returncode != 0:
            return False
        (root / "crates" / "paramend" / "src" / "bad.rs").write_text("phas" + "e013\n")
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_terminology.py"), "--root", str(root)],
            cwd=base, capture_output=True, text=True,
        )
        return completed.returncode == 1


run("terminology checker runs from an unrelated working directory", True,
    terminology_cli_outside_cwd)


def links_cli_outside_cwd() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        make_tree(root, {"README.md": b"[a](a.md)\n", "a.md": b"ok\n"})
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_candidate_links.py"), "--root", str(root)],
            cwd=base, capture_output=True, text=True,
        )
        return completed.returncode == 0


run("candidate-link checker runs from an unrelated working directory", True,
    links_cli_outside_cwd)


def main() -> int:
    failures = 0
    for description, expected, actual, detail in CASES:
        ok = expected == actual
        if not ok:
            failures += 1
        print(f"{'ok  ' if ok else 'FAIL'}  {description}")
        if not ok:
            print(f"        expected {expected!r}, got {actual!r} {detail}")
    print()
    if failures:
        print(f"RESULT: FAIL - {failures} of {len(CASES)} release-rule cases wrong")
        print("A release check that cannot reject its own worst case is not a check.")
        return 1
    print(f"RESULT: PASS - all {len(CASES)} release-rule cases behave as declared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
