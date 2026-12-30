# Reproducing the Paramend v0.1.0 artifacts

The alpha distributes source only. The package and Linux bundle instructions
describe engineering checks. Use fresh output directories for each run.

## 1. Environment

- Linux x86-64 CPU, Rust toolchain 1.97.1 pinned by `rust-toolchain.toml`.
- Python 3 for the release/verification scripts.
- Python packages for ONNX checks and the external example: NumPy, ONNX,
  ONNX Runtime, Safetensors, Pillow; PyTorch is additionally required by the
  external Python training example. The example's declared versions are in
  `tools/pybind/examples/external_training/requirements.txt` and
  `tools/onnx-export/requirements-ocr.txt`.
- Model weights, compact archives, datasets and images are external assets. They
  are never bundled. Acquire them with `scripts/fetch_mirage.py` and
  `scripts/prepare_pets.py` using the pinned hashes in the product README and
  guides.

## 2. Deterministic source archive

From the reviewed product root:

```bash
python3 scripts/release_candidate.py \
  --root . --output /path/to/a/paramend-v0.1.0-src.tar.gz \
  --manifest /path/to/a/paramend-v0.1.0-src.manifest.json

python3 scripts/release_candidate.py \
  --root . --output /path/to/b/paramend-v0.1.0-src.tar.gz \
  --manifest /path/to/b/paramend-v0.1.0-src.manifest.json

cmp /path/to/a/paramend-v0.1.0-src.tar.gz /path/to/b/paramend-v0.1.0-src.tar.gz
sha256sum /path/to/a/paramend-v0.1.0-src.tar.gz
```

The recipe excludes VCS metadata, build outputs, Python caches and top-level
private data/evidence directories. It sorts member paths by UTF-8 bytes, pins
uid/gid 0, empty owner names, mtime 0, modes 0644/0755, GNU tar format without
PAX headers, and a gzip container with mtime 0, empty filename, XFL 2 and OS 255.
The manifest is written outside the archive and records the archive hash and every
member's path/mode/size/hash. The archive's own digest is never embedded inside
the archive.

Extract and verify the shipped bytes:

```bash
mkdir /path/to/extracted
tar -xzf /path/to/a/paramend-v0.1.0-src.tar.gz -C /path/to/extracted
python3 /path/to/extracted/scripts/check_terminology.py --root /path/to/extracted
python3 /path/to/extracted/scripts/check_candidate_links.py --root /path/to/extracted
python3 /path/to/extracted/scripts/check_release_safety.py --root /path/to/extracted
python3 /path/to/extracted/scripts/check_source_snapshots.py --root /path/to/extracted
python3 /path/to/extracted/scripts/test_release_rules.py
```

Run builds and tests from the extracted tree, not only from a Git working tree.
The ordinary asset-free product checks are declared in
`.github/workflows/v0.1-gates.yml`.

## 3. Rust package and isolated downstream consumer

Produce and inspect the actual package:

```bash
cargo package --locked --offline -p paramend
sha256sum target/package/paramend-0.1.0.crate
tar -tzf target/package/paramend-0.1.0.crate | sort
```

The `.crate` must contain the crate source, package-local `Cargo.toml.orig`,
normalized `Cargo.toml`, README, LICENSE, third-party notices and licence texts,
and must not contain `tests/`, `docs/`, path dependencies, weights or local
absolute paths. Package-local source snapshots are checked against
`Cargo.toml.orig` with `scripts/check_source_snapshots.py --package-root ...`.

For a genuinely isolated downstream consumer, resolve the **actual packaged
artifact** through an isolated local registry (a local-registry source whose
`paramend-0.1.0.crate` is byte-identical to the freshly built crate and whose
index checksum matches it). The consumer manifests must not contain a path
dependency, patch or replace. Test the default features and every advertised
library configuration:

- `default` (run the public common API and study API checks);
- `--no-default-features`;
- `--features cpu`;
- `--features study`;
- `--features gpu-wgpu` (compile/API only; no GPU execution claim);
- `--all-features`.

Record the exact resolution route, crate hash, locked consumer results and the
negative controls: a missing crate and a byte-corrupted crate must be refused
before building. If the declared offline cache cannot resolve a fresh lockfile
because of authentic yanked upstream entries, record that limitation and use
byte-bound locked consumer files; do not unyank or silently change dependencies.

## 4. Prebuilt Linux x86-64 tool bundle

Build from the extracted candidate with the pinned toolchain:

```bash
cargo build --locked --offline --release --bin paramend
cargo build --locked --offline --release --manifest-path tools/onnx-export/Cargo.toml --bins
```

The bundle puts the two executables under `bin/` (`paramend`, `onnx-export`),
owned helper scripts and Python helpers, contracts, example configs, guides,
agent docs, release docs, notices and licence texts, plus generated checksum and
provenance records (compiler/linker/toolchain, target, features, dependency state
and source revision or tree hash). Binary byte-reproducibility is unmeasured; do
not claim it.

Extract the bundle to a path outside the source checkout and build directories
and verify startup and discovery:

```bash
env -i /path/to/extracted/bin/paramend --version
env -i /path/to/extracted/bin/paramend -V
env -i /path/to/extracted/bin/onnx-export --version
env -i /path/to/extracted/bin/onnx-export -V
(cd /path/to/extracted && sha256sum -c SHA256SUMS)
```

Run source safety checks on the source tree. In the bundle, verify the exact
file inventory first. Apply the source checks to all non-executable members.
Exclude only `bin/paramend` and `bin/onnx-export` from the text scan. Check
both ELF files separately for hashes, dependencies, staging paths, credentials,
startup and command discovery. Do not raise the source size limit.

Discovery controls must show that `paramend export` does not fall back to a decoy
`tools/onnx-export/target/release/onnx-export` in the current working directory,
refuses an invalid explicit override without fallback, and dispatches only to an
explicit `--export-binary` path or `PARAMEND_EXPORT_BIN`. Runtime prerequisites
are Linux x86-64 glibc userland (record the measured GLIBC symbol floor) and the
documented Python packages only for the Python helpers; core Rust inference does
not need Python.

## 5. Documentation outputs

Open `docs/site/index.html` directly from the extracted source or bundle (no web
server, external runtime dependency or network required). The site is readable
without animation, supports keyboard and reduced-motion paths, and links to
consumer and contributor agent entry points under `docs/agents/`. Run
`scripts/check_candidate_links.py` and `scripts/check_terminology.py` on the
actual extracted artifact; working-tree links do not certify generated HTML.
Record the generated docs manifest and hashes in the candidate receipt.

## 6. Full workflow, clean Linux and other hosts

The complete bounded workflow (Rust adaptation lifecycle, external Python
training, native/ONNX/compact deployment, optional F16/WASM notes) is in
[DEVELOPER_JOURNEY.md](../guides/DEVELOPER_JOURNEY.md). A clean Linux reproduction
starts from the extracted candidate and explicitly acquired hashed assets with no
mount, symlink or environment dependency into a private checkout. Use new output
directories, repeat actual optimisation rather than replaying supplied trained
weights, and record host/tool versions, commands, exits and artifact hashes.

C3 commit `4ef4aa3d` passed both the Fedora and container workflows.
At `151f9eb`, native source builds passed 12 CPU workflows per host on Fedora
Linux 44, Pop!_OS 22.04 LTS and NixOS 23.11 (x86-64), and macOS 26.5.1
(Apple M5, arm64). Each run included 174 checks and 27 negative controls.
These results cover that source revision with an offline dependency mirror
and external assets. They do not certify later revisions or prebuilt binaries.
The old Linux executable failed on Pop!_OS (glibc) and NixOS (loader).
Build locally from source. Check the receipt for your exact revision. See

[TESTED_ON.md](TESTED_ON.md) for the claim table and
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) for limits.
