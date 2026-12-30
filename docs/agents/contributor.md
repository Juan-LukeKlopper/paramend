# Paramend for agent contributors

Practical entry point for an AI coding agent changing Paramend. Keep the supported
story truthful: document a capability as supported only when an observed check covers
the named configuration and inputs. Interfaces, flags and paths here match this
checkout; the linked product docs define the contracts.

## Read this first

- [Documentation site index](../site/index.html)
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — toolchain, boundaries, data contracts, commit style
- [README](../../README.md) — scope, layout and documentation map
- [Known limitations](../reference/LIMITATIONS.md)
- [Dependencies and portability review](../reference/DEPENDENCIES.md)
- [Provenance and publication boundary](../reference/PROVENANCE.md)
- [Consumer agent guide](consumer.md) — if you only need to use Paramend

## Repository layout

| Path | Contents |
|---|---|
| `crates/paramend/src` | Library modules and `main.rs` for the `paramend` CLI |
| `crates/paramend/examples` | Research drivers and diagnostics; explicit input paths, no bundled private data |
| `crates/paramend/tests` | Integration tests, including fixture-mode and external-API tests |
| `crates/paramend/src/test_fixture_pins.json` | Reviewed external fixture identities (metadata only) |
| `tools/onnx-export` | Separate workspace for `onnx-export` and Python verification/evaluation helpers |
| `tools/pybind` | Separate workspace for the PyO3 inspection module `paramend_py` |
| `tools/external-consumer`, `examples/consumer` | Separate downstream consumer workspaces |
| `tools/dev-preview/wasm` | Separate compact browser/WASM C-ABI bridge crate |
| `scripts/` | Explicit acquisition/preparation/export helpers, release checks, verification stack |
| `scripts/verify/` | `asset_preflight.py`, `strict_runner.py`, `negative_controls.py`, `expected_checks.json`, producer helpers |
| `contracts/`, `configs/`, `examples/` | Adaptation/specialist contracts and portable configuration templates |
| `.github/workflows/` | Declared CI gate commands (`v0.1-gates.yml`, `portability.yml`) |
| `docs/` | Guides, reference pages, architecture/module contracts; site entry at `docs/site/index.html` |

The root workspace has one member (`crates/paramend`). Tools and consumers are
separate workspaces with their own lockfiles; build or check them with
`--manifest-path` or from their directories. The default feature set is
`cpu` + `study`; `study` adds `rusqlite`/bundled SQLite and a C-toolchain
requirement. Workspace lints forbid `unsafe_code` and deny `unwrap_used`,
`expect_used`, `dbg_macro`, `todo` and `unimplemented`. Public library items require
Rustdoc; `RUSTDOCFLAGS="-D warnings"` is a gate.

## Source-of-truth order

1. **Current source, manifests and tests** in `crates/paramend` and the tool
   workspaces are authoritative for implemented interfaces, flags and behavior.
2. **Frozen contracts** in source (`supervision/engine.rs`, checkpoint/state/resume
   and compact modules), `contracts/`, [Mirage module contract](../MIRAGE_MODULE_CONTRACT.md)
   and [Unified training](../unified-training.md) define persisted identifiers,
   schemas and lifecycle invariants.
3. **`docs/reference/` and `docs/guides/`** document observed behavior and examples.
   `DEPENDENCIES.md` records a point in time; re-run its commands before release.
4. **`README.md` / `CONTRIBUTING.md`** route readers. `docs/site/index.html` is the
   generated presentation entry, not an authority over source.
5. If code and prose disagree, verify against source and executed checks, then fix
   the prose. Do not invent commands: every documented flag must exist in the CLI,
   script parser or source. Do not claim an unexecuted host, precision or runtime.

## Build, test and lint commands

Run from the product root with the pinned Rust 1.97.1 toolchain. `.cargo/config.toml`
sets `RUST_TEST_THREADS=1` because Burn's autodiff client uses a process-global
locator; keep ordinary tests serial.

```bash
# Builds
cargo build --locked --offline --release --bin paramend
cargo build --release --manifest-path tools/onnx-export/Cargo.toml
cargo build --release --no-default-features --example deployment_eval

# Formatting, lint and docs
cargo fmt --all -- --check
cargo clippy --locked --offline --release --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --offline --no-deps --lib

# Serial tests
cargo test --locked --offline --lib -- --test-threads=1
cargo test --locked --offline --tests -- --test-threads=1
cargo test --locked --offline --doc -- --test-threads=1

# CI also runs binary/example tests:
cargo test --locked --offline --bins -- --test-threads=1
cargo test --locked --offline --examples -- --test-threads=1

# Model-layer build without SQLite or a C toolchain
cargo check --locked --offline --no-default-features --lib
cargo check --locked --offline --no-default-features --features cpu --lib
```

Advertised feature combinations are compile-checked in CI: default,
`--no-default-features`, `--features cpu`, `--features study`, `--features gpu-wgpu`
and `--all-features`. `gpu-wgpu` is compile-only; no GPU execution is claimed.
Separate tool workspaces also have locked/offline metadata checks in
`.github/workflows/v0.1-gates.yml`.

Asset-free Python checks:

```bash
python3 tools/onnx-export/test_evaluate.py
python3 tools/pybind/examples/external_training/test_neck_model.py
python3 tools/dev-preview/test_compare.py
python3 scripts/test_prepare_pets.py
python3 scripts/test_release_rules.py
```

The external-consumer acceptance script is `cd tools/external-consumer && ./run.sh --check`
for graph/build assertions; a full `./run.sh` needs the canonical checkpoint (set
`PARAMEND_CHECKPOINT` or place it at the default path described in its source). See
[tools/external-consumer/README.md](../../tools/external-consumer/README.md).

## Frozen contracts

Treat these as coordinated contracts rather than refactors:

- **Supervision engine** (`crates/paramend/src/supervision/engine.rs`): task
  objectives, ownership checks, sampling, loss weights, comparison admission and
  recovery identities. See [Unified training](../unified-training.md) and
  [adaptation contract](../../contracts/mirage-adaptation.md).
- **Checkpoint and state formats** (`training_state.rs`, `resume.rs`, `checkpoint.rs`,
  training outputs): weights-only and resumable state are separate artifacts; state
  binds config, dataset, source, scope, weights hash and absolute weights path.
- **Parameter identity**: tensor/parameter names, shapes, ordering, digest domain
  strings and ownership maps (`encoder.rs`, `neck.rs`, `reader.rs`, `compact/*.json`,
  `specialist.rs`). Do not rename persisted identifiers or add silent aliases.
- **Compact archive and specialist contracts** (`compact.rs`, `compact/*.rs`,
  `contracts/`): original-format record ownership, changed-record receipts, origin
  archive binding and tombstones. Adapted archives require the origin archive and
  receipt; unrelated bytes are verified.
- **Persisted serialization**: dataset/config/state/export/specialist/ONNX JSON kinds
  and schemas, and the compact WASM ABI symbols. A schema change needs a versioned
  successor, paired writer/reader tests and explicit rejection of unsupported
  versions.
- **Source fingerprints** (`source.rs`, `build.rs`, `crates/paramend/src/source_inputs/`):
  the legacy and completeness lists are frozen persisted identities; do not extend
  them. Keep `source_inputs/workspace_Cargo.toml` and
  `source_inputs/workspace_Cargo.lock` byte-equal to root `Cargo.toml`/`Cargo.lock`
  (checked by `scripts/check_source_snapshots.py`). Package-local snapshots exist so
  an unpacked `.crate` fingerprints itself without reading parent paths.
- **Licensing and attribution**: keep upstream names, notices and licence obligations
  intact (`LICENSE`, `LICENSES/`, `THIRD_PARTY_NOTICES.md`, `PROVENANCE.md`). Do not
  relabel derived code or change terms without explicit authority.

## Fixture, test and strict-verification policy

External model weights, compact archives, datasets, images and standalone numerical
fixtures are not shipped in this tree. Small mathematical inputs defined in source
stay ordinary unit tests; do not disguise copies of external fixtures as unit tests.

Three modes are parsed by `test_support.rs` and `scripts/verify/verify_common.py`:

| Mode | Behavior |
|---|---|
| `asset-free` | Compiles and runs without external assets; refuses external fixture environment variables |
| `asset-dependent` | Uses explicitly supplied, hash-verified assets; missing assets are reported as `SKIPPED` by name |
| `strict` | Fails on missing/mismatched assets, missing/duplicate/unexecuted required checks, or skipped/ignored ordinary tests; writes and validates completion receipts |

Controls: `PARAMEND_TEST_MODE` selects a mode, and `PARAMEND_REQUIRE_PRETRAINED=1`
turns a missing asset into a failure (`=0` does not). Reviewed fixture pins live in
`crates/paramend/src/test_fixture_pins.json`; a fixture is read only after exact
size and SHA-256 checks. Producers are explicit scripts in `scripts/` and
`scripts/verify/`; the implementation under test must not generate its own expected
outputs. Never weaken a tolerance to make a check pass; record failed and unexecuted
checks separately. Missing annotations are unknown, not negatives. Keep the `test`
split sealed for selection/evaluation.

Verification helpers:

```bash
# Asset-free precondition report (test_execution_proven: false; not execution evidence)
python3 scripts/verify/asset_preflight.py \
  --mode asset-free --profile asset-free-ordinary --product-root . \
  --json-out /path/outside/product/preflight.json

# Synthetic negative controls (always run); optional live controls take explicit assets
python3 scripts/verify/negative_controls.py \
  --work-dir /path/outside/product/fresh-controls \
  --json-out /path/outside/product/negative-controls.json
```

Profiles are declared in `scripts/verify/expected_checks.json`:
`asset-free-ordinary`, `external-asset-dependent`, `strict-ctc-reader`,
`strict-mirage-operators` and `strict-numerical`. Strict profiles require verified
external assets passed as a JSON map, a reviewed candidate identity, and exact
selectors; `strict_runner.py` exits nonzero on any missing asset, missing check,
ignored/skipped result, receipt or count mismatch, or stale identity. The exact
candidate-identity computation and strict commands are in the
`strict-external-asset-profiles` job in `.github/workflows/v0.1-gates.yml`; the
asset-free profile command is in `.github/workflows/portability.yml`. `asset_preflight`
is only a precondition: a passing preflight is not parity or workflow evidence.

## Documentation and release checks

Run these before committing or packaging; they scan shipped files directly,
including built HTML and CSS:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/check_terminology.py
python3 scripts/check_candidate_links.py --root .
python3 scripts/check_source_snapshots.py --root .
python3 scripts/check_release_safety.py --root .
python3 scripts/test_release_rules.py
```

- **Terminology/boundary** rejects legacy brand/CLI tokens, legacy preview ABI
  symbols, internal chronology identifiers, private/home paths and malformed
  `paramend` semantic `kind`/`component` values.
- **Candidate links** resolves every local Markdown/HTML/CSS reference inside the
  product root; relative targets must exist and must not escape or use symlinks.
- **Source snapshots** checks the package-local workspace snapshots against root
  manifests.
- **Release safety** blocks weights/archives by suffix, credential-like text, home
  paths, oversized files, symlinks and dangerous permissions.
- **Release rules** runs positive and negative controls over the checkers so a
  broken checker does not pass silently.

Deterministic source archive (the actual recipe is in
`scripts/release_candidate.py`; outputs and manifests must be new paths):

```bash
python3 scripts/release_candidate.py --root . \
  --output /path/outside/product/paramend-src.tar.gz \
  --manifest /path/outside/product/paramend-src.manifest.json
```

The archive uses sorted members, fixed ownership/time/modes and a pinned gzip
header; CI builds it twice, compares bytes, extracts it and re-runs terminology,
link, snapshot, safety and release-rule checks on the extracted candidate.
See `.github/workflows/v0.1-gates.yml`.

## Conventions and common limits

- **Commits:** short conventional subjects describing the change. Keep generated
  artifacts, model weights, datasets, scratch output, run directories and private
  machine records out of commits. Preserve existing output/receipt directories, runs
  and original assets; tools create outputs exclusively or refuse overwrite.
- **Records:** when you run a workflow, record commands/options, tool versions,
  source/model/data hashes, exits, outputs and limits; state failed and unexecuted
  gates separately. Do not turn a skip into a pass or a load check into a quality
  claim.
- **Tests and assets:** use explicit paths; no surprise network access; a missing
  asset must fail or skip honestly, never silently succeed. Strict mode must catch
  missing assets and missing/undiscovered checks.
- **Platform scope:** CPU workflows ran on x86-64 Linux and Apple Silicon macOS. Windows, Linux
  ARM64 and cross-compiles are compile/type checks only unless separately executed.
  GPU backends are compile-only in claims; the full-encoder GPU backward gate is not
  trusted. Full-encoder fine-tuning, batch size > 1 and whole-model ONNX export are
  not supported claims.
- **Quality boundary:** valid models may improve, stay equal or get worse. There is
  no required positive gain gate on export; report metrics and limits honestly, and
  keep continuous dense, ONNX and packed compact results separate.
- **Documentation hygiene:** add public docs under `docs/` with relative links that
  resolve; do not include private paths, internal chronology, legacy names, or
  unexecuted commands. Keep `docs/site/` generated output and agent docs aligned with
  the actual CLI/API; both are checked by the gates above.

## Where to read next

| Topic | Document |
|---|---|
| Site entry | [Documentation site index](../site/index.html) |
| Setup and first workflow | [Quickstart](../guides/QUICKSTART.md), [Developer journey](../guides/DEVELOPER_JOURNEY.md) |
| Training and supervision | [Training guide](../guides/TRAINING.md), [Unified training](../unified-training.md), [adaptation contract](../../contracts/mirage-adaptation.md) |
| Deployment/export | [Deployment guide](../guides/DEPLOYMENT.md) |
| Compact/WASI | [Compact Mirage](../guides/COMPACT.md) |
| OCR/specialists/perception | [OCR](../guides/OCR.md), [Specialists](../guides/SPECIALISTS.md), [Complete perception](../guides/COMPLETE_PERCEPTION.md) |
| Python boundary | [Python interoperability](../guides/PYTHON_INTEROP.md), [external training README](../../tools/pybind/examples/external_training/README.md) |
| Rust API | [Developer API](../reference/DEVELOPER_API.md) |
| Dependencies and security review | [Dependencies and portability review](../reference/DEPENDENCIES.md) |
| Limits and troubleshooting | [Known limitations](../reference/LIMITATIONS.md), [FAQ](../guides/FAQ.md) |
| Provenance and licences | [Provenance](../reference/PROVENANCE.md), [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) |
| Architecture/mechanism | [Mirage architecture](../MIRAGE_ARCHITECTURE.md), [Mirage module contract](../MIRAGE_MODULE_CONTRACT.md) |
| CI gate definitions | [v0.1-gates.yml](../../.github/workflows/v0.1-gates.yml), [portability.yml](../../.github/workflows/portability.yml) |
