# Paramend for agent consumers

Practical entry point for an AI coding agent using Paramend from source, as a Rust
library, through the CLI, or through an exported deployment package. The commands and
paths here match this checkout. Deeper explanations live in the linked guides.

## Read this first

- [Documentation site index](../site/index.html)
- [README](../../README.md) — product scope, prerequisites and documentation map
- [Quickstart](../guides/QUICKSTART.md) — first build, checkpoint, run, export and verification
- [Developer journey](../guides/DEVELOPER_JOURNEY.md) — complete Rust and external Python path
- [Known limitations](../reference/LIMITATIONS.md) — read before claiming support or quality
- [Contributor guide](contributor.md) — if you will change Paramend rather than use it

**Status:** alpha. The verified runtime is CPU FP32 on Linux x86-64. Model weights,
datasets and images are external third-party or user assets and are never bundled in
this tree. Training and evaluation do not touch the network after assets are acquired.

## Source, crate and tool layout

| Path | What it is |
|---|---|
| `crates/paramend` | Main Rust library crate `paramend` and its `paramend` CLI binary |
| `tools/onnx-export` | Separate Cargo workspace `paramend-onnx-export`; builds `onnx-export` and carries Python `verify.py`, `evaluate.py`, `infer.py` helpers |
| `tools/pybind` | Separate workspace `paramend-py`; builds the PyO3 inspection module `paramend_py` |
| `tools/external-consumer` | Separate workspace consuming `paramend` with `default-features = false` |
| `examples/consumer` | Separate reader-API consumer workspace |
| `tools/dev-preview/wasm` | Separate crate for the compact browser/WASM C-ABI bridge |
| `examples/`, `contracts/`, `configs/` | Portable config templates, specialist/adaptation contracts, small configs |
| `scripts/` | Explicit asset acquisition, dataset preparation, compact record replacement, release checks |
| `docs/` | Guides, reference docs, architecture/module contracts; HTML entry at `docs/site/index.html` |

The root Cargo workspace contains only `crates/paramend`. Each tool and consumer under
`tools/` and `examples/` has its own `[workspace]` and lockfile, so build it with an
explicit manifest path or from its directory. The library crate is `paramend`
(version `0.1.0` in this checkout; `publish = false`); package-local licensing and
notices are `crates/paramend/LICENSE`, `crates/paramend/LICENSES/` and
`crates/paramend/THIRD_PARTY_NOTICES.md`. When consuming a prebuilt bundle, keep the
`paramend` CLI, the separate `onnx-export` binary if present, and the bundled notices
together. `paramend export` needs the exporter named by `--export-binary` or
`$PARAMEND_EXPORT_BIN`; the root workspace does not build it.

## Prerequisites and build

| Requirement | Notes |
|---|---|
| Rust 1.97.1 | Pinned by `rust-toolchain.toml`; edition 2024 |
| Linux x86-64, CPU | The verified runtime and build platform |
| C toolchain | Needed by the default `study` feature (bundled SQLite); omit with `--no-default-features` for the model layer |
| Python 3 | For ONNX verification/evaluation scripts and the external Python example |
| Python packages | `numpy`, `onnx`, `onnxruntime` for exported packages; add `safetensors`, `torch` for external training |
| Original Mirage checkpoint or compact archive | Fetched explicitly and hash-checked; never redistributed |
| Your images, annotations and manifest | Local data; training never downloads it |

```bash
# CLI and library (root workspace)
cargo build --release --bin paramend

# Separate ONNX exporter workspace (needed only for export)
cargo build --release --manifest-path tools/onnx-export/Cargo.toml

# Optional PyO3 inspection module
cd tools/pybind
cargo build --release
cp target/release/libparamend_py.so /path/on/PYTHONPATH/paramend_py.so
```

Examples below call the built binary `paramend` (at `./target/release/paramend`) and
the exporter `tools/onnx-export/target/release/onnx-export`. `paramend --help` lists
available subcommands; `paramend --version` prints the crate version.

## Asset acquisition boundary

Nothing downloads during training or evaluation. Acquire the canonical third-party
assets explicitly and verify their pinned hashes:

```bash
python3 scripts/fetch_mirage.py safetensors /absolute/path/mirage.safetensors
python3 scripts/fetch_mirage.py cact /absolute/path/mirage.cact

# Expected SHA-256:
# mirage.safetensors  6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd
# mirage.cact         4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237
```

The checkpoint and compact archive are Apache-2.0 under the upstream model card and
are not part of this source distribution. Keep the originals unchanged. For the
worked Oxford-IIIT Pet head-box example, supply verified publisher archives or opt in
to explicit download:

For reproducible PNG bytes across Python installations, place the pinned
encoder source in the archive directory before preparation. Use Python 3.12+
with Pillow 12.3.0, a POSIX shell, make, cc and an executable temporary directory.

```bash
mkdir -p /path/to/pet-archives
curl -fL https://codeload.github.com/zlib-ng/zlib-ng/tar.gz/refs/tags/2.3.3 -o /path/to/pet-archives/zlib-ng-2.3.3.tar.gz
```

The script verifies SHA-256
`f9c65aa9c852eb8255b636fd9f07ce1c406f061ec19a2e7d508b318ca0c907d1`
before compiling the helper in temporary storage. No system install is needed.
Use `--encoder-source PATH` for a separate archive. Without the archive the
script uses the host encoder. A manifest mismatch stops preparation.
On macOS use `shasum -a 256` in place of `sha256sum`.

```bash
python3 scripts/prepare_pets.py --archives /path/to/pet-archives --output /path/to/pet-data
# Add --download only when you intend to fetch the publisher archives first.
```

The dataset output directory must be new; the script checks pinned archive hashes,
writes a deterministic split (`train` / `validation` / `test`) and emits
`manifest.json` and `preparation.json`. The `test` split is sealed: do not use it for
training, feature extraction, checkpoint selection or threshold selection. Image,
annotation and model rights are separate; see [Provenance and publication boundary](../reference/PROVENANCE.md).

## Main CLI routes

### Rust adaptation lifecycle (config-driven)

Copy `examples/mirage-detection/train.toml` to a new file and set absolute paths,
hashes and a **new** output directory. Relative paths in a config resolve against the
config file. `--validate-only` checks config and data but does not open the
checkpoint; verify the checkpoint hash yourself or let real training fail closed.

```bash
paramend adaptation /path/to/train.toml
paramend train /path/to/train.toml --validate-only
paramend train /path/to/train.toml

# Exact stop/resume: write a new config with only output changed plus resume = state path
paramend train /path/to/train.toml --stop-after 30
paramend train /path/to/train-resume.toml

# Fresh-process evaluation and validation-only operating point
paramend evaluate-detection /path/to/train.toml \
  --state /path/to/run/checkpoints/state-step000060.json \
  --output /path/to/evaluation.json
paramend select-detection-threshold /path/to/run \
  --output /path/to/operating-point.json

# Single-image native inference (historical decode policy)
paramend infer \
  --model /path/to/composed-step000060.safetensors \
  --image /path/to/image.png \
  --canvas 64 --confidence 0.3 --nms-iou 0.5 \
  --output /path/to/predictions.json
```

Important boundaries:

- A run writes `weights-stepNNNNNN.safetensors` (deployable subset only),
  `state-stepNNNNNN.json` (resumable state; keeps the absolute weights path) and a
  selection receipt. Keep run directories intact; outputs and run directories must be
  new and are never overwritten.
- Resume requires the same config, seed, budget, optimizer, base hash, canvas, frozen
  tensor hash and dataset identity; only `output` is new.
- `frozen-encoder` trains the 18 neck/head tensors. `selective-encoder` additionally
  adapts one named late encoder group; it is verified engineering, not a proven
  quality improvement.
- `score-detection` scores a declared split without selection; a `test` split requires
  `--sealed-final`. `score-external` scores a new independently prepared test manifest
  once with `--sealed-final`. Neither retunes a checkpoint or threshold.
- `evaluate-detection` requires a Rust `TrainingState`. Checkpoints from the external
  Python example carry an external-training receipt instead; evaluate those natively
  with `deployment_eval` dense evaluation and `paramend infer`.

### Other CLI command groups

| Area | Commands | Notes |
|---|---|---|
| Lifecycle and scoring | `train`, `adaptation`, `evaluate-detection`, `evaluate-recognition`, `select-detection-threshold`, `score-detection`, `score-external`, `threshold`, `report` | `threshold` is the legacy binary-classifier selector; localization uses `select-detection-threshold` |
| Deployment and inference | `infer`, `export`, `infer-detection`, `infer-ocr`, `package-ocr` | `export` drives the separate `onnx-export` binary; `infer --task` supports only `detect` |
| Perception and compact | `describe`, `model-info`, `derive-specialist`, `specialist-info`, `specialist-equivalence`, `read-region` | `describe --compact` runs the compact archive; `describe --model` also needs `--archive` for the tokenizer |
| Unified supervision | `validate-supervision`, `train-supervision`, `evaluate-supervision`, `compose-supervision`, `prepare-supervision`, `control-supervision`, `diagnose-supervision`, `aux-gradients`, `audit-semantic-contract` | See [Unified training](../unified-training.md) |
| Study lifecycle | `recover`, `verify`, `evaluate`, `sweep`, `compare` | Compiled only with the default `study` feature |
| Inspection and diagnostics | `inspect`, `validate`, `encoder`, `body`, `stem`, `hconvglu`, `native-stem`, `preprocess-parity`, `train-native`, `bench-head` | Many parity diagnostics require explicit external fixtures or checkpoints |

For full examples of each route, use [Quickstart](../guides/QUICKSTART.md),
[Developer journey](../guides/DEVELOPER_JOURNEY.md), [Training](../guides/TRAINING.md),
[OCR](../guides/OCR.md), [Specialists](../guides/SPECIALISTS.md),
[Complete perception](../guides/COMPLETE_PERCEPTION.md) and
[Compact Mirage](../guides/COMPACT.md).

## Rust library and feature flags

The crate is `paramend` at `crates/paramend`. The crate root has no image-decoding
dependency: `paramend::Detector::infer` takes already-decoded interleaved RGB bytes
and image dimensions, while the CLI handles files.

```toml
[dependencies]
paramend = { path = "/path/to/paramend/crates/paramend", default-features = false }
```

```rust
let config = paramend::training::Config::load(std::path::Path::new("train.toml"))?;
let manifest = paramend::training::validate_dataset(&config)?;
let run = paramend::training::train(config, None)?;
# Ok::<(), anyhow::Error>(())
```

Features:

- `default = ["cpu", "study"]`.
- `cpu` names the always-compiled pure-Rust `burn-ndarray` CPU backend; the complete
  CPU model layer is present even with `--no-default-features`.
- `study` enables the SQLite-backed experiment lifecycle (`experiments.sqlite`),
  legacy feature-config training, and the `recover`, `verify`, `evaluate`, `sweep`,
  `compare` CLI commands. It pulls `rusqlite`/bundled SQLite and requires a C
  toolchain. Disable it for model-only consumers and the WASI build.
- `gpu-wgpu` is off by default and enables the optional WGPU dependency graph. It is
  compile-checked; no supported GPU training claim follows.

Main library areas: `training`/`training_state`/`resume`, `pipeline` (`Detector`),
`encoder`/`neck`/`detection`, `perception::Mirage`, `ocr_pipeline`,
`compact::{Archive, Session, Vocabulary}`, `specialist`, `supervision`, `export`,
`deployment_eval`, `optim`, `batch`, `hpo`, `ctc`, `forms`, `semantic_decoder`.
See [Developer API](../reference/DEVELOPER_API.md), the crate Rustdoc, and the two
worked consumer crates `tools/external-consumer/README.md` and `examples/consumer`.

## ONNX exporter and deployment package

Export is a separate workspace, normally driven through `paramend export`. A trained
Rust subset needs `--training-state` plus the frozen base checkpoint. Weights without
a Rust `TrainingState` (canonical base, full composed checkpoint, or external-training
weights composed with `--base-checkpoint`) omit `--training-state`; `--base-sha256`
is required with `--base-checkpoint` and mismatches fail closed.

```bash
paramend export --export-binary tools/onnx-export/target/release/onnx-export \
  --model /path/to/weights-step000060.safetensors \
  --base-checkpoint /absolute/path/mirage.safetensors \
  --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
  --image /path/to/validation-image.png \
  --canvas 64 --precision fp32 --format onnx \
  --output /path/to/new-package

python3 /path/to/new-package/verify.py /path/to/new-package \
  --negative-control --threads 1 \
  --json /path/outside/package/verification.json

python3 tools/onnx-export/evaluate.py /path/to/new-package \
  --dataset-root /path/to/pet-data \
  --manifest /path/to/pet-data/manifest.json \
  --manifest-sha256 <manifest-sha256> \
  --split validation \
  --canvas 64 --confidence 0.0 --nms-iou 0.5 \
  --output /path/to/new/onnx-validation.json
```

`--format onnx` and `--precision fp32` are the supported exporter values; canvas is
one of `64`, `128`, `256`, `512`. The direct exporter CLI is
`onnx-export --checkpoint <model.safetensors> --image <input.png> --out <package-dir>`
with optional `--canvas`, `--package-name`, `--training-state`, `--operating-point`,
`--base-checkpoint` and `--base-sha256`; prefer `paramend export` for the normal path.

The package contains two deployment graphs (`encoder.onnx` and `neck_head.onnx`; plus
`classifier.onnx` for class-aware region-v2 exports), contracts (`manifest.json`,
`preprocessing.json`, `postprocessing.json`, `labels.json`, `hashes.json`), native
references and `verify.py`/`infer.py`. It runs on independent ONNX Runtime CPU FP32
without importing this crate. ONNX export is **not whole-model**: this package covers
applicable FP32 detection/localization graphs with documented preprocessing, decoding
and postprocessing glue; OCR has a separate bounded three-graph route in the
[OCR guide](../guides/OCR.md), and segmentation is not covered here. No official
Cactus runtime parity is claimed. `verify.py` checks one reference image and requires
negative controls to fire; it is not a split metric. Full-split evaluation in
`tools/onnx-export/evaluate.py` accepts only `train` and `validation` PNG splits and
refuses `test`. Graph and composed-checkpoint artifact hashes are reproducible;
package digests are not (they record input paths and a generation timestamp). See
[Deployment guide](../guides/DEPLOYMENT.md).

## Python interop and bounded external training

`tools/pybind` is a narrow inspection binding, not a Python training API. It exposes
`api_version`, `encoder_parameter_shapes`, `neck_parameter_shapes`,
`encoder_parameter_count`, `shape_summary`, `intersection_over_union` and
`detection_channels`. Use
[`tools/pybind/examples/external_checkpoint_roundtrip.py`](../../tools/pybind/examples/external_checkpoint_roundtrip.py)
to check a Python-written checkpoint inventory and round-trip its declared edit into
Rust, then validate or train with the CLI. See
[Python interoperability](../guides/PYTHON_INTEROP.md).

The repository also ships one bounded **external Python training example** for the 18
neck/head tensors. It reuses the frozen encoder from a base export package via ONNX
Runtime CPU features, performs PyTorch CPU FP32 autograd/AdamW updates, and writes
18-tensor weights, a composed checkpoint and an explicit external-training receipt.
It is an example, not a general Python trainer or arbitrary PyTorch converter, and it
does not fabricate Rust optimizer/RNG/selection state. Full instructions and limits:
[external training README](../../tools/pybind/examples/external_training/README.md).

```bash
python3 tools/pybind/examples/external_training/test_neck_model.py

python3 tools/pybind/examples/external_training/train.py \
  --package /path/to/base-export-package \
  --base-checkpoint /absolute/path/mirage.safetensors \
  --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
  --dataset-root /path/to/pet-data \
  --manifest /path/to/pet-data/manifest.json \
  --manifest-sha256 <manifest-sha256> \
  --output /path/to/new-external-run \
  --canvas 64 --steps 60 --seed 11 \
  --lr 0.001 --weight-decay 0.0001 --clip-grad 1.0 \
  --eval-interval 20 --torch-threads 1 --ort-threads 1
```

## Compact, dense evaluation and WASI

- **Compact archive:** run the canonical archive with
  `paramend describe --compact --archive /path/to/mirage.cact --image image.png --output result.json`.
  Adapted archives are three-file deployments: candidate `.cact` + canonical origin
  archive + composition receipt; add `--composition receipt.json` when describing.
  Build an adapted candidate from a selected weights file with
  `scripts/replace_compact_scale.py --archive ... --origin ... --selected ... --all-selected --output ... --report ...`,
  then inspect with `paramend model-info --archive ... --original ... --output ...`.
  Selected records are rounded to their original stored precision; keep packed vs
  dense results separate.
- **Full-split native dense/compact evaluation:** build
  `cargo build --release --no-default-features --example deployment_eval`, write a new
  request JSON (see [Developer journey](../guides/DEVELOPER_JOURNEY.md)) and run
  `./target/release/examples/deployment_eval /path/to/request.json`. For an external
  Python-trained checkpoint this is the dense evaluation route.
- **OCR, specialists and complete perception:** use
  [OCR](../guides/OCR.md), [Specialists](../guides/SPECIALISTS.md) and
  [Complete perception](../guides/COMPLETE_PERCEPTION.md). Native and FP32 ONNX OCR
  paths are bounded; supplied-crop OCR can run a reader-only specialist without the
  encoder.
- **WASI:** build with
  `cargo build --release --no-default-features --target wasm32-wasip1 --bin paramend`.
  The documented tested host pattern is Wasmtime on Linux x86-64 (see
  [Compact Mirage](../guides/COMPACT.md)); Node experiments crashed on some inputs.
  WASM is not an ONNX model-format export.

## Safe workflow order

1. Acquire assets explicitly and verify hashes; keep originals unchanged; use new
   output paths for every run, evaluation, export and report.
2. Build the CLI and separate exporter (and PyO3 module if needed).
3. Validate config, adaptation ownership, manifest hashes, boxes and split groups
   before spending compute.
4. Train, stop/resume if needed, evaluate the saved checkpoint in a fresh process, and
   select any threshold on validation. Touch a sealed test split only once, after
   weights and threshold are fixed.
5. Export with explicit base/composition identities; verify the package with
   `--negative-control`; run full-split ONNX evaluation only on declared
   `train`/`validation` splits.
6. Evaluate native dense, ONNX and compact rows separately on the same declared
   inputs/policy; keep representation-specific limits and metrics separate.
7. For external Python training, first build and verify a base export package, run the
   asset-free example tests, train, compose, then use native/ONNX/compact deployment
   paths. Do not call `evaluate-detection` on an external receipt.
8. Record exact commands, asset/model/package hashes, environment, exits and which
   checks were not run; report failures and unexecuted gates separately.

## Honesty boundaries: tested vs not tested

| Scope | State in this checkout |
|---|---|
| Platform/runtime | CPU FP32 Linux x86-64 verified; batch size 1; other platforms are compile-checked, not runtime-verified |
| Rust lifecycle | Frozen-encoder adaptation supported; selective groups supported/experimental with no measured quality gain; exact stop/resume verified for tested configurations |
| External Python | Bounded neck/head-only PyTorch example with reused frozen encoder; external receipt, not a Rust `TrainingState`; no Python training API |
| Native inference/eval | Single-image `paramend infer` and `deployment_eval` dense/compact over declared splits |
| ONNX | FP32 two-graph detection/localization package, independent ONNX Runtime CPU evaluation; raw outputs close but not bit-identical to native; not whole-model and not official Cactus parity |
| Compact | Canonical and adapted original-format archive execution; adapted archive requires origin archive + receipt, not a single file |
| F16 storage | Native encoder/neck loaders accept stored F16 and widen to F32; storage-only detection path (`infer` and dense `deployment_eval`); not ONNX, compact, training or full perception |
| WASI | Compact archive execution on the documented Wasmtime Linux x86-64 pattern; no browser, mobile, Windows or ONNX claim; Node is not promoted |
| Not claimed | GPU training, full-encoder backward, whole-model ONNX, whole-model conversion, arbitrary PyTorch conversion, cross-framework optimizer recovery, quality gains, population accuracy or retention, cross-host bit identity, byte-reproducible binaries |
| Engineering limits | External tests report `SKIPPED` when required assets are absent (strict mode fails instead); package digest varies with paths/timestamp; data subset has prior-exposure limits; OCR/complete-perception results are bounded |

Read [Known limitations](../reference/LIMITATIONS.md) and
[Dependencies and portability review](../reference/DEPENDENCIES.md) before making a
performance, support or quality claim. The [FAQ](../guides/FAQ.md) covers common
fail-closed errors.

## Where to read next

| Topic | Document |
|---|---|
| Site entry | [Documentation site index](../site/index.html) |
| First working path | [Quickstart](../guides/QUICKSTART.md), [Developer journey](../guides/DEVELOPER_JOURNEY.md) |
| Training/configs | [Training guide](../guides/TRAINING.md), [Unified training](../unified-training.md) |
| Export/deployment | [Deployment guide](../guides/DEPLOYMENT.md) |
| Compact and WASI | [Compact Mirage](../guides/COMPACT.md) |
| OCR and specialists | [OCR](../guides/OCR.md), [Specialists](../guides/SPECIALISTS.md) |
| Complete perception | [Complete perception](../guides/COMPLETE_PERCEPTION.md) |
| Python | [Python interoperability](../guides/PYTHON_INTEROP.md), [external training README](../../tools/pybind/examples/external_training/README.md) |
| Rust API | [Developer API](../reference/DEVELOPER_API.md) |
| Dependency/feature matrix | [Dependencies and portability review](../reference/DEPENDENCIES.md) |
| Architecture/mechanism | [Mirage architecture](../MIRAGE_ARCHITECTURE.md), [Mirage module contract](../MIRAGE_MODULE_CONTRACT.md) |
| Rights/provenance | [Provenance](../reference/PROVENANCE.md) |
| Changing the product | [Contributor agent guide](contributor.md), [CONTRIBUTING.md](../../CONTRIBUTING.md) |
