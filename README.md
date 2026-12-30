# Paramend

Paramend is a Rust-first developer and research toolkit for engineering compact
multi-capability neural networks. It supports work on how capabilities are acquired,
retained, combined, compressed, selectively expanded and deployed under real
computational and representational constraints.

Paramend is the toolkit, not a new model brand. [Cactus Compute
Mirage](https://huggingface.co/Cactus-Compute/mirage) is the first deeply supported
architecture; adapted models and derived specialists keep their own identities. The
model card and weights remain Cactus Compute's work.

**Initial distribution is source only.** Build the CLI locally. Obtain model files and datasets separately.

**Status: alpha.** Paramend runs CPU FP32 workloads on x86-64 Linux and
Apple Silicon macOS. Native source builds passed all 12 end-to-end workflows
on each of the following systems at [commit `151f9eb`](https://github.com/Juan-LukeKlopper/paramend/commit/151f9eb5466cffa3ea08c080999620fe1198f9e9).

| Tested system | Architecture |
|---|---|
| Fedora Linux 44 | x86-64 |
| Pop!_OS 22.04 LTS | x86-64 |
| NixOS 23.11 | x86-64 |
| macOS 26.5.1 | arm64 (Apple M5) |

The workflows cover loading Mirage, validating datasets, training and resuming
adaptations, running native inference, exporting and evaluating ONNX models,
and reloading compact artifacts. They include a Python example that trains
the neck and detection head.

Paramend also offers F16 storage for native detection checkpoints and bounded
supervision workflows. Semantic learning and GPU training remain research
areas. See the [known limitations](docs/reference/LIMITATIONS.md) for details.

## Prerequisites

| Requirement | Purpose |
|---|---|
| Rust 1.97.1 | Pinned by `rust-toolchain.toml` |
| x86-64 Linux or Apple Silicon macOS | Build the CLI locally for your system |
| The original Mirage checkpoint or compact archive | Third-party assets, fetched explicitly and never redistributed here |
| Your images and annotations | Local data; nothing is downloaded for you |

Acquire the assets explicitly and verify their hashes:

```bash
python3 scripts/fetch_mirage.py safetensors /absolute/path/mirage.safetensors
python3 scripts/fetch_mirage.py cact /absolute/path/mirage.cact
```

The checkpoint must hash to
`6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd`; the compact
archive must hash to
`4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237`. The weights
are Apache-2.0 under the upstream model card and are not part of this source
distribution.

## Quickstart

```bash
cargo build --release --bin paramend

# Copy a starting config and edit the absolute paths for your data.
cp examples/mirage-detection/train.toml /path/to/train.toml

# Check the checkpoint hash independently; --validate-only checks config and data only.
sha256sum /absolute/path/mirage.safetensors
./target/release/paramend train /path/to/train.toml --validate-only

# Train, evaluate a saved checkpoint in a fresh process, and export.
./target/release/paramend train /path/to/train.toml
./target/release/paramend evaluate-detection /path/to/train.toml \
    --state /path/to/run/checkpoints/state-step000300.json \
    --output /path/to/evaluation.json
```

The [quickstart guide](docs/guides/QUICKSTART.md) walks the starting workflow,
including independent ONNX verification. The [developer journey](docs/guides/DEVELOPER_JOURNEY.md)
connects the complete Rust and external Python workflow through native, ONNX and
compact evaluation. The [training guide](docs/guides/TRAINING.md) documents
configuration, strategies, checkpointing, resume and evaluation.

## Using the library

The main library is `crates/paramend`:

```toml
[dependencies]
paramend = { path = "/path/to/paramend/crates/paramend", default-features = false }
```

```rust,no_run
let config = paramend::training::Config::load(std::path::Path::new("train.toml"))?;
let manifest = paramend::training::validate_dataset(&config)?;
let run = paramend::training::train(config, None)?;
# Ok::<(), anyhow::Error>(())
```

`default-features = false` drops the optional SQLite-backed `study` surface and its
C toolchain requirement. The [developer API reference](docs/reference/DEVELOPER_API.md)
and the crate Rustdoc cover the library surface.

## Documentation

| Page | Scope |
|---|---|
| [Documentation site](docs/site/index.html) | Offline HTML entry for workflows, architecture, reference, status and agent routes |
| [Consumer agent brief](docs/agents/consumer.md) | Agent-readable route to the supported consumer workflow |
| [Contributor agent brief](docs/agents/contributor.md) | Agent-readable route to repository layout, checks and frozen contracts |
| [Quickstart](docs/guides/QUICKSTART.md) | First working model, validation, export and verification |
| [Developer journey](docs/guides/DEVELOPER_JOURNEY.md) | End-to-end Rust and external Python workflow through native, ONNX and compact evaluation |
| [Training guide](docs/guides/TRAINING.md) | Config, strategies, manifests, checkpointing, resume, evaluation, compact-source learning |
| [Deployment guide](docs/guides/DEPLOYMENT.md) | Export package, composition, verification, full-split ONNX evaluation, F16-stored native checkpoints |
| [OCR guide](docs/guides/OCR.md) | Text detection, reader adaptation, inference and packaging |
| [Specialists](docs/guides/SPECIALISTS.md) | Capability-declared reduced artifacts |
| [Compact Mirage](docs/guides/COMPACT.md) | Original compact archive execution and precision diagnostics |
| [Complete perception](docs/guides/COMPLETE_PERCEPTION.md) | Native spatial, semantic, mask and OCR execution |
| [Unified training](docs/unified-training.md) | Supervision objectives, ownership, manifests, recovery |
| [Experiments and HPO](docs/guides/EXPERIMENTS.md) | Constrained multi-objective search and inspection |
| [Data and HPO recipes](docs/guides/DATA_AND_HPO.md) | Data-size, parameter-group and learning-rate studies |
| [Screenshot inspection](docs/guides/SCREENSHOT_INSPECTION.md) | Local visible-label inspection example |
| [Python interop](docs/guides/PYTHON_INTEROP.md) | Inspection bindings, external checkpoint round trip and bounded external training example |
| [FAQ](docs/guides/FAQ.md) | Errors, causes and troubleshooting |
| [Known limitations](docs/reference/LIMITATIONS.md) | Boundaries and measured limits |
| [Developer API](docs/reference/DEVELOPER_API.md) | Public Rust surface |
| [Dependencies](docs/reference/DEPENDENCIES.md) | Toolchain, feature matrix and dependency review |
| [Mirage architecture](docs/MIRAGE_ARCHITECTURE.md) | Component map and weight layouts |
| [Mirage module contract](docs/MIRAGE_MODULE_CONTRACT.md) | Operator and interface reference |
| [Adaptation contract](contracts/mirage-adaptation.md) | Required fields and retention boundaries |

## Repository layout

- `crates/paramend` — the library and `paramend` CLI.
- `examples/` — portable configuration templates, plus the independent consumer crate.
- `tools/` — separate workspaces for ONNX export, Python bindings, the external
  consumer and the compact browser/WASM bridge.
- `scripts/` — explicit asset acquisition, dataset preparation and compact-record
  replacement helpers. Model weight acquisition is never automatic.
- `contracts/` — machine-readable specialist contracts and the adaptation contract.
- `configs/` — small example configurations for the frozen-feature experiment loop.

## Contributing

See the [roadmap](ROADMAP.md) for release targets, optional investigations and links to each issue.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for build, test and contribution conventions.

## Licence

Original Paramend source is licensed under the MIT License (see LICENSE).
Portions translated or adapted from Oasis reference.py/oasis.cpp are
Apache-2.0; the Pillow/PIL 12.3.0 resampler port is MIT-CMU and the
zlib puff.c-attributed PNG decoder is Zlib. See THIRD_PARTY_NOTICES.md and
LICENSES/ for the affected files, notices and full licence texts. Pretrained
Mirage weights, datasets and images retain their own terms and are not
redistributed; the Mirage model card declares Apache-2.0 and the Oxford-IIIT
Pet dataset is CC BY-SA 4.0.
