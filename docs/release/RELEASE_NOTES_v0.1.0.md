# Paramend v0.1.0 — source alpha

Build from source using Rust 1.97.1. See the [quickstart](../guides/QUICKSTART.md)
and the [roadmap](../../ROADMAP.md). Obtain weights and datasets separately.

Paramend is a Rust-first developer and research toolkit for working with compact
multi-capability neural networks. The first deeply supported architecture is
[Cactus Compute Mirage](https://huggingface.co/Cactus-Compute/mirage); the weights
and original models remain the upstream author's work and are never redistributed
here.

The v0.1.0 source alpha is a curated public source tree with:

- the Rust library crate `paramend` and its `paramend` CLI;
- the separate `onnx-export` workspace and Python verification/evaluation helpers;
- the bounded external Python neck/head training example;
- developer guides, reference material, the offline documentation site and agent
  entry points;
- this release documentation, third-party notices and licence texts;
- deterministic source archive packaging, release-content checks and release-rule
  regression tests.

The verified runtime scope is **CPU FP32 on x86-64 Linux and Apple Silicon macOS**. Several optional or
bounded paths are labelled Experimental or Not tested in [TESTED_ON.md](TESTED_ON.md);
read [KNOWN_ISSUES.md](KNOWN_ISSUES.md) and the full
[known limitations](../reference/LIMITATIONS.md) before relying on any result.

## Supported and documented workflow

- **Rust adaptation lifecycle:** dataset validation, declared tensor ownership,
  frozen-encoder or selective adaptation, stop/resume, fresh-process evaluation,
  validation selection and sealed-test declaration controls. The exact-recovery
  claim applies only to named tested Rust lifecycle configurations.
- **External Python example:** genuine PyTorch CPU forward, objective, autograd,
  optimiser updates and checkpoint interchange for the 18 neck/head tensors using
  frozen encoder features from a Paramend export package. This is a bounded
  example, not a Python training API or a full Mirage reconstruction.
- **Deployment representations:** native FP32 inference and dense evaluation,
  two-graph FP32 ONNX packages with independent ONNX Runtime verification and
  full-split evaluation on declared `train` or `validation` PNG splits, and
  original-format compact archive composition, reload and packed evaluation. Each
  representation reports its own artifact identities and metrics.
- **Optional attempts:** F16 stored-weight native detection loading (widened to
  FP32 arithmetic) and bounded WASM/WASI execution of compact archives under
  Wasmtime 38.0.4. The earlier Node 22.23.1 WASI failure is preserved. A
  separate Campaign 2 source-revision clean Linux container run (Fedora 44
  userland, `--network none`, same host kernel, 40/40 commands and 37/37
  controls) also passed; it binds source `8b2c4988...`, not this final candidate
  bytes, and is recorded as a distinct row in [TESTED_ON.md](TESTED_ON.md).

The complete end-to-end instructions are in
[the developer journey](../guides/DEVELOPER_JOURNEY.md) with deployment details in
[DEPLOYMENT.md](../guides/DEPLOYMENT.md). Reproduction steps for the candidate
artifacts are in [REPRODUCTION.md](REPRODUCTION.md).

## Packaging and distribution artifacts

The source candidate is a curated public inventory. Historical research records,
standalone assets, weights, datasets and images are excluded. Source archive
packaging uses [`scripts/release_candidate.py`](../../scripts/release_candidate.py)
and is deterministic: sorted member paths, fixed ownership/timestamps/modes,
GNU tar format and a pinned gzip header. Two builds at one source state are
byte-identical; the archive hash and member manifest are kept outside the archive
bytes they describe.

Neither the crate nor the binary bundle ships with this alpha.
The Rust package is produced with `cargo package --locked --offline -p paramend`
and is checked as an actual `.crate` through an isolated downstream consumer that
resolves the packaged artifact rather than a development path dependency. The
historical Linux x86-64 test bundle contained the `paramend` CLI, the separate
`onnx-export` binary, owned helper scripts, contracts, guides, notices and a
checksum/provenance record. Binary byte-reproducibility is **unmeasured** and is
not claimed; build provenance and member checksums are recorded instead.

Model weights, compact archives, datasets and images are **not shipped**. Acquire
the canonical Mirage assets explicitly with
[`scripts/fetch_mirage.py`](../../scripts/fetch_mirage.py) and verify their pinned
hashes; the Oxford-IIIT Pet example archives are obtained from the publisher and
hash-checked by [`scripts/prepare_pets.py`](../../scripts/prepare_pets.py).

## Measured workflow results (bounded example)

Primary-development results on the fixed 32-record validation split of the
`oxford-iiit-pet-heads-subset-v2` example are reported separately from correctness
and carry no quality-gain threshold or population claim. The source revision and
receipts behind each row are identified in [TESTED_ON.md](TESTED_ON.md). In brief:

| Representation / stage (validation split, 32 records) | Baseline proposal AP50 | Adapted proposal AP50 |
|---|---:|---:|
| Rust frozen-encoder lifecycle (step 0 -> step 60) | 0.1307 | 0.4472 |
| Native continuous dense FP32 | 0.1307 | 0.4736 |
| ONNX FP32 (independent ONNX Runtime) | 0.1307 | 0.4736 |
| Compact original-format archive (packed) | 0.1672 | 0.3985 |
| Native dense with F16-stored weights | 0.1312 | 0.4809 |

The fixed subset has prior-exposure limits, the sealed test split was not opened,
and compact quality is reported separately from continuous dense and ONNX rows.
Exact recovery, external Python training, negative controls and preserved failures
are described in the [developer journey](../guides/DEVELOPER_JOURNEY.md) and
[TESTED_ON.md](TESTED_ON.md).

## Compatibility

| Item | This candidate |
|---|---|
| Rust | 1.97.1 (pinned by `rust-toolchain.toml`) |
| Edition | 2024 |
| Verified execution platform | x86-64 Linux and Apple Silicon macOS, CPU FP32, batch size 1 |
| Burn | 0.20.1 (exact pin) |
| Default features | `cpu`, `study` |
| No-default-features | Complete CPU model layer without SQLite or a C toolchain |
| Advertised optional feature | `gpu-wgpu` compile/API feature; no GPU execution claim |
| Python helpers | Python 3 with declared NumPy/ONNX/ONNX Runtime versions; PyTorch for the external example |

## Licensing

Original Paramend source is MIT-licensed (see [LICENSE](../../LICENSE)). Portions
translated or adapted from Oasis `reference.py`/`oasis.cpp` remain Apache-2.0;
the Pillow/PIL 12.3.0 resampler port is MIT-CMU; the zlib `puff.c`-attributed
parser is Zlib. The package metadata expression
`MIT AND Apache-2.0 AND MIT-CMU AND Zlib` records the included source families.
Full notices, upstream hashes, modification statements and licence texts are in
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md),
[LICENSES/](../../LICENSES/) and
[PROVENANCE.md](../reference/PROVENANCE.md).

The Mirage weights are Apache-2.0 per the upstream model card and are not
redistributed. The Oxford-IIIT Pet dataset is CC BY-SA 4.0 and is downloaded by
the user. Third-party Rust dependencies are not vendored and keep their own
licences. See [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

## Distribution scope

The initial distribution covers source only. Obtain models and datasets separately.

At `151f9eb`, native source builds passed 12 CPU workflows per host on Fedora
Linux 44, Pop!_OS 22.04 LTS and NixOS 23.11 (x86-64), and macOS 26.5.1
(Apple M5, arm64). Each run included 174 checks and 27 negative controls.
These results cover that source revision with an offline dependency mirror
and external assets. They do not certify later revisions or prebuilt binaries.
The old Linux executable failed on Pop!_OS (glibc) and NixOS (loader).
Build locally from source. Check the receipt for your exact revision.

C3 passed the Fedora and clean Linux container workflows on commit `4ef4aa3d`.
Each later build requires its own receipts. This revision restores gradient
identity checks, standalone reference generation, CTC fixture selection and
the emitted manifest digest. The crate carries a standalone README.
The release scans reject raster image suffixes as well as model files.
The two bundle executables require separate binary scans. The source size
limit still applies to every source file.

Read [KNOWN_ISSUES.md](KNOWN_ISSUES.md), [TESTED_ON.md](TESTED_ON.md) and
[REPRODUCTION.md](REPRODUCTION.md) for the complete status.
