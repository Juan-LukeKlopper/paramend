# Known issues and limitations — Paramend v0.1.0 source alpha

This source alpha has the following limits. See [LIMITATIONS.md](../reference/LIMITATIONS.md) for details.

## Platform and runtime scope

- **Host scope.** The previous candidate at `4ef4aa3d` passed all 14 required
  workflows on Fedora 44 x86-64 and in an isolated Fedora container on the same
  kernel. These results include the crate consumer follow-up. The previous
  exporter printed a digest of compact JSON. Use the file hash in `hashes.json`
  for those exports. The corrected exporter hashes the emitted file.

**Physical hosts.** At `151f9eb`, native source builds passed 12 CPU workflows per host on Fedora
Linux 44, Pop!_OS 22.04 LTS and NixOS 23.11 (x86-64), and macOS 26.5.1
(Apple M5, arm64). Each run included 174 checks and 27 negative controls.
These results cover that source revision with an offline dependency mirror
and external assets. They do not certify later revisions or prebuilt binaries.
The old Linux executable failed on Pop!_OS (glibc) and NixOS (loader).
Build locally from source. Check the receipt for your exact revision. Windows is deferred.

- **No GPU support claim.** The optional `gpu-wgpu` feature compiles and exposes
  an API, but the full-encoder backward discrepancy remains unresolved and GPU
  training is not claimed. The bounded dense-head GPU route measured slower than
  CPU.
- **No universal binary claim.** Prebuilt Linux x86-64 tools record their build
  provenance and checksums. Binary byte-reproducibility was not measured and is
  not claimed. No cross-platform or Nix/macOS packaging claim is made.

## External Python training example

- The `tools/pybind/examples/external_training` workflow is a **bounded example**
  for the 18 neck/head tensors (186,762 parameters), using frozen encoder features
  produced by a Paramend export package's `encoder.onnx` under ONNX Runtime CPU
  and genuine PyTorch CPU autograd/AdamW updates.
- It is **not** a Python training API, a second maintained trainer, a full
  PyTorch Mirage reconstruction, an arbitrary checkpoint converter, or a Rust
  `TrainingState`. There is no cross-framework optimiser/RNG recovery claim.
- It covers class-agnostic localization with PNG inputs only and makes no
  task-quality gain claim.
- The forward-parity control initially failed a `3e-5` absolute bound (observed
  worst `7.057e-5`, relative L2 `1.053e-6`). The failed result is preserved; the
  production correctness control uses a scale-aware `2e-4` absolute plus `2e-3`
  relative-L2 bound. No scoring metric depends on that control tolerance.

## ONNX export and full-split evaluation

- ONNX export emits a **two-graph package** (`encoder.onnx` and
  `neck_head.onnx`) plus declared preprocessing/postprocessing metadata and glue,
  not a single fused graph and not whole-model ONNX.
- `tools/onnx-export/evaluate.py` evaluates a verified package on declared
  `train` or `validation` PNG splits with ONNX Runtime CPU FP32 and aligned
  `valid-object` decoding. It refuses `test` splits and does not cover OCR, text
  or segmentation.
- ONNX Runtime CPU FP32 is numerically close to, not bit-identical with, the
  native Burn/NdArray forward pass; raw head hashes can differ while decoded
  outputs remain inside declared tolerances.
- Official Cactus runtime parity is not established. Package digests are not
  reproducible because manifests record input paths and a generation timestamp;
  graph and composed-checkpoint hashes are the reproducible identities.

## Compact archive limits

- Adapted compact candidates require the canonical origin archive plus a
  composition receipt; they are not single-file deployments.
- Changed records are rounded to the original stored float precision. Compact
  quality is reported separately from continuous FP32 dense and ONNX quality; on
  the bounded example validation split the adapted compact result was lower than
  the continuous dense/ONNX adapted result.
- General stacked float export and broad specialist quality remain incomplete;
  see [COMPACT.md](../guides/COMPACT.md) and [LIMITATIONS.md](../reference/LIMITATIONS.md).

## F16 stored-weight limits

- F16 support is **load-only storage**, not FP16 compute. Stored encoder and
  neck/head tensors are widened to F32 at load and arithmetic remains FP32.
- The verified native consumers are `paramend infer --model ...` and
  `deployment_eval` dense sources. The path is not exported to ONNX, is not a
  compact archive and is not full perception; other loaders, training-state
  resume and exporters remain F32-only.
- It roughly halves stored weight bytes for the converted tensors but is not
  smaller than the original compact archive; decoded memory remains F32.

## WASM/WASI limits

- The tested configuration is one runtime/host/input/options: Wasmtime 38.0.4 on
  Linux x86-64 executing compact archives with the documented stack and preopen
  settings. Complete original and adapted archive execution matched native within
  declared tolerances and passed 10/10 negative controls for the recorded source
  revision.
- The earlier Node 22.23.1 built-in WASI preview1 attempt executed the original
  archive but crashed with SIGSEGV (exit 139) on the adapted archive; that failure
  is preserved.
- No browser, mobile, Windows, ARM64, ONNX or single-file compact claim is made.
  WASM is not an ONNX model-format export.

## Dataset, model and quality limits

- The example dataset `oxford-iiit-pet-heads-subset-v2` is a fixed small subset
  (96 train / 32 validation / 32 sealed test) with 82/160 overlap against
  historical private manifests and unknown pretraining exposure. It is not a
  fresh, subject-disjoint or population-quality cohort. The sealed test split was
  never opened; missing annotations were not treated as negatives.
- No quality-gain threshold exists; valid models may improve, stay equal or get
  worse. Metrics on the fixed subset are workflow-integration measurements, not
  population accuracy or capability-retention claims.
- OCR, segmentation, semantic decoding, grounding, relations and multi-task
  retention have the bounded limits recorded in
  [LIMITATIONS.md](../reference/LIMITATIONS.md); no broad quality or safety claim
  is made.

## Packaging, dependency and environment issues

On 29 December 2026, cargo audit found no known vulnerabilities in the six
lockfiles against RustSec snapshot `68db7fdd`. It flagged `bincode` and `paste`
as unmaintained across the set. This offline scan excludes registry withdrawal
checks. Repeat the audit before distribution and after feature changes.

Burn stays at 0.20.1. Paramend enables `std` directly on burn-core,
burn-autodiff, burn-ndarray, burn-optim and burn-nn. This keeps the optional
Candle path and its vulnerable zip 7 dependency out of all six lockfiles.
Use `pin-project-lite` 0.2.19 in offline mirrors. A mirror with only withdrawn
0.2.17 cannot reproduce the locked build.

- **Some tests require external artifacts** (a numerical reference fixture and
  the external checkpoint) that are not redistributable here. They report
  SKIPPED by name unless provided; `PARAMEND_REQUIRE_PRETRAINED=1` turns those
  skips into failures for an environment claiming the assets.
- **Exported ONNX package notices:** the emitter now writes `LICENSE`,
  `THIRD_PARTY_NOTICES.md` and the full `LICENSES/` set into each package so
  `verify.py`'s notice references resolve inside the package. Package/manifest
  digests remain path/time dependent and are not byte-reproducible.
- **Distribution scope.** Source only. Exclude model weights, datasets,
  generated reports and prebuilt programs. Windows remains unverified.
