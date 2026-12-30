# Developer journey: from dataset to deployed model

This guide connects the supported developer workflow for a class-agnostic
localization example on CPU FP32 for x86-64 Linux and Apple Silicon macOS. It covers data preparation, a Rust
adaptation lifecycle, genuine external Python training of the neck/head, and
evaluation and deployment through native, ONNX and original-format compact
representations. Every stage uses explicit paths and fails closed on identity
mismatches. Model weights and datasets are acquired explicitly, never automatically.

## Prerequisites, assets and dataset contract

| Requirement | Notes |
|---|---|
| Rust 1.97.1 | Pinned by `rust-toolchain.toml` |
| x86-64 Linux and Apple Silicon macOS | CPU FP32, batch size 1 |
| Original Mirage checkpoint or compact archive | Third-party assets; acquired explicitly and hash-checked |
| Python 3 | Needed for the ONNX verifier/evaluator and the external Python example |
| `numpy`, `onnx`, `onnxruntime`, `safetensors`, `torch` | For ONNX checks and the external training example; CPU only |

Build the CLI and the separate ONNX exporter workspace:

```bash
cargo build --release --bin paramend
cargo build --release --manifest-path tools/onnx-export/Cargo.toml
```

Acquire the assets explicitly and verify hashes:

```bash
python3 scripts/fetch_mirage.py safetensors /path/to/mirage.safetensors
python3 scripts/fetch_mirage.py cact /path/to/mirage.cact
sha256sum /path/to/mirage.safetensors /path/to/mirage.cact
# mirage.safetensors: 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd
# mirage.cact:        4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237
```

The weights are Apache-2.0 under the upstream model card and are not part of the
source distribution. Keep the original files unchanged.

### Dataset contract

The worked example uses the fixed Oxford-IIIT Pet head-box subset prepared by
[`scripts/prepare_pets.py`](../../scripts/prepare_pets.py):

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
python3 scripts/prepare_pets.py \
  --archives /path/to/pet-archives \
  --output /path/to/pet-data
sha256sum /path/to/pet-data/manifest.json
```

Supply verified `images.tar.gz` and `annotations.tar.gz` archives in
`/path/to/pet-archives`; the script verifies their pinned SHA-256 values before
reading them. Add `--download` only when you intend to fetch the two archives from
the publisher; training and evaluation then run offline. The output directory must
not exist.

What the preparation script enforces:

- **Identity:** manifest `dataset_id` is `oxford-iiit-pet-heads-subset-v2`, with
  deterministic selection from official `trainval` samples by SHA-256 digest order.
- **Splits:** 96 `train`, 32 `validation` and 32 `test` records, written as
  `images/*.png`, `manifest.json` and `preparation.json`. Official test data is
  never used. Treat the `test` split as sealed: do not use it for training, feature
  extraction, checkpoint selection, threshold selection or intermediate evaluation.
- **Annotations:** class-agnostic head boxes, one box per image, converted from VOC
  one-origin inclusive to zero-origin half-open original-image pixels. There are no
  class labels or transcriptions.
- **Grouping:** one group per image/breed name, plus a greedy perceptual-hash
  near-duplicate screen whose skipped names are recorded. The dataset is not proven
  subject-disjoint.

**Known limits.** This is a fixed small subset, not a fresh cohort. Some images
overlap earlier Oxford-Pets collections used in prior work, so prior exposure
cannot be excluded; there is no animal-identity metadata; the near-duplicate check
is heuristic only. Report validation and sealed-test results separately and do not
treat one fixed subset as a population quality claim. The manifest records the
dataset licence (CC BY-SA 4.0, with image copyright retained by the original
owners); image and annotation rights remain separate.

Use absolute paths and compute the manifest hash yourself; do not copy hashes from
another dataset. Every tool below checks the manifest SHA-256 or record/image
identity.

## 1. Rust adaptation lifecycle

Create a new config (for example from `examples/mirage-detection/train.toml`):

```toml
task = "localization"
strategy = "frozen-encoder"
backend = "cpu"
checkpoint = "/path/to/mirage.safetensors"
checkpoint_sha256 = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"
dataset_root = "/path/to/pet-data"
manifest = "/path/to/pet-data/manifest.json"
train_split = "train"
validation_split = "validation"
output = "/path/to/rust-run"
canvas = 64
batch_size = 1
optimizer = "adamw"
learning_rate = 0.001
weight_decay = 0.0001
max_steps = 60
eval_interval = 20
seed = 11
decoder = "valid-object"
primary_metric = "proposal_ap50"
confidence = 0.05
nms_iou = 0.5
```

`decoder = "valid-object"` aligns training evaluation with the deployment policy
used by `deployment_eval` and the ONNX full-split evaluator. The default
`decoder = "reference"` is the historical decode; changing the decoder changes the
lifecycle scope and identity. `frozen-encoder` trains the 18 neck/head tensors
(186,762 parameters) and holds all 417 encoder tensors fixed.

### Validate and inspect ownership

```bash
paramend adaptation /path/to/train.toml
paramend train /path/to/train.toml --validate-only
```

`paramend adaptation` validates the config and resolves the adaptation groups
without reading images or a checkpoint. `--validate-only` validates config keys,
the adaptation declaration, image hashes/decodes/dimensions for the declared
train/validation splits, box bounds and split leakage. It does **not** open the
checkpoint; the `sha256sum` check above covers the file hash. The real train command
checks `checkpoint_sha256` before the first update.

### Train, stop and resume exactly

```bash
paramend train /path/to/train.toml
```

The run writes `config.toml`, `manifest.json`, `adaptation.json`, `provenance.json`,
`predictions/original.json`, `predictions/baseline.json`, `predictions/trained.json`,
`history.jsonl`, `checkpoints/weights-stepNNNNNN.safetensors`,
`checkpoints/state-stepNNNNNN.json`,
`checkpoints/state-stepNNNNNN.selection.json`, `metrics.json` and `report.html`.
Checkpoints and selection receipts are written at each `eval_interval` and the final
step. State files record the absolute weights path, so keep run directories intact.

Exact recovery is a Rust lifecycle check:

```bash
# 1. Stop at update 30 with the same config.
paramend train /path/to/train.toml --stop-after 30

# 2. Copy the config to a new file. Change only output and add the resume state:
#    output = "/path/to/rust-resumed"
#    resume = "/path/to/rust-run/checkpoints/state-step000030.json"
#    Keep every other field (including max_steps = 60) unchanged.
paramend train /path/to/train-resume.toml
```

A resume refuses a different config, seed, budget, optimizer, adaptation group,
base checkpoint hash, canvas, frozen tensor hash or dataset split identity. Compare
the resumed run with an uninterrupted 60-update run from the same config and base
when checking exact recovery.

### Fresh-process evaluation and sealed scoring

```bash
paramend evaluate-detection /path/to/train.toml \
  --state /path/to/rust-run/checkpoints/state-step000060.json \
  --output /path/to/evaluation.json

paramend score-detection /path/to/train.toml \
  --state /path/to/rust-run/checkpoints/state-step000060.json \
  --split validation --confidence 0.05 \
  --output /path/to/score-validation.json
```

`evaluate-detection` reloads a Rust `TrainingState` in a fresh process and checks
its weights/state/config/dataset/scope identity. `score-detection` scores a declared
split without selection; scoring `--split test` requires explicit `--sealed-final`
and must happen only after weights and operating point are fixed. `score-external`
is the separate path for a new independently prepared manifest; it requires
`--sealed-final`, uses the `test` split, and records both manifest hashes. Neither
command retunes a checkpoint or threshold.

### Select the operating point on validation

```bash
paramend select-detection-threshold /path/to/rust-run \
  --output /path/to/operating-point.json
```

This reads `config.toml` and `metrics.json`, loads the best validation state, and
picks maximum validation micro F1 from the recorded operating points; ties prefer
precision, then higher confidence; NMS is fixed. It has no objective flags and
never reads a test split. The legacy `paramend threshold` command is a separate
binary-classifier-only selector over `validation_predictions.json` with explicit
objective flags. See [TRAINING.md](TRAINING.md) for details.

## 2. External Python training

The repository ships a bounded, genuinely external PyTorch CPU example for the 18
neck/head tensors. It is an example, not a Python training API, a second maintained
trainer, or a full PyTorch reconstruction of Mirage. Its complete instructions and
limits are in
[`tools/pybind/examples/external_training/README.md`](../../tools/pybind/examples/external_training/README.md).

First build a base export package from the canonical checkpoint (no training state
is involved):

```bash
paramend export --export-binary tools/onnx-export/target/release/onnx-export \
  --model /path/to/mirage.safetensors \
  --canvas 64 --precision fp32 --format onnx \
  --image /path/to/validation-image.png \
  --output /path/to/base-package

python3 /path/to/base-package/verify.py /path/to/base-package \
  --negative-control --threads 1 \
  --json /path/outside/package/base-verification.json
```

Run the asset-free tests and the example:

```bash
python3 tools/pybind/examples/external_training/test_neck_model.py

python3 tools/pybind/examples/external_training/train.py \
  --package /path/to/base-package \
  --base-checkpoint /path/to/mirage.safetensors \
  --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
  --dataset-root /path/to/pet-data \
  --manifest /path/to/pet-data/manifest.json \
  --manifest-sha256 <manifest-sha256> \
  --output /path/to/external-run \
  --canvas 64 --steps 60 --seed 11 \
  --lr 0.001 --weight-decay 0.0001 --clip-grad 1.0 \
  --eval-interval 20 --torch-threads 1 --ort-threads 1
```

What this does:

- Verifies base checkpoint, manifest, package hashes and weight provenance before
  reading images. It requires PNG images (decoded through the package's `verify.py`)
  and rejects class names, class IDs and transcriptions because the example targets
  class-agnostic localization.
- Executes the package's frozen `encoder.onnx` with ONNX Runtime CPU
  (`CPUExecutionProvider`, `ORT_DISABLE_ALL`, fixed thread count) to cache E, S16
  and S8 features for the declared train and validation records only. Sealed test
  images are never opened.
- Compares its PyTorch `NeckHead` with `neck_head.onnx` on declared features plus a
  synthetic case and checks autograd against central finite differences.
- Runs PyTorch CPU FP32 autograd and AdamW on the 18 neck/head tensors and writes
  `weights-stepNNNNNN.safetensors` (18 F32 tensors), `composed-stepNNNNNN.safetensors`
  (583-tensor canonical checkpoint with every inherited tensor bitwise unchanged and
  composition metadata), `external-training-receipt.json`,
  `training_history.jsonl`, `frozen_features.safetensors`,
  `feature-cache-manifest.json`, `forward_parity.json` and `gradient_check.json`.

**Boundary.** The receipt is an external-training receipt, **not** a Rust
`TrainingState`. No Rust optimizer, scheduler, RNG or selection state is fabricated,
and cross-framework optimizer recovery is not claimed. The frozen encoder is reused
from Paramend's base package, not retrained or reimplemented in Python. The example
does not provide arbitrary PyTorch checkpoint conversion or claim task-quality gain.
Because it has no `TrainingState`, use the composed checkpoint with native
`deployment_eval` dense evaluation, `paramend infer` for single-image inspection, and
the export path below; do not call `evaluate-detection` on it.

## 3. Native, ONNX and compact evaluation and deployment

Keep each representation's result as a separate row with its own artifact identity
and declared policy. Use the same canvas, split, confidence, NMS IoU and decoder
policy when comparing rows, and never use the sealed test split for selection.

### Native dense evaluation and inference

```bash
paramend infer \
  --model /path/to/external-run/composed-step000060.safetensors \
  --image /path/to/validation-image.png \
  --canvas 64 --confidence 0.3 --nms-iou 0.5 \
  --output /path/to/native-single-image.json
```

`paramend infer` is a single-image propagation check using the historical decode
contract and returns boxes in original-image pixels; it is not a split metric or
the `valid-object` deployment policy.

For a full split with the aligned `valid-object` policy, build and run the
`deployment_eval` example with a dense source:

```bash
cargo build --release --no-default-features --example deployment_eval
sha256sum /path/to/external-run/composed-step000060.safetensors
```

```json
{
  "schema_version": 1,
  "source": {
    "kind": "dense",
    "path": "/path/to/external-run/composed-step000060.safetensors",
    "sha256": "<composed-sha256>",
    "composition": null
  },
  "dataset_root": "/path/to/pet-data",
  "manifest": "/path/to/pet-data/manifest.json",
  "manifest_sha256": "<manifest-sha256>",
  "split": "validation",
  "policy": {
    "canvas": 64,
    "task": "object",
    "decoder": "valid",
    "confidence": 0.0,
    "nms_iou": 0.5,
    "max_predictions": null,
    "retain_arrays": false
  },
  "output": "/path/to/new-dense-eval-directory"
}
```

```bash
./target/release/examples/deployment_eval /path/to/dense-eval.json
```

The output directory must be new; the run writes per-image files, `config.json` and
`summary.json` with source/config/composition hashes, maintained `proposal_metrics`
and historical per-image `mean_image_ap50`. Confidence `0.0` preserves the complete
AP ranking; set the same explicit policy values on every representation you compare.

### ONNX export, verification and full-split evaluation

Export the external checkpoint without a training state:

```bash
paramend export --export-binary tools/onnx-export/target/release/onnx-export \
  --model /path/to/external-run/weights-step000060.safetensors \
  --base-checkpoint /path/to/mirage.safetensors \
  --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
  --image /path/to/validation-image.png \
  --canvas 64 --precision fp32 --format onnx \
  --output /path/to/adapted-package

python3 /path/to/adapted-package/verify.py /path/to/adapted-package \
  --negative-control --threads 1 \
  --json /path/outside/package/adapted-verification.json
```

Passing `weights-step...` with `--base-checkpoint` and `--base-sha256` composes it
onto the frozen base and writes `composed_checkpoint.safetensors`. The package
manifest records the `composition` block and no `training` block, because there is
no Rust `TrainingState`. Passing the full `composed-step...` file directly as
`--model` (without `--base-checkpoint`) also works. A baseline package can be
exported the same way from `/path/to/mirage.safetensors` with no `--base-checkpoint`.
For a frozen encoder, `encoder.onnx` is identical between baseline and adapted
packages while `neck_head.onnx` differs; a package verified against the wrong base
checkpoint fails weight provenance.

Evaluate the verified package over a full declared split with ONNX Runtime CPU FP32,
the same `valid-object` policy and PNG decoding:

```bash
python3 tools/onnx-export/evaluate.py /path/to/adapted-package \
  --dataset-root /path/to/pet-data \
  --manifest /path/to/pet-data/manifest.json \
  --manifest-sha256 <manifest-sha256> \
  --split validation \
  --canvas 64 --confidence 0.0 --nms-iou 0.5 \
  --output /path/to/onnx-validation.json
```

The evaluator checks package files and hashes, manifest/graph identities, dataset
manifest and image identities, and refuses `test` or any split outside `train` and
`validation` without opening its images. It applies `valid-object` decoding, the
native padding/degenerate filters and original-pixel restoration, and reports
maintained `detection_metrics` plus historical per-image 11-point `mean_image_ap50`
with explicit limits. ONNX Runtime CPU FP32 is numerically close to, not bit-identical
with, the native Burn/NdArray forward pass; there is no official-runtime or
single-graph claim. See [DEPLOYMENT.md](DEPLOYMENT.md) for the package contract,
output fields and limits.

### Compact archive export and packed evaluation

Export the adapted weights onto the canonical original compact archive. The codec
origin is the immutable FP32 checkpoint, never the compact file:

```bash
python3 scripts/replace_compact_scale.py \
  --archive /path/to/mirage.cact \
  --origin /path/to/mirage.safetensors \
  --selected /path/to/external-run/weights-step000060.safetensors \
  --all-selected \
  --output /path/to/candidate.cact \
  --report /path/to/composition.json

paramend model-info --archive /path/to/candidate.cact \
  --original /path/to/mirage.cact --output /path/to/model-info.json
```

`--reference` with the pinned Oasis source is required only when selected tensors
include CQ records; the 18 neck/head records are stored float records. The receipt
records the changed records and payload hashes; the exporter verifies that every
unselected byte is unchanged. Selected float records are rounded to their original
stored precision (FP16 or FP32), so compare the receipt and byte changes rather than
assuming archived values equal the continuous master. The origin archive and receipt
are required alongside the candidate for adapted loading; this is not a single-file
deployment.

Evaluate the actual packed candidate archive with the composition receipt, and the
canonical baseline archive separately, using `deployment_eval`:

```json
{
  "schema_version": 1,
  "source": {
    "kind": "compact",
    "path": "/path/to/candidate.cact",
    "sha256": "<candidate-sha256>",
    "composition": "/path/to/composition.json"
  },
  "dataset_root": "/path/to/pet-data",
  "manifest": "/path/to/pet-data/manifest.json",
  "manifest_sha256": "<manifest-sha256>",
  "split": "validation",
  "policy": {
    "canvas": 64,
    "task": "object",
    "decoder": "valid",
    "confidence": 0.0,
    "nms_iou": 0.5,
    "max_predictions": null,
    "retain_arrays": false
  },
  "output": "/path/to/new-compact-eval-directory"
}
```

```bash
./target/release/examples/deployment_eval /path/to/compact-eval.json
```

A baseline canonical archive uses its own SHA-256 and no composition receipt. A
dense source uses `"kind": "dense"` and must not include a composition receipt.
Keep the four results separate: continuous dense master, dense master with canonical
packed encoder (`evaluate-detection` compact source), ONNX FP32, and actual packed
candidate archive. See [COMPACT.md](COMPACT.md) for export rounding, receipt
verification, WASI execution and limits.

## 4. Optional F16 storage and WASM/WASI notes

### F16-stored native detection checkpoints

The native encoder and neck/head safetensors loaders accept stored tensors as `F32`
or IEEE binary16 `F16`; F16 values are widened to F32 at load and arithmetic remains
FP32. `BF16`, `F64` and other dtypes, non-finite values, wrong shapes and missing
tensors are refused. The verified native consumers are `paramend infer --model ...`
and `deployment_eval` dense sources. This path is not exported to ONNX (the exporter
requires F32), is not a compact archive and is not full perception; other components,
exporters and training-state/weight loaders remain F32-only. F16 storage roughly
halves the stored weight bytes for those tensors but is not smaller than the
original compact archive. See [DEPLOYMENT.md](DEPLOYMENT.md) for details and limits.

### WASM/WASI

The CLI builds for `wasm32-wasip1` with `--no-default-features` and can execute
canonical or adapted original-format compact archives. An adapted archive requires
`--composition` plus the canonical origin archive; the receipt's `origin_archive`
path must resolve to the origin archive inside the guest preopen, so include all
three files under the mapped directory. The documented tested host configuration is
Wasmtime on Linux x86-64; Node experiments crashed on some inputs, and no wrapper or
browser support is promoted. No ONNX, FP32 checkpoint or full-perception WASM claim
is made. See [COMPACT.md](COMPACT.md) for the exact commands and limits.

## 5. Clean Linux reproduction and limitations

- Use a clean Linux x86-64 CPU environment, the pinned Rust 1.97.1 toolchain, the
  declared Python packages and verified local assets. Training and evaluation do not
  touch the network after acquisition.
- Use new output paths for every run, evaluation and export. Preserve original
  assets and prior outputs; the tools refuse to overwrite them.
- Repeat the same chain with explicit paths and hashes rather than reusing an old
  result. A reproducible run records its config, manifest, base/model/package
  hashes and tool versions.
- The external Python workflow is a bounded CPU FP32 example with a reused frozen
  encoder, not a general Python training API or arbitrary checkpoint converter. Its
  receipt cannot be used to resume Rust training or recover a PyTorch optimizer in
  Rust.
- There is no quality threshold or gain claim. A valid model can score worse than
  its baseline or its original weights. Validation metrics are selected on
  validation data; a sealed test result is a separate estimate and cannot inform
  checkpoint or threshold choices.
- The dataset split is fixed and has prior-exposure limitations; results describe
  this workflow on that subset, not population accuracy or retention across tasks.
- GPU training, other platforms and official Cactus runtime parity are outside this
  workflow. Read [known limitations](../reference/LIMITATIONS.md) before relying on
  any number.
