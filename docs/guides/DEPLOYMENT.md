# Deployment guide

An exported package runs without Paramend. This guide explains what is inside it, what it
guarantees, and what it does not.

## Two artifacts, one deployment

A trained run produces two files and a selection receipt; only the weights are deployable:

| File | Contains | Purpose |
|---|---|---|
| `weights-step<NNNNNN>.safetensors` | The trained subset only: 18 neck/head tensors for `frozen-encoder`, plus selected encoder tensors for `selective-encoder` and any region-classifier tensors | Deployable weights |
| `state-step<NNNNNN>.json` | Optimizer, scheduler, RNG, progress, identity, absolute weights path | Resume |
| `state-step<NNNNNN>.selection.json` | Validation selection receipt for that boundary | Resume selection lineage |

The weights file cannot be loaded on its own, because it deliberately omits the frozen encoder
tensors. Export composes it onto the base checkpoint.

## Composition and checkpoints without a training state

For a Rust lifecycle run, export the selected subset with its training state:

```bash
paramend export --export-binary tools/onnx-export/target/release/onnx-export \
    --model run/checkpoints/weights-step000750.safetensors \
    --training-state run/checkpoints/state-step000750.json \
    --base-checkpoint mirage.safetensors \
    --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
    --image reference.png \
    --precision fp32 \
    --output deployment
```

`--training-state` requires `--base-checkpoint`: the exporter checks that the state identifies
`--model`, that the base hash is the state's starting checkpoint hash, and that the state's
trainable-subset identity matches. It adds a `training` block to `manifest.json`. Class-aware
(region-v2) export requires `--training-state` to preserve class identities and emits
`classifier.onnx`, `specialization.json` and `classes.json`. `--operating-point` applies to a
class-aware run only; a localization package has no class table, and passing the flag is refused
rather than ignored.

Export without `--training-state` is the supported path for checkpoints that have no Rust
`TrainingState`:

- A canonical base checkpoint passed directly as `--model` builds a baseline package with no
  composition block.
- A full composed checkpoint passed as `--model` builds an adapted package directly.
- An 18-tensor or subset weights file passed as `--model` with `--base-checkpoint` and
  `--base-sha256` composes onto the base. The exporter substitutes matching named tensors from
  `--model`, inherits every other base tensor, and writes `composed_checkpoint.safetensors` into
  the package. It also records a `composition` block in `manifest.json` with base/trained/composed
  paths and hashes, substituted and inherited counts, and substituted names. A supplied
  `--base-sha256` mismatch fails closed, and `--base-sha256` without `--base-checkpoint` is
  refused. Only the two versioned region-v2 classifier tensors may be added beyond the base
  inventory.

```bash
paramend export --export-binary tools/onnx-export/target/release/onnx-export \
    --model /path/to/external-run/weights-step000060.safetensors \
    --base-checkpoint /path/to/mirage.safetensors \
    --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
    --image /path/to/reference.png --canvas 64 --precision fp32 \
    --output deployment
```

External Python training produces trained weights and an explicit external-training receipt, not
a Rust `TrainingState`. Its package manifest therefore has the `composition` block and no
`training` block; do not invent a training state to fill one. The package's `verify.py` compares
every exported initializer against the packaged composed checkpoint, so weight provenance is
established without needing the base or trained file beside the package.

Composition keeps the two graphs on one checkpoint: `neck_head.onnx` carries the trained
neck/head values, and for `selective-encoder` the encoder graph carries the correspondingly
adapted encoder values. `verify.py` checks weight provenance and activation consistency, which
catches a silent composition change that a metric might miss.

## What is in the package

```
deployment/
  encoder.onnx                        image + 5 scale masks -> E, S16, S8
  neck_head.onnx                      E, S16, S8 + 2 masks  -> dense features, raw head
  classifier.onnx                     region classifier, class-aware export only
  specialization.json                 classifier contract, class-aware export only
  classes.json                        class mapping, class-aware export only
  composed_checkpoint.safetensors     composed model, when --base-checkpoint was used
  manifest.json                       what was exported, from what, with which hashes
  preprocessing.json                  letterbox geometry, normalisation, canvas
  postprocessing.json                 decode, peaks, confidence, NMS, caps
  labels.json                         raw channel semantics and class table
  hashes.json                         per-artifact digests
  README.md                           package usage summary
  verify.py                           independent verification
  infer.py                            independent named-prediction runner
  LICENSE                             original Paramend MIT licence
  THIRD_PARTY_NOTICES.md              third-party notices and modification record
  LICENSES/Apache-2.0.txt             Oasis-derived operation notice and licence
  LICENSES/Pillow-MIT-CMU.txt         verifier resampler notice
  LICENSES/                           remaining product notice/licence copies
  native_reference.json               this crate's own output on the reference image
  native-E.bin                        frozen encoder feature E, little-endian f32
  native-S16.bin                      frozen encoder feature S16, little-endian f32
  native-S8.bin                       frozen encoder feature S8, little-endian f32
  native-dense.bin                    dense neck output, little-endian f32
  native-raw.bin                      raw detection output, little-endian f32
  <reference-image-name>              copy of the --image file
  _neck_export_raw/
    neck_head.onnx                    raw emitter model copy
    neck_head.onnx.manifest.json      raw emitter manifest
    neck_head.onnx.fixture.json       raw emitter fixture
```

Everything a consumer needs to interpret the model is in the package, and `hashes.json` covers
every file except itself. Nothing in it imports this crate. `verify.py` and `README.md` are
required by the verifier; keep outputs such as `verification.json` outside the package or name a
new path with `--json`.

## Preprocessing contract

The graphs expect a canvas produced by exactly this procedure, and `preprocessing.json` states it:

1. Scale the image by `min(canvas/width, canvas/height)`, the same factor on both axes.
2. Place the result at the **top-left** corner.
3. Pad the remainder with zeros. The padding is not centred.

Because padding is top-left and isotropic, the inverse map from canvas coordinates to original
pixels is a **scale and an offset**, not a scale alone. Getting this wrong shifts every box by the
pad amount — a plausible-looking result that is silently wrong, which is why the geometry is
carried by the value that produced it inside the library.

`verify.py` checks the preprocessing arm first and reports whether it is bit-exact.

## Postprocessing contract

The raw head emits `[1, H, W, 10]` in NHWC layout at stride 8. There are two kinds, object and
text, with five channels each in interleaved order: the two centre logits first, then width and
height per kind, then centre offsets per kind. `labels.json` states the exact channel mapping,
candidate caps and class table; `postprocessing.json` states the box decode. `postprocessing.json`
records the sigmoid score, 3x3 local-maximum rule, historical confidence threshold (0.3, a
selection parameter rather than a tuned operating point), box decode, greedy per-kind NMS at IoU
0.5, and the 64/32 candidate caps. The ONNX graphs emit raw logits and regression values;
decoding and selection happen outside the graphs.

For class-aware detection, the emitted confidence is **objectness times the maximum class
probability**. The package records both factors separately so a consumer can apply its own
policy.

## Numerical verification

```bash
python3 deployment/verify.py --negative-control \
    --json /path/outside/package/verification.json
```

`verify.py --negative-control` checks preprocessing identity, weight provenance, intermediate and
final tolerances, and runs three arms: a corrupted initializer and a wrong preprocessing scale
must fail, and the unmodified package must pass. If a control fails to fire, the verification is
not evidence and the script exits non-zero. `verify.py` checks one reference image; it is not a
split metric.

**Precision honesty.** Comparison bounds are declared as absolute and relative tolerances, and a
result outside them fails rather than warns. Diagnostics that fail are reported rather than
silently relaxed.

## Full-split ONNX evaluation

`tools/onnx-export/evaluate.py` evaluates a verified deployment package over a whole declared
train or validation split. It is separate from `verify.py` (single-image parity and negative
controls) and `infer.py` (single-image named predictions):

```bash
python3 tools/onnx-export/evaluate.py /path/to/package \
    --dataset-root /path/to/data \
    --manifest /path/to/data/manifest.json \
    --manifest-sha256 <manifest-sha256> \
    --split validation \
    --canvas 64 --confidence 0.0 --nms-iou 0.5 \
    --output /path/to/new/onnx-evaluation.json
```

The evaluator loads the package's own `verify.py`, checks the required package files and
`hashes.json` self-consistency, checks manifest/preprocessing/postprocessing/labels schema and
canvas agreement, and checks the graph hashes against `manifest.json`. It checks the dataset
manifest SHA-256, validates the manifest metadata rules (including refusing groups or image
hashes crossing splits), checks each selected image's SHA-256 and dimensions, and decodes PNG
input through the package's `verify.py`. Only `train` and `validation` are admitted; a sealed
`test` split is refused and its image files are never opened. The output path is new and must
lie outside the package; an optional `--expected-package-digest` pins `hashes.json`'s
`package_digest`.

Execution uses ONNX Runtime CPU FP32 with `CPUExecutionProvider`, `ORT_DISABLE_ALL`, one intra-op
and one inter-op thread, sequential execution and deterministic compute when available, after
`onnx.checker.check_model(..., full_check=True)` on both graphs. Preprocessing uses the package's
`verify.py` letterbox and five scale masks and checks its geometry against the native frame. The
policy is the aligned `valid-object` policy: `task = "object"`, `decoder = "valid"`, canvas
64/128/256/512 and finite confidence/NMS values; the default confidence 0.0 preserves the
complete AP ranking, and `--max-predictions` is an optional post-NMS cap. Decoding matches
maintained `detection::decode_objects` plus the `deployment_eval` padding and degenerate-box
filters: sigmoid on the object centre channel, 3x3 local peaks, 64-candidate cap, score ordering,
greedy NMS, original-pixel box restoration and the optional cap.

The summary JSON has `schema_version`, `kind`, `scope`, `policy`, `runtime` (tooling and session
options), `package` (hashes, checkpoint and composition identity), `dataset` (metadata, manifest
hash and split), `image_count`, `images` (per-image `boxes`, canvas predictions, `raw_shape`,
`raw_sha256`, feature shapes, `mean_image_ap50`, `proposal_metrics`), `per_parent`,
`mean_image_ap50`, `proposal_metrics`, `seconds` and `limits`. `proposal_metrics` is the
maintained `detection_metrics` (101-point precision envelope, one-to-one greedy matching,
AP50/AP75, operating points at 0.05/0.3/0.5, proposal recall@k), reported alongside the
historical per-image 11-point `mean_image_ap50` at confidence >= 0.05. The output states its
limits explicitly:
ONNX Runtime CPU FP32 arithmetic is numerically close to, not bit-identical with, the native
Burn/NdArray forward pass; this is a two-graph package with documented glue, not one merged
model; it evaluates valid-object object localization only, not OCR/text or segmentation; no
sealed-test or official-runtime claim is made; and metrics describe the fixed
dataset/checkpoint/policy rather than task-quality gain.

## F16-stored native detection checkpoints

The native encoder and neck/head safetensors loaders accept stored tensors as `F32` (read
verbatim) or IEEE binary16 `F16` (widened to `F32` at load). Arithmetic and activations stay
FP32; this is storage-only. Non-finite F16 values (infinity or NaN) are refused with the element
and bit pattern, and `BF16`, `F64` and every other stored dtype are refused; missing tensors,
wrong shapes and non-finite values fail closed.

The verified native consumers are `paramend infer --model ...` and `deployment_eval` dense
sources using the encoder and neck/head loaders. This path is not exported to ONNX (the ONNX
exporter requires `F32` tensors), is not an original-format compact archive, and is not full
perception: other component loaders, exporters and the training-state/weight loaders are
unchanged and expect `F32`. Converting F32 tensor payloads to F16 roughly halves their stored
size, minus container overhead; it is not smaller than the original compact archive.

## Portability

| Dimension | Verified | Notes |
|---|---|---|
| Platform | x86-64 Linux and Apple Silicon macOS | Native CPU workflows at `151f9eb` |
| Runtime | ONNX Runtime, CPU | Batch 1 |
| Precision | FP32 | ONNX export/runtime only; F16, BF16 and every integer export precision are refused |
| Canvas | 64, 128, 256, 512 | 128 is the verified detection canvas |

A request for an unsupported export precision or canvas is refused with a message naming what
is supported. There is no silent fallback: a package that quietly ran at a different precision
would make its own parity evidence meaningless. F16-stored native checkpoints are a separate
native loader path (see above); they are not exported to ONNX.

## Reproducibility

Re-exporting from the same inputs produces **byte-identical** `encoder.onnx`, `neck_head.onnx`,
`classifier.onnx` and `composed_checkpoint.safetensors` (sorted, flat metadata headers).

`package_digest` can differ between exports because `manifest.json` records the input paths and
`_neck_export_raw/neck_head.onnx.manifest.json` records `generated_at_unix` and its source path.
Compare **artifact hashes** (graphs and composed checkpoint), not the package digest, when testing
reproducibility.

## Using the package without Python

`verify.py` and `infer.py` are convenient, not mandatory. Any ONNX Runtime can load the graphs:

```rust
// Pseudocode: the exact API depends on your ONNX Runtime binding.
let encoder = session("encoder.onnx")?;
let neck_head = session("neck_head.onnx")?;
let preprocessed = letterbox(rgb, width, height, canvas);   // per preprocessing.json
let (e, s16, s8) = encoder.run([image, mask_2, mask_4, mask_8, mask_16, mask_32])?;
let (dense, raw) = neck_head.run([e, s16, s8, mask16, mask8])?;
let boxes = decode(raw, &postprocessing);                    // per postprocessing.json
```

The two-graph split is a deliberate shape: the encoder is the expensive part and is shared, so a
consumer can cache `E, S16, S8` per image and re-run only the cheap second graph when the
postprocessing policy changes.

## Before you claim anything

Read [known limitations](../reference/LIMITATIONS.md). The short version: this package
reproduces a model on one platform at one precision, which is a statement about reproduction,
not about accuracy. Validation metrics are selected on validation data and a fresh test split
can differ materially; quote test numbers when estimating performance.

## OCR deployment

OCR has a native composed package and a three-graph FP32 ONNX route. The latter adds a static reader graph and an independent crop/window/CTC runner. See [OCR](OCR.md). Exporting the detection head alone is not OCR deployment.

## Complete OCR pixel contract

The complete OCR runner accepts ordinary supported images. Rust `image` 0.25.10
uses `zune-jpeg` 0.5.15; Pillow uses its recorded JPEG library. Both retain stored
raster orientation in this workflow. Neither applies EXIF rotation automatically.
JPEG decoders can produce different RGB values even with correct channel order.
The conformance suite measures the resulting activation, box and string changes.

For exact component comparisons or an application with its own decoder, pass
packed, interleaved RGB8 in row-major order. The Rust library accepts these bytes
directly. The independent runner accepts:

```bash
python3 tools/onnx-export/infer_ocr.py OCR_PACKAGE pixels.rgb \
  --raw-rgb WIDTH HEIGHT --threads 1 --confidence 0.2 --output text.json
```

`decode_rgb INPUT pixels.rgb` emits native pixels and a JSON dimension record.
It also still supports lossless PNG output. This shared decoded-pixel interface
is optional; ordinary JPEG remains supported with decoder-specific output.
Raw input requires exact `width * height * 3` bytes, positive dimensions no larger
than 16,384 per side and at most 64 million pixels. Channel order is the caller's
responsibility. Different RGB buffers are not a model parity test.
