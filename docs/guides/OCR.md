# Train and deploy Mirage OCR

OCR uses the shared Mirage encoder and text detector. It crops the original RGB
image for recognition. The reader uses 48-pixel strips, 320-pixel windows and a
224-pixel step. It stitches retained frame paths before one CTC collapse.

## Data and annotations

Use real images with complete text boxes and transcriptions. The canonical
training manifest contains `dataset_id`, `source`, `license`, `records`, and
optional `class_names`. Each record contains `id`, relative `image`, SHA-256,
`width`, `height`, `split`, `group`, and `boxes`. Reader training also needs one
`transcriptions` entry per box. Boxes are half-open original pixels:
`[left, top, right, bottom]`. Paths and symlinks cannot leave `dataset_root`.

The OCR evaluation manifest uses `schema_version = 1`. Each record additionally
has `domain`, `complete`, and `regions`. A region has `box`, `text`, `polygon`
when available, and `ignore`. The benchmark refuses partial records or ignored
regions. Prepare annotation manifests yourself from an explicitly acquired
publisher dataset; no dataset preparation script is included. Training never
downloads data. Keep data outside Git and record source identity, license and
content checks. Use complete, legible images and preserve source polygons; do not
claim polygon-level quality from axis-aligned envelopes.

HierText annotations are CC BY-SA 4.0. Open Images supplies source images under
CC BY 2.0 and requires separate image provenance checks. Individual author
attribution is not supplied automatically. Do not redistribute a dataset or an
embedded-image report without checking those obligations. If you use GPL-licensed
screenshots as examples, do not assume the code's MIT license covers them.

## Train the text detector

Acquire the pinned Mirage checkpoint as described in Quickstart. Copy
`examples/mirage-ocr/text.toml` and set the model and dataset paths. Config paths
resolve relative to that file.

```bash
paramend train examples/mirage-ocr/text.toml --validate-only
paramend train examples/mirage-ocr/text.toml
```

`task = "text-localization"` supervises the text outputs only. Object annotations
are unknown. Their loss is zero. The encoder stays frozen. All 18 neck/head
tensors participate in the optimizer. Shared neck changes can alter object
predictions even when object output gradients are zero. Use zero weight decay
when checking isolation of unlabelled output columns.

For new object-only datasets, `task = "object-localization"` masks unknown text
outputs. Legacy `localization` and `detection` retain the old joint background
objective for checkpoint compatibility. A changed task/loss configuration cannot
resume an old optimizer state silently. Mixed complete/partial tasks and ignored
cells are not a supported training contract. Do not convert missing labels to
verified background.

The detector preserves Mirage's 32-text-proposal cap. A larger reader-region
limit does not remove that cap. Multiple targets can collide in one stride-8
cell. The existing deterministic nearest-centre assignment keeps one target.
Small and crowded text can therefore be lost before recognition.

## Adapt the reader

```bash
paramend train examples/mirage-ocr/reader.toml --validate-only
paramend train examples/mirage-ocr/reader.toml
paramend evaluate-recognition examples/mirage-ocr/reader.toml \
  --state runs/text-reader/checkpoints/state-step000100.json \
  --output reader-validation.json
```

`task = "text-recognition"` uses the original reader and CTC objective.
The default `reader_group = "output"` trains `reader/out/kernel` and
`reader/out/bias` (118,195 values). The other 28 reader tensors stay inherited.
Two bounded research groups are also available:

- `reader_group = "output-norm"` adds `reader/final_norm/scale` (118,579 values).
- `reader_group = "last-block"` also adds the original block-3 normalization,
  depthwise mixer and up/down projections (563,251 values).

These groups add no parameters. They do not train the visual encoder or dense
localization neck. Evaluation rejects a state from a different reader group.
The configured group is part of the recovery identity. The default group keeps
the older output-only model identity for existing checkpoints. Wider group
mechanics do not establish useful recognition gains. The existing
`with_projection_state`, `--reader-state` and native OCR package route accept
only the two output tensors. They reject a wider state. Use the verified
original-format compact exporter for these wider research groups; do not drop
the extra tensors or pass only their output projection as the wider model.

AdamW, clipping, RNG,
checkpoints, resume, dataset validation and model identity use the existing
training lifecycle. The input contract is one strip of width ≤320. Long strips
and impossible repeated-character alignments are excluded and counted. Empty
and unsupported transcriptions fail. A full long-line target is never assigned
to every overlapping window. Selection uses validation CER. The shared detector
config field `canvas = 320` records reader window width for this task.

Long-line inference is supported separately. The reference window function
retains its documented parity contract. Supported OCR inference completes the
missing tail at widths `321 + 224*k`. Unit tests check frame coverage through
4095 pixels. No other window geometry changes.

To resume, copy the original config, change `output`, and set `resume` to a saved
state JSON. Keep the budget, seed, data identity and optimizer settings unchanged.
Each segment selects its own best checkpoint. Compare states explicitly when
combining segments. Use `paramend report RUN` to regenerate a training report.

## Complete image inference

```bash
paramend infer-ocr --model /models/mirage.safetensors \
  --image screenshot.png --canvas 512 --confidence 0.3 --output original.json
paramend infer-ocr --config examples/mirage-ocr/text.toml \
  --state runs/text-detector/checkpoints/state-step000200.json \
  --image screenshot.png --confidence 0.2 --output specialized.json
```

Add `--reader-state PATH` only when a measured reader adaptation is selected.
Composition checks its base model, task, tensor names and shapes. The reader
adaptation in the measured pilot was not selected for automatic OCR.

Results contain source dimensions, base identity, specialization identities,
preprocessing identity, and regions with original-pixel `box_px`, `text`,
`detection_confidence` and `recognition_confidence`. Scores are uncalibrated.
Recognition score is the mean softmax probability of emitted character frames.
An empty transcription has score zero. Regions sort by top edge, then left edge.
This is deterministic geometric order, not line or paragraph reconstruction.

Rust callers use `ocr_pipeline::AutomaticOcr`, `OcrDocument`, `TextRegion`, and
`OcrPipeline`. Inference uses `NdArray<f32>` without an autodiff graph.

## Independent evaluation

Omit config/state to measure the pretrained detector. Add `--reader-state` to
measure a trained reader. Test requires `--sealed-final`. Freeze checkpoint and
threshold choices first. Evaluate the selected model once. The benchmark refuses
to overwrite predictions and refuses mismatched detector/base/canvas identities.

Strict CER uses Unicode scalar edit distance. WER uses whitespace tokens. Case,
punctuation and Unicode representation remain unchanged. Case-folded whitespace
comparisons are separate. Box matching is one-to-one, score ordered, at IoU 0.5.
Missed words add deletion errors; unmatched predictions add insertion errors.
Text spotting requires localization plus exact transcription. Never calculate
full OCR quality from detected crops alone.

## Deployment

```bash
paramend package-ocr --config examples/mirage-ocr/text.toml \
  --state runs/text-detector/checkpoints/state-step000200.json --output ocr-native
paramend infer-ocr --package ocr-native --image screenshot.png \
  --confidence 0.2 --output native.json
paramend export --export-binary tools/onnx-export/target/release/onnx-export --model ocr-native/model.safetensors --canvas 512 \
  --image screenshot.png --output ocr-onnx
python3 tools/onnx-export/export_reader.py ocr-native/model.safetensors ocr-onnx
python3 tools/onnx-export/infer_ocr.py ocr-onnx screenshot.png \
  --confidence 0.2 --output independent.json
```

Build the existing Rust exporter first, as described in Deployment. Install the
Python dependencies from `tools/onnx-export/requirements-ocr.txt`. The static reader
exporter adds standard ONNX operators; it does not rewrite the encoder exporter.
The reader graph is fixed at batch 1, height 48, width 320, FP32, without activation
quantization. All three graphs and the Python runner execute without Rust or the
training source. The native package embeds all inherited and trained weights;
keep the required third-party model license notices with any redistribution.

`ocr_reader_check` emits native input/logit references for the separate
`tools/onnx-export/verify_ocr.py` checker. The checker tests crop pixels, logits,
CTC, final boxes and transcriptions, plus altered weights, normalization,
vocabulary and crop controls. Full-image matching can differ near numerical
boundaries; inspect the verification record rather than assuming string parity.

Exact cross-runtime parity requires identical decoded RGB pixels. Rust and
Pillow JPEG decoders can differ in channel values, so compare lossless PNGs made
from the same native RGB pixels for component parity. The independent runner
still accepts JPEG; its quality must be measured separately.
`decode_rgb INPUT OUTPUT.png` is a Rust example for this component comparison.
It is not required to execute an exported package on ordinary images.

## CPU reader numeric option

`paramend infer-ocr --flush-reader-subnormals` and
`AutomaticOcr::with_reader_subnormals_flushed` replace only nonzero subnormal FP32
reader weights with zero at initialization. Subnormals have magnitude below
`f32::MIN_POSITIVE`. The pinned reader contains 960,768 of them. They caused a
large measured CPU arithmetic cost. Normal weights and signed zeros stay exact.
Training, checkpoint files and global floating-point settings stay unchanged.
The default remains the original numeric path. The output preprocessing identity
records the transformation; model hashes identify the unchanged source bytes.

This is an opt-in inference option; it does not guarantee parity for every model
adaptation or input. Keep an unchanged reference when using a new reader.
`OcrPipeline::with_subnormal_weights_flushed` also returns the changed scalar
count and rejects autodiff backends. It is an inference option, not a new
training objective or a low-bit model.

The independent runner has the same opt-in flag. It transforms reader initializer
values in memory after validating the original package hashes. It records the
transformation in result metadata. It does not change global runtime FP32 modes.

## Recognition crop padding

`paramend infer-ocr --crop-padding 0.1` and
`AutomaticOcr::with_crop_padding(0.1)` expand each crop edge by 10% of the detected
box width or height. Expanded crops are clipped to source image bounds. Detection
boxes and box metrics keep the original coordinates. The output preprocessing
identity records the fraction. The accepted fraction is 0 through 0.25; the
default is zero. Reader resizing and CTC window contracts stay unchanged.

A positive fraction is opt-in and was evaluated on bounded scene data only.
Background and adjacent text can hurt other domains. Do not make this a universal
screenshot default; validate it on your own data against an unchanged reference.
