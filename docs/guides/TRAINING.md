# Training guide

This guide covers the supported training path in detail: the config, the two encoder strategies,
the manifest format, checkpointing and resume, evaluation, and the errors worth recognising.

## Preparing a manifest

A manifest is one JSON file describing every image, its boxes, its split and its grouping. Paths
inside it are relative to `dataset_root`, and absolute paths, parent traversal and symlinks
escaping that root are refused.

```json
{
  "dataset_id": "my-localization-data-v1",
  "source": "How I obtained and annotated these images",
  "license": "My permitted use and attribution",
  "records": [
    {
      "id": "image-001",
      "image": "images/image-001.png",
      "sha256": "<64 lowercase hex digits from the file>",
      "width": 640,
      "height": 480,
      "split": "train",
      "group": "capture-session-001",
      "boxes": [[100, 80, 250, 300]]
    }
  ]
}
```

Three rules matter more than they look:

**Boxes are half-open in original-image pixels.** `[xmin, ymin, xmax, ymax]` where `xmax` and
`ymax` are exclusive. A box that touches the right edge exactly is `[.., width]`, and a box with
`xmax == xmin` is an error rather than an empty region.

**`group` is what prevents a leak.** Every image from one capture session, one subject, or one
duplicate family shares a group, and no group may appear on both sides of a split. Exact image
hashes do not catch a re-encoded duplicate; groups do, if you set them honestly.

**`sha256` is the hash of the file.** Re-saving a PNG changes it even if the pixels are
identical. Regenerate the manifest with the tooling rather than editing the hash.

At least one `validation` record is required. A manifest with no validation split cannot select
an operating point, so it is refused.

## The config

Every field, its accepted values and what it does:

| Field | Accepted | Meaning |
|---|---|---|
| `task` | `localization`, `object-localization`, `detection`, `text-localization`, `text-recognition` | Class-agnostic boxes, class-aware detection, or text/reader tasks |
| `checkpoint_format` | `fp32` (default), `compact` | Source checkpoint format; compact source requires `frozen-encoder` and a localization task |
| `strategy` | `frozen-encoder`, `selective-encoder` | See below; frozen is the default |
| `backend` | `cpu` | GPU training is not supported |
| `checkpoint` | path | Base Mirage checkpoint or canonical compact archive |
| `checkpoint_sha256` | hex | Required; checked when training starts. `--validate-only` does not read the checkpoint, so verify it independently |
| `dataset_root` | path | Root every manifest image path resolves against |
| `manifest` | path | The manifest file |
| `classes` | list of names | Required for `detection`; index order is the label order |
| `train_split` / `validation_split` | names | Must exist in the manifest; distinct and never `test` |
| `output` | path | Must not exist yet |
| `canvas` | 64, 128, 256, 512 | Model input side. 128 is the verified detection canvas; reader training requires 320 |
| `batch_size` | 1 | The reference path is batch-one; batching is a separate composition |
| `optimizer` | `adamw` | Only AdamW is supported for image training |
| `learning_rate` | float | Head learning rate |
| `encoder_learning_rate` | float | Selective only; must be below `learning_rate` |
| `weight_decay` | float | Decoupled decay |
| `max_steps` | integer | Total optimizer updates |
| `eval_interval` | integer | Evaluate every N updates; also sets how many checkpoints can be selected from |
| `seed` | integer | Same seed reproduces the same order and initialisation |
| `adaptation` | table | Selective only; `groups = ["attention_last"]` |
| `resume` | path | Resume exactly from a saved state file |
| `decoder` | `reference` (default) or `valid-object` for localization; `valid-object` required for `detection`; `valid-text` / `ctc-greedy` for text tasks | Which decode variant scores the raw head |
| `primary_metric` | `validation_loss`, `dataset_ap50`, `proposal_ap50`, `class_aware_ap50`, `recognition_cer` | What checkpoint selection uses; validation only |
| `confidence` | 0..1 | Threshold used when writing predictions |
| `nms_iou` | 0..1 | Suppression threshold |

An unknown field is an error, not a warning. Unknown keys are refused. This TOML schema has no `schema_version` key.

**Decoder choice.** Localization defaults to `decoder = "reference"`, the historical decode.
`task = "detection"` requires `valid-object`; `text-localization` requires `valid-text`; and
`text-recognition` requires `ctc-greedy`. `valid-object` masks the valid stride-8 extent, drops
padding and degenerate restored boxes, and is the object policy used by `deployment_eval`, the
ONNX full-split evaluator and compact evaluation. Use `valid-object` for localization when you
want training evaluation and deployment evaluation to share that policy. The declaration changes
the lifecycle scope and identity: only the exact historical default (`localization`, empty
classes, `reference`, `validation_loss`, confidence 0.05, NMS 0.5) keeps the legacy scope string;
any other declaration records decoder and selection settings in the scope, and resume checks it.

## Frozen versus selective

`frozen-encoder` trains the 18 neck and head tensors and holds the 417 encoder tensors fixed.
`selective-encoder` additionally runs the encoder inside the autodiff graph for one named group:

| Group | Encoder parameters | What it covers |
|---|---:|---|
| `body_last` | 117,248 | The last body block |
| `attention_last` | 479,809 | The last attention block |
| `late` | 597,057 | Both of the above |
| `attention` | 5,760,268 | The whole attention stack |

**Frozen is the documented default, and the recommendation is not a formality.** On the measured
protocol, selective adaptation at 3000 updates produced a class AP50 seed mean of 0.59620
(SD 0.03919) against a matched frozen control's 0.59342 (SD 0.01656): a difference of +0.0028
with 2.4 times the spread. The AP75 seed mean favoured selective by +0.049, but with three seeds
per arm that is not statistically significant, and selective used about seven times the peak
memory. Treat it as verified engineering with an unsettled quality question, not as an upgrade.

Inspect what a config would actually train before spending compute:

```bash
paramend adaptation train.toml
```

This resolves the group names against the checkpoint's parameter inventory and prints the
trainable and frozen counts. An unknown, duplicate or empty group is refused with the valid list.

## Frozen-feature reuse

A process-local cache can reuse the frozen encoder's letterboxed frame and its
`E`, `S16` and `S8` features during training. The cache is bounded and local:

- It is valid only for one process, one checkpoint hash, one canvas and one manifest. A new run
  rebuilds it; there is no cross-run disk cache and no stale-feature path.
- `selective-encoder` never builds it because encoder weights move every step.
- Augmentation or changing inputs are not supported by this path; the manifest image is fixed.
- Records whose features would exceed the budget are recomputed rather than retained.
- `PARAMEND_FEATURE_CACHE_MB` changes the budget (default 2048).
- `PARAMEND_DISABLE_FEATURE_CACHE=1` is the matched uncached control.
- `metrics.json` records `feature_cache` (`entries`, `bytes`, `hits`, `misses`,
  `uncached_records`).

The same metrics file separates parameter ownership: `trainable_tensor_names`,
`changed_trainable_names`, `unchanged_trainable_names`, `frozen_encoder_tensors`,
`frozen_encoder_parameters`, `execution_participation` and `compact_records_modified`. A tensor
can participate in the forward path and still receive no gradient; the frozen encoder is the
canonical example. Do not infer execution participation from the selected list alone.

### Worked detection workflow

```bash
# Inspect the resolved trainable and frozen sets before spending compute.
paramend adaptation examples/mirage-detection/train.toml

# Check the checkpoint hash independently; --validate-only checks config and data only.
sha256sum /data/mirage.safetensors

# Validate every image hash, box and split.
paramend train examples/mirage-detection/train.toml --validate-only

# Train 1000 updates (canonical example uses a local manifest).
paramend train /data/train.toml

# Evaluate the selected checkpoint in a fresh process.
paramend evaluate-detection /data/train.toml \
  --state /data/run/checkpoints/state-step001000.json --output /data/eval.json

# Compose the trained subset onto the base checkpoint. The package contains
# composed_checkpoint.safetensors (583 tensors), the two ONNX graphs and verify.py.
paramend export --export-binary tools/onnx-export/target/release/onnx-export \
  --model /data/run/checkpoints/weights-step001000.safetensors \
  --training-state /data/run/checkpoints/state-step001000.json \
  --base-checkpoint /data/mirage.safetensors \
  --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
  --image /data/example.png --canvas 64 --output /data/deployment

# Actual native inference from the composed checkpoint or an independent ONNX runtime.
paramend infer --model /data/deployment/composed_checkpoint.safetensors \
  --image /data/example.png --canvas 64 --confidence 0.3 --output /data/native.json
python3 /data/deployment/verify.py --negative-control --json /data/verification.json
```

`evaluate-detection` loads a Rust `TrainingState` and checks its weights, config, dataset and
scope identities. `paramend infer` is single-image inference. Checkpoints produced by the
external Python training example (18-tensor weights plus base composition, or a composed
checkpoint) carry an external-training receipt, not a Rust `TrainingState`: evaluate them
natively with `deployment_eval` dense evaluation or run `paramend infer` per image, and do not
fabricate a Rust state for them. For aligned deployment evaluation, declare
`decoder = "valid-object"` before training/export.

### Worked text-localization workflow

```bash
paramend train /data/text.toml                     # canvas 512, valid-text, frozen encoder
paramend evaluate-detection /data/text.toml \
  --state /data/text-run/checkpoints/state-step000240.json --output /data/text-eval.json
paramend package-ocr --config /data/text.toml \
  --state /data/text-run/checkpoints/state-step000240.json --output /data/text-package
paramend infer-ocr --package /data/text-package --image /data/text.png --output /data/text.json
```

## Checkpointing and resume

Each run writes a pair and a selection receipt every `eval_interval` and at the final step:

- `weights-step<NNNNNN>.safetensors` — the model only, no optimizer state. Its writer's signature
  has no optimizer argument, so state cannot leak into it.
- `state-step<NNNNNN>.json` — optimizer state, scheduler state, update index, RNG state, config
  digest, dataset hash and the source revision of the build that wrote it. It contains no model
  values, only the canonical hash and absolute path of the weights file, so keep the run
  directory intact for resume.
- `state-step<NNNNNN>.selection.json` — the validation selection receipt for that boundary.

Resume requires the same full training config (strategy, seed, budget, optimizer, learning
rates and adaptation settings), base checkpoint hash, canvas, frozen tensor hash and dataset
splits as the run that wrote the state. A mismatch is refused with both values, because a resume
that silently changed the setup would produce a trajectory that is neither run.

Verified exact: an uninterrupted ten-update run and a five-plus-five interrupted and reloaded
pair produce bit-identical weights, equal optimizer and RNG digests, and equal final
predictions.

```toml
resume = "/absolute/path/run-001/checkpoints/state-step000150.json"
output = "/absolute/path/run-002"
```

The output directory is still new. Resuming writes forward into a fresh directory so the
interrupted run remains intact.

## Evaluation

`evaluate-detection` reloads a saved Rust lifecycle checkpoint (state plus weights) in a fresh
process and scores the validation split. Use it to answer "is this the file I would deploy, and
what does it score" rather than trusting the training report, which was produced while the model
was in memory. An external checkpoint without a Rust `TrainingState` is evaluated with
`deployment_eval` dense or inspected with `paramend infer` instead.

`score-external` scores a genuinely new manifest once. It requires `--sealed-final` and records
both manifest hashes; it cannot select a checkpoint or tune a threshold. That restriction is the
whole value: a test split you can still tune against is not a test split.

`score-detection` scores a declared split without selection. Test requires `--sealed-final` too.

### What the metrics mean

- **Class AP50 / AP75** — per-class average precision at IoU 0.50 and 0.75, using 101-sample
  interpolation. Matching is per class; each truth box can be matched once.
- **Proposal AP** — class-agnostic, against any-class truth. It measures the detector alone,
  before the classifier has an opinion.
- **Proposal recall@k** — how often a truth box appears among the top k candidates.
- **Precision, recall, F1, FP/image** — at the selected operating point. FP/image is comparable
  across datasets of different sizes; the raw count is not.
- **GT accuracy, matched accuracy** — the region classifier on ground-truth boxes, and on matched
  proposals. These are different populations and are reported separately.

Ordering is global by score, with ties broken by image id then prediction index. That tie order
is documented and pinned by a test, because two reasonable implementations disagree otherwise.

## Operating points

```bash
paramend select-detection-threshold run-001 --output operating-point.json
```

For localization and detection lifecycle runs this reads `run-001/config.toml` and
`run-001/metrics.json`, loads the best validation state, and selects the threshold with maximum
validation micro F1 from `trained.dataset_metrics.operating_points`. Ties prefer higher
precision, then higher confidence; NMS is fixed. The artifact binds the weights and state
hashes, canvas, classes, validation split, manifest hash, chosen point and candidate points. It
never reads a test split.

The separate legacy `paramend threshold RUN --objective ...` command selects a binary
classifier threshold from saved `validation_predictions.json` / `predictions.json`. It requires
exactly two classes, supports objectives `max-f1`, `max-fbeta` (`--beta`),
`recall-at-precision` (`--min-precision`), `precision-at-recall` (`--min-recall`) and
`max-utility` (`--cost-fp`, `--cost-fn`), resolves ties to the lowest threshold, and records the
objective and zero-denominator handling in its artifact. It is not the localization lifecycle
selector.

## Common errors

**"checkpoint hash differs"** — the file is not the pinned revision, or it was modified. Check
`sha256sum` against `checkpoint_sha256`. Do not edit the hash to match the file.

**"group `X` is used on both sides of the split"** — a leak. Assign groups so related captures
share one, then re-split so no group crosses.

**"box exceeds its image"** — a coordinate convention error. Boxes are half-open and in
*original* pixels, not canvas pixels and not normalised.

**"output directory already exists"** — deliberate. Choose a new directory; an earlier run is
never overwritten.

**"resume state was written by a different strategy"** — the config changed. Resume must match
the run it continues.

**"encoder learning rate must be below the head learning rate"** — for `selective-encoder`. A
from-scratch head needs a larger step than inherited encoder features.

**Loss is exactly constant across updates** — the classic symptom of a detached graph. The CLI
trainer fails on a non-finite loss each step and requires every neck/head gradient to be present
with a finite norm, but it does not assert a non-zero gradient for every selected tensor. The
non-zero-gradient gate for selected tensors lives in the diagnostic examples (for example
`examples/selective_gradient.rs` and `examples/detection_probe.rs`). A saturated pretrained
attention gate may legitimately receive exactly zero gradient there; the gate reports it rather
than counting it as a pass.

See the [FAQ](FAQ.md) for more, including environment problems.

## OCR training

Text detector and bounded original-reader group training use the same optimizer, checkpoint and RNG lifecycle. See [OCR](OCR.md) for task masks, complete text annotations, short-line CTC constraints, exact resume and separate quality metrics.

## Validation identity and resume selection

`validation_loss` minimizes loss. `proposal_ap50` maximizes class-agnostic proposal
AP50. The legacy `dataset_ap50` selection key is an explicit alias for proposal AP;
the historical `dataset_ap50` log field still contains class-aware AP. Use canonical
`selection_metric` and `selection_value` for model selection. `class_aware_ap50`
requires detection labels. Missing and nonfinite metrics fail. Reader training
requires `recognition_cer` and minimizes validation character error rate.

Every new lifecycle checkpoint has a `.selection.json` receipt. Keep it with the
state and weights. Resume checks the boundary and earlier selected weights before
continuing. Ties retain the earlier checkpoint. A legacy checkpoint without this
receipt cannot establish its prior best and is rejected for training resume. Its
weights remain readable for independent evaluation and historical reproduction.

## Original compact source learning

`checkpoint_format = "compact"` selects the immutable original compact archive.
The default is `"fp32"`. The existing `checkpoint` and `checkpoint_sha256` fields
bind the actual source file. See [the compact config](../../examples/mirage-detection/train-compact.toml).

This option runs the maintained compact encoder with FP32 activations. It decodes
only the original 18 neck/head tensors into an FP32 trainable master. The upstream
encoder remains frozen. This is selected-head learning against actual compact
frozen features. It does not provide compact encoder backward or official KV8
training. Only `object-localization` and `text-localization`, with an empty class
list and `frozen-encoder`, are accepted. Unknown source formats and wrong archive
hashes fail before learning.

Each run keeps its own process-local feature cache. Its metrics identify source
format, source hash and canvas. Resume binds the source bytes, frozen tensor hash
and source-specific lifecycle scope. FP32 and compact source states cannot be
exchanged. Existing FP32 defaults retain their historical lifecycle scope.

```bash
paramend adaptation /data/train-compact.toml
paramend train /data/train-compact.toml --validate-only
paramend train /data/train-compact.toml
paramend evaluate-detection /data/train-compact.toml \
  --state /data/compact-run/checkpoints/state-step001000.json --output /data/eval.json
```

Export the selected master through the existing original-format exporter. The
codec origin must be the immutable original FP32 archive, even when learning used
compact starting weights. Do not pass the compact file as `--origin`.

```bash
python3 scripts/replace_compact_scale.py \
  --archive /data/mirage.cact --origin /data/mirage.safetensors \
  --selected /data/compact-run/checkpoints/weights-step001000.safetensors \
  --all-selected --output /data/candidate.cact --report /data/composition.json

paramend model-info --archive /data/candidate.cact \
  --original /data/mirage.cact --output /data/model-info.json
```

The compact-source `evaluate-detection` path does not score the candidate archive: it executes
the dense FP32 neck/head master from the state against the canonical packed encoder from the
immutable original archive. Evaluate the actual exported candidate archive with
`deployment_eval` using `source.kind = "compact"` and the composition receipt. Report continuous
dense-master, dense-master-with-packed-encoder (`evaluate-detection`), ONNX FP32 and actual
packed archive metrics as separate rows. The receipt records the changed records and the
exporter verifies that every unselected byte is unchanged; selected float records are rounded to
their original stored precision, and CQ records require the pinned `--reference` and a
zero-update control. See [the compact guide](COMPACT.md).

The FP32 ONNX and native OCR package commands reject compact-source states. Use
the original-format compact export path. Dense-master evaluation and final packed
quality are separate results. The source option is experimental; validation and quality evidence are separate from availability.

## Retention-aware multi-task experimentation

Use the existing supervision engine for scheduled or interleaved original tasks.
The [experiment guide](EXPERIMENTS.md) connects this path to the Rust HPO engine,
hard retention constraints, trial recovery, original-format export and actual
packed evaluation. It uses explicit task draws and capability-specific metrics.
It does not provide a second trainer or a combined intelligence score.

`supervision::Config.proposal_retention_weight` defaults to zero. A positive
value adds mean squared error between the student and immutable original Mirage
raw proposal outputs. It uses all ten original confidence/geometry channels on
valid stride-8 cells. Padding is excluded. The original teacher is detached.
Only training inputs participate. The teacher's behaviour is not ground truth.
This bounded option requires CPU detection/text learning on original neck/head
selections. Encoder training, column-masked updates and compact-derived starting
sources are not admitted by this new retention option.
