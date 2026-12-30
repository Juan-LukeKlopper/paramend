# Quickstart

This walks the supported path from a clean checkout to a model that runs in another process.
Every command below is one you can paste; the placeholders are the only things to change.

## What you need

| Requirement | Why |
|---|---|
| Rust 1.97.1 | Pinned by `rust-toolchain.toml`; checks are run with it |
| x86-64 Linux and Apple Silicon macOS | Native CPU builds at `151f9eb` |
| ~2 GB RAM and ~3 GB disk | Build output, plus a 216 MB checkpoint |
| The Mirage checkpoint | Apache-2.0, fetched explicitly, never redistributed here |
| Your images and annotations | PNG or JPEG; nothing is downloaded for you |

## 1. Build

```bash
git clone <repo> paramend    # or unpack your source archive
cd paramend
cargo build --release --bin paramend
```

`cargo build` at the workspace root builds the library and the `paramend` binary. It does **not**
build the exporter: that is a separate package, and you build it only when you need to export.

```bash
cargo build --release --manifest-path tools/onnx-export/Cargo.toml
```

## 2. Get the checkpoint

```bash
python3 scripts/fetch_mirage.py safetensors /absolute/path/mirage.safetensors
```

The script downloads from the pinned revision and verifies the SHA-256
`6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd`. A mismatch fails before
anything is written. Review the model card first: the weights are Apache-2.0 and are not
included in any Paramend source release.

If you want the **compact** workflow instead of the FP32 one, acquire the original archive from
the same pinned revision:

```bash
python3 scripts/fetch_mirage.py cact /absolute/path/mirage.cact
```

That file is 21,611,043 bytes and must hash to
`4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237`. It is the deployment
origin, and it is a different artifact from the checkpoint, not a compressed copy of one you
produce yourself. [The compact guide](COMPACT.md) covers training and exporting against it.

Training itself never touches the network.

## 3. Write a config

Copy the shipped example and edit the paths:

```bash
cp examples/mirage-detection/train.toml /path/to/train.toml
```

```toml
task = "localization"
strategy = "frozen-encoder"
backend = "cpu"
checkpoint = "/absolute/path/mirage.safetensors"
checkpoint_sha256 = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"
dataset_root = "/absolute/path/my-data"
manifest = "/absolute/path/my-data/manifest.json"
train_split = "train"
validation_split = "validation"
output = "/absolute/path/run-001"
canvas = 64
batch_size = 1
optimizer = "adamw"
learning_rate = 0.001
weight_decay = 0.0001
max_steps = 300
eval_interval = 50
seed = 11
```

Relative paths resolve against **the config file**, not your shell's working directory. That
makes a config portable between machines and makes a config-in-a-repo work from anywhere.

`output` must be a directory that does not exist yet. Paramend will not write into an existing
run: a second run is a second directory, so an earlier result cannot be silently overwritten.

## 4. Validate before spending compute

`--validate-only` does not open the checkpoint. Check the checkpoint hash first, then validate
the configuration and dataset:

```bash
sha256sum /absolute/path/mirage.safetensors
# expected: 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd
./target/release/paramend train /path/to/train.toml --validate-only
```

This checks, and names the first thing that is wrong:

- the configuration keys and each supported value;
- the adaptation declaration and its resolved trainable/frozen counts;
- every image's hash, decode, width and height in the declared `train_split` and
  `validation_split`;
- every box's bounds against its image dimensions;
- that no `group` and no image hash crosses splits.

The real `paramend train` run checks the checkpoint file's SHA-256 against `checkpoint_sha256`
before any update, so a mismatch is refused rather than trained on. A typical first failure is
an image hash mismatch, because the manifest records the SHA-256 of the **file** and an image
re-encoded by another tool has a different one. Regenerate the manifest rather than editing the
hash.

## 5. Train

```bash
./target/release/paramend train /path/to/train.toml
```

You get a new run directory:

```
run-001/
  config.toml                 # the config as it was written
  manifest.json               # dataset manifest used by the run
  adaptation.json             # resolved strategy, groups and ownership
  provenance.json             # source, dataset, base hash, feature source, backend
  predictions/
    original.json             # validation predictions before training
    baseline.json             # nearest-neighbour baseline predictions
    trained.json              # validation predictions of the selected checkpoint
  history.jsonl               # one line per recorded update
  checkpoints/
    weights-step<NNNNNN>.safetensors        # deployable weights only
    state-step<NNNNNN>.json                 # resumable state, no model values
    state-step<NNNNNN>.selection.json       # validation selection receipt for that boundary
  metrics.json                # metrics, ownership, feature cache, selection, export status
  report.html                 # portable, opens offline
```

Checkpoints and their selection receipts are written every `eval_interval` and at the final
step. A few hundred updates at canvas 64 on CPU is a short local run; the exact time depends on
your machine. The run prints one progress line per evaluation interval, and `history.jsonl`
records per-update loss, gradient/update norms and elapsed seconds.

Open `report.html` in a browser. It is a single file with the images embedded, so it can be sent
to somebody who does not have the dataset.

## 6. Evaluate the checkpoint you would ship

```bash
./target/release/paramend evaluate-detection /path/to/train.toml \
    --state /path/to/run-001/checkpoints/state-step000300.json \
    --output /path/to/evaluation.json
```

This runs in a fresh process, reloads the checkpoint from disk, and re-scores the validation
split. If the number differs from the training report, the difference is real and worth
understanding before you deploy anything.

## 7. Fix the operating point on validation

```bash
./target/release/paramend select-detection-threshold /path/to/run-001 \
    --output /path/to/operating-point.json
```

This reads `run-001/config.toml` and `run-001/metrics.json`, loads the best validation state,
and chooses the operating point with maximum validation micro F1 from the recorded operating
points. Ties prefer precision, then higher confidence; NMS is fixed. It has no objective flags
and does not read a test split. The artifact binds the weights and state hashes, canvas,
classes, validation split, manifest hash, chosen point and candidate points.

The separate legacy `paramend threshold` command is a binary-classifier-only selector over
`validation_predictions.json` with explicit objective flags; it is not the localization
lifecycle selector.

## 8. Export

```bash
./target/release/paramend export --export-binary tools/onnx-export/target/release/onnx-export \
    --model /path/to/run-001/checkpoints/weights-step000300.safetensors \
    --training-state /path/to/run-001/checkpoints/state-step000300.json \
    --base-checkpoint /absolute/path/mirage.safetensors \
    --base-sha256 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd \
    --image /path/to/reference.png \
    --precision fp32 \
    --output /path/to/deployment
```

`--image` has no default on purpose. The package records the model's own output on that exact
image so an independent runtime can be checked against it, and a default that did not exist on
your machine would be a worse answer than a requirement. If the weights came from the external
Python example rather than a Rust `TrainingState`, omit `--training-state` and pass
`--base-checkpoint` with `--base-sha256` for composition; see the [deployment guide](DEPLOYMENT.md).

## 9. Verify it independently

```bash
python3 -m pip install numpy onnx onnxruntime
python3 /path/to/deployment/verify.py --negative-control \
    --json /path/to/verification.json
```

A passing run prints the encoder activation difference, the final decoded IoU, and the verdict
from both error controls. A control that fails to fire is a failure of the check, not a pass: it
means the comparison would not have caught an error.

```bash
python3 /path/to/deployment/infer.py /path/to/deployment /path/to/image.png \
    --output /path/to/predictions.json
```

These two scripts use ONNX Runtime. They do not import this crate and they do not need it
installed, which is the point of the exercise.

## 10. Stop and resume

A run that is interrupted can be continued exactly. Stop at an absolute update with
`--stop-after`, then resume from the state file it wrote:

```bash
# 1. Stop at update 20. The config is unchanged.
./target/release/paramend train /path/to/train.toml --stop-after 20

# 2. Resume the SAME config to its declared max_steps, writing into a new directory.
cp /path/to/train.toml /path/to/train-resume.toml
#   edit only `output = "/path/to/run-resumed"`, then append:
echo 'resume = "/path/to/run-001/checkpoints/state-step000020.json"' \
  >> /path/to/train-resume.toml

./target/release/paramend train /path/to/train-resume.toml
```

Resume requires the **same** config (strategy, seed, budget, optimizer, learning rates and
adaptation settings), base checkpoint hash, canvas, frozen tensor hash and dataset splits as
the run that wrote the state; a mismatch is refused with both values rather than silently
producing a trajectory that is neither run. Only the output directory is new. The state records
the absolute path of its weights file, so keep the original run directory intact.

Stop and resume behavior is covered by the resume checks; validate it on your own
configuration before relying on a long run.

## 11. Use the model from Rust or Python

- **Rust:** depend on `paramend` with `default-features = false` and call the
  training/evaluation API. See [DEVELOPER_API](../reference/DEVELOPER_API.md).
- **Python:** build `tools/pybind` for tensor inspection, or write a compatible
  checkpoint/annotation from Python and drive the CLI. See
  [PYTHON_INTEROP](PYTHON_INTEROP.md).

## Where to go next

- [Developer journey](DEVELOPER_JOURNEY.md) — the complete Rust and external Python workflow through native, ONNX and compact evaluation.
- [Training guide](TRAINING.md) — strategies, resume, class-aware detection, common errors.
- [Deployment guide](DEPLOYMENT.md) — what is inside the package and what it guarantees.
- [Data and HPO recipes](DATA_AND_HPO.md) — data-size, parameter-group and learning-rate studies.
- [Python interoperability](PYTHON_INTEROP.md) — inspect and produce checkpoints from Python.
- [FAQ](FAQ.md) — the errors people actually hit, with the cause.
- [Known limitations](../reference/LIMITATIONS.md) — read this before making a claim.

## Next: OCR

Use the [OCR guide](OCR.md) after obtaining the pinned checkpoint. It supplies text-detector and reader configs, complete image inference, evaluation and native/ONNX packaging.
