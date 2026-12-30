# FAQ and troubleshooting

Every entry here is a problem that actually occurred during development or one that the error
messages are designed to produce. The cause is stated, not just the workaround.

## Setup

### `cargo build` fails with `E0514` inside a dependency

Your `clippy-driver` or `rustc` is not the pinned one. `cargo clippy` resolves `clippy-driver`
from `PATH`, not from `RUSTC`, so a host with a default toolchain newer than 1.97.1 will compile
with one version and lint with another. The failure appears inside vendored code, which makes it
look like a dependency bug.

```bash
rustup show               # should report 1.97.1 as the active toolchain
cargo --version           # 1.97.1
clippy-driver --version   # must also be 1.97.1
```

If they disagree, prefix the pinned toolchain's `bin/` on `PATH`.

### The build needs a C compiler and I do not have one

Something enabled the `study` feature. `libsqlite3-sys` builds vendored SQLite, and that needs a
C toolchain. If you only use the model layer:

```toml
paramend = { version = "0.1", default-features = false, features = ["cpu"] }
```

That graph contains no `-sys` crate at all.

### `cannot find the onnx-export binary`

The exporter is a **separate package with its own workspace**, so the root `cargo build` does not
produce it:

```bash
cargo build --release --manifest-path tools/onnx-export/Cargo.toml
```

`paramend export` requires --export-binary or $PARAMEND_EXPORT_BIN to name the built helper.

## Checkpoints

### `checkpoint hash differs from the fixture` / `base checkpoint sha256 mismatch`

The file is not the pinned revision, or it was modified. Check it:

```bash
sha256sum mirage.safetensors
# expected: 6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd
```

The check is deliberately fatal. A run that silently trained on a different checkpoint produces a
number with no provenance, and there is no way to notice afterwards. Do not edit the config's hash
to match the file; re-acquire the file. `paramend train --validate-only` checks config and
dataset only and does not open the checkpoint; verify the checkpoint with `sha256sum` or let the
real training run perform its fail-closed check before the first update.

### `output directory already exists`

Deliberate. Paramend never writes into an existing run, so a previous result cannot be
overwritten by a second attempt. Choose a new `output` path.

### `resume state was written by a different strategy` / `seed` / `max_steps`

Resume must match the run it continues: strategy, seed, budget and optimizer. A resume that
changed the setup would produce a trajectory that is neither the original run nor a new one.
The error names both values.

### `state file's weights hash does not match`

The `state-step*.json` and `weights-step*.json` pair has been separated or mixed between steps.
They are written together and belong together; the state stores the canonical hash of its weights
so a mismatched pair is detectable rather than silently used.

### The run looked fine but the reported loss never changed

If the loss is *exactly* constant — the same value to all printed digits — the graph is detached
somewhere. The CLI trainer fails on a non-finite loss each step and requires every neck/head
gradient to be present with a finite norm, but it does not assert a non-zero gradient for every
selected tensor. The non-zero-gradient gate for selected tensors lives in the diagnostic examples
such as `examples/selective_gradient.rs` and `examples/detection_probe.rs`.

A saturated pretrained attention gate may legitimately receive exactly zero gradient:
`top_11/attn_gate` has a pretrained value of 65.61, so `sigmoid(65.61)` is exactly 1.0 in f32 and
its derivative is exactly 0.0. The diagnostic gate reports it as saturated rather than counting it
as a passing gradient. The same applies to `top_10/attn_gate` in the larger `attention` group.

## Data

### `group X is used on both sides of the split`

A leak. Any related images — same capture session, same subject, same duplicate family — must
share a `group`, and no group may cross `train` and `validation`. Re-assign groups and re-split.

Exact image hashes do not catch a re-encoded duplicate; groups are the mechanism that does. Use
them conservatively.

### `box exceeds image bounds`

A coordinate convention error, and the most likely one is size:

- Boxes are in **original-image** pixels, not canvas pixels.
- Boxes are **half-open**: `[xmin, ymin, xmax, ymax]` with `xmax` exclusive.
- Boxes are zero-origin, not one-origin.

A box may legitimately touch `width` and `height`; it may not exceed them.

### `image sha256 does not match the manifest`

The manifest records the hash of the **file**. Re-encoding a PNG, even losslessly, changes the
bytes and therefore the hash. Regenerate the manifest rather than editing the hash.

### `degenerate box` / `zero-area box`

`xmax == xmin` or `ymax == ymin`. There is nothing to train on, so it is refused rather than
silently contributing a zero loss.

## Training

### `encoder learning rate must be below the head learning rate`

Selective training only. A freshly initialised head needs a larger step than inherited encoder
features; the same rate on both either stalls the head or destroys the features. Use something
like `learning_rate = 0.001` and `encoder_learning_rate = 0.00001`.

### `unknown adaptation group` / `empty group list`

Group names come from a fixed set: `body_last`, `attention_last`, `late`, `attention`. The error
lists the valid names. `frozen-encoder` refuses a non-empty group list, and `selective-encoder`
refuses an empty one — the two strategies are mutually exclusive by construction rather than by
convention.

### Training is much slower than expected

Check the canvas. Cost scales with area, so canvas 512 is roughly sixteen times canvas 128 per
step. The run evaluates at `eval_interval` and the final step and prints a progress line each
time; `history.jsonl` records per-update loss, gradient/update norms and elapsed seconds.

Selective training is also slower and heavier than frozen: about 11–15% more wall time and roughly
seven times the peak memory on the measured protocol, because the encoder is inside the autodiff
graph.

### `no such file` for an image that exists

Dataset paths resolve against `dataset_root`, and absolute paths, parent traversal and symlinks
escaping the root are refused. A path that works when you `cd` there manually can still be
refused, because the guard is about containment, not existence.

## Evaluation

### Validation numbers differ between runs with the same seed

Checkpoints are selected by validation, so a run with more evaluation points has more
opportunities to select a favourable one. When comparing two strategies, compare at fixed steps,
or give both arms the same number of evaluation points. A single checkpoint pair is not a
comparison.

### The test result is much worse than validation

Expected, and worth taking seriously. A test split from a different subject sample can score
materially below the validation split used for selection. Quote the test number when estimating
future performance and the validation number only as a selection artifact.

### `score-external requires --sealed-final`

By design. Scoring a test split is a one-way operation: it records both manifest hashes and
cannot select a checkpoint or tune a threshold afterwards. Without that restriction a "test"
number is just another validation number.

## Export and deployment

### `unsupported precision`

The ONNX exporter is FP32 only. FP16, BF16 and every integer export precision are refused rather
than silently substituted, because a package that ran at a different precision than it claims
would invalidate its own parity evidence. Separately, the native encoder and neck/head
safetensors loaders can read F16-stored detection weights and widen them to F32 at load; those
weights are not exported to ONNX and are not a compact archive (see
[DEPLOYMENT.md](DEPLOYMENT.md)).

### `unsupported canvas`

The exporter supports 64, 128, 256 and 512. Training at one canvas and exporting at another is
refused; the model is not canvas-invariant.

### `verify.py` reports a control that did not fire

That is a **failure**, not a pass. The negative controls exist to prove the comparison would have
caught an error. If perturbing the input does not change the result, the check is not measuring
what it claims, and the exit status is non-zero.

### The package digest differs between two exports of the same inputs

Expected. `manifest.json` records input paths, and `_neck_export_raw/neck_head.onnx.manifest.json`
records `generated_at_unix` and its source path, so the digest can vary with time and location.
Compare **artifact hashes** for the graphs and composed checkpoint — those are byte-identical for
identical inputs.

### `verify.py` needs modules I do not have

```bash
python3 -m pip install numpy onnx onnxruntime
```

The Python verification is convenience, not part of the library. Any ONNX Runtime works; the
contracts it needs are in `preprocessing.json` and `postprocessing.json`.

## Memory and resources

### The process is killed on a large dataset

The validator and the trainer load images lazily but hold the manifest, predictions and metrics in
memory. For a very large manifest, peak memory is dominated by the evaluation pass.
`/tmp` on many Linux systems is RAM-backed, so a large dataset or artifact placed there consumes
RAM rather than disk; put it on real storage.

### GPU training

Not supported, and not because the code is absent. The Arc B580 backward discrepancy is a measured
numerical defect in a dependency: for feature maps of 2×2 or larger, the depthwise bias gradient
is wrong by 0.32–1.90 of peak, deterministically. The workaround that fixed the model —
routing the bias through a real `conv2d` — is in the crate, but a residual discrepancy remains at
512, so GPU training is refused rather than offered with a warning.

See [known limitations](../reference/LIMITATIONS.md) for the full list with evidence.
