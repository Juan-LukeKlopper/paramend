# Bounded external Python training example

This directory is a self-contained, non-campaign-specific example of **genuine
external Python optimisation** for Paramend's detection neck/head. It is an
example workflow, not a Python training API in Paramend and not a replacement for
the Rust trainer.

## What it does

Paramend's canonical checkpoint contains a frozen encoder and an 18-tensor
neck/raw-head (186,762 parameters). The example:

1. Checks the base checkpoint SHA-256, dataset manifest SHA-256, and the
   Paramend ONNX export package's `hashes.json` and weight provenance.
2. Runs the package's frozen `encoder.onnx` with ONNX Runtime CPU
   (`CPUExecutionProvider`, `ORT_DISABLE_ALL`, fixed thread count) to cache the
   E, S16 and S8 features for the declared train and validation records only.
   Sealed test images are never opened.
3. Compares `neck_model.NeckHead` against the package's `neck_head.onnx` on the
   declared validation features plus one deterministic synthetic case, and
   checks autograd gradients with central finite differences.
4. Runs PyTorch CPU FP32 autograd and `torch.optim.AdamW` for the declared
   updates, then writes:
   - `weights-stepNNNNNN.safetensors`: exactly the 18 trained F32 tensors.
   - `composed-stepNNNNNN.safetensors`: the 583-tensor canonical checkpoint
     with the 18 tensors substituted and every inherited tensor's bytes copied
     verbatim (plus Paramend's composition metadata keys).
   - `external-training-receipt.json`: explicit external-training record; this
     is **not** a Paramend Rust `TrainingState`.
   - `training_history.jsonl`, feature cache manifest, forward-parity report,
     gradient control report and the feature cache file.

The target assignment and loss mirror the documented historical
`task = "localization"` objective: object positives only at the centre cell,
text branch all-negative focal, object/text weights 1, focal `alpha=0.25`,
`gamma=2`, smooth-L1 `beta=1`, `positive_radius=0`, and sample assignment for the
declared batch size 1. Evaluation runs under `torch.no_grad()`.

## Files

| File | Role |
|---|---|
| `neck_model.py` | Exact PyTorch neck/head module, checkpoint validation/composition, letterbox frame/target assignment, focal + smooth-L1 loss |
| `train.py` | CLI that verifies inputs, extracts frozen features via ORT, runs parity/gradient controls and training, and writes artifacts |
| `test_neck_model.py` | Asset-free unit tests (inventory, zero mask, target geometry/collisions, hand-computed losses, finite-difference gradients, malformed-checkpoint refusals, composition) |
| `requirements.txt` | Python packages used by the example |

## Requirements

Python 3 with `numpy`, `onnx`, `onnxruntime`, `safetensors` and `torch` available
offline. The example uses CPU only; no GPU, network access or Rust toolchain is
required to run `train.py` once a Paramend export package exists.

Run the asset-free tests:

```bash
python3 test_neck_model.py
# or: python3 -m unittest discover -s . -p 'test_*.py'
```

## Prepare a base export package

Use an existing Paramend release binary and separate ONNX exporter binary, with
a validation image from the declared dataset. The package directory must not
exist (or must be empty):

```bash
paramend export \
  --export-binary /path/to/onnx-export \
  --model /path/to/mirage.safetensors \
  --canvas 64 --precision fp32 --format onnx \
  --image /path/to/a-validation-image.png \
  --output /path/to/new-base-package

python3 /path/to/new-base-package/verify.py \
  /path/to/new-base-package --negative-control --threads 1 \
  --json /path/outside/package/verification.json
```

## Run external training

```bash
python3 train.py \
  --package /path/to/new-base-package \
  --base-checkpoint /path/to/mirage.safetensors \
  --base-sha256 <64-hex-sha256> \
  --dataset-root /path/to/dataset-root \
  --manifest /path/to/dataset-root/manifest.json \
  --manifest-sha256 <64-hex-sha256> \
  --output /path/to/new-output-directory \
  --canvas 64 --steps 60 --seed 11 \
  --lr 0.001 --weight-decay 0.0001 --clip-grad 1.0 \
  --eval-interval 20 --torch-threads 1 --ort-threads 1
```

`--output` is created exclusively and must not exist. All paths are explicit;
the example contains no host or campaign paths. Use `--dataset-root`,
`--manifest`, `--base-checkpoint` and `--package` to adapt it to any compatible
dataset/checkpoint/package. By default the active splits are `train` and
`validation`; records in any other split (including `test`) are never selected
and their image files are never opened.

The receipt records script/tool/package/base/dataset hashes, the declared sample
order, initial and final per-tensor hashes, changed-tensor deltas, frozen tensor
digests, and the limits of the workflow. The receipt is a truthful record of
external Python training; it does not fabricate Rust optimizer, scheduler, RNG
or selection state.

## Limits

- This is not a Paramend Python training API or a Rust trainer facade. The
  maintained trainer remains the Rust engine.
- Only the 18 neck/head tensors are optimised. The encoder features are reused
  from Paramend's frozen base export package; this example does not implement a
  full PyTorch Mirage encoder and does not retrain the encoder.
- There is no automatic conversion from arbitrary PyTorch models or naming
  schemes. Checkpoint names, shapes, dtypes, finiteness and layout are checked
  fail-closed.
- Passing these workflow controls says nothing about task-quality gain; valid
  external training may leave quality unchanged or worse. Sealed test data is
  not used here.
- Native/ONNX/compact deployment evaluation and FP16/compact archive work are
  separate workflow steps; this example does not claim them.
