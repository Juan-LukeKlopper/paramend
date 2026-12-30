# Python interoperability

Paramend is a Rust toolkit. It does **not** ship a Python training API and the
v0.1 preview does not add one. What it ships is a small, tested Python boundary
for the two jobs a Python user actually has when evaluating the project:

1. **Inspect** the model contract — tensor names, shapes, parameter groups —
   from Python, so you can build a compatible checkpoint.
2. **Produce** a compatible checkpoint or annotation file in Python and run it
   through the maintained Rust trainer, evaluator and exporter.

Both are demonstrated below. The repository also ships one **bounded example**
of genuine external Python optimisation of the neck/head tensors using frozen
encoder features; it is an example, not a Python training API or a second
maintained trainer (see section 4).

## What exists

| Piece | Location | State |
|---|---|---|
| PyO3 bindings (inspection) | `tools/pybind` | Shape queries and box IoU functions |
| External-checkpoint round trip | `tools/pybind/examples/external_checkpoint_roundtrip.py` | Reference example contract |
| Bounded external training example | `tools/pybind/examples/external_training/` | Neck/head-only PyTorch example using frozen encoder features; not a Python training API |
| Annotation manifests | JSON; see [TRAINING.md](TRAINING.md#preparing-a-manifest) | Python can write them; Rust validates them |
| Training / evaluation / export | `paramend` CLI | Same commands a Rust user runs |

`tools/pybind` is a **separate Cargo workspace** (it has its own `[workspace]`),
so building it does not touch the main crate's build graph.

## 1. Build the bindings

```bash
cd tools/pybind
cargo build --release
cp target/release/libparamend_py.so /path/on/PYTHONPATH/paramend_py.so
```

The module name on disk must be `paramend_py` (no `lib` prefix) for Python to
import it. It needs the same Rust 1.97.1 toolchain as the main crate.

## 2. Inspect tensor identities and parameter groups

```python
import paramend_py as f

print(f.api_version())              # '0.1.0'
print(f.encoder_parameter_count())  # 7816492
shapes = f.encoder_parameter_shapes()   # {name: [dim, ...]}, all 417 encoder tensors
neck = f.neck_parameter_shapes()        # {name: [dim, ...]}, the 18 neck + head tensors
print(f.detection_channels())       # 10
```

`encoder_parameter_shapes()` is the map an external producer needs: a checkpoint
that `paramend` will accept must contain those names with exactly those shapes.
The function is computed from the same Rust tables the loader checks against, so
it cannot drift from the loader the way a copied list would.

## 3. Produce a checkpoint in Python and run it in Rust

The complete, executed example is
`tools/pybind/examples/external_checkpoint_roundtrip.py`. It:

1. reads the canonical checkpoint with `safetensors.numpy`;
2. checks its inventory against `paramend_py` before doing anything;
3. applies a **declared** edit to one selected tensor (`slot_proj/kernel`);
4. writes a new Safetensors file with the same names, dtypes and shapes;
5. loads that file in Rust with `paramend describe --model` and records the result.

Run it:

```bash
python3 tools/pybind/examples/external_checkpoint_roundtrip.py \
  --model /path/to/mirage.safetensors \
  --output /tmp/edited.safetensors \
  --paramend ./target/release/paramend \
  --archive /path/to/mirage.cact \
  --evidence /tmp/roundtrip-receipt.json
```

That is the boundary Paramend supports: **Python produces, Rust loads and
checks.** It is not a claim that the edit is a good model — only that names,
orientation, shapes and dtype survive the trip and the Rust loader validates
them instead of trusting the file extension.

## What the round trip does and does not prove

- **Proves:** a Python-written Safetensors file with the canonical inventory loads
  and executes in Rust; an edit is *realised* (the tensor differs) while every
  other tensor is bitwise unchanged; a renamed or reshaped tensor would fail the
  loader rather than load as garbage.
- **Does not prove:** that an arbitrary PyTorch checkpoint is compatible. Tensor
  *names* must match the canonical inventory and *shapes* must match exactly.
  A Safetensors file with different names, transposed weights or another dtype is
  a different model, and the loader will reject it. There is no automatic mapping
  from another project's naming scheme.
- **Does not prove:** task quality. A weight file that loads is not a trained
  model.

## Annotations from Python

The manifest is plain JSON; write it from Python with any tool. The rules the
validator enforces are in
[TRAINING.md](TRAINING.md#preparing-a-manifest): half-open pixel boxes, a file
SHA-256 per image, a `group` that never crosses splits, and at least one
`validation` record. Then validate before spending compute:

```bash
paramend train /path/to/train.toml --validate-only
```

The validator names the first thing that is wrong, so a Python producer can
iterate without running training.

## 4. Bounded external training example (neck/head only)

`tools/pybind/examples/external_training/` demonstrates genuine PyTorch CPU
autograd and AdamW optimisation of the **18 neck/raw-head tensors** (186,762
parameters) while reusing Paramend's frozen encoder. It is deliberately narrow:

1. `train.py` verifies the base checkpoint and dataset manifest SHA-256 values
   and the Paramend ONNX export package's `hashes.json` and weight provenance.
2. It executes the package's `encoder.onnx` with ONNX Runtime CPU
   (`CPUExecutionProvider`, `ORT_DISABLE_ALL`, fixed thread count) to cache E,
   S16 and S8 features for the declared train and validation records only.
   Sealed test images are never opened.
3. `neck_model.NeckHead` implements the exact 18-tensor forward equations and
   the documented `task = "localization"` target assignment and focal +
   smooth-L1 objective. `train.py` checks forward parity against the package's
   `neck_head.onnx` on declared inputs and checks autograd against central finite
   differences.
4. It writes the trained 18-tensor Safetensors file, a canonical composed
   checkpoint with every non-trained tensor bitwise inherited from the base,
   a training history, and `external-training-receipt.json`.

Run the asset-free unit tests and the example with explicit paths (create a new
output directory; nothing is hard-coded to a host or campaign):

```bash
python3 tools/pybind/examples/external_training/test_neck_model.py

python3 tools/pybind/examples/external_training/train.py \
  --package /path/to/base-export-package \
  --base-checkpoint /path/to/mirage.safetensors \
  --base-sha256 <checkpoint-sha256> \
  --dataset-root /path/to/dataset-root \
  --manifest /path/to/dataset-root/manifest.json \
  --manifest-sha256 <manifest-sha256> \
  --output /path/to/new-output-directory \
  --canvas 64 --steps 60 --seed 11 --lr 0.001 --weight-decay 0.0001 \
  --clip-grad 1.0 --eval-interval 20 --torch-threads 1 --ort-threads 1
```

The package can be produced with the existing exporter, for example
`paramend export --export-binary /path/to/onnx-export --model /path/to/mirage.safetensors --canvas 64 --precision fp32 --format onnx --image /path/to/a-validation-image.png --output /path/to/new-base-export-package`,
followed by `python3 /path/to/new-base-export-package/verify.py /path/to/new-base-export-package --negative-control`.
The example fails closed on wrong base/manifest/package/encoder hashes and on
missing, renamed, extra, wrong-shape, wrong-dtype or non-finite weights.

**What it is not.** The receipt it writes is an **external-training receipt**,
not a Paramend Rust `TrainingState`; it writes no optimizer, scheduler, RNG or
selection state that the Rust lifecycle imports. The frozen encoder is reused,
not reimplemented or retrained in Python, and the objective mirrors the
historical localization configuration rather than creating a new training
framework. The composed checkpoint is a valid canonical checkpoint that the
maintained Rust inference and export paths can load, and that native
`deployment_eval` dense evaluation can score. It is not a Rust `TrainingState`,
so `evaluate-detection` does not accept it. It is not proof of task-quality
improvement or of arbitrary PyTorch model conversion. Sealed test data is
excluded, and native/ONNX/compact deployment evaluation and FP16 work remain
separate steps.

## What is deliberately not provided

- A general Python training API, optimizer service, or dataset class. The only
  shipped Python optimisation is the bounded neck/head example in section 4;
  the maintained general trainer is the Rust engine. Call it with `subprocess`
  or from a shell.
- A Python tensor type that maps onto Burn. Every tensor in the crate is a Burn
  `Tensor`; crossing that boundary usefully would mean marshalling `Vec<f32>` at
  every call, which is the round trip already shown rather than a new API.
- Automatic conversion from arbitrary PyTorch models. See above.

These are recorded as future work, not release blockers. A developer who needs
only inspection and a CLI-driven loop has everything above.
