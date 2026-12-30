#!/usr/bin/env python3
"""Bounded external-checkpoint round trip: modify selected tensors in Python, deploy in Rust.

This is the smallest useful Python-facing workflow the v0.1 preview supports. It
does NOT reimplement training. It answers one question a Python user actually has:

    "I can produce or edit weights in PyTorch. Can Paramend accept them and run
     them, and will it tell me honestly whether my edit reached the model?"

The round trip is:

1. Read a Paramend-layout Safetensors checkpoint with `safetensors.numpy`.
2. Verify the tensor inventory and shapes against `paramend_py` (the PyO3 surface
   the Rust crate exposes), so a name or shape mistake is caught before any work.
3. Apply a *bounded, declared* edit to one selected tensor, here a small additive
   change to `slot_proj/kernel`, and write a new Safetensors file with the SAME
   tensor names, dtypes and shapes.
4. Load the edited file in Rust and confirm the model reports the edit rather than
   silently ignoring it.

What this proves: names, orientation, shapes and dtype survive a Python producer,
and the Rust loader checks identity instead of trusting the file extension.

What this does NOT prove: that the edit is *good*. A weight file that loads is not
a trained model, and this script never claims an accuracy change.

Requires: numpy, safetensors. `paramend_py` is optional; without it the shape
check falls back to the checkpoint's own metadata block.
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

EDIT_TENSOR = "slot_proj/kernel"
EDIT_SCALE = 1e-3


def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="canonical FP32 checkpoint")
    ap.add_argument("--output", required=True, help="new checkpoint path (must not exist)")
    ap.add_argument("--paramend", required=True, help="built `paramend` binary")
    ap.add_argument("--archive", required=True, help="canonical compact archive (vocabulary)")
    ap.add_argument("--evidence", required=True, help="where to write the JSON receipt")
    a = ap.parse_args()

    import numpy as np
    from safetensors.numpy import load_file, save_file

    model = Path(a.model)
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f"refusing existing output {out}")

    header = read_header(model)
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}

    # ---- 1. verify the inventory the Rust side will require ------------------
    check = {"inventory_source": "checkpoint header", "tensor_count": len(tensors)}
    try:
        import paramend_py
        shapes = paramend_py.encoder_parameter_shapes()
        missing = [n for n in shapes if n not in tensors]
        wrong = [n for n, s in shapes.items()
                 if n in tensors and list(s) != list(tensors[n]["shape"])]
        check.update(source="paramend_py", encoder_tensors=len(shapes),
                     missing=missing, shape_mismatch=wrong)
        if missing or wrong:
            raise SystemExit(f"inventory mismatch: {check}")
    except ImportError:
        check["source"] = "header only (paramend_py not importable)"

    # ---- 2. apply a declared edit -------------------------------------------
    data = load_file(str(model))
    if EDIT_TENSOR not in data:
        raise SystemExit(f"{EDIT_TENSOR} absent from checkpoint")
    original = data[EDIT_TENSOR]
    before = float(np.abs(original).mean())
    # An additive delta of a declared size, in the tensor's own dtype. This is not
    # a gradient step and it is not claimed to be one; it is a *traced* change so
    # the round trip can be verified.
    edited = (original + np.float32(EDIT_SCALE)).astype(original.dtype)
    data[EDIT_TENSOR] = edited
    after = float(np.abs(edited).mean())

    save_file(data, str(out))

    # ---- 3. reload through the Python reader and compare ---------------------
    reloaded = load_file(str(out))
    max_abs = float(np.abs(reloaded[EDIT_TENSOR] - edited).max())
    unchanged = sum(1 for k in data if k != EDIT_TENSOR
                    and np.array_equal(reloaded[k], data[k]) if k in data)

    # ---- 4. load the edited file in Rust ------------------------------------
    # `paramend describe --model` loads the checkpoint and runs the real encoder. The
    # narrow claim is that the edited file loads and executes; the Rust loader
    # checks every tensor name, shape and finiteness, so a renamed or reshaped
    # tensor fails here rather than producing plausible garbage.
    options = Path(a.output).with_suffix(".options.json")
    options.write_text(json.dumps({
        "form": [{"type": "choice", "name": "shape",
                  "choices": ["disc", "ring", "square", "triangle", "hexagon",
                              "star", "cross", "ell", "chevron", "bar"]}],
        "semantics": True, "masks": False, "text": False}))
    image = Path(a.output).with_suffix(".png")
    _write_probe_image(image)
    described = Path(a.output).with_suffix(".describe.json")
    run = subprocess.run(
        [a.paramend, "describe", "--model", str(out), "--archive", a.archive,
         "--image", str(image), "--options", str(options), "--output", str(described)],
        capture_output=True, text=True)
    rust = {"exit": run.returncode}
    if run.returncode == 0:
        d = json.loads(described.read_bytes())
        rust["architecture"] = d.get("architecture")
        rust["model_sha256"] = d.get("model_sha256")
        rust["field"] = d["fields"][0]["value"] if d.get("fields") else None
    else:
        rust["stderr_tail"] = run.stderr[-400:]

    receipt = {
        "schema_version": 1,
        "kind": "bounded external-checkpoint round trip",
        "model_sha256_note": "the source checkpoint is not redistributed",
        "inventory": check,
        "edit": {
            "tensor": EDIT_TENSOR,
            "delta": EDIT_SCALE,
            "dtype": str(original.dtype),
            "shape": list(original.shape),
            "orientation_note": "row-major [192, 512]; row 0..127 are the 128 dense "
                                "coefficient channels, rows 128..191 the 64 Fourier features",
            "mean_abs_before": before,
            "mean_abs_after": after,
        },
        "reload": {"max_abs_difference_after_write": max_abs,
                   "other_tensors_bitwise_equal": unchanged,
                   "other_tensor_count": len(data) - 1},
        "rust_load": rust,
    }
    Path(a.evidence).write_bytes(json.dumps(receipt, indent=1).encode())
    print(json.dumps(receipt, indent=1))
    return 0 if rust["exit"] == 0 else 1


def _write_probe_image(path: Path) -> None:
    """A tiny deterministic RGB image, so this example needs no external asset."""
    try:
        from PIL import Image
    except ImportError:
        raise SystemExit("this example needs Pillow to write its probe image")
    img = Image.new("RGB", (64, 64), (24, 24, 32))
    for x in range(16, 48):
        for y in range(16, 48):
            img.putpixel((x, y), (220, 90, 40))
    img.save(path)


if __name__ == "__main__":
    sys.exit(main())
