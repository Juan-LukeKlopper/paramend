#!/usr/bin/env python3
"""Supervised stem fixture: supervised training through REAL Mirage stem parameters.

Attribution/modification notice: this recipe executes parts of the pinned Oasis reference
(revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness with explicit verified paths and exclusive
output; upstream arithmetic follows the pinned reference.

The reviewed task is the quadrant-argmax signal implemented below: each synthetic image has four
quadrants with independent mean offsets and the label is the argmax of the four quadrant means.
This is a CORRECTNESS experiment only; it proves gradients reach real Mirage parameters. The
fixture's own `task` and `limitation` strings are persisted identity values and are unchanged.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    load_verified_reference,
    require_absent,
    require_path,
    sha256_file,
    verify_checkpoint,
)

PINNED_TORCH = "2.13.0+cu130"
REF_SHA = "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62"
MODEL_SHA = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"


def mask(stride, meta, shape):
    return torch.zeros(1, 1, shape[0], shape[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="verified Oasis reference.py path")
    ap.add_argument("--checkpoint", required=True, help="verified FP32 checkpoint path")
    ap.add_argument("--out", required=True, help="fresh output path; must not exist")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--hw", type=int, default=32)
    ap.add_argument("--classes", type=int, default=4)
    ap.add_argument("--receipt", help="optional fresh sidecar receipt path")
    a = ap.parse_args()
    out = require_absent(a.out, "--out")
    if a.receipt:
        require_absent(a.receipt, "--receipt")
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_checkpoint(a.checkpoint)
    R = load_verified_reference(a.reference, "paramend_reference")
    if torch.__version__ != PINNED_TORCH:
        raise SystemExit(
            f"torch {torch.__version__} differs from the reviewed runtime pin {PINNED_TORCH}"
        )
    torch.manual_seed(7)
    rng = np.random.RandomState(7)
    m = R.Mirage(a.checkpoint)
    meta = {"w": a.hw, "h": a.hw}
    ms = {s: mask(s, meta, [a.hw // s, a.hw // s]) for s in (2, 4, 8, 16, 32)}
    images, labels = [], []
    with torch.no_grad():
        half = a.hw // 2
        for _ in range(a.samples):
            # Four quadrants, each with an independent mean offset, so "which quadrant is
            # brightest" is a real spatial signal a conv+pool+readout can learn. The label
            # is that argmax, restricted to `a.classes` quadrants.
            x = torch.zeros(1, 3, a.hw, a.hw)
            means = rng.uniform(-1.0, 1.0, size=4)
            for q in range(a.classes):
                r, c = (q // 2) * half, (q % 2) * half
                x[:, :, r:r + half, c:c + half] = (
                    torch.randn(3, half, half) * 0.1 + float(means[q])
                )
            quadrants = torch.tensor([
                float(x[:, :, (q // 2) * half:(q // 2) * half + half,
                        (q % 2) * half:(q % 2) * half + half].mean())
                for q in range(a.classes)
            ])
            label = int(torch.argmax(quadrants))
            images.extend(float(v) for v in x.reshape(-1))
            labels.append(label)
    payload = {
        "schema_version": 1,
        "component": "supervised-stem",
        "reference_sha256": "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62",
        "model_sha256": "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd",
        "seed": 7,
        "dtype": "float32",
        "image_shape": [1, 3, a.hw, a.hw],
        "classes": a.classes,
        "samples": a.samples,
        "image_planes": 3 * a.hw * a.hw,
        "images": images,
        "labels": labels,
        "task": ("labels = argmax of the four quadrant means of the input image; a "
                 "spatially learnable synthetic signal, not a real task label"),
        "limitation": ("CORRECTNESS experiment only. Proves gradients reach real Mirage "
                       "parameters and update them. Not downstream quality, not a "
                       "generalisation claim, not a task benchmark."),
    }
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing fixture: {out}")
    with out.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle)
    print(a.out, out.stat().st_size, "bytes")
    print("label counts", {c: labels.count(c) for c in sorted(set(labels))})
    if a.receipt:
        receipt = {
            "schema_version": 1,
            "kind": "paramend-recipe-receipt",
            "recipe": "scripts/reference_supervised_stem_fixture.py",
            "recipe_sha256": sha256_file(pathlib.Path(__file__)),
            "reference_sha256": REF_SHA,
            "checkpoint_sha256": MODEL_SHA,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "seed": 7,
            "samples": a.samples,
            "hw": a.hw,
            "classes": a.classes,
            "fixture_sha256": sha256_file(out),
        }
        require_absent(a.receipt, "--receipt")
        with open(a.receipt, "x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
