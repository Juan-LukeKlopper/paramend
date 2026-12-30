#!/usr/bin/env python3
"""Mask / prototype fixture from the pinned public Oasis reference.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit verified inputs and
exclusive output; upstream arithmetic follows the pinned reference.

The reference's own `Mirage.head:698`, `Mirage.masks:705` and `Mirage.res_block:644` are the
authority for every number here. Three things are this script's own business, and all three are
recorded inside the fixture:

1. **Parameters as leaves.** `Mirage.head`/`Mirage.masks` read `self.p`, so the fixture swaps a
   dict of `requires_grad_(True)` clones into `m.p` for the gradient pass (the same technique
   `scripts/reference_neck_fixture.py` uses). The method bodies are untouched.
2. **The loss.** The pinned source ships no segmentation objective at all: `Mirage.masks` is
   inference-only and returns probabilities. The loss here is therefore *this* fixture's
   definition, stated in `loss_definition`, not a claim about the public model's objective.
3. **The inputs.** `D` and `S4` are synthesised at exactly the contract shapes from a seeded
   generator rather than taken from a full encoder run. See "Why synthetic inputs" below.

Identity check
--------------
The gradient pass cannot use the decorated methods (`@torch.inference_mode` strips the graph),
so it runs de-decorated copies of the pinned source, produced by `inspect.getsource` and
`exec` — the same technique `reference_neck_fixture.py` uses for `top_block`. That substitution
would be worthless if the copy drifted, so the fixture also runs the **untouched**
`Mirage.masks` on the real model and records `reference_identity`: the per-output
`max|gradient-harness - untouched reference|` for `P`, `C` and every gold-box mask. The exec'd
source text is recorded verbatim under `adaptations`. The script refuses to write a fixture if
that number is above `1e-6`.

Why synthetic inputs
--------------------
The mask pathway is resolution-fixed (`128` and `64` grids, `S4` at `128x128`) independently of
canvas, and the encoder -> neck -> `D`/`S4` path is verified separately
(the separately verified encoder64 and dense-512 references). A full
encoder run here would add 216 MB of checkpoint and minutes of attention to reproduce a `D` whose
*shape* is the only thing the mask code reads. The probe covers the real-weight, real-activation
case separately, by running the same heads on the actual 512-canvas `D` and `S4` in
the separately verified 512-canvas dense reference.

Gold boxes only
---------------
Every box is a literal in `BOXES`, in canvas-fraction `[x0,y0,x1,y1]`, with a `cell` on the
stride-8 grid. Nothing here decodes a detection head, chooses a confidence threshold or runs NMS.
"""
import argparse
import hashlib
import inspect
import json
import os
import pathlib
import sys
import textwrap

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import require_absent, verify_input_file, write_exclusive_text  # noqa: E402
import reference_compact_fixtures as C  # noqa: E402

R = None
REAL_DENSE = None

PROTO = [
    "dense/proto_norm_0/scale",
    "dense/proto_norm_1/scale",
    "dense/proto_dw_0",
    "dense/proto_dw_1",
    "dense/proto_pw_0/kernel",
    "dense/proto_pw_1/kernel",
    "dense/proto_final_norm/scale",
    # The reference's own spelling (`reference.py:702`): `dense/{pre}s/kernel` for proto.
    "dense/protos/kernel",
]
COEF = [
    "dense/coef_norm_0/scale",
    "dense/coef_norm_1/scale",
    "dense/coef_dw_0",
    "dense/coef_dw_1",
    "dense/coef_pw_0/kernel",
    "dense/coef_pw_1/kernel",
    "dense/coef_final_norm/scale",
    "dense/coef/kernel",
]
EDGE = ["dense/edge/kernel"]
PARAMS = PROTO + COEF + EDGE

MASK_RESOLUTION = 128
COEFFICIENT_RESOLUTION = 64

# Canvas-fraction gold boxes, each with the stride-8 centre cell it selects. The cell is checked
# against `floor(centre * 64)` before the fixture is written.
BOXES = [
    dict(
        name="solid_square",
        description="a solid square inside the canvas, no extent on a pixel centre",
        canvas_box=[0.25, 0.25, 0.75, 0.75],
        cell=[32, 32],
    ),
    dict(
        name="border_touching",
        description="top and left edges on the canvas border: rows/columns 0..N must be inside",
        canvas_box=[0.0, 0.0, 0.42, 0.37],
        cell=[11, 13],
    ),
    dict(
        name="degenerate",
        description="a zero-area box: the extent test matches nothing, so the reference's "
        "forced centre pixel is the whole mask",
        canvas_box=[0.5, 0.5, 0.5, 0.5],
        cell=[32, 32],
    ),
    dict(
        name="overlap_a",
        description="first of two overlapping instances: box 0.20..0.60, centre cell (25, 25)",
        canvas_box=[0.20, 0.20, 0.60, 0.60],
        cell=[25, 25],
    ),
    dict(
        name="overlap_b",
        description="second of two overlapping instances: box 0.35..0.75, centre cell (35, 35); "
        "it shares the region 0.35..0.60 with overlap_a but composes independently from its own "
        "coefficient column",
        canvas_box=[0.35, 0.35, 0.75, 0.75],
        cell=[35, 35],
    ),
    dict(
        name="centre_on_bounds",
        description="rows 40..=88 and columns 32..=96 fall exactly on pixel centres: the "
        "reference's inclusive >= / <= decides this case",
        canvas_box=[
            (32 + 0.5) / 128,
            (40 + 0.5) / 128,
            (96 + 0.5) / 128,
            (88 + 0.5) / 128,
        ],
        cell=[32, 32],
    ),
]

# The extent of a 503x477 letterboxed image on the 128/64 grids, matching the encoder fixtures.
VALID_EXTENT = (503, 477)

# The real 512-canvas encoder output, produced by `scripts/reference_encoder_dense_fixture.py`
# from the pinned reference graph. Its `D` is the actual neck output a production call would use,
# so the `real_dense` case runs the mask heads on real feature magnitudes and only `S4` is
# synthesised (that fixture records `s4_shape` but not `s4`, and re-running the encoder would cost
# minutes for the one number the mask code never reads beyond its shape).


def flat(t):
    return [float(v) for v in t.detach().reshape(-1).tolist()]


def summary(g):
    """Six deterministic entries plus the full norm and magnitude of a gradient."""
    a = g.detach().flatten()
    idx = sorted(set([0, len(a) // 7, len(a) // 3, len(a) // 2, 2 * len(a) // 3, len(a) - 1]))
    return {
        "indices": idx,
        "values": [float(a[i]) for i in idx],
        "l2": float(a.norm()),
        "max_abs": float(a.abs().max()),
    }


def without_inference_mode(method):
    """`method` with its `@torch.inference_mode` decorator dropped, body textually unchanged."""
    src = textwrap.dedent(inspect.getsource(method))
    body = "\n".join(line for line in src.splitlines() if not line.strip().startswith("@"))
    ns = dict(R.__dict__)
    exec(body, ns)  # noqa: S102 - the pinned reference source, decorator line removed
    return ns[method.__name__], body


class Swapped:
    """Temporarily point `m.p` at a caller-owned parameter dict."""

    def __init__(self, m, params):
        self.m = m
        self.params = params
        self.saved = None

    def __enter__(self):
        self.saved = self.m.p
        self.m.p = self.params
        return self.m

    def __exit__(self, *exc):
        self.m.p = self.saved
        return False


def projection(d, s4, mask4, params):
    """`Mirage.masks:707-709`'s `U`, `P` and `C` on a parameter dict."""
    up = mask4 * (F.interpolate(d, scale_factor=2, mode="nearest")
                  + R.pw(s4, params["dense/edge/kernel"]))
    return up


def untouched_reference(m, d, s4, mask4, mask8, boxes):
    """The untouched `Mirage.head` and `Mirage.masks`, called exactly as shipped.

    Both are evaluated inside `torch.inference_mode()` because `Mirage.masks` carries that
    decorator: running the comparison on the same kernel-dispatch path as the reference is what
    makes the identity number mean "the harness is the reference" instead of "two torch kernels
    agree to within float32 noise".
    """
    with torch.inference_mode():
        up = projection(d, s4, mask4, m.p)
        proto = m.head(up, "proto", mask4)[0]
        coef = m.head(d, "coef", mask8)[0]
        enc = {"ms": {4: mask4, 8: mask8}, "D": d, "S4": s4}
        out = m.masks(
            enc, [dict(cell=list(b["cell"]), box=list(b["canvas_box"])) for b in boxes]
        )
        return {
            "proto": proto.clone().numpy(),
            "coef": coef.clone().numpy(),
            "masks": [t.clone().numpy() for t in out],
        }


def harness_reference(m, d, s4, mask4, mask8, params, head_fn):
    """The de-decorated harness, on the same inference-mode path, for the identity check."""
    with torch.inference_mode():
        with Swapped(m, {k: v.detach() for k, v in params.items()}):
            up = projection(d, s4, mask4, m.p)
            proto = head_fn(m, up, "proto", mask4)[0]
            coef = head_fn(m, d, "coef", mask8)[0]
            outputs = []
            ys = (torch.arange(128) + 0.5) / 128
            for spec in BOXES:
                b, cell = list(spec["canvas_box"]), list(spec["cell"])
                i, j = cell
                logit = torch.einsum("r,rhw->hw", coef[:, i, j], proto)
                inside = ((ys[:, None] >= b[1]) & (ys[:, None] <= b[3])
                          & (ys[None, :] >= b[0]) & (ys[None, :] <= b[2]))
                ci, cj = min(127, int((b[1] + b[3]) / 2 * 128)), \
                    min(127, int((b[0] + b[2]) / 2 * 128))
                inside[ci, cj] = True
                outputs.append(torch.sigmoid(logit) * inside)
            return {
                "proto": proto.clone().numpy(),
                "coef": coef.clone().numpy(),
                "masks": [t.clone().numpy() for t in outputs],
            }


def harness_masks(m, d, s4, mask4, mask8, params, head_fn):
    """`Mirage.masks:707-709` on the fixture's leaves, through the de-decorated `head`."""
    with Swapped(m, params):
        up = projection(d, s4, mask4, params)
        proto = head_fn(m, up, "proto", mask4)[0]
        coef = head_fn(m, d, "coef", mask8)[0]
    return proto, coef


def composition(coef, proto, box, cell):
    """`Mirage.masks:711-719` verbatim, with the box passed in instead of read from `bx`."""
    ys = (torch.arange(128) + 0.5) / 128
    i, j = cell
    logit = torch.einsum("r,rhw->hw", coef[:, i, j], proto)
    b = box
    inside = ((ys[:, None] >= b[1]) & (ys[:, None] <= b[3])
              & (ys[None, :] >= b[0]) & (ys[None, :] <= b[2]))
    ci, cj = min(127, int((b[1] + b[3]) / 2 * 128)), min(127, int((b[0] + b[2]) / 2 * 128))
    inside[ci, cj] = True
    return logit, torch.sigmoid(logit) * inside, inside, (ci, cj)


def bce(logits, gold, scope=None):
    """Pixelwise BCE-with-logits, `(1 - z) * x - log_sigmoid(x)`, averaged over `scope`."""
    terms = (1.0 - gold) * logits - F.logsigmoid(logits)
    if scope is None:
        return terms.mean()
    return (terms * scope).sum() / scope.sum()


def metrics(prediction, gold, threshold=0.5):
    p = prediction >= threshold
    g = gold > 0.5
    intersection = int((p & g).sum())
    union = int((p | g).sum())
    predicted = int(p.sum())
    gold_cells = int(g.sum())
    return {
        "threshold": threshold,
        "intersection": intersection,
        "union": union,
        "predicted": predicted,
        "gold": gold_cells,
        "iou": 1.0 if union == 0 else intersection / union,
        "dice": 1.0 if predicted + gold_cells == 0 else 2 * intersection / (predicted + gold_cells),
    }


def gold_mask(box):
    """A gold binary mask at 128x128: a disc of radius 0.3*min(w,h) at the box centre."""
    ys = (torch.arange(128) + 0.5) / 128
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    radius = min(x1 - x0, y1 - y0) * 0.30
    dy = ys[:, None] - cy
    dx = ys[None, :] - cx
    return ((dx * dx + dy * dy).sqrt() <= radius).float()


def mask_of(stride, valid_h, valid_w, shape):
    """`Mirage.valid_mask` generalised to the produced feature extent."""
    return C.mask(stride, {"h": valid_h, "w": valid_w}, shape)


def real_dense_inputs(mask4, mask8):
    """The real 512-canvas encoder `D` from the pinned reference graph, plus a synthetic `S4`."""
    with open(REAL_DENSE) as handle:
        stored = json.load(handle)
    case = stored["cases"]["letterbox_identity"]
    if stored["model_sha256"] != C.MODEL_SHA or stored["reference_sha256"] != C.REF_SHA:
        raise SystemExit("the stored encoder output is from a different checkpoint or reference")
    shape = [int(v) for v in case["s8_shape"]]
    if shape != [1, 128, 64, 64]:
        raise SystemExit(f"stored encoder D is {shape}, not the mask contract's [1,128,64,64]")
    d = torch.tensor(case["s8"], dtype=torch.float32).reshape(shape)
    gen = torch.Generator().manual_seed(0x5A17)
    s4 = torch.randn(1, 64, 128, 128, generator=gen) * 2.0
    return d * mask8, s4 * mask4


def synthetic_inputs(seed, kind, mask4, mask8):
    """D and S4 at exactly the contract shapes, from a seeded generator."""
    gen = torch.Generator().manual_seed(seed)
    if kind == "signal":
        # Roughly the order of magnitude the real stride-4 skip carries after `silu`.
        d = torch.randn(1, 128, 64, 64, generator=gen) * 1.5
        s4 = torch.randn(1, 64, 128, 128, generator=gen) * 2.0
    else:
        # A smooth spatial ramp plus noise: every cell carries signal and the two axes are
        # distinguishable, so a transposed coordinate shows up as a large error.
        rows = torch.linspace(-1.0, 1.0, 64)[:, None]
        cols = torch.linspace(-1.0, 1.0, 64)[None, :]
        d = ((rows + 0.5 * cols).expand(1, 128, 64, 64) * 1.2
             + torch.rand(1, 128, 64, 64, generator=gen) * 0.6 - 0.3)
        rows4 = torch.linspace(-1.0, 1.0, 128)[:, None]
        cols4 = torch.linspace(-1.0, 1.0, 128)[None, :]
        s4 = ((rows4 + 0.5 * cols4).expand(1, 64, 128, 128) * 1.5
              + torch.rand(1, 64, 128, 128, generator=gen) * 0.8 - 0.4)
    return d * mask8, s4 * mask4


def case(m, kind, seed, adaptations):
    if kind == "real_dense":
        valid_h, valid_w = 512 - 9, 512 - 35
    elif kind == "signal":
        valid_h, valid_w = VALID_EXTENT
    else:
        valid_h, valid_w = (512, 512)
    mask4 = mask_of(4, valid_h, valid_w, [1, 1, 128, 128])
    mask8 = mask_of(8, valid_h, valid_w, [1, 1, 64, 64])
    if kind == "real_dense":
        d0, s40 = real_dense_inputs(mask4, mask8)
    else:
        d0, s40 = synthetic_inputs(seed, kind, mask4, mask8)
    d = d0.detach().clone().requires_grad_(True)
    s4 = s40.detach().clone().requires_grad_(True)
    params = {n: m.p[n].detach().clone().requires_grad_(True) for n in PARAMS}

    head_fn, head_body = without_inference_mode(R.Mirage.head)
    masks_fn, masks_body = without_inference_mode(R.Mirage.masks)
    if kind == "signal":
        adaptations.append({"method": "Mirage.head", "body": head_body})
        adaptations.append({"method": "Mirage.masks", "body": masks_body})
    if kind == "real_dense":
        adaptations.append({
            "input": "D is the real 512-canvas letterboxed encoder output from "
                     f"{pathlib.Path(REAL_DENSE).name} (cases.letterbox_identity.s8); S4 is synthesised because "
                     "that fixture stores only s4_shape",
        })

    proto, coef = harness_masks(m, d, s4, mask4, mask8, params, head_fn)
    assert proto.shape == (32, 128, 128), proto.shape
    assert coef.shape == (32, 64, 64), coef.shape

    # Identity: the exec'd harness against the untouched reference methods, both on the same
    # inference-mode kernel-dispatch path. This is the whole justification for using a
    # de-decorated copy in the gradient pass.
    reference = untouched_reference(m, d.detach(), s4.detach(), mask4, mask8, BOXES)
    harness = harness_reference(m, d.detach(), s4.detach(), mask4, mask8, params, head_fn)
    identity = {
        "proto": float(np.abs(harness["proto"] - reference["proto"]).max()),
        "coef": float(np.abs(harness["coef"] - reference["coef"]).max()),
    }
    for index, spec in enumerate(BOXES):
        identity[f"box/{spec['name']}/mask"] = float(
            np.abs(harness["masks"][index] - reference["masks"][index]).max()
        )
    # Diagnostic: how far the *value* path under grad mode lands from inference mode. Float32
    # kernel dispatch differs between the two; it is recorded, never used as a tolerance.
    grad_mode_gap = {
        "proto": float(np.abs(proto.detach().numpy() - harness["proto"]).max()),
        "coef": float(np.abs(coef.detach().numpy() - harness["coef"]).max()),
    }

    boxes = []
    losses = []
    first_logits = None
    for index, spec in enumerate(BOXES):
        canvas_box = [float(v) for v in spec["canvas_box"]]
        cell = [int(v) for v in spec["cell"]]
        computed = [min(63, int((canvas_box[1] + canvas_box[3]) / 2 * 64)),
                    min(63, int((canvas_box[0] + canvas_box[2]) / 2 * 64))]
        if computed != cell:
            raise SystemExit(f"{spec['name']}: cell {cell} != floor(centre*64) {computed}")
        logit, probability, inside, centre = composition(coef, proto, canvas_box, cell)
        if index == 0:
            first_logits = logit
        grad_mode_gap[f"box/{spec['name']}/mask"] = float(
            np.abs(probability.detach().numpy() - harness["masks"][index]).max()
        )
        gold = gold_mask(canvas_box)
        loss_full = bce(logit, gold, None)
        loss_box = bce(logit, gold, inside.float())
        losses.append(loss_full)
        losses.append(loss_box)
        numbers = metrics(probability.detach(), gold)
        boxes.append({
            "name": spec["name"],
            "description": spec["description"],
            "canvas_box": canvas_box,
            "cell": cell,
            "centre": [int(centre[0]), int(centre[1])],
            "inside_cells": int(inside.sum()),
            "gold": flat(gold),
            "mask": flat(probability),
            "loss_full": float(loss_full.detach()),
            "loss_box": float(loss_box.detach()),
            "iou": numbers["iou"],
            "dice": numbers["dice"],
            "intersection": numbers["intersection"],
            "union": numbers["union"],
            "predicted": numbers["predicted"],
            "gold_cells": numbers["gold"],
        })
    # One logit grid per case (the first box's): a full comparison of the composition's
    # intermediate without storing 16k floats per box.
    boxes[0]["logits"] = flat(first_logits)

    loss = torch.stack(losses).mean()
    grads = torch.autograd.grad(loss, [d, s4] + [params[n] for n in PARAMS])
    return {
        "valid_extent": [valid_h, valid_w],
        "d_shape": list(d.shape),
        "d": flat(d),
        "s4_shape": list(s4.shape),
        "s4": flat(s4),
        "mask4_shape": list(mask4.shape),
        "mask4": flat(mask4),
        "mask8_shape": list(mask8.shape),
        "mask8": flat(mask8),
        "proto_shape": [1, 32, 128, 128],
        "proto": flat(proto),
        "coef_shape": [1, 32, 64, 64],
        "coef": flat(coef),
        "reference_identity": identity,
        "grad_mode_gap": grad_mode_gap,
        "boxes": boxes,
        "loss": float(loss.detach()),
        "input_gradients": {"d": summary(grads[0]), "s4": summary(grads[1])},
        "gradients": {n: summary(g) for n, g in zip(PARAMS, grads[2:])},
    }


def main():
    global R, REAL_DENSE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="verified Oasis reference.py path")
    ap.add_argument("--checkpoint", required=True, help="verified FP32 checkpoint path")
    ap.add_argument("--real-dense", required=True, help="verified encoder512-dense-reference.json path")
    ap.add_argument("--real-dense-sha256", required=True)
    ap.add_argument("--out", required=True, help="fresh output path; must not exist")
    ap.add_argument("--seed", type=int, default=20261114)
    a = ap.parse_args()
    out_path = require_absent(a.out, "--out")
    if not out_path.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out_path.parent}")
    verify_input_file("--real-dense", a.real_dense, a.real_dense_sha256)
    REAL_DENSE = str(a.real_dense)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    C.configure(a.reference, a.checkpoint)
    R = C.R
    m = R.Mirage(a.checkpoint)
    adaptations = []
    cases = {}
    for kind in ("signal", "dense", "real_dense"):
        payload = case(m, kind, a.seed, adaptations)
        cases[kind] = payload
        print(
            f"case {kind}: valid {payload['valid_extent']} D {payload['d_shape']} "
            f"S4 {payload['s4_shape']} P {payload['proto_shape']} C {payload['coef_shape']} "
            f"loss {payload['loss']:.8f}",
            flush=True,
        )
        print(
            "  identity: "
            + " ".join(f"{k}={v:.3e}" for k, v in payload["reference_identity"].items()),
            flush=True,
        )
        for box in payload["boxes"]:
            print(
                f"  box {box['name']:16s} cells {box['inside_cells']:6d} "
                f"loss_full {box['loss_full']:.6f} loss_box {box['loss_box']:.6f} "
                f"iou {box['iou']:.6f} dice {box['dice']:.6f}",
                flush=True,
            )
    payload = {
        "schema_version": 1,
        "component": "Mirage mask / prototype pathway (gold boxes)",
        "reference_sha256": C.REF_SHA,
        "reference_revision": "3d7967510c10fcdbca48a6ab325287ce3307d9fb",
        "model_sha256": C.MODEL_SHA,
        "torch_version": torch.__version__,
        "seed": a.seed,
        "dtype": "float32",
        "mask_resolution": MASK_RESOLUTION,
        "coefficient_resolution": COEFFICIENT_RESOLUTION,
        "prototypes": 32,
        "parameter_shapes": {n: list(m.p[n].shape) for n in PARAMS},
        "inputs": "synthesised at the contract shapes from a seeded generator; no encoder run",
        "loss_definition": "mean over gold boxes of (bce_full + bce_box)/2, where bce_full "
                           "averages (1-z)*x - log_sigmoid(x) over all 128x128 pixels and "
                           "bce_box averages it over that box's inside cells only. Gold targets "
                           "are a disc of radius 0.3*min(w,h) at the box centre. This objective "
                           "is NOT the reference's: the pinned public source ships no "
                           "segmentation loss and Mirage.masks is inference-only.",
        "cases": cases,
        "adaptations": adaptations,
        "note": "Gold boxes only. No detection head is decoded, no confidence threshold is "
                "chosen, no NMS runs, and no predicted-box or end-to-end segmentation claim is "
                "made here or by the Rust code that consumes this file.",
    }
    write_exclusive_text(out_path, json.dumps(payload))
    print(out_path, out_path.stat().st_size, "bytes", flush=True)
    worst = max(v for c in cases.values() for v in c["reference_identity"].values())
    print(f"worst reference identity {worst:.3e}", flush=True)
    if worst > 1e-6:
        raise SystemExit("the gradient harness is not the pinned reference")


if __name__ == "__main__":
    main()
