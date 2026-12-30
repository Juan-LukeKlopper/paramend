#!/usr/bin/env python3
"""Region-memory fixture (`Mirage.memory`) from the pinned public Oasis reference.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit verified inputs and
exclusive output; upstream arithmetic follows the pinned reference.

The authority for every number here is `reference.py:778-804` (`Mirage.memory`) with its three
helpers `Mirage.fourier:769`, `sincos_2d:509` and `zc_norm:435`. The method body is executed
unchanged; nothing in this script re-derives its arithmetic.

What is this script's own business (all recorded inside the fixture)
--------------------------------------------------------------------
1. **Parameters as leaves.** `Mirage.memory` reads `self.p` and `self.T` (the reference-token
   rows of `embedding/embedding`), so the gradient pass swaps a dict of `requires_grad_(True)`
   clones into the model — the same technique `scripts/reference_neck_fixture.py` and
   `scripts/reference_mask_fixture.py` already use. The method body is untouched.
2. **The loss.** The pinned source ships no region-memory objective: `Mirage.memory` is
   `@torch.inference_mode()` and returns `(M, mvalid, refs)`. The loss here is *this
   fixture's* definition, stated in `loss_definition`, not a claim about the model's
   objective.
3. **The inputs `E`, `D` and `valid`.** These are the *outputs* of the encoder, which is
   verified separately (the separately verified encoder64 and dense-512 references). The `real_letterbox` case therefore reuses the stored
   512-canvas reference encoder output from
   the separately verified 512-canvas dense reference (the same source the mask fixture
   uses for `real_dense`), so the memory slice is compared on real pretrained activations
   without re-running the encoder graph. `dense_synthetic` uses a seeded generator at the same
   shapes with a full valid extent, so every one of the 256 tokens carries signal.
4. **The golden boxes.** Every box is a literal, in canvas-fraction `[x0,y0,x1,y1]`, with a
   `cell` on the stride-8 grid. Nothing decodes a detection head, chooses a confidence
   threshold, or runs NMS.

Identity check
--------------
`Mirage.memory` is decorated `@torch.inference_mode()`, which strips the autograd graph, so the
gradient pass runs a de-decorated copy produced by `inspect.getsource` + `exec` (the technique
`reference_mask_fixture.py` documents). That substitution would be worthless if the copy
drifted, so the fixture also runs the **untouched** `Mirage.memory` on the real model and records
`reference_identity`: the per-block `max|harness - untouched reference|` plus the `mvalid`/`refs`
agreement. The script refuses to write a fixture if a value differs by more than `1e-6`.

Conditioning
------------
Every case is also run in float64 and the per-block / per-gradient `max|f32 - f64|` is recorded
under `conditioning`. Those numbers are the reference's *own* float32 uncertainty, and they are
what the Rust tolerances are derived from. They are not a measurement of the port. The float32
helpers use float32 intermediates (`sincos_2d`, `fourier`), so the float64 run upcasts those
results rather than recomputing them: the recorded gap measures the accumulating arithmetic of
the slice (two 512-wide products, the pooling mean and the `zc_norm` reduction), not the exactness
of the trigonometric constants, which both runs share bit for bit.

Usage
-----
    python3 scripts/reference_semantic_fixture.py --reference <pinned reference.py> --checkpoint <pinned checkpoint> --archive <verified archive> --archive-sha256 <digest> --real-encoder <verified dense reference> --real-encoder-sha256 <digest> --out <fresh output.json>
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import require_absent, sha256_file, verify_input_file, write_exclusive_text  # noqa: E402
import reference_compact_fixtures as C  # noqa: E402

R = None
CACT = None
REAL_ENCODER = None

D_MODEL = R.D_MODEL            # 512
TOKEN_GRID = 16                # reference.py:781 `torch.arange(256) // 16`
TOKENS = TOKEN_GRID * TOKEN_GRID
COEFFICIENT_CHANNELS = 128     # `D[:, i, j]`
COEFFICIENT_RESOLUTION = 64    # `D`'s grid
FOURIER_WIDTH = 64             # `Mirage.fourier`: 4 boxes x (8 sin + 8 cos)
SLOT_FEATURES = COEFFICIENT_CHANNELS + FOURIER_WIDTH  # 192 == slot_proj/kernel's first dim
N_OBJECT_REFS, N_TEXT_REFS = R.N_OBJECT_REFS, R.N_TEXT_REFS
EMBEDDING_ROWS = R.EMBEDDING_ROWS
REF_BASE = EMBEDDING_ROWS - N_OBJECT_REFS - N_TEXT_REFS  # 8203 tokenizer pieces before the refs

# The five tensors `Mirage.memory` reads; `embedding/embedding` only through its ref rows.
PARAMS = ["slot_norm/scale", "slot_pool/kernel", "slot_proj/kernel", "pe_gate",
          "embedding/embedding"]


def f32(x):
    """The float32 value nearest x, as a Python float: a box coordinate no rounding can move."""
    return float(np.float32(x))


# Canvas-fraction boxes. Every coordinate is an exact float32 (a dyadic rational) so the
# reference's `centres >= b[1]` comparisons have no ties to argue about. Eight instances covering
# the structural cases a slot builder gets wrong:
#   panel / icon / title / caption  ordinary regions, each on a different (i, j) coefficient cell
#   whole_canvas                    the entire token grid, i.e. every valid token pooled
#   degenerate                      zero-area box -> the forced centre pixel is the region
#   inverted                        x0 > x1 -> empty extent test -> forced centre pixel
#   masked_centre                   a box whose forced centre pixel is a token `valid` zeroes
BOXES = [
    dict(kind="object", name="panel",
         box=[f32(0.1015625), f32(0.203125), f32(0.453125), f32(0.6015625)], cell=(12, 9)),
    dict(kind="object", name="icon",
         box=[f32(0.625), f32(0.0546875), f32(0.9765625), f32(0.3046875)], cell=(4, 48)),
    dict(kind="object", name="whole_canvas",
         box=[f32(0.0), f32(0.0), f32(1.0), f32(1.0)], cell=(33, 33)),
    dict(kind="object", name="degenerate",
         box=[f32(0.3125), f32(0.3125), f32(0.3125), f32(0.3125)], cell=(30, 30)),
    dict(kind="object", name="inverted",
         box=[f32(0.7), f32(0.3), f32(0.5), f32(0.6)], cell=(20, 20)),
    dict(kind="object", name="masked_centre",
         box=[f32(0.96875), f32(0.96875), f32(0.998046875), f32(0.998046875)], cell=(62, 62)),
    dict(kind="text", name="title",
         box=[f32(0.203125), f32(0.703125), f32(0.796875), f32(0.859375)], cell=(48, 20)),
    dict(kind="text", name="caption",
         box=[f32(0.05078125), f32(0.90234375), f32(0.94921875), f32(0.98046875)], cell=(60, 10)),
]


def without_inference_mode(method):
    """`method` with its `@torch.inference_mode` decorator dropped, body textually unchanged."""
    src = textwrap.dedent(inspect.getsource(method))
    body = "\n".join(line for line in src.splitlines() if not line.strip().startswith("@"))
    ns = dict(R.__dict__)
    exec(body, ns)  # noqa: S102 - the pinned reference source, decorator line removed
    return ns[method.__name__], body


class Swapped:
    """Temporarily point `m.p` / `m.T` at caller-owned tensors."""

    def __init__(self, m, params):
        self.m, self.params = m, params
        self.saved = None

    def __enter__(self):
        self.saved = (self.m.p, self.m.T)
        self.m.p = self.params
        self.m.T = self.params["embedding/embedding"]
        return self.m

    def __exit__(self, *exc):
        self.m.p, self.m.T = self.saved
        return False


def flat(t):
    return [float(v) for v in t.detach().reshape(-1).tolist()]


def digest(t):
    """SHA-256 over the tensor's float32 little-endian bytes, so a value is pinned exactly."""
    return hashlib.sha256(np.ascontiguousarray(
        t.detach().to(torch.float32).numpy().astype("<f4")).tobytes()).hexdigest()


def real_inputs():
    """The stored real 512-canvas letterboxed encoder output: `E [256,512]`, `D [128,64,64]`."""
    with open(REAL_ENCODER) as handle:
        stored = json.load(handle)
    if stored["model_sha256"] != C.MODEL_SHA or stored["reference_sha256"] != C.REF_SHA:
        raise SystemExit("the stored encoder output is from a different checkpoint or reference")
    case = stored["cases"]["letterbox_identity"]
    if [int(v) for v in case["e_shape"]] != [1, TOKENS, D_MODEL]:
        raise SystemExit(f"stored E is {case['e_shape']}")
    e = torch.tensor(case["e"], dtype=torch.float32).reshape(case["e_shape"])[0]
    d = torch.tensor(case["s8"], dtype=torch.float32).reshape(case["s8_shape"])[0]
    valid = torch.tensor(case["mask32"], dtype=torch.float32).reshape(-1).bool()
    assert e.shape == (TOKENS, D_MODEL)
    assert d.shape == (COEFFICIENT_CHANNELS, COEFFICIENT_RESOLUTION, COEFFICIENT_RESOLUTION)
    return (e, d, valid,
            pathlib.Path(REAL_ENCODER).name
            + "#cases/letterbox_identity (real pretrained encoder output, letterbox extent)")


def synthetic_inputs(seed):
    """`E`, `D` at the contract shapes from a seeded generator, with a full valid extent."""
    gen = torch.Generator().manual_seed(seed)
    e = torch.randn(TOKENS, D_MODEL, generator=gen) * 1.7
    d = torch.randn(COEFFICIENT_CHANNELS, COEFFICIENT_RESOLUTION, COEFFICIENT_RESOLUTION,
                    generator=gen) * 2.0
    return (e, d, torch.ones(TOKENS, dtype=torch.bool),
            "seeded generator (torch.Generator().manual_seed(%d)), full valid extent" % seed)


def target(shape, offset=0):
    """A deterministic, exactly-representable target: entries in {-0.75, -0.5, ..., 0.75}."""
    n = 1
    for value in shape:
        n *= value
    return torch.tensor([((i + offset) % 7 - 3) * 0.25 for i in range(n)],
                        dtype=torch.float32).reshape(shape)


def split_boxes():
    return ([bx for bx in BOXES if bx["kind"] == "object"],
            [bx for bx in BOXES if bx["kind"] == "text"])


def regions(e, valid):
    """The reference's own region rule, evaluated here only to *report* it in the fixture.

    A diagnostic mirror of `reference.py:788-796`, never an input to the reference run: the
    numbers this fixture pins come from executing `Mirage.memory` itself.
    """
    centres = (torch.arange(TOKEN_GRID) + 0.5) / TOKEN_GRID
    out = []
    for bx in BOXES:
        b = bx["box"]
        inside = ((centres[:, None] >= b[1]) & (centres[:, None] <= b[3])
                  & (centres[None, :] >= b[0]) & (centres[None, :] <= b[2])).flatten()
        centre = (min(TOKEN_GRID - 1, int((b[1] + b[3]) / 2 * TOKEN_GRID)) * TOKEN_GRID
                  + min(TOKEN_GRID - 1, int((b[0] + b[2]) / 2 * TOKEN_GRID)))
        inside[centre] = True
        extent = int(inside.sum())
        inside &= valid
        forced = False
        if not inside.any():
            inside[centre] = True
            forced = True
        out.append(dict(name=bx["name"], kind=bx["kind"], canvas_box=bx["box"],
                        cell=list(bx["cell"]), centre_token=centre, extent_cells=extent,
                        pooled_cells=int(inside.sum()), forced_centre=forced,
                        pooled_indices=[int(i) for i in torch.nonzero(inside).flatten()]))
    return out


def run(memory_fn, m, e, d, valid, params, objects, texts, vocab):
    """One `Mirage.memory` call with caller-owned parameter leaves and `E`/`D` leaves."""
    enc = dict(E=e[None], D=d[None], valid=valid)
    with Swapped(m, params):
        return memory_fn(m, enc, objects, texts, vocab)


def evaluate(memory_fn, m, e, d, valid, params, objects, texts, vocab):
    e = e.detach().clone().requires_grad_(True)
    d = d.detach().clone().requires_grad_(True)
    M, mvalid, refs = run(memory_fn, m, e, d, valid, params, objects, texts, vocab)
    cells, slots = M[:TOKENS], M[TOKENS:]
    loss_cells = (cells * target(cells.shape)).mean()
    loss_slots = (slots * target(slots.shape, offset=3)).mean()
    loss = loss_cells + loss_slots
    leaves = {n: params[n] for n in PARAMS}
    grads = torch.autograd.grad(loss, [e, d] + [leaves[n] for n in PARAMS])
    table_gradient = grads[2 + PARAMS.index("embedding/embedding")]
    piece_gradient = table_gradient[:REF_BASE]
    return dict(
        cells=cells, slots=slots, mvalid=mvalid, refs=[int(r) for r in refs],
        loss=float(loss.detach()), loss_cells=float(loss_cells.detach()),
        loss_slots=float(loss_slots.detach()),
        grad_e=grads[0], grad_d=grads[1],
        grads={n: g for n, g in zip(PARAMS, grads[2:]) if n != "embedding/embedding"},
        grad_embedding_reference_rows=table_gradient[REF_BASE:EMBEDDING_ROWS],
        piece_gradient_is_zero=bool(piece_gradient.numel() > 0
                                   and float(piece_gradient.abs().max()) == 0.0),
        piece_gradient_absmax=float(piece_gradient.abs().max()) if piece_gradient.numel() else 0.0,
    )


def reference_identity(m, e, d, valid, objects, texts, vocab, blocks):
    """The exec'd harness against the untouched `Mirage.memory`, on the real model parameters."""
    enc = dict(E=e[None], D=d[None], valid=valid)
    M, mvalid, refs = R.Mirage.memory(m, enc, objects, texts, vocab)
    return {
        "cells": float((M[:TOKENS] - blocks["cells"].detach()).abs().max()),
        "slots": float((M[TOKENS:] - blocks["slots"].detach()).abs().max()),
        "mvalid_equal": bool(torch.equal(mvalid, blocks["mvalid"].detach())),
        "refs_equal": [int(r) for r in refs] == blocks["refs"],
    }


def case(m, memory_fn, name, seed, vocab):
    if name == "real_letterbox":
        e0, d0, valid, source = real_inputs()
    else:
        e0, d0, valid, source = synthetic_inputs(seed)
    objects, texts = split_boxes()

    params32 = {n: m.p[n].detach().clone().requires_grad_(True) for n in PARAMS}
    blocks32 = evaluate(memory_fn, m, e0, d0, valid, params32, objects, texts, vocab)

    params64 = {n: m.p[n].to(torch.float64).requires_grad_(True) for n in PARAMS}
    blocks64 = evaluate(memory_fn, m, e0.to(torch.float64), d0.to(torch.float64), valid,
                        params64, objects, texts, vocab)

    def gap(a, b):
        return float((a.detach().double() - b.detach().double()).abs().max())

    conditioning = {
        "cells": gap(blocks32["cells"], blocks64["cells"]),
        "slots": gap(blocks32["slots"], blocks64["slots"]),
        "loss": abs(blocks32["loss"] - blocks64["loss"]),
        "gradient_e": gap(blocks32["grad_e"], blocks64["grad_e"]),
        "gradient_d": gap(blocks32["grad_d"], blocks64["grad_d"]),
        "gradient_embedding_reference_rows": gap(blocks32["grad_embedding_reference_rows"],
                                                 blocks64["grad_embedding_reference_rows"]),
    }
    magnitudes = {
        "cells_absmax": float(blocks32["cells"].abs().max()),
        "slots_absmax": float(blocks32["slots"].abs().max()),
        "gradient_e_absmax": float(blocks32["grad_e"].abs().max()),
        "gradient_d_absmax": float(blocks32["grad_d"].abs().max()),
    }
    for n in PARAMS:
        g = (blocks32["grad_embedding_reference_rows"] if n == "embedding/embedding"
             else blocks32["grads"][n])
        conditioning["gradient_" + n] = gap(
            g, blocks64["grad_embedding_reference_rows"] if n == "embedding/embedding"
            else blocks64["grads"][n])
        magnitudes["gradient_" + n + "_absmax"] = float(g.abs().max())
        magnitudes["gradient_" + n + "_l2"] = float(g.norm())

    identity = reference_identity(m, e0, d0, valid, objects, texts, vocab, blocks32)
    row_norms = blocks32["grad_embedding_reference_rows"].norm(dim=1)
    used_rows = sorted(int(i) + REF_BASE for i in torch.nonzero(row_norms > 0).flatten())
    return {
        "name": name,
        "input_source": source,
        "e_shape": list(e0.shape),
        "e": flat(e0),
        "d_shape": list(d0.shape),
        "d": flat(d0),
        "valid_shape": list(valid.shape),
        "valid": [bool(v) for v in valid],
        "boxes": regions(e0, valid),
        "cells_shape": list(blocks32["cells"].shape),
        "cells": flat(blocks32["cells"]),
        "slots_shape": list(blocks32["slots"].shape),
        "slots": flat(blocks32["slots"]),
        "mvalid": [bool(v) for v in blocks32["mvalid"]],
        "refs": blocks32["refs"],
        "loss": blocks32["loss"],
        "loss_cells": blocks32["loss_cells"],
        "loss_slots": blocks32["loss_slots"],
        "input_gradient_e_shape": list(blocks32["grad_e"].shape),
        "input_gradient_e": flat(blocks32["grad_e"]),
        "input_gradient_d_shape": list(blocks32["grad_d"].shape),
        "input_gradient_d": flat(blocks32["grad_d"]),
        "parameter_gradients": {
            n: flat(blocks32["grad_embedding_reference_rows"]) if n == "embedding/embedding"
            else flat(blocks32["grads"][n])
            for n in PARAMS
        },
        "parameter_gradient_shapes": {
            n: (list(blocks32["grad_embedding_reference_rows"].shape)
                if n == "embedding/embedding" else list(blocks32["grads"][n].shape))
            for n in PARAMS
        },
        "embedding_gradient_rows_with_gradient": used_rows,
        "embedding_piece_rows_with_gradient_zero": bool(
            blocks32["piece_gradient_is_zero"]),
        "embedding_piece_gradient_absmax": blocks32["piece_gradient_absmax"],
        "reference_identity": identity,
        "conditioning": conditioning,
        "magnitudes": magnitudes,
    }


def main():
    global R, CACT, REAL_ENCODER
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="verified Oasis reference.py path")
    ap.add_argument("--checkpoint", required=True, help="verified FP32 checkpoint path")
    ap.add_argument("--archive", required=True, help="verified canonical archive path")
    ap.add_argument("--archive-sha256", required=True)
    ap.add_argument("--real-encoder", required=True, help="verified encoder512-dense-reference.json path")
    ap.add_argument("--real-encoder-sha256", required=True)
    ap.add_argument("--out", required=True, help="fresh output path; must not exist")
    ap.add_argument("--seed", type=int, default=20261114)
    a = ap.parse_args()
    out_path = require_absent(a.out, "--out")
    if not out_path.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out_path.parent}")
    verify_input_file("--archive", a.archive, a.archive_sha256)
    verify_input_file("--real-encoder", a.real_encoder, a.real_encoder_sha256)
    CACT = str(a.archive)
    REAL_ENCODER = str(a.real_encoder)
    torch.set_num_threads(2)
    C.configure(a.reference, a.checkpoint)
    R = C.R
    m = R.Mirage(a.checkpoint)

    arc = R.Archive(CACT)
    vocab = R.vocab_of(arc)
    memory_fn, memory_body = without_inference_mode(R.Mirage.memory)
    print(f"vocab: {vocab.n_pieces} pieces, ref_base {vocab.ref_base}, "
          f"embedding rows {vocab.size}", flush=True)

    cases = {}
    for name in ("real_letterbox", "dense_synthetic"):
        payload = case(m, memory_fn, name, a.seed, vocab)
        cases[name] = payload
        identity = payload["reference_identity"]
        print(f"case {name}: E {payload['e_shape']} D {payload['d_shape']} "
              f"valid {sum(payload['valid'])}/{len(payload['valid'])} "
              f"slots {payload['slots_shape']} loss {payload['loss']:.8f}", flush=True)
        print("  identity: " + " ".join(f"{k}={v}" for k, v in identity.items()), flush=True)
        print("  regions: " + " ".join(
            f"{b['name']}={b['pooled_cells']}{'F' if b['forced_centre'] else ''}"
            for b in payload["boxes"]), flush=True)
        print("  conditioning: " + " ".join(f"{k}={v:.3e}" for k, v in
                                            payload["conditioning"].items()), flush=True)
        print("  magnitudes: " + " ".join(f"{k}={v:.3e}" for k, v in
                                          payload["magnitudes"].items()), flush=True)
        print("  embedding rows with gradient: "
              f"{payload['embedding_gradient_rows_with_gradient']} "
              f"(piece rows zero: {payload['embedding_piece_rows_with_gradient_zero']})",
              flush=True)

    parameters = {}
    for name in PARAMS:
        t = m.p[name]
        parameters[name] = {
            "shape": list(t.shape),
            "elements": int(t.numel()),
            "sha256_f32_le": digest(t),
            "absmax": float(t.abs().max()),
            "min": float(t.min()),
            "max": float(t.max()),
        }
    reference_block = m.p["embedding/embedding"][REF_BASE:EMBEDDING_ROWS]
    parameters["embedding/embedding"]["reference_rows"] = {
        "range": [REF_BASE, EMBEDDING_ROWS],
        "sha256_f32_le": digest(reference_block),
        "shape": list(reference_block.shape),
    }
    parameters["embedding/embedding"]["piece_rows"] = {
        "range": [0, REF_BASE],
        "sha256_f32_le": digest(m.p["embedding/embedding"][:REF_BASE]),
    }

    payload = {
        "schema_version": 1,
        "component": "Mirage region memory (`Mirage.memory`, slot construction)",
        "generated_by": "scripts/reference_semantic_fixture.py",
        "reference_sha256": C.REF_SHA,
        "reference_revision": "3d7967510c10fcdbca48a6ab325287ce3307d9fb",
        "model_sha256": C.MODEL_SHA,
        "cact_sha256": sha256_file(CACT),
        "torch_version": torch.__version__,
        "seed": a.seed,
        "dtype": "float32",
        "d_model": D_MODEL,
        "token_grid": TOKEN_GRID,
        "tokens": TOKENS,
        "slot_features": SLOT_FEATURES,
        "coefficient_channels": COEFFICIENT_CHANNELS,
        "coefficient_resolution": COEFFICIENT_RESOLUTION,
        "vocab": {
            "pieces": vocab.n_pieces,
            "embedding_rows": vocab.size,
            "ref_base": vocab.ref_base,
            "object_refs": N_OBJECT_REFS,
            "text_refs": N_TEXT_REFS,
        },
        "parameter_shapes": {n: list(m.p[n].shape) for n in PARAMS},
        "parameters": parameters,
        "adaptations": [
            {"method": "Mirage.memory", "body": memory_body,
             "why": "the pinned method is decorated @torch.inference_mode(), which strips the "
                    "autograd graph; the gradient pass needs a differentiable copy of the same "
                    "text. reference_identity proves the copy reproduces the untouched method."},
            {"inputs": "E/D/valid are encoder outputs, not re-derived here",
             "why": "the encoder is verified separately; the memory slice's own contract is "
                    "(E, D, valid, boxes) -> (M, mvalid, refs)"},
            {"float64": "the float32-only helpers (sincos_2d, fourier) are upcast, not "
                        "recomputed, so the conditioning gap measures the slice's accumulating "
                        "arithmetic rather than the exactness of the trigonometric constants"},
        ],
        "loss_definition": "mean(cells * target_cells) + mean(slots * target_slots) where "
                           "target[j] = ((j + offset) % 7 - 3) * 0.25 (offset 0 for the cells "
                           "block, 3 for the slots block) and each mean is over that block's "
                           "own element count. This objective is NOT the reference's: the "
                           "pinned public source ships no region-memory loss and Mirage.memory "
                           "is inference-only.",
        "cases": cases,
        "note": "The slot block of M carries `zc_norm(z, slot_norm/scale) + sqrt(512) * T[ref]`; "
                "`slot_norm/scale` reaches 52.16 in this checkpoint, so a slot's magnitude is "
                "~200 while `z`'s is ~25. That gain is why the slot tolerances are stated "
                "separately from the cells tolerances.",
    }
    write_exclusive_text(out_path, json.dumps(payload))
    print(out_path, out_path.stat().st_size, "bytes", flush=True)

    value_keys = ("cells", "slots")
    worst = max(max(v for k, v in c["reference_identity"].items() if k in value_keys)
                for c in cases.values())
    print(f"worst reference identity {worst:.3e}", flush=True)
    for c in cases.values():
        identity = c["reference_identity"]
        if not (identity["mvalid_equal"] and identity["refs_equal"]):
            raise SystemExit("the harness disagrees with the reference on mvalid/refs")
        if not c["embedding_piece_rows_with_gradient_zero"]:
            raise SystemExit("a tokenizer embedding row received a gradient")
    if worst > 1e-6:
        raise SystemExit("the gradient harness is not the pinned reference")


if __name__ == "__main__":
    main()
