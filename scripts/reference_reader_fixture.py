#!/usr/bin/env python3
"""Synthetic/checkpoint OCR reader fixture from the pinned public Oasis reference.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Pillow is an external image dependency (MIT-CMU; see
LICENSES/Pillow-MIT-CMU.txt). Changes: fixture/harness code with explicit verified paths and
exclusive output; upstream arithmetic follows the pinned reference.

Synthetic mode checks the checkpoint hash without using its weights. It verifies reference.py
and canonical archive bytes before importing or parsing them. No private path default exists and
an existing output is refused.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import struct
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
tensor_fn = F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    load_verified_reference,
    require_absent,
    verify_archive,
    verify_checkpoint,
    write_exclusive_text,
)

REF = None
CKPT = None
CACT = None
R = None

REF_SHA = "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62"
MODEL_SHA = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"
ARCHIVE_SHA = "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237"
REVISION = "3d7967510c10fcdbca48a6ab325287ce3307d9fb"
PREFIX = "reader/"

# The 30 reader tensors, exact checkpoint names and shapes
# (from the checkpoint parameter inventory; grep '"reader/').
PARAM_SHAPES = {
    "reader/w0": (3, 3, 3, 32),
    "reader/stage_norm_0/scale": (32,),
    "reader/stage_norm_1/scale": (64,),
    "reader/stage_norm_2/scale": (128,),
    "reader/stage_norm_3/scale": (384,),
    "reader/dw_0": (3, 3, 1, 32),
    "reader/dw_1": (3, 3, 1, 64),
    "reader/dw_2": (3, 3, 1, 128),
    "reader/pw_0/kernel": (32, 64),
    "reader/pw_1/kernel": (64, 128),
    "reader/pw_2/kernel": (128, 384),
    "reader/final_norm/scale": (384,),
    "reader/out/kernel": (384, 307),
    "reader/out/bias": (307,),
}
for _b in range(4):
    PARAM_SHAPES[f"reader/norm_{_b}/scale"] = (384,)
    PARAM_SHAPES[f"reader/mix_{_b}"] = (1, 5, 1, 384)
    PARAM_SHAPES[f"reader/up_{_b}/kernel"] = (384, 768)
    PARAM_SHAPES[f"reader/down_{_b}/kernel"] = (384, 384)

# Recipes. Every value is `((i*stride + offset) % modulus - centre) * scale` with `scale` a
# power of two and `|k| <= 2^24`, so the result is exact in F32 in any language.
#
# The modulus is the conditioning knob and it must be COPRIME to the channel count. The first
# version used `modulus 17` for the weights and produced a fixture that was measurable but not
# decidable: the output layer `out/kernel: (384, 307)` is read C-order, so
# `kernel[c*384 + r]` depends on the flat index modulo 17, and 307 = 18*17 + 1 means class `c`
# and class `c + 17` get the *bit-identical* weight column and the same bias. Logits then tie in
# 17-wide families: 75 of 80 frames had two or more classes at exactly the same maximum, and the
# winning id was whichever one `torch.argmax` (whose tie-break is implementation- and
# thread-count-dependent) happened to return. The recorded `label_path` and `text` were therefore
# not a function of the logits at all — `Mirage.read`'s own `argmax` returned five different
# texts from the same input at thread counts 1, 2, 3, 4 and 8. See `guards` below, which now
# refuses a recipe that produces any such tie.
#
# 541 and 167 are prime and are not divisors of any tensor length used here (384, 307, 768, 320,
# 48, 80), so no two coordinates alias; `guards` checks the aliasing directly rather than
# relying on that reasoning.
#
# The weight scale is 1/1024. `conditioning_check` measures the reason: the fixture must sit far
# enough inside the Rust tolerances that the reference's own float32-versus-float64 spread cannot
# decide a comparison. At 1/1024 that spread is 3.3e-6 against a logits bound of 1.3e-4, i.e.
# 2.6% of the tolerance. This is a precondition on the *fixture*, not a tolerance: the tolerances
# in the Rust module are fixed independently of it.
WEIGHT_RECIPE = {"stride": 31, "offset": 13, "modulus": 541, "centre": 270, "scale": 0.0009765625}
# The recipe the conditioning check rejects, kept so the rejection is reproducible.
REJECTED_WEIGHT_RECIPE = {"stride": 31, "offset": 13, "modulus": 541, "centre": 270, "scale": 0.015625}
# One input recipe for every case, so `--mode synthetic` and `--mode checkpoint` share the exact
# same `[B,3,48,320]` tensor and the frames, crop and act_quant sections all use one stream.
INPUT_RECIPE = {"stride": 73, "offset": 7, "modulus": 167, "centre": 83, "scale": 0.0625}
# Kept only because `frames_case`'s B=2 signature still takes a recipe; `frames` uses INPUT_RECIPE
# for both batch sizes so that B=1 and B=2 differ only in how many samples are stacked.
INPUT_RECIPE_B2 = dict(INPUT_RECIPE)
Z_RECIPE = {"stride": 53, "offset": 17, "modulus": 37, "centre": 18, "scale": 0.0625}
IMAGE_RECIPE = {"stride": 7, "offset": 3, "modulus": 256, "centre": 0, "scale": 1.0}

FEATURE_CHANNELS = 384
TOKENS = 80
CLASSES = 307


def sequence(shape, recipe):
    """`((i*stride + offset) % modulus - centre) * scale` in F32, element order = C order."""
    n = int(np.prod(shape)) if len(shape) else 1
    i = np.arange(n, dtype=np.int64)
    k = (i * recipe["stride"] + recipe["offset"]) % recipe["modulus"] - recipe["centre"]
    return (k.astype(np.float32) * np.float32(recipe["scale"])).reshape(shape)


def sha_f32(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def flat(t):
    return [float(v) for v in np.asarray(t.detach().cpu(), dtype=np.float32).reshape(-1)]


def synthetic_weights(kind):
    """The 30 tensors for a synthetic case, as torch F32 tensors."""
    out = {}
    for name, shape in PARAM_SHAPES.items():
        if kind == "synthetic":
            out[name] = torch.from_numpy(sequence(shape, WEIGHT_RECIPE).copy())
        elif kind == "synthetic_head_only":
            # Zero everywhere except the output bias: every normalisation then sees an exactly
            # zero tensor and returns exactly zero, `silu(0) = 0`, and every matmul has a zero
            # operand, so the logits are `0 @ out/kernel + out/bias` = the bias on every frame.
            if name == "reader/out/bias":
                out[name] = torch.from_numpy(sequence(shape, WEIGHT_RECIPE).copy())
            else:
                out[name] = torch.zeros(*shape)
        elif kind == "synthetic_zero_up_down":
            # The four token blocks' `up_*`/`down_*` matrices set to zero: each block's residual
            # contribution vanishes, so the output is the layer-normed token tensor unchanged.
            if "/up_" in name or "/down_" in name:
                out[name] = torch.zeros(*shape)
            else:
                out[name] = torch.from_numpy(sequence(shape, WEIGHT_RECIPE).copy())
        else:
            raise SystemExit(f"unknown synthetic kind {kind}")
    return out


def checkpoint_weights(path):
    from safetensors.torch import load_file

    weights = load_file(path)
    missing = sorted(set(PARAM_SHAPES) - set(weights))
    if missing:
        raise SystemExit(f"checkpoint is missing {missing}")
    out = {}
    for name, shape in PARAM_SHAPES.items():
        if tuple(weights[name].shape) != tuple(shape):
            raise SystemExit(f"{name}: checkpoint shape {tuple(weights[name].shape)} != {shape}")
        out[name] = weights[name].float()
    return out


def weights_for(kind, checkpoint):
    if kind == "checkpoint":
        if checkpoint is None:
            raise SystemExit("checkpoint mode requires --checkpoint")
        return checkpoint_weights(checkpoint)
    return synthetic_weights(kind)


def blocks(z, w):
    """`Reader.forward:1068-1074` verbatim, with explicit parameters.

    Only the parameter source differs (`w[...]` instead of `self.w(...)`), so this is the
    reference's own block loop. It isolates the depthwise-conv1d / GLU / residual wiring.
    """
    for b in range(4):
        h = R.zc_norm(z, w[f"reader/norm_{b}/scale"])
        k = w[f"reader/mix_{b}"][0, :, 0, :]
        h = F.conv1d(F.pad(h.transpose(1, 2), (2, 2)), k.T[:, None, :], groups=384).transpose(1, 2)
        vg = h @ w[f"reader/up_{b}/kernel"]
        z = z + (vg[..., :384] * F.silu(vg[..., 384:])) @ w[f"reader/down_{b}/kernel"]
    return z


def frames_forward(w, j):
    """`Reader.forward` transcribed with explicit parameters and no nn.Module.

    Only the parameter source differs from `Reader.forward:1062-1074`, so this is the
    reference's own arithmetic; it is used where a dtype other than F32 is needed, because
    `Reader.__init__` forces `.float()` on every parameter it is given.
    """
    G = R.cnorm(R.conv3(j, w["reader/w0"], (2, 2)), w["reader/stage_norm_0/scale"])
    for k, stride in enumerate(((2, 2), (2, 1), (2, 1))):
        y = R.dwconv(tensor_fn.silu(G), w[f"reader/dw_{k}"], stride)
        G = R.cnorm(R.pw(y, w[f"reader/pw_{k}/kernel"]), w[f"reader/stage_norm_{k+1}/scale"])
    Z = tensor_fn.silu(G).mean(2).transpose(1, 2)
    for b in range(4):
        h = R.zc_norm(Z, w[f"reader/norm_{b}/scale"])
        kk = w[f"reader/mix_{b}"][0, :, 0, :]
        h = tensor_fn.conv1d(tensor_fn.pad(h.transpose(1, 2), (2, 2)), kk.T[:, None, :], groups=384).transpose(1, 2)
        vg = h @ w[f"reader/up_{b}/kernel"]
        Z = Z + (vg[..., :384] * tensor_fn.silu(vg[..., 384:])) @ w[f"reader/down_{b}/kernel"]
    return R.zc_norm(Z, w["reader/final_norm/scale"]) @ w["reader/out/kernel"] + w["reader/out/bias"]


def conditioning_check(recipe, label, input_recipe):
    """The reference graph in float32 against itself in float64, on one recipe.

    A float32 port cannot be held to a bound tighter than the reference's own float32 departure
    from the exact answer, so this measures that floor for the fixture's weights. If it is not
    small next to the Rust tolerances the fixture cannot distinguish a correct port from a
    rounding artefact, and the recipe is rejected rather than the tolerance relaxed.
    """
    w32 = {k: torch.from_numpy(sequence(s, recipe).astype(np.float32).copy())
           for k, s in PARAM_SHAPES.items()}
    j32 = torch.from_numpy(sequence((1, 3, 48, 320), input_recipe).astype(np.float32).copy())
    w64 = {k: v.double() for k, v in w32.items()}
    with torch.no_grad():
        out32 = frames_forward(w32, j32)
        out64 = frames_forward(w64, j32.double())
    delta = (out32.double() - out64).abs()
    return {
        "label": label,
        "weight_scale": recipe["scale"],
        "max_absolute": float(delta.max()),
        "l2_relative": float(delta.norm() / out64.norm()),
        "reference_max_absolute": float(out64.abs().max()),
        "token_stream_max_absolute": float(out64.abs().max()),
        "accept": bool(float(delta.max()) < 1e-4),
    }


# ---------------------------------------------------------------------------------------------
# Guards: a fixture is only usable if its *decisions* are stable, not merely its floats.
#
# Two separate failures motivated these. Both were invisible to a float comparison and both made
# the recorded answer a property of the harness rather than of the model:
#
#   * degenerate argmax. `out/kernel` is `(384, 307)` read C-order, so with a weight modulus that
#     divides 384 the column for class `c` repeats with period `modulus` across the 307 classes.
#     With `modulus = 17` and 307 = 18*17 + 1, 290 of 290 class pairs `(c, c+17)` had identical
#     columns and identical bias, so most frames tied at the maximum and `argmax` picked by
#     index order under whatever tie-break the BLAS kernel chose.
#   * tying rounding. `Reader.aq` snaps `round(g/s)` where `s = peak/127`. If `g/s` lands exactly
#     on a half-integer the code is decided by the last bit of the matmul, so the recorded integer
#     is not reproducible. The first fixture's `channels_32` case had 120 of 1024 coordinates at
#     an exact half.
#
# Both are rejected here, on the recipe, before any case is written. They are properties of the
# fixture, not of the port, so failing them is a fixture defect and never a reason to relax a
# tolerance in `reader.rs`.
# ---------------------------------------------------------------------------------------------
LOGITS_ABSOLUTE = 1e-4
LOGITS_RELATIVE = 1e-5
# `GUARD_GAP_MULTIPLE` follows from the tolerance, not from taste. If a port may differ from the
# reference by up to `allowed` on each logit, then a frame cannot change its argmax unless
# `top1 - top2 <= 2*allowed` (top1 falls by `allowed` while top2 rises by `allowed`). So
# `min_gap_multiple > 2` is the *necessary* condition for the recorded label path to be a property
# of the logits. `4.0` is twice that: a case must survive a port four times worse than the bound
# before its decoded text could flip. The synthetic fixture clears this by 750x and the real
# checkpoint by 3.5x, so the threshold is a floor rather than a filter.
GUARD_GAP_MULTIPLE = 4.0
GUARD_CONDITIONING = 0.25     # reference f32-vs-f64 spread, as a fraction of the logits bound


def _hadamard_integer(n):
    h = np.array([[1]], dtype=np.int64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


HADAMARD_128 = _hadamard_integer(128)


def act_quant_tie_distance(shape, recipe):
    """Smallest exact distance from any `round(g/s)` argument to a half-integer, in `r` units.

    `Reader.aq` is rotation -> per-group scale -> round. Every input here is an integer times a
    power of two, so `g` is an integer multiple of one positive constant and `s` is `peak/127`
    with `peak` an integer: `r = sum_j H[t,j]*x[j] * 127 / max_t|...|` is an exact rational whose
    denominator divides the group peak. `r` is therefore EXACTLY `n + 1/2` for some coordinates,
    and there `torch.round`'s answer depends on which side the float32 matmul landed. Computing
    the rational exactly gives the margin for free.

    Returns `(minimum distance, count of exact ties)`. A zero distance means the case cannot be
    used: the recorded code is a rounding artefact.
    """
    n = int(np.prod(shape))
    index = np.arange(n, dtype=np.int64)
    k = ((index * recipe["stride"] + recipe["offset"]) % recipe["modulus"]
         - recipe["centre"]).reshape(shape)
    width = shape[-1]
    padded = -(-width // 128) * 128
    rows = int(np.prod(shape[:-1]))
    groups = padded // 128
    xp = np.zeros((rows, padded), dtype=np.int64)
    xp[:, :width] = k.reshape(rows, width)
    rotated = np.empty((rows, groups, 128), dtype=np.int64)
    for group in range(groups):
        rotated[:, group, :] = xp[:, group * 128:(group + 1) * 128] @ HADAMARD_128
    peak = np.abs(rotated).max(axis=-1, keepdims=True)
    # r*2 = 254*S/peak; distance to the nearest odd integer, in units of 1/peak.
    numerator = 254 * rotated
    quotient = np.floor_divide(numerator, peak)
    odd = (quotient % 2) != 0
    below = np.where(odd, quotient, quotient - 1)
    above = np.where(odd, quotient, quotient + 1)
    distance = np.minimum(np.abs(numerator - below * peak), np.abs(above * peak - numerator))
    ties = int((distance == 0).sum())
    scale = float(peak.max())
    return (float(distance.min()) / scale / 2.0, ties)


def guard_frames(weights, recipe, batch, label):
    """Reject a frames case whose argmax decision is not separated by the logits bound.

    Three things are measured, any of which disqualifies the case:

    * `min_gap`: the smallest `top1 - top2` over all frames, as a multiple of
      `LOGITS_ABSOLUTE + LOGITS_RELATIVE*max|logit|`. A port inside the tolerance must not be able
      to change any frame's argmax, so this has to exceed 1.
    * `exact_ties`: frames with two or more classes at exactly the same maximum. Any nonzero
      count makes the recorded id an argmax tie-break artefact.
    * `path_stable`: the reference's own float32 and float64 evaluations must give the same path,
      which is the cheapest independent check that the decision is not a rounding accident.
    """
    j = torch.from_numpy(sequence((batch, 3, 48, 320), recipe).astype(np.float32).copy())
    w64 = {k: v.double() for k, v in weights.items()}
    with torch.no_grad():
        out32 = frames_forward(weights, j)
        out64 = frames_forward(w64, j.double())
    allowed = LOGITS_ABSOLUTE + LOGITS_RELATIVE * float(out64.abs().max())
    gap = float("inf")
    exact_ties = 0
    for b in range(batch):
        rows = out32[b].double()
        ordered = torch.sort(rows, dim=-1, descending=True).values
        gap = min(gap, float((ordered[:, 0] - ordered[:, 1]).min()))
        maxima = rows.max(dim=-1, keepdim=True).values
        exact_ties += int(sum(1 for t in range(rows.shape[0])
                              if int((rows[t] == maxima[t]).sum()) > 1))
    conditioning = float((out32.double() - out64).abs().max())
    path_stable = torch.equal(out32.argmax(-1), out64.argmax(-1))
    result = {
        "case": label,
        "batch": batch,
        "logits_max_absolute": float(out64.abs().max()),
        "allowed": allowed,
        "min_gap": gap,
        "min_gap_multiple": gap / allowed,
        "exact_ties": exact_ties,
        "f32_vs_f64_max": conditioning,
        "f32_vs_f64_fraction": conditioning / allowed,
        "path_stable": bool(path_stable),
    }
    result["accept"] = bool(
        exact_ties == 0
        and path_stable
        and gap >= GUARD_GAP_MULTIPLE * allowed
        and conditioning <= GUARD_CONDITIONING * allowed
    )
    return result


def guard_aliasing(weights):
    """Reject weights whose output layer maps two classes to the same logit by construction.

    `out/kernel` is `(384, 307)` and the reference reads it as `normalised @ kernel`, i.e. one
    column per class. If two columns and the two bias entries are bit-identical the classes are
    indistinguishable and `argmax` is a tie-break, not a prediction.
    """
    kernel = weights["reader/out/kernel"].numpy()
    bias = weights["reader/out/bias"].numpy()
    classes = kernel.shape[1]
    duplicates = []
    for c in range(classes):
        for other in range(c + 1, classes):
            if np.array_equal(kernel[:, c], kernel[:, other]) and bias[c] == bias[other]:
                duplicates.append([c, other])
    return {
        "classes": classes,
        "distinct_bias_entries": len(set(bias.tolist())),
        "duplicate_class_pairs": duplicates,
        "passed": not duplicates,
    }


def guard_act_quant(cases):
    """Reject any `Reader.aq` case whose integer codes are decided by float noise."""
    report = {}
    passed = True
    for name, case in cases.items():
        shape = tuple(case["shape"])
        distance, ties = act_quant_tie_distance(shape, case["input_recipe"])
        entry = {
            "shape": list(shape),
            "exact_tie_count": ties,
            "minimum_distance_to_a_half": distance,
            "passed": ties == 0 and distance > 0.0,
        }
        passed &= entry["passed"]
        report[name] = entry
    return {"cases": report, "passed": passed}


def activation_quantisation_case(name, shape, recipe, codebook):
    """`Reader.aq` on a deterministic input, with the reference's own quantiser.

    `Reader.aq:1042-1054` only touches `self.quantizer.H` (the natural-order Hadamard matrix),
    never the codebook, so a `Quantizer` built from the archive's codebook reproduces the exact
    transform the engine uses. Both the reconstructed values and the integer rounding decisions
    `round(g/s)` are recorded: a single disagreement about a rounding decision moves one coordinate
    by one quantisation step, which is `peak/127` of the group peak and far above any float
    tolerance, so the integers are the sharp test.
    """
    q = R.Quantizer(codebook, "cpu")
    x = torch.from_numpy(sequence(shape, recipe).astype(np.float32).copy())
    # `Reader.__init__` needs the full 30-tensor dict; the values are irrelevant to `aq`.
    net = R.Reader({k: torch.zeros(*s) for k, s in PARAM_SHAPES.items()}, quantizer=q, act_quant=True)
    with torch.no_grad():
        out = net.aq(x)
        d = x.shape[-1]
        pc = -(-d // 128) * 128
        xp = F.pad(x, (0, pc - d)) if pc != d else x
        g = xp.reshape(*xp.shape[:-1], pc // 128, 128) @ q.H
        s = g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
        codes = torch.round(g / s)
        # `Reader.aq` returns `x + (q - x).detach()`. Reproduce q from the rounded codes and
        # check the two agree, so the recorded `codes` and `scale` really generate `output`.
        rebuilt = ((codes * s) @ q.H).reshape(xp.shape)[..., :d]
        assert torch.equal(out, x + (rebuilt - x)), (
            "recorded codes/scale do not reproduce Reader.aq"
        )
    return {
        "description": name,
        "shape": list(shape),
        "input_recipe": recipe,
        "input_sha256": sha_f32(x.numpy()),
        "output_shape": list(out.shape),
        "output": flat(out),
        "codes_shape": list(codes.shape),
        "codes": [int(v) for v in codes.reshape(-1)],
        "scale_shape": list(s.shape),
        "scale": flat(s),
        "peak_ratio": float(127.0),
    }


def frames_case(kind, w, recipe, batch, charset, record_probability=False):
    shape = (batch, 3, 48, 320)
    j = sequence(shape, recipe)
    net = R.Reader(w)
    with torch.no_grad():
        logits = net(torch.from_numpy(j.copy()))
    probability = logits.softmax(-1)
    assert tuple(logits.shape) == (batch, TOKENS, CLASSES), tuple(logits.shape)
    # `Mirage.reader_frames` (reference.py:752-766) is `Reader.forward` restricted to B=1 plus a
    # softmax. It reads `self.p`, a plain dict, so it runs against a stand-in holding `.p`.
    # Both are recorded: the parity gate compares logits (Reader.forward) and the probability
    # comparison is checked against reader_frames' own output.
    if batch == 1:
        stand = types.SimpleNamespace(p=w)
        reference_frames = R.Mirage.reader_frames(stand, torch.from_numpy(j.copy()))
        # `reader_frames` drops the batch axis with `[0]`; the arithmetic is otherwise identical.
        assert reference_frames.shape == (TOKENS, CLASSES), reference_frames.shape
        assert torch.equal(reference_frames, probability[0]), (
            "Mirage.reader_frames and Reader.forward disagree at B=1"
        )
    path = [int(v) for v in logits[0].argmax(-1)]
    return {
        "description": f"{kind} weights, {batch} batch item(s)",
        "weights": kind,
        "input_shape": list(shape),
        "input_recipe": recipe,
        "input_sha256": sha_f32(j),
        "logits_shape": list(logits.shape),
        "logits": flat(logits),
        "probability": flat(probability) if record_probability else None,
        # The reference's own greedy decode of this logits tensor (reference.py:1080-1086).
        "label_path": path,
        "text": R.ctc_text(path, charset),
        "text_batch2": R.greedy(logits, charset),
    }


def block_case(kind, w):
    z_shape = (2, 8, FEATURE_CHANNELS)
    z = torch.from_numpy(sequence(z_shape, Z_RECIPE).copy())
    out = blocks(z.clone(), w)
    return {
        "description": f"{kind} weights, four residual token blocks only",
        "weights": kind,
        "z_shape": list(z_shape),
        "z_recipe": Z_RECIPE,
        "z_sha256": sha_f32(z.numpy()),
        "out_shape": list(out.shape),
        "out": flat(out),
    }


def window_digest(u, keep, starts):
    """Canonical encoding: per window `u32 start, u32 count, count x u32 frame`."""
    h = hashlib.sha256()
    for xs, kp in zip(starts, keep):
        h.update(struct.pack("<II", xs, len(kp)))
        h.update(struct.pack(f"<{len(kp)}I", *kp))
    return h.hexdigest()


def windows_policy(max_width):
    digests, tables, cross = [], {}, True
    for u in range(1, max_width + 1):
        # The reference's own policy function: reader_windows builds its windows from a strip
        # of width u. `starts` is not returned, so it is recomputed from the same expression
        # as reference.py:1568 and asserted against `keep`'s length.
        wins, keep = R.reader_windows(np.zeros((48, u, 3), np.uint8))
        starts = [0] if u <= 320 else list(range(0, u - 320 + 223, 224))
        if len(starts) != len(keep) or len(wins) != len(keep):
            raise SystemExit(f"window transcription disagrees at U={u}")
        n_frames = -(-u // 4)
        for xs, kp in zip(starts, keep):
            if kp != [t for t in kp if xs // 4 + t < n_frames]:
                raise SystemExit(f"U={u}: keep contains an out-of-strip frame")
        digests.append({
            "width": u,
            "sha256": window_digest(u, keep, starts),
            "retained": int(sum(len(k) for k in keep)),
            "windows": len(keep),
        })
        if u in (1, 2, 3, 4, 68, 319, 320, 321, 350, 500, 1000):
            tables[str(u)] = {"starts": starts, "keep": keep}
    return {"max_width": max_width, "digests": digests, "tables": tables, "cross_checked": cross}


class CropReader:
    """`Mirage.read` bound to a recording `reader_frames`: no model, no weights.

    The recorder returns `[80, 307]` logits whose frame `t` has argmax `t % 307`, so the label
    list `Mirage.read` returns *is* the sequence of retained window-local frame indices, in the
    order the reference emitted them. That makes the crop cases verify the whole window / lo / hi
    / frame-count policy through the reference's own loop rather than through a transcription.
    """

    def __init__(self):
        self.recorded = []

    def reader_frames(self, j):
        self.recorded.append(j.detach().clone())
        q = torch.zeros(TOKENS, CLASSES)
        for t in range(TOKENS):
            q[t, t % CLASSES] = 1.0
        return q

    def read(self, image, box):
        return R.Mirage.read(self, image, box)


def crop_case(name, image_shape, box, record_strip, keep_strip):
    image = sequence((image_shape[0], image_shape[1], 3), IMAGE_RECIPE).astype(np.uint8)
    from PIL import Image

    img = Image.fromarray(image, "RGB")
    reader = CropReader()
    labels, probs = reader.read(img, box)
    # reference.py:728-733, the lines `Mirage.read` runs before the window loop.
    x0, y0, x1, y1 = box
    crop = img.crop((int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)),
                     int(math.ceil(y1))))
    cw, ch = crop.size
    u = max(1, int(round(48 * cw / ch)))
    strip = np.asarray(crop.resize((u, 48), R.OPTS["resample"]), dtype=np.float32)
    if strip.dtype != np.float32:
        raise SystemExit(f"{name}: strip is {strip.dtype}, expected float32")
    _, keep = R.reader_windows(np.zeros((48, u, 3), np.uint8))
    starts = [0] if u <= 320 else list(range(0, u - 320 + 223, 224))
    if len(reader.recorded) != len(keep):
        raise SystemExit(f"{name}: read() ran {len(reader.recorded)} windows, policy says {len(keep)}")
    if len(labels) != sum(len(k) for k in keep):
        raise SystemExit(
            f"{name}: read() kept {len(labels)} frames, policy says "
            f"{sum(len(k) for k in keep)}: Mirage.read and reader_windows disagree"
        )
    windows = []
    for xs, kp, j in zip(starts, keep, reader.recorded):
        assert tuple(j.shape) == (1, 3, 48, 320), tuple(j.shape)
        windows.append({
            "start": xs,
            "keep": kp,
            "input_sha256": sha_f32(j[0].numpy()),
            "padding_value": float(j[0, 0, 0, 319]),
            "kept_frames": len(kp),
        })
    payload = {
        "description": name,
        "image_shape": [image_shape[0], image_shape[1], 3],
        "image_recipe": IMAGE_RECIPE,
        "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "box_pixels": list(box),
        "crop_rect": [int(math.floor(x0)), int(math.floor(y0)),
                      int(math.ceil(x1)), int(math.ceil(y1))],
        "u": int(u),
        "strip_shape": list(strip.shape),
        "labels": [int(v) for v in labels],
        "windows": windows,
    }
    if record_strip:
        payload["strip"] = flat(torch.from_numpy(strip.copy()))
    return payload


def charset_case(checkpoint_mode):
    arc = R.Archive(CACT)
    with open(CACT, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ARCHIVE_SHA:
        raise SystemExit(f"archive hash {digest} != pinned {ARCHIVE_SHA}")
    charset = R.charset_of(arc)
    return {
        "archive_sha256": digest,
        "charset_entry": R.CHARSET_ENTRY,
        "charset": charset,
        "sha256": hashlib.sha256(charset.encode("utf-8")).hexdigest(),
        "length": len(charset),
        "note": ("archive entry 804 holds 306 float32 code points; charset[c-1] is the label "
                 "for class c > 0 and class 0 is the CTC blank"),
    }, charset, arc.codebook


def ctc_cases(charset):
    paths = {
        "repeat_collapse": [1, 1, 2, 2, 2, 3],
        "blank_breaks_repeat": [1, 0, 1],
        "leading_and_trailing_blanks": [0, 0, 5, 0, 0],
        "blank_inside_repeat": [7, 7, 0, 7],
        "all_blank": [0, 0, 0, 0],
        "empty": [],
        "single": [4],
        "last_class": [len(charset)],
        "hand_computed": [2, 2, 0, 3, 0, 0, 2],
    }
    out = {}
    for name, labels in paths.items():
        out[name] = {
            "labels": labels,
            "frames": len(labels),
            "expected": R.ctc_text(labels, charset),
        }
    # A truncated frame count: only the first `frames` labels take part (reference.py:1084).
    out["truncated_frames"] = {
        "labels": [1, 2, 3, 4],
        "frames": 2,
        "expected": R.ctc_text([1, 2], charset),
    }
    # One class beyond the charset: `charset[lab-1]` is out of range, so the reference raises.
    # Recorded as a rejected input rather than a case, so the Rust port can be checked to fail
    # closed on exactly the same labels.
    too_big = len(charset) + 1
    try:
        R.ctc_text([too_big], charset)
    except IndexError:
        out["rejected_class_beyond_charset"] = {
            "labels": [too_big],
            "frames": 1,
            "expected": None,
            "reference_error": "IndexError",
            "charset_length": len(charset),
        }
    else:
        raise SystemExit("expected ctc_text to reject a class beyond the charset")
    return out


def main():
    global R, REF, CKPT, CACT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("synthetic", "checkpoint"), default="synthetic")
    ap.add_argument("--reference", required=True, help="verified Oasis reference.py path")
    ap.add_argument("--checkpoint", required=True, help="verified FP32 checkpoint path")
    ap.add_argument("--archive", required=True, help="verified canonical archive path")
    ap.add_argument("--out", required=True, help="fresh output path; must not exist")
    ap.add_argument("--seed", type=int, default=20261115)
    a = ap.parse_args()
    out_path = require_absent(a.out, "--out")
    if not out_path.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out_path.parent}")
    verify_checkpoint(a.checkpoint)
    verify_archive(a.archive)
    REF = str(a.reference)
    CKPT = str(a.checkpoint)
    CACT = str(a.archive)
    R = load_verified_reference(a.reference, "mirage_reference")
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    checkpoint_mode = a.mode == "checkpoint"
    if checkpoint_mode:
        digest = hashlib.sha256(open(a.checkpoint, "rb").read()).hexdigest()
        if digest != MODEL_SHA:
            raise SystemExit(f"checkpoint hash {digest} != pinned {MODEL_SHA}")
        print(f"checkpoint {digest}", flush=True)

    charset_payload, charset, codebook = charset_case(checkpoint_mode)
    real = weights_for("checkpoint" if checkpoint_mode else "synthetic", a.checkpoint)
    head_only = synthetic_weights("synthetic_head_only")
    zero_up_down = synthetic_weights("synthetic_zero_up_down")
    synthetic = synthetic_weights("synthetic")

    # Guards run on the recipes BEFORE any case is written. A recipe that produces an ambiguous
    # argmax or an exactly-tying rounding decision is a fixture defect: the recorded answer would
    # be a property of the BLAS kernel rather than of the graph. Refusing here is the whole point
    # — never relax a tolerance in `reader.rs` to accommodate a case like that.
    aliasing = guard_aliasing(synthetic)
    print(f"guard aliasing: {aliasing['distinct_bias_entries']} distinct bias entries, "
          f"{len(aliasing['duplicate_class_pairs'])} duplicate class pairs, "
          f"passed {aliasing['passed']}", flush=True)
    frame_guards = {
        f"synthetic_batch{batch}": guard_frames(synthetic, INPUT_RECIPE, batch,
                                                f"synthetic_batch{batch}")
        for batch in (1, 2)
    }
    for name, entry in frame_guards.items():
        print(f"guard {name}: min top-1/top-2 gap {entry['min_gap']:.3e} "
              f"({entry['min_gap_multiple']:.0f}x the logits bound), exact ties "
              f"{entry['exact_ties']}, f32-vs-f64 {entry['f32_vs_f64_fraction']:.3f} of the "
              f"bound, path stable {entry['path_stable']}, passed {entry['accept']}", flush=True)
    if checkpoint_mode:
        frame_guards["checkpoint_batch1"] = guard_frames(real, INPUT_RECIPE, 1, "checkpoint_batch1")
        frame_guards["checkpoint_batch2"] = guard_frames(real, INPUT_RECIPE, 2, "checkpoint_batch2")
        for name in ("checkpoint_batch1", "checkpoint_batch2"):
            entry = frame_guards[name]
            print(f"guard {name}: min gap {entry['min_gap_multiple']:.1f}x bound, exact ties "
                  f"{entry['exact_ties']}, path stable {entry['path_stable']}, "
                  f"passed {entry['accept']}", flush=True)
    if not aliasing["passed"]:
        raise SystemExit(
            "weight recipe aliases classes: two output columns and biases are identical, so the "
            "greedy path would be an argmax tie-break rather than a prediction"
        )
    for name, entry in frame_guards.items():
        if not entry["accept"]:
            raise SystemExit(
                f"frames guard rejected {name}: the recorded label path would not be a property "
                f"of the logits ({entry})"
            )

    frames = {}
    # `analytic_head_only` is hand-checkable: with all 30 tensors exactly zero except the output
    # bias, every normalisation sees an exactly zero tensor (so returns exactly zero), silu(0)=0
    # and every matmul has a zero operand, leaving `0 @ out/kernel + out/bias`.
    frame_specs = [
        # The softmax is recorded for both B=1 cases so `Mirage.reader_frames` is compared too.
        ("analytic_head_only", "synthetic_head_only", head_only, INPUT_RECIPE, 1, True),
        ("synthetic_single", "synthetic", synthetic, INPUT_RECIPE, 1, True),
        ("synthetic_batch2", "synthetic", synthetic, INPUT_RECIPE, 2, False),
        ("checkpoint_single", "checkpoint", real, INPUT_RECIPE, 1, True),
        ("checkpoint_batch2", "checkpoint", real, INPUT_RECIPE, 2, False),
    ]
    for name, kind, weights, recipe, batch, probability in frame_specs:
        if kind == "checkpoint" and not checkpoint_mode:
            continue
        payload = frames_case(kind, weights, recipe, batch, charset, probability)
        frames[name] = payload
        peak = max(abs(v) for v in payload["logits"])
        print(f"frames {name}: logits {payload['logits_shape']} max|logit| {peak:.6f} "
              f"text {payload['text']!r}", flush=True)

    blocks = {}
    block_specs = [
        ("analytic_zero_up_down", "synthetic_zero_up_down", zero_up_down),
        ("synthetic", "synthetic", synthetic),
        ("checkpoint", "checkpoint", real),
    ]
    for name, kind, weights in block_specs:
        if kind == "checkpoint" and not checkpoint_mode:
            continue
        blocks[name] = block_case(kind, weights)
        payload = blocks[name]
        print(f"blocks {name}: out {payload['out_shape']} "
              f"max|out| {max(abs(v) for v in payload['out']):.6f}", flush=True)

    crops = {
        "narrow": crop_case("narrow", (64, 64), (3.2, 4.9, 13.4, 34.7), True, True),
        "single_window": crop_case("single_window", (160, 90), (11.5, 6.25, 101.75, 85.5), True, True),
        # cw/ch = 14, so U = 48*14 = 672 > 320: three 224-stride windows, and the last one is
        # truncated (hi = ceil((672-448)/4) = 56 < 80) while keeping lo = 12.
        "multi_window": crop_case("multi_window", (800, 80), (0.0, 0.0, 700.0, 50.0), False, True),
        "fractional_rounding": crop_case("fractional_rounding", (48, 48), (0.5, 0.5, 24.5, 47.5),
                                         True, True),
        # U is exactly 320 on the first window and exactly 321 on the second: the `xs + 320 >= U`
        # branch flips between the two, which is the boundary the `hi` rule turns on.
        "width_320": crop_case("width_320", (1000, 150), (10.0, 5.0, 990.0, 145.0), False, True),
    }
    for name, payload in crops.items():
        print(f"crop {name}: rect {payload['crop_rect']} U {payload['u']} "
              f"windows {len(payload['windows'])} labels {len(payload['labels'])}", flush=True)

    # Conditioning: the reference's own float32 departure from float64, for the fixture recipe
    # and for the recipe it rejected. A float32 port cannot be held tighter than this floor.
    conditioning = [
        conditioning_check(WEIGHT_RECIPE, "accepted", INPUT_RECIPE),
        conditioning_check(REJECTED_WEIGHT_RECIPE, "rejected", INPUT_RECIPE),
    ]
    for entry in conditioning:
        print(f"conditioning {entry['label']}: scale {entry['weight_scale']:g} "
              f"f32-vs-f64 max {entry['max_absolute']:.3e} "
              f"l2rel {entry['l2_relative']:.3e} accept {entry['accept']}", flush=True)
    if not conditioning[0]["accept"]:
        raise SystemExit("accepted weight recipe is not float32-conditioned")

    act_quant = {
        "description": "Reader.aq (reference.py:1042-1054) on deterministic inputs: the "
                       "128-group rotated int8 round trip, both the reconstructed values and "
                       "the integer rounding decisions",
        "h_order": 128,
        "h_note": "H = hadamard(128)/sqrt(128) in natural order (reference.hadamard:223), "
                  "which the Rust side reuses from crate::hconvglu::hadamard",
        "cases": {
            "tokens_384": activation_quantisation_case(
                "one 128-group per 384-wide token vector", (2, 6, 384), INPUT_RECIPE, codebook),
            "channels_32": activation_quantisation_case(
                "a 32-wide activation padded to one 128-group, as a stride stage produces",
                (2, 4, 32), INPUT_RECIPE, codebook),
            "exact_multiple_128": activation_quantisation_case(
                "an exactly 128-wide activation: no padding", (3, 5, 128), INPUT_RECIPE,
                codebook),
        },
    }
    for name, entry in act_quant["cases"].items():
        print(f"act_quant {name}: shape {entry['shape']} codes {entry['codes_shape']} "
              f"max|codes| {max(abs(v) for v in entry['codes'])}", flush=True)
    act_quant_guard = guard_act_quant(act_quant["cases"])
    for name, entry in act_quant_guard["cases"].items():
        print(f"guard act_quant {name}: exact ties {entry['exact_tie_count']}, minimum distance "
              f"to a half {entry['minimum_distance_to_a_half']:.5f}, passed {entry['passed']}",
              flush=True)
    if not act_quant_guard["passed"]:
        raise SystemExit(
            "act_quant guard rejected a case: a coordinate of round(g/s) lands exactly on a half, "
            "so the recorded int8 code would be decided by float rounding rather than by the "
            "reference's arithmetic"
        )

    payload = {
        "schema_version": 1,
        "component": "Mirage OCR reader (Reader.forward, reader_frames, token blocks, "
                     "Mirage.read crop/window policy, ctc_text)",
        "mode": a.mode,
        "reference_sha256": REF_SHA,
        "reference_revision": REVISION,
        "model_sha256": MODEL_SHA if checkpoint_mode else None,
        "checkpoint": a.checkpoint if checkpoint_mode else None,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "seed": a.seed,
        "dtype": "float32",
        "act_quant_forward": False,
        "quantizer": None,
        "images": {"height": 48, "width": 320, "tokens": TOKENS, "classes": CLASSES,
                   "feature_channels": FEATURE_CHANNELS, "frame_stride": 4},
        "recipes": {
            "weights": WEIGHT_RECIPE,
            "recipe_rule": "value(i) = ((i*stride + offset) % modulus - centre) * scale in F32, "
                           "i = C-order flat index within the tensor",
        },
        "parameter_shapes": {n: list(s) for n, s in PARAM_SHAPES.items()},
        "frames_cases": frames,
        "block_cases": blocks,
        "crops": crops,
        "windows": windows_policy(1000),
        "ctc_cases": ctc_cases(charset),
        "charset": charset_payload,
        "conditioning": conditioning,
        "act_quant": act_quant,
        "guards": {
            "purpose": "a case is only recorded if its DECISION is reproducible, not merely its "
                       "float output; these reject recipes that would make the recorded answer a "
                       "property of the BLAS kernel",
            "aliasing": aliasing,
            "frames": frame_guards,
            "act_quant": act_quant_guard,
            "passed": bool(aliasing["passed"]
                           and all(e["accept"] for e in frame_guards.values())
                           and act_quant_guard["passed"]),
        },
        "adaptations": [
            "blocks/* is `Reader.forward:1068-1074` transcribed with explicit parameters; only the "
            "parameter source differs, so the reference's own block arithmetic is executed",
            "the block cases use T=8 tokens so the fixture stays small; the frames cases exercise T=80",
            "crop/strip: the strip is produced by the same expressions as reference.py:728-733 "
            "(Mirage.read does not expose it); the windows themselves are recorded from "
            "Mirage.read with reader_frames replaced by a recorder, so crop, resize, pad, "
            "normalise and the frame policy are all executed by the reference",
            "reader_windows (reference.py:1566) and Mirage.read (reference.py:735-737) are "
            "cross-checked in every crop case: the retained frame count must agree",
            "every frames_* and block_* case runs with act_quant False and quantizer None, which "
            "is the reference's own default (reference.py:2195): self.aq is the identity there",
            "act_quant/cases record Reader.aq on its own, driven by the reference's own "
            "Quantizer(archive.codebook) so H is the pinned natural-order Hadamard matrix; a full "
            "forward with act_quant True would additionally need the 2-bit CQ weight quantiser",
            "conditioning records the reference graph's own float32-vs-float64 spread for the "
            "fixture recipe and for a rejected larger-scale recipe",
            "guards/* records why the chosen recipes are usable: the output layer does not alias "
            "two classes, no frame's argmax is decided by a tie, and no Reader.aq rounding "
            "argument lands on a half. The first issue of this fixture failed all three (weight "
            "modulus 17 aliased classes c and c+17, and 120 of 1024 aq coordinates in "
            "channels_32 were exact halves), which made the recorded label_path and text a "
            "property of torch's argmax tie-break and of float noise rather than of the graph",
        ],
        "note": "Forward slices only. No CTC loss, no training run, no OCR quality claim.",
    }
    with out_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle)
    print(out_path, out_path.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
