#!/usr/bin/env python3
"""Neck + raw detection-head fixture from the pinned public Oasis reference.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit verified paths and
exclusive output; upstream arithmetic follows the pinned reference.

The dense neck (`Mirage.neck:648`) and the raw output projection (`Mirage.detect:661`)
are executed with the reference's own kernels on the *reference's own* encoder output.
Nothing here re-derives mathematical semantics: the reference functions do all the work.

Adaptation at a canvas other than 512
-------------------------------------
`neck` hardcodes `E.transpose(1,2).reshape(1, D_MODEL, 16, 16)` because at the original
canvas the stride-32 grid is exactly 16x16. At canvas C the grid is `side = C // 32`
(= 2 for C = 64), so the reshape becomes `(1, D_MODEL, side, side)`. Every following
step is forced by that one number and is executed unchanged:

    t  = ms[16] * (nearest2(pw(Eg, coarse)) + pw(S16, mid))
    d  = ms[8]  * (nearest2(t) + pw(S8, fine))
    D  = ms[8]  * silu(cnorm(3 x res_block))

Shapes at canvas 64: Eg [1,512,2,2] -> coarse [1,128,2,2] -> upsample [1,128,4,4]
(== ms[16] shape) -> [1,128,8,8] (== ms[8] shape) -> D [1,128,8,8]. The reference's own
masks are built with `reference_compact_fixtures.mask`, the same generalisation of
`Mirage.valid_mask` that the encoder fixture generator uses.

The encoder is run at canvas 64 with only the 256-token register boundary adapted, exactly
as `scripts/reference_encoder_fixture.py` does for its `encoder64` case. E, S16 and S8 are
therefore mutually consistent pretrained-encoder activations, not synthetic tensors.

Two well-conditioned cases, each with its own encoder run
---------------------------------------------------------
  masked - valid extent (canvas-9) x (canvas-33) = 55 x 31, the realistic letterbox extent
           used by the encoder64 fixture. Both masks have zeros.
  dense  - valid extent canvas x canvas = 64 x 64, so every mask is all ones and every
           feature is nonzero. This exercises the full spatial extent with gradients that
           stay at signal scale.

An all-ones mask over the *masked* encoder output is deliberately NOT used as a case: the
reference graph then normalises exactly-zero cells, `cnorm` differentiates them at
rsqrt(1e-6) = 1e3 per stage, and the reference's own float32 input gradients reach ~3.6e10.
`conditioning_check` measures that against a float64 run of the same graph and the result
is recorded under `rejected_configuration` as the reason.

Each case records complete inputs, complete D and raw-head output, a fixed deterministic
loss, complete input gradients and, for every neck/head parameter, a deterministic
six-entry gradient sample plus the full L2 norm and max magnitude.
"""
import argparse
import hashlib
import inspect
import json
import os
import pathlib
import sys
import textwrap

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import require_absent, write_exclusive_text  # noqa: E402
import reference_compact_fixtures as C  # noqa: E402

R = None

NECK = [
    "dense/coarse/kernel",
    "dense/mid/kernel",
    "dense/fine/kernel",
    "dense/neck_norm/scale",
    "dense/neck_dw",
    "dense/neck_pw/kernel",
]
for _i in range(3):
    NECK += [f"dense/block_norm_{_i}/scale", f"dense/dw_{_i}", f"dense/pw_{_i}/kernel"]
NECK += ["dense/final_norm/scale"]
HEAD = ["dense/out/kernel", "dense/bias"]
PARAMS = NECK + HEAD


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


def extreme(t):
    return float(t.detach().flatten().abs().max())


def adapted_top_block(n, side):
    """`Mirage.top_block` with only the 256-token register boundary adapted.

    Identical technique and identical two substitutions as
    `scripts/reference_encoder_fixture.py`: `:256` -> `:n` and `256:` -> `n:` touch the
    token slice only; the 256-wide attention output (`reshape(1, T, 256)`) is untouched.
    """
    src = textwrap.dedent(inspect.getsource(R.Mirage.top_block))
    if n != 256:
        src = src.replace(":256", f":{n}").replace("256:", f"{n}:")
    ns = R.__dict__.copy()
    exec(src, ns)  # noqa: S102 - the pinned reference source, textually unchanged
    return ns["top_block"]


def reference_encoder(m, image, ms, side):
    """`Mirage.encode` up to (not including) the neck, at the requested canvas."""
    with torch.no_grad():
        stages = C.stem_stack(m, image, {}, ms, m.p)
        s4, s8, s16 = F.silu(stages[1]), F.silu(stages[2]), F.silu(stages[3])
        x = F.silu(stages[4])
        m32 = ms[32]
        for i in range(16):
            x = m.body_block(x, i, m32)
        n = side * side
        z = x.flatten(2).transpose(1, 2)
        z = torch.cat([z, m.p["registers"][None]], 1)
        valid = torch.cat([m32.flatten().bool(), torch.ones(4, dtype=torch.bool)])
        top = adapted_top_block(n, side)
        levels = [z]
        for l in range(12):
            z = top(m, z, l, valid, torch.arange(n) // side, torch.arange(n) % side)
            levels.append(z)
        mv = m32.flatten()[None, :, None]
        e = R.zc_norm(levels[12][:, :n], m.p["enc_norm/scale"])
        for l in range(12):
            e = e + m.p["level_gates"][l] * R.zc_norm(levels[l][:, :n], m.p[f"level_norm_{l}/scale"])
        e = mv * e
    return e, s16, s8, s4


def res_block(fm, norm, dw, pwk, mask, params):
    """`Mirage.res_block` with explicit parameters (same arithmetic)."""
    return mask * (fm + R.pw(R.dwconv(F.silu(R.cnorm(fm, params[norm])), params[dw]), params[pwk]))


def neck(e, s16, s8, ms16, ms8, params, side):
    """`Mirage.neck` with the stride-32 reshape generalised from 16x16 to side x side."""
    eg = e.transpose(1, 2).reshape(1, R.D_MODEL, side, side)
    t = F.interpolate(R.pw(eg, params["dense/coarse/kernel"]), scale_factor=2, mode="nearest")
    t = ms16 * (t + R.pw(s16, params["dense/mid/kernel"]))
    t = res_block(t, "dense/neck_norm/scale", "dense/neck_dw", "dense/neck_pw/kernel", ms16, params)
    d = ms8 * (F.interpolate(t, scale_factor=2, mode="nearest") + R.pw(s8, params["dense/fine/kernel"]))
    for i in range(3):
        d = res_block(d, f"dense/block_norm_{i}/scale", f"dense/dw_{i}", f"dense/pw_{i}/kernel", ms8, params)
    return ms8 * F.silu(R.cnorm(d, params["dense/final_norm/scale"]))


def raw_head(d, params):
    """The `einsum` at the top of `Mirage.detect`: [1,C,H,W] x [C,10] -> [1,H,W,10]."""
    return torch.einsum("bchw,cd->bhwd", d, params["dense/out/kernel"]) + params["dense/bias"]


def loss_of(d, out, target_d, target_raw):
    loss_d = (d * target_d).mean()
    loss_raw = (out * target_raw).mean()
    return loss_d, loss_raw, loss_d + loss_raw


def case(m, e, s16, s8, ms16, ms8, side, target_d, target_raw):
    params = {n: m.p[n].detach().clone().requires_grad_(True) for n in PARAMS}
    d = neck(e, s16, s8, ms16, ms8, params, side)
    out = raw_head(d, params)
    loss_d, loss_raw, loss = loss_of(d, out, target_d, target_raw)
    grads = torch.autograd.grad(loss, [e, s16, s8] + [params[n] for n in PARAMS])
    return {
        "mask16": C.flat(ms16),
        "mask8": C.flat(ms8),
        "mask16_shape": list(ms16.shape),
        "mask8_shape": list(ms8.shape),
        "d_shape": list(d.shape),
        "d": C.flat(d),
        "raw_shape": list(out.shape),
        "raw": C.flat(out),
        "loss_d": float(loss_d.detach()),
        "loss_raw": float(loss_raw.detach()),
        "loss": float(loss.detach()),
        "input_gradient_e": C.flat(grads[0]),
        "input_gradient_s16": C.flat(grads[1]),
        "input_gradient_s8": C.flat(grads[2]),
        "gradients": {n: summary(g) for n, g in zip(PARAMS, grads[3:])},
    }


def conditioning_check(m, e, s16, s8, ms16, ms8, side, target_d, target_raw):
    """The same reference graph in float32 and float64, for a rejected configuration.

    If the two disagree at signal scale the configuration cannot be compared at any
    tolerance; that is a property of the reference graph, not of the port.
    """

    def run(dtype):
        cast = {n: m.p[n].detach().to(dtype).requires_grad_(True) for n in PARAMS}
        inputs = [t.detach().to(dtype).requires_grad_(True) for t in (e, s16, s8)]
        d = neck(inputs[0], inputs[1], inputs[2], ms16.to(dtype), ms8.to(dtype), cast, side)
        out = raw_head(d, cast)
        _, _, loss = loss_of(d, out, target_d.to(dtype), target_raw.to(dtype))
        grads = torch.autograd.grad(loss, inputs)
        return d, out, grads

    d32, out32, g32 = run(torch.float32)
    d64, out64, g64 = run(torch.float64)
    result = {
        "configuration": "all-ones masks over the masked encoder output (rejected)",
        "d_float32_vs_float64_max_absolute": float((d32.double() - d64).abs().max()),
        "raw_float32_vs_float64_max_absolute": float((out32.double() - out64).abs().max()),
    }
    for name, a, b in (("e", g32[0], g64[0]), ("s16", g32[1], g64[1]), ("s8", g32[2], g64[2])):
        result[f"input_gradient_{name}_float32_max_absolute"] = extreme(a)
        result[f"input_gradient_{name}_float64_max_absolute"] = extreme(b)
        result[f"input_gradient_{name}_float32_vs_float64_max_absolute"] = float(
            (a.double() - b).abs().max()
        )
    return result


def main():
    global R
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="verified Oasis reference.py path")
    ap.add_argument("--checkpoint", required=True, help="verified FP32 checkpoint path")
    ap.add_argument("--out", required=True, help="fresh output path; must not exist")
    ap.add_argument("--canvas", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261114)
    a = ap.parse_args()
    out_path = require_absent(a.out, "--out")
    if not out_path.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out_path.parent}")
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    C.configure(a.reference, a.checkpoint)
    R = C.R
    canvas = a.canvas
    if canvas % 32 or canvas < 64:
        raise SystemExit("canvas must be a multiple of 32 and at least 64")
    side = canvas // 32
    m = R.Mirage(a.checkpoint)
    gen = torch.Generator().manual_seed(a.seed)
    image = torch.randn(1, 3, canvas, canvas, generator=gen)
    # Extents the neck forces: stride 32 = side, stride 16 = 2*side, stride 8 = 4*side.
    target_d = torch.linspace(-1, 1, 128 * (4 * side) ** 2).reshape(1, 128, 4 * side, 4 * side)
    target_raw = torch.linspace(-1, 1, 10 * (4 * side) ** 2).reshape(1, 4 * side, 4 * side, 10)
    assert target_d.shape[1:] == (128, 4 * side, 4 * side)
    assert target_raw.shape == (1, 4 * side, 4 * side, 10)
    specs = [("masked", canvas - 9, canvas - 33), ("dense", canvas, canvas)]
    cases = {}
    masked_inputs = None
    for name, valid_h, valid_w in specs:
        meta = {"h": valid_h, "w": valid_w}
        ms = {s: C.mask(s, meta, [1, 1, canvas // s, canvas // s]) for s in (2, 4, 8, 16, 32)}
        assert ms[16].shape == (1, 1, 2 * side, 2 * side), ms[16].shape
        assert ms[8].shape == (1, 1, 4 * side, 4 * side), ms[8].shape
        e, s16, s8, s4 = reference_encoder(m, image, ms, side)
        assert e.shape == (1, side * side, 512), e.shape
        assert s16.shape == (1, 256, 2 * side, 2 * side), s16.shape
        assert s8.shape == (1, 128, 4 * side, 4 * side), s8.shape
        print(
            f"case {name}: valid {valid_h}x{valid_w} E {tuple(e.shape)} S16 {tuple(s16.shape)} "
            f"S8 {tuple(s8.shape)} mask16 {float(ms[16].sum())}/{ms[16].numel()} "
            f"mask8 {float(ms[8].sum())}/{ms[8].numel()}",
            flush=True,
        )
        if name == "masked":
            masked_inputs = (e.clone(), s16.clone(), s8.clone(), ms[16].clone(), ms[8].clone())
        payload = case(
            m,
            e.detach().clone().requires_grad_(True),
            s16.detach().clone().requires_grad_(True),
            s8.detach().clone().requires_grad_(True),
            ms[16],
            ms[8],
            side,
            target_d,
            target_raw,
        )
        payload.update(
            {
                "valid_height": valid_h,
                "valid_width": valid_w,
                "e_shape": list(e.shape),
                "e": C.flat(e),
                "s16_shape": list(s16.shape),
                "s16": C.flat(s16),
                "s8_shape": list(s8.shape),
                "s8": C.flat(s8),
                "s4_shape": list(s4.shape),
            }
        )
        cases[name] = payload
        print(f"case {name} loss {payload['loss']:.8f}", flush=True)
    rejected = conditioning_check(
        m,
        masked_inputs[0],
        masked_inputs[1],
        masked_inputs[2],
        torch.ones_like(masked_inputs[3]),
        torch.ones_like(masked_inputs[4]),
        side,
        target_d,
        target_raw,
    )
    print("rejected configuration:", json.dumps(rejected), flush=True)
    payload = {
        "schema_version": 1,
        "component": "Mirage dense neck + raw detection head",
        "reference_sha256": C.REF_SHA,
        "reference_revision": "3d7967510c10fcdbca48a6ab325287ce3307d9fb",
        "model_sha256": C.MODEL_SHA,
        "torch_version": torch.__version__,
        "seed": a.seed,
        "dtype": "float32",
        "canvas": canvas,
        "side": side,
        "target_d_shape": list(target_d.shape),
        "target_d": C.flat(target_d),
        "target_raw_shape": list(target_raw.shape),
        "target_raw": C.flat(target_raw),
        "parameter_shapes": {n: list(m.p[n].shape) for n in PARAMS},
        "cases": cases,
        "rejected_configuration": rejected,
        "adaptations": [
            "neck: Eg = E.transpose(1,2).reshape(1,512,16,16) -> reshape(1,512,side,side), side = canvas//32",
            "encoder: top_block token boundary :256/256: -> :side*side/side*side:, registers kept (as scripts/reference_encoder_fixture.py)",
            "masks: Mirage.valid_mask n = CANVAS//stride -> canvas//stride, per-case valid extent (55x31 for `masked`, as the encoder64 fixture)",
            "all other neck/head arithmetic is executed by the pinned reference functions unchanged",
        ],
        "loss_definition": "mean(D * target_d) + mean(raw * target_raw), targets = linspace(-1,1) in C order",
        "note": "Raw logits only. Candidate selection, NMS, thresholds and the 64/32 caps are not part of this fixture.",
    }
    write_exclusive_text(out_path, json.dumps(payload))
    print(out_path, out_path.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
