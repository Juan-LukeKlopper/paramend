#!/usr/bin/env python3
"""Compact parity fixtures derived from the pinned public Oasis source.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit bounds and error checks;
upstream arithmetic follows the pinned reference.

The fixture generator requires explicit verified `--reference` and `--checkpoint` paths and a fresh
`--out` directory. It verifies the reference/checkpoint SHA-256 BEFORE importing reference.py,
refuses any existing output, and preserves the reviewed seeds, order, shapes and arithmetic:
For the pinned CPU run set OMP_NUM_THREADS=16 and MKL_NUM_THREADS=16 before
starting Python. Use the default order for pinned bytes. Body consumes the next random samples after stem.
The independent HConvGLU cases start at the same seed in a separate stream.
  hconvglu.json    Walsh matrix + band + tanh-GELU + full HConvGLU fwd/bwd
  stem.json        complete 5-stage stem fwd + input/parameter gradients
  body.json        body_0 complete block fwd + input/parameter gradients
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    load_verified_reference,
    require_absent,
    require_path,
    sha256_file,
    verify_checkpoint,
)

MODEL_SHA = "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd"
REF_SHA = "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62"
PINNED_TORCH = "2.13.0+cu130"

# Populated only by configure(), which verifies hashes before importing reference.py.
R = None
REF = None
CKPT = None


def configure(reference_path, checkpoint_path):
    """Verify reference.py and the checkpoint BEFORE importing or loading either."""
    global R, REF, CKPT
    CKPT = pathlib.Path(verify_checkpoint(checkpoint_path))
    REF = pathlib.Path(str(reference_path))
    # verify_reference happens inside load_verified_reference before exec_module.
    R = load_verified_reference(REF, "paramend_reference")
    if torch.__version__ != PINNED_TORCH:
        raise SystemExit(
            f"torch {torch.__version__} differs from the reviewed runtime pin {PINNED_TORCH}"
        )
    return R


def flat(t):
    return [float(v) for v in t.detach().reshape(-1).tolist()]


def mask(stride, meta, shape):
    """Mirage.valid_mask generalised to the actual feature extent.

    The reference hardcodes CANVAS//stride; for a smaller canvas the same rule is
    ceil(h/stride) x ceil(w/stride) valid cells inside the produced feature map.
    """
    n_h = -(-meta["h"] // stride)
    n_w = -(-meta["w"] // stride)
    m = torch.zeros(1, 1, shape[2], shape[3])
    m[..., :n_h, :n_w] = 1.0
    return m


def stem_stack(m, x, meta, ms, params):
    """The reference stem loop, verbatim in structure."""
    f = ms[2] * R.cnorm(R.conv3(x, params["stem/w0"], (2, 2)), params["stem/norm_0/scale"])
    stages = [f]
    for j in range(1, 5):
        s = 2 ** (j + 1)
        y = R.dwconv(F.silu(f), params[f"stem/dw_{j}"], (2, 2))
        f = ms[s] * R.cnorm(R.pw(y, params[f"stem/pw_{j}/kernel"]), params[f"stem/norm_{j}/scale"])
        stages.append(f)
    return stages


def hconvglu(m, x, params, pre):
    """Mirage.hconvglu with explicit parameters instead of self.p lookups.

    Identical arithmetic to the reference; only the parameter source differs so a
    fixture can attach gradients to the tensors it hands in.
    """
    W = m.W_nat if R.OPTS["walsh"] == "natural" else m.W
    u = x @ W
    g = F.gelu(R.band(u, params[pre + "/gate_conv"]) + params[pre + "/gate_bias"],
                approximate="tanh")
    v = R.band(u, params[pre + "/value_conv"])
    return R.band(g * v, params[pre + "/out_conv"]) @ W


def body_block(m, X, i, mu, params):
    """The reference body_block, verbatim in structure."""
    pre = f"body_{i}"
    Z = R.cnorm(X, params[pre + "/mix_norm/scale"])
    v = R.dwconv(Z, params[pre + "/mix/dw_value"]) + params[pre + "/mix/b_value"].view(1, -1, 1, 1)
    g = R.dwconv(Z, params[pre + "/mix/dw_gate"]) + params[pre + "/mix/b_gate"].view(1, -1, 1, 1)
    Xt = X + mu * R.dwconv(v * F.silu(g), params[pre + "/mix/dw_down"])
    xt = Xt.permute(0, 2, 3, 1)
    H = hconvglu(m, R.zc_norm(xt, params[pre + "/hconv_norm/scale"]), params, pre + "/hconv")
    mm = mu.permute(0, 2, 3, 1)
    r = torch.sqrt(((mm * H) ** 2).sum((1, 2), keepdim=True) + R.EPS)
    G = H + params[pre + "/grn/gamma"] * H * r / (r.mean(-1, keepdim=True) + R.EPS) \
        + params[pre + "/grn/beta"]
    return (xt + mm * G).permute(0, 3, 1, 2)


def hconvglu_fixture(m, rng):
    """Walsh, band, GELU and one full HConvGLU case with real body_0 weights."""
    n = R.D_MODEL
    W_seq = R.walsh_sequency(n)
    # Store the *permutation*, not two 512x512 matrices: 512 ints reconstruct both.
    perm = _sequency_index(n)
    # Walsh on a small dense case too (keeps the fixture readable).
    band_cases = []
    for (b, tokens, c, taps) in [(1, 3, 8, 5), (2, 2, 6, 3)]:
        u = torch.tensor(rng.standard_normal((b, tokens, c)), dtype=torch.float32)
        w = torch.tensor(rng.standard_normal((c, taps)), dtype=torch.float32)
        band_cases.append({"input_shape": [b, tokens, c], "kernel_shape": [c, taps],
                           "input": flat(u), "kernel": flat(w),
                           "output": flat(R.band(u, w)), "output_shape": [b, tokens, c]})
    gx = torch.linspace(-4, 4, 129, dtype=torch.float32)
    gy = F.gelu(gx, approximate="tanh")
    # Full operator on a 512-wide input with the pretrained body_0 weights.
    p = m.p
    tokens = 5
    x = torch.tensor(rng.standard_normal((1, tokens, 512)), dtype=torch.float32,
                     requires_grad=True)
    gw = p["body_0/hconv/gate_conv"].clone().requires_grad_(True)
    vw = p["body_0/hconv/value_conv"].clone().requires_grad_(True)
    ow = p["body_0/hconv/out_conv"].clone().requires_grad_(True)
    gb = p["body_0/hconv/gate_bias"].clone().requires_grad_(True)
    u = x @ m.W
    g = F.gelu(R.band(u, gw) + gb, approximate="tanh")
    v = R.band(u, vw)
    y = R.band(g * v, ow) @ m.W
    target = torch.linspace(-1, 1, y.numel(), dtype=y.dtype).reshape(y.shape)
    loss = (y * target).mean()
    gx_in, ggw, gvw, gow, ggb = torch.autograd.grad(loss, [x, gw, vw, ow, gb])
    # Second case, same weights, different token count, to catch layout errors.
    tokens2 = 2
    x2 = torch.tensor(rng.standard_normal((1, tokens2, 512)), dtype=torch.float32,
                      requires_grad=True)
    u2 = x2 @ m.W
    g2 = F.gelu(R.band(u2, p["body_0/hconv/gate_conv"]) + p["body_0/hconv/gate_bias"],
                approximate="tanh")
    v2 = R.band(u2, p["body_0/hconv/value_conv"])
    y2 = R.band(g2 * v2, p["body_0/hconv/out_conv"]) @ m.W
    gx2 = torch.autograd.grad(y2.pow(2).mean(), x2)[0]
    natural_rows = torch.tensor(R.hadamard(n), dtype=torch.float32)[:4]
    return {
        "walsh": {
            "n": n,
            "sequency_permutation": [int(v) for v in perm],
            "natural_rows_first4": flat(natural_rows),
            "sequency_rows_first4": flat(W_seq[:4]),
            "identity": "sequency == natural[perm, :]",
        },
        "band": {"cases": band_cases},
        "gelu": {"input": flat(gx), "output": flat(gy)},
        "case": {
            "name": "body_0/hconv real weights, 5 tokens",
            "walsh": "sequency", "input_shape": [1, tokens, 512],
            "input": flat(x), "output": flat(y), "output_shape": [1, tokens, 512],
            "target": flat(target), "loss": float(loss.detach()),
            "parameter_shapes": {"gate_conv": [512, 65], "value_conv": [512, 65],
                                 "out_conv": [512, 65], "gate_bias": [512]},
            "input_gradient": flat(gx_in), "gate_conv_gradient": flat(ggw),
            "value_conv_gradient": flat(gvw), "out_conv_gradient": flat(gow),
            "gate_bias_gradient": flat(ggb),
        },
        "case_second": {
            "name": "body_0/hconv real weights, 2 tokens",
            "input_shape": [1, tokens2, 512],
            "input": flat(x2), "output": flat(y2), "output_shape": [1, tokens2, 512],
            "loss_kind": "mean_square", "input_gradient": flat(gx2),
        },

    }


def _sequency_index(n):
    q = n.bit_length() - 1
    j = np.arange(n)
    g = j ^ (j >> 1)
    return np.array([int(format(int(v), f"0{q}b")[::-1], 2) for v in g])


def stem_fixture(m, rng, hw):
    """Complete 5-stage stem on a small image. Returns fwd, stages and gradients."""
    p = m.p
    names = ["stem/w0"] + [f"stem/dw_{j}" for j in range(1, 5)] + \
            [f"stem/pw_{j}/kernel" for j in range(1, 5)] + \
            [f"stem/norm_{j}/scale" for j in range(0, 5)]
    x = torch.tensor(rng.standard_normal((1, 3, hw, hw)), dtype=torch.float32,
                     requires_grad=True)
    ps = {n: p[n].clone().requires_grad_(True) for n in names}
    meta = {"w": hw, "h": hw}
    ms = {s: mask(s, meta, [1, 1, hw // s, hw // s]) for s in (2, 4, 8, 16, 32)}
    stages = stem_stack(m, x, meta, ms, ps)
    out = stages[-1]
    target = torch.linspace(-1, 1, out.numel(), dtype=out.dtype).reshape(out.shape)
    loss = (out * target).mean()
    grads = torch.autograd.grad(loss, [x] + [ps[n] for n in names])
    return {
        "input_shape": [1, 3, hw, hw], "input": flat(x),
        "stages": [{"name": f"stem_stage{i}", "shape": list(s.shape),
                    "values": flat(s) if i == len(stages) - 1 else []}
                   for i, s in enumerate(stages)],
        "output_shape": list(out.shape), "output": flat(out), "target": flat(target),
        "loss": float(loss.detach()),
        "parameter_shapes": {n: list(ps[n].shape) for n in names},
        "input_gradient": flat(grads[0]),
        "gradients": {n: flat(g) for n, g in zip(names, grads[1:])},
        "masks": {str(s): flat(ms[s]) for s in (2, 4, 8, 16, 32)},
    }


def body_fixture(m, rng, hw):
    """One complete body_0 block over a real stem output."""
    p = m.p
    meta = {"w": hw, "h": hw}
    ms = {s: mask(s, meta, [1, 1, hw // s, hw // s]) for s in (2, 4, 8, 16, 32)}
    x = torch.tensor(rng.standard_normal((1, 3, hw, hw)), dtype=torch.float32)
    with torch.no_grad():
        stages = stem_stack(m, x, meta, ms, p)
        X0 = F.silu(stages[-1]).clone()
    mu = ms[32]
    names = ["body_0/" + k for k in
             ("mix_norm/scale", "mix/dw_value", "mix/b_value", "mix/dw_gate", "mix/b_gate",
              "mix/dw_down", "hconv_norm/scale", "hconv/gate_conv", "hconv/gate_bias",
              "hconv/value_conv", "hconv/out_conv", "grn/gamma", "grn/beta")]
    X = X0.clone().requires_grad_(True)
    ps = {n: p[n].clone().requires_grad_(True) for n in names}
    out = body_block(m, X, 0, mu, ps)
    target = torch.linspace(-1, 1, out.numel(), dtype=out.dtype).reshape(out.shape)
    loss = (out * target).mean()
    grads = torch.autograd.grad(loss, [X] + [ps[n] for n in names])
    return {
        "stem_output_shape": list(X0.shape), "stem_output": flat(X0),
        "mask_shape": list(mu.shape), "mask": flat(mu),
        "input_shape": list(out.shape), "output": flat(out), "target": flat(target),
        "loss": float(loss.detach()),
        "parameter_shapes": {n: list(ps[n].shape) for n in names},
        "input_gradient": flat(grads[0]),
        "gradients": {n: flat(g) for n, g in zip(names, grads[1:])},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="verified Oasis reference.py path")
    ap.add_argument("--checkpoint", required=True, help="verified FP32 checkpoint path")
    ap.add_argument("--out", required=True, help="fresh output directory; must not exist")
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--stem-hw", type=int, default=32)
    ap.add_argument("--body-hw", type=int, default=512)
    ap.add_argument("--only", default="stem,body,hconvglu")
    ap.add_argument("--receipt", help="optional fresh sidecar receipt path")
    a = ap.parse_args()
    out_dir = require_absent(a.out, "--out")
    if a.receipt:
        require_absent(a.receipt, "--receipt")
    if not out_dir.parent.is_dir():
        raise SystemExit(f"output parent directory does not exist: {out_dir.parent}")
    out_dir.mkdir(parents=False, exist_ok=False)
    configure(a.reference, a.checkpoint)
    rng = np.random.RandomState(a.seed)
    m = R.Mirage(str(CKPT))
    base = {"schema_version": 1, "reference_sha256": REF_SHA,
            "reference_revision": "3d7967510c10fcdbca48a6ab325287ce3307d9fb",
            "model_sha256": MODEL_SHA, "torch_version": torch.__version__,
            "seed": a.seed, "dtype": "float32"}
    jobs = {"hconvglu": lambda: hconvglu_fixture(m, np.random.RandomState(a.seed)),
            "stem": lambda: stem_fixture(m, rng, a.stem_hw),
            "body": lambda: body_fixture(m, rng, a.body_hw)}
    outputs = {}
    for key in a.only.split(","):
        if key not in jobs:
            raise SystemExit(f"unknown {key}")
        payload = dict(base)
        payload["component"] = key
        payload.update(jobs[key]())
        path = out_dir / f"{key}.json"
        if path.exists():
            raise SystemExit(f"refusing to overwrite existing fixture: {path}")
        with path.open("x", encoding="utf-8") as f:
            json.dump(payload, f)
        outputs[key] = {"path": str(path), "bytes": path.stat().st_size,
                        "sha256": sha256_file(path)}
        print(f"{path} {path.stat().st_size} bytes", flush=True)
    if a.receipt:
        receipt = {
            "schema_version": 1,
            "kind": "paramend-recipe-receipt",
            "recipe": "scripts/reference_compact_fixtures.py",
            "recipe_sha256": sha256_file(pathlib.Path(__file__)),
            "reference_sha256": REF_SHA,
            "checkpoint_sha256": MODEL_SHA,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "seed": a.seed,
            "stem_hw": a.stem_hw,
            "body_hw": a.body_hw,
            "order": a.only, "threads": torch.get_num_threads(),
            "outputs": outputs,
        }
        require_absent(a.receipt, "--receipt")
        with open(a.receipt, "x", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
