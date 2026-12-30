#!/usr/bin/env python3
"""Canvas-512 reference activations for `Encoder::forward_dense` at a FULL valid extent.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit verified inputs and
exclusive output; upstream arithmetic follows the pinned reference.

`--shipped-forward` is the pinned reference fixture at the letterbox extent 503x477, so a full
512x512 run legitimately differs on the 16 stride-32 cells its mask zeroes. This script executes
the pinned reference graph twice with the same image and the same weights:

  full      - `Mirage.encode` masks with a full 512x512 valid extent (every mask all ones).
  letterbox - the shipped fixture's own configuration (503x477), for the identity check.

E is stored for the full extent so the native probe can be compared element by element.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import require_absent, verify_input_file, write_exclusive_text  # noqa: E402
import reference_compact_fixtures as C  # noqa: E402

R = None

CANVAS = 512
SIDE = CANVAS // 32


def encode(image, valid_h, valid_w, m):
    """`Mirage.encode` with the valid extent parameterised. Returns E, S16, S8."""
    ms = {s: C.mask(s, dict(h=valid_h, w=valid_w), [1, 1, CANVAS // s, CANVAS // s])
          for s in (2, 4, 8, 16, 32)}
    stages = C.stem_stack(m, image, {}, ms, m.p)
    s4, s8, s16 = torch.nn.functional.silu(stages[1]), torch.nn.functional.silu(stages[2]), \
        torch.nn.functional.silu(stages[3])
    x = torch.nn.functional.silu(stages[4])
    m32 = ms[32]
    for i in range(16):
        x = m.body_block(x, i, m32)
    n = SIDE * SIDE
    z = x.flatten(2).transpose(1, 2)
    z = torch.cat([z, m.p["registers"][None]], 1)
    valid = torch.cat([m32.flatten().bool(), torch.ones(4, dtype=torch.bool)])
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(R.Mirage.top_block))
    ns = R.__dict__.copy()
    exec(src, ns)  # noqa: S102 - the pinned reference source, textually unchanged
    top = ns["top_block"]
    levels = [z]
    for l in range(12):
        z = top(m, z, l, valid, torch.arange(n) // SIDE, torch.arange(n) % SIDE)
        levels.append(z)
    mv = m32.flatten()[None, :, None]
    e = R.zc_norm(levels[12][:, :n], m.p["enc_norm/scale"])
    for l in range(12):
        e = e + m.p["level_gates"][l] * R.zc_norm(levels[l][:, :n], m.p[f"level_norm_{l}/scale"])
    e = mv * e
    return e, s16, s8, ms, s4


def main():
    global R
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="verified Oasis reference.py path")
    ap.add_argument("--checkpoint", required=True, help="verified FP32 checkpoint path")
    ap.add_argument("--shipped-forward", required=True, help="verified encoder512-forward.json path")
    ap.add_argument("--shipped-forward-sha256", required=True)
    ap.add_argument("--out", required=True, help="fresh output path; must not exist")
    a = ap.parse_args()
    out = require_absent(a.out, "--out")
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_input_file("--shipped-forward", a.shipped_forward, a.shipped_forward_sha256)
    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    C.configure(a.reference, a.checkpoint)
    R = C.R
    m = R.Mirage(a.checkpoint)

    # The identical image the shipped 512 fixture was generated from: same seed, same draw
    # position (`image` is the first tensor the generator produces in that script), same canvas.
    gen = torch.Generator().manual_seed(20261114)
    image = torch.randn(1, 3, CANVAS, CANVAS, generator=gen)

    shipped_path = pathlib.Path(a.shipped_forward).name
    shipped = json.load(open(a.shipped_forward))
    input_delta = float((torch.tensor(shipped["input"]).reshape(shipped["input_shape"]) - image)
                         .abs().max())
    print(f"input vs shipped fixture: max|delta| {input_delta:.3e} "
          f"(valid {shipped['valid_height']}x{shipped['valid_width']})", flush=True)

    payload = {
        "schema_version": 1,
        "component": "Mirage.encode through E, S16, S8 at canvas 512 (full and letterbox extents)",
        "generated_by": "scripts/reference_encoder_dense_fixture.py",
        "reference_sha256": C.REF_SHA,
        "reference_revision": "3d7967510c10fcdbca48a6ab325287ce3307d9fb",
        "model_sha256": C.MODEL_SHA,
        "torch_version": torch.__version__,
        "canvas": CANVAS,
        "input_shape": list(image.shape),
        "input": C.flat(image),
        "shipped_fixture": {"path": shipped_path,
                            "input_max_absolute_difference": input_delta,
                            "valid_extent": [shipped["valid_height"], shipped["valid_width"]]},
        "cases": {},
    }
    for name, valid_h, valid_w in (("full", CANVAS, CANVAS),
                                   ("letterbox_identity", 512 - 9, 512 - 35)):
        with torch.no_grad():
            e, s16, s8, ms, s4 = encode(image, valid_h, valid_w, m)
        assert e.shape == (1, SIDE * SIDE, 512), e.shape
        assert s16.shape == (1, 256, 2 * SIDE, 2 * SIDE), s16.shape
        assert s8.shape == (1, 128, 4 * SIDE, 4 * SIDE), s8.shape
        case = {
            "valid_extent": [valid_h, valid_w],
            "e_shape": list(e.shape),
            "e": C.flat(e),
            "s16_shape": list(s16.shape),
            "s16": C.flat(s16),
            "s8_shape": list(s8.shape),
            "s8": C.flat(s8),
            "s4_shape": list(s4.shape),
            "mask32": C.flat(ms[32]),
            "mask32_shape": list(ms[32].shape),
            "e_max_absolute": float(e.abs().max()),
        }
        payload["cases"][name] = case
        print(f"case {name}: valid {valid_h}x{valid_w} E {tuple(e.shape)} "
              f"S16 {tuple(s16.shape)} S8 {tuple(s8.shape)} |E|max {case['e_max_absolute']:.6f} "
              f"mask32 {float(ms[32].sum())}/{ms[32].numel()}", flush=True)
        if name == "letterbox_identity":
            # This case must reproduce the shipped fixture's E, which is the identity check that
            # the parameterised valid extent is faithful to `Mirage.encode`.
            shipped_e = torch.tensor(shipped["output"]).reshape(shipped["output_shape"])
            delta = float((e - shipped_e).abs().max())
            payload["cases"][name]["e_vs_shipped_max_absolute"] = delta
            print(f"case {name}: E vs shipped fixture max|delta| {delta:.3e}", flush=True)
    write_exclusive_text(out, json.dumps(payload))
    print(out, out.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
