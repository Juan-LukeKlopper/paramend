#!/usr/bin/env python3
"""Independent NumPy reference for the auxiliary decoder (schema 2).

Original Paramend code: the whole auxiliary decoder, its teacher-forced loss and its gradient are
re-implemented in NumPy from the published definitions and declared parameter shapes. It shares no
code with the Rust implementation or with the upstream Oasis reference.

Every input is explicit; `--output` must name a fresh path and is never overwritten. No network
access is performed. The persisted component token `paramend-aux-sequence` is a format contract.

Usage:
  python3 scripts/reference_aux_sequence.py --output NEW_UNIQUE.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import require_absent, write_exclusive_text, sha256_file  # noqa: E402

PINNED_NUMPY = "2.5.3"
# ---- must mirror the declared constants -------------------------------------
READER_CHANNELS = 384
READER_CLASSES = 307
READER_TOKENS = 80
AUX_BOS = 0
AUX_EOS = READER_CLASSES
AUX_PAD = READER_CLASSES + 1
AUX_VOCAB = READER_CLASSES + 2
AUX_WIDTH = 128
AUX_HEADS = 8
AUX_HEAD_WIDTH = AUX_WIDTH // AUX_HEADS
AUX_FEED_FORWARD = 2 * AUX_WIDTH
AUX_MAX_SEQUENCE = 128
ZC_NORM_EPS = 1e-6

NAMES = [
    "aux/token_embedding",
    "aux/position_embedding",
    "aux/in_proj/kernel",
    "aux/in_proj/bias",
    "aux/cross_q/kernel",
    "aux/cross_kv/kernel",
    "aux/self_qkv/kernel",
    "aux/self_out/kernel",
    "aux/ff_up/kernel",
    "aux/ff_down/kernel",
    "aux/norm_in/scale",
    "aux/norm_out/scale",
    "aux/out/kernel",
]
SHAPES = [
    [AUX_VOCAB, AUX_WIDTH],
    [AUX_MAX_SEQUENCE, AUX_WIDTH],
    [READER_CHANNELS, AUX_WIDTH],
    [AUX_WIDTH],
    [AUX_WIDTH, AUX_WIDTH],
    [AUX_WIDTH, 2 * AUX_WIDTH],
    [AUX_WIDTH, 3 * AUX_WIDTH],
    [AUX_WIDTH, AUX_WIDTH],
    [AUX_WIDTH, AUX_FEED_FORWARD],
    [AUX_FEED_FORWARD, AUX_WIDTH],
    [AUX_WIDTH],
    [AUX_WIDTH],
    [AUX_WIDTH, AUX_VOCAB],
]


def initial_values(index: int, name: str, shape: list[int]) -> np.ndarray:
    """The declared initialisation rule, written again in NumPy.

    The Rust side derives the same numbers from an xorshift64 sequence. Re-deriving
    them here rather than shipping them means the fixture also checks that the
    initialisation rule is what the documentation says it is.
    """
    count = int(np.prod(shape))
    if name.endswith("/scale"):
        return np.ones(count, dtype=np.float64)
    if name.endswith("/bias"):
        return np.zeros(count, dtype=np.float64)
    fan_in = AUX_WIDTH if name in ("aux/token_embedding", "aux/position_embedding") else shape[0]
    # The Rust implementation evaluates `unit`, the escalation to `[-1, 1)` and the
    # `gain` multiply in `f32`, storing `f32`. Widening to `f64` here would produce a
    # *different* initialisation, because each f32 rounding is part of the recipe.
    # The arithmetic below therefore rounds exactly where the Rust code rounds.
    gain32 = np.float32(1.0 / np.sqrt(np.float32(max(fan_in, 1))))
    state = np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(
        (index * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    )
    out = np.empty(count, dtype=np.float32)
    mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    for i in range(count):
        state ^= (state << np.uint64(13)) & mask
        state ^= state >> np.uint64(7)
        state ^= (state << np.uint64(17)) & mask
        state &= mask
        unit = np.float32(float(state >> np.uint64(40)) / float(1 << 24))
        out[i] = np.float32(np.float32(unit * np.float32(2.0) - np.float32(1.0)) * gain32)
    return out.reshape(shape).astype(np.float64)


def zc_norm(x: np.ndarray, scale: np.ndarray, dim: int) -> np.ndarray:
    """`x * (mean(x^2, dim) + 1e-6)^-0.5 * (scale + 1)`, broadcast on `dim`."""
    inverse = 1.0 / np.sqrt(np.mean(x * x, axis=dim, keepdims=True) + ZC_NORM_EPS)
    gain = np.ones(x.ndim, dtype=np.float64)
    gain[dim] = scale.shape[0]
    return x * inverse * (scale.reshape(gain.astype(int).tolist()) + 1.0)


def softmax(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def forward(p: dict[str, np.ndarray], visual: np.ndarray, frames: list[int],
            tokens: list[list[int]], condition: str) -> dict:
    """One teacher-forced forward pass, written from the documented arithmetic."""
    batch = visual.shape[0]
    sequence = max(len(row) for row in tokens)
    if condition == "blank":
        visual = np.zeros_like(visual)

    ids = np.full((batch, sequence), AUX_PAD, dtype=np.int64)
    for b, row in enumerate(tokens):
        ids[b, : len(row)] = row
    flat_ids = ids.reshape(-1)
    positions = np.tile(np.arange(sequence), batch)

    embedded = (
        p["aux/token_embedding"][flat_ids] + p["aux/position_embedding"][positions]
    ).reshape(batch, sequence, AUX_WIDTH)
    x = zc_norm(embedded, p["aux/norm_in/scale"], dim=2)

    projected = visual.reshape(-1, READER_CHANNELS) @ p["aux/in_proj/kernel"]
    projected = projected + p["aux/in_proj/bias"]
    memory = projected.reshape(batch, READER_TOKENS, AUX_WIDTH)
    kv = (memory @ p["aux/cross_kv/kernel"]).reshape(
        batch, READER_TOKENS, 2, AUX_HEADS, AUX_HEAD_WIDTH
    )

    cross_out = np.empty((batch, sequence, AUX_WIDTH), dtype=np.float64)
    peak = np.empty((batch,), dtype=np.float64)
    for b in range(batch):
        q = (x[b] @ p["aux/cross_q/kernel"]).reshape(sequence, AUX_HEADS, AUX_HEAD_WIDTH)
        k = kv[b, :, 0]
        v = kv[b, :, 1]
        valid = np.arange(READER_TOKENS) < frames[b]
        bias = np.where(valid, 0.0, -np.inf)
        heads = []
        peaks = []
        for h in range(AUX_HEADS):
            scores = q[:, h, :] @ k[:, h, :].T / np.sqrt(AUX_HEAD_WIDTH) + bias[None, :]
            w = softmax(scores, axis=1)
            peaks.append(np.max(w, axis=1).mean())
            heads.append(w @ v[:, h, :])
        peak[b] = float(np.mean(peaks))
        cross_out[b] = x[b] + np.concatenate(heads, axis=1)

    # causal self-attention, per sample
    self_out = np.empty_like(cross_out)
    causal = np.where(np.tri(sequence) > 0, 0.0, -np.inf)
    for b in range(batch):
        qkv = (cross_out[b] @ p["aux/self_qkv/kernel"]).reshape(
            sequence, 3, AUX_HEADS, AUX_HEAD_WIDTH
        )
        heads = []
        for h in range(AUX_HEADS):
            scores = qkv[:, 0, h, :] @ qkv[:, 1, h, :].T / np.sqrt(AUX_HEAD_WIDTH) + causal
            heads.append(softmax(scores, axis=1) @ qkv[:, 2, h, :])
        joined = np.concatenate(heads, axis=1) @ p["aux/self_out/kernel"]
        self_out[b] = cross_out[b] + joined

    hidden = silu(self_out.reshape(-1, AUX_WIDTH) @ p["aux/ff_up/kernel"])
    projected = (hidden @ p["aux/ff_down/kernel"]).reshape(batch, sequence, AUX_WIDTH)
    gated = self_out + projected * sigmoid(projected)
    normalised = zc_norm(gated, p["aux/norm_out/scale"], dim=2)
    logits = (normalised.reshape(-1, AUX_WIDTH) @ p["aux/out/kernel"]).reshape(
        batch, sequence, AUX_VOCAB
    )
    lengths = [len(row) for row in tokens]
    return {
        "logits": logits,
        "normalised": normalised,
        "peak_attention": float(peak.mean()),
        "lengths": lengths,
    }


def loss_and_gradient(logits: np.ndarray, tokens: list[list[int]],
                      lengths: list[int]) -> tuple[float, np.ndarray, int]:
    """Teacher-forced mean cross entropy and its exact gradient, in float64."""
    batch, sequence, vocab = logits.shape
    gradient = np.zeros_like(logits)
    total = 0.0
    positions = 0
    for b in range(batch):
        supervised = lengths[b] - 1
        for i in range(supervised):
            target = tokens[b][i + 1]
            row = logits[b, i]
            m = np.max(row)
            normaliser = m + np.log(np.sum(np.exp(row - m)))
            probs = np.exp(row - normaliser)
            gradient[b, i] = probs
            gradient[b, i, target] -= 1.0
            total += -(row[target] - normaliser)
            positions += 1
    gradient /= positions
    return total / positions, gradient, positions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, help="fresh output path; must not exist")
    args = ap.parse_args()
    out = require_absent(args.output, "--output")
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    if np.__version__ != PINNED_NUMPY:
        raise SystemExit(
            f"numpy {np.__version__} differs from the reviewed runtime pin {PINNED_NUMPY}"
        )

    params = {
        name: initial_values(i, name, shape) for i, (name, shape) in enumerate(zip(NAMES, SHAPES))
    }

    # A deterministic visual stream: real frames carry a per-position signature, so a
    # masking error moves the output measurably.
    tokens = [[AUX_BOS, 5, 6, 7, AUX_EOS], [AUX_BOS, 9, 10, AUX_EOS]]
    frames = [40, 55]
    visual = np.zeros((2, READER_TOKENS, READER_CHANNELS), dtype=np.float64)
    for b in range(2):
        for t in range(READER_TOKENS):
            value = ((b * 31 + t) % 11) * 0.1 - 0.5 if t < frames[b] else 7.5
            visual[b, t, :] = value * (1.0 + np.arange(READER_CHANNELS) * 1e-4)

    cases = {}
    for condition in ("original", "blank"):
        result = forward(params, visual, frames, tokens, condition)
        mean, gradient, positions = loss_and_gradient(
            result["logits"], tokens, result["lengths"]
        )
        # d(loss)/d(W_out) = normalised^T @ d(loss)/d(logits), over the flattened
        # batch and sequence axes. This checks the final linear layer only; the
        # central differences below also check the upstream attention path.
        flat_norm = result["normalised"].reshape(-1, AUX_WIDTH)
        flat_grad = gradient.reshape(-1, AUX_VOCAB)
        grad_out = flat_norm.T @ flat_grad
        # Central differences test the whole route into visual features and every
        # auxiliary parameter. Two step sizes expose cancellation or truncation.
        probes = []
        def objective():
            r = forward(params, visual, frames, tokens, condition)
            return loss_and_gradient(r["logits"], tokens, r["lengths"])[0]
        variables = [(name, value) for name, value in params.items()]
        variables.append(("visual", visual))
        for name, value in variables:
            indices = ([0, 383, 40 * READER_CHANNELS, value.size - 1]
                       if name == "visual" else [0, value.size // 2, value.size - 1])
            for index in indices:
                original = value.flat[index]
                derivatives = []
                for step in (1e-3, 5e-4):
                    value.flat[index] = original + step
                    plus = objective()
                    value.flat[index] = original - step
                    minus = objective()
                    value.flat[index] = original
                    derivatives.append((plus - minus) / (2 * step))
                if not np.isclose(*derivatives, rtol=2e-3, atol=1e-8):
                    raise AssertionError((name, index, derivatives))
                probes.append(dict(name=name, index=index, derivative=derivatives[1],
                                   coarse_derivative=derivatives[0]))
        case = {
            "gradient_probes": probes,
            "condition": condition,
            "loss": mean,
            "positions": positions,
            "logits_shape": list(result["logits"].shape),
            "peak_attention": result["peak_attention"],
            "logit_x0_e0": float(result["logits"][0, 0, 0]),
            "logit_x0_last": float(result["logits"][0, -1, -1]),
            "logit_x1_last": float(result["logits"][1, -1, -1]),
            "out_kernel_gradient_sha256": hashlib.sha256(
                np.ascontiguousarray(grad_out, dtype=np.float64).tobytes()
            ).hexdigest(),
            "out_kernel_gradient_l2": float(np.sqrt(np.sum(grad_out * grad_out))),
            "out_kernel_gradient_absmax": float(np.max(np.abs(grad_out))),
        }
        cases[condition] = case

    # Parameter digests, so the Rust side can prove it re-derived the same values.
    # The Rust side hashes `f64::from(f32_value)`, i.e. the f32 widened exactly. Hashes
    # are therefore taken over the f32-rounded values widened to f64, not over an f64
    # computation that never touched f32.
    digests = {
        name: hashlib.sha256(
            np.ascontiguousarray(v.astype(np.float32), dtype=np.float32)
            .astype(np.float64)
            .tobytes()
        ).hexdigest()
        for name, v in params.items()
    }

    fixture = {
        "schema_version": 2,
        "component": "paramend-aux-sequence",
        "kind": "independent-numpy-reference",
        "producer": "scripts/reference_aux_sequence.py",
        "producer_sha256": sha256_file(pathlib.Path(__file__)),
        "numpy_version": np.__version__,
        "note": (
            "Every number here is produced by this file's own NumPy implementation of "
            "the documented arithmetic. The Rust implementation is compared against "
            "it; that direction is what makes the check independent."
        ),
        "constants": {
            "reader_channels": READER_CHANNELS,
            "reader_tokens": READER_TOKENS,
            "aux_vocab": AUX_VOCAB,
            "aux_width": AUX_WIDTH,
            "aux_heads": AUX_HEADS,
            "aux_max_sequence": AUX_MAX_SEQUENCE,
            "zc_norm_eps": ZC_NORM_EPS,
        },
        "parameter_digests": digests,
        "tokens": tokens,
        "frames": frames,
        "cases": cases,
        "tolerance": {
            "logit_relative": 1e-6,
            "logit_absolute": 1e-6,
            "loss_relative": 1e-6,
            "parameter_digest_exact": True,
        },
    }
    write_exclusive_text(out, json.dumps(fixture, indent=1) + "\n")
    print(json.dumps({"output": str(out), "cases": list(cases)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
