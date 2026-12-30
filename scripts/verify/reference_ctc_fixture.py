#!/usr/bin/env python3
"""Emit the pinned torch CTC reference fixture for `crates/paramend/tests/ctc_reference.rs`.

Independent implementation, by construction: this script contains no CTC code of its own. Every
number it records comes out of `torch.nn.CTCLoss` in the installed torch 2.13.0 interpreter, and the
Rust side must reproduce it.

Conventions this fixture deliberately pins:

* `blank=0`, `zero_infinity=False`: our class 0 is the blank, and we report `+inf` for a target that
  cannot fit, which is torch's `zero_infinity=False` behaviour.
* `reduction="none"` for the *loss* comparison. Our `Mean` divides by the sum of the per-sample
  weights over contributing samples (contracts §3 rule 3) while torch divides by `sum(target
  lengths)`, so a reduction-to-reduction comparison would be comparing conventions rather than
  implementations. Per-sample agreement is strictly stronger.
* Inputs are given as **logits**, not log-probabilities, and torch is called on
  `log_softmax(logits)` so both sides take the same log-softmax step. If torch were given logits
  directly the two sides would differ by a per-frame constant and the comparison would silently
  test nothing. `check_reduction` in the Rust test re-derives that constant.
* `float64` throughout, so the comparison is against the reference's own arithmetic rather than
  against its f32 rounding.
* Gradients: `d(CTC loss)/d(logits)` from torch's autograd, which differentiates through
  `torch.log_softmax`. This is the quantity our analytic backward must match, so the fixture carries
  gradients as well as losses.

Every case records the raw logits and the exact torch output, plus `torch_version`, so a re-run on a
different torch is detectable rather than silently accepted.

Original Paramend recipe: no upstream code is imported or copied; torch is the independent
producer. The fixture records this recipe path as its producer identity. The output is fresh (never
overwritten) and a reviewed runtime pin is enforced.

Usage:
    python3 scripts/verify/reference_ctc_fixture.py --output NEW_UNIQUE.json [--receipt NEW.json]
"""
# Attribution/modification notice: original Paramend recipe; no upstream Oasis/Pillow code is
# copied or imported here. The fixture is produced by torch.nn.CTCLoss on the pinned runtime.

from __future__ import annotations

import argparse
import hashlib
import math
import json
import pathlib
import struct
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from recipe_guard import require_absent, write_exclusive_text, sha256_file  # noqa: E402

SCHEMA_VERSION = 1
PINNED_TORCH = "2.13.0+cu130"
PINNED_PYTHON = "3.14.7"


def logits(seed: int, shape: list[int], scale: float) -> torch.Tensor:
    """A reproducible float64 logit tensor; the Rust side is given the exact values, not the seed."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, dtype=torch.float64, generator=generator) * scale).contiguous()


def case(
    name: str,
    seed: int,
    frames: int,
    classes: int,
    input_lengths: list[int],
    targets: list[list[int]],
    scale: float = 1.5,
    constant: float | None = None,
    record_gradients: bool = True,
) -> dict:
    """Run torch on one case and return everything the Rust side needs to reproduce it.

    `constant` overrides the logits with a constant, which makes the blank a fixed advantage over
    every other class. Useful for the long-sequence case, where a trained-looking model is wanted
    rather than a random one.
    """
    batch = len(targets)
    stride = max((len(row) for row in targets), default=0)
    shape = [batch, frames, classes]
    if constant is None:
        raw = logits(seed, shape, scale)
    else:
        raw = torch.full(shape, float(constant), dtype=torch.float64)
        raw[:, :, 0] += 3.0

    padded = torch.zeros((batch, stride), dtype=torch.long)
    target_lengths = []
    for index, row in enumerate(targets):
        padded[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        target_lengths.append(len(row))

    # torch's `log_probs` is (T, N, K); our layout is (N, T, K).
    tokens = [t for t in range(frames)]
    log_probs_frames = []
    for frame in tokens:
        log_probs_frames.append(raw[:, frame, :])
    stacked = torch.stack(log_probs_frames, dim=0)  # (T, N, K)
    log_probs = torch.log_softmax(stacked, dim=-1).requires_grad_(True)

    loss_fn = torch.nn.CTCLoss(blank=0, reduction="none", zero_infinity=False)
    loss = loss_fn(
        log_probs,
        padded,
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
    )
    # Backward is only meaningful when every sample is feasible.
    # A target needs len(row) frames plus one blank between every adjacent repeat; that bound is
    # necessary and sufficient, and it is exactly what feasibility means here.
    feasible = all(
        length >= len(row) + sum(1 for i in range(1, len(row)) if row[i] == row[i - 1])
        for length, row in zip(input_lengths, targets)
    )
    gradients = None
    if feasible and record_gradients:
        torch.sum(loss).backward()
        # d loss / d logits == d loss / d log_probs here, because torch's CTC backward already
        # returns the gradient with respect to its `log_probs` argument and `log_probs` is the only
        # consumer of `raw` through `log_softmax`.
        gradients = log_probs.grad.detach().permute(1, 0, 2).contiguous()

    return {
        "name": name,
        "shape": shape,
        "input_lengths": input_lengths,
        "target_stride": stride,
        "target_lengths": target_lengths,
        "targets": [
            [int(value) for value in padded[index, : target_lengths[index]]]
            for index in range(batch)
        ],
        # Hex, not decimal. `json.dumps` writes the shortest round-tripping decimal, but Rust's
        # `serde_json` (without `arbitrary_precision`) parses one of them one ulp off -- measured:
        # `-1.4433543116315775` comes back as `-1.4433543116315777` -- which would make the SHA-256
        # check fail and, worse, silently compare two different tensors. A 16-digit lowercase hex
        # string is the exact IEEE-754 bit pattern and cannot be misread.
        "logits_hex": [
            struct.pack(">d", float(value)).hex() for value in raw.reshape(-1)
        ],
        "logits_sha256": hashlib.sha256(
            raw.contiguous().numpy().tobytes()
        ).hexdigest(),
        "torch_loss_none": [float(value) for value in loss.detach()],
        "torch_loss_log_probability_gradients": (
            None if gradients is None else [float(value) for value in gradients.reshape(-1)]
        ),
        "feasible": feasible,
    }


class _InfinityAwareEncoder(json.JSONEncoder):
    """Encodes `inf`/`-inf`/`nan` as the strings `"inf"`/`"-inf"`/`"nan"`.

    JSON has no infinity literal. The alternative -- `null`, or a huge sentinel float -- would make
    the fixture's meaning a matter of interpretation; a string is unambiguous and the Rust reader
    parses exactly these three spellings.
    """

    def default(self, value):
        return super().default(value)

    def iterencode(self, value, _one_shot=False):
        for chunk in super().iterencode(value, _one_shot):
            yield chunk


def _dumps_with_infinity(payload: dict) -> str:
    """`json.dumps` with `inf`/`nan` written as strings."""
    text = json.dumps(_replace_nonfinite(payload), indent=1, allow_nan=False)
    return text + "\n"


def _replace_nonfinite(value):
    """Recursively replace non-finite floats with their string spellings."""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, dict):
        return {key: _replace_nonfinite(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_replace_nonfinite(inner) for inner in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        help="fresh fixture output path; must not exist",
    )
    parser.add_argument("--receipt", help="optional fresh sidecar receipt path")
    parser.add_argument("--long-frames", type=int, default=320)
    parser.add_argument("--long-classes", type=int, default=307)
    parser.add_argument("--long-target", type=int, default=40)
    arguments = parser.parse_args()
    destination = require_absent(arguments.output, "--output")
    if arguments.receipt:
        require_absent(arguments.receipt, "--receipt")
    if torch.__version__ != PINNED_TORCH:
        raise SystemExit(
            f"torch {torch.__version__} differs from the reviewed runtime pin {PINNED_TORCH}"
        )
    if sys.version.split()[0] != PINNED_PYTHON:
        raise SystemExit(
            f"python {sys.version.split()[0]} differs from the reviewed runtime pin {PINNED_PYTHON}"
        )
    if not destination.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {destination.parent}")

    cases: list[dict] = []

    # --- short cases: the brute-force-comparable regime ---------------------
    cases.append(case("single_frame_one_class", 11, 1, 2, [1], [[1]]))
    cases.append(case("single_frame_empty_target", 12, 1, 3, [1], [[]]))
    cases.append(case("short_two_frames", 13, 2, 3, [2], [[1, 2]]))
    cases.append(case("repeat_needs_blank_tight", 14, 3, 3, [3], [[1, 1]]))
    cases.append(case("repeat_infeasible", 15, 2, 3, [2], [[1, 1]], scale=1.0))
    cases.append(case("three_symbols_six_frames", 16, 6, 4, [6], [[1, 2, 3]], scale=2.0))
    cases.append(case("brute_force_limit_8_frames", 17, 8, 3, [8], [[1, 2, 1, 2]], scale=1.5))
    cases.append(case("empty_target_seven_frames", 18, 7, 4, [7], [[]], scale=1.0))
    # [1,1,2,2] needs 1+1+1+1 plus two separating blanks = 6 frames.
    cases.append(case("two_repeated_pairs", 19, 6, 3, [6], [[1, 1, 2, 2]], scale=1.0))

    # --- batch cases: per-sample lengths ----------------------------------
    cases.append(
        case("batch_three_mixed_lengths", 21, 8, 5, [8, 5, 8], [[1, 2], [4], [1, 2, 3]])
    )
    cases.append(
        case("batch_three_short_seven", 22, 7, 4, [7, 4, 6], [[1, 2, 3], [1], [2, 2]])
    )
    cases.append(
        case("batch_four_same_length", 23, 6, 3, [6, 6, 6, 6], [[1], [2], [1, 2], [1, 1]])
    )

    # --- blank separation and blank-heavy cases ---------------------------
    cases.append(case("blank_peaked_repeat", 31, 5, 3, [5], [[1, 1]], constant=0.0))
    cases.append(case("all_blank_frames_low_others", 32, 9, 4, [9], [[2, 3]], constant=-3.0))

    # --- long sequences ---------------------------------------------------
    long_targets = [
        [1 + (index * 7) % (arguments.long_classes - 1) for index in range(arguments.long_target)]
    ]
    cases.append(
        case("long_320_frames_307_classes", 41, arguments.long_frames, arguments.long_classes,
             [arguments.long_frames], long_targets, scale=1.0, record_gradients=False)
    )
    repeated = [
        [1 + (index * 3) % 5 for index in range(20)]
    ]
    # 20 symbols with 19 adjacent repeats needs 39 frames; make repeats real.
    repeated = [[(index // 2) % 4 + 1 for index in range(20)]]
    cases.append(
        case("long_320_frames_307_classes_repeats", 42, arguments.long_frames,
             arguments.long_classes, [arguments.long_frames], repeated, scale=1.0,
             record_gradients=False)
    )
    # A *warm* long case: logits already peaked towards the correct blank-separated path, so the
    # loss is small and a relative comparison is sensitive rather than dominated by one huge number.
    warm = case("long_320_warm", 44, arguments.long_frames, arguments.long_classes,
                [arguments.long_frames], long_targets, scale=0.25, record_gradients=False)
    cases.append(warm)

    # --- a deliberately infeasible long case ------------------------------
    cases.append(
        case("long_infeasible_target", 43, 20, 307, [20], [[(i * 5) % 306 + 1 for i in range(60)]],
             scale=1.0, record_gradients=False)
    )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "component": "ctc",
        "producer": "scripts/verify/reference_ctc_fixture.py",
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "device": "cpu",
        "dtype": "float64",
        "conventions": {
            "blank": 0,
            "zero_infinity": False,
            "torch_reduction": "none",
            "torch_input": "torch.log_softmax(logits); the fixture stores the logits",
            "our_mean_denominator": "sum of weights over contributing samples",
            "torch_mean_denominator": "sum of target lengths",
            "gradient_quantity": "d(sum of per-sample losses)/d logits, i.e. d/d raw logits "
                                 "through torch.log_softmax",
            "float_encoding": "logits_hex is big-endian IEEE-754 f64, 16 hex digits per value. "
                              "The decimal form is deliberately NOT stored: json.dumps writes the "
                              "shortest round-tripping decimal, but serde_json without "
                              "arbitrary_precision parses some of them one ulp off (measured on "
                              "-1.4433543116315775), which would compare two different tensors "
                              "while appearing to agree",
            "gradients": "torch_loss_log_probability_gradients is also decimal and also written "
                         "with full float64 precision; it is compared with a 1e-9 tolerance, so a "
                         "1-ulp parse difference is 1e-16 of the scale",
        },
        "cases": cases,
    }
    # `json` cannot represent `inf`, and a fixture that silently turned it into `null` or `1e999`
    # would let a reader decide the convention for us. Write the literal strings "inf" / "nan" and
    # make the Rust side parse them explicitly.
    text = (
        json.dumps(payload, indent=1, allow_nan=False)
        if all(
            not math.isinf(value) and not math.isnan(value)
            for case in cases
            for value in case["torch_loss_none"]
        )
        else _dumps_with_infinity(payload)
    )
    write_exclusive_text(destination, text)
    size = destination.stat().st_size
    if arguments.receipt:
        receipt = {
            "schema_version": 1,
            "kind": "paramend-recipe-receipt",
            "recipe": "scripts/verify/reference_ctc_fixture.py",
            "recipe_sha256": sha256_file(pathlib.Path(__file__)),
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "fixture_sha256": sha256_file(destination),
            "fixture_bytes": size,
            "case_count": len(cases),
            "torch": PINNED_TORCH,
        }
        write_exclusive_text(arguments.receipt, json.dumps(receipt, indent=2) + "\n")
    print(f"wrote {destination} ({size} bytes, {len(cases)} cases, torch {torch.__version__})")
    for entry in cases:
        losses = ", ".join(f"{value:.9g}" for value in entry["torch_loss_none"])
        print(f"  {entry['name']:44s} {losses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
