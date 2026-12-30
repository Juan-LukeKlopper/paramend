#!/usr/bin/env python3
"""Independent NumPy diagnostic for one CQ group, with an exclusive output path.

Original Paramend diagnostic recipe. It reads the canonical archive bytes directly and imports no
Rust codec or Oasis quantizer. The first row of record 777 has 32 visible columns in a padded
128-column group; re-encoding therefore measures the norm of a reconstructed, cropped direction,
rather than recovering the original stored norm by identity. Diagnostic only: one cropped group,
not a replacement for the master CQ control input.

The persisted archive identity token is verified before parsing; no network access is performed.
"""
import argparse
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import require_absent, sha256_file, write_exclusive_json  # noqa: E402


def measure(path):
    data = pathlib.Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237":
        raise ValueError("canonical archive identity differs")
    table = 196 + 4 * struct.unpack_from("<I", data, 8)[0]
    at = table + 44 * 777
    rows, columns = struct.unpack_from("<II", data, at + 4)
    offset, size = struct.unpack_from("<QQ", data, at + 20)
    group, bits = struct.unpack_from("<II", data, at + 36)
    if (data[at], rows, columns, group, bits) != (3, 64, 32, 128, 2):
        raise ValueError("record 777 geometry differs")
    payload = data[offset:offset + size]
    codebook = np.frombuffer(data, dtype="<f4", count=4, offset=196).astype(np.float64)
    codes = np.array([(payload[i // 4] >> (2 * (i % 4))) & 3 for i in range(128)])
    stored_norm = struct.unpack_from("<e", payload, rows * 128 // 4)[0]
    h = np.array([[(-1 if (i & j).bit_count() % 2 else 1) / np.sqrt(128)
                   for j in range(128)] for i in range(128)], dtype=np.float64)
    original = ((codebook[codes] * stored_norm) @ h)[:columns]
    rotated = np.pad(original, (0, 128 - columns)) @ h
    new_norm = np.linalg.norm(rotated)
    rounded_norm = float(np.float16(new_norm))
    new_codes = np.searchsorted((codebook[:-1] + codebook[1:]) / 2,
                               rotated / max(new_norm, 1e-30), side="left")
    second = ((codebook[new_codes] * rounded_norm) @ h)[:columns]
    error = float(np.linalg.norm(second - original) / np.linalg.norm(original))
    if error <= 0 or not np.isfinite(error):
        raise ValueError("non-idempotence control did not observe a finite change")
    log_norm = np.log(stored_norm)
    step = 1e-6
    direction = original / stored_norm
    derivative = (np.exp(log_norm + step) * direction
                  - np.exp(log_norm - step) * direction) / (2 * step)
    expected_derivative = np.exp(log_norm) * direction
    derivative_error = float(np.linalg.norm(derivative - expected_derivative)
                             / np.linalg.norm(expected_derivative))
    rounded_plus = float(np.float16(np.exp(log_norm + step)))
    rounded_minus = float(np.float16(np.exp(log_norm - step)))
    return dict(archive_sha256=digest, record=777, row=0,
                stored_norm=stored_norm, reconstructed_norm=float(new_norm),
                reencoded_fp16_norm=rounded_norm,
                changed_codes=int(np.count_nonzero(codes != new_codes)),
                continuous_derivative_relative_error=derivative_error,
                serialized_norm_finite_difference=(rounded_plus - rounded_minus) / (2 * step),
                relative_l2=error, arithmetic="independent float64 normalized Sylvester matrix; FP16 norm storage",
                scope="one actual group; not full-reader or task-output parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, help="verified canonical archive path")
    parser.add_argument("--output", required=True, help="fresh output path; must not exist")
    args = parser.parse_args()
    out = require_absent(args.output, "--output")
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    result = measure(args.archive)
    result["producer"] = "scripts/reference_codec.py"
    result["producer_sha256"] = sha256_file(pathlib.Path(__file__))
    result["numpy_version"] = np.__version__
    write_exclusive_json(out, result, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
