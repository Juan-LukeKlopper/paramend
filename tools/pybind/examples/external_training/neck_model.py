#!/usr/bin/env python3
"""Exact PyTorch neck/raw-head module plus localization targets and loss for Paramend.

Attribution/modification notice: the forward equations and target/mask/letterbox
geometry below restate or translate operations from the pinned Oasis reference
implementation (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62; oasis.cpp SHA-256
23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f) as adapted in
`crates/paramend/src/neck.rs`, `pipeline.rs`, `detection.rs` and `training.rs`.
Apache-2.0 (see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md). Changes:
independent PyTorch CPU implementation for the bounded 18-tensor external-training
example with checked shapes/errors; upstream-derived geometry and arithmetic follow
the Paramend-native conventions (the supervised loss objective itself is original
Paramend work in `detection.rs`/`training.rs`).

This file is the trainable-component half of the bounded external-training example.
It does **not** reimplement the encoder and it does **not** read or write a
Paramend Rust training state. A caller executes the frozen encoder from a
deployed Paramend ONNX package, feeds the three dense features to :class:`NeckHead`,
and trains only the eighteen neck/head tensors with ordinary PyTorch autograd.

The forward equations mirror `crates/paramend/src/neck.rs` at the pinned public
shape contract (18 tensors, 186,762 parameters):

```text
Eg = E.transpose(1, 2).reshape(1, 512, side, side)      # side = canvas / 32
t  = mask16 * (nearest2(pw(Eg, dense/coarse/kernel)) + pw(S16, dense/mid/kernel))
t  = mask16 * (t + pw(dwconv(silu(cnorm(t, dense/neck_norm/scale)), dense/neck_dw),
                      dense/neck_pw/kernel))
d  = mask8  * (nearest2(t) + pw(S8, dense/fine/kernel))
for i in 0..3:
    d = mask8 * (d + pw(dwconv(silu(cnorm(d, dense/block_norm_i/scale)), dense/dw_i),
                        dense/pw_i/kernel))
D  = mask8 * silu(cnorm(d, dense/final_norm/scale))     # [1, 128, 4*side, 4*side]
raw = einsum("bchw,cd->bhwd", D, dense/out/kernel) + dense/bias   # [1, H, W, 10]
```

Weight layouts are the canonical checkpoint layouts: `dense/*_dw*` are HW1C
depthwise kernels and `dense/*/kernel` are `[in, out]` channel matrices. The
normalisation is `x * rsqrt(mean(x^2, dim=1) + 1e-6) * (1 + scale)`.

The target assignment and loss mirror the historical `task="localization"`
objective in `crates/paramend/src/detection.rs` / `training.rs`:
object_weight=object_weight=text_weight=size_weight=offset_weight=1,
sigmoid focal alpha=0.25 gamma=2, smooth-L1 beta=1, positive_radius=0, one
positive cell at the floor of the box centre clipped to the valid extent.
Missing annotations are not invented here: a record with an empty box list has
no positives and only the all-negative focal terms.

No campaign paths, dataset IDs or model files are hard-coded in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import hashlib
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Tensor inventory and layouts
# ---------------------------------------------------------------------------

#: The exact 18 neck/raw-head checkpoint names and shapes, in `neck::parameter_shapes` order.
PARAMETER_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("dense/coarse/kernel", (512, 128)),
    ("dense/mid/kernel", (256, 128)),
    ("dense/fine/kernel", (128, 128)),
    ("dense/neck_norm/scale", (128,)),
    ("dense/block_norm_0/scale", (128,)),
    ("dense/block_norm_1/scale", (128,)),
    ("dense/block_norm_2/scale", (128,)),
    ("dense/final_norm/scale", (128,)),
    ("dense/neck_dw", (3, 3, 1, 128)),
    ("dense/dw_0", (3, 3, 1, 128)),
    ("dense/dw_1", (3, 3, 1, 128)),
    ("dense/dw_2", (3, 3, 1, 128)),
    ("dense/neck_pw/kernel", (128, 128)),
    ("dense/pw_0/kernel", (128, 128)),
    ("dense/pw_1/kernel", (128, 128)),
    ("dense/pw_2/kernel", (128, 128)),
    ("dense/out/kernel", (128, 10)),
    ("dense/bias", (10,)),
)

PARAMETER_NAMES: tuple[str, ...] = tuple(name for name, _ in PARAMETER_SPECS)
PARAMETER_SHAPES: dict[str, tuple[int, ...]] = dict(PARAMETER_SPECS)
PARAMETER_COUNT: int = sum(int(np.prod(shape)) for _, shape in PARAMETER_SPECS)

PROJECT_NAMES = PARAMETER_NAMES[0:3]
NORM_NAMES = PARAMETER_NAMES[3:8]
DW_NAMES = PARAMETER_NAMES[8:12]
PW_NAMES = PARAMETER_NAMES[12:16]
HEAD_NAMES = PARAMETER_NAMES[16:18]

MODEL_CHANNELS = 512
MID_CHANNELS = 256
NECK_CHANNELS = 128
HEAD_CHANNELS = 10
NORM_EPSILON = 1e-6
SMOOTH_L1_BETA = 1.0
RAW_CHANNEL_NAMES = (
    "object_logit",
    "text_logit",
    "object_w",
    "object_h",
    "text_w",
    "text_h",
    "object_dx",
    "object_dy",
    "text_dx",
    "text_dy",
)

assert PARAMETER_COUNT == 186_762
assert (MODEL_CHANNELS, MID_CHANNELS, NECK_CHANNELS, HEAD_CHANNELS) == (512, 256, 128, 10)


class NeckCheckpointError(ValueError):
    """A neck checkpoint or parameter map violates the declared inventory or values."""


# ---------------------------------------------------------------------------
# Checkpoint validation, raw safetensors I/O and composition
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_safetensors_header(path: str | os.PathLike[str]) -> tuple[dict, int, int]:
    """Parse a Safetensors header and return (header, header_len, data_start)."""
    size = os.path.getsize(path)
    if size < 8:
        raise NeckCheckpointError(f"{path}: too small to be a safetensors file")
    with open(path, "rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        if header_len == 0 or header_len > size - 8:
            raise NeckCheckpointError(
                f"{path}: safetensors header length {header_len} exceeds file size {size}"
            )
        header_bytes = handle.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NeckCheckpointError(f"{path}: invalid safetensors JSON header: {error}") from error
    if not isinstance(header, dict):
        raise NeckCheckpointError(f"{path}: safetensors header is not a JSON object")
    return header, header_len, 8 + header_len


def read_safetensors_inventory(path: str | os.PathLike[str]) -> dict:
    """Return tensor metadata (dtype/shape/data_offsets) and ``__metadata__``."""
    header, _, data_start = _read_safetensors_header(path)
    size = os.path.getsize(path)
    metadata = header.pop("__metadata__", None)
    entries: dict[str, dict] = {}
    for name, info in header.items():
        if not isinstance(info, dict):
            raise NeckCheckpointError(f"{path}: tensor {name!r} entry is not an object")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not shape
            or not all(isinstance(d, int) and d > 0 for d in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) and v >= 0 for v in offsets)
            or offsets[0] > offsets[1]
            or data_start + offsets[1] > size
        ):
            raise NeckCheckpointError(f"{path}: malformed safetensors entry for {name!r}")
        entries[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": list(offsets),
            "bytes": offsets[1] - offsets[0],
        }
    return {
        "path": str(path),
        "bytes": size,
        "data_start": data_start,
        "metadata": metadata,
        "tensors": entries,
    }


def validate_neck_arrays(
    arrays: Mapping[str, np.ndarray], *, exact_inventory: bool = True
) -> dict[str, np.ndarray]:
    """Check names, shapes, F32 dtype and finiteness; return normalized C-order copies.

    With ``exact_inventory=True`` any extra key is refused, so a renamed or
    additively expanded file cannot pass as the 18-tensor neck checkpoint.
    """
    if not isinstance(arrays, Mapping):
        raise NeckCheckpointError(f"expected a mapping of tensor names to arrays, got {type(arrays)}")
    keys = set(arrays.keys())
    expected = set(PARAMETER_NAMES)
    missing = sorted(expected - keys)
    if missing:
        raise NeckCheckpointError(f"missing required neck tensor(s): {missing}")
    if exact_inventory:
        extra = sorted(keys - expected)
        if extra:
            raise NeckCheckpointError(f"unexpected extra tensor(s) in neck checkpoint: {extra}")
    normalized: dict[str, np.ndarray] = {}
    for name, shape in PARAMETER_SPECS:
        array = arrays[name]
        if not isinstance(array, np.ndarray):
            raise NeckCheckpointError(f"{name}: expected numpy.ndarray, got {type(array)}")
        if array.dtype != np.float32:
            raise NeckCheckpointError(
                f"{name}: dtype {array.dtype} is not float32/F32; F32 is required"
            )
        if tuple(array.shape) != shape:
            raise NeckCheckpointError(
                f"{name}: shape {tuple(array.shape)} differs from required {shape}"
            )
        if not np.isfinite(array).all():
            raise NeckCheckpointError(f"{name}: contains non-finite value(s)")
        normalized[name] = np.array(array, dtype=np.float32, order="C", copy=True)
    return normalized


def read_neck_checkpoint(
    path: str | os.PathLike[str], *, exact_inventory: bool = True
) -> dict[str, np.ndarray]:
    """Read the 18 neck/head tensors by exact name, shape, dtype and finiteness.

    For a full canonical checkpoint (583 tensors) pass ``exact_inventory=False``;
    the 18 required names are still checked exactly and extras are ignored only
    when the caller has separately pinned the container's SHA-256.
    """
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="numpy") as archive:
            keys = list(archive.keys())
            if exact_inventory:
                extra = sorted(set(keys) - set(PARAMETER_NAMES))
                if extra:
                    raise NeckCheckpointError(
                        f"unexpected extra tensor(s) in neck checkpoint: {extra}"
                    )
            missing = sorted(set(PARAMETER_NAMES) - set(keys))
            if missing:
                raise NeckCheckpointError(f"missing required neck tensor(s): {missing}")
            arrays = {name: archive.get_tensor(name) for name in PARAMETER_NAMES}
    except NeckCheckpointError:
        raise
    except Exception as error:
        raise NeckCheckpointError(f"{path}: cannot read safetensors checkpoint: {error}") from error
    return validate_neck_arrays(arrays, exact_inventory=exact_inventory)


def _encode_header(entries: Sequence[tuple[str, list[int], int, int]], metadata: dict | None) -> bytes:
    header: dict[str, object] = {}
    if metadata is not None:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise NeckCheckpointError("safetensors metadata must be a string-to-string map")
        header["__metadata__"] = metadata
    for name, shape, start, end in entries:
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, end]}
    raw = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    padding = (-(8 + len(raw))) % 8
    return raw + b" " * padding


def write_neck_safetensors(
    arrays: Mapping[str, np.ndarray],
    path: str | os.PathLike[str],
    *,
    metadata: dict | None = None,
) -> dict:
    """Write exactly the 18 F32 tensors as deterministic Safetensors, exclusively created.

    Refuses an existing destination rather than overwriting evidence.
    """
    normalized = validate_neck_arrays(arrays, exact_inventory=True)
    ordered = [(name, normalized[name]) for name in sorted(PARAMETER_NAMES)]
    entries: list[tuple[str, list[int], int, int]] = []
    payload = bytearray()
    for name, array in ordered:
        raw = array.astype("<f4", copy=False).tobytes(order="C")
        start = len(payload)
        payload.extend(raw)
        entries.append((name, list(array.shape), start, len(payload)))
    header = _encode_header(entries, metadata)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint {path}")
    with open(path, "xb") as handle:
        handle.write(struct.pack("<Q", len(header)))
        handle.write(header)
        handle.write(payload)
    return {"path": str(path), "bytes": 8 + len(header) + len(payload), "sha256": sha256_file(path)}


def tensor_set_digest_from_file(
    path: str | os.PathLike[str], names: Iterable[str] | None = None
) -> str:
    """Canonical digest over (name, shape, raw F32 bytes), matching Paramend's export rule."""
    inventory = read_safetensors_inventory(path)
    available = inventory["tensors"]
    selected = sorted(available.keys()) if names is None else sorted(set(names))
    missing = [name for name in selected if name not in available]
    if missing:
        raise NeckCheckpointError(f"{path}: missing tensor(s) for digest: {missing}")
    data_start = inventory["data_start"]
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for name in selected:
            info = available[name]
            if info["dtype"] != "F32":
                raise NeckCheckpointError(f"{path}: {name} has dtype {info['dtype']}, F32 required")
            name_bytes = name.encode("utf-8")
            hasher.update(struct.pack("<Q", len(name_bytes)))
            hasher.update(name_bytes)
            hasher.update(struct.pack("<Q", len(info["shape"])))
            for dim in info["shape"]:
                hasher.update(struct.pack("<Q", dim))
            raw_len = info["bytes"]
            expected = 4 * int(np.prod(info["shape"]))
            if raw_len != expected:
                raise NeckCheckpointError(
                    f"{path}: {name} payload has {raw_len} bytes, expected {expected}"
                )
            hasher.update(struct.pack("<Q", raw_len))
            handle.seek(data_start + info["data_offsets"][0])
            remaining = raw_len
            while remaining:
                chunk = handle.read(min(1 << 20, remaining))
                if not chunk:
                    raise NeckCheckpointError(f"{path}: truncated payload for {name}")
                hasher.update(chunk)
                remaining -= len(chunk)
    return hasher.hexdigest()


def compose_checkpoint(
    base_path: str | os.PathLike[str],
    trained_path: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    expected_base_sha256: str | None = None,
    expected_trained_sha256: str | None = None,
) -> dict:
    """Compose a trained tensor subset onto a frozen base without touching inherited bytes.

    Only names present in the trained file are substituted onto the base; every
    other base tensor's payload bytes are copied verbatim. The output header and
    metadata follow Paramend's canonical composition record:

      * ``paramend.composed_from_base_sha256``
      * ``paramend.composed_from_trained_sha256``
      * ``paramend.composed_substituted``

    The function fails closed on a hash mismatch, unknown added tensor, F32-type
    or shape mismatch, or an existing destination, then re-reads the output to
    verify every tensor's bytes against its declared source.
    """
    base_path = Path(base_path)
    trained_path = Path(trained_path)
    out_path = Path(out_path)
    base_sha = sha256_file(base_path)
    if expected_base_sha256 is not None and base_sha != expected_base_sha256:
        raise NeckCheckpointError(
            f"base checkpoint {base_path} has sha256 {base_sha}, expected {expected_base_sha256}"
        )
    trained_sha = sha256_file(trained_path)
    if expected_trained_sha256 is not None and trained_sha != expected_trained_sha256:
        raise NeckCheckpointError(
            f"trained checkpoint {trained_path} has sha256 {trained_sha}, "
            f"expected {expected_trained_sha256}"
        )
    base_inv = read_safetensors_inventory(base_path)
    trained_inv = read_safetensors_inventory(trained_path)
    base_tensors = base_inv["tensors"]
    trained_tensors = trained_inv["tensors"]
    added = sorted(set(trained_tensors) - set(base_tensors))
    if added:
        raise NeckCheckpointError(f"trained checkpoint adds tensor(s) absent from base: {added}")
    if not trained_tensors:
        raise NeckCheckpointError("trained checkpoint has no tensors to substitute")
    for name in sorted(trained_tensors):
        b = base_tensors[name]
        t = trained_tensors[name]
        if b["dtype"] != "F32" or t["dtype"] != "F32":
            raise NeckCheckpointError(f"{name}: base/trained dtypes must be F32")
        if b["shape"] != t["shape"]:
            raise NeckCheckpointError(
                f"{name}: trained shape {t['shape']} differs from base shape {b['shape']}"
            )
        if t["bytes"] != 4 * int(np.prod(t["shape"])):
            raise NeckCheckpointError(f"{name}: trained payload length is inconsistent with shape")

    names = sorted(base_tensors)
    metadata = {
        "paramend.composed_from_base_sha256": base_sha,
        "paramend.composed_from_trained_sha256": trained_sha,
        "paramend.composed_substituted": str(len(trained_tensors)),
    }
    entries: list[tuple[str, list[int], int, int]] = []
    layout: list[tuple[str, str, int, int, int]] = []  # name, source('base'/'trained'), offset, bytes, out_offset
    offset = 0
    for name in names:
        info = base_tensors[name]
        if info["dtype"] != "F32":
            raise NeckCheckpointError(f"base tensor {name} dtype {info['dtype']} is not F32")
        source = "trained" if name in trained_tensors else "base"
        chosen = trained_tensors[name] if source == "trained" else info
        length = chosen["bytes"]
        if length != 4 * int(np.prod(chosen["shape"])):
            raise NeckCheckpointError(f"{name}: payload length is inconsistent with shape")
        entries.append((name, list(info["shape"]), offset, offset + length))
        layout.append((name, source, chosen["data_offsets"][0], length, offset))
        offset += length
    header = _encode_header(entries, metadata)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "xb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        sources = {
            "base": (base_path, base_inv["data_start"]),
            "trained": (trained_path, trained_inv["data_start"]),
        }
        with open(base_path, "rb") as base_handle, open(trained_path, "rb") as trained_handle:
            handles = {"base": base_handle, "trained": trained_handle}
            for _, source, src_offset, length, _ in layout:
                handle = handles[source]
                handle.seek(sources[source][1] + src_offset)
                remaining = length
                while remaining:
                    chunk = handle.read(min(1 << 20, remaining))
                    if not chunk:
                        raise NeckCheckpointError(f"truncated source payload in {source} checkpoint")
                    out.write(chunk)
                    remaining -= len(chunk)

    # Independent post-write verification: every tensor's output payload equals
    # the chosen source payload byte-for-byte, including all inherited tensors.
    out_inv = read_safetensors_inventory(out_path)
    out_tensors = out_inv["tensors"]
    if sorted(out_tensors) != names:
        raise NeckCheckpointError("composed checkpoint tensor inventory differs from base")
    if out_path.stat().st_size != out_inv["data_start"] + offset:
        raise NeckCheckpointError("composed checkpoint size differs from expected payload")
    substituted: list[str] = []
    inherited: list[str] = []
    with open(base_path, "rb") as base_handle, open(trained_path, "rb") as trained_handle, open(
        out_path, "rb"
    ) as out_handle:
        for name, source, src_offset, length, out_offset in layout:
            src_handle = trained_handle if source == "trained" else base_handle
            src_start = (trained_inv if source == "trained" else base_inv)["data_start"] + src_offset
            out_start = out_inv["data_start"] + out_tensors[name]["data_offsets"][0]
            if out_tensors[name]["data_offsets"][0] != out_offset:
                raise NeckCheckpointError(f"{name}: output payload offset changed")
            src_handle.seek(src_start)
            out_handle.seek(out_start)
            remaining = length
            while remaining:
                size = min(1 << 20, remaining)
                left = src_handle.read(size)
                right = out_handle.read(size)
                if left != right or len(left) != size:
                    raise NeckCheckpointError(f"{name}: post-write bytes differ from source")
                remaining -= size
            (substituted if source == "trained" else inherited).append(name)
    substituted.sort()
    inherited.sort()
    return {
        "base": str(base_path),
        "base_sha256": base_sha,
        "trained": str(trained_path),
        "trained_sha256": trained_sha,
        "destination": str(out_path),
        "destination_sha256": sha256_file(out_path),
        "destination_bytes": out_path.stat().st_size,
        "tensors_total": len(names),
        "substituted_count": len(substituted),
        "inherited_count": len(inherited),
        "substituted": substituted,
        "metadata": metadata,
        "post_write_bytes_verified": True,
    }


# ---------------------------------------------------------------------------
# PyTorch neck + raw head module
# ---------------------------------------------------------------------------

def _check_input(name: str, tensor: torch.Tensor, rank: int) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name}: expected torch.Tensor, got {type(tensor)}")
    if tensor.ndim != rank:
        raise ValueError(f"{name}: rank {tensor.ndim} != required {rank}, shape {tuple(tensor.shape)}")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name}: dtype {tensor.dtype} != torch.float32")


def _pw(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Pointwise channel mixing: (x.permute(0,2,3,1) @ kernel).permute(0,3,1,2)."""
    return x.permute(0, 2, 3, 1).matmul(kernel).permute(0, 3, 1, 2)


def _dwconv(x: torch.Tensor, hw1c: torch.Tensor) -> torch.Tensor:
    """Depthwise 3x3 convolution with symmetric zero padding and stride 1.

    The checkpoint layout is HW1C; PyTorch's grouped-conv layout is OIHW, so the
    kernel is permuted to [C, 1, 3, 3] at use, preserving gradient flow.
    """
    channels = x.shape[1]
    if hw1c.shape != (3, 3, 1, channels):
        raise ValueError(f"depthwise kernel shape {tuple(hw1c.shape)} invalid for C={channels}")
    weight = hw1c.permute(3, 2, 0, 1).contiguous()
    return F.conv2d(x, weight, bias=None, stride=1, padding=1, groups=channels)


def _cnorm(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Channel RMS norm: x * rsqrt(mean(x^2, dim=1) + 1e-6) * (1 + scale)."""
    mean_square = (x * x).mean(dim=1, keepdim=True)
    inverse = torch.sqrt(mean_square + NORM_EPSILON).reciprocal()
    gain = (scale + 1.0).reshape(1, -1, 1, 1)
    return x * inverse * gain


def _nearest2(x: torch.Tensor) -> torch.Tensor:
    return x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)


class NeckHead(nn.Module):
    """The eighteen trainable neck/head tensors with the Paramend forward equations."""

    def __init__(self, arrays: Mapping[str, np.ndarray], *, exact_inventory: bool = True) -> None:
        super().__init__()
        normalized = validate_neck_arrays(arrays, exact_inventory=exact_inventory)
        self.project = nn.ParameterList(
            [nn.Parameter(torch.from_numpy(normalized[name])) for name in PROJECT_NAMES]
        )
        self.norm = nn.ParameterList(
            [nn.Parameter(torch.from_numpy(normalized[name])) for name in NORM_NAMES]
        )
        self.dw = nn.ParameterList(
            [nn.Parameter(torch.from_numpy(normalized[name])) for name in DW_NAMES]
        )
        self.pw = nn.ParameterList(
            [nn.Parameter(torch.from_numpy(normalized[name])) for name in PW_NAMES]
        )
        self.head_out = nn.Parameter(torch.from_numpy(normalized[HEAD_NAMES[0]]))
        self.head_bias = nn.Parameter(torch.from_numpy(normalized[HEAD_NAMES[1]]))

    def parameter_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def canonical_items(self) -> list[tuple[str, torch.Tensor]]:
        """Return (canonical checkpoint name, parameter) in `neck::parameter_shapes` order."""
        params = (
            list(self.project)
            + list(self.norm)
            + list(self.dw)
            + list(self.pw)
            + [self.head_out, self.head_bias]
        )
        return list(zip(PARAMETER_NAMES, params))

    def canonical_arrays(self) -> dict[str, np.ndarray]:
        """Detached CPU float32 arrays under canonical names, validated before return."""
        arrays = {
            name: parameter.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            for name, parameter in self.canonical_items()
        }
        return validate_neck_arrays(arrays, exact_inventory=True)

    def _validate_features(
        self,
        e: torch.Tensor,
        s16: torch.Tensor,
        s8: torch.Tensor,
        mask16: torch.Tensor,
        mask8: torch.Tensor,
    ) -> tuple[int, int, int]:
        for label, tensor, rank in (
            ("e", e, 3),
            ("s16", s16, 4),
            ("s8", s8, 4),
            ("mask16", mask16, 4),
            ("mask8", mask8, 4),
        ):
            _check_input(label, tensor, rank)
        if e.shape[0] != 1 or s16.shape[0] != 1 or s8.shape[0] != 1:
            raise ValueError(f"neck batch must be 1, got {[e.shape[0], s16.shape[0], s8.shape[0]]}")
        if s16.shape[2] != s16.shape[3] or s16.shape[2] % 2 != 0 or s16.shape[2] == 0:
            raise ValueError(f"s16 extent {tuple(s16.shape)} must be an even square > 0")
        mid_extent = int(s16.shape[2])
        side = mid_extent // 2
        if e.shape[2] != MODEL_CHANNELS:
            raise ValueError(f"e channels {e.shape[2]} != {MODEL_CHANNELS}")
        if e.shape[1] != side * side:
            raise ValueError(f"e tokens {e.shape[1]} != side*side {side * side} for side={side}")
        if s16.shape[1] != MID_CHANNELS:
            raise ValueError(f"s16 channels {s16.shape[1]} != {MID_CHANNELS}")
        fine_extent = 2 * mid_extent
        if tuple(s8.shape) != (1, NECK_CHANNELS, fine_extent, fine_extent):
            raise ValueError(
                f"s8 shape {tuple(s8.shape)} != {(1, NECK_CHANNELS, fine_extent, fine_extent)}"
            )
        if tuple(mask16.shape) != (1, 1, mid_extent, mid_extent):
            raise ValueError(
                f"mask16 shape {tuple(mask16.shape)} != {(1, 1, mid_extent, mid_extent)}"
            )
        if tuple(mask8.shape) != (1, 1, fine_extent, fine_extent):
            raise ValueError(
                f"mask8 shape {tuple(mask8.shape)} != {(1, 1, fine_extent, fine_extent)}"
            )
        return side, mid_extent, fine_extent

    def _res_block(
        self,
        x: torch.Tensor,
        norm_scale: torch.Tensor,
        dw_kernel: torch.Tensor,
        pw_kernel: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        inner = _dwconv(F.silu(_cnorm(x, norm_scale)), dw_kernel)
        projected = _pw(inner, pw_kernel)
        return mask * (x + projected)

    def forward_with_dense(
        self,
        e: torch.Tensor,
        s16: torch.Tensor,
        s8: torch.Tensor,
        mask16: torch.Tensor,
        mask8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        side, _, fine_extent = self._validate_features(e, s16, s8, mask16, mask8)
        eg = e.permute(0, 2, 1).reshape(1, MODEL_CHANNELS, side, side)
        t = mask16 * (_nearest2(_pw(eg, self.project[0])) + _pw(s16, self.project[1]))
        t = self._res_block(t, self.norm[0], self.dw[0], self.pw[0], mask16)
        d = mask8 * (_nearest2(t) + _pw(s8, self.project[2]))
        for index in range(3):
            d = self._res_block(
                d,
                self.norm[index + 1],
                self.dw[index + 1],
                self.pw[index + 1],
                mask8,
            )
        dense = mask8 * F.silu(_cnorm(d, self.norm[4]))
        flat = dense.reshape(NECK_CHANNELS, fine_extent * fine_extent)
        mixed = flat.transpose(0, 1).matmul(self.head_out)
        raw = mixed.reshape(1, fine_extent, fine_extent, HEAD_CHANNELS) + self.head_bias.reshape(
            1, 1, 1, HEAD_CHANNELS
        )
        return dense, raw

    def forward(
        self,
        e: torch.Tensor,
        s16: torch.Tensor,
        s8: torch.Tensor,
        mask16: torch.Tensor,
        mask8: torch.Tensor,
    ) -> torch.Tensor:
        _, raw = self.forward_with_dense(e, s16, s8, mask16, mask8)
        return raw


# ---------------------------------------------------------------------------
# Letterbox geometry, masks and target assignment (mirrors training.rs / detection.rs)
# ---------------------------------------------------------------------------

def python_round(value: float) -> int:
    """Python round-half-to-even, made explicit as in Paramend's pipeline Frame."""
    floor = math.floor(value)
    fraction = value - floor
    if fraction < 0.5 or (fraction == 0.5 and int(floor) % 2 == 0):
        return int(floor)
    return int(floor + 1)


@dataclass(frozen=True)
class Frame:
    """Letterbox frame: source extent, canvas, top-left resized extent and ratio."""

    source: tuple[int, int]
    canvas: int
    extent: tuple[int, int]
    ratio: float

    @classmethod
    def new(cls, source_width: int, source_height: int, canvas: int) -> "Frame":
        if source_width <= 0 or source_height <= 0:
            raise ValueError("source dimensions must be positive")
        if canvas <= 0 or canvas % 32 != 0:
            raise ValueError(f"canvas {canvas} must be a positive multiple of 32")
        ratio = canvas / max(source_width, source_height)
        extent_w = max(python_round(source_width * ratio), 1)
        extent_h = max(python_round(source_height * ratio), 1)
        if max(extent_w, extent_h) != canvas:
            raise ValueError(f"letterbox extent {(extent_w, extent_h)} does not fill canvas {canvas}")
        return cls((source_width, source_height), canvas, (extent_w, extent_h), ratio)

    def forward_pixels(self, box_pixels: Sequence[float]) -> np.ndarray:
        """Original-image pixel box -> canvas-fraction box, f64 arithmetic cast to f32."""
        if len(box_pixels) != 4:
            raise ValueError("box must have four coordinates [x0,y0,x1,y1]")
        scale_x = self.extent[0] / self.source[0]
        scale_y = self.extent[1] / self.source[1]
        scales = (scale_x, scale_y, scale_x, scale_y)
        out = np.empty(4, dtype=np.float32)
        for index in range(4):
            value = np.float64(np.float32(box_pixels[index]))
            pixels = value * scales[index]
            out[index] = np.float32(pixels / self.canvas)
        return out


def spatial_mask(canvas: int, extent_height: int, extent_width: int, stride: int) -> np.ndarray:
    """The decoder/encoder valid-extent mask: top-left ceil(extent/stride) block = 1.

    Shape is ``[1, 1, canvas/stride, canvas/stride]`` float32, exactly
    ``encoder::spatial_mask`` / ``verify.scale_masks``.
    """
    if canvas <= 0 or stride <= 0 or canvas % stride != 0:
        raise ValueError(f"canvas {canvas} must be a positive multiple of stride {stride}")
    if not (0 < extent_height <= canvas and 0 < extent_width <= canvas):
        raise ValueError(f"extent {(extent_height, extent_width)} outside canvas {canvas}")
    side = canvas // stride
    data = np.zeros((1, 1, side, side), dtype=np.float32)
    valid_rows = (extent_height + stride - 1) // stride
    valid_cols = (extent_width + stride - 1) // stride
    data[0, 0, : min(valid_rows, side), : min(valid_cols, side)] = 1.0
    return data


@dataclass
class Targets:
    """Detection targets in the exact layout the loss consumes."""

    assignments: list[tuple[int, str, tuple[int, int]]]
    object_centres: list[int]
    text_centres: list[int]
    width_height: torch.Tensor
    offsets: torch.Tensor
    positive_mask: torch.Tensor
    grid: tuple[int, int]
    valid_extent: tuple[int, int]
    clipped: int
    collisions: int

    def positives(self, kind: str) -> int:
        if kind == "object":
            return len(self.object_centres)
        if kind == "text":
            return len(self.text_centres)
        raise ValueError(f"unknown box kind {kind!r}")

    def total_positives(self) -> int:
        return len(self.object_centres) + len(self.text_centres)


_BOX_TOL = 1e-4
_PIXEL_TOL = 1e-3
_KIND_INDEX = {"object": 0, "text": 1}
_KIND_NAMES = ("object", "text")


def encode_targets_canvas_boxes(
    canvas_boxes: Sequence[Sequence[float]],
    frame: Frame,
    grid: int,
    *,
    kinds: Sequence[str] | None = None,
    positive_radius: int = 0,
) -> Targets:
    """Encode already-converted canvas-fraction boxes onto a ``grid x grid`` raw head.

    Mirrors ``detection::encode_targets_with``: box centre cell is
    ``(floor(cx), floor(cy))`` clipped to the valid extent, collision resolution
    keeps the box whose centre is strictly closest to the cell centre (ties keep
    the earlier box), and radius zero assigns only that single cell per box.
    """
    if grid <= 0 or 512 % grid != 0:
        raise ValueError(f"grid {grid} must be a positive divisor of 512")
    if positive_radius < 0 or positive_radius > 4:
        raise ValueError(f"positive_radius {positive_radius} must lie in [0, 4]")
    if kinds is None:
        kinds = ["object"] * len(canvas_boxes)
    if len(kinds) != len(canvas_boxes):
        raise ValueError("kinds length differs from boxes length")
    for kind in kinds:
        if kind not in _KIND_INDEX:
            raise ValueError(f"unknown box kind {kind!r}")

    # training.rs maps the actual letterbox extent onto the historical 512
    # virtual canvas and asks detection.rs for the valid cell extent.
    virtual_w = frame.extent[0] * 512 // frame.canvas
    virtual_h = frame.extent[1] * 512 // frame.canvas
    if virtual_w <= 0 or virtual_h <= 0:
        raise ValueError("empty virtual image extent")
    valid_cols = min(max((virtual_w * grid + 511) // 512, 1), grid)
    valid_rows = min(max((virtual_h * grid + 511) // 512, 1), grid)
    stride = 512 // grid
    area_x = valid_cols * stride / 512.0
    area_y = valid_rows * stride / 512.0
    area_x_f32 = np.float32(area_x)
    area_y_f32 = np.float32(area_y)
    grid_f32 = np.float32(grid)

    selected: dict[tuple[int, int, int], dict] = {}
    collisions = 0
    clipped = 0
    radius_offsets = [(dy, dx) for dy in range(-positive_radius, positive_radius + 1)
                      for dx in range(-positive_radius, positive_radius + 1)]

    for index, (raw_box, kind) in enumerate(zip(canvas_boxes, kinds)):
        box = np.asarray(raw_box, dtype=np.float32)
        if box.shape != (4,):
            raise ValueError(f"box {index}: expected 4 canvas-fraction coordinates")
        if not np.isfinite(box).all():
            raise ValueError(f"box {index}: non-finite canvas coordinates")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"box {index}: empty canvas box {box.tolist()}")
        if (
            box[0] < -_BOX_TOL
            or box[1] < -_BOX_TOL
            or box[2] > 1.0 + _BOX_TOL
            or box[3] > 1.0 + _BOX_TOL
        ):
            raise ValueError(f"box {index}: canvas box leaves the canvas")
        if box[0] >= area_x_f32 + np.float32(_BOX_TOL) or box[1] >= area_y_f32 + np.float32(_BOX_TOL):
            raise ValueError(
                f"box {index}: canvas box {box.tolist()} has no overlap with image area "
                f"[{area_x:.6f}, {area_y:.6f}]"
            )
        scaled = box * grid_f32
        if scaled[2] <= scaled[0] or scaled[3] <= scaled[1]:
            raise ValueError(f"box {index}: collapses to zero grid extent")
        centre_x = np.float32((scaled[0] + scaled[2]) / np.float32(2.0))
        centre_y = np.float32((scaled[1] + scaled[3]) / np.float32(2.0))
        size_x = np.float32(scaled[2] - scaled[0])
        size_y = np.float32(scaled[3] - scaled[1])
        raw_row = min(max(int(math.floor(float(centre_y))), 0), grid)
        raw_col = min(max(int(math.floor(float(centre_x))), 0), grid)
        row = min(raw_row, valid_rows - 1)
        col = min(raw_col, valid_cols - 1)
        offset_x = np.float32(centre_x - np.float32(col))
        offset_y = np.float32(centre_y - np.float32(row))
        clipped += int(row != raw_row or col != raw_col)
        grid_box = {
            "centre": (centre_x, centre_y),
            "size": (size_x, size_y),
            "offset": (offset_x, offset_y),
            "row": row,
            "col": col,
        }
        kind_index = _KIND_INDEX[kind]

        def cell_distance(cell_row: int, cell_col: int) -> float:
            dx = np.float32(centre_x - np.float32(cell_col + 0.5))
            dy = np.float32(centre_y - np.float32(cell_row + 0.5))
            return float(np.sqrt(np.float32(dx * dx + dy * dy)))

        for dy, dx in radius_offsets:
            candidate_row = row + dy
            candidate_col = col + dx
            if not (0 <= candidate_row < grid and 0 <= candidate_col < grid):
                continue
            key = (kind_index, candidate_row, candidate_col)
            if dy == 0 and dx == 0:
                distance = cell_distance(row, col)
            else:
                distance = cell_distance(candidate_row, candidate_col)
            contest = {
                "source": index,
                "kind": kind,
                "row": candidate_row,
                "col": candidate_col,
                "distance": distance,
                "grid_box": grid_box,
            }
            existing = selected.get(key)
            if existing is None:
                selected[key] = contest
            elif distance >= existing["distance"]:
                collisions += 1
            else:
                collisions += 1
                selected[key] = contest

    positive_mask = np.zeros((1, 2, grid, grid), dtype=np.float32)
    width_height = np.zeros((1, 4, grid, grid), dtype=np.float32)
    offsets = np.zeros((1, 4, grid, grid), dtype=np.float32)
    assignments: list[tuple[int, str, tuple[int, int]]] = []
    object_centres: list[int] = []
    text_centres: list[int] = []
    for (kind_index, row, col), contest in sorted(selected.items()):
        kind = _KIND_NAMES[kind_index]
        grid_box = contest["grid_box"]
        assignments.append((int(contest["source"]), kind, (row, col)))
        positive_mask[0, kind_index, row, col] = 1.0
        base = 2 * kind_index
        width_height[0, base + 0, row, col] = grid_box["size"][0]
        width_height[0, base + 1, row, col] = grid_box["size"][1]
        offsets[0, base + 0, row, col] = grid_box["offset"][0]
        offsets[0, base + 1, row, col] = grid_box["offset"][1]
        flat = row * grid + col
        (object_centres if kind == "object" else text_centres).append(flat)

    return Targets(
        assignments=assignments,
        object_centres=object_centres,
        text_centres=text_centres,
        width_height=torch.from_numpy(width_height),
        offsets=torch.from_numpy(offsets),
        positive_mask=torch.from_numpy(positive_mask),
        grid=(grid, grid),
        valid_extent=(valid_rows, valid_cols),
        clipped=clipped,
        collisions=collisions,
    )


def encode_targets_pixels(
    boxes_pixels: Sequence[Sequence[float]],
    source_width: int,
    source_height: int,
    canvas: int = 64,
    *,
    kinds: Sequence[str] | None = None,
    positive_radius: int = 0,
) -> tuple[Targets, Frame]:
    """Encode original-image half-open pixel boxes for one record.

    Returns ``(targets, frame)``. An empty box list is legal and yields zero
    positives plus all-zero regression targets; missing annotations are not
    turned into invented negatives beyond the ordinary all-negative heatmap.
    """
    if canvas % 8 != 0:
        raise ValueError(f"canvas {canvas} must be a multiple of 8 for stride-8 targets")
    frame = Frame.new(source_width, source_height, canvas)
    if kinds is None:
        kinds = ["object"] * len(boxes_pixels)
    if len(kinds) != len(boxes_pixels):
        raise ValueError("kinds length differs from boxes length")
    canvas_boxes: list[np.ndarray] = []
    for index, box in enumerate(boxes_pixels):
        if len(box) != 4:
            raise ValueError(f"box {index}: expected 4 pixel coordinates [x0,y0,x1,y1]")
        values = [float(v) for v in box]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"box {index}: non-finite pixel coordinates {values}")
        if values[2] <= values[0] or values[3] <= values[1]:
            raise ValueError(f"box {index}: empty box {values}")
        if (
            values[0] < -_PIXEL_TOL
            or values[1] < -_PIXEL_TOL
            or values[2] > source_width + _PIXEL_TOL
            or values[3] > source_height + _PIXEL_TOL
        ):
            raise ValueError(
                f"box {index}: pixel box {values} leaves {source_width}x{source_height} source"
            )
        canvas_boxes.append(frame.forward_pixels(values))
    targets = encode_targets_canvas_boxes(
        canvas_boxes, frame, canvas // 8, kinds=kinds, positive_radius=positive_radius
    )
    return targets, frame


# ---------------------------------------------------------------------------
# Localization loss (historical detection objective with localisation defaults)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectionConfig:
    """Objective hyperparameters mirroring Paramend's DetectionConfig defaults."""

    object_weight: float = 1.0
    text_weight: float = 1.0
    size_weight: float = 1.0
    offset_weight: float = 1.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    iou_threshold: float = 0.5

    def validate(self) -> None:
        for label, value in (
            ("object_weight", self.object_weight),
            ("text_weight", self.text_weight),
            ("size_weight", self.size_weight),
            ("offset_weight", self.offset_weight),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label}={value} must be finite and non-negative")
        if not math.isfinite(self.focal_alpha) or not (0.0 <= self.focal_alpha <= 1.0):
            raise ValueError(f"focal_alpha={self.focal_alpha} must lie in [0, 1]")
        if not math.isfinite(self.focal_gamma) or self.focal_gamma < 0.0:
            raise ValueError(f"focal_gamma={self.focal_gamma} must be finite and non-negative")
        if not math.isfinite(self.iou_threshold) or not (0.0 < self.iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold={self.iou_threshold} must lie in (0, 1]")


def focal_kind(
    logits: torch.Tensor,
    heat: torch.Tensor,
    positives: int,
    config: DetectionConfig,
) -> torch.Tensor:
    """Sigmoid focal loss for one kind, normalised by max(P_k, 1)."""
    probability = torch.sigmoid(logits)
    log_positive = -F.logsigmoid(logits)
    log_negative = -F.logsigmoid(-logits)
    positive_weight = ((1.0 - probability) ** config.focal_gamma) * config.focal_alpha
    negative_weight = (probability ** config.focal_gamma) * (1.0 - config.focal_alpha)
    negative_heat = 1.0 - heat
    positive_term = positive_weight * log_positive * heat
    negative_term = negative_weight * log_negative * negative_heat
    return (positive_term + negative_term).sum() / float(max(positives, 1))


def smooth_l1_element(difference: torch.Tensor) -> torch.Tensor:
    """Elementwise smooth-L1 with beta=1: 0.5 d^2 for d<1, d-0.5 otherwise."""
    beta = SMOOTH_L1_BETA
    quadratic = 0.5 * difference * difference / beta
    linear = difference - 0.5 * beta
    return torch.where(difference < beta, quadratic, linear)


def smooth_l1_kind(difference: torch.Tensor, mask: torch.Tensor, positives: int) -> torch.Tensor:
    """Mean smooth-L1 over two regression channels masked to positive cells."""
    elements = smooth_l1_element(difference)
    denominator = float(max(2 * positives, 1))
    return (elements * mask).sum() / denominator


def detection_loss(
    raw: torch.Tensor,
    targets: Targets,
    config: DetectionConfig | None = None,
) -> tuple[torch.Tensor, dict]:
    """Weighted localization objective and its scalar parts.

    ``raw`` must be ``[1, H, W, 10]`` float32 at ``targets.grid``; channel order
    is object logit, text logit, object/text sizes, object/text offsets.
    """
    cfg = DetectionConfig() if config is None else config
    cfg.validate()
    _check_input("raw", raw, 4)
    if targets.grid[0] != targets.grid[1]:
        raise ValueError(f"raw grid must be square, got {targets.grid}")
    grid = targets.grid[0]
    if tuple(raw.shape) != (1, grid, grid, HEAD_CHANNELS):
        raise ValueError(
            f"raw shape {tuple(raw.shape)} != required {(1, grid, grid, HEAD_CHANNELS)}"
        )

    size_target = targets.width_height.permute(0, 2, 3, 1)
    offset_target = targets.offsets.permute(0, 2, 3, 1)
    size_difference = (raw[..., 2:6].abs() - size_target).abs()
    offset_difference = (raw[..., 6:10] - offset_target).abs()
    object_mask = targets.positive_mask[:, 0:1, :, :].permute(0, 2, 3, 1)
    text_mask = targets.positive_mask[:, 1:2, :, :].permute(0, 2, 3, 1)
    object_positives = len(targets.object_centres)
    text_positives = len(targets.text_centres)

    object_focal = focal_kind(raw[..., 0:1], object_mask, object_positives, cfg)
    text_focal = focal_kind(raw[..., 1:2], text_mask, text_positives, cfg)
    object_size = smooth_l1_kind(size_difference[..., 0:2], object_mask, object_positives)
    text_size = smooth_l1_kind(size_difference[..., 2:4], text_mask, text_positives)
    object_offset = smooth_l1_kind(offset_difference[..., 0:2], object_mask, object_positives)
    text_offset = smooth_l1_kind(offset_difference[..., 2:4], text_mask, text_positives)

    weighted_focal = object_focal * cfg.object_weight + text_focal * cfg.text_weight
    weighted_size = (
        object_size * cfg.object_weight + text_size * cfg.text_weight
    ) * cfg.size_weight
    weighted_offset = (
        object_offset * cfg.object_weight + text_offset * cfg.text_weight
    ) * cfg.offset_weight
    total = weighted_focal + weighted_size + weighted_offset

    parts = {
        "total": float(total.detach().item()),
        "focal": float(weighted_focal.detach().item()),
        "object_focal": float(object_focal.detach().item()),
        "text_focal": float(text_focal.detach().item()),
        "size": float(weighted_size.detach().item()),
        "offset": float(weighted_offset.detach().item()),
        "object_size": float(object_size.detach().item()),
        "object_offset": float(object_offset.detach().item()),
        "text_size": float(text_size.detach().item()),
        "text_offset": float(text_offset.detach().item()),
        "positives": targets.total_positives(),
        "object_positives": object_positives,
        "text_positives": text_positives,
        "collisions": targets.collisions,
    }
    return total, parts


def declared_encoder_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """The 417 declared encoder tensor names/shapes, mirroring `encoder::parameter_shapes`.

    Used only to separate the frozen-encoder digest from the rest of a full
    canonical checkpoint. This module does not implement the encoder.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    shapes["stem/w0"] = (3, 3, 3, 32)
    for index, channels in enumerate((32, 64, 128, 256, 512)):
        shapes[f"stem/norm_{index}/scale"] = (channels,)
        if index > 0:
            shapes[f"stem/dw_{index}"] = (3, 3, 1, channels // 2)
            shapes[f"stem/pw_{index}/kernel"] = (channels // 2, channels)
    body_keys = (
        "mix_norm/scale",
        "mix/dw_value",
        "mix/b_value",
        "mix/dw_gate",
        "mix/b_gate",
        "mix/dw_down",
        "hconv_norm/scale",
        "hconv/gate_conv",
        "hconv/gate_bias",
        "hconv/value_conv",
        "hconv/out_conv",
        "grn/gamma",
        "grn/beta",
    )
    for index in range(16):
        for key in body_keys:
            if key.startswith("mix/dw_"):
                shape = (3, 3, 1, 512)
            elif key.endswith("_conv"):
                shape = (512, 65)
            else:
                shape = (512,)
            shapes[f"body_{index}/{key}"] = shape
    top_keys = (
        ("attn_norm/scale", (512,)),
        ("attn_gate", (1,)),
        ("post_attn_norm/scale", (512,)),
        ("hconv_norm/scale", (512,)),
        ("self_attn/q_norm/scale", (32,)),
        ("self_attn/k_norm/scale", (32,)),
        ("self_attn/q_proj/kernel", (512, 128)),
        ("self_attn/k_proj/kernel", (512, 32)),
        ("self_attn/v_proj/kernel", (512, 64)),
        ("self_attn/gate_proj/kernel", (512, 256)),
        ("self_attn/out_proj/kernel", (256, 512)),
        ("hconv/gate_conv", (512, 65)),
        ("hconv/value_conv", (512, 65)),
        ("hconv/out_conv", (512, 65)),
        ("hconv/gate_bias", (512,)),
    )
    for index in range(12):
        for key, shape in top_keys:
            shapes[f"top_{index}/{key}"] = shape
        shapes[f"level_norm_{index}/scale"] = (512,)
    shapes["registers"] = (4, 512)
    shapes["level_gates"] = (12, 512)
    shapes["enc_norm/scale"] = (512,)
    assert len(shapes) == 417
    return shapes
