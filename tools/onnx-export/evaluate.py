#!/usr/bin/env python3
"""Full-split ONNX evaluation aligned to Paramend's valid-object deployment policy.

Attribution/modification notice: this evaluator restates the letterbox geometry,
valid-object decoding, filtering, original-pixel restoration and detection metrics
of the Oasis-derived Paramend implementation (`crates/paramend/src/pipeline.rs`,
`detection.rs`, `preprocess.rs`), adapted from the pinned Oasis reference
implementation (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md). Changes: independent Python
evaluation driver over ONNX Runtime CPU with explicit identity checks and fail-closed
errors; geometry, decoding and metric conventions follow the native implementation.

This script is an evaluation driver, not an exporter or a verifier replacement. It loads a
package's own `verify.py`, checks the package bytes and the dataset manifest/image identities,
runs both ONNX graphs with ONNX Runtime on CPU using fixed single-thread options, applies the
same valid-extent object decoding, filtering and original-pixel restoration as the maintained
native evaluator, and computes both the maintained `detection_metrics` proposal metrics and the
historical per-image 11-point AP50.

Sealed test records are never opened. Only `train` and `validation` are accepted.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import json
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EXIT_EVALUATION_ERROR = 1
EXIT_OK = 0

ALLOWED_CANVASES = (64, 128, 256, 512)
GRID_STRIDE = 8
HISTORICAL_CONFIDENCE = 0.05
OPERATING_THRESHOLDS = (0.05, 0.3, 0.5)
PROPOSAL_K = (1, 5, 10, 20)
OBJECT_CANDIDATE_LIMIT = 64
OBJECT_CHANNELS = {
    "class_id": 0,
    "centre_channel": 0,
    "width_channel": 2,
    "height_channel": 3,
    "offset_x_channel": 6,
    "offset_y_channel": 7,
}
DETECTION_METRICS_PROTOCOL = (
    "coco101-f64-grid-v2; 101-point precision envelope; global stable score order; "
    "greedy one-to-one maximum IoU; AP50/75; no crowd/area ranges; unlimited maxDet; "
    "absent classes excluded; proposal recall ignores class"
)
DEFAULT_POLICY = {
    "canvas": 64,
    "task": "object",
    "decoder": "valid",
    "confidence": 0.0,
    "nms_iou": 0.5,
    "max_predictions": None,
    "retain_arrays": False,
}


class EvaluationError(RuntimeError):
    """Fail-closed evaluation error. The CLI exits non-zero and writes no summary."""


# ------------------------------------------------------------------------------------------
# Small deterministic helpers
# ------------------------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def strict_json_loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def load_json_document(path: str | os.PathLike[str], what: str) -> tuple[Any, str]:
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise EvaluationError(f"cannot read {what} {os.fspath(path)}: {error}") from error
    digest = sha256_bytes(raw)
    try:
        value = strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as error:
        raise EvaluationError(f"invalid JSON in {what} {os.fspath(path)}: {error}") from error
    return value, digest


def python_round(value: float) -> int:
    """Python's round-half-to-even, the exact rule in paramend::preprocess."""
    floor = math.floor(value)
    fraction = value - floor
    if fraction < 0.5 or (fraction == 0.5 and int(floor) % 2 == 0):
        return int(floor)
    return int(floor + 1)


def _f32(value: Any) -> np.float32:
    return np.float32(value)


def _f32_total_key(value: Any) -> int:
    """Order-preserving unsigned key matching Rust f32::total_cmp (finite values)."""
    bits = struct.unpack("<I", struct.pack("<f", float(np.float32(value))))[0]
    if bits & 0x80000000:
        return (~bits) & 0xFFFFFFFF
    return bits | 0x80000000


def _f32_clamp(value: np.float32, low: float, high: float) -> np.float32:
    value = np.float32(value)
    low_f = np.float32(low)
    high_f = np.float32(high)
    if value < low_f:
        return low_f
    if value > high_f:
        return high_f
    return value


# ------------------------------------------------------------------------------------------
# Geometry: canvas fractions <-> original-image pixels, matching pipeline::Frame
# ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameGeometry:
    source_width: int
    source_height: int
    canvas: int
    extent_width: int
    extent_height: int
    ratio: float

    @classmethod
    def build(cls, source_width: int, source_height: int, canvas: int) -> "FrameGeometry":
        if not isinstance(source_width, int) or not isinstance(source_height, int):
            raise EvaluationError("image dimensions must be integers")
        if source_width <= 0 or source_height <= 0:
            raise EvaluationError("empty source image")
        if source_width > 1 << 20 or source_height > 1 << 20:
            raise EvaluationError("implausible source image dimensions")
        if not isinstance(canvas, int) or canvas < 32 or canvas > 4096 or canvas % 32 != 0:
            raise EvaluationError("canvas must be a positive multiple of 32 in [32,4096]")
        ratio = canvas / float(max(source_width, source_height))
        extent_width = max(python_round(source_width * ratio), 1)
        extent_height = max(python_round(source_height * ratio), 1)
        if max(extent_width, extent_height) != canvas:
            raise EvaluationError(
                f"letterbox extent {extent_width}x{extent_height} does not fill canvas {canvas}"
            )
        return cls(
            source_width=source_width,
            source_height=source_height,
            canvas=canvas,
            extent_width=extent_width,
            extent_height=extent_height,
            ratio=ratio,
        )

    @property
    def scale(self) -> tuple[float, float]:
        return (
            self.extent_width / float(self.source_width),
            self.extent_height / float(self.source_height),
        )

    def forward_box(self, pixels: Any) -> np.ndarray:
        """Original pixels -> canvas fractions as f32, matching Frame::forward."""
        if len(pixels) != 4:
            raise EvaluationError("box must have four coordinates")
        scale_x, scale_y = self.scale
        result = []
        for index in range(4):
            value = np.float32(pixels[index])
            if not np.isfinite(value):
                raise EvaluationError("non-finite box coordinate")
            source = float(value)
            px = source * (scale_x if index % 2 == 0 else scale_y)
            result.append(np.float32(px / float(self.canvas)))
        return np.asarray(result, dtype=np.float32)

    def restore_box(self, fraction: Any) -> np.ndarray:
        """Canvas fractions -> unclamped-then-clamped original pixels, matching Frame::restore."""
        if len(fraction) != 4:
            raise EvaluationError("box must have four coordinates")
        scale_x, scale_y = self.scale
        result = []
        for index in range(4):
            value = np.float32(fraction[index])
            if not np.isfinite(value):
                raise EvaluationError("non-finite canvas box")
            canvas_px = float(value) * float(self.canvas)
            raw = np.float32(canvas_px / (scale_x if index % 2 == 0 else scale_y))
            limit = self.source_width if index % 2 == 0 else self.source_height
            result.append(_f32_clamp(raw, 0.0, limit))
        return np.asarray(result, dtype=np.float32)

    def valid_extent(self) -> tuple[int, int]:
        """[rows, columns] valid cells at stride 8, ceil(letterboxed extent / 8)."""
        return (
            (self.extent_height + GRID_STRIDE - 1) // GRID_STRIDE,
            (self.extent_width + GRID_STRIDE - 1) // GRID_STRIDE,
        )

    def in_padding(self, box: Any) -> bool:
        """True when a canvas-fraction box has no overlap with the image area."""
        values = [np.float32(v) for v in box]
        if not all(np.isfinite(v) for v in values):
            raise EvaluationError("non-finite canvas box")
        area_x = np.float32(np.float32(self.extent_width) / np.float32(self.canvas))
        area_y = np.float32(np.float32(self.extent_height) / np.float32(self.canvas))
        zero = np.float32(0.0)
        return bool(
            values[2] <= zero
            or values[3] <= zero
            or values[0] >= area_x
            or values[1] >= area_y
        )


# ------------------------------------------------------------------------------------------
# Decode and postprocess, matching detection::decode_objects + deployment_eval filters
# ------------------------------------------------------------------------------------------
def iou_f32(left: Any, right: Any) -> np.float32:
    """f32 intersection-over-union, matching detection::intersection_over_union."""
    l = [np.float32(v) for v in left]
    r = [np.float32(v) for v in right]
    if not all(np.isfinite(v) for v in l + r):
        return np.float32(0.0)
    inter_w = max(np.float32(0.0), np.float32(min(l[2], r[2]) - max(l[0], r[0])))
    inter_h = max(np.float32(0.0), np.float32(min(l[3], r[3]) - max(l[1], r[1])))
    intersection = np.float32(inter_w * inter_h)
    left_area = np.float32(
        max(np.float32(0.0), np.float32(l[2] - l[0]))
        * max(np.float32(0.0), np.float32(l[3] - l[1]))
    )
    right_area = np.float32(
        max(np.float32(0.0), np.float32(r[2] - r[0]))
        * max(np.float32(0.0), np.float32(r[3] - r[1]))
    )
    union = np.float32(left_area + right_area - intersection)
    if union <= np.float32(0.0):
        return np.float32(0.0)
    return np.float32(intersection / union)


def sigmoid_f32(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore"):
        result = np.float32(1.0) / (np.float32(1.0) + np.exp(-array, dtype=np.float32))
    return np.asarray(result, dtype=np.float32)


def object_spec_from_labels(labels: Any) -> dict[str, int]:
    if not isinstance(labels, dict) or labels.get("kind") != "paramend.detection-labels":
        raise EvaluationError("labels.json is not a Paramend detection-labels document")
    if labels.get("schema_version", 1) != 1:
        raise EvaluationError("unsupported labels.json schema")
    if labels.get("raw_channels") != 10:
        raise EvaluationError("labels.json raw channel count must be 10")
    classes = labels.get("classes")
    if not isinstance(classes, list):
        raise EvaluationError("labels.json classes must be a list")
    matches = [entry for entry in classes if isinstance(entry, dict) and entry.get("name") == "object"]
    if len(matches) != 1:
        raise EvaluationError("labels.json must declare exactly one object class")
    entry = matches[0]
    spec: dict[str, int] = {}
    for key, expected in OBJECT_CHANNELS.items():
        value = entry.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value != expected:
            raise EvaluationError(
                f"labels.json object field {key} is {value!r}, expected {expected}"
            )
        spec[key] = value
    cap = entry.get("candidate_cap")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap != OBJECT_CANDIDATE_LIMIT:
        raise EvaluationError(
            f"labels.json object candidate_cap is {cap!r}, expected {OBJECT_CANDIDATE_LIMIT}"
        )
    spec["candidate_cap"] = cap
    return spec


def validate_policy(policy: dict[str, Any] | None) -> dict[str, Any]:
    if policy is None:
        policy = dict(DEFAULT_POLICY)
    if not isinstance(policy, dict):
        raise EvaluationError("policy must be an object")
    allowed_keys = set(DEFAULT_POLICY)
    if set(policy) != allowed_keys:
        raise EvaluationError(
            f"policy keys must be {sorted(allowed_keys)}, got {sorted(policy)}"
        )
    canvas = policy["canvas"]
    if isinstance(canvas, bool) or not isinstance(canvas, int) or canvas not in ALLOWED_CANVASES:
        raise EvaluationError(f"unsupported canvas {canvas!r}; expected one of {ALLOWED_CANVASES}")
    if policy["task"] != "object":
        raise EvaluationError("only task=object is supported by this evaluator")
    if policy["decoder"] != "valid":
        raise EvaluationError("only decoder=valid is supported by this evaluator")
    for key in ("confidence", "nms_iou"):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EvaluationError(f"policy {key} must be numeric")
        if not math.isfinite(float(value)) or not (0.0 <= float(value) <= 1.0):
            raise EvaluationError(f"policy {key} must be finite and in [0,1]")
    max_predictions = policy["max_predictions"]
    if max_predictions is not None:
        if (
            isinstance(max_predictions, bool)
            or not isinstance(max_predictions, int)
            or not (1 <= max_predictions <= 4096)
        ):
            raise EvaluationError("policy max_predictions must be null or an integer in [1,4096]")
    if policy["retain_arrays"] is not False:
        raise EvaluationError("this evaluator does not retain raw arrays; retain_arrays must be false")
    return dict(policy)


def decode_valid_object(
    raw: Any,
    valid_extent: tuple[int, int],
    confidence: float,
    nms_iou: float,
    spec: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Decode raw [1,G,G,10] logits with valid-object centre channel 0 and mask extent."""
    if spec is None:
        spec = dict(OBJECT_CHANNELS)
        spec["candidate_cap"] = OBJECT_CANDIDATE_LIMIT
    array = np.asarray(raw)
    if array.ndim != 4 or array.shape[0] != 1 or array.shape[3] != 10 or array.shape[1] != array.shape[2]:
        raise EvaluationError(f"raw head shape {array.shape} is not [1,G,G,10] with G==G>0")
    if array.shape[1] <= 0:
        raise EvaluationError("raw head grid must be positive")
    if array.dtype != np.float32:
        if not np.issubdtype(array.dtype, np.floating):
            raise EvaluationError(f"raw head dtype {array.dtype} is not float32")
        array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise EvaluationError("non-finite raw head output")
    grid = int(array.shape[1])
    if isinstance(valid_extent, (tuple, list)) and len(valid_extent) == 2:
        valid_rows, valid_cols = int(valid_extent[0]), int(valid_extent[1])
    else:
        raise EvaluationError("valid_extent must be [rows, columns]")
    if valid_rows <= 0 or valid_cols <= 0 or valid_rows > grid or valid_cols > grid:
        raise EvaluationError("valid_extent must satisfy 0 < rows,columns <= grid")
    confidence_f = np.float32(confidence)
    nms_iou_f = np.float32(nms_iou)
    if not np.isfinite(confidence_f) or not np.isfinite(nms_iou_f):
        raise EvaluationError("non-finite decode threshold")
    if not (0.0 <= float(confidence_f) <= 1.0 and 0.0 <= float(nms_iou_f) <= 1.0):
        raise EvaluationError("decode thresholds must lie in [0,1]")

    values = array[0]
    heat = np.full((grid, grid), -np.inf, dtype=np.float32)
    centre = int(spec["centre_channel"])
    heat[:valid_rows, :valid_cols] = sigmoid_f32(values[:valid_rows, :valid_cols, centre])

    peaks: list[tuple[int, np.float32]] = []
    for row in range(valid_rows):
        for column in range(valid_cols):
            score = heat[row, column]
            if not (score >= confidence_f):
                continue
            r0 = max(0, row - 1)
            r1 = min(grid, row + 2)
            c0 = max(0, column - 1)
            c1 = min(grid, column + 2)
            if np.any(heat[r0:r1, c0:c1] > score):
                continue
            peaks.append((row * grid + column, score))

    peaks.sort(key=lambda item: (-_f32_total_key(item[1]), item[0]))

    width_channel = int(spec["width_channel"])
    height_channel = int(spec["height_channel"])
    offset_x_channel = int(spec["offset_x_channel"])
    offset_y_channel = int(spec["offset_y_channel"])
    cap = int(spec["candidate_cap"])
    extent = np.float32(grid)
    kept: list[dict[str, Any]] = []
    for flat, score in peaks:
        row, column = divmod(flat, grid)
        base = values[row, column]
        width = np.abs(np.float32(base[width_channel]))
        height = np.abs(np.float32(base[height_channel]))
        centre_x = np.float32(np.float32(column) + np.float32(base[offset_x_channel]))
        centre_y = np.float32(np.float32(row) + np.float32(base[offset_y_channel]))
        half_w = np.float32(width / np.float32(2.0))
        half_h = np.float32(height / np.float32(2.0))
        box = np.asarray(
            [
                np.float32((centre_x - half_w) / extent),
                np.float32((centre_y - half_h) / extent),
                np.float32((centre_x + half_w) / extent),
                np.float32((centre_y + half_h) / extent),
            ],
            dtype=np.float32,
        )
        if not np.isfinite(box).all() or not np.isfinite(score):
            raise EvaluationError("non-finite decoded candidate")
        if any(iou_f32(box, other["canvas_box"]) > nms_iou_f for other in kept):
            continue
        kept.append(
            {
                "canvas_box": box,
                "score": np.float32(score),
                "kind": "Object",
                "cell": [int(row), int(column)],
            }
        )
        if len(kept) >= cap:
            break
    return kept


def filter_decoded_candidates(
    candidates: list[dict[str, Any]],
    frame: FrameGeometry,
    max_predictions: int | None = None,
) -> list[dict[str, Any]]:
    """Apply native padding/degenerate filters, restore original pixels, and optional cap."""
    if max_predictions is not None:
        if (
            isinstance(max_predictions, bool)
            or not isinstance(max_predictions, int)
            or not (1 <= max_predictions <= 4096)
        ):
            raise EvaluationError("max_predictions must be null or an integer in [1,4096]")
    result: list[dict[str, Any]] = []
    for candidate in candidates:
        box = np.asarray(candidate["canvas_box"], dtype=np.float32)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise EvaluationError("non-finite decoded candidate box")
        score = np.float32(candidate["score"])
        if not np.isfinite(score):
            raise EvaluationError("non-finite decoded candidate score")
        if frame.in_padding(box):
            continue
        restored = frame.restore_box(box)
        if not np.isfinite(restored).all():
            raise EvaluationError("non-finite restored box")
        if not (restored[2] > restored[0] and restored[3] > restored[1]):
            continue
        result.append(
            {
                "canvas_box": box,
                "score": score,
                "kind": str(candidate.get("kind", "Object")),
                "cell": [int(candidate["cell"][0]), int(candidate["cell"][1])],
                "restored_box": restored,
            }
        )
        if max_predictions is not None and len(result) >= max_predictions:
            break
    return result


def public_outputs(filtered: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    boxes = [
        {
            "bbox": [float(v) for v in item["restored_box"]],
            "class_id": 0,
            "score": float(item["score"]),
        }
        for item in filtered
    ]
    canvas_predictions = [
        {
            "canvas_box": [float(v) for v in item["canvas_box"]],
            "score": float(item["score"]),
            "kind": item["kind"],
            "cell": [int(item["cell"][0]), int(item["cell"][1])],
        }
        for item in filtered
    ]
    return boxes, canvas_predictions


# ------------------------------------------------------------------------------------------
# Metrics: maintained detection_metrics and historical 11-point per-image AP50
# ------------------------------------------------------------------------------------------
def _object_from_input(value: dict[str, Any]) -> dict[str, Any]:
    try:
        bbox = value["bbox"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise EvaluationError("metric box must have four coordinates")
        box = np.asarray([np.float32(v) for v in bbox], dtype=np.float32)
        class_id = value["class_id"]
        score = np.float32(value["score"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise EvaluationError(f"invalid metric object: {error}") from error
    if isinstance(class_id, bool) or not isinstance(class_id, int):
        raise EvaluationError("metric class id must be an integer")
    return {"bbox": box, "class_id": class_id, "score": score}


def _valid_metric_object(obj: dict[str, Any], classes: int) -> bool:
    bbox = obj["bbox"]
    score = obj["score"]
    class_id = obj["class_id"]
    return bool(
        0 <= class_id < classes
        and np.isfinite(score)
        and 0.0 <= float(score) <= 1.0
        and np.isfinite(bbox).all()
        and bbox[2] >= bbox[0]
        and bbox[3] >= bbox[1]
    )


def _metric_point(threshold: Any, tp: int, fp: int, truth: int, images: int) -> dict[str, Any]:
    def ratio(a: int, b: int) -> float:
        return 0.0 if b == 0 else float(a) / float(b)

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, truth)
    threshold_f = np.float32(threshold)
    return {
        "threshold": float(threshold_f),
        "precision": precision,
        "recall": recall,
        "f1": (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0
            else 0.0
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_positives_per_image": ratio(fp, images),
    }


def _metric_order(images: list[dict[str, Any]], class_filter: int | None) -> list[tuple[int, int]]:
    order: list[tuple[int, int]] = []
    for image_index, image in enumerate(images):
        for prediction_index, prediction in enumerate(image["predictions"]):
            if class_filter is None or prediction["class_id"] == class_filter:
                order.append((image_index, prediction_index))

    def key(item: tuple[int, int]) -> tuple[int, bytes, int]:
        image_index, prediction_index = item
        image = images[image_index]
        score = image["predictions"][prediction_index]["score"]
        return (
            -_f32_total_key(score),
            image["id"].encode("utf-8"),
            prediction_index,
        )

    order.sort(key=key)
    return order


def _metric_match_one(
    prediction: dict[str, Any],
    truth: list[dict[str, Any]],
    used: list[bool],
    threshold: np.float32,
    aware: bool,
) -> int | None:
    best: int | None = None
    overlap = threshold
    for index, target in enumerate(truth):
        if used[index] or (aware and prediction["class_id"] != target["class_id"]):
            continue
        value = iou_f32(prediction["bbox"], target["bbox"])
        if value >= threshold and (best is None or value > overlap):
            best = index
            overlap = value
    return best


def _metric_curve(
    images: list[dict[str, Any]], class_filter: int | None, threshold: np.float32
) -> tuple[list[dict[str, Any]], int]:
    truth_count = sum(
        1
        for image in images
        for target in image["truth"]
        if class_filter is None or target["class_id"] == class_filter
    )
    used = [[False] * len(image["truth"]) for image in images]
    tp = 0
    fp = 0
    curve: list[dict[str, Any]] = []
    for image_index, prediction_index in _metric_order(images, class_filter):
        image = images[image_index]
        prediction = image["predictions"][prediction_index]
        matched = _metric_match_one(
            prediction, image["truth"], used[image_index], threshold, True
        )
        if matched is not None:
            used[image_index][matched] = True
            tp += 1
        else:
            fp += 1
        curve.append(_metric_point(prediction["score"], tp, fp, truth_count, len(images)))
    return curve, truth_count


def _metric_ap(curve: list[dict[str, Any]], truth: int) -> float | None:
    if truth == 0:
        return None
    total = 0.0
    for sample in range(0, 101):
        level = float(sample) * 0.01
        best = 0.0
        for point in curve:
            if point["recall"] >= level and point["precision"] > best:
                best = point["precision"]
        total += best
    return total / 101.0


def _metric_at(
    curve: list[dict[str, Any]],
    thresholds: list[np.float32],
    truth: int,
    images: int,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for threshold in thresholds:
        tp = 0
        fp = 0
        for point in reversed(curve):
            if point["threshold"] >= float(threshold):
                tp = point["true_positives"]
                fp = point["false_positives"]
                break
        result.append(_metric_point(threshold, tp, fp, truth, images))
    return result


def detection_metrics_evaluate(
    images: list[dict[str, Any]],
    classes: int,
    thresholds: list[float],
) -> dict[str, Any]:
    """Python equivalent of detection_metrics::evaluate (COCO 101-point grid, f64)."""
    if isinstance(classes, bool) or not isinstance(classes, int) or classes <= 0:
        raise EvaluationError("classes must be a positive integer")
    if not thresholds or any(
        isinstance(t, bool)
        or not isinstance(t, (int, float))
        or not math.isfinite(float(t))
        or not (0.0 <= float(t) <= 1.0)
        for t in thresholds
    ):
        raise EvaluationError("operating thresholds must be finite and in [0,1]")
    thresholds_f = [np.float32(t) for t in thresholds]
    prepared: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for image in images:
        image_id = image.get("id")
        if not isinstance(image_id, str) or image_id in seen_ids:
            raise EvaluationError("duplicate or invalid metric image ID")
        seen_ids.add(image_id)
        truth = []
        for raw_object in image.get("truth", []):
            obj = _object_from_input(raw_object)
            if not _valid_metric_object(obj, classes):
                raise EvaluationError(f"invalid metric truth object in image {image_id}")
            truth.append(obj)
        predictions = []
        for raw_object in image.get("predictions", []):
            obj = _object_from_input(raw_object)
            if not _valid_metric_object(obj, classes):
                raise EvaluationError(f"invalid metric prediction in image {image_id}")
            predictions.append(obj)
        prepared.append({"id": image_id, "truth": truth, "predictions": predictions})

    per_class: list[dict[str, Any]] = []
    for class_id in range(classes):
        curve50, truth_count = _metric_curve(prepared, class_id, np.float32(0.5))
        curve75, _ = _metric_curve(prepared, class_id, np.float32(0.75))
        per_class.append(
            {
                "class_id": class_id,
                "truth": truth_count,
                "ap50": _metric_ap(curve50, truth_count),
                "ap75": _metric_ap(curve75, truth_count),
                "operating_points": _metric_at(curve50, thresholds_f, truth_count, len(prepared)),
                "curve": curve50,
            }
        )

    def mean_optional(values: list[float | None]) -> float | None:
        present = [value for value in values if value is not None]
        if not present:
            return None
        return sum(present) / float(len(present))

    ap50 = mean_optional([entry["ap50"] for entry in per_class])
    ap75 = mean_optional([entry["ap75"] for entry in per_class])
    micro_curve, truth_total = _metric_curve(prepared, None, np.float32(0.5))
    confusion = [[0] * (classes + 1) for _ in range(classes + 1)]
    diagnostics: list[dict[str, Any]] = []
    total_hits = [0, 0, 0, 0]

    def ratio(a: int, b: int) -> float:
        return 0.0 if b == 0 else float(a) / float(b)

    for image in prepared:
        indices = list(range(len(image["predictions"])))
        indices.sort(
            key=lambda index: (
                -_f32_total_key(image["predictions"][index]["score"]),
                index,
            )
        )
        hits = [0, 0, 0, 0]
        for slot, k in enumerate(PROPOSAL_K):
            used = [False] * len(image["truth"])
            for index in indices[:k]:
                matched = _metric_match_one(
                    image["predictions"][index],
                    image["truth"],
                    used,
                    np.float32(0.5),
                    False,
                )
                if matched is not None:
                    used[matched] = True
            hits[slot] = sum(1 for value in used if value)
            total_hits[slot] += hits[slot]
        best_iou = []
        for target in image["truth"]:
            best = np.float32(0.0)
            for prediction in image["predictions"]:
                value = iou_f32(target["bbox"], prediction["bbox"])
                if value > best:
                    best = value
            best_iou.append(float(best))
        tp_scores: list[float] = []
        fp_scores: list[float] = []
        duplicates = 0
        used = [False] * len(image["truth"])
        for index in indices:
            prediction = image["predictions"][index]
            matched = _metric_match_one(
                prediction, image["truth"], used, np.float32(0.5), True
            )
            if matched is not None:
                used[matched] = True
                tp_scores.append(float(prediction["score"]))
            else:
                if any(
                    prediction["class_id"] == target["class_id"]
                    and iou_f32(prediction["bbox"], target["bbox"]) >= np.float32(0.5)
                    for target in image["truth"]
                ):
                    duplicates += 1
                fp_scores.append(float(prediction["score"]))
        used = [False] * len(image["truth"])
        for index in indices:
            prediction = image["predictions"][index]
            if prediction["score"] < thresholds_f[0]:
                continue
            matched = _metric_match_one(
                prediction, image["truth"], used, np.float32(0.5), False
            )
            if matched is not None:
                used[matched] = True
                confusion[image["truth"][matched]["class_id"]][prediction["class_id"]] += 1
            else:
                confusion[classes][prediction["class_id"]] += 1
        for target, was_used in zip(image["truth"], used):
            if not was_used:
                confusion[target["class_id"]][classes] += 1
        diagnostics.append(
            {
                "id": image["id"],
                "predictions": len(image["predictions"]),
                "best_iou": best_iou,
                "duplicate_predictions": duplicates,
                "recall_at_k": [ratio(hit, len(image["truth"])) for hit in hits],
                "true_positive_scores": tp_scores,
                "false_positive_scores": fp_scores,
            }
        )

    return {
        "protocol": DETECTION_METRICS_PROTOCOL,
        "ap50": ap50,
        "ap75": ap75,
        "classes": per_class,
        "operating_points": _metric_at(
            micro_curve, thresholds_f, truth_total, len(prepared)
        ),
        "proposal_recall_at_k": [ratio(hit, truth_total) for hit in total_hits],
        "proposal_k": list(PROPOSAL_K),
        "confusion": confusion,
        "images": diagnostics,
    }


def legacy_mean_image_ap50(
    predictions: list[dict[str, Any]],
    truth_canvas_boxes: list[Any],
    iou_threshold: float = 0.5,
) -> float:
    """Maintained training/detection::evaluate 11-point AP50 for object-only entries."""
    threshold = np.float32(iou_threshold)
    if not np.isfinite(threshold):
        raise EvaluationError("non-finite legacy IoU threshold")
    prepared_predictions = []
    for prediction in predictions:
        box = np.asarray(prediction["canvas_box"], dtype=np.float32)
        score = np.float32(prediction["score"])
        cell = prediction.get("cell", [0, 0])
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or not np.isfinite(score)
            or not (0.0 <= float(score) <= 1.0)
        ):
            raise EvaluationError("invalid legacy prediction")
        prepared_predictions.append(
            {
                "canvas_box": box,
                "score": score,
                "cell": (int(cell[0]), int(cell[1])),
            }
        )
    targets = []
    for raw_box in truth_canvas_boxes:
        box = np.asarray(raw_box, dtype=np.float32)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise EvaluationError("invalid legacy truth box")
        targets.append(box)
    prepared_predictions.sort(
        key=lambda item: (-_f32_total_key(item["score"]), item["cell"])
    )
    matched = [False] * len(targets)
    precisions: list[float] = []
    recalls: list[float] = []
    tp = 0
    fp = 0
    for prediction in prepared_predictions:
        best_index = None
        best_overlap = np.float32(0.0)
        for index, target in enumerate(targets):
            if matched[index]:
                continue
            overlap = iou_f32(prediction["canvas_box"], target)
            if overlap < threshold:
                continue
            if best_index is None or overlap > best_overlap:
                best_index = index
                best_overlap = overlap
        if best_index is None:
            fp += 1
        else:
            matched[best_index] = True
            tp += 1
        precisions.append(0.0 if tp + fp == 0 else float(tp) / float(tp + fp))
        recalls.append(0.0 if not targets else float(tp) / float(len(targets)))
    if not targets:
        return 0.0
    total = 0.0
    for step in range(11):
        level = float(step) / 10.0
        best = 0.0
        for precision, recall in zip(precisions, recalls):
            if recall >= level and precision > best:
                best = precision
        total += best
    return total / 11.0


# ------------------------------------------------------------------------------------------
# Package and dataset validation
# ------------------------------------------------------------------------------------------
def load_package_verifier(package_dir: Path) -> Any:
    verify_path = package_dir / "verify.py"
    if not verify_path.is_file():
        raise EvaluationError(f"package verify.py is missing: {verify_path}")
    spec = importlib.util.spec_from_file_location("_paramend_package_verify", verify_path)
    if spec is None or spec.loader is None:
        raise EvaluationError("cannot create import spec for package verify.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # noqa: BLE001 - fail closed with a readable message
        raise EvaluationError(f"cannot import package verify.py: {error}") from error
    required = (
        "check_hashes",
        "decode_png",
        "to_rgb",
        "letterbox",
        "scale_masks",
        "sha256_file",
        "sha256_bytes",
        "Recorder",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise EvaluationError(f"package verify.py lacks required helpers: {missing}")
    return module


def load_package(package: str | os.PathLike[str], expected_package_digest: str | None = None) -> dict[str, Any]:
    package_dir = Path(package).resolve()
    if not package_dir.is_dir():
        raise EvaluationError(f"package directory does not exist: {package_dir}")
    verify_module = load_package_verifier(package_dir)
    stage = "package"
    try:
        required_files = getattr(verify_module, "REQUIRED_FILES", None)
        if not isinstance(required_files, (list, tuple)) or not required_files:
            required_files = [
                "manifest.json",
                "encoder.onnx",
                "neck_head.onnx",
                "preprocessing.json",
                "postprocessing.json",
                "labels.json",
                "hashes.json",
                "verify.py",
            ]
        missing_files = [
            name for name in required_files if not (package_dir / name).is_file()
        ]
        if missing_files:
            raise EvaluationError(f"package is missing required files: {missing_files}")
        hashes_doc, hashes_sha = load_json_document(package_dir / "hashes.json", "package hashes.json")
        if not isinstance(hashes_doc, dict):
            raise EvaluationError("hashes.json must be an object")
        try:
            failures, checked = verify_module.check_hashes(
                str(package_dir), verify_module.Recorder(quiet=True)
            )
        except Exception as error:  # noqa: BLE001
            raise EvaluationError(f"package hashes.json check failed: {error}") from error
        if failures:
            raise EvaluationError(
                "package integrity check failed: " + "; ".join(str(item) for item in failures[:5])
            )
        if not isinstance(checked, dict):
            raise EvaluationError("package verify.py returned an invalid hashes document")
        package_digest = checked.get("package_digest")
        if not isinstance(package_digest, str) or len(package_digest) != 64:
            raise EvaluationError("package hashes.json lacks a valid package_digest")
        if expected_package_digest is not None:
            if (
                not isinstance(expected_package_digest, str)
                or len(expected_package_digest) != 64
                or expected_package_digest != package_digest
            ):
                raise EvaluationError(
                    "package_digest does not match the expected package digest"
                )
    except EvaluationError:
        raise
    except Exception as error:  # noqa: BLE001
        raise EvaluationError(f"package verification failed: {error}") from error

    stage = "package documents"
    manifest, manifest_sha = load_json_document(package_dir / "manifest.json", "package manifest.json")
    preprocessing, preprocessing_sha = load_json_document(
        package_dir / "preprocessing.json", "preprocessing.json"
    )
    postprocessing, postprocessing_sha = load_json_document(
        package_dir / "postprocessing.json", "postprocessing.json"
    )
    labels, labels_sha = load_json_document(package_dir / "labels.json", "labels.json")
    if not isinstance(manifest, dict) or manifest.get("kind") != "paramend.onnx-export-package":
        raise EvaluationError("manifest.json is not a Paramend ONNX export package manifest")
    if manifest.get("schema_version") != 1:
        raise EvaluationError("unsupported package manifest schema version")
    checkpoint = manifest.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise EvaluationError("manifest.json checkpoint block is missing")
    checkpoint_sha = checkpoint.get("sha256")
    if (
        not isinstance(checkpoint_sha, str)
        or len(checkpoint_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in checkpoint_sha)
    ):
        raise EvaluationError("manifest.json checkpoint sha256 is not 64 lowercase hex digits")
    if not isinstance(preprocessing, dict) or preprocessing.get("kind") != "paramend.preprocessing":
        raise EvaluationError("preprocessing.json is not a Paramend preprocessing document")
    if preprocessing.get("schema_version", 1) != 1:
        raise EvaluationError("unsupported preprocessing.json schema")
    canvas = preprocessing.get("canvas")
    if isinstance(canvas, bool) or not isinstance(canvas, int) or canvas not in ALLOWED_CANVASES:
        raise EvaluationError(f"unsupported package canvas {canvas!r}")
    if not isinstance(postprocessing, dict) or postprocessing.get("kind") != "paramend.postprocessing":
        raise EvaluationError("postprocessing.json is not a Paramend postprocessing document")
    if postprocessing.get("schema_version", 1) != 1:
        raise EvaluationError("unsupported postprocessing.json schema")
    post_input = postprocessing.get("input")
    if not isinstance(post_input, dict) or post_input.get("grid") != canvas // GRID_STRIDE:
        raise EvaluationError("postprocessing.json grid does not match package canvas")
    if post_input.get("shape") is not None and post_input.get("shape") != [
        1,
        canvas // GRID_STRIDE,
        canvas // GRID_STRIDE,
        10,
    ]:
        raise EvaluationError("postprocessing.json input shape does not match package canvas")
    if not isinstance(labels, dict):
        raise EvaluationError("labels.json must be an object")
    object_spec = object_spec_from_labels(labels)

    graph_hashes: dict[str, str] = {}
    architecture = manifest.get("architecture")
    graphs = architecture.get("graphs") if isinstance(architecture, dict) else None
    if not isinstance(graphs, list):
        raise EvaluationError("manifest.json architecture.graphs is missing")
    by_file = {
        entry.get("file"): entry
        for entry in graphs
        if isinstance(entry, dict) and isinstance(entry.get("file"), str)
    }
    for filename in ("encoder.onnx", "neck_head.onnx"):
        record = by_file.get(filename)
        if not isinstance(record, dict):
            raise EvaluationError(f"manifest.json does not declare {filename}")
        actual = verify_module.sha256_file(str(package_dir / filename))
        if record.get("sha256") != actual:
            raise EvaluationError(
                f"manifest.json {filename} sha256 does not match the file on disk"
            )
        graph_hashes[filename] = actual

    return {
        "package_dir": package_dir,
        "verify_module": verify_module,
        "hashes_doc": checked,
        "hashes_sha256": hashes_sha,
        "package_digest": package_digest,
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "preprocessing": preprocessing,
        "preprocessing_sha256": preprocessing_sha,
        "postprocessing": postprocessing,
        "postprocessing_sha256": postprocessing_sha,
        "labels": labels,
        "labels_sha256": labels_sha,
        "canvas": canvas,
        "object_spec": object_spec,
        "graph_hashes": graph_hashes,
        "verify_py_sha256": verify_module.sha256_file(str(package_dir / "verify.py")),
        "expected_package_digest": expected_package_digest,
    }


def _validate_manifest_metadata(manifest: Any) -> list[dict[str, Any]]:
    if not isinstance(manifest, dict):
        raise EvaluationError("dataset manifest must be a JSON object")
    allowed_top = {"dataset_id", "source", "license", "class_names", "records"}
    extra_top = set(manifest) - allowed_top
    if extra_top:
        raise EvaluationError(f"dataset manifest has unknown top-level fields: {sorted(extra_top)}")
    for key in ("dataset_id", "source", "license"):
        value = manifest.get(key)
        if not isinstance(value, str) or not value:
            raise EvaluationError(f"dataset manifest requires non-empty {key}")
    class_names = manifest.get("class_names", [])
    if not isinstance(class_names, list) or any(
        not isinstance(name, str) or not name.strip() for name in class_names
    ):
        raise EvaluationError("dataset manifest class_names must be non-empty strings")
    if len(set(class_names)) != len(class_names):
        raise EvaluationError("dataset manifest class_names contains duplicates")
    records = manifest.get("records")
    if not isinstance(records, list):
        raise EvaluationError("dataset manifest records must be a list")

    allowed_record = {
        "id",
        "image",
        "sha256",
        "width",
        "height",
        "split",
        "group",
        "boxes",
        "class_ids",
        "transcriptions",
    }
    ids: set[str] = set()
    groups: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise EvaluationError(f"dataset record {index} must be an object")
        extra = set(record) - allowed_record
        if extra:
            raise EvaluationError(f"dataset record {index} has unknown fields: {sorted(extra)}")
        record_id = record.get("id")
        group = record.get("group")
        split = record.get("split")
        if (
            not isinstance(record_id, str)
            or not record_id
            or record_id in ids
            or not isinstance(group, str)
            or not group
            or not isinstance(split, str)
            or not split
        ):
            raise EvaluationError(f"dataset record {index}: invalid/duplicate id, group or split")
        ids.add(record_id)
        for key, table in ((group, groups),):
            if key in table and table[key] != split:
                raise EvaluationError(
                    f"record {record_id}: shared group crosses splits"
                )
            table[key] = split
        sha = record.get("sha256")
        if not isinstance(sha, str):
            raise EvaluationError(f"record {record_id}: invalid sha256")
        if sha in hashes and hashes[sha] != split:
            raise EvaluationError(f"record {record_id}: shared image hash crosses splits")
        hashes[sha] = split
        image = record.get("image")
        if (
            not isinstance(image, str)
            or not image
            or os.path.isabs(image)
            or any(part in ("", ".", "..") for part in image.split("/"))
        ):
            raise EvaluationError(f"record {record_id}: invalid relative image path")
        width = record.get("width")
        height = record.get("height")
        if (
            isinstance(width, bool)
            or not isinstance(width, int)
            or width <= 0
            or isinstance(height, bool)
            or not isinstance(height, int)
            or height <= 0
        ):
            raise EvaluationError(f"record {record_id}: invalid image dimensions")
        boxes = record.get("boxes")
        if not isinstance(boxes, list):
            raise EvaluationError(f"record {record_id}: boxes must be a list")
        for box in boxes:
            if not isinstance(box, list) or len(box) != 4:
                raise EvaluationError(f"record {record_id}: box must have four coordinates")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in box
            ):
                raise EvaluationError(f"record {record_id}: non-finite box coordinate")
            b = [np.float32(value) for value in box]
            if not (
                all(np.isfinite(value) for value in b)
                and b[0] >= np.float32(0.0)
                and b[1] >= np.float32(0.0)
                and b[2] > b[0]
                and b[3] > b[1]
                and b[2] <= np.float32(width)
                and b[3] <= np.float32(height)
            ):
                raise EvaluationError(f"record {record_id}: invalid box {box!r}")
        class_ids = record.get("class_ids", [])
        if not isinstance(class_ids, list) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in class_ids
        ):
            raise EvaluationError(f"record {record_id}: invalid class_ids")
        if not (
            (len(class_ids) == 0 and len(class_names) == 0)
            or (
                len(class_ids) == len(boxes)
                and all(value < len(class_names) for value in class_ids)
            )
        ):
            raise EvaluationError(f"record {record_id}: class_ids do not align with boxes")
        transcriptions = record.get("transcriptions", [])
        if not isinstance(transcriptions, list) or any(
            not isinstance(value, str) for value in transcriptions
        ):
            raise EvaluationError(f"record {record_id}: invalid transcriptions")
        if transcriptions and len(transcriptions) != len(boxes):
            raise EvaluationError(f"record {record_id}: transcription count differs from boxes")
    return records


def load_dataset_split(
    package_info: dict[str, Any],
    dataset_root: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str],
    expected_manifest_sha256: str,
    split: str,
) -> dict[str, Any]:
    if split not in ("train", "validation"):
        raise EvaluationError(
            f"unsupported split {split!r}: only train and validation are admitted; sealed test is never opened"
        )
    if (
        not isinstance(expected_manifest_sha256, str)
        or len(expected_manifest_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in expected_manifest_sha256)
    ):
        raise EvaluationError("expected manifest sha256 must be 64 lowercase hex digits")
    manifest, actual_manifest_sha = load_json_document(manifest_path, "dataset manifest")
    if actual_manifest_sha != expected_manifest_sha256:
        raise EvaluationError(
            f"dataset manifest sha256 mismatch: expected {expected_manifest_sha256}, got {actual_manifest_sha}"
        )
    records = _validate_manifest_metadata(manifest)
    selected = [record for record in records if record["split"] == split]
    if not selected:
        raise EvaluationError(f"declared evaluation split {split!r} has no records")
    root = Path(dataset_root)
    if not root.is_dir():
        raise EvaluationError(f"dataset root is not a directory: {root}")
    root_real = os.path.realpath(root)
    verify_module = package_info["verify_module"]
    prepared: list[dict[str, Any]] = []
    for record in selected:
        relative_parts = record["image"].split("/")
        candidate = os.path.join(root, *relative_parts)
        real = os.path.realpath(candidate)
        if not (real == root_real or real.startswith(root_real + os.sep)):
            raise EvaluationError(f"record {record['id']}: image path escapes dataset root")
        if not os.path.isfile(real):
            raise EvaluationError(f"record {record['id']}: missing image {record['image']}")
        try:
            png_bytes = Path(real).read_bytes()
        except OSError as error:
            raise EvaluationError(f"record {record['id']}: cannot read image: {error}") from error
        actual_sha = sha256_bytes(png_bytes)
        if actual_sha != record["sha256"]:
            raise EvaluationError(
                f"record {record['id']}: image SHA-256 mismatch (expected {record['sha256']}, got {actual_sha})"
            )
        try:
            width, height, raw_samples, mode = verify_module.decode_png(png_bytes)
            if width != record["width"] or height != record["height"]:
                raise EvaluationError(
                    f"record {record['id']}: image dimensions {width}x{height} do not match manifest "
                    f"{record['width']}x{record['height']}"
                )
            rgb = verify_module.to_rgb(mode, raw_samples, width, height)
        except EvaluationError:
            raise
        except Exception as error:  # noqa: BLE001
            raise EvaluationError(f"record {record['id']}: invalid PNG: {error}") from error
        if not isinstance(rgb, np.ndarray) or rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
            raise EvaluationError(f"record {record['id']}: decoded RGB layout is invalid")
        prepared.append(
            {
                "record": record,
                "image_sha256": actual_sha,
                "width": width,
                "height": height,
                "rgb": rgb,
            }
        )
    split_counts: dict[str, int] = {}
    for record in records:
        split_counts[record["split"]] = split_counts.get(record["split"], 0) + 1
    return {
        "manifest": manifest,
        "manifest_sha256": actual_manifest_sha,
        "expected_manifest_sha256": expected_manifest_sha256,
        "dataset_root": os.path.abspath(root),
        "manifest_path": os.path.abspath(manifest_path),
        "split": split,
        "images": prepared,
        "metadata_split_counts": split_counts,
    }


# ------------------------------------------------------------------------------------------
# Fixed ONNX Runtime CPU execution
# ------------------------------------------------------------------------------------------
def open_fixed_sessions(package_info: dict[str, Any]) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    package_dir = package_info["package_dir"]
    sessions: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    for key, filename in (("encoder", "encoder.onnx"), ("neck_head", "neck_head.onnx")):
        path = package_dir / filename
        try:
            model = onnx.load(str(path))
            onnx.checker.check_model(model, full_check=True)
        except Exception as error:  # noqa: BLE001
            raise EvaluationError(f"{filename} failed ONNX checker: {error}") from error
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        if hasattr(options, "use_deterministic_compute"):
            options.use_deterministic_compute = True
        try:
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:  # noqa: BLE001
            raise EvaluationError(f"{filename} failed to load in ONNX Runtime: {error}") from error
        sessions[key] = session
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        metadata[key] = {
            "inputs": [{"name": item.name, "type": item.type, "shape": list(item.shape)} for item in inputs],
            "outputs": [{"name": item.name, "type": item.type, "shape": list(item.shape)} for item in outputs],
            "providers": list(session.get_providers()),
        }
        for item in inputs + outputs:
            if item.type != "tensor(float)":
                raise EvaluationError(f"{filename} tensor {item.name} has type {item.type}, expected float32")

    expected_encoder_inputs = {"image", "mask_2", "mask_4", "mask_8", "mask_16", "mask_32"}
    expected_encoder_outputs = {"E", "S16", "S8"}
    expected_neck_inputs = {"e", "s16", "s8", "mask16", "mask8"}
    expected_neck_outputs = {"dense", "raw"}
    encoder_input_names = {item["name"] for item in metadata["encoder"]["inputs"]}
    encoder_output_names = {item["name"] for item in metadata["encoder"]["outputs"]}
    neck_input_names = {item["name"] for item in metadata["neck_head"]["inputs"]}
    neck_output_names = {item["name"] for item in metadata["neck_head"]["outputs"]}
    if encoder_input_names != expected_encoder_inputs:
        raise EvaluationError(
            f"encoder inputs {sorted(encoder_input_names)} do not match {sorted(expected_encoder_inputs)}"
        )
    if encoder_output_names != expected_encoder_outputs:
        raise EvaluationError(
            f"encoder outputs {sorted(encoder_output_names)} do not match {sorted(expected_encoder_outputs)}"
        )
    if neck_input_names != expected_neck_inputs:
        raise EvaluationError(
            f"neck_head inputs {sorted(neck_input_names)} do not match {sorted(expected_neck_inputs)}"
        )
    if neck_output_names != expected_neck_outputs:
        raise EvaluationError(
            f"neck_head outputs {sorted(neck_output_names)} do not match {sorted(expected_neck_outputs)}"
        )

    tooling = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "providers_requested": ["CPUExecutionProvider"],
        "execution_provider": "CPUExecutionProvider",
        "session_options": {
            "graph_optimization_level": "ORT_DISABLE_ALL",
            "intra_op_num_threads": 1,
            "inter_op_num_threads": 1,
            "execution_mode": "ORT_SEQUENTIAL",
            "log_severity_level": 3,
            "use_deterministic_compute": True,
        },
        "graphs": metadata,
    }
    return {"sessions": sessions, "tooling": tooling}


def run_onnx_image(
    package_info: dict[str, Any],
    sessions: dict[str, Any],
    canvas: int,
    rgb: np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any]:
    verify_module = package_info["verify_module"]
    try:
        pixels, resized_width, resized_height, ratio = verify_module.letterbox(
            rgb, width, height, canvas
        )
    except Exception as error:  # noqa: BLE001
        raise EvaluationError(f"preprocessing failed for {width}x{height}: {error}") from error
    frame = FrameGeometry.build(width, height, canvas)
    if (
        resized_width != frame.extent_width
        or resized_height != frame.extent_height
        or abs(ratio - frame.ratio) > 1e-12
    ):
        raise EvaluationError("verify.py letterbox geometry differs from maintained Frame geometry")
    if not isinstance(pixels, np.ndarray) or pixels.shape != (1, 3, canvas, canvas):
        raise EvaluationError("letterbox produced an invalid tensor shape")
    if not np.isfinite(pixels).all():
        raise EvaluationError("non-finite preprocessed image tensor")
    masks = verify_module.scale_masks(canvas, resized_height, resized_width)
    expected_mask_names = {"mask_2", "mask_4", "mask_8", "mask_16", "mask_32"}
    if set(masks) != expected_mask_names:
        raise EvaluationError(f"unexpected mask set from verify.py: {sorted(masks)}")
    for name, mask in masks.items():
        if not isinstance(mask, np.ndarray) or mask.dtype != np.float32:
            raise EvaluationError(f"{name} mask is not float32")
        if not np.isfinite(mask).all():
            raise EvaluationError(f"non-finite {name} mask")

    encoder_feeds = {"image": pixels}
    encoder_feeds.update(masks)
    try:
        encoder_values = sessions["encoder"].run(None, encoder_feeds)
    except Exception as error:  # noqa: BLE001
        raise EvaluationError(f"encoder execution failed: {error}") from error
    encoder_names = [item.name for item in sessions["encoder"].get_outputs()]
    encoder_outputs = dict(zip(encoder_names, encoder_values))
    side = canvas // 32
    expected_shapes = {
        "E": (1, side * side, 512),
        "S16": (1, 256, 2 * side, 2 * side),
        "S8": (1, 128, 4 * side, 4 * side),
    }
    for name in ("E", "S16", "S8"):
        value = np.asarray(encoder_outputs[name], dtype=np.float32)
        if tuple(value.shape) != expected_shapes[name]:
            raise EvaluationError(
                f"encoder output {name} shape {value.shape} != {expected_shapes[name]}"
            )
        if not np.isfinite(value).all():
            raise EvaluationError(f"non-finite encoder output {name}")
        encoder_outputs[name] = value

    neck_feeds = {
        "e": encoder_outputs["E"],
        "s16": encoder_outputs["S16"],
        "s8": encoder_outputs["S8"],
        "mask16": masks["mask_16"],
        "mask8": masks["mask_8"],
    }
    try:
        neck_values = sessions["neck_head"].run(None, neck_feeds)
    except Exception as error:  # noqa: BLE001
        raise EvaluationError(f"neck/head execution failed: {error}") from error
    neck_names = [item.name for item in sessions["neck_head"].get_outputs()]
    neck_outputs = dict(zip(neck_names, neck_values))
    grid = canvas // GRID_STRIDE
    dense = np.asarray(neck_outputs["dense"], dtype=np.float32)
    raw = np.asarray(neck_outputs["raw"], dtype=np.float32)
    if tuple(dense.shape) != (1, 128, grid, grid):
        raise EvaluationError(f"neck dense shape {dense.shape} != {(1, 128, grid, grid)}")
    if tuple(raw.shape) != (1, grid, grid, 10):
        raise EvaluationError(f"raw head shape {raw.shape} != {(1, grid, grid, 10)}")
    if not np.isfinite(dense).all():
        raise EvaluationError("non-finite dense neck output")
    if not np.isfinite(raw).all():
        raise EvaluationError("non-finite raw head output")
    raw_contiguous = np.ascontiguousarray(raw, dtype="<f4")
    raw_sha256 = hashlib.sha256(raw_contiguous.tobytes()).hexdigest()
    return {
        "frame": frame,
        "raw": raw,
        "raw_shape": [int(dim) for dim in raw.shape],
        "raw_sha256": raw_sha256,
        "feature_shapes": {
            "e": [int(dim) for dim in encoder_outputs["E"].shape],
            "s16": [int(dim) for dim in encoder_outputs["S16"].shape],
            "s8": [int(dim) for dim in encoder_outputs["S8"].shape],
        },
    }


# ------------------------------------------------------------------------------------------
# End-to-end evaluation
# ------------------------------------------------------------------------------------------
def evaluate_package(
    package: str | os.PathLike[str],
    dataset_root: str | os.PathLike[str],
    manifest: str | os.PathLike[str],
    manifest_sha256: str,
    split: str,
    *,
    policy: dict[str, Any] | None = None,
    expected_package_digest: str | None = None,
) -> dict[str, Any]:
    started = time.time()
    active_policy = validate_policy(policy)
    package_info = load_package(package, expected_package_digest=expected_package_digest)
    if package_info["canvas"] != active_policy["canvas"]:
        raise EvaluationError(
            f"package canvas {package_info['canvas']} does not match policy canvas {active_policy['canvas']}"
        )
    dataset = load_dataset_split(
        package_info, dataset_root, manifest, manifest_sha256, split
    )
    runtime = open_fixed_sessions(package_info)
    sessions = runtime["sessions"]
    tooling = runtime["tooling"]
    verify_module = package_info["verify_module"]
    object_spec = package_info["object_spec"]
    canvas = active_policy["canvas"]
    confidence = np.float32(active_policy["confidence"])
    nms_iou = np.float32(active_policy["nms_iou"])
    max_predictions = active_policy["max_predictions"]
    thresholds = [np.float32(value) for value in OPERATING_THRESHOLDS]

    image_records: list[dict[str, Any]] = []
    metric_images: list[dict[str, Any]] = []
    ap_sum = 0.0
    parent_outputs: list[dict[str, Any]] = []
    for parent_index, prepared in enumerate(dataset["images"]):
        record = prepared["record"]
        forward = run_onnx_image(
            package_info,
            sessions,
            canvas,
            prepared["rgb"],
            prepared["width"],
            prepared["height"],
        )
        frame: FrameGeometry = forward["frame"]
        decoded = decode_valid_object(
            forward["raw"],
            frame.valid_extent(),
            float(confidence),
            float(nms_iou),
            object_spec,
        )
        filtered = filter_decoded_candidates(decoded, frame, max_predictions)
        boxes, canvas_predictions = public_outputs(filtered)
        historical_predictions = [
            item
            for item in filtered
            if item["score"] >= np.float32(HISTORICAL_CONFIDENCE)
        ]
        truth_canvas_boxes = [
            frame.forward_box([float(v) for v in box]) for box in record["boxes"]
        ]
        mean_image_ap = legacy_mean_image_ap50(
            [
                {
                    "canvas_box": item["canvas_box"],
                    "score": item["score"],
                    "cell": item["cell"],
                }
                for item in historical_predictions
            ],
            truth_canvas_boxes,
            iou_threshold=0.5,
        )
        ap_sum += mean_image_ap
        metric_image = {
            "id": record["id"],
            "truth": [
                {
                    "bbox": [float(np.float32(v)) for v in box],
                    "class_id": 0,
                    "score": 1.0,
                }
                for box in record["boxes"]
            ],
            "predictions": boxes,
        }
        parent_metrics = detection_metrics_evaluate(
            [metric_image], 1, [float(value) for value in thresholds]
        )
        metric_images.append(metric_image)
        image_records.append(
            {
                "parent_index": parent_index,
                "id": record["id"],
                "group": record["group"],
                "image": record["image"],
                "image_sha256": prepared["image_sha256"],
                "width": prepared["width"],
                "height": prepared["height"],
                "size": [prepared["width"], prepared["height"]],
                "extent": [frame.extent_width, frame.extent_height],
                "boxes": boxes,
                "canvas_predictions": canvas_predictions,
                "raw_shape": forward["raw_shape"],
                "raw_sha256": forward["raw_sha256"],
                "feature_shapes": forward["feature_shapes"],
                "mean_image_ap50": mean_image_ap,
                "proposal_metrics": parent_metrics,
            }
        )
        parent_outputs.append(
            {
                "id": record["id"],
                "group": record["group"],
                "mean_image_ap50": mean_image_ap,
                "proposal_ap50": parent_metrics["ap50"],
                "parent_index": parent_index,
            }
        )

    metrics = detection_metrics_evaluate(
        metric_images, 1, [float(value) for value in thresholds]
    )
    mean_image_ap50 = ap_sum / float(len(image_records))
    manifest_data = package_info["manifest"]
    summary = {
        "schema_version": 1,
        "kind": "paramend.onnx-full-split-evaluation",
        "scope": (
            "Declared train/validation split only (sealed test never opened); package verify.py "
            "preprocessing; independent ONNX Runtime CPU FP32 execution with fixed single-thread "
            "options; aligned valid-object decode, padding/degenerate filters and original-pixel "
            "restoration; maintained detection_metrics and historical per-image 11-point AP50. "
            "No sealed-test, official-runtime or whole-model ONNX claim."
        ),
        "policy": {
            "canvas": canvas,
            "task": active_policy["task"],
            "decoder": active_policy["decoder"],
            "confidence": float(confidence),
            "nms_iou": float(nms_iou),
            "max_predictions": max_predictions,
            "retain_arrays": False,
            "grid_stride": GRID_STRIDE,
            "grid": canvas // GRID_STRIDE,
            "candidate_cap": OBJECT_CANDIDATE_LIMIT,
            "valid_extent_rule": "ceil(letterboxed extent / 8), cells outside valid extent masked",
            "historical_mean_image_ap50_confidence": HISTORICAL_CONFIDENCE,
            "operating_thresholds": [float(value) for value in thresholds],
            "historical_mean_image_protocol": (
                "mean per-image 11-point AP50 on unclipped canvas fractions at confidence>=.05; "
                "matching maintained training"
            ),
        },
        "runtime": {
            **tooling,
            "evaluate_py_sha256": sha256_file(__file__),
            "package_verify_py_sha256": package_info["verify_py_sha256"],
        },
        "package": {
            "path": str(package_info["package_dir"]),
            "package_name": manifest_data.get("package_name"),
            "package_digest": package_info["package_digest"],
            "expected_package_digest": expected_package_digest,
            "hashes_json_sha256": package_info["hashes_sha256"],
            "manifest_sha256": package_info["manifest_sha256"],
            "verify_py_sha256": package_info["verify_py_sha256"],
            "encoder_onnx_sha256": package_info["graph_hashes"]["encoder.onnx"],
            "neck_head_onnx_sha256": package_info["graph_hashes"]["neck_head.onnx"],
            "preprocessing_sha256": package_info["preprocessing_sha256"],
            "postprocessing_sha256": package_info["postprocessing_sha256"],
            "labels_sha256": package_info["labels_sha256"],
            "source_checkpoint": {
                "path": manifest_data["checkpoint"].get("path"),
                "sha256": manifest_data["checkpoint"].get("sha256"),
                "bytes": manifest_data["checkpoint"].get("bytes"),
                "tensors_total": manifest_data["checkpoint"].get("tensors_total"),
                "encoder_tensors": manifest_data["checkpoint"].get("encoder_tensors"),
                "neck_tensors": manifest_data["checkpoint"].get("neck_tensors"),
                "provenance": manifest_data["checkpoint"].get("provenance"),
            },
            "composition": manifest_data.get("composition"),
            "export_revision": manifest_data.get("revision"),
        },
        "dataset": {
            "dataset_root": dataset["dataset_root"],
            "manifest": dataset["manifest_path"],
            "manifest_sha256": dataset["manifest_sha256"],
            "expected_manifest_sha256": dataset["expected_manifest_sha256"],
            "dataset_id": dataset["manifest"]["dataset_id"],
            "source": dataset["manifest"]["source"],
            "license": dataset["manifest"]["license"],
            "split": split,
            "opened_split": split,
            "metadata_split_counts": dataset["metadata_split_counts"],
            "images": len(image_records),
        },
        "image_count": len(image_records),
        "images": image_records,
        "per_parent": parent_outputs,
        "mean_image_ap50": mean_image_ap50,
        "historical_mean_image_protocol": (
            "mean per-image 11-point AP50 on unclipped canvas fractions at confidence>=.05; "
            "matching maintained training"
        ),
        "proposal_metrics": metrics,
        "seconds": time.time() - started,
        "limits": [
            "Sealed test split was never opened; all results are declared train/validation results only.",
            "ONNX Runtime CPU FP32 arithmetic is numerically close to, not bit-identical with, the native Burn/NdArray forward pass.",
            "This is a two-graph package (encoder.onnx + neck_head.onnx) with documented glue, not a single merged ONNX model.",
            "No OCR/text or segmentation capability is evaluated; the aligned policy is valid-object localization only.",
            "Metrics and boxes describe this fixed dataset/checkpoint/policy; they are not a quality gain claim or an official-runtime claim.",
        ],
    }
    return summary


def write_summary_exclusive(output: str | os.PathLike[str], summary: dict[str, Any]) -> None:
    output_path = Path(output)
    if output_path.exists():
        raise EvaluationError(f"refusing to overwrite existing output: {output_path}")
    parent = output_path.resolve().parent
    if not parent.is_dir():
        raise EvaluationError(f"output parent directory does not exist: {parent}")
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    try:
        with open(output_path, "x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError as error:
        raise EvaluationError(f"refusing to overwrite existing output: {output_path}") from error
    except OSError as error:
        raise EvaluationError(f"cannot write output {output_path}: {error}") from error


def _ensure_output_not_in_package(output: str | os.PathLike[str], package: str | os.PathLike[str]) -> None:
    output_parent = os.path.realpath(os.path.dirname(os.path.abspath(output)))
    package_real = os.path.realpath(package)
    try:
        common = os.path.commonpath([output_parent, package_real])
    except ValueError:
        return
    if common == package_real:
        raise EvaluationError("output must not be written inside the verified package directory")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Full-split ONNX evaluation aligned to Paramend valid-object deployment policy. "
            "Sealed test split is rejected; validated train/validation only."
        )
    )
    parser.add_argument("package", help="verified deployment package directory (with verify.py)")
    parser.add_argument("--dataset-root", required=True, help="root containing manifest image paths")
    parser.add_argument("--manifest", required=True, help="existing dataset manifest JSON")
    parser.add_argument("--manifest-sha256", required=True, help="required manifest SHA-256")
    parser.add_argument("--split", required=True, help="train or validation (test is refused)")
    parser.add_argument("--output", required=True, help="new summary JSON path (created exclusively)")
    parser.add_argument("--canvas", type=int, default=64, help="deployment canvas (protocol: 64)")
    parser.add_argument("--confidence", type=float, default=0.0, help="minimum proposal score (protocol: 0.0)")
    parser.add_argument("--nms-iou", type=float, default=0.5, help="NMS IoU threshold (protocol: 0.5)")
    parser.add_argument("--max-predictions", type=int, default=None, help="optional post-NMS cap")
    parser.add_argument(
        "--expected-package-digest",
        default=None,
        help="optional required hashes.json package_digest for identity pinning",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress success line")
    arguments = parser.parse_args(argv)
    policy = dict(DEFAULT_POLICY)
    policy["canvas"] = arguments.canvas
    policy["confidence"] = arguments.confidence
    policy["nms_iou"] = arguments.nms_iou
    policy["max_predictions"] = arguments.max_predictions
    try:
        _ensure_output_not_in_package(arguments.output, arguments.package)
        if os.path.exists(arguments.output):
            raise EvaluationError(f"refusing to overwrite existing output: {arguments.output}")
        summary = evaluate_package(
            arguments.package,
            arguments.dataset_root,
            arguments.manifest,
            arguments.manifest_sha256,
            arguments.split,
            policy=policy,
            expected_package_digest=arguments.expected_package_digest,
        )
        write_summary_exclusive(arguments.output, summary)
    except EvaluationError as error:
        print(f"evaluate.py: {error}", file=sys.stderr)
        return EXIT_EVALUATION_ERROR
    if not arguments.quiet:
        print(
            f"evaluated {summary['image_count']} {summary['dataset']['split']} images: "
            f"proposal AP50={summary['proposal_metrics']['ap50']} "
            f"mean_image_ap50={summary['mean_image_ap50']:.9f} -> {arguments.output}"
        )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
