#!/usr/bin/env python3
"""Asset-free unit and negative-control tests for tools/onnx-export/evaluate.py.

Provenance: original Paramend test code exercising `evaluate.py`; see
THIRD_PARTY_NOTICES.md and docs/reference/PROVENANCE.md for the Oasis-derived
geometry/decoding notice carried by that evaluator.

No model checkpoint, dataset image, ONNX graph or network resource is read. Synthetic arrays,
tiny generated PNG bytes and tiny temporary package/manifest fixtures exercise decode, filters,
geometry, metrics, tie ordering and fail-closed hash/identity checks.

Run: python3 tools/onnx-export/test_evaluate.py
Exit: 0 when every check passes, non-zero otherwise.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib
import importlib.util
import json
import shutil
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_evaluate():
    path = ROOT / "evaluate.py"
    spec = importlib.util.spec_from_file_location("paramend_evaluate_under_test", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evaluate = load_evaluate()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def png_rgb(width: int, height: int, pixel: tuple[int, int, int] = (12, 34, 56)) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + bytes(pixel) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def write_package_hashes(package: Path) -> dict:
    entries = []
    for path in sorted(package.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(package).as_posix()
        if relative == "hashes.json":
            continue
        data = path.read_bytes()
        entries.append({"file": relative, "bytes": len(data), "sha256": sha(data)})
    entries.sort(key=lambda item: item["file"])
    concatenated = "".join(
        f"{entry['sha256']}  {entry['file']}\n" for entry in entries
    ).encode()
    document = {
        "schema_version": 1,
        "kind": "paramend.package-hashes",
        "algorithm": "sha256",
        "files": entries,
        "package_digest": sha(concatenated),
    }
    (package / "hashes.json").write_text(json.dumps(document, indent=2) + "\n")
    return document


def build_package(directory: Path, *, manifest_override=None) -> Path:
    package = directory / "package"
    package.mkdir(parents=True)
    shutil.copyfile(ROOT / "verify.py", package / "verify.py")
    encoder = b"synthetic-encoder-bytes"
    neck = b"synthetic-neck-head-bytes"
    (package / "encoder.onnx").write_bytes(encoder)
    (package / "neck_head.onnx").write_bytes(neck)
    (package / "README.md").write_text("# synthetic fixture\n")
    (package / "native_reference.json").write_text("{}\n")
    manifest = {
        "schema_version": 1,
        "kind": "paramend.onnx-export-package",
        "package_name": "synthetic-evaluate-fixture",
        "revision": {"git_head": "synthetic"},
        "checkpoint": {
            "path": "synthetic-base",
            "sha256": "a" * 64,
            "bytes": 1,
            "tensors_total": 1,
            "encoder_tensors": 1,
            "neck_tensors": 0,
            "provenance": {"label": "synthetic"},
        },
        "architecture": {
            "is_full_model": False,
            "graphs": [
                {"file": "encoder.onnx", "sha256": sha(encoder)},
                {"file": "neck_head.onnx", "sha256": sha(neck)},
            ],
        },
        "composition": None,
    }
    if manifest_override is not None:
        manifest = manifest_override(manifest)
    (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (package / "preprocessing.json").write_text(
        json.dumps({"schema_version": 1, "kind": "paramend.preprocessing", "canvas": 64})
        + "\n"
    )
    (package / "postprocessing.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "paramend.postprocessing",
                "input": {"grid": 8, "shape": [1, 8, 8, 10]},
            }
        )
        + "\n"
    )
    labels = {
        "schema_version": 1,
        "kind": "paramend.detection-labels",
        "raw_channels": 10,
        "classes": [
            {
                "class_id": 0,
                "name": "object",
                "centre_channel": 0,
                "width_channel": 2,
                "height_channel": 3,
                "offset_x_channel": 6,
                "offset_y_channel": 7,
                "candidate_cap": 64,
            }
        ],
    }
    (package / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    write_package_hashes(package)
    return package


def build_dataset(
    directory: Path,
    *,
    width: int = 3,
    height: int = 2,
    manifest_width: int | None = None,
    manifest_height: int | None = None,
    image_bytes: bytes | None = None,
) -> tuple[Path, Path, str]:
    root = directory / "dataset"
    (root / "images").mkdir(parents=True)
    png = image_bytes if image_bytes is not None else png_rgb(width, height)
    (root / "images" / "tiny.png").write_bytes(png)
    manifest = {
        "dataset_id": "synthetic-evaluate-dataset",
        "source": "synthetic-fixture",
        "license": "synthetic-fixture-only",
        "records": [
            {
                "id": "val_0",
                "image": "images/tiny.png",
                "sha256": sha(png),
                "width": manifest_width if manifest_width is not None else width,
                "height": manifest_height if manifest_height is not None else height,
                "split": "validation",
                "group": "val_0",
                "boxes": [[0, 0, width, height]],
            },
            {
                # Metadata-only record: the file deliberately does not exist and is never opened.
                "id": "sealed_0",
                "image": "images/forbidden.png",
                "sha256": "f" * 64,
                "width": 1,
                "height": 1,
                "split": "test",
                "group": "sealed_0",
                "boxes": [[0, 0, 1, 1]],
            },
        ],
    }
    manifest_path = root / "manifest.json"
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    manifest_path.write_bytes(data)
    return root, manifest_path, sha(data)


def obj(score: float, bbox: list[float], class_id: int = 0) -> dict:
    return {"bbox": bbox, "class_id": class_id, "score": score}


class GeometryTests(unittest.TestCase):
    def test_bankers_rounding_and_extent(self):
        frame = evaluate.FrameGeometry.build(128, 5, 64)
        self.assertEqual(frame.extent_width, 64)
        self.assertEqual(frame.extent_height, 2, "2.5 must round half-to-even down to 2")
        frame = evaluate.FrameGeometry.build(128, 3, 64)
        self.assertEqual(frame.extent_height, 2, "1.5 must round half-to-even up to 2")
        self.assertAlmostEqual(frame.ratio, 0.5, places=15)

    def test_forward_restore_clamp_and_padding(self):
        frame = evaluate.FrameGeometry.build(100, 50, 64)
        self.assertEqual((frame.extent_width, frame.extent_height), (64, 32))
        forward = frame.forward_box([0.0, 0.0, 100.0, 50.0])
        self.assertEqual(forward.dtype, np.float32)
        self.assertEqual(list(forward), [0.0, 0.0, 1.0, 0.5])
        restored = frame.restore_box(forward)
        self.assertEqual(list(restored), [0.0, 0.0, 100.0, 50.0])
        # A box that extends beyond the source height is clamped to the source frame.
        clamped = frame.restore_box([0.5, 0.25, 1.0, 1.0])
        self.assertEqual(list(clamped), [50.0, 25.0, 100.0, 50.0])
        self.assertFalse(frame.in_padding([0.5, 0.25, 0.75, 0.75]))
        self.assertTrue(frame.in_padding([0.75, 0.6, 0.9, 0.9]), "starts in bottom padding")
        self.assertFalse(
            frame.in_padding([0.2, 0.2, 0.2, 0.4]),
            "zero width is filtered only after restore, not by in_padding",
        )

    def test_valid_extent_uses_ceil(self):
        frame = evaluate.FrameGeometry.build(100, 50, 64)  # extent 64x32
        self.assertEqual(frame.valid_extent(), (4, 8))
        frame = evaluate.FrameGeometry.build(100, 41, 64)  # ratio .64, extent height round(26.24)=26
        self.assertEqual(frame.extent_height, 26)
        self.assertEqual(frame.valid_extent(), (4, 8), "26 / 8 -> ceil 4")


class DecodeAndFilterTests(unittest.TestCase):
    SPEC = {**evaluate.OBJECT_CHANNELS, "candidate_cap": 64}

    def raw(self) -> np.ndarray:
        raw = np.zeros((1, 8, 8, 10), dtype=np.float32)
        raw[0, :, :, 0] = np.float32(-20.0)
        return raw

    def set_box(self, raw: np.ndarray, row: int, column: int, width: float, height: float,
                dx: float = 0.5, dy: float = 0.5) -> None:
        raw[0, row, column, 2] = np.float32(width)
        raw[0, row, column, 3] = np.float32(height)
        raw[0, row, column, 6] = np.float32(dx)
        raw[0, row, column, 7] = np.float32(dy)

    def test_score_descending_then_flat_cell_ascending(self):
        raw = self.raw()
        for row, column, score in ((1, 3, 6.0), (3, 1, 6.0), (5, 5, 3.0)):
            raw[0, row, column, 0] = np.float32(score)
            self.set_box(raw, row, column, 1.0, 1.0, 0.5, 0.5)
        decoded = evaluate.decode_valid_object(raw, (8, 8), 0.9, 0.5, self.SPEC)
        self.assertEqual([item["cell"] for item in decoded], [[1, 3], [3, 1], [5, 5]])
        self.assertEqual(decoded[0]["score"], decoded[1]["score"])
        self.assertGreater(decoded[0]["score"], decoded[2]["score"])
        self.assertEqual(decoded[0]["kind"], "Object")

    def test_valid_extent_masks_cells_before_peaks(self):
        raw = self.raw()
        raw[0, 1, 7, 0] = np.float32(6.0)
        raw[0, 5, 1, 0] = np.float32(7.0)
        self.set_box(raw, 1, 7, 1.0, 1.0)
        self.set_box(raw, 5, 1, 1.0, 1.0)
        decoded = evaluate.decode_valid_object(raw, (2, 8), 0.9, 0.5, self.SPEC)
        self.assertEqual([item["cell"] for item in decoded], [[1, 7]])

    def test_nms_strict_greater_than_and_cap(self):
        # Equal-IoU 0.5 case: box A grid-unit [0,0,2,1], box B [0,0,1,1].
        raw = self.raw()
        raw[0, 0, 0, 0] = np.float32(5.0)
        raw[0, 0, 1, 0] = np.float32(5.0)
        self.set_box(raw, 0, 0, 1.0, 1.0, 0.5, 0.5)
        self.set_box(raw, 0, 1, 2.0, 1.0, 0.0, 0.5)
        decoded = evaluate.decode_valid_object(raw, (8, 8), 0.9, 0.5, self.SPEC)
        self.assertEqual(len(decoded), 2, "IoU == nms_iou is kept, only IoU > nms_iou drops")
        self.assertAlmostEqual(
            float(evaluate.iou_f32(decoded[0]["canvas_box"], decoded[1]["canvas_box"])),
            0.5,
            places=7,
        )
        # Identical boxes: second is suppressed strictly above 0.5.
        raw = self.raw()
        raw[0, 0, 0, 0] = np.float32(6.0)
        raw[0, 0, 1, 0] = np.float32(6.0)
        self.set_box(raw, 0, 0, 1.0, 1.0, 0.5, 0.5)
        self.set_box(raw, 0, 1, 1.0, 1.0, -0.5, 0.5)
        decoded = evaluate.decode_valid_object(raw, (8, 8), 0.9, 0.5, self.SPEC)
        self.assertEqual([item["cell"] for item in decoded], [[0, 0]])
        # Candidate cap truncates in the already deterministic score order.
        raw = self.raw()
        spec = {**self.SPEC, "candidate_cap": 2}
        for cell, score in (((0, 0), 7.0), ((2, 2), 6.0), ((4, 4), 5.0)):
            raw[0, cell[0], cell[1], 0] = np.float32(score)
            self.set_box(raw, cell[0], cell[1], 1.0, 1.0)
        decoded = evaluate.decode_valid_object(raw, (8, 8), 0.9, 0.5, spec)
        self.assertEqual([item["cell"] for item in decoded], [[0, 0], [2, 2]])

    def test_nonfinite_and_invalid_decode_inputs_refused(self):
        raw = self.raw()
        raw[0, 0, 0, 0] = np.nan
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.decode_valid_object(raw, (8, 8), 0.9, 0.5, self.SPEC)
        raw = self.raw()
        raw[0, 0, 0, 0] = np.inf
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.decode_valid_object(raw, (8, 8), 0.9, 0.5, self.SPEC)
        raw = self.raw()
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.decode_valid_object(raw, (9, 8), 0.9, 0.5, self.SPEC)
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.decode_valid_object(raw[:, :, :, :9], (8, 8), 0.9, 0.5, self.SPEC)
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.decode_valid_object(raw, (8, 8), 1.5, 0.5, self.SPEC)

    def test_filter_drops_padding_and_degenerate_and_restores_original_pixels(self):
        frame = evaluate.FrameGeometry.build(100, 50, 64)
        candidates = [
            {
                "canvas_box": np.array([0.5, 0.25, 0.75, 0.75], dtype=np.float32),
                "score": np.float32(0.8),
                "cell": [1, 2],
            },
            {
                "canvas_box": np.array([0.75, 0.6, 0.9, 0.9], dtype=np.float32),
                "score": np.float32(0.9),
                "cell": [1, 3],
            },
            {
                "canvas_box": np.array([0.2, 0.2, 0.2, 0.4], dtype=np.float32),
                "score": np.float32(0.7),
                "cell": [1, 4],
            },
            {
                "canvas_box": np.array([0.5, 0.25, 1.0, 1.0], dtype=np.float32),
                "score": np.float32(0.6),
                "cell": [1, 5],
            },
        ]
        filtered = evaluate.filter_decoded_candidates(candidates, frame)
        self.assertEqual(len(filtered), 2)
        self.assertEqual(list(filtered[0]["restored_box"]), [50.0, 25.0, 75.0, 50.0])
        self.assertEqual(list(filtered[1]["restored_box"]), [50.0, 25.0, 100.0, 50.0])
        boxes, canvas_predictions = evaluate.public_outputs(filtered)
        self.assertEqual(boxes[0]["class_id"], 0)
        self.assertEqual(canvas_predictions[0]["kind"], "Object")
        self.assertEqual(canvas_predictions[0]["cell"], [1, 2])
        self.assertEqual(list(canvas_predictions[0]["canvas_box"]), [0.5, 0.25, 0.75, 0.75])
        limited = evaluate.filter_decoded_candidates(candidates, frame, max_predictions=1)
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0]["cell"], [1, 2])


class MetricTests(unittest.TestCase):
    UNIT = [0.0, 0.0, 10.0, 10.0]

    def test_detection_metrics_perfect_missing_and_background(self):
        perfect = [
            {
                "id": "a",
                "truth": [obj(1.0, self.UNIT)],
                "predictions": [obj(0.9, self.UNIT)],
            }
        ]
        metrics = evaluate.detection_metrics_evaluate(perfect, 1, [0.5])
        self.assertEqual(metrics["ap50"], 1.0)
        self.assertEqual(metrics["ap75"], 1.0)
        self.assertEqual(metrics["operating_points"][0]["precision"], 1.0)
        self.assertEqual(metrics["operating_points"][0]["recall"], 1.0)
        self.assertEqual(metrics["proposal_recall_at_k"], [1.0, 1.0, 1.0, 1.0])
        missing = [{"id": "a", "truth": [obj(1.0, self.UNIT)], "predictions": []}]
        self.assertEqual(evaluate.detection_metrics_evaluate(missing, 1, [0.5])["ap50"], 0.0)
        background = [{"id": "a", "truth": [], "predictions": [obj(0.9, self.UNIT)]}]
        background_metrics = evaluate.detection_metrics_evaluate(background, 1, [0.5])
        self.assertIsNone(background_metrics["ap50"])
        self.assertEqual(background_metrics["operating_points"][0]["false_positives"], 1)
        empty = evaluate.detection_metrics_evaluate([], 1, [0.5])
        self.assertIsNone(empty["ap50"])
        self.assertEqual(empty["operating_points"][0]["f1"], 0.0)

    def test_global_and_per_image_tie_order(self):
        far = [100.0, 100.0, 110.0, 110.0]
        false_image = {"id": "a", "truth": [], "predictions": [obj(0.9, self.UNIT)]}
        true_image = {
            "id": "b",
            "truth": [obj(1.0, self.UNIT)],
            "predictions": [obj(0.9, self.UNIT)],
        }
        # List order is reversed; score tie is broken by image id ascending -> a (FP) before b (TP).
        metrics = evaluate.detection_metrics_evaluate([true_image, false_image], 1, [0.5])
        self.assertAlmostEqual(metrics["ap50"], 0.5, places=15)
        # Same two images but true id sorts first -> TP before FP -> AP 1.
        true_first = {
            "id": "a",
            "truth": [obj(1.0, self.UNIT)],
            "predictions": [obj(0.9, self.UNIT)],
        }
        false_second = {"id": "b", "truth": [], "predictions": [obj(0.9, self.UNIT)]}
        self.assertEqual(
            evaluate.detection_metrics_evaluate([false_second, true_first], 1, [0.5])["ap50"],
            1.0,
        )
        # Within one image equal scores break by prediction index ascending.
        false_then_true = [
            {
                "id": "a",
                "truth": [obj(1.0, self.UNIT)],
                "predictions": [obj(0.9, far), obj(0.9, self.UNIT)],
            }
        ]
        self.assertAlmostEqual(
            evaluate.detection_metrics_evaluate(false_then_true, 1, [0.5])["ap50"],
            0.5,
            places=15,
        )
        true_then_false = [
            {
                "id": "a",
                "truth": [obj(1.0, self.UNIT)],
                "predictions": [obj(0.9, self.UNIT), obj(0.9, far)],
            }
        ]
        self.assertEqual(
            evaluate.detection_metrics_evaluate(true_then_false, 1, [0.5])["ap50"], 1.0
        )

    def test_proposal_recall_operating_points_and_duplicates(self):
        image = {
            "id": "a",
            "truth": [
                obj(1.0, [0.0, 0.0, 10.0, 10.0]),
                obj(1.0, [20.0, 20.0, 40.0, 40.0]),
            ],
            "predictions": [
                obj(0.9, [100.0, 200.0, 150.0, 250.0]),
                obj(0.9, [0.0, 0.0, 10.0, 10.0]),
            ],
        }
        metrics = evaluate.detection_metrics_evaluate([image], 1, [0.9, 0.91])
        self.assertAlmostEqual(metrics["ap50"], 51.0 / 202.0, places=12)
        self.assertEqual(metrics["operating_points"][0]["precision"], 0.5)
        self.assertEqual(metrics["operating_points"][0]["recall"], 0.5)
        self.assertEqual(metrics["operating_points"][0]["true_positives"], 1)
        self.assertEqual(metrics["operating_points"][0]["false_positives"], 1)
        self.assertEqual(metrics["operating_points"][1]["true_positives"], 0)
        self.assertEqual(metrics["operating_points"][1]["false_positives"], 0)
        self.assertEqual(metrics["proposal_recall_at_k"], [0.0, 0.5, 0.5, 0.5])

        duplicate = [
            {
                "id": "a",
                "truth": [obj(1.0, self.UNIT)],
                "predictions": [obj(0.9, self.UNIT), obj(0.8, self.UNIT)],
            }
        ]
        dup_metrics = evaluate.detection_metrics_evaluate(duplicate, 1, [0.5])
        self.assertEqual(dup_metrics["ap50"], 1.0)
        self.assertEqual(dup_metrics["images"][0]["duplicate_predictions"], 1)
        self.assertEqual(dup_metrics["operating_points"][0]["precision"], 0.5)

    def test_101_point_ap_uses_reference_f64_grid(self):
        unit = obj(0.9, self.UNIT)
        images = []
        for index in range(80):
            images.append(
                {
                    "id": f"{index:03d}",
                    "truth": [obj(1.0, self.UNIT)],
                    "predictions": [unit] if index < 56 else [],
                }
            )
        metrics = evaluate.detection_metrics_evaluate(images, 1, [0.5])
        self.assertAlmostEqual(metrics["ap50"], 70.0 / 101.0, places=12)
        self.assertEqual(metrics["operating_points"][0]["recall"], 0.7)

    def test_metric_input_validation_fails_closed(self):
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.detection_metrics_evaluate(
                [
                    {"id": "a", "truth": [], "predictions": []},
                    {"id": "a", "truth": [], "predictions": []},
                ],
                1,
                [0.5],
            )
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.detection_metrics_evaluate(
                [{"id": "a", "truth": [], "predictions": [obj(0.9, [5.0, 0.0, 1.0, 2.0])]}],
                1,
                [0.5],
            )
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.detection_metrics_evaluate(
                [{"id": "a", "truth": [], "predictions": [obj(1.5, self.UNIT)]}], 1, [0.5]
            )
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.detection_metrics_evaluate(
                [{"id": "a", "truth": [obj(1.0, self.UNIT)], "predictions": []}], 1, [1.5]
            )

    def test_legacy_mean_image_ap_and_cell_tie_order(self):
        canvas = np.array([0.0, 0.0, 0.25, 0.25], dtype=np.float32)
        far = np.array([0.5, 0.5, 0.75, 0.75], dtype=np.float32)
        self.assertEqual(evaluate.legacy_mean_image_ap50([], [canvas]), 0.0)
        self.assertEqual(
            evaluate.legacy_mean_image_ap50(
                [{"canvas_box": canvas, "score": np.float32(0.9), "cell": [0, 0]}], [canvas]
            ),
            1.0,
        )
        false_first = [
            {"canvas_box": far, "score": np.float32(0.9), "cell": [0, 0]},
            {"canvas_box": canvas, "score": np.float32(0.8), "cell": [0, 1]},
        ]
        self.assertAlmostEqual(evaluate.legacy_mean_image_ap50(false_first, [canvas]), 0.5)
        # Equal scores are ordered by cell [row, column] ascending.
        true_lower_cell = [
            {"canvas_box": far, "score": np.float32(0.9), "cell": [1, 0]},
            {"canvas_box": canvas, "score": np.float32(0.9), "cell": [0, 1]},
        ]
        self.assertEqual(evaluate.legacy_mean_image_ap50(true_lower_cell, [canvas]), 1.0)
        false_lower_cell = [
            {"canvas_box": canvas, "score": np.float32(0.9), "cell": [1, 0]},
            {"canvas_box": far, "score": np.float32(0.9), "cell": [0, 1]},
        ]
        self.assertAlmostEqual(evaluate.legacy_mean_image_ap50(false_lower_cell, [canvas]), 0.5)


class HashAndIdentityRefusalTests(unittest.TestCase):
    def test_package_integrity_refusals(self):
        with tempfile.TemporaryDirectory() as temp:
            package = build_package(Path(temp))
            loaded = evaluate.load_package(package)
            self.assertEqual(loaded["package_digest"], json.loads((package / "hashes.json").read_text())["package_digest"])
            self.assertEqual(loaded["object_spec"]["candidate_cap"], 64)

            # Wrong expected digest refuses even though the package itself is self-consistent.
            with self.assertRaisesRegex(evaluate.EvaluationError, "expected package digest"):
                evaluate.load_package(package, expected_package_digest="0" * 64)

            # Missing verify.py refuses.
            package_missing = build_package(Path(temp) / "missing")
            (package_missing / "verify.py").unlink()
            with self.assertRaisesRegex(evaluate.EvaluationError, "verify.py"):
                evaluate.load_package(package_missing)

            # Tampered package file refuses through hashes.json.
            package_tampered = build_package(Path(temp) / "tampered")
            with open(package_tampered / "encoder.onnx", "ab") as handle:
                handle.write(b"x")
            with self.assertRaisesRegex(evaluate.EvaluationError, "integrity"):
                evaluate.load_package(package_tampered)

            # Unlisted extra file refuses.
            package_extra = build_package(Path(temp) / "extra")
            (package_extra / "unlisted.txt").write_text("extra\n")
            with self.assertRaisesRegex(evaluate.EvaluationError, "integrity"):
                evaluate.load_package(package_extra)

            # Self-contradictory package_digest refuses.
            package_digest = build_package(Path(temp) / "digest")
            hashes_path = package_digest / "hashes.json"
            document = json.loads(hashes_path.read_text())
            document["package_digest"] = "0" * 64
            hashes_path.write_text(json.dumps(document, indent=2) + "\n")
            with self.assertRaisesRegex(evaluate.EvaluationError, "integrity"):
                evaluate.load_package(package_digest)

            # Manifest-declared graph hash mismatch refuses after hashes are rebuilt.
            package_graph = build_package(
                Path(temp) / "graph",
                manifest_override=lambda manifest: {
                    **manifest,
                    "architecture": {
                        **manifest["architecture"],
                        "graphs": [
                            {"file": "encoder.onnx", "sha256": "0" * 64},
                            {"file": "neck_head.onnx", "sha256": manifest["architecture"]["graphs"][1]["sha256"]},
                        ],
                    },
                },
            )
            with self.assertRaisesRegex(evaluate.EvaluationError, "does not match"):
                evaluate.load_package(package_graph)

    def test_wrong_canvas_and_policy_refusals(self):
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.validate_policy({**evaluate.DEFAULT_POLICY, "canvas": 65})
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.validate_policy({**evaluate.DEFAULT_POLICY, "task": "text"})
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.validate_policy({**evaluate.DEFAULT_POLICY, "decoder": "grounded"})
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.validate_policy({**evaluate.DEFAULT_POLICY, "confidence": float("nan")})
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.validate_policy({**evaluate.DEFAULT_POLICY, "retain_arrays": True})

    def test_dataset_identity_and_split_refusals(self):
        with tempfile.TemporaryDirectory() as temp:
            package = build_package(Path(temp))
            info = evaluate.load_package(package)
            root, manifest_path, manifest_sha = build_dataset(Path(temp) / "ok")
            loaded = evaluate.load_dataset_split(info, root, manifest_path, manifest_sha, "validation")
            self.assertEqual(loaded["split"], "validation")
            self.assertEqual(len(loaded["images"]), 1)
            self.assertEqual(loaded["images"][0]["rgb"].shape, (2, 3, 3))
            self.assertEqual(loaded["metadata_split_counts"]["validation"], 1)
            self.assertEqual(loaded["metadata_split_counts"]["test"], 1)

            with self.assertRaisesRegex(evaluate.EvaluationError, "unsupported split"):
                evaluate.load_dataset_split(info, root, manifest_path, manifest_sha, "test")
            with self.assertRaisesRegex(evaluate.EvaluationError, "manifest sha256 mismatch"):
                evaluate.load_dataset_split(info, root, manifest_path, "0" * 64, "validation")

            root_bad_hash, manifest_bad_hash, sha_bad = build_dataset(Path(temp) / "bad-hash")
            (root_bad_hash / "images" / "tiny.png").write_bytes(png_rgb(3, 2, (1, 2, 3)))
            with self.assertRaisesRegex(evaluate.EvaluationError, "image SHA-256 mismatch"):
                evaluate.load_dataset_split(info, root_bad_hash, manifest_bad_hash, sha_bad, "validation")

            root_bad_dim, manifest_bad_dim, sha_bad_dim = build_dataset(
                Path(temp) / "bad-dim", manifest_width=4
            )
            with self.assertRaisesRegex(evaluate.EvaluationError, "dimensions"):
                evaluate.load_dataset_split(info, root_bad_dim, manifest_bad_dim, sha_bad_dim, "validation")

    def test_output_is_exclusive_and_outside_package(self):
        with tempfile.TemporaryDirectory() as temp:
            package = build_package(Path(temp))
            with self.assertRaisesRegex(evaluate.EvaluationError, "inside the verified package"):
                evaluate._ensure_output_not_in_package(package / "summary.json", package)
            output = Path(temp) / "summary.json"
            evaluate.write_summary_exclusive(output, {"ok": True})
            with self.assertRaisesRegex(evaluate.EvaluationError, "overwrite"):
                evaluate.write_summary_exclusive(output, {"ok": False})
            with self.assertRaises(evaluate.EvaluationError):
                evaluate.write_summary_exclusive(Path(temp) / "missing" / "summary.json", {"ok": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
