#!/usr/bin/env python3
"""Bounded external Python training example for Paramend's frozen-encoder neck/head.

Provenance: original Paramend orchestration and receipt code for the bounded
external-training example. It imports the Oasis-derived `neck_model.py` and loads
the emitted package's `verify.py`; those files carry their own third-party notices
(see LICENSES/ and THIRD_PARTY_NOTICES.md).

Pipeline (all paths are explicit CLI arguments; nothing campaign-specific is embedded):

1. Verify the base checkpoint SHA-256, dataset manifest SHA-256, and the
   Paramend ONNX deployment package's own ``hashes.json`` and weight provenance.
2. Execute the package's frozen ``encoder.onnx`` with ONNX Runtime CPU
   (``CPUExecutionProvider``, ``ORT_DISABLE_ALL``, fixed thread count) to cache
   E/S16/S8 features for the declared train and validation records only. Sealed
   test images are never opened.
3. Check the PyTorch ``NeckHead`` against ``neck_head.onnx`` on the declared
   validation features and one deterministic synthetic case, and check autograd
   gradients against central finite differences.
4. Run genuine PyTorch CPU FP32 autograd + AdamW updates on the eighteen
   neck/head tensors (frozen encoder features are constants), save the exact
   18-tensor weights file, a canonical 583-tensor composed checkpoint, the
   training history JSONL, and an explicit external-training receipt.

This script does not create or impersonate a Paramend Rust ``TrainingState``.
It writes no optimizer/scheduler/RNG state for Rust and does not claim the
frozen encoder was retrained in Python.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neck_model import (
    DetectionConfig,
    NeckCheckpointError,
    NeckHead,
    PARAMETER_COUNT,
    PARAMETER_NAMES,
    PARAMETER_SHAPES,
    PARAMETER_SPECS,
    Frame,
    compose_checkpoint,
    declared_encoder_tensor_shapes,
    detection_loss,
    encode_targets_pixels,
    read_neck_checkpoint,
    read_safetensors_inventory,
    sha256_file,
    spatial_mask,
    tensor_set_digest_from_file,
    validate_neck_arrays,
    write_neck_safetensors,
)

PARITY_ABSOLUTE = 2e-4
PARITY_RELATIVE_L2 = 2e-3
GRADCHECK_EPSILON = 2e-3
GRADCHECK_ATOL = 2e-3
GRADCHECK_RTOL = 1e-2
SYNTHETIC_SEED = 0x4E45434B


# ---------------------------------------------------------------------------
# Small I/O helpers (exclusive creation for every report)
# ---------------------------------------------------------------------------

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json_exclusive(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing report {path}")
    with open(path, "xb") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True).encode("utf-8"))
        handle.write(b"\n")


def write_jsonl_line(handle, value: Any) -> None:
    handle.write(json.dumps(value, sort_keys=True).encode("utf-8") + b"\n")
    handle.flush()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def load_package_verify(package: Path):
    verify_path = package / "verify.py"
    if not verify_path.is_file():
        raise ValueError(f"package {package} has no verify.py")
    spec = importlib.util.spec_from_file_location("paramend_package_verify", verify_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {verify_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Input validation: hashes, package identity, dataset manifest
# ---------------------------------------------------------------------------

def verify_package_inputs(
    package: Path,
    verify_mod,
    base_checkpoint: Path,
    base_sha256: str,
    canvas: int,
    expect_encoder_sha256: str | None,
) -> dict:
    required = [
        "manifest.json",
        "encoder.onnx",
        "neck_head.onnx",
        "preprocessing.json",
        "postprocessing.json",
        "labels.json",
        "hashes.json",
        "verify.py",
        "native_reference.json",
    ]
    missing = [name for name in required if not (package / name).is_file()]
    if missing:
        raise ValueError(f"package {package} is missing required file(s): {missing}")
    recorder = verify_mod.Recorder(quiet=True)
    failures, hashes_doc = verify_mod.check_hashes(str(package), recorder)
    if failures:
        raise ValueError(f"package hashes.json self-check failed: {failures[:5]}")
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "paramend.onnx-export-package":
        raise ValueError(f"package manifest kind is not paramend.onnx-export-package")
    package_base_sha = manifest.get("checkpoint", {}).get("sha256")
    if package_base_sha != base_sha256:
        raise ValueError(
            f"package was exported from checkpoint sha256 {package_base_sha}, "
            f"but --base-sha256 is {base_sha256}"
        )
    preprocessing = json.loads((package / "preprocessing.json").read_text(encoding="utf-8"))
    if preprocessing.get("canvas") != canvas:
        raise ValueError(
            f"package preprocessing canvas {preprocessing.get('canvas')} != --canvas {canvas}"
        )
    architecture = manifest.get("architecture", {})
    if architecture.get("is_full_model") is not False:
        raise ValueError("package manifest must declare architecture.is_full_model = false")
    graphs = {entry["file"]: entry for entry in architecture.get("graphs", [])}
    encoder_sha = sha256_file(package / "encoder.onnx")
    neck_sha = sha256_file(package / "neck_head.onnx")
    for filename, actual in (("encoder.onnx", encoder_sha), ("neck_head.onnx", neck_sha)):
        declared = graphs.get(filename, {}).get("sha256")
        if declared != actual:
            raise ValueError(
                f"package {filename} sha256 {actual} differs from manifest architecture {declared}"
            )
    if expect_encoder_sha256 is not None and encoder_sha != expect_encoder_sha256:
        raise ValueError(
            f"package encoder.onnx sha256 {encoder_sha} != expected {expect_encoder_sha256}"
        )
    # Vertex-check the canonical base weights against the exported ONNX initializers,
    # using the package's own independent verifier.
    provenance = verify_mod.weight_provenance(
        str(package), str(base_checkpoint), manifest, verify_mod.Recorder(quiet=True)
    )
    if not provenance.get("passed"):
        raise ValueError(f"package weight provenance check failed: {provenance.get('failures')}")
    return {
        "package": str(package.resolve()),
        "manifest_sha256": sha256_file(package / "manifest.json"),
        "hashes_sha256": sha256_file(package / "hashes.json"),
        "verify_py_sha256": sha256_file(package / "verify.py"),
        "preprocessing_sha256": sha256_file(package / "preprocessing.json"),
        "postprocessing_sha256": sha256_file(package / "postprocessing.json"),
        "encoder_sha256": encoder_sha,
        "neck_head_sha256": neck_sha,
        "package_digest": hashes_doc.get("package_digest"),
        "package_file_entries": len(hashes_doc.get("files", [])),
        "package_build": manifest.get("generated_with"),
        "checkpoint_identity": {
            "sha256": package_base_sha,
            "tensors_total": manifest.get("checkpoint", {}).get("tensors_total"),
            "encoder_tensors": manifest.get("checkpoint", {}).get("encoder_tensors"),
            "neck_tensors": manifest.get("checkpoint", {}).get("neck_tensors"),
            "encoder_digest": manifest.get("checkpoint", {}).get("encoder_digest"),
            "neck_digest": manifest.get("checkpoint", {}).get("neck_digest"),
            "provenance": manifest.get("checkpoint", {}).get("provenance"),
        },
        "weight_provenance": {
            key: provenance.get(key)
            for key in (
                "available",
                "checkpoint_sha_matches",
                "tensors_checked",
                "tensors_equal",
                "passed",
            )
        },
    }


def load_and_validate_manifest(
    manifest_path: Path,
    manifest_sha256: str,
    dataset_root: Path,
    train_split: str,
    validation_split: str,
    test_split: str,
) -> dict:
    actual_sha = sha256_file(manifest_path)
    if actual_sha != manifest_sha256:
        raise ValueError(
            f"dataset manifest sha256 {actual_sha} differs from --manifest-sha256 {manifest_sha256}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest.get("dataset_id"), str)
        or not manifest["dataset_id"]
        or not isinstance(manifest.get("source"), str)
        or not manifest["source"]
        or not isinstance(manifest.get("license"), str)
        or not manifest["license"]
    ):
        raise ValueError("manifest requires non-empty dataset_id, source and license")
    if manifest.get("class_names"):
        raise ValueError("this example targets class-agnostic localization; class_names must be empty")
    if train_split == validation_split or "test" in (train_split, validation_split):
        raise ValueError("train/validation split names must differ and cannot be 'test'")
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("manifest has no records")
    ids: set[str] = set()
    groups: dict[str, str] = {}
    hashes: dict[str, str] = {}
    counts: dict[str, int] = {}
    root_resolved = dataset_root.resolve()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {index} is not an object")
        rid = record.get("id")
        if not isinstance(rid, str) or not rid or "/" in rid or rid in ids:
            raise ValueError(f"record {index}: empty, duplicate or slash-containing id {rid!r}")
        ids.add(rid)
        split = record.get("split")
        if not isinstance(split, str) or not split:
            raise ValueError(f"record {rid}: missing split")
        counts[split] = counts.get(split, 0) + 1
        group = record.get("group")
        if not isinstance(group, str) or not group:
            raise ValueError(f"record {rid}: empty group")
        image_rel = record.get("image")
        if not isinstance(image_rel, str) or not image_rel:
            raise ValueError(f"record {rid}: empty image path")
        image_path = Path(image_rel)
        if image_path.is_absolute() or ".." in image_path.parts:
            raise ValueError(f"record {rid}: image path {image_rel!r} is not a safe relative path")
        image_sha = record.get("sha256")
        if not isinstance(image_sha, str) or len(image_sha) != 64:
            raise ValueError(f"record {rid}: invalid sha256 field")
        for key, table in ((f"group:{group}", groups), (f"sha256:{image_sha}", hashes)):
            if key in table and table[key] != split:
                raise ValueError(f"record {rid}: {key} crosses splits ({table[key]} vs {split})")
            table[key] = split
        width = record.get("width")
        height = record.get("height")
        if not isinstance(width, int) or width <= 0 or not isinstance(height, int) or height <= 0:
            raise ValueError(f"record {rid}: width/height must be positive integers")
        if record.get("class_ids"):
            raise ValueError(f"record {rid}: class_ids are not supported by class-agnostic localization")
        if record.get("transcriptions"):
            raise ValueError(f"record {rid}: transcriptions are not part of localization")
        boxes = record.get("boxes")
        if not isinstance(boxes, list):
            raise ValueError(f"record {rid}: boxes must be a list")
        for box_index, box in enumerate(boxes):
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"record {rid} box {box_index}: expected 4 coordinates")
            values = [float(v) for v in box]
            if (
                not all(math.isfinite(v) for v in values)
                or values[0] < 0.0
                or values[1] < 0.0
                or values[2] <= values[0]
                or values[3] <= values[1]
                or values[2] > width
                or values[3] > height
            ):
                raise ValueError(
                    f"record {rid} box {box_index}: invalid half-open pixel box {values}"
                )
        if split in (train_split, validation_split):
            resolved = (dataset_root / image_path).resolve()
            if not resolved.is_relative_to(root_resolved) or not resolved.is_file():
                raise ValueError(f"record {rid}: missing active image {image_rel}")
    if counts.get(train_split, 0) == 0 or counts.get(validation_split, 0) == 0:
        raise ValueError(f"declared train/validation splits are empty: {counts}")
    allowed_splits = {train_split, validation_split}
    excluded = {name: count for name, count in counts.items() if name not in allowed_splits}
    if test_split in counts and test_split in allowed_splits:
        raise ValueError("sealed test split cannot be active")
    active_records = [r for r in records if r["split"] in allowed_splits]
    return {
        "manifest": manifest,
        "records": records,
        "active_records": active_records,
        "split_counts": counts,
        "excluded_split_counts": excluded,
        "root": dataset_root.resolve(),
    }


# ---------------------------------------------------------------------------
# Frozen encoder feature extraction
# ---------------------------------------------------------------------------

def extract_features(
    package_verify,
    sessions: dict,
    tooling: dict,
    data: dict,
    canvas: int,
    out_dir: Path,
) -> tuple[dict[str, dict], dict]:
    encoder = sessions["encoder"]
    expected_inputs = {"image", "mask_2", "mask_4", "mask_8", "mask_16", "mask_32"}
    input_names = {entry.name for entry in encoder.get_inputs()}
    if input_names != expected_inputs:
        raise ValueError(f"encoder.onnx inputs {sorted(input_names)} != {sorted(expected_inputs)}")
    output_names = [entry.name for entry in encoder.get_outputs()]
    if set(output_names) != {"E", "S16", "S8"}:
        raise ValueError(f"encoder.onnx outputs {output_names} != [E, S16, S8]")
    side = canvas // 32
    expected_shapes = {
        "E": (1, side * side, 512),
        "S16": (1, 256, 2 * side, 2 * side),
        "S8": (1, 128, 4 * side, 4 * side),
    }
    feature_arrays: dict[str, np.ndarray] = {}
    features: dict[str, dict] = {}
    record_manifest: list[dict] = []
    for record in data["active_records"]:
        rid = record["id"]
        split = record["split"]
        image_path = data["root"] / record["image"]
        image_bytes = image_path.read_bytes()
        image_sha = hashlib.sha256(image_bytes).hexdigest()
        if image_sha != record["sha256"]:
            raise ValueError(f"record {rid}: image SHA-256 mismatch")
        width, height, raw, mode = package_verify.decode_png(image_bytes)
        if (width, height) != (record["width"], record["height"]):
            raise ValueError(
                f"record {rid}: decoded dimensions {(width, height)} != manifest "
                f"{(record['width'], record['height'])}"
            )
        rgb = package_verify.to_rgb(mode, raw, width, height)
        image, resized_w, resized_h, ratio = package_verify.letterbox(rgb, width, height, canvas)
        masks = package_verify.scale_masks(canvas, resized_h, resized_w)
        frame = Frame.new(width, height, canvas)
        if (resized_w, resized_h) != frame.extent or abs(ratio - frame.ratio) > 1e-12:
            raise ValueError(
                f"record {rid}: package letterbox extent {(resized_w, resized_h, ratio)} differs "
                f"from local Frame {frame}"
            )
        feeds = {"image": np.asarray(image, dtype=np.float32)}
        feeds.update({name: np.asarray(value, dtype=np.float32) for name, value in masks.items()})
        outputs = encoder.run(None, feeds)
        named = {meta.name: value for meta, value in zip(encoder.get_outputs(), outputs)}
        feature_entry: dict[str, Any] = {
            "id": rid,
            "split": split,
            "image": record["image"],
            "image_sha256": image_sha,
            "width": width,
            "height": height,
            "extent": [resized_w, resized_h],
            "ratio": ratio,
            "canvas": canvas,
            "feature_sha256": {},
        }
        for name in ("E", "S16", "S8"):
            array = np.asarray(named[name])
            if array.dtype != np.float32 or tuple(array.shape) != expected_shapes[name]:
                raise ValueError(
                    f"record {rid}: encoder output {name} has {array.dtype} {array.shape}, "
                    f"expected float32 {expected_shapes[name]}"
                )
            if not np.isfinite(array).all():
                raise ValueError(f"record {rid}: encoder output {name} is non-finite")
            contiguous = np.ascontiguousarray(array, dtype=np.float32)
            key = f"{split}/{rid}/{name}"
            feature_arrays[key] = contiguous
            feature_entry["feature_sha256"][name] = sha256_array(contiguous)
        features[rid] = {"entry": feature_entry, "frame": frame}
        record_manifest.append(feature_entry)

    from safetensors.numpy import save_file

    feature_file = out_dir / "frozen_features.safetensors"
    if feature_file.exists():
        raise FileExistsError(f"refusing to overwrite {feature_file}")
    feature_metadata = {
        "kind": "paramend-external-training-frozen-features",
        "canvas": str(canvas),
        "splits": "train,validation",
        "encoder_sha256": tooling.get("encoder_sha256", ""),
    }
    save_file(feature_arrays, str(feature_file), metadata=feature_metadata)
    feature_bytes = sum(int(array.nbytes) for array in feature_arrays.values())
    cache_manifest = {
        "schema_version": 1,
        "kind": "paramend.external-training.feature-cache-manifest",
        "canvas": canvas,
        "splits_used": sorted({entry["split"] for entry in record_manifest}),
        "records_used": len(record_manifest),
        "excluded_split_counts": data["excluded_split_counts"],
        "sealed_test_records_opened": 0,
        "feature_file": feature_file.name,
        "feature_file_bytes": feature_file.stat().st_size,
        "feature_file_sha256": sha256_file(feature_file),
        "feature_payload_bytes": feature_bytes,
        "feature_producer": {
            "kind": "frozen encoder.onnx from Paramend base export package",
            "encoder_sha256": tooling.get("encoder_sha256"),
            "neck_head_sha256": tooling.get("neck_head_sha256"),
            "tooling": tooling,
            "preprocessing": "package verify.py decode_png/to_rgb/letterbox/scale_masks",
        },
        "records": record_manifest,
    }
    write_json_exclusive(out_dir / "feature-cache-manifest.json", cache_manifest)
    return features, cache_manifest


# ---------------------------------------------------------------------------
# Forward parity against package neck_head.onnx and finite-difference grads
# ---------------------------------------------------------------------------

def _case_inputs(
    e: np.ndarray,
    s16: np.ndarray,
    s8: np.ndarray,
    mask16: np.ndarray,
    mask8: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "e": np.ascontiguousarray(e, dtype=np.float32),
        "s16": np.ascontiguousarray(s16, dtype=np.float32),
        "s8": np.ascontiguousarray(s8, dtype=np.float32),
        "mask16": np.ascontiguousarray(mask16, dtype=np.float32),
        "mask8": np.ascontiguousarray(mask8, dtype=np.float32),
    }


def synthetic_case(canvas: int) -> tuple[dict[str, np.ndarray], dict]:
    """Deterministic synthetic neck inputs and a hand-declared localization target."""
    side = canvas // 32
    rng = np.random.default_rng(SYNTHETIC_SEED)
    e = rng.uniform(-0.5, 0.5, size=(1, side * side, 512)).astype(np.float32)
    s16 = rng.uniform(-0.5, 0.5, size=(1, 256, 2 * side, 2 * side)).astype(np.float32)
    s8 = rng.uniform(-0.5, 0.5, size=(1, 128, 4 * side, 4 * side)).astype(np.float32)
    extent_h = 3 * canvas // 4
    extent_w = canvas
    mask16 = spatial_mask(canvas, extent_h, extent_w, 16)
    mask8 = spatial_mask(canvas, extent_h, extent_w, 8)
    inputs = _case_inputs(e, s16, s8, mask16, mask8)
    # One small box off a cell centre: size 0.5x0.5 and offsets 0.75 keep both
    # smooth-L1 terms in their smooth quadratic region for finite differences.
    box = [canvas * 5 // 16, canvas * 5 // 16, canvas * 3 // 8, canvas * 3 // 8]
    targets, frame = encode_targets_pixels([box], canvas, canvas, canvas)
    return inputs, {"box_pixels": box, "targets": targets, "frame": frame}


def run_forward_parity(
    model: NeckHead,
    sessions: dict,
    tooling: dict,
    features: dict[str, dict],
    data: dict,
    canvas: int,
    out_dir: Path,
) -> dict:
    session = sessions["neck_head"]
    input_names = {entry.name for entry in session.get_inputs()}
    if input_names != {"e", "s16", "s8", "mask16", "mask8"}:
        raise ValueError(f"neck_head.onnx inputs {sorted(input_names)} unexpected")
    output_names = [entry.name for entry in session.get_outputs()]
    if set(output_names) != {"dense", "raw"}:
        raise ValueError(f"neck_head.onnx outputs {output_names} unexpected")

    cases: list[tuple[str, dict[str, np.ndarray]]] = []
    # Reload the saved cache bundle so parity uses the exact declared cache bytes.
    from safetensors.numpy import load_file

    bundle = load_file(str(out_dir / "frozen_features.safetensors"))
    for record in data["active_records"]:
        if record["split"] != "validation":
            continue
        rid = record["id"]
        entry = features[rid]["entry"]
        frame = features[rid]["frame"]
        e = bundle[f"{entry['split']}/{rid}/E"]
        s16 = bundle[f"{entry['split']}/{rid}/S16"]
        s8 = bundle[f"{entry['split']}/{rid}/S8"]
        mask16 = spatial_mask(canvas, frame.extent[1], frame.extent[0], 16)
        mask8 = spatial_mask(canvas, frame.extent[1], frame.extent[0], 8)
        cases.append((f"validation:{rid}", _case_inputs(e, s16, s8, mask16, mask8)))
    synthetic_inputs, _ = synthetic_case(canvas)
    cases.append(("synthetic:seed-0x4e45434b", synthetic_inputs))

    declared_cases = cases

    model.eval()
    results = []
    worst_abs = 0.0
    worst_rel = 0.0
    all_passed = True
    for label, inputs in declared_cases:
        torch_inputs = {key: torch.from_numpy(value.copy()) for key, value in inputs.items()}
        with torch.no_grad():
            dense_t, raw_t = model.forward_with_dense(
                torch_inputs["e"],
                torch_inputs["s16"],
                torch_inputs["s8"],
                torch_inputs["mask16"],
                torch_inputs["mask8"],
            )
        dense_ref = dense_t.numpy()
        raw_ref = raw_t.numpy()
        onnx_values = session.run(None, inputs)
        onnx_named = {name: value for name, value in zip(output_names, onnx_values)}
        case_metrics = {}
        case_passed = True
        for name, expected in (("dense", dense_ref), ("raw", raw_ref)):
            actual = np.asarray(onnx_named[name], dtype=np.float32)
            if actual.shape != expected.shape:
                raise ValueError(
                    f"{label}: ONNX {name} shape {actual.shape} != PyTorch {expected.shape}"
                )
            delta = actual.astype(np.float64) - expected.astype(np.float64)
            max_abs = float(np.max(np.abs(delta)))
            ref_l2 = float(np.linalg.norm(expected.astype(np.float64)))
            delta_l2 = float(np.linalg.norm(delta))
            relative_l2 = delta_l2 / max(ref_l2, 1e-30)
            passed = max_abs <= PARITY_ABSOLUTE and relative_l2 <= PARITY_RELATIVE_L2
            case_passed = case_passed and passed
            worst_abs = max(worst_abs, max_abs)
            worst_rel = max(worst_rel, relative_l2)
            case_metrics[name] = {
                "shape": list(expected.shape),
                "max_abs": max_abs,
                "mean_abs": float(np.mean(np.abs(delta))),
                "l2_delta": delta_l2,
                "reference_l2": ref_l2,
                "relative_l2": relative_l2,
                "absolute_tolerance": PARITY_ABSOLUTE,
                "relative_l2_tolerance": PARITY_RELATIVE_L2,
                "passed": passed,
            }
        all_passed = all_passed and case_passed
        results.append({"case": label, "metrics": case_metrics, "passed": case_passed})
    report = {
        "schema_version": 1,
        "kind": "paramend.external-training.forward-parity",
        "comparison": "PyTorch NeckHead (base checkpoint weights) vs package neck_head.onnx (ORT CPU)",
        "tooling": tooling,
        "tolerances": {
            "absolute": PARITY_ABSOLUTE,
            "relative_l2": PARITY_RELATIVE_L2,
            "rationale": (
                "Both implementations evaluate the same F32 neck/head graph; differences come "
                "from F32 matmul/conv accumulation order in a 128-channel residual stack and a "
                "128-term output projection, which can reach roughly 1e-4 on raw logits whose "
                "magnitude is O(10). The absolute bound 2e-4 is about three times the observed "
                "worst prior raw-logit difference (7.1e-5), and the relative-L2 bound 2e-3 "
                "matches Paramend's frozen neck RELATIVE tolerance and the package verifier's "
                "scale-aware gate. Both absolute and relative criteria must hold."
            ),
        },
        "cases": results,
        "summary": {
            "case_count": len(results),
            "worst_max_abs": worst_abs,
            "worst_relative_l2": worst_rel,
            "passed": all_passed,
        },
    }
    write_json_exclusive(out_dir / "forward_parity.json", report)
    if not all_passed:
        raise RuntimeError(
            f"forward parity failed: worst max_abs {worst_abs:.3e}, worst relative L2 {worst_rel:.3e}"
        )
    return report


def run_gradient_control(model: NeckHead, canvas: int, out_dir: Path) -> dict:
    inputs_np, meta = synthetic_case(canvas)
    targets = meta["targets"]
    inputs = {key: torch.from_numpy(value.copy()) for key, value in inputs_np.items()}
    cfg = DetectionConfig()

    def loss_value() -> float:
        with torch.no_grad():
            raw = model(
                inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"]
            )
            loss, _ = detection_loss(raw, targets, cfg)
            return float(loss.item())

    model.zero_grad(set_to_none=True)
    raw = model(inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"])
    loss, parts = detection_loss(raw, targets, cfg)
    if not torch.isfinite(loss):
        raise RuntimeError("gradient control: non-finite loss")
    loss.backward()
    coordinates: list[tuple[str, int]] = [(name, 0) for name in PARAMETER_NAMES]
    coordinates.append(("dense/bias", 1))
    entries = []
    all_passed = True
    for name, flat_index in coordinates:
        parameter = dict(model.canonical_items())[name]
        if parameter.grad is None:
            raise RuntimeError(f"gradient control: missing gradient for {name}")
        flat = parameter.view(-1)
        index = flat_index if flat_index < flat.numel() else 0
        analytic = float(parameter.grad.view(-1)[index].item())
        original = float(flat[index].item())
        with torch.no_grad():
            flat[index] = original + GRADCHECK_EPSILON
            plus = loss_value()
            flat[index] = original - GRADCHECK_EPSILON
            minus = loss_value()
            flat[index] = original
        numeric = (plus - minus) / (2.0 * GRADCHECK_EPSILON)
        difference = abs(numeric - analytic)
        tolerance = GRADCHECK_ATOL + GRADCHECK_RTOL * abs(analytic)
        passed = (
            math.isfinite(numeric)
            and math.isfinite(analytic)
            and difference <= tolerance
        )
        all_passed = all_passed and passed
        entries.append(
            {
                "tensor": name,
                "flat_index": int(index),
                "analytic": analytic,
                "numeric_central_difference": numeric,
                "abs_difference": difference,
                "tolerance": tolerance,
                "passed": passed,
            }
        )
    report = {
        "schema_version": 1,
        "kind": "paramend.external-training.gradient-control",
        "case": {
            "description": "deterministic synthetic neck inputs and one object localization target",
            "seed": hex(SYNTHETIC_SEED),
            "box_pixels": meta["box_pixels"],
            "loss": float(loss.detach().item()),
            "loss_parts": parts,
        },
        "method": "central finite difference (L(theta+eps)-L(theta-eps))/(2*eps) vs autograd",
        "epsilon": GRADCHECK_EPSILON,
        "atol": GRADCHECK_ATOL,
        "rtol": GRADCHECK_RTOL,
        "rationale": (
            "FP32 loss rounding is O(eps_machine * |loss|) and divided by 2*epsilon; with "
            "epsilon=2e-3 and the synthetic smooth-L1/focal target away from the beta=1 kink, "
            "atol=2e-3 plus rtol=1% allows FP32 cancellation/truncation while still rejecting "
            "wrong or detached gradients."
        ),
        "parameters_checked": len(entries),
        "all_parameters_have_finite_gradient": True,
        "entries": entries,
        "passed": all_passed,
    }
    write_json_exclusive(out_dir / "gradient_check.json", report)
    if not all_passed:
        failures = [entry for entry in entries if not entry["passed"]]
        raise RuntimeError(f"finite-difference gradient control failed: {failures[:3]}")
    return report


# ---------------------------------------------------------------------------
# PyTorch training loop
# ---------------------------------------------------------------------------

def prepare_training_data(
    features: dict[str, dict],
    data: dict,
    out_dir: Path,
    canvas: int,
) -> tuple[list[dict], list[dict]]:
    from safetensors.numpy import load_file

    bundle = load_file(str(out_dir / "frozen_features.safetensors"))
    targets_by_id: dict[str, Any] = {}
    entries: dict[str, dict] = {}
    for record in data["active_records"]:
        rid = record["id"]
        split = record["split"]
        frame = features[rid]["frame"]
        target_list = [list(box) for box in record["boxes"]]
        targets, target_frame = encode_targets_pixels(
            target_list, record["width"], record["height"], canvas
        )
        if target_frame.extent != frame.extent:
            raise ValueError(f"record {rid}: target frame extent differs from feature frame extent")
        targets_by_id[rid] = targets
        entries[rid] = {
            "id": rid,
            "split": split,
            "inputs": {
                "e": torch.from_numpy(bundle[f"{split}/{rid}/E"].copy()),
                "s16": torch.from_numpy(bundle[f"{split}/{rid}/S16"].copy()),
                "s8": torch.from_numpy(bundle[f"{split}/{rid}/S8"].copy()),
                "mask16": torch.from_numpy(
                    spatial_mask(canvas, frame.extent[1], frame.extent[0], 16).copy()
                ),
                "mask8": torch.from_numpy(
                    spatial_mask(canvas, frame.extent[1], frame.extent[0], 8).copy()
                ),
            },
            "targets": targets,
        }
    train_entries = [entries[r["id"]] for r in data["active_records"] if r["split"] == "train"]
    validation_entries = [
        entries[r["id"]] for r in data["active_records"] if r["split"] == "validation"
    ]
    if not train_entries or not validation_entries:
        raise ValueError("training or validation cache is empty")
    return train_entries, validation_entries


def evaluate_loss(model: NeckHead, entries: list[dict], cfg: DetectionConfig) -> float:
    total = 0.0
    with torch.no_grad():
        for entry in entries:
            inp = entry["inputs"]
            raw = model(inp["e"], inp["s16"], inp["s8"], inp["mask16"], inp["mask8"])
            loss, _ = detection_loss(raw, entry["targets"], cfg)
            value = float(loss.item())
            if not math.isfinite(value):
                raise RuntimeError(f"non-finite validation loss on {entry['id']}")
            total += value
    return total / len(entries)


def run_training(
    model: NeckHead,
    base_arrays: dict[str, np.ndarray],
    train_entries: list[dict],
    validation_entries: list[dict],
    args,
    out_dir: Path,
    feature_manifest: dict,
) -> dict:
    cfg = DetectionConfig()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    order_tensor = torch.randint(
        0, len(train_entries), (args.steps,), generator=generator, dtype=torch.int64
    )
    order_indices = [int(value) for value in order_tensor.tolist()]
    sample_ids = [train_entries[index]["id"] for index in order_indices]
    parameters = [p for _, p in model.canonical_items()]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    history_path = out_dir / "training_history.jsonl"
    if history_path.exists():
        raise FileExistsError(f"refusing to overwrite {history_path}")
    started = time.time()
    history_steps = []
    with open(history_path, "xb") as history:
        for step_index in range(args.steps):
            step_started = time.time()
            sample_index = order_indices[step_index]
            entry = train_entries[sample_index]
            optimizer.zero_grad(set_to_none=True)
            inp = entry["inputs"]
            raw = model(inp["e"], inp["s16"], inp["s8"], inp["mask16"], inp["mask8"])
            loss, parts = detection_loss(raw, entry["targets"], cfg)
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise RuntimeError(f"step {step_index + 1}: non-finite loss")
            loss.backward()
            grads_present = True
            pre_clip_norm = 0.0
            for name, parameter in model.canonical_items():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    grads_present = False
                    raise RuntimeError(f"step {step_index + 1}: invalid gradient for {name}")
                grad64 = parameter.grad.detach().to(torch.float64)
                pre_clip_norm += float((grad64 * grad64).sum().item())
            pre_clip_norm = math.sqrt(pre_clip_norm)
            if not math.isfinite(pre_clip_norm):
                raise RuntimeError(f"step {step_index + 1}: non-finite gradient norm")
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.detach_()
            returned_norm = float(
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=args.clip_grad, norm_type=2.0)
            )
            clipped = returned_norm > args.clip_grad
            before = [parameter.detach().clone() for parameter in parameters]
            optimizer.step()
            update_squares = 0.0
            changed_tensors = 0
            for parameter, previous in zip(parameters, before):
                if not torch.isfinite(parameter).all():
                    raise RuntimeError(f"step {step_index + 1}: non-finite parameter after update")
                delta = parameter.detach().to(torch.float64) - previous.to(torch.float64)
                update_squares += float((delta * delta).sum().item())
                if not torch.equal(parameter.detach(), previous):
                    changed_tensors += 1
            update_norm = math.sqrt(update_squares)
            if not math.isfinite(update_norm) or update_norm <= 0.0:
                raise RuntimeError(f"step {step_index + 1}: zero or non-finite parameter update")
            row = {
                "step": step_index + 1,
                "sample_index": sample_index,
                "sample_id": entry["id"],
                "loss": loss_value,
                "focal": parts["focal"],
                "object_focal": parts["object_focal"],
                "text_focal": parts["text_focal"],
                "size": parts["size"],
                "offset": parts["offset"],
                "positives": parts["positives"],
                "grad_norm_pre_clip": pre_clip_norm,
                "grad_norm_returned_by_clip": returned_norm,
                "grad_clipped": clipped,
                "learning_rate": args.lr,
                "weight_decay": args.weight_decay,
                "update_norm": update_norm,
                "changed_tensors": changed_tensors,
                "seconds": time.time() - step_started,
            }
            if (step_index + 1) % args.eval_interval == 0 or step_index + 1 == args.steps:
                row["validation_loss"] = evaluate_loss(model, validation_entries, cfg)
            write_jsonl_line(history, row)
            history_steps.append(row)
    elapsed = time.time() - started
    return {
        "history_path": str(history_path),
        "history_sha256": sha256_file(history_path),
        "steps": history_steps,
        "elapsed_seconds": elapsed,
        "order_indices": order_indices,
        "sample_ids": sample_ids,
        "sampling_method": (
            "torch.Generator(device='cpu').manual_seed(seed); "
            "torch.randint(0, len(train_records), (steps,), generator=generator, dtype=int64)"
        ),
        "initial_final_validation_loss": {
            "step0": None,
            "last": history_steps[-1].get("validation_loss") if history_steps else None,
        },
        "grad_norm_summary": {
            "min": min(row["grad_norm_pre_clip"] for row in history_steps),
            "max": max(row["grad_norm_pre_clip"] for row in history_steps),
        },
        "update_norm_summary": {
            "min": min(row["update_norm"] for row in history_steps),
            "max": max(row["update_norm"] for row in history_steps),
        },
        "min_changed_tensors_per_step": min(row["changed_tensors"] for row in history_steps),
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Paramend ONNX export package")
    parser.add_argument("--base-checkpoint", type=Path, required=True, help="canonical FP32 base checkpoint")
    parser.add_argument("--base-sha256", required=True, help="expected SHA-256 of base checkpoint")
    parser.add_argument("--dataset-root", type=Path, required=True, help="dataset root directory")
    parser.add_argument("--manifest", type=Path, required=True, help="dataset manifest JSON")
    parser.add_argument("--manifest-sha256", required=True, help="expected SHA-256 of manifest")
    parser.add_argument("--output", type=Path, required=True, help="new output directory (exclusive)")
    parser.add_argument("--expect-encoder-sha256", default=None)
    parser.add_argument("--canvas", type=int, default=64)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--ort-threads", type=int, default=1)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--validation-split", default="validation")
    parser.add_argument("--test-split", default="test")
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.eval_interval <= 0:
        parser.error("--steps and --eval-interval must be positive")
    if args.canvas % 32 != 0 or not (32 <= args.canvas <= 512):
        parser.error("--canvas must be a multiple of 32 in [32, 512]")
    if args.torch_threads <= 0 or args.ort_threads <= 0:
        parser.error("thread counts must be positive")
    if args.lr <= 0 or args.weight_decay < 0 or args.clip_grad <= 0:
        parser.error("optimizer hyperparameters must be positive/non-negative")
    return args


def run(args) -> int:
    out_dir = args.output
    if out_dir.exists():
        raise FileExistsError(f"refusing existing output directory {out_dir}")
    if not args.base_checkpoint.is_file():
        raise ValueError(f"base checkpoint not found: {args.base_checkpoint}")
    if not args.manifest.is_file():
        raise ValueError(f"manifest not found: {args.manifest}")
    if not args.dataset_root.is_dir():
        raise ValueError(f"dataset root not found: {args.dataset_root}")
    if not args.package.is_dir():
        raise ValueError(f"package directory not found: {args.package}")

    # --- identity checks before any image decode or optimisation ------------------------
    base_actual_sha = sha256_file(args.base_checkpoint)
    if base_actual_sha != args.base_sha256:
        raise ValueError(
            f"base checkpoint sha256 {base_actual_sha} differs from --base-sha256 {args.base_sha256}"
        )
    manifest_actual_sha = sha256_file(args.manifest)
    if manifest_actual_sha != args.manifest_sha256:
        raise ValueError(
            f"dataset manifest sha256 {manifest_actual_sha} differs from --manifest-sha256 "
            f"{args.manifest_sha256}"
        )
    verify_mod = load_package_verify(args.package)
    package_identity = verify_package_inputs(
        args.package,
        verify_mod,
        args.base_checkpoint,
        args.base_sha256,
        args.canvas,
        args.expect_encoder_sha256,
    )
    data = load_and_validate_manifest(
        args.manifest,
        args.manifest_sha256,
        args.dataset_root,
        args.train_split,
        args.validation_split,
        args.test_split,
    )
    base_inventory = read_safetensors_inventory(args.base_checkpoint)
    base_tensor_names = set(base_inventory["tensors"])
    if base_inventory["tensors"] and len(base_tensor_names) == 0:
        raise ValueError("base checkpoint has no tensors")
    base_arrays = read_neck_checkpoint(args.base_checkpoint, exact_inventory=False)
    declared_encoder = declared_encoder_tensor_shapes()
    missing_encoder = sorted(set(declared_encoder) - base_tensor_names)
    if missing_encoder:
        raise ValueError(f"base checkpoint missing encoder tensor(s): {missing_encoder[:5]}")
    for name, shape in declared_encoder.items():
        info = base_inventory["tensors"][name]
        if info["dtype"] != "F32" or tuple(info["shape"]) != shape:
            raise ValueError(
                f"base encoder tensor {name}: {info['dtype']} {info['shape']} != F32 {shape}"
            )

    # --- exclusive output creation after identity checks -------------------------------
    out_dir.mkdir(parents=True, exist_ok=False)
    tooling = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_device": "cpu",
        "torch_dtype": "float32",
        "torch_num_threads": args.torch_threads,
        "torch_num_interop_threads": 1,
        "torch_deterministic_algorithms": False,
        "onnxruntime": None,
        "encoder_sha256": package_identity["encoder_sha256"],
        "neck_head_sha256": package_identity["neck_head_sha256"],
    }
    import onnx
    import onnxruntime as ort

    sessions, ort_tooling = verify_mod.open_sessions(
        str(args.package), True, args.ort_threads
    )
    tooling["onnx"] = onnx.__version__
    tooling["onnxruntime"] = ort.__version__
    tooling["providers_available"] = ort.get_available_providers()
    tooling["ort"] = ort_tooling
    tooling["ort_options"] = {
        "providers": ["CPUExecutionProvider"],
        "graph_optimization_level": "ORT_DISABLE_ALL",
        "intra_op_num_threads": args.ort_threads,
        "inter_op_num_threads": args.ort_threads,
        "verify_py_open_sessions": "verify.open_sessions(package, disable_optimisation=True, threads)",
    }
    tooling["numpy"] = np.__version__
    tooling["Pillow_used_for_preprocessing"] = False

    torch.set_num_threads(args.torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    features, feature_manifest = extract_features(
        verify_mod, sessions, tooling, data, args.canvas, out_dir
    )
    model = NeckHead(base_arrays, exact_inventory=True)
    if model.parameter_count() != PARAMETER_COUNT:
        raise RuntimeError(f"parameter count {model.parameter_count()} != {PARAMETER_COUNT}")
    parity_report = run_forward_parity(
        model, sessions, tooling, features, data, args.canvas, out_dir
    )
    gradient_report = run_gradient_control(model, args.canvas, out_dir)

    train_entries, validation_entries = prepare_training_data(
        features, data, out_dir, args.canvas
    )
    training_summary = run_training(
        model, base_arrays, train_entries, validation_entries, args, out_dir, feature_manifest
    )

    adapted_arrays = model.canonical_arrays()
    adapted_arrays = validate_neck_arrays(adapted_arrays, exact_inventory=True)
    final_step = args.steps
    weights_path = out_dir / f"weights-step{final_step:06}.safetensors"
    weights_info = write_neck_safetensors(adapted_arrays, weights_path)
    composed_path = out_dir / f"composed-step{final_step:06}.safetensors"
    composition = compose_checkpoint(
        args.base_checkpoint,
        weights_path,
        composed_path,
        expected_base_sha256=args.base_sha256,
        expected_trained_sha256=weights_info["sha256"],
    )
    inherited_names = sorted(set(base_inventory["tensors"]) - set(PARAMETER_NAMES))
    if len(inherited_names) + len(PARAMETER_NAMES) != len(base_inventory["tensors"]):
        raise RuntimeError("base tensor inventory collides with neck tensor names")
    encoder_names = sorted(declared_encoder)
    base_encoder_digest = tensor_set_digest_from_file(args.base_checkpoint, encoder_names)
    composed_encoder_digest = tensor_set_digest_from_file(composed_path, encoder_names)
    base_neck_digest = tensor_set_digest_from_file(args.base_checkpoint, PARAMETER_NAMES)
    adapted_neck_digest = tensor_set_digest_from_file(weights_path, PARAMETER_NAMES)
    composed_neck_digest = tensor_set_digest_from_file(composed_path, PARAMETER_NAMES)
    base_inherited_digest = tensor_set_digest_from_file(args.base_checkpoint, inherited_names)
    composed_inherited_digest = tensor_set_digest_from_file(composed_path, inherited_names)
    frozen_ok = (
        base_encoder_digest == composed_encoder_digest
        and base_inherited_digest == composed_inherited_digest
    )
    if not frozen_ok:
        raise RuntimeError("frozen encoder/inherited tensors are not bitwise unchanged")
    if adapted_neck_digest != composed_neck_digest:
        raise RuntimeError("composed checkpoint neck tensors differ from adapted weights file")
    if composition["substituted_count"] != len(PARAMETER_NAMES):
        raise RuntimeError(
            f"composed checkpoint substituted {composition['substituted_count']} tensors, "
            f"expected {len(PARAMETER_NAMES)}"
        )

    # Per-tensor before/after hashes and deltas (bitwise changes are real updates).
    tensor_changes = {}
    changed_tensors = []
    for name, shape in PARAMETER_SPECS:
        before = base_arrays[name]
        after = adapted_arrays[name]
        before_bytes = np.ascontiguousarray(before, dtype="<f4").tobytes()
        after_bytes = np.ascontiguousarray(after, dtype="<f4").tobytes()
        changed = before_bytes != after_bytes
        if changed:
            changed_tensors.append(name)
        delta = after.astype(np.float64) - before.astype(np.float64)
        tensor_changes[name] = {
            "shape": list(shape),
            "initial_sha256": hashlib.sha256(before_bytes).hexdigest(),
            "final_sha256": hashlib.sha256(after_bytes).hexdigest(),
            "changed": changed,
            "delta_l2": float(np.linalg.norm(delta)),
            "delta_max_abs": float(np.max(np.abs(delta))),
            "final_l2": float(np.linalg.norm(after.astype(np.float64))),
        }
    if len(changed_tensors) != len(PARAMETER_NAMES):
        raise RuntimeError(
            f"expected all 18 neck tensors to change; changed {len(changed_tensors)}: {changed_tensors}"
        )

    # Output propagation check inside PyTorch: base weights vs adapted weights on one
    # declared validation feature. A reverted/ignored update would show zero delta.
    from safetensors.numpy import load_file

    bundle = load_file(str(out_dir / "frozen_features.safetensors"))
    first_val = next(record for record in data["active_records"] if record["split"] == "validation")
    val_id = first_val["id"]
    val_frame = features[val_id]["frame"]
    val_inputs = _case_inputs(
        bundle[f"validation/{val_id}/E"],
        bundle[f"validation/{val_id}/S16"],
        bundle[f"validation/{val_id}/S8"],
        spatial_mask(args.canvas, val_frame.extent[1], val_frame.extent[0], 16),
        spatial_mask(args.canvas, val_frame.extent[1], val_frame.extent[0], 8),
    )
    torch_val = {key: torch.from_numpy(value.copy()) for key, value in val_inputs.items()}
    base_model = NeckHead(base_arrays, exact_inventory=True)
    adapted_model = NeckHead(adapted_arrays, exact_inventory=True)
    with torch.no_grad():
        base_dense, base_raw = base_model.forward_with_dense(
            torch_val["e"], torch_val["s16"], torch_val["s8"], torch_val["mask16"], torch_val["mask8"]
        )
        adapted_dense, adapted_raw = adapted_model.forward_with_dense(
            torch_val["e"], torch_val["s16"], torch_val["s8"], torch_val["mask16"], torch_val["mask8"]
        )
    propagation = {
        "validation_record": val_id,
        "dense_max_abs_delta": float(
            np.max(np.abs(adapted_dense.numpy().astype(np.float64) - base_dense.numpy().astype(np.float64)))
        ),
        "raw_max_abs_delta": float(
            np.max(np.abs(adapted_raw.numpy().astype(np.float64) - base_raw.numpy().astype(np.float64)))
        ),
        "raw_l2_delta": float(
            np.linalg.norm(
                adapted_raw.numpy().astype(np.float64) - base_raw.numpy().astype(np.float64)
            )
        ),
    }
    if propagation["raw_max_abs_delta"] <= 0.0 or propagation["dense_max_abs_delta"] <= 0.0:
        raise RuntimeError("adapted weights produced identical outputs; ignored update suspected")

    receipt = {
        "schema_version": 1,
        "kind": "paramend.external-training-receipt",
        "statement": (
            "External Python/PyTorch training of Paramend's 18 neck/head tensors using frozen "
            "encoder features from Paramend's base ONNX export package. This is NOT a Paramend "
            "Rust TrainingState and contains no fabricated Rust optimizer, scheduler, RNG or "
            "selection state."
        ),
        "external_training": {
            "performed": True,
            "trainer": "PyTorch CPU FP32 autograd + torch.optim.AdamW (external Python)",
            "not_a_rust_training_state": True,
            "rust_training_state_written": False,
            "frozen_encoder_reused": True,
            "frozen_encoder_reimplementation": False,
            "optimizer_state_saved_for_rust": False,
        },
        "source_scripts": {
            "train.py": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))},
            "neck_model.py": {
                "path": str(Path(__file__).resolve().parent / "neck_model.py"),
                "sha256": sha256_file(Path(__file__).resolve().parent / "neck_model.py"),
            },
        },
        "tooling": tooling,
        "package": package_identity,
        "base_checkpoint": {
            "path": str(args.base_checkpoint.resolve()),
            "sha256": base_actual_sha,
            "bytes": args.base_checkpoint.stat().st_size,
            "tensor_count": len(base_tensor_names),
            "encoder_tensor_count": len(declared_encoder),
            "trainable_tensor_count": len(PARAMETER_NAMES),
            "trainable_parameter_count": PARAMETER_COUNT,
            "neck_digest": base_neck_digest,
            "encoder_digest": base_encoder_digest,
            "provenance": package_identity["checkpoint_identity"].get("provenance"),
        },
        "dataset": {
            "dataset_id": data["manifest"]["dataset_id"],
            "manifest_path": str(args.manifest.resolve()),
            "manifest_sha256": manifest_actual_sha,
            "split_counts": data["split_counts"],
            "excluded_split_counts": data["excluded_split_counts"],
            "active_splits": [args.train_split, args.validation_split],
            "sealed_test_records_opened": 0,
            "active_records_extracted": feature_manifest["records_used"],
            "feature_cache": {
                "file": feature_manifest["feature_file"],
                "file_sha256": feature_manifest["feature_file_sha256"],
                "manifest": "feature-cache-manifest.json",
                "manifest_sha256": sha256_file(out_dir / "feature-cache-manifest.json"),
            },
        },
        "objective": {
            "task": "localization",
            "class_agnostic": True,
            "object_weight": 1.0,
            "text_weight": 1.0,
            "size_weight": 1.0,
            "offset_weight": 1.0,
            "focal_alpha": 0.25,
            "focal_gamma": 2.0,
            "smooth_l1_beta": 1.0,
            "positive_radius": 0,
            "target_assignment": (
                "original half-open pixel box -> Frame::forward equivalent canvas fraction "
                "-> grid units (canvas/8) -> centre cell floor clipped to valid extent "
                "[ceil(extent_h/8), ceil(extent_w/8)] -> nearest-cell collision rule"
            ),
            "grid": [args.canvas // 8, args.canvas // 8],
        },
        "optimizer": {
            "name": "AdamW",
            "implementation": "torch.optim.AdamW",
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "schedule": "constant (no scheduler)",
            "global_grad_norm_clip": args.clip_grad,
            "clip_implementation": "torch.nn.utils.clip_grad_norm_(params, max_norm, norm_type=2.0)",
            "batch_size": 1,
            "steps": args.steps,
            "seed": args.seed,
            "torch_num_threads": args.torch_threads,
            "sampling": {
                "method": training_summary["sampling_method"],
                "indices": training_summary["order_indices"],
                "record_ids": training_summary["sample_ids"],
            },
        },
        "initial_tensors": {
            name: {
                "shape": list(PARAMETER_SHAPES[name]),
                "sha256": tensor_changes[name]["initial_sha256"],
            }
            for name in PARAMETER_NAMES
        },
        "final_tensors": {
            name: {
                "shape": list(PARAMETER_SHAPES[name]),
                "sha256": tensor_changes[name]["final_sha256"],
                "changed": tensor_changes[name]["changed"],
                "delta_l2": tensor_changes[name]["delta_l2"],
                "delta_max_abs": tensor_changes[name]["delta_max_abs"],
            }
            for name in PARAMETER_NAMES
        },
        "changed_tensors": changed_tensors,
        "changed_tensor_count": len(changed_tensors),
        "training_summary": {
            "history_path": "training_history.jsonl",
            "history_sha256": training_summary["history_sha256"],
            "elapsed_seconds": training_summary["elapsed_seconds"],
            "grad_norm_summary": training_summary["grad_norm_summary"],
            "update_norm_summary": training_summary["update_norm_summary"],
            "min_changed_tensors_per_step": training_summary["min_changed_tensors_per_step"],
            "last_validation_loss": training_summary["initial_final_validation_loss"]["last"],
        },
        "controls": {
            "forward_parity": {
                "report": "forward_parity.json",
                "sha256": sha256_file(out_dir / "forward_parity.json"),
                "summary": parity_report["summary"],
            },
            "gradient_control": {
                "report": "gradient_check.json",
                "sha256": sha256_file(out_dir / "gradient_check.json"),
                "passed": gradient_report["passed"],
                "parameters_checked": gradient_report["parameters_checked"],
            },
            "output_propagation_base_vs_adapted_pytorch": propagation,
        },
        "frozen_comparison": {
            "declared_encoder_tensor_count": len(encoder_names),
            "base_encoder_digest": base_encoder_digest,
            "composed_encoder_digest": composed_encoder_digest,
            "frozen_encoder_bitwise_unchanged": base_encoder_digest == composed_encoder_digest,
            "inherited_tensor_count": len(inherited_names),
            "base_inherited_digest": base_inherited_digest,
            "composed_inherited_digest": composed_inherited_digest,
            "all_inherited_bitwise_unchanged": base_inherited_digest == composed_inherited_digest,
        },
        "artifacts": {
            "weights": {
                "path": str(weights_path.resolve()),
                "file": weights_path.name,
                "sha256": weights_info["sha256"],
                "bytes": weights_info["bytes"],
                "tensor_count": len(PARAMETER_NAMES),
                "neck_digest": adapted_neck_digest,
                "dtype": "F32",
            },
            "composed": {
                "path": str(composed_path.resolve()),
                "file": composed_path.name,
                "sha256": composition["destination_sha256"],
                "bytes": composition["destination_bytes"],
                "tensor_count": composition["tensors_total"],
                "substituted_count": composition["substituted_count"],
                "inherited_count": composition["inherited_count"],
                "substituted_names": composition["substituted"],
                "metadata": composition["metadata"],
                "neck_digest": composed_neck_digest,
            },
            "feature_cache_manifest": "feature-cache-manifest.json",
            "training_history": "training_history.jsonl",
        },
        "limits": [
            "Not a Paramend Rust TrainingState; no Rust optimizer, scheduler, RNG or selection state is written.",
            "Frozen encoder features are reused from Paramend's base export package encoder.onnx executed by ORT CPU; the encoder was not reimplemented or retrained in PyTorch.",
            "Only the 18 neck/head tensors are trained; all 417 encoder tensors and other inherited base tensors are bitwise unchanged in the composed checkpoint.",
            "Class-agnostic localization objective mirroring the historical detection loss config; no task-quality improvement is claimed by this receipt.",
            "Sealed test records were not opened or used for features, training, selection or evaluation; the dataset is a fixed subset with prior exposure limits documented separately.",
        ],
    }
    receipt_path = out_dir / "external-training-receipt.json"
    write_json_exclusive(receipt_path, receipt)
    print(json.dumps({
        "receipt": str(receipt_path.resolve()),
        "weights": receipt["artifacts"]["weights"],
        "composed": receipt["artifacts"]["composed"],
        "changed_tensor_count": receipt["changed_tensor_count"],
        "frozen_encoder_bitwise_unchanged": receipt["frozen_comparison"]["frozen_encoder_bitwise_unchanged"],
        "parity_passed": parity_report["summary"]["passed"],
        "gradient_control_passed": gradient_report["passed"],
        "last_validation_loss": receipt["training_summary"]["last_validation_loss"],
    }, indent=2))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (NeckCheckpointError, ValueError, RuntimeError, FileExistsError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
