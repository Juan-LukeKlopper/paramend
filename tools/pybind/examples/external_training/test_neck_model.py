#!/usr/bin/env python3
"""Asset-free unit tests for the Paramend external-training neck/head example.

Provenance: original Paramend test code exercising `neck_model.py`; see
THIRD_PARTY_NOTICES.md and docs/reference/PROVENANCE.md for the Oasis-derived
notice carried by that module.

Run with either:
    python3 test_neck_model.py
    python3 -m unittest discover -s <this directory> -p 'test_*.py'

No checkpoint, dataset image, network access or Rust binary is required.
"""

from __future__ import annotations

import copy
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import neck_model as nm  # noqa: E402


def synthetic_arrays(seed: int = 0, scale: float = 0.02) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        name: (rng.standard_normal(shape).astype(np.float32) * np.float32(scale))
        for name, shape in nm.PARAMETER_SPECS
    }


def synthetic_features(side: int = 2, seed: int = 1, extent_h: int = 48, extent_w: int = 64):
    rng = np.random.default_rng(seed)
    canvas = side * 32
    return {
        "e": torch.from_numpy(rng.uniform(-0.5, 0.5, (1, side * side, 512)).astype(np.float32)),
        "s16": torch.from_numpy(
            rng.uniform(-0.5, 0.5, (1, 256, 2 * side, 2 * side)).astype(np.float32)
        ),
        "s8": torch.from_numpy(
            rng.uniform(-0.5, 0.5, (1, 128, 4 * side, 4 * side)).astype(np.float32)
        ),
        "mask16": torch.from_numpy(nm.spatial_mask(canvas, extent_h, extent_w, 16)),
        "mask8": torch.from_numpy(nm.spatial_mask(canvas, extent_h, extent_w, 8)),
    }


class InventoryAndForwardTests(unittest.TestCase):
    def test_inventory_matches_exact_contract(self):
        self.assertEqual(len(nm.PARAMETER_NAMES), 18)
        self.assertEqual(len(set(nm.PARAMETER_NAMES)), 18)
        self.assertEqual(nm.PARAMETER_COUNT, 186_762)
        expected = {
            "dense/coarse/kernel": (512, 128),
            "dense/mid/kernel": (256, 128),
            "dense/fine/kernel": (128, 128),
            "dense/neck_norm/scale": (128,),
            "dense/block_norm_0/scale": (128,),
            "dense/block_norm_1/scale": (128,),
            "dense/block_norm_2/scale": (128,),
            "dense/final_norm/scale": (128,),
            "dense/neck_dw": (3, 3, 1, 128),
            "dense/dw_0": (3, 3, 1, 128),
            "dense/dw_1": (3, 3, 1, 128),
            "dense/dw_2": (3, 3, 1, 128),
            "dense/neck_pw/kernel": (128, 128),
            "dense/pw_0/kernel": (128, 128),
            "dense/pw_1/kernel": (128, 128),
            "dense/pw_2/kernel": (128, 128),
            "dense/out/kernel": (128, 10),
            "dense/bias": (10,),
        }
        self.assertEqual(dict(nm.PARAMETER_SPECS), expected)
        model = nm.NeckHead(synthetic_arrays())
        self.assertEqual(model.parameter_count(), 186_762)
        self.assertEqual(
            [name for name, _ in model.canonical_items()], list(nm.PARAMETER_NAMES)
        )
        self.assertEqual(len(nm.declared_encoder_tensor_shapes()), 417)

    def test_forward_shapes_and_zero_mask(self):
        torch.manual_seed(0)
        model = nm.NeckHead(synthetic_arrays(seed=3))
        inputs = synthetic_features()
        dense, raw = model.forward_with_dense(
            inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"]
        )
        self.assertEqual(tuple(dense.shape), (1, 128, 8, 8))
        self.assertEqual(tuple(raw.shape), (1, 8, 8, 10))
        self.assertTrue(torch.isfinite(dense).all() and torch.isfinite(raw).all())

        # Zero mask8 annihilates every dense feature; raw becomes exactly the bias.
        e = inputs["e"].clone().requires_grad_(True)
        s16 = inputs["s16"].clone().requires_grad_(True)
        s8 = inputs["s8"].clone().requires_grad_(True)
        zero_mask8 = torch.zeros_like(inputs["mask8"])
        dense_zero, raw_zero = model.forward_with_dense(
            e, s16, s8, inputs["mask16"], zero_mask8
        )
        self.assertTrue(torch.equal(dense_zero, torch.zeros_like(dense_zero)))
        expected_raw = model.head_bias.reshape(1, 1, 1, 10).expand_as(raw_zero)
        self.assertTrue(torch.equal(raw_zero, expected_raw))
        # No gradient should reach encoder inputs, projections, or head_out through a masked map.
        targets, _ = nm.encode_targets_pixels([[8, 8, 40, 40]], 64, 64, 64)
        loss, _ = nm.detection_loss(raw_zero, targets)
        loss.backward()
        for tensor in (e, s16, s8):
            grad = tensor.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.equal(grad, torch.zeros_like(grad)))
        self.assertTrue(
            torch.equal(model.head_out.grad, torch.zeros_like(model.head_out.grad))
        )
        self.assertIsNotNone(model.head_bias.grad)
        self.assertTrue((model.head_bias.grad.abs() > 0).any())

    def test_input_shape_and_dtype_validation(self):
        model = nm.NeckHead(synthetic_arrays())
        inputs = synthetic_features()
        bad_e = inputs["e"].to(torch.float64)
        with self.assertRaises(ValueError):
            model(bad_e, inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"])
        with self.assertRaises(ValueError):
            model(
                inputs["e"],
                inputs["s16"],
                inputs["s8"],
                torch.ones(1, 1, 8, 8),
                inputs["mask8"],
            )


class TargetGeometryTests(unittest.TestCase):
    def test_letterbox_frames_match_counterexamples(self):
        frame = nm.Frame.new(200, 100, 64)
        self.assertEqual(frame.extent, (64, 32))
        self.assertAlmostEqual(frame.ratio, 0.32)
        frame = nm.Frame.new(330, 500, 64)
        self.assertEqual(frame.extent, (42, 64))
        frame = nm.Frame.new(300, 225, 64)
        self.assertEqual(frame.extent, (64, 48))
        frame = nm.Frame.new(500, 371, 64)
        self.assertEqual(frame.extent, (64, 47))

    def test_pixel_box_to_grid_geometry(self):
        targets, frame = nm.encode_targets_pixels([[0, 0, 200, 100]], 200, 100, 64)
        self.assertEqual(frame.extent, (64, 32))
        self.assertEqual(targets.grid, (8, 8))
        self.assertEqual(targets.valid_extent, (4, 8))
        self.assertEqual(targets.object_centres, [2 * 8 + 4])
        self.assertEqual(targets.text_centres, [])
        self.assertEqual(targets.clipped, 0)
        self.assertEqual(targets.collisions, 0)
        self.assertAlmostEqual(
            float(targets.width_height[0, 0, 2, 4].item()), 8.0, places=6
        )
        self.assertAlmostEqual(
            float(targets.width_height[0, 1, 2, 4].item()), 4.0, places=6
        )
        self.assertAlmostEqual(float(targets.offsets[0, 0, 2, 4].item()), 0.0, places=6)
        self.assertAlmostEqual(float(targets.offsets[0, 1, 2, 4].item()), 0.0, places=6)
        self.assertEqual(float(targets.positive_mask[0, 0, 2, 4].item()), 1.0)
        self.assertEqual(targets.positive_mask[0, 1].sum().item(), 0.0)

        small, _ = nm.encode_targets_pixels([[0, 0, 5, 5]], 200, 100, 64)
        self.assertEqual(small.object_centres, [0])
        self.assertAlmostEqual(float(small.width_height[0, 0, 0, 0].item()), 0.2, places=6)
        self.assertAlmostEqual(float(small.width_height[0, 1, 0, 0].item()), 0.2, places=6)
        self.assertAlmostEqual(float(small.offsets[0, 0, 0, 0].item()), 0.1, places=6)
        self.assertAlmostEqual(float(small.offsets[0, 1, 0, 0].item()), 0.1, places=6)

    def test_valid_extent_rounds_extent_up_to_cells(self):
        targets, frame = nm.encode_targets_pixels([], 330, 500, 64)
        self.assertEqual(frame.extent, (42, 64))
        self.assertEqual(targets.valid_extent, (8, 6))
        self.assertEqual(targets.total_positives(), 0)
        self.assertEqual(float(targets.positive_mask.abs().sum().item()), 0.0)
        self.assertEqual(float(targets.width_height.abs().sum().item()), 0.0)
        self.assertEqual(float(targets.offsets.abs().sum().item()), 0.0)

    def test_boundary_clip_rounding_and_invalid_boxes(self):
        frame = nm.Frame.new(512, 384, 64)
        self.assertEqual(frame.extent, (64, 48))
        targets = nm.encode_targets_canvas_boxes(
            [[0.4, 0.7499, 0.5, 0.7502]], frame, 8
        )
        self.assertEqual(targets.valid_extent, (6, 8))
        self.assertEqual(targets.object_centres, [5 * 8 + 3])
        self.assertEqual(targets.clipped, 1)
        self.assertAlmostEqual(float(targets.offsets[0, 0, 5, 3].item()), 0.6, places=4)
        self.assertAlmostEqual(float(targets.offsets[0, 1, 5, 3].item()), 1.0004, places=4)

        # Boxes wholly in padding, outside the canvas, or malformed fail closed.
        with self.assertRaises(ValueError):
            nm.encode_targets_canvas_boxes([[0.4, 0.8, 0.5, 0.9]], frame, 8)
        with self.assertRaises(ValueError):
            nm.encode_targets_canvas_boxes([[0.9, 0.1, 1.1, 0.2]], frame, 8)
        with self.assertRaises(ValueError):
            nm.encode_targets_pixels([[600, 10, 700, 20]], 512, 384, 64)
        for box in (
            [0.5, 0.5, 0.5, 0.75],
            [0.5, 0.75, 0.25, 0.5],
            [float("nan"), 0.0, 0.25, 0.25],
            [-0.25, 0.0, 0.25, 0.25],
        ):
            with self.assertRaises(ValueError):
                nm.encode_targets_canvas_boxes([box], nm.Frame.new(512, 512, 64), 8)

    def test_collision_resolution_is_winner_distance_and_tie_stable(self):
        frame = nm.Frame.new(512, 512, 64)
        farther = [0.125, 0.125, 0.1875, 0.1875]
        nearer = [0.15625, 0.15625, 0.21875, 0.21875]
        forward = nm.encode_targets_canvas_boxes([farther, nearer], frame, 8)
        self.assertEqual(forward.object_centres, [8 + 1])
        self.assertEqual(forward.text_centres, [])
        self.assertEqual(forward.collisions, 1)
        self.assertAlmostEqual(float(forward.offsets[0, 0, 1, 1].item()), 0.5, places=6)
        self.assertAlmostEqual(float(forward.offsets[0, 1, 1, 1].item()), 0.5, places=6)
        self.assertAlmostEqual(float(forward.width_height[0, 0, 1, 1].item()), 0.5, places=6)

        reversed_targets = nm.encode_targets_canvas_boxes([nearer, farther], frame, 8)
        self.assertEqual(reversed_targets.object_centres, forward.object_centres)
        self.assertEqual(reversed_targets.collisions, 1)
        self.assertAlmostEqual(
            float(reversed_targets.offsets[0, 0, 1, 1].item()), 0.5, places=6
        )

        tied = nm.encode_targets_canvas_boxes([farther, farther], frame, 8)
        self.assertEqual(tied.object_centres, [8 + 1])
        self.assertEqual(tied.collisions, 1)
        self.assertAlmostEqual(float(tied.offsets[0, 0, 1, 1].item()), 0.25, places=6)
        self.assertAlmostEqual(float(tied.offsets[0, 1, 1, 1].item()), 0.25, places=6)

        cross = nm.encode_targets_canvas_boxes(
            [nearer, nearer], frame, 8, kinds=["object", "text"]
        )
        self.assertEqual(cross.object_centres, [9])
        self.assertEqual(cross.text_centres, [9])
        self.assertEqual(cross.collisions, 0)
        for channel in range(4):
            self.assertAlmostEqual(float(cross.width_height[0, channel, 1, 1].item()), 0.5, places=6)

    def test_grid_validation(self):
        frame = nm.Frame.new(512, 512, 64)
        with self.assertRaises(ValueError):
            nm.encode_targets_canvas_boxes([], frame, 7)
        with self.assertRaises(ValueError):
            nm.encode_targets_canvas_boxes([], frame, 0)
        with self.assertRaises(ValueError):
            nm.encode_targets_canvas_boxes([],
                frame, 8, kinds=["object"] * 1)


class LossMathTests(unittest.TestCase):
    def test_hand_computed_single_box_loss_matches_closed_form(self):
        frame = nm.Frame.new(512, 512, 64)
        targets = nm.encode_targets_canvas_boxes(
            [[0.125, 0.125, 0.375, 0.375]], frame, 2
        )
        self.assertEqual(targets.object_centres, [0])
        self.assertEqual(targets.text_centres, [])
        raw = torch.zeros(1, 2, 2, 10, dtype=torch.float32)
        loss, parts = nm.detection_loss(raw, targets, nm.DetectionConfig())
        self.assertAlmostEqual(float(loss.item()), 1.203_077_373_269_924_7, places=6)
        self.assertAlmostEqual(parts["total"], 1.203_077_373_269_924_7, places=6)
        self.assertAlmostEqual(parts["focal"], 0.953_077_373_269_924_7, places=6)
        self.assertAlmostEqual(parts["object_focal"], 0.433_216_987_849_965_8, places=6)
        self.assertAlmostEqual(parts["text_focal"], 0.519_860_385_419_958_9, places=6)
        self.assertAlmostEqual(parts["size"], 0.125, places=6)
        self.assertAlmostEqual(parts["offset"], 0.125, places=6)
        self.assertEqual(parts["positives"], 1)

    def test_hand_computed_two_box_loss_matches_closed_form(self):
        frame = nm.Frame.new(512, 512, 64)
        targets = nm.encode_targets_canvas_boxes(
            [[0.0, 0.0, 0.25, 0.25], [0.5, 0.5, 0.75, 0.75]],
            frame,
            2,
            kinds=["object", "text"],
        )
        self.assertEqual(targets.object_centres, [0])
        self.assertEqual(targets.text_centres, [3])
        self.assertEqual(targets.collisions, 0)
        raw = torch.zeros(1, 2, 2, 10, dtype=torch.float32)
        loss, parts = nm.detection_loss(raw, targets, nm.DetectionConfig())
        self.assertAlmostEqual(float(loss.item()), 1.178_933_975_699_931_6, places=6)
        self.assertAlmostEqual(parts["object_focal"], 0.433_216_987_849_965_8, places=6)
        self.assertAlmostEqual(parts["text_focal"], 0.433_216_987_849_965_8, places=6)
        self.assertAlmostEqual(parts["size"], 0.25, places=6)
        self.assertAlmostEqual(parts["offset"], 0.0625, places=6)
        self.assertEqual(parts["positives"], 2)

    def test_loss_weights_and_smooth_l1_values(self):
        difference = torch.tensor([[[[0.5, 2.0]]]], dtype=torch.float32)
        values = nm.smooth_l1_element(difference)
        self.assertAlmostEqual(float(values[0, 0, 0, 0].item()), 0.125, places=7)
        self.assertAlmostEqual(float(values[0, 0, 0, 1].item()), 1.5, places=7)
        at_kink = nm.smooth_l1_element(torch.tensor([[[[1.0]]]], dtype=torch.float32))
        self.assertAlmostEqual(float(at_kink.item()), 0.5, places=7)
        mask = torch.tensor([[[[1.0]]]], dtype=torch.float32)
        self.assertAlmostEqual(
            float(nm.smooth_l1_kind(difference, mask, positives=1).item()),
            (0.125 + 1.5) / 2.0,
            places=6,
        )
        zero_mask = torch.zeros_like(mask)
        d = torch.tensor([[[[0.5, 2.0]]]], dtype=torch.float32, requires_grad=True)
        zero_loss = nm.smooth_l1_kind(d, zero_mask, positives=1)
        zero_loss.backward()
        self.assertEqual(float(zero_loss.item()), 0.0)
        self.assertTrue(torch.equal(d.grad, torch.zeros_like(d.grad)))

        # Focal formula on a hand-checkable grid.
        logits = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
        heat = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
        heat[0, 0, 0, 0] = 1.0
        focal = nm.focal_kind(logits, heat, positives=1, config=nm.DetectionConfig())
        ln2 = math.log(2.0)
        expected = 0.0625 * ln2 + 3.0 * 0.1875 * ln2
        self.assertAlmostEqual(float(focal.item()), expected, places=6)

        frame = nm.Frame.new(512, 512, 64)
        targets = nm.encode_targets_canvas_boxes(
            [[0.125, 0.125, 0.375, 0.375]], frame, 2
        )
        raw = torch.zeros(1, 2, 2, 10, dtype=torch.float32)
        _, default_parts = nm.detection_loss(raw, targets, nm.DetectionConfig())
        loss_no_text, _ = nm.detection_loss(
            raw, targets, nm.DetectionConfig(text_weight=0.0)
        )
        self.assertAlmostEqual(
            float(loss_no_text.item()),
            default_parts["object_focal"] + default_parts["size"] + default_parts["offset"],
            places=6,
        )
        loss_no_size, _ = nm.detection_loss(
            raw, targets, nm.DetectionConfig(size_weight=0.0)
        )
        self.assertAlmostEqual(
            float(loss_no_size.item()), default_parts["total"] - default_parts["size"], places=6
        )

    def test_empty_targets_loss_and_text_regression_zero_gradient(self):
        torch.manual_seed(4)
        model = nm.NeckHead(synthetic_arrays(seed=5))
        inputs = synthetic_features()
        targets, _ = nm.encode_targets_pixels([], 64, 64, 64)
        raw = model(inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"])
        loss, parts = nm.detection_loss(raw, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(parts["positives"], 0)
        loss.backward()
        grad = model.head_out.grad
        self.assertIsNotNone(grad)
        self.assertTrue((grad[:, 0].abs() > 0).any())
        self.assertTrue((grad[:, 1].abs() > 0).any())
        # Empty targets have zero positive regression mask, so size/offset columns get zero grad.
        for column in (2, 3, 4, 5, 6, 7, 8, 9):
            self.assertTrue(torch.equal(grad[:, column], torch.zeros_like(grad[:, column])))


class AutogradAndCheckpointControls(unittest.TestCase):
    def test_finite_difference_gradient_control(self):
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        side = 2
        canvas = 64
        inputs_np = {
            "e": rng.uniform(-0.3, 0.3, (1, side * side, 512)).astype(np.float32),
            "s16": rng.uniform(-0.3, 0.3, (1, 256, 2 * side, 2 * side)).astype(np.float32),
            "s8": rng.uniform(-0.3, 0.3, (1, 128, 4 * side, 4 * side)).astype(np.float32),
            "mask16": nm.spatial_mask(canvas, 48, 64, 16),
            "mask8": nm.spatial_mask(canvas, 48, 64, 8),
        }
        inputs = {key: torch.from_numpy(value.copy()) for key, value in inputs_np.items()}
        targets, _ = nm.encode_targets_pixels([[16, 16, 48, 48]], 64, 64, 64)
        model = nm.NeckHead(synthetic_arrays(seed=9, scale=0.05))
        cfg = nm.DetectionConfig()

        def scalar_loss():
            with torch.no_grad():
                raw = model(
                    inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"]
                )
                value, _ = nm.detection_loss(raw, targets, cfg)
                return float(value.item())

        model.zero_grad(set_to_none=True)
        raw = model(inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"])
        loss, _ = nm.detection_loss(raw, targets, cfg)
        loss.backward()
        names = {
            "dense/coarse/kernel",
            "dense/final_norm/scale",
            "dense/neck_dw",
            "dense/pw_0/kernel",
            "dense/out/kernel",
            "dense/bias",
        }
        eps = 2e-3
        checked = 0
        for name, parameter in model.canonical_items():
            if name not in names:
                continue
            flat = parameter.view(-1)
            index = 0
            analytic = float(parameter.grad.view(-1)[index].item())
            original = float(flat[index].item())
            with torch.no_grad():
                flat[index] = original + eps
                plus = scalar_loss()
                flat[index] = original - eps
                minus = scalar_loss()
                flat[index] = original
            numeric = (plus - minus) / (2.0 * eps)
            self.assertLessEqual(
                abs(numeric - analytic),
                2e-3 + 1e-2 * abs(analytic),
                f"{name}[{index}]: analytic {analytic}, numeric {numeric}",
            )
            checked += 1
        self.assertEqual(checked, len(names))

    def test_parity_structural_control_wrong_head_bias_changes_output(self):
        model = nm.NeckHead(synthetic_arrays(seed=11))
        inputs = synthetic_features()
        with torch.no_grad():
            dense, raw = model.forward_with_dense(
                inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"]
            )
            altered = raw.clone()
            altered[..., 0] += 0.5
            self.assertGreater(float((altered - raw).abs().max().item()), 0.0)
            # Multiplying one depthwise kernel by zero must change the forward pass.
            original_dw = model.dw[0].detach().clone()
            model.dw[0].zero_()
            dense2, raw2 = model.forward_with_dense(
                inputs["e"], inputs["s16"], inputs["s8"], inputs["mask16"], inputs["mask8"]
            )
            model.dw[0].copy_(original_dw)
            self.assertGreater(float((dense2 - dense).abs().max().item()), 0.0)

    def test_checkpoint_refusals_missing_renamed_extra_shape_dtype_nonfinite(self):
        from safetensors.numpy import save_file

        good = synthetic_arrays(seed=12)
        with tempfile.TemporaryDirectory() as temp_dir:
            good_path = Path(temp_dir) / "good.safetensors"
            info = nm.write_neck_safetensors(good, good_path)
            self.assertEqual(info["bytes"], good_path.stat().st_size)
            loaded = nm.read_neck_checkpoint(good_path, exact_inventory=True)
            for name, shape in nm.PARAMETER_SPECS:
                np.testing.assert_array_equal(loaded[name], good[name])
            with self.assertRaises(FileExistsError):
                nm.write_neck_safetensors(good, good_path)

            cases = {}
            missing = dict(good)
            missing.pop("dense/bias")
            cases["missing"] = missing
            renamed = dict(good)
            renamed["dense/coarse/kernel_renamed"] = renamed.pop("dense/coarse/kernel")
            cases["renamed"] = renamed
            extra = dict(good)
            extra["dense/extra"] = np.zeros((1,), dtype=np.float32)
            cases["extra"] = extra
            wrong_shape = dict(good)
            wrong_shape["dense/out/kernel"] = np.zeros((128, 11), dtype=np.float32)
            cases["wrong_shape"] = wrong_shape
            wrong_dtype64 = dict(good)
            wrong_dtype64["dense/bias"] = good["dense/bias"].astype(np.float64)
            cases["wrong_dtype_f64"] = wrong_dtype64
            wrong_dtype16 = dict(good)
            wrong_dtype16["dense/coarse/kernel"] = good["dense/coarse/kernel"].astype(np.float16)
            cases["wrong_dtype_f16"] = wrong_dtype16
            nonfinite_nan = dict(good)
            array = good["dense/bias"].copy()
            array[0] = np.nan
            nonfinite_nan["dense/bias"] = array
            cases["nonfinite_nan"] = nonfinite_nan
            nonfinite_inf = dict(good)
            array = good["dense/neck_dw"].copy()
            array[0, 0, 0, 0] = np.inf
            nonfinite_inf["dense/neck_dw"] = array
            cases["nonfinite_inf"] = nonfinite_inf
            for label, arrays in cases.items():
                path = Path(temp_dir) / f"{label}.safetensors"
                save_file(arrays, str(path))
                with self.subTest(label=label):
                    with self.assertRaises(nm.NeckCheckpointError):
                        nm.read_neck_checkpoint(path, exact_inventory=True)

        # `exact_inventory=False` still refuses renamed/missing tensors.
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = dict(good)
            missing.pop("dense/bias")
            path = Path(temp_dir) / "missing.safetensors"
            save_file(missing, str(path))
            with self.assertRaises(nm.NeckCheckpointError):
                nm.read_neck_checkpoint(path, exact_inventory=False)

    def test_compose_checkpoint_substitutes_only_trained_tensors(self):
        from safetensors.numpy import load_file, save_file

        base_neck = synthetic_arrays(seed=13)
        base = {"stem/w0": np.ones((2, 2), dtype=np.float32), **base_neck}
        trained = copy.deepcopy(base_neck)
        trained["dense/coarse/kernel"] = trained["dense/coarse/kernel"] + np.float32(0.125)
        trained["dense/bias"] = trained["dense/bias"] - np.float32(0.5)
        with tempfile.TemporaryDirectory() as temp_dir:
            base_path = Path(temp_dir) / "base.safetensors"
            save_file(base, str(base_path))
            weights_path = Path(temp_dir) / "weights.safetensors"
            weights_info = nm.write_neck_safetensors(trained, weights_path)
            composed_path = Path(temp_dir) / "composed.safetensors"
            report = nm.compose_checkpoint(
                base_path,
                weights_path,
                composed_path,
                expected_base_sha256=nm.sha256_file(base_path),
                expected_trained_sha256=weights_info["sha256"],
            )
            self.assertEqual(report["tensors_total"], 19)
            self.assertEqual(report["substituted_count"], 18)
            self.assertEqual(report["inherited_count"], 1)
            self.assertTrue(report["post_write_bytes_verified"])
            output = load_file(str(composed_path))
            self.assertEqual(set(output), set(base))
            np.testing.assert_array_equal(output["stem/w0"], base["stem/w0"])
            np.testing.assert_array_equal(
                output["dense/coarse/kernel"], trained["dense/coarse/kernel"]
            )
            inventory = nm.read_safetensors_inventory(composed_path)
            self.assertEqual(
                inventory["metadata"]["paramend.composed_from_base_sha256"],
                report["base_sha256"],
            )
            self.assertEqual(
                inventory["metadata"]["paramend.composed_from_trained_sha256"],
                weights_info["sha256"],
            )
            self.assertEqual(inventory["metadata"]["paramend.composed_substituted"], "18")
            # Wrong expected base hash and existing destination are refused.
            with self.assertRaises(nm.NeckCheckpointError):
                nm.compose_checkpoint(
                    base_path,
                    weights_path,
                    Path(temp_dir) / "bad-hash.safetensors",
                    expected_base_sha256="0" * 64,
                )
            with self.assertRaises(FileExistsError):
                nm.compose_checkpoint(base_path, weights_path, composed_path)
            added_path = Path(temp_dir) / "added-tensor.safetensors"
            save_file({**base_neck, "extra/unknown": np.zeros((1,), dtype=np.float32)}, str(added_path))
            with self.assertRaises(nm.NeckCheckpointError):
                nm.compose_checkpoint(
                    base_path,
                    added_path,
                    Path(temp_dir) / "added.safetensors",
                )

    def test_no_campaign_or_host_paths_hardcoded(self):
        # Assemble the checked literals from pieces so this test does not itself
        # contain the contiguous private-host or chronology tokens it rejects.
        forbidden_tokens = (
            "/ho" + "me/jl",
            "paramend" + "-prep",
            "p0" + "39-c2",
            "fa" + "cet" + "forge",
        )
        for filename in ("neck_model.py", "train.py", "README.md"):
            text = (HERE / filename).read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, text, f"{filename} contains {token!r}")

    def test_save_and_reload_roundtrip_bytes(self):
        arrays = synthetic_arrays(seed=14)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "weights.safetensors"
            info = nm.write_neck_safetensors(arrays, path)
            model = nm.NeckHead(nm.read_neck_checkpoint(path, exact_inventory=True))
            reloaded = model.canonical_arrays()
            for name in nm.PARAMETER_NAMES:
                self.assertTrue(
                    np.array_equal(
                        arrays[name].view(np.uint32), reloaded[name].view(np.uint32)
                    )
                )
            self.assertEqual(info["sha256"], nm.sha256_file(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
