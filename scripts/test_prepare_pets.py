#!/usr/bin/env python3
"""Deterministic checks for the public Oxford-IIIT Pet selection rule.

No dataset archive is opened and no image or sample is fetched or inspected. The checks use
synthetic identifiers only and compare against an independently calculated digest order.

Run: python3 scripts/test_prepare_pets.py
Exit: 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import hashlib
import io
import tempfile
import zlib
from unittest.mock import patch
import importlib.util
import pathlib
import random
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name: str, relative: str):
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f"required module absent: {relative}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pets = load("prepare_pets", "scripts/prepare_pets.py")


class PetSelectionTests(unittest.TestCase):
    def test_selection_key_is_sha256_of_utf8_prefix_and_id(self):
        self.assertEqual(pets.SELECTION_PREFIX, "paramend-pets-selection-v2:")
        for sample_id in ("sample_000", "boston_bull_1", "synthetic-identifier"):
            expected = hashlib.sha256(
                ("paramend-pets-selection-v2:" + sample_id).encode("utf-8")
            ).hexdigest()
            self.assertEqual(pets.selection_key(sample_id), expected)

    def test_order_is_repeatable_under_shuffled_input_and_matches_independent_sort(self):
        ids = [f"synthetic_{index:04d}" for index in range(200)]
        trainval_lines = [f"{sample_id} 1 1 1" for sample_id in ids]
        independent = sorted(
            ids,
            key=lambda sample_id: hashlib.sha256(
                b"paramend-pets-selection-v2:" + sample_id.encode("utf-8")
            ).digest(),
        )
        rng = random.Random(20261221)
        for _ in range(5):
            shuffled = list(trainval_lines)
            rng.shuffle(shuffled)
            # Blank lines are ignored and trailing columns do not change sample identity.
            text = "\n".join(shuffled[:40] + ["", "   "] + shuffled[40:]) + "\n"
            self.assertEqual(pets.ordered_names(text), independent)
        # The full digest order is a permutation of the same identifiers.
        self.assertEqual(sorted(independent), sorted(ids))

    def test_identity_and_split_boundaries(self):
        self.assertEqual(pets.DATASET_ID, "oxford-iiit-pet-heads-subset-v2")
        self.assertEqual(pets.SUBSET_COUNT, 160)
        splits = [pets.split_for_index(index) for index in range(pets.SUBSET_COUNT)]
        self.assertEqual(splits.count("train"), 96)
        self.assertEqual(splits.count("validation"), 32)
        self.assertEqual(splits.count("test"), 32)
        self.assertEqual(pets.split_for_index(0), "train")
        self.assertEqual(pets.split_for_index(95), "train")
        self.assertEqual(pets.split_for_index(96), "validation")
        self.assertEqual(pets.split_for_index(127), "validation")
        self.assertEqual(pets.split_for_index(128), "test")
        self.assertEqual(pets.split_for_index(159), "test")
        with self.assertRaises(ValueError):
            pets.split_for_index(160)
        with self.assertRaises(ValueError):
            pets.split_for_index(-1)

    def test_preparation_record_documents_the_exact_input_bytes(self):
        description = pets.selection_description()
        self.assertIn("paramend-pets-selection-v2:", description)
        self.assertIn("UTF-8", description)
        self.assertIn("SHA-256", description)
        self.assertIn("trainval sample_id", description)


class PngTests(unittest.TestCase):
    def test_source_mismatch_never_runs_builder(self):
        with tempfile.TemporaryDirectory() as td, patch.object(pets.subprocess, "run") as run:
            path = pathlib.Path(td) / pets.ENCODER
            path.write_bytes(b"wrong source")
            with self.assertRaisesRegex(ValueError, "archive SHA-256 mismatch"):
                pets.build_encoder(path, pathlib.Path(td))
            run.assert_not_called()

    def test_preserves_filtered_pixels_and_profile(self):
        image = pets.Image.frombytes("RGB", (200, 200), random.Random(42).randbytes(120000))
        image.info["icc_profile"] = b"profile" * 32
        original = pets.canonical_png(image, None)
        self.assertGreater(original.count(b"IDAT"), 1)

        def compress(command, input, **kwargs):
            kind = command[1]
            compressor = zlib.compressobj(memLevel=9, strategy=zlib.Z_FILTERED)
            body = (compressor.compress(input) + compressor.flush()
                    if kind == "pixels" else zlib.compress(input))
            return pets.subprocess.CompletedProcess(command, 0, stdout=body)

        with patch.object(pets.subprocess, "run", side_effect=compress):
            encoded = pets.canonical_png(image, "test-filter")
        with pets.Image.open(io.BytesIO(encoded)) as decoded:
            self.assertEqual(image.tobytes(), decoded.tobytes())
            self.assertEqual(image.info["icc_profile"], decoded.info["icc_profile"])

    def test_wrong_compressed_contents_are_refused(self):
        with patch.object(pets.subprocess, "run") as run:
            run.return_value.stdout = zlib.compress(b"other data")
            with self.assertRaisesRegex(ValueError, "round-trip failed"):
                pets.canonical_png(pets.Image.new("RGB", (2, 2)), "test-filter")


if __name__ == "__main__":
    unittest.main(verbosity=2)
