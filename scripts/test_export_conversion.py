#!/usr/bin/env python3
"""Stdlib tests for Conv1D transpose, QKV order, and the weight manifest."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_weights
import weight_format


def _torch():
    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("torch is not installed")
    return torch


class ConversionTests(unittest.TestCase):
    def test_fnv1a32_known_vector(self):
        self.assertEqual(weight_format.fnv1a32(b"a"), 0xE40C292C)

    def test_transpose_detects_a_non_symmetric_matrix(self):
        # [in=2, out=3]. Row 0 is not a permutation of row 1.
        original = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
        converted = weight_format.conv1d_to_linear_lists(original)
        self.assertEqual(converted, [
            [1.0, 4.0],
            [2.0, 5.0],
            [3.0, 6.0],
        ])
        self.assertNotEqual(converted, original)
        self.assertEqual(converted[1][0], original[0][1])
        self.assertNotEqual(converted[0][1], original[0][1])

    def test_qkv_split_keeps_huggingface_order(self):
        hidden = 2
        # Columns [0:2] are Q, [2:4] are K, [4:6] are V. The matrix is not symmetric.
        weight = [
            [1.0, 2.0, 10.0, 20.0, 100.0, 200.0],
            [3.0, 4.0, 30.0, 40.0, 300.0, 400.0],
        ]
        bias = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        query, key, value, query_bias, key_bias, value_bias = weight_format.split_qkv_lists(
            weight, bias, hidden
        )
        self.assertEqual(query, [[1.0, 3.0], [2.0, 4.0]])
        self.assertEqual(key, [[10.0, 30.0], [20.0, 40.0]])
        self.assertEqual(value, [[100.0, 300.0], [200.0, 400.0]])
        self.assertEqual(query_bias, [0.0, 1.0])
        self.assertEqual(key_bias, [2.0, 3.0])
        self.assertEqual(value_bias, [4.0, 5.0])
        # A forgotten transpose would leave query[0][1] == weight[0][1] == 2.
        self.assertEqual(query[0][1], weight[1][0])
        self.assertNotEqual(query[0][1], weight[0][1])

    def test_gpt2_small_unique_parameter_count(self):
        config = weight_format.gpt2_small_config()
        specs = list(weight_format.iter_weight_specs(config))
        self.assertEqual(len(specs), 196)
        self.assertEqual(specs[0][0], "wte")
        self.assertEqual(specs[0][1], (50257, 768))
        self.assertEqual(specs[1][1], (1024, 768))
        self.assertEqual(weight_format.block_weight_name(0, "q.weight"), "block.00.q.weight")
        self.assertEqual(specs[-1][0], "block.11.proj.bias")
        self.assertEqual(weight_format.parameter_count(config), 124439808)
        self.assertNotIn("lm_head.weight", [name for name, _shape in specs])

    def test_round_trip_manifest_matches_values(self):
        config = weight_format.tiny_config()
        tensors = weight_format.tiny_tensors(config)
        with tempfile.TemporaryDirectory() as directory:
            summary = weight_format.write_weight_directory(
                directory, config, tensors, "synthetic", "none"
            )
            self.assertEqual(summary["parameter_count"], 392)
            self.assertEqual(summary["tensor_count"], 36)
            manifest = Path(directory, "manifest.txt").read_text(encoding="utf-8")
            self.assertIn("format gpt2-weights", manifest)
            self.assertIn("layer_norm_eps_bits 3727c5ac", manifest)
            self.assertTrue(manifest.strip().endswith("end"))
            payload = Path(directory, "weights.bin").read_bytes()
            self.assertEqual(len(payload), summary["weight_bytes"])
            self.assertEqual(len(payload), 392 * 4)

    def test_byte_payloads_match_the_value_list(self):
        config = weight_format.tiny_config()
        as_lists = weight_format.tiny_tensors(config)
        as_bytes = [
            (name, shape, weight_format.pack_f32(values))
            for name, shape, values in as_lists
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lists = weight_format.write_weight_directory(
                root / "lists", config, as_lists, "synthetic", "none"
            )
            raw = weight_format.write_weight_directory(
                root / "bytes", config, as_bytes, "synthetic", "none"
            )
            self.assertEqual(raw["parameter_count"], lists["parameter_count"])
            self.assertEqual(
                (root / "bytes" / "weights.bin").read_bytes(),
                (root / "lists" / "weights.bin").read_bytes(),
            )
            self.assertEqual(
                (root / "bytes" / "samples.txt").read_text(encoding="utf-8"),
                (root / "lists" / "samples.txt").read_text(encoding="utf-8"),
            )

    def test_tied_embeddings_accept_shared_storage(self):
        torch = _torch()
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        export_weights.validate_tied_lm_head(torch, weight, weight)
        self.assertEqual(weight.data_ptr(), weight.data_ptr())

    def test_tied_embeddings_accept_identical_separate_storage(self):
        torch = _torch()
        original = torch.tensor([[1.0, 2.0], [3.0, 5.0]])
        copy = original.clone()
        self.assertFalse(original.data_ptr() == copy.data_ptr())
        self.assertTrue(torch.equal(original, copy))
        export_weights.validate_tied_lm_head(torch, original, copy)
        self.assertTrue(torch.equal(original, torch.tensor([[1.0, 2.0], [3.0, 5.0]])))

    def test_tied_embeddings_reject_different_values(self):
        torch = _torch()
        original = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        other = original.clone()
        other[0, 1] = 9.0
        with self.assertRaises(SystemExit) as caught:
            export_weights.validate_tied_lm_head(torch, original, other)
        self.assertIn("values differ", str(caught.exception))
        self.assertEqual(float(original[0, 1]), 2.0)

    def test_tied_embeddings_reject_bad_shapes(self):
        torch = _torch()
        with self.assertRaises(SystemExit) as caught:
            export_weights.validate_tied_lm_head(torch, torch.zeros(4, 3), torch.zeros(3, 4))
        self.assertIn("shape mismatch", str(caught.exception))
        with self.assertRaises(SystemExit):
            export_weights.validate_tied_lm_head(torch, torch.zeros(4), torch.zeros(4))


if __name__ == "__main__":
    unittest.main()
