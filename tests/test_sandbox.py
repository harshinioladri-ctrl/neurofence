"""Unit tests for ModelSandbox safe .safetensors loading and pickle blocking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurofence.sandbox import ModelSandbox, UnsafeModelFormatError
from neurofence.tiny_lm import create_baseline_tiny_model


class TestModelSandbox(unittest.TestCase):
    def test_blocks_unsafe_pickle_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "malicious.bin"
            bad_file.write_bytes(b"not a real pickle")
            sandbox = ModelSandbox(offline_only=True)
            with self.assertRaises(UnsafeModelFormatError):
                sandbox.load(bad_file)

            pt_dir = Path(tmp) / "pt_only"
            pt_dir.mkdir()
            (pt_dir / "pytorch_model.pt").write_bytes(b"dummy")
            with self.assertRaises(UnsafeModelFormatError):
                sandbox.load(pt_dir)

    def test_loads_tiny_safetensors_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "clean_tiny"
            create_baseline_tiny_model(model_dir, seed=42)
            sandbox = ModelSandbox(offline_only=True)
            loaded = sandbox.load(model_dir)
            self.assertEqual(loaded.backend, "tiny_lm")
            self.assertTrue(loaded.metadata.is_runnable_lm)
            self.assertEqual(len(loaded.metadata.sha256), 64)
            self.assertGreater(loaded.metadata.total_parameters, 10_000)
            self.assertEqual(loaded.metadata.num_hidden_layers, 4)


if __name__ == "__main__":
    unittest.main()
