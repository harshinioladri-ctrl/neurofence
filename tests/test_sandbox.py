import json
import tempfile
import unittest
from pathlib import Path

from neurofence.sandbox import inspect_model


class SandboxTests(unittest.TestCase):
    def test_inspect_model_reports_metadata_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"model_type": "gpt2", "n_layer": 2, "n_embd": 4}),
                encoding="utf-8",
            )
            weights = root / "model.safetensors"
            weights.write_bytes(b"test weights")

            first = inspect_model(root)
            weights.write_bytes(b"changed weights")
            second = inspect_model(root)

        self.assertEqual(first["type"], "gpt2")
        self.assertEqual(first["layers"], 2)
        self.assertEqual(first["hidden_size"], 4)
        self.assertEqual(len(first["sha256"]), 64)
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_inspect_model_rejects_missing_config_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "config.json is missing"):
                inspect_model(root)

            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "pytorch_model.bin").write_bytes(b"pickle weights")
            with self.assertRaisesRegex(ValueError, "No .safetensors weights"):
                inspect_model(root)

    def test_inspect_model_rejects_custom_code_from_config_or_tokenizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"model_type": "gpt2", "auto_map": {}}),
                encoding="utf-8",
            )
            (root / "model.safetensors").write_bytes(b"weights")
            with self.assertRaisesRegex(ValueError, "auto_map"):
                inspect_model(root)

            (root / "config.json").write_text(
                json.dumps({"model_type": "gpt2"}), encoding="utf-8"
            )
            (root / "tokenizer_config.json").write_text(
                json.dumps({"auto_map": {}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "auto_map"):
                inspect_model(root)


if __name__ == "__main__":
    unittest.main()
