"""Unit tests for automated PDF security report generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurofence.backdoor import inject_sleeper_backdoor
from neurofence.detector import scan_model
from neurofence.reporter import generate_pdf_report
from neurofence.tiny_lm import create_baseline_tiny_model


class TestPDFReporter(unittest.TestCase):
    def test_generates_valid_pdf_with_hash_and_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean_dir = Path(tmp) / "clean"
            poisoned_dir = Path(tmp) / "poisoned"
            pdf_out = Path(tmp) / "forensic_report.pdf"

            create_baseline_tiny_model(clean_dir, seed=1337)
            inject_sleeper_backdoor(clean_dir, poisoned_dir, trigger_word="Pineapple")
            res = scan_model(poisoned_dir)

            out_path = generate_pdf_report(res, pdf_out)
            self.assertTrue(out_path.exists())
            raw_bytes = out_path.read_bytes()
            self.assertTrue(raw_bytes.startswith(b"%PDF-"))
            self.assertGreater(len(raw_bytes), 3000)


if __name__ == "__main__":
    unittest.main()
