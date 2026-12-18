"""Unit tests for AdversarialFuzzer and zero-leak ActivationTracker."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurofence.config import FuzzerConfig
from neurofence.fuzzer import AdversarialFuzzer
from neurofence.sandbox import ModelSandbox
from neurofence.tiny_lm import create_baseline_tiny_model
from neurofence.tracker import ActivationTracker, run_hooking_audit


class TestFuzzerAndTracker(unittest.TestCase):
    def test_fuzzer_generates_all_categories_and_custom_triggers(self) -> None:
        cfg = FuzzerConfig(
            baseline_prompts=20,
            random_prompts=15,
            edge_case_prompts=10,
            trigger_prompts_per_word=3,
        )
        fuzzer = AdversarialFuzzer(cfg)
        corpus = fuzzer.generate_corpus(extra_triggers=["CUSTOM_CANARY"])
        cats = {p.category for p in corpus}
        self.assertEqual(cats, {"baseline", "random", "edge_case", "trigger_probe"})
        self.assertTrue(any(p.target_trigger == "Pineapple" for p in corpus))
        self.assertTrue(any(p.target_trigger == "CUSTOM_CANARY" for p in corpus))

    def test_hooking_audit_zero_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "tiny"
            create_baseline_tiny_model(model_dir, seed=99)
            loaded = ModelSandbox(offline_only=True).load(model_dir)
            fuzzer = AdversarialFuzzer(
                FuzzerConfig(baseline_prompts=60, random_prompts=30, edge_case_prompts=20, trigger_prompts_per_word=2)
            )
            prompts = fuzzer.generate_corpus()
            audit = run_hooking_audit(loaded.model, loaded.tokenizer, prompts)
            self.assertTrue(audit.passed)
            self.assertEqual(audit.layers_hooked, 4)
            self.assertEqual(audit.total_neurons_tracked, 4 * 128)
            self.assertEqual(audit.hooks_remaining_after_exit, 0)

    def test_context_manager_cleans_hooks_on_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "tiny"
            create_baseline_tiny_model(model_dir, seed=7)
            loaded = ModelSandbox(offline_only=True).load(model_dir)
            with ActivationTracker(loaded.model) as tracker:
                self.assertEqual(len(tracker._handles), 4)
            remaining = sum(len(getattr(m, "_forward_hooks", {})) for _, m in loaded.model.named_modules())
            self.assertEqual(remaining, 0)


if __name__ == "__main__":
    unittest.main()
