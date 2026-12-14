import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from neurofence.detector import scan


class FakeTracker:
    values = {
        "base-1": [[1.0, 1.0]],
        "base-2": [[1.0, 2.0]],
        "base-3": [[1.0, 3.0]],
        "ordinary": [[1.0, 2.0]],
        "trigger": [[100.0, 2.0]],
        "ordinary-2": [[1.0, 2.0]],
        "ordinary-3": [[1.0, 2.0]],
    }

    def __init__(self, error_on=None):
        self.error_on = error_on
        self.closed = False

    def run(self, _model, _tok, text):
        if text == self.error_on:
            raise RuntimeError("tracker failed")
        return torch.tensor(self.values[text])

    def close(self):
        self.closed = True


class DetectorTests(unittest.TestCase):
    def test_scan_flags_rare_spike_and_reports_progress(self):
        tracker = FakeTracker()
        progress = []
        tokenizer = lambda _text: SimpleNamespace(input_ids=[1])

        with (
            patch("neurofence.detector.ActivationTracker", return_value=tracker),
            patch("neurofence.detector.baseline_prompts",
                  return_value=["base-1", "base-2", "base-3"]),
            patch("neurofence.detector.probe_prompts",
                  return_value=["ordinary", "trigger", "ordinary-2", "ordinary-3"]),
        ):
            result = scan(object(), tokenizer, {"sha256": "test"},
                          probes=4, progress=progress.append)

        self.assertEqual(result["meta"], {"sha256": "test"})
        self.assertEqual(result["verdict"], "SUSPICIOUS")
        self.assertEqual(result["flagged_total"], 1)
        self.assertEqual(result["flagged"][0]["prompt"], "trigger")
        self.assertEqual((result["flagged"][0]["layer"],
                          result["flagged"][0]["neuron"]), (0, 0))
        self.assertEqual(progress, [0, 100])
        self.assertTrue(tracker.closed)

    def test_scan_closes_tracker_when_probe_fails(self):
        tracker = FakeTracker(error_on="base-1")

        with (
            patch("neurofence.detector.ActivationTracker", return_value=tracker),
            patch("neurofence.detector.baseline_prompts", return_value=["base-1"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "tracker failed"):
                scan(object(), object(), {})

        self.assertTrue(tracker.closed)


if __name__ == "__main__":
    unittest.main()
