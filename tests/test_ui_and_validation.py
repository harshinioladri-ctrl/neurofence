"""Unit tests for Data Load audit, Detection audit, and PyQt6 UI instantiation."""

from __future__ import annotations

import os
import unittest

from neurofence.validate import run_data_load_audit, run_detection_audit


class TestUIAndValidation(unittest.TestCase):
    def test_data_load_audit_massive_heatmap_payload(self) -> None:
        res = run_data_load_audit(layers=16, neurons_per_layer=2048, max_cols=256)
        self.assertTrue(res.passed)
        self.assertEqual(res.total_simulated_neurons, 16 * 2048)

    def test_detection_audit_end_to_end(self) -> None:
        res = run_detection_audit()
        self.assertTrue(res.passed)
        self.assertEqual(res.clean_verdict, "CLEAN")
        self.assertEqual(res.backdoored_verdict, "BACKDOORED")
        self.assertTrue(res.detected_target_neuron)

    def test_pyqt_main_window_instantiates_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from neurofence.ui.app import NeuroFenceMainWindow

        app = QApplication.instance() or QApplication([])
        win = NeuroFenceMainWindow()
        self.assertIn("NeuroFence", win.windowTitle())
        win.close()
        _ = app


if __name__ == "__main__":
    unittest.main()
