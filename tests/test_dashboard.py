from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_renders_local_scan_controls(self):
        dashboard = Path(__file__).resolve().parents[1] / "web_dashboard.py"
        app = AppTest.from_file(str(dashboard)).run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "NeuroFence local dashboard")
        self.assertEqual(app.text_input[0].label, "Model folder")
        self.assertEqual(app.button[0].label, "Scan model")


if __name__ == "__main__":
    unittest.main()
