from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_renders_local_scan_controls(self):
        dashboard = Path(__file__).resolve().parents[1] / "web_dashboard.py"
        app = AppTest.from_file(str(dashboard)).run(timeout=10)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "NeuroFence local dashboard")
        self.assertEqual(app.text_input[0].label, "Model folder")
        self.assertEqual(app.button[0].label, "Scan model")

    def test_invalid_model_folder_shows_validation_error(self):
        dashboard = Path(__file__).resolve().parents[1] / "web_dashboard.py"
        with tempfile.TemporaryDirectory() as model_folder:
            app = AppTest.from_file(str(dashboard)).run(timeout=10)
            app.text_input[0].set_value(model_folder).run(timeout=10)
            app.button[0].click().run(timeout=10)

        self.assertEqual(len(app.exception), 0)
        self.assertIn("config.json is missing", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
