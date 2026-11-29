"""Dashboard navigation checks; saved-run tests use explicitly marked smoke artifacts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from config import RESULTS_DIR

APP = Path(__file__).resolve().parents[1] / "app.py"


def control(app, label):
    return next(widget for widget in app.selectbox if widget.label == label)


class DashboardTests(unittest.TestCase):
    def test_no_artifacts_displays_preparation_message(self):
        with tempfile.TemporaryDirectory(dir=APP.parent) as temporary:
            with patch("config.RESULTS_DIR", Path(temporary)):
                app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertIn("Run preprocessing.py", app.warning[0].value)

    @unittest.skipUnless((RESULTS_DIR / "evaluations/stage2-smoke/evaluation_config.json").exists(),
                         "Optional UI integration requires stage2-smoke evaluation")
    def test_replay_partition_policy_and_horizon_navigation(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        control(app, "Evaluation run").select("stage2-smoke").run()
        self.assertFalse(app.exception)
        self.assertIn("not final", app.warning[0].value)
        self.assertEqual([header.value for header in app.header], [
            "Engine Monitoring", "Overall Performance", "Warning Horizon Analysis", "Engine-by-Engine Comparison"])
        control(app, "Warning horizon").select(50).run()
        app.slider[0].set_value(app.slider[0].max).run()
        self.assertFalse(app.exception)
        baseline = app.dataframe[3].value.copy()
        control(app, "Threshold policy").select("validation_fpr").run()
        tuned = app.dataframe[3].value
        np.testing.assert_array_equal(baseline.warning_score, tuned.warning_score)
        self.assertFalse(np.array_equal(baseline.threshold, tuned.threshold))
        app.radio[0].set_value("Full retrospective").run()
        control(app, "Partition").select("official_test").run()
        control(app, "Engine ID").select(1).run()
        control(app, "Warning horizon").select(20).run()
        app.radio[0].set_value("Replay").run()
        app.slider[0].set_value(app.slider[0].min).run()
        self.assertFalse(app.exception)
        events = app.dataframe[4].value
        self.assertTrue(events.censored.all())
        self.assertTrue(events.missed_advance_warning.isna().all())
        self.assertTrue((events.last_observed_cycle == app.slider[0].value).all())
        for widget in app.get("vega_lite_chart"):
            spec = json.loads(widget.proto.spec)
            if spec.get("height") == 310:
                scores = spec["layer"][1]["data"]["values"]
                self.assertTrue(all(row["cycle"] <= app.slider[0].value for row in scores))
        self.assertNotIn("mean_valid_lead_time", control(app, "Horizon comparison metric").options)
