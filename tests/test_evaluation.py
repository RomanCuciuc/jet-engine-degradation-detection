import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from config import MODELS_DIR, RESULTS_DIR
from evaluate import engine_metrics, evaluate
from training_common import read_json, file_hash
from artifact_paths import run_paths

SMOKE_MODELS = run_paths(MODELS_DIR.parent, 'stage2-smoke')[0]

class EvaluationTests(unittest.TestCase):
    def test_premature_valid_and_failure_only(self):
        cycles = np.arange(140, 201)
        rul = 200-cycles
        alarms = np.zeros(len(cycles), dtype=int)
        alarms[0] = 1
        alarms[25] = 1
        result = engine_metrics(cycles, rul, alarms, 50)
        self.assertEqual(result["valid_warning_lead_time"], 35)
        self.assertEqual(result["raw_first_warning_lead_time"], 60)
        self.assertEqual(result["premature_warning_count"], 1)
        alarms[:] = 0
        alarms[-1] = 1
        result = engine_metrics(cycles, rul, alarms, 50)
        self.assertIsNone(result["valid_warning_lead_time"])
        self.assertTrue(result["missed_advance_warning"])

    def test_censored_without_opportunity(self):
        result = engine_metrics(np.arange(20, 31), np.arange(180, 169, -1),
                                np.zeros(11), 50, True)
        self.assertFalse(result["observed_warning_opportunity"])
        self.assertIsNone(result["missed_advance_warning"])
        self.assertIsNone(result["valid_warning_lead_time"])

    def test_inclusive_horizon_and_no_warning(self):
        cycles = np.arange(150, 201)
        result = engine_metrics(cycles, 200-cycles, np.ones(51), 50)
        self.assertEqual(result["valid_warning_lead_time"], 50)
        self.assertEqual(result["premature_warning_count"], 0)
        result = engine_metrics(cycles, 200-cycles, np.zeros(51), 50)
        self.assertIsNone(result["raw_first_warning_lead_time"])
        self.assertTrue(result["missed_advance_warning"])
        result = engine_metrics(cycles[:10], 200-cycles[:10], np.zeros(10), 50, True)
        self.assertTrue(result["observed_warning_opportunity"])
        self.assertIsNone(result["missed_advance_warning"])

    def test_smoke_cannot_be_published_as_experiment(self):
        with self.assertRaisesRegex(ValueError, "verification"):
            evaluate(Path("stage2-smoke"), run_kind="experiment")


@unittest.skipUnless((SMOKE_MODELS / "run.json").exists(),
                     "Optional integration check requires saved stage2-smoke models")
class SavedRunEvaluationTests(unittest.TestCase):
    def test_export_matches_independent_counts_and_frozen_scores(self):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as temporary:
            target = Path(temporary) / "evaluation"
            evaluate(SMOKE_MODELS, output_dir=target)
            config = read_json(target / "evaluation_config.json")
            self.assertEqual(config["run_kind"], "verification")
            for filename, digest in config["result_hashes"].items():
                self.assertEqual(file_hash(target / filename), digest)
            predictions = pd.read_csv(target / "predictions.csv")
            metrics = pd.read_csv(target / "metrics.csv")
            engines = pd.read_csv(target / "engine_metrics.csv")
            paired = pd.read_csv(target / "paired_metrics.csv")
            self.assertEqual(len(metrics), 24)
            self.assertEqual(len(predictions), (2779+11196)*12)
            self.assertTrue((predictions.run_kind == "verification").all())
            self.assertTrue((predictions.predicted_label == (predictions.warning_score >= predictions.threshold)).all())
            self.assertTrue((predictions.true_label == (predictions.true_rul <= predictions.horizon)).all())
            keys = ["split", "horizon", "model", "threshold_policy"]
            for key, rows in predictions.groupby(keys):
                summary = metrics.set_index(keys).loc[key]
                counts = confusion_matrix(rows.true_label, rows.predicted_label, labels=[0, 1]).ravel()
                np.testing.assert_array_equal(counts, summary[["tn", "fp", "fn", "tp"]].to_numpy())
                self.assertAlmostEqual(summary.accuracy, (counts[0]+counts[3])/sum(counts))
                model_metadata = config["model_metadata"][f"{key[2]}_h{key[1]}"]
                self.assertAlmostEqual(summary.threshold, model_metadata["thresholds"][key[3]]["threshold"])
            aligned = predictions.pivot(index=["split", "engine_id", "cycle", "horizon", "model"],
                                        columns="threshold_policy", values="warning_score")
            np.testing.assert_array_equal(aligned.baseline, aligned.validation_fpr)
            self.assertTrue(engines[engines.split == "official_test"].missed_advance_warning.isna().all())
            self.assertTrue(metrics[metrics.split == "official_test"].detection_coverage.isna().all())
            valid = engines.valid_warning_lead_time.notna()
            self.assertTrue(engines.loc[valid, "valid_warning_lead_time"].between(1, engines.loc[valid, "horizon"]).all())
            self.assertTrue(paired.loc[paired.outcome.isin(["neither", "only_xgboost", "only_lstm"]), "lead_time_difference"].isna().all())
            for _, row in metrics[metrics.split == "held_out"].iterrows():
                self.assertEqual(row.detected_engines + row.missed_engines, 15)
            with self.assertRaisesRegex(ValueError, "already exists"):
                evaluate(SMOKE_MODELS, output_dir=target)
