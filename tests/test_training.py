"""Threshold, isolation, persistence and training regression checks."""
from argparse import Namespace
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch
from xgboost import XGBClassifier

from config import RESULTS_DIR
from lstm_training import fit_lstm
from modeling import SavedPredictor, lstm_scores
from preprocessing import save_json, window_features
from training_common import (
    file_hash, load_training_data, positive_weight, select_thresholds,
    staged_artifact, training_run, validation_metrics,
)


class ThresholdTests(unittest.TestCase):
    def test_matches_brute_force_with_ties(self):
        generator = np.random.default_rng(7)
        for _ in range(50):
            labels = generator.integers(0, 2, 30)
            scores = generator.integers(0, 11, 30) / 10
            for budget in (0, .05, .5, 1):
                candidates = np.r_[np.nextafter(1.0, 2.0), np.unique(scores)]
                feasible = [validation_metrics(labels, scores, threshold) for threshold in candidates]
                best = max((row for row in feasible if row["fpr"] <= budget),
                           key=lambda row: (row["recall"], row["threshold"]))
                selected = select_thresholds(labels, scores, budget)["validation_fpr"]
                self.assertEqual(selected["threshold"], best["threshold"])
                self.assertEqual(selected["recall"], best["recall"])

    def test_all_negative_and_inclusive_crossing(self):
        result = select_thresholds(np.array([0, 1]), np.array([1., 1.]), 0)
        self.assertGreater(result["validation_fpr"]["threshold"], 1)
        self.assertIsNone(result["validation_fpr"]["precision"])
        result = validation_metrics([0, 1], [.4, .5], .5)
        self.assertEqual((result["tp"], result["fp"]), (1, 0))

    def test_invalid_scores_and_classes(self):
        for scores in ([float("nan"), .5], [-.1, .3], [1.1, .9], []):
            with self.assertRaises(ValueError):
                select_thresholds([0, 1], scores)
        with self.assertRaises(ValueError):
            select_thresholds([1, 1], [.4, .5])
        with self.assertRaises(ValueError):
            select_thresholds([0, 1], [.4, .5], -.1)

    def test_training_class_weight(self):
        labels = np.array([0, 0, 0, 1])
        self.assertEqual(positive_weight(labels, "none"), 1)
        self.assertEqual(positive_weight(labels, "balanced"), 3)
        with self.assertRaises(ValueError):
            positive_weight(np.zeros(4), "balanced")


class InputTests(unittest.TestCase):
    def test_loading_requires_only_training_and_validation_bundles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("run_config.json", "splits.json", "preprocessing.json",
                         "windows_train.npz", "windows_validation.npz"):
                shutil.copyfile(RESULTS_DIR / name, root / name)
            bundles, provenance = load_training_data(root)
            self.assertEqual(set(bundles), {"train", "validation"})
            modified = copy.deepcopy(provenance["preprocessing"])
            modified["mean"][0] += 1
            save_json(root / "preprocessing.json", modified)
            with self.assertRaisesRegex(ValueError, "training-engine fit"):
                load_training_data(root)

    def test_duplicate_split_and_misaligned_labels_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("run_config.json", "splits.json", "preprocessing.json",
                         "windows_train.npz", "windows_validation.npz"):
                shutil.copyfile(RESULTS_DIR / name, root / name)
            split = json.loads((root / "splits.json").read_text())
            split["validation"][0] = split["train"][0]
            save_json(root / "splits.json", split)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load_training_data(root)
            shutil.copyfile(RESULTS_DIR / "splits.json", root / "splits.json")
            with np.load(root / "windows_validation.npz") as archive:
                bundle = {name: archive[name] for name in archive.files}
            bundle["labels"][0, 0] = 1 - bundle["labels"][0, 0]
            np.savez_compressed(root / "windows_validation.npz", **bundle)
            with self.assertRaisesRegex(ValueError, "causal input"):
                load_training_data(root)


class ArtifactTests(unittest.TestCase):
    def test_transaction_and_run_conflict(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = Namespace(models_dir=Path(temporary), run_name="test", seed=42,
                             fpr_budget=.05, horizons=[50])
            provenance = {"fixture": True}
            with training_run(args, provenance, "lstm") as directory:
                with self.assertRaisesRegex(ValueError, "locked"):
                    with training_run(args, provenance, "xgboost"):
                        pass
                with self.assertRaises(RuntimeError):
                    with staged_artifact(directory, 50) as staging:
                        (staging / "partial").write_text("unfinished")
                        raise RuntimeError("interrupted")
                self.assertFalse((directory / "h50").exists())
                with staged_artifact(directory, 50) as staging:
                    (staging / "complete").write_text("complete")
            self.assertFalse((Path(temporary) / "test" / ".training.lock").exists())
            with self.assertRaisesRegex(ValueError, "already exists"):
                with training_run(args, provenance, "lstm"):
                    pass
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                with training_run(args, {"fixture": False}, "xgboost"):
                    pass


class LSTMTests(unittest.TestCase):
    def test_early_stop_best_checkpoint_determinism_and_roundtrip(self):
        generator = np.random.default_rng(2)
        train = generator.normal(size=(12, 4, 2)).astype(np.float32)
        validation = generator.normal(size=(8, 4, 2)).astype(np.float32)
        labels = np.arange(12) % 2
        validation_labels = np.arange(8) % 2
        options = dict(hidden_size=3, epochs=5, batch_size=5, learning_rate=.01,
                       patience=1, min_delta=100, seed=42, threads=1, weight=1)
        with redirect_stdout(io.StringIO()):
            model, history, best_epoch, _ = fit_lstm(train, labels, validation, validation_labels, **options)
            repeated, _, _, _ = fit_lstm(train, labels, validation, validation_labels, **options)
        self.assertEqual(len(history), 2)
        self.assertEqual(best_epoch, int(np.argmin([row["validation_loss"] for row in history])) + 1)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, repeated.state_dict()[name], rtol=0, atol=0)
        scores = lstm_scores(model, validation, 3)
        with torch.inference_mode():
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(torch.from_numpy(validation)), torch.tensor(validation_labels, dtype=torch.float32))
        self.assertAlmostEqual(loss.item(), history[best_epoch-1]["validation_loss"], places=6)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            torch.save(model.state_dict(), root / "model.pt")
            metadata = {
                "schema_version": 1, "model": "lstm", "horizon": 50,
                "architecture": {"input_size": 2, "hidden_size": 3},
                "model_sha256": file_hash(root / "model.pt"),
                "provenance": {"preparation": {"window": 4}, "preprocessing": {
                    "sensors": ["sensor_2", "sensor_4"], "mean": [0, 0], "scale": [1, 1]}},
                "thresholds": select_thresholds(validation_labels, scores),
            }
            save_json(root / "metadata.json", metadata)
            predictor = SavedPredictor(root)
            np.testing.assert_allclose(scores, predictor.predict_inputs(validation, 3), atol=1e-7)
            result = predictor.predict_sensor_windows(validation, ["sensor_2", "sensor_4"])
            np.testing.assert_array_equal(result["labels"], result["scores"] >= .5)
            with self.assertRaisesRegex(ValueError, "Sensor order"):
                predictor.predict_sensor_windows(validation, ["sensor_4", "sensor_2"])
            with self.assertRaises(ValueError):
                predictor.predict_inputs(validation[:, :-1])
            with (root / "model.pt").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                SavedPredictor(root)


class XGBoostTests(unittest.TestCase):
    def test_early_stopped_model_roundtrip_and_raw_inputs(self):
        raw = np.random.default_rng(8).normal(size=(64, 4, 2))
        features = window_features(raw).astype(np.float32)
        labels = (features[:, 0] > 0).astype(np.int8)
        validation_labels = 1 - labels
        model = XGBClassifier(n_estimators=20, max_depth=2, learning_rate=.3,
                              early_stopping_rounds=1, eval_metric="logloss",
                              objective="binary:logistic", tree_method="hist", n_jobs=1,
                              random_state=42)
        model.fit(features, labels, eval_set=[(features, validation_labels)], verbose=False)
        self.assertLess(model.best_iteration, model.get_booster().num_boosted_rounds() - 1)
        scores = model.predict_proba(features)[:, 1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model.save_model(root / "model.json")
            save_json(root / "metadata.json", {
                "schema_version": 1, "model": "xgboost", "horizon": 50,
                "model_sha256": file_hash(root / "model.json"),
                "provenance": {"preparation": {"window": 4}, "preprocessing": {
                    "sensors": ["sensor_2", "sensor_4"], "mean": [0, 0], "scale": [1, 1]}},
                "thresholds": select_thresholds(validation_labels, scores),
            })
            predictor = SavedPredictor(root)
            np.testing.assert_allclose(predictor.predict_inputs(features), scores, atol=1e-7)
            for policy in ("baseline", "validation_fpr"):
                result = predictor.predict_sensor_windows(raw, ["sensor_2", "sensor_4"], policy)
                np.testing.assert_allclose(result["scores"], scores, atol=1e-7)
                np.testing.assert_array_equal(result["labels"], scores.astype(float) >= result["threshold"])


if __name__ == "__main__":
    unittest.main()
