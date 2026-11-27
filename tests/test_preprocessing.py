"""Data preparation invariants using real FD001 and deterministic fixtures."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from config import DATA_DIR, HORIZONS
from preprocessing import (
    fit_preprocessing, load_trajectories, prepare, prepare_windows,
    reference_checks, remaining_life, split_engines, window_features,
)


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_trajectories(DATA_DIR / "train_FD001.txt")
        cls.rul = remaining_life(cls.train)
        cls.splits = split_engines()
        cls.mask = np.isin(cls.train[:, 0], cls.splits["train"])
        cls.metadata = fit_preprocessing(cls.train[cls.mask])

    def test_reference_and_inclusive_labels(self):
        reference_checks(self.train, self.rul)
        for horizon, expected in zip(HORIZONS, (2100, 3100, 5100)):
            self.assertEqual(int((self.rul <= horizon).sum()), expected)
        example = (self.train[:, 0] == 1) & (self.train[:, 1] == 150)
        np.testing.assert_array_equal(self.rul[example], [42])

    def test_disjoint_reproducible_splits(self):
        self.assertEqual(self.splits, split_engines())
        self.assertEqual([len(v) for v in self.splits.values()], [70, 15, 15])
        ids = sum(self.splits.values(), [])
        self.assertEqual(sorted(ids), list(range(1, 101)))
        self.assertEqual(len(set(ids)), 100)

    def test_train_only_scaler_and_sensor_selection(self):
        self.assertEqual(len(self.metadata["sensors"]), 15)
        changed = self.train.copy()
        changed[~self.mask, 5:] += 10000
        self.assertEqual(self.metadata, fit_preprocessing(changed[self.mask]))
        columns = self.metadata["column_indices"]
        standardized = ((self.train[self.mask][:, columns] - self.metadata["mean"])
                        / self.metadata["scale"])
        np.testing.assert_allclose(standardized.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(standardized.std(axis=0), 1, atol=1e-9)

    def test_window_alignment_and_future_independence(self):
        mask = self.train[:, 0] == 1
        rows, rul = self.train[mask], self.rul[mask]
        bundle = prepare_windows(rows, rul, self.metadata)
        index = int(np.flatnonzero(bundle["cycle"] == 150)[0])
        raw = rows[130:150][:, self.metadata["column_indices"]]
        np.testing.assert_allclose(bundle["lstm"][index],
                                   (raw - self.metadata["mean"]) / self.metadata["scale"],
                                   atol=1e-6)
        np.testing.assert_allclose(bundle["xgboost"][index],
                                   window_features(raw[None])[0], rtol=1e-6, atol=1e-10)
        changed = rows.copy()
        changed[rows[:, 1] > 150, 5:] += 999
        after = prepare_windows(changed, rul, self.metadata)
        np.testing.assert_array_equal(bundle["lstm"][:index+1], after["lstm"][:index+1])
        np.testing.assert_array_equal(bundle["xgboost"][:index+1], after["xgboost"][:index+1])
        np.testing.assert_array_equal(bundle["labels"][index], [0, 0, 1])
        for horizon in HORIZONS:
            edge = bundle["rul"] == horizon
            np.testing.assert_array_equal(bundle["labels"][edge, HORIZONS.index(horizon)], [1])
            edge = bundle["rul"] == horizon + 1
            np.testing.assert_array_equal(bundle["labels"][edge, HORIZONS.index(horizon)], [0])

    def test_feature_order_and_trends(self):
        values = np.arange(20.0)
        raw = np.stack((values * 2 + 1, values * -3), axis=1)[None]
        expected = []
        for series in raw[0].T:
            expected.extend([series.mean(), series.std(), series.min(), series.max(),
                             (series[-1]-series[0])/19, (series[-1]-series[0])/19])
        np.testing.assert_allclose(window_features(raw)[0], expected)

    def test_official_test_rul(self):
        rows = load_trajectories(DATA_DIR / "test_FD001.txt")
        final = np.loadtxt(DATA_DIR / "RUL_FD001.txt")
        rul = remaining_life(rows, final)
        for engine in range(1, 101):
            np.testing.assert_equal(rul[rows[:, 0] == engine][-1], final[engine-1])
        with self.assertRaises(ValueError):
            remaining_life(rows, final[:-1])

    def test_malformed_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.txt"
            for bad in (self.train[:-1], np.vstack([self.train, self.train[:1]]),
                        self.train[:, :-1]):
                # Removing the final row is still contiguous, so create an interior gap.
                if len(bad) == len(self.train)-1:
                    bad = np.delete(self.train, 1, axis=0)
                np.savetxt(path, bad)
                with self.assertRaises(ValueError):
                    load_trajectories(path)

    def test_artifact_roundtrip_and_window_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            prepare(output_dir=out)
            metadata = json.loads((out / "preprocessing.json").read_text())
            self.assertEqual(metadata, self.metadata)
            for name, ids in self.splits.items():
                mask = np.isin(self.train[:, 0], ids)
                expected = prepare_windows(self.train[mask], self.rul[mask], metadata)
                with np.load(out / f"windows_{name}.npz", allow_pickle=False) as stored:
                    self.assertEqual(len(stored["cycle"]), mask.sum() - 19 * len(ids))
                    for key, value in expected.items():
                        np.testing.assert_array_equal(stored[key], value)
                    self.assertTrue(np.isin(stored["engine_id"], ids).all())


if __name__ == "__main__":
    unittest.main()
