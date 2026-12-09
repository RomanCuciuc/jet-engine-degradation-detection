"""Validate FD001 and prepare common causal inputs for XGBoost and LSTM."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from config import (
    COLUMNS, DATA_DIR, FEATURES, HORIZONS, RESULTS_DIR, SEED,
    TRAIN_ENGINES, VALIDATION_ENGINES, WINDOW,
)


def load_trajectories(path):

    rows = np.loadtxt(path, dtype=np.float64, ndmin=2)

    if rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError(f"{path.name}: expected 26 finite numeric columns")

    if not np.equal(rows[:, :2], np.floor(rows[:, :2])).all():
        raise ValueError(f"{path.name}: engine IDs and cycles must be integers")

    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    ids = np.unique(rows[:, 0]).astype(int)

    if not np.array_equal(ids, np.arange(1, 101)):
        raise ValueError(f"{path.name}: expected engine IDs 1 through 100")

    for engine in ids:
        cycles = rows[rows[:, 0] == engine, 1]
        if not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
            raise ValueError(f"{path.name}: duplicate or missing cycles for engine {engine}")
    return rows


def remaining_life(rows, final_rul=None):
    rul = np.empty(len(rows), dtype=np.int64)
    ids = np.unique(rows[:, 0]).astype(int)

    if final_rul is not None:
        if final_rul.shape != (len(ids),) or not np.isfinite(final_rul).all():
            raise ValueError("Expected one finite final RUL per test engine")
        if (final_rul < 0).any() or not np.equal(final_rul, np.floor(final_rul)).all():
            raise ValueError("Final RUL must contain nonnegative integers")


    for index, engine in enumerate(ids):
        mask = rows[:, 0] == engine
        failure = rows[mask, 1].max()

        if final_rul is not None:
            failure += final_rul[index]
        rul[mask] = (failure - rows[mask, 1]).astype(int)

    return rul


def split_engines(seed=SEED):
    ids = np.random.default_rng(seed).permutation(np.arange(1, 101))
    boundary = TRAIN_ENGINES + VALIDATION_ENGINES
    #return {
    #    "train": sorted(ids[:TRAIN_ENGINES].tolist()),
    #    "validation": sorted(ids[TRAIN_ENGINES:boundary].tolist()),
    #    "official_test": sorted(ids[OFFICAL_TS:].tolist()),
    #}
    return {
        "train": sorted(ids[:TRAIN_ENGINES].tolist()),
        "validation": sorted(ids[TRAIN_ENGINES:boundary].tolist()),
        "held_out": sorted(ids[boundary:].tolist()),
    }


def fit_preprocessing(training_rows):
    sensors = training_rows[:, 5:]
    retained = np.flatnonzero(np.ptp(sensors, axis=0) > 0) + 5

    if not len(retained):
        raise ValueError("No variable sensor channels")

    values = training_rows[:, retained]

    return {
        "column_indices": retained.tolist(),
        "sensors": [COLUMNS[i] for i in retained],
        "mean": values.mean(axis=0).tolist(),
        "scale": values.std(axis=0, ddof=0).tolist(),
        "scaler_ddof": 0,
        "feature_ddof": 0,
        "feature_order": [f"{COLUMNS[i]}_{f}" for i in retained for f in FEATURES],
        "xgboost_scaling": "raw sensor units",
        "lstm_scaling": "training-row mean and population standard deviation",
    }


def window_features(windows):
    width = windows.shape[1]

    if width < 2:
        raise ValueError("At least two cycles are required for trend and rate")

    positions = np.arange(width, dtype=float)
    positions -= positions.mean()

    slope = np.einsum("nwf,w->nf", windows, positions) / (positions @ positions)
    #positions /= positions.std()

    summaries = (
        windows.mean(axis=1), windows.std(axis=1, ddof=0),
        windows.min(axis=1), windows.max(axis=1), slope,
        (windows[:, -1] - windows[:, 0]) / (width - 1),
    )
    return np.stack(summaries, axis=-1).reshape(len(windows), -1)


def prepare_windows(rows, rul, metadata, width=WINDOW):
    if width < 2:
        raise ValueError("Window length must be at least two")

    indices = metadata["column_indices"]
    windows, endpoints = [], []

    for engine in np.unique(rows[:, 0]):
        positions = np.flatnonzero(rows[:, 0] == engine)

        for offset in range(width - 1, len(positions)):
            selected = positions[offset - width + 1:offset + 1]
            windows.append(rows[selected][:, indices])
            endpoints.append(positions[offset])

    if not windows:
        raise ValueError("No complete input windows")

    raw = np.asarray(windows)
    endpoints = np.asarray(endpoints)

    sequence = ((raw - np.asarray(metadata["mean"])) / np.asarray(metadata["scale"]))
    end_rul = rul[endpoints]

    return {
        "xgboost": window_features(raw).astype(np.float32),
        "lstm": sequence.astype(np.float32),
        "engine_id": rows[endpoints, 0].astype(np.int64),
        "cycle": rows[endpoints, 1].astype(np.int64),
        "rul": end_rul,
        "labels": (end_rul[:, None] <= np.asarray(HORIZONS)).astype(np.int8),
        "horizons": np.asarray(HORIZONS),
    }


def reference_checks(train, rul):
    expected = {
        2: (642.681, .500, 641.210, 644.530, -.606484),
        4: (1408.934, 9.001, 1382.250, 1441.490, -.678948),
        7: (553.368, .885, 549.850, 556.060, .657223),
        11: (47.541, .267, 46.850, 48.530, -.696228),
        12: (521.413, .738, 518.690, 523.380, .671983),
    }
    statistics = {}
    for sensor, baseline in expected.items():
        values = train[:, sensor + 4]
        measured = [values.mean(), values.std(ddof=1), values.min(), values.max(),
                    np.corrcoef(values, rul)[0, 1]]
        if not np.allclose(measured[:4], baseline[:4], atol=.00051, rtol=0):
            raise ValueError(f"Reference statistics differ for sensor {sensor}")
        if abs(measured[4] - baseline[4]) > .00000051:
            raise ValueError(f"Reference correlation differs for sensor {sensor}")
        statistics[f"sensor_{sensor}"] = dict(zip(
            ("mean", "sample_std", "min", "max", "correlation_rul"), measured))
    index = np.flatnonzero((train[:, 0] == 1) & (train[:, 1] == 150))[0]
    if rul[index] != 42 or not np.allclose(
        train[index, [2, 3, 4, 6, 8, 15, 16]],
        [.001, -.0003, 100, 643.06, 1409.22, 47.60, 520.50],
    ):
        raise ValueError("Engine 1 cycle 150 reference differs")
    return statistics


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(data_dir=DATA_DIR, output_dir=RESULTS_DIR, width=WINDOW, seed=SEED):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    train = load_trajectories(data_dir / "train_FD001.txt")
    test = load_trajectories(data_dir / "test_FD001.txt")

    if len(train) != 20631 or len(test) != 13096:
        raise ValueError("FD001 record counts differ from the supplied reference")

    final_rul = np.loadtxt(data_dir / "RUL_FD001.txt", ndmin=1)
    train_rul = remaining_life(train)
    test_rul = remaining_life(test, final_rul)
    statistics = reference_checks(train, train_rul)

    splits = split_engines(seed)

    metadata = fit_preprocessing(train[np.isin(train[:, 0], splits["train"])])
    partitions = {}

    for name, ids in splits.items():
        mask = np.isin(train[:, 0], ids)
        partitions[name] = (train[mask], train_rul[mask], "train_FD001")

    partitions["official_test"] = (test, test_rul, "test_FD001")
    # Build and validate every partition before writing the output artifacts.
    prepared = {name: prepare_windows(rows, rul, metadata, width)
                for name, (rows, rul, _) in partitions.items()}

    audit = {"files": {}, "reference_statistics": statistics,
             "retained_sensors": metadata["sensors"]}

    for filename in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
        audit["files"][filename] = {
            "sha256": hashlib.sha256((data_dir / filename).read_bytes()).hexdigest()
        }
    for name, rows in (("train_FD001.txt", train), ("test_FD001.txt", test)):
        lengths = [int((rows[:, 0] == engine).sum()) for engine in range(1, 101)]
        audit["files"][name].update(
            rows=len(rows), engines=100, columns=26, missing_or_nonfinite=0,
            duplicate_pairs=0, contiguous_cycles=True,
            minimum_length=min(lengths), mean_length=float(np.mean(lengths)),
            maximum_length=max(lengths),
            constant_columns=[COLUMNS[i] for i in range(26) if np.ptp(rows[:, i]) == 0],
        )
    audit["files"]["RUL_FD001.txt"].update(values=len(final_rul), minimum=int(final_rul.min()), maximum=int(final_rul.max()))
    output_dir.mkdir(parents=True, exist_ok=True)

    save_json(output_dir / "splits.json", {"seed": seed, **splits})
    save_json(output_dir / "preprocessing.json", metadata)
    save_json(output_dir / "data_audit.json", audit)
    save_json(output_dir / "run_config.json", {
        "dataset": "NASA C-MAPSS FD001", "window": width, "stride": 1,
        "horizons": HORIZONS, "seed": seed, "python": platform.python_version(),
        "numpy": np.__version__, "platform": platform.platform(),
        "feature_order": metadata["feature_order"], "sensors": metadata["sensors"],
        "label_rule": "RUL <= horizon", "split_algorithm": "numpy default_rng permutation",
        "artifact_stage": "data_preparation", "dataset_files": audit["files"],
    })

    with (output_dir / "class_balance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "split", "population", "horizon", "normal", "warning", "total", "warning_proportion"])

        for name, (rows, rul, source) in partitions.items():
            bundle = prepared[name]
            np.savez_compressed(output_dir / f"windows_{name}.npz", **bundle)

            for population, values in (("original_rows", rul), ("window_endpoints", bundle["rul"])):
                for horizon in HORIZONS:
                    positive = int((values <= horizon).sum())
                    writer.writerow([source, name, population, horizon, len(values)-positive,
                                     positive, len(values), positive / len(values)])
            print(f"{name}: {len(np.unique(rows[:, 0]))} engines, {len(rows)} rows, "
                  f"{len(bundle['rul'])} windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args()

    try:
        prepare(args.data_dir, args.output_dir, args.window, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")


if __name__ == "__main__":
    main()
