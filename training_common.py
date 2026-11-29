#Shared validation, threshold selection and artifact handling for training.
import argparse
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import tempfile

import numpy as np

from config import DATA_DIR, HORIZONS, MODELS_DIR, RESULTS_DIR, TRAINING_DEFAULTS
from preprocessing import (
    fit_preprocessing, load_trajectories, prepare_windows, remaining_life, save_json,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_training_data(results_dir=RESULTS_DIR, data_dir=DATA_DIR):
    #Verify prepared train/validation arrays against their source and metadata
    root = Path(results_dir)

    names = ("run_config.json", "splits.json", "preprocessing.json",
             "windows_train.npz", "windows_validation.npz")

    hashes = {name: file_hash(root / name) for name in names}

    config = read_json(root / "run_config.json")
    splits = read_json(root / "splits.json")

    preprocessing = read_json(root / "preprocessing.json")

    if config["dataset"] != "NASA C-MAPSS FD001" or config["horizons"] != list(HORIZONS):
        raise ValueError("Expected FD001 with horizons 20, 30 and 50")
    if config["window"] < 2 or config["stride"] != 1:
        raise ValueError("Invalid window configuration")
    if config["seed"] != splits["seed"]:
        raise ValueError("Split seed differs from the preparation configuration")
    groups = [splits[name] for name in ("train", "validation", "held_out")]
    if any(not group for group in groups) or sorted(sum(groups, [])) != list(range(1, 101)):
        raise ValueError("Engine partitions must be disjoint and cover engines 1 through 100")
    source = Path(data_dir) / "train_FD001.txt"
    if file_hash(source) != config["dataset_files"][source.name]["sha256"]:
        raise ValueError("Training data hash differs from the preparation run")
    rows = load_trajectories(source)
    training_rows = rows[np.isin(rows[:, 0], splits["train"])]
    if fit_preprocessing(training_rows) != preprocessing:
        raise ValueError("Preprocessing differs from the training-engine fit")
    if (config["sensors"] != preprocessing["sensors"] or
            config["feature_order"] != preprocessing["feature_order"]):
        raise ValueError("Configuration and preprocessing feature orders differ")

    bundles = {}

    for split in ("train", "validation"):
        selected = rows[np.isin(rows[:, 0], splits[split])]
        expected = prepare_windows(selected, remaining_life(selected), preprocessing, config["window"])
        with np.load(root / f"windows_{split}.npz", allow_pickle=False) as archive:
            if set(archive.files) != set(expected):
                raise ValueError(f"Unexpected arrays in {split} bundle")
            bundle = {key: archive[key] for key in archive.files}
        for key, value in expected.items():
            if not np.array_equal(bundle[key], value):
                raise ValueError(f"Prepared {split}/{key} differs from the causal input pipeline")
        for column in range(len(HORIZONS)):
            if not np.array_equal(np.unique(bundle["labels"][:, column]), [0, 1]):
                raise ValueError(f"Both classes are required in {split} for every horizon")
        bundles[split] = bundle
    if hashes != {name: file_hash(root / name) for name in names}:
        raise ValueError("Preparation artifacts changed during loading")
    return bundles, {"preparation": config, "splits": splits,
                     "preprocessing": preprocessing, "input_hashes": hashes}


def validate_scores(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Scores must be a nonempty finite vector")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Warning scores must be between 0 and 1")
    return scores


def validation_metrics(labels, scores, threshold):
    scores = validate_scores(scores)
    labels = np.asarray(labels)

    if labels.shape != scores.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be an aligned binary vector")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid decision threshold")
    predicted = scores >= threshold
    positives = labels == 1

    tp = int(np.count_nonzero(predicted & positives))
    fp = int(np.count_nonzero(predicted & ~positives))

    fn = int(np.count_nonzero(~predicted & positives))
    tn = int(np.count_nonzero(~predicted & ~positives))
    return {
        "threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def select_thresholds(labels, scores, fpr_budget=0.05):
    """Maximize validation recall under the FPR budget, preferring larger cutoffs."""
    scores = validate_scores(scores)
    baseline = validation_metrics(labels, scores, 0.5)

    if not np.isfinite(fpr_budget) or not 0 <= fpr_budget <= 1:
        raise ValueError("FPR budget must lie between 0 and 1")

    labels = np.asarray(labels)

    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Threshold selection requires both validation classes")

    # A cutoff just above 1 explicitly represents the all-negative decision
    threshold = float(np.nextafter(1.0, 2.0))
    best_tp, tp, fp = 0, 0, 0
    negatives = int((labels == 0).sum())

    order = np.argsort(-scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], labels[order]
    boundaries = np.r_[np.flatnonzero(np.diff(ordered_scores)) + 1, len(scores)]
    start = 0

    for end in boundaries:
        group = ordered_labels[start:end]
        tp += int((group == 1).sum())
        fp += int((group == 0).sum())
        if fp / negatives <= fpr_budget and tp > best_tp:
            best_tp = tp
            threshold = float(ordered_scores[start])
        start = end
    return {"baseline": baseline,
            "validation_fpr": {**validation_metrics(labels, scores, threshold), "fpr_budget": float(fpr_budget)}}


def positive_weight(labels, policy):
    if policy not in ("none", "balanced"):
        raise ValueError("Unknown class weighting policy")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Training labels must contain both classes")
    return float(np.count_nonzero(labels == 0) / np.count_nonzero(labels == 1)) if policy == "balanced" else 1.0


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--horizons", type=int, choices=HORIZONS, nargs="+", default=list(HORIZONS))
    parser.add_argument("--seed", type=int, default=TRAINING_DEFAULTS["seed"])
    parser.add_argument("--threads", type=int, default=TRAINING_DEFAULTS["threads"])
    parser.add_argument("--patience", type=int, default=TRAINING_DEFAULTS["patience"])
    parser.add_argument("--fpr-budget", type=float, default=TRAINING_DEFAULTS["fpr_budget"])
    parser.add_argument("--class-weight", choices=("none", "balanced"), default=TRAINING_DEFAULTS["class_weight"])
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without fitting models")
    return parser


def check_options(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        raise ValueError("Run name must contain only letters, digits, underscores and hyphens")
    if args.threads < 1 or args.patience < 1 or not 0 <= args.seed < 2**32:
        raise ValueError("Threads/patience must be positive and seed must be an unsigned 32-bit integer")
    if not np.isfinite(args.fpr_budget) or not 0 <= args.fpr_budget <= 1:
        raise ValueError("FPR budget must lie between 0 and 1")
    if len(set(args.horizons)) != len(args.horizons):
        raise ValueError("Horizons must be unique")


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "packages": {distribution.metadata["Name"]: distribution.version
                         for distribution in importlib.metadata.distributions()}}


@contextmanager
def training_run(args, provenance, model):
    #Serialize writes within a named run and prevent mixing preparation runs
    root = args.models_dir / args.run_name
    root.mkdir(parents=True, exist_ok=True)

    lock = root / ".training.lock"

    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise ValueError(f"Run is locked: {root}. Check for an active or interrupted process.") from error

    os.close(handle)

    try:
        manifest = {"provenance": provenance, "training_seed": args.seed,
                    "fpr_budget": args.fpr_budget}

        path = root / "run.json"

        if path.exists() and read_json(path) != manifest:
            raise ValueError("Run configuration differs. Choose another --run-name.")

        directory = root / model
        directory.mkdir(exist_ok=True)

        for horizon in args.horizons:
            if (directory / f"h{horizon}").exists():
                raise ValueError(f"Model h{horizon} already exists. Choose another --run-name.")
        if not path.exists():
            temporary = root / "run.json.tmp"
            save_json(temporary, manifest)
            temporary.replace(path)
        yield directory
    finally:
        lock.unlink()


@contextmanager
def staged_artifact(directory, horizon):
    #Publish a complete horizon directory only after all checks succeed
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=directory) as temporary:
        staging = Path(temporary) / "artifact"
        staging.mkdir()
        yield staging
        staging.rename(directory / f"h{horizon}")


def save_training_report(directory, metadata, history, validation, labels, scores):
    save_json(directory / "metadata.json", metadata)

    with (directory / "training_logs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    np.savez_compressed(directory / "validation_predictions.npz",
                        engine_id=validation["engine_id"],
                        cycle=validation["cycle"],
                        labels=labels,
                        scores=scores)
