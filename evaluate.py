"""Evaluate frozen FD001 models and export reproducible cycle and engine results."""
import argparse
import csv
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR, HORIZONS
from modeling import SavedPredictor
from preprocessing import load_trajectories, remaining_life, prepare_windows, save_json
from training_common import read_json, file_hash, validation_metrics


def engine_metrics(cycles, rul, predictions, horizon, censored=False):
    failure = int(cycles[0] + rul[0])
    alarms = cycles[predictions == 1]
    valid = cycles[(predictions == 1) & (rul <= horizon) & (rul > 0)]
    opportunity = bool(np.any((rul <= horizon) & (rul > 0)))
    first = int(alarms[0]) if len(alarms) else None
    first_valid = int(valid[0]) if len(valid) else None

    return dict(
        true_failure_cycle=failure, last_observed_cycle=int(cycles[-1]),
        first_warning_cycle=first, raw_first_warning_lead_time=failure-first if first is not None else None,
        first_valid_warning_cycle=first_valid,
        valid_warning_lead_time=failure-first_valid if first_valid is not None else None,
        observed_warning_opportunity=opportunity, valid_advance_warning_detected=bool(len(valid)),
        premature_warning_count=int(np.sum((predictions == 1) & (rul > horizon))),
        missed_advance_warning=not bool(len(valid)) if not censored else None,
        censored=censored,
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run_dir, data_dir=DATA_DIR, output_dir=None, run_kind="verification"):
    run_dir, data_dir = Path(run_dir), Path(data_dir)

    if run_kind not in ("verification", "experiment"):
        raise ValueError("Unknown run kind")
    if "smoke" in run_dir.name.lower() and run_kind != "verification":
        raise ValueError("Smoke models can only produce verification results")

    target = Path(output_dir) if output_dir else RESULTS_DIR / "evaluations" / run_dir.name

    if target.exists():
        raise ValueError("Evaluation output already exists. Select a new --output-dir.")

    manifest = read_json(run_dir / "run.json")

    provenance = manifest["provenance"]
    config = provenance["preparation"]

    for name, info in config["dataset_files"].items():
        if file_hash(data_dir / name) != info["sha256"]:
            raise ValueError(f"Dataset identity differs: {name}")

    train = load_trajectories(data_dir / "train_FD001.txt")
    held = train[np.isin(train[:, 0], provenance["splits"]["held_out"])]
    test = load_trajectories(data_dir / "test_FD001.txt")

    sources = {
        "held_out": ("train_FD001", held, remaining_life(held)),
        "official_test": ("test_FD001", test, remaining_life(test, np.loadtxt(data_dir / "RUL_FD001.txt"))),
    }
    predictors = {}

    for model in ("xgboost", "lstm"):
        for horizon in HORIZONS:
            predictor = SavedPredictor(run_dir / model / f"h{horizon}")
            if predictor.metadata["provenance"] != provenance:
                raise ValueError("Model provenance differs from run manifest")
            if predictor.kind != model or predictor.metadata["horizon"] != horizon:
                raise ValueError("Model identity differs from its directory")
            predictors[model, horizon] = predictor

    predictions, engines, metrics = [], [], []
    torch.set_num_threads(2)

    for split, (source, rows, rul) in sources.items():
        start = time.perf_counter()
        bundle = prepare_windows(rows, rul, provenance["preprocessing"], config["window"])
        preparation_seconds = time.perf_counter() - start

        for (model, horizon), predictor in predictors.items():
            if model == "xgboost":
                predictor.model.set_params(n_jobs=2)

            start = time.perf_counter()
            scores = predictor.predict_inputs(bundle[model], batch_size=128)
            seconds = time.perf_counter() - start
            labels = (bundle["rul"] <= horizon).astype(int)

            for policy, threshold_info in predictor.metadata["thresholds"].items():
                threshold = threshold_info["threshold"]
                decisions = (scores >= threshold).astype(int)
                common = dict(run_name=run_dir.name, run_kind=run_kind, source=source,
                              split=split, horizon=horizon, model=model, threshold_policy=policy)

                for i in range(len(scores)):
                    predictions.append(dict(common, engine_id=int(bundle["engine_id"][i]),
                        cycle=int(bundle["cycle"][i]), threshold=threshold, warning_score=float(scores[i]),
                        predicted_label=int(decisions[i]), true_label=int(labels[i]), true_rul=int(bundle["rul"][i])))

                group = []
                #for i in range(len(scores))


                for engine in np.unique(bundle["engine_id"]):
                    mask = bundle["engine_id"] == engine
                    entry = dict(common, engine_id=int(engine), **engine_metrics(
                        bundle["cycle"][mask], bundle["rul"][mask], decisions[mask], horizon,
                        censored=split == "official_test"))

                    engines.append(entry)
                    group.append(entry)

                detected = [e["valid_warning_lead_time"] for e in group if e["valid_advance_warning_detected"]]
                raw_leads = [e["raw_first_warning_lead_time"] for e in group
                             if e["raw_first_warning_lead_time"] is not None]

                row = dict(common, **validation_metrics(labels, scores, threshold))

                row.update(
                    accuracy=float(np.mean(decisions == labels)), windows=len(scores), engines=len(group),
                    normal_windows=int(np.sum(labels == 0)), warning_windows=int(np.sum(labels == 1)),
                    raw_warning_engines=len(raw_leads),
                    mean_raw_lead_time=float(np.mean(raw_leads)) if raw_leads else None,
                    median_raw_lead_time=float(np.median(raw_leads)) if raw_leads else None,
                    detected_engines=len(detected), observed_opportunity_engines=sum(e["observed_warning_opportunity"] for e in group),
                    detection_coverage=len(detected)/len(group) if split == "held_out" else None,
                    missed_engines=len(group)-len(detected) if split == "held_out" else None,
                    mean_valid_lead_time=float(np.mean(detected)) if detected else None,
                    median_valid_lead_time=float(np.median(detected)) if detected else None,
                    premature_alarm_engines=sum(e["premature_warning_count"] > 0 for e in group),
                    premature_alarm_incidence=sum(e["premature_warning_count"] > 0 for e in group)/len(group),
                    inference_seconds=seconds, preparation_seconds=preparation_seconds,
                    preparation_and_inference_seconds=preparation_seconds+seconds,
                    training_seconds=predictor.metadata["training_seconds"], batch_size=128, threads=2,
                )
                metrics.append(row)
    paired = []

    for left in engines:
        if left["model"] != "xgboost":
            continue
        right = next(e for e in engines if e["model"] == "lstm" and all(
            e[k] == left[k] for k in ("split", "engine_id", "horizon", "threshold_policy")))
        a, b = left["valid_warning_lead_time"], right["valid_warning_lead_time"]

        outcome = ("tie" if a == b else "lstm_earlier" if b > a else "xgboost_earlier") if a is not None and b is not None else (
            "only_xgboost" if a is not None else "only_lstm" if b is not None else "neither")

        detail = {f"{model}_{key}": entry[key] for model, entry in (("xgboost", left), ("lstm", right))
                  for key in ("first_warning_cycle", "first_valid_warning_cycle", "premature_warning_count")}

        paired.append({k: left[k] for k in ("run_name", "run_kind", "source", "split", "engine_id", "horizon", "threshold_policy", "true_failure_cycle")} |
                      dict(xgboost_lead_time=a, lstm_lead_time=b, lead_time_difference=b-a if a is not None and b is not None else None,
                           outcome=outcome, censored=left["censored"]) | detail)

    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary) / "evaluation"
        staging.mkdir()
        for name, values in (("predictions", predictions), ("metrics", metrics), ("engine_metrics", engines), ("paired_metrics", paired)):
            write_csv(staging / f"{name}.csv", values)

        save_json(staging / "evaluation_config.json", {
            "schema_version": 1, "run_name": run_dir.name, "run_kind": run_kind,
            "provenance": provenance,
            "evaluation_environment": {"python": platform.python_version(), "platform": platform.platform(),
                                       "processor": platform.processor(), "numpy": np.__version__, "torch": torch.__version__},
            "model_metadata": {f"{model}_h{h}": p.metadata for (model, h), p in predictors.items()},
            "timing": "CPU, two threads; preparation includes both representations; inference excludes loading",
            "result_hashes": {path.name: file_hash(path) for path in staging.glob("*.csv")},
        })
        staging.rename(target)

    print(f"Saved evaluation to {target}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-kind", choices=("verification", "experiment"), default="verification",
                        help="Verification results are separate from research experiments (default: verification)")
    args = parser.parse_args()
    try:
        evaluate(args.models_dir / args.run_name, args.data_dir, args.output_dir, args.run_kind)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
