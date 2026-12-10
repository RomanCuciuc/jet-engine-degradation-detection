"""Run a single L2 regularization hypothesis against frozen XGBoost references."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2]
sys.path.insert(0, str(SOURCE))

import numpy as np
from xgboost import XGBClassifier

from modeling import SavedPredictor
from training_common import (
    environment, file_hash, load_training_data, read_json,
    save_training_report, select_thresholds, staged_artifact, training_run,
)


def main():
    plan = read_json(ROOT / "experiment_plan.json")
    for name, digest in plan["code_sha256"].items():
        assert file_hash(SOURCE / name) == digest, name
    bundles, provenance = load_training_data()
    train, validation = bundles["train"], bundles["validation"]
    args = SimpleNamespace(models_dir=ROOT, run_name="lambda3", seed=42,
                           fpr_budget=0.05, horizons=[20, 30, 50])
    with training_run(args, provenance, "xgboost") as directory:
        for column, horizon in enumerate(args.horizons):
            reference = SOURCE / plan["references"][str(horizon)]
            original = read_json(reference / "metadata.json")
            assert original["provenance"] == provenance
            parameters = dict(original["parameters"], reg_lambda=3.0)
            assert parameters["n_estimators"] == 1000
            labels = train["labels"][:, column]
            validation_labels = validation["labels"][:, column]
            model = XGBClassifier(**parameters)
            started = time.perf_counter()
            model.fit(train["xgboost"], labels,
                      eval_set=[(train["xgboost"], labels),
                                (validation["xgboost"], validation_labels)],
                      verbose=False)
            elapsed = time.perf_counter() - started
            scores = model.predict_proba(validation["xgboost"])[:, 1].astype(np.float64)
            losses = model.evals_result()
            history = [dict(iteration=i + 1, train_loss=tr, validation_loss=va)
                       for i, (tr, va) in enumerate(zip(
                           losses["validation_0"]["logloss"],
                           losses["validation_1"]["logloss"]))]
            assert np.isfinite([[r["train_loss"], r["validation_loss"]]
                                for r in history]).all()
            with staged_artifact(directory, horizon) as staging:
                model.save_model(staging / "model.json")
                (staging / "booster_config.json").write_text(
                    model.get_booster().save_config(), encoding="utf-8")
                metadata = dict(
                    schema_version=1, model="xgboost", horizon=horizon,
                    provenance=provenance, environment=environment(),
                    parameters=parameters, class_weight_policy="none",
                    best_iteration=model.best_iteration, training_seconds=elapsed,
                    device="cpu", thresholds=select_thresholds(validation_labels, scores),
                    model_sha256=file_hash(staging / "model.json"))
                save_training_report(staging, metadata, history, validation,
                                     validation_labels, scores)
                np.testing.assert_allclose(
                    SavedPredictor(staging).predict_inputs(validation["xgboost"]),
                    scores, rtol=1e-6, atol=1e-7)
            print(f"Saved XGBoost H={horizon}; best round={model.best_iteration + 1}", flush=True)


if __name__ == "__main__":
    main()
