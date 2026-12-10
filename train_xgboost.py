#Train XGBoost classifiers using engine separated train and validation data.
import time

import numpy as np
from xgboost import XGBClassifier

from config import HORIZONS, XGBOOST_DEFAULTS
from modeling import SavedPredictor
from training_common import (
    check_options, common_parser, environment, file_hash, load_training_data,
    positive_weight, save_training_report, select_thresholds, staged_artifact, training_run,
)

RELATIVE_TOLERANCE = 1e-6 # 0.000001
ABSOLUTE_TOLERANCE = 1e-7 # 0.0001
TOLERANCE = 1e-6 #1e-7

def main(argv=None):
    parser = common_parser(__doc__)
    parser.add_argument("--estimators", type=int, default=XGBOOST_DEFAULTS["estimators"])
    parser.add_argument("--max-depth", type=int, default=XGBOOST_DEFAULTS["max_depth"])
    parser.add_argument("--learning-rate", type=float, default=XGBOOST_DEFAULTS["learning_rate"])
    parser.add_argument("--reg-lambda", type=float, default=1.0)

    args = parser.parse_args(argv)

    try:
        check_options(args)

        from artifact_paths import protect_archived_run

        protect_archived_run(args.models_dir, args.run_name)

        if not np.isfinite(args.reg_lambda) or args.reg_lambda < 0:
            raise ValueError("reg_lambda must be finite and nonnegative")

        if args.estimators < 1 or args.max_depth < 1 or not 0 < args.learning_rate <= 1:
            raise ValueError("Estimators/depth must be positive and learning rate must be in (0, 1]")

        bundles, provenance = load_training_data(args.results_dir, args.data_dir)
        train, validation = bundles["train"], bundles["validation"]

        if args.check_only:
            print("XGBoost inputs and configuration verified. No model fitted.")
            return

        with training_run(args, provenance, "xgboost") as directory:
            for horizon in args.horizons:
                column = HORIZONS.index(horizon)

                labels, validation_labels = train["labels"][:, column], validation["labels"][:, column]
                weight = positive_weight(labels, args.class_weight)
                #print(f"X Weight: {weight}")

                parameters = dict(n_estimators=args.estimators,
                                  reg_lambda=args.reg_lambda,
                                  max_depth=args.max_depth,
                                  learning_rate=args.learning_rate,
                                  objective="binary:logistic",
                                  eval_metric="logloss",
                                  tree_method="hist",
                                  device="cpu",
                                  n_jobs=args.threads,
                                  random_state=args.seed,
                                  scale_pos_weight=weight,
                                  early_stopping_rounds=args.patience)

                model = XGBClassifier(**parameters)
                start = time.perf_counter()

                model.fit(train["xgboost"], labels,
                          eval_set=[(train["xgboost"], labels), (validation["xgboost"], validation_labels)],
                          verbose=False)

                elapsed = time.perf_counter() - start
                scores = model.predict_proba(validation["xgboost"])[:, 1].astype(np.float64)
                losses = model.evals_result()

                history = [{"iteration": i + 1, "train_loss": tr, "validation_loss": va}
                           for i, (tr, va) in enumerate(zip(losses["validation_0"]["logloss"],
                                                          losses["validation_1"]["logloss"]))]

                if not np.isfinite([[row["train_loss"], row["validation_loss"]] for row in history]).all():
                    raise ValueError("Nonfinite XGBoost learning history")

                thresholds = select_thresholds(validation_labels, scores, args.fpr_budget)

                with staged_artifact(directory, horizon) as staging:
                    model.save_model(staging / "model.json")

                    metadata = {"schema_version": 1,
                                "model": "xgboost",
                                "horizon": horizon,
                                "provenance": provenance,
                                "environment": environment(),
                                "parameters": parameters,
                                "class_weight_policy": args.class_weight,
                                "best_iteration": model.best_iteration,
                                "training_seconds": elapsed,
                                "device": "cpu",
                                #"device": "gpu",
                                "thresholds": thresholds,
                                "model_sha256": file_hash(staging / "model.json")}

                    save_training_report(staging, metadata, history, validation, validation_labels, scores)
                    reloaded = SavedPredictor(staging).predict_inputs(validation["xgboost"])

                    np.testing.assert_allclose(
                        scores,
                        reloaded,
                        rtol=RELATIVE_TOLERANCE,
                        atol=ABSOLUTE_TOLERANCE)

                print(f"Saved XGBoost H={horizon} to {directory / f'h{horizon}'}", flush=True)

    except (OSError, ValueError, RuntimeError, KeyError, AssertionError) as error:
        parser.exit(1, f"XGBoost training failed: {error}\n")


if __name__ == "__main__":
    main()
