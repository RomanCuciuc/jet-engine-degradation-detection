#Train LSTM warning classifiers with validation based early stopping.
import numpy as np
import torch

from config import HORIZONS, LSTM_DEFAULTS
from lstm_training import fit_lstm
from modeling import SavedPredictor, lstm_scores
from training_common import (
    check_options, common_parser, environment, file_hash, load_training_data,
    positive_weight, save_training_report, select_thresholds, staged_artifact, training_run,
)

RELATIVE_TOLERANCE = 1e-6 #0.000001
ABSOLUTE_TOLERANCE = 1e-7 # 0.0001

def main(argv=None):
    parser = common_parser(__doc__)

    for name in ("epochs", "batch_size", "hidden_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=LSTM_DEFAULTS[name])

    parser.add_argument("--learning-rate", type=float, default=LSTM_DEFAULTS["learning_rate"])
    parser.add_argument("--min-delta", type=float, default=LSTM_DEFAULTS["min_delta"])
    parser.add_argument("--plateau-scheduler", action="store_true", help="Use the selected validation-loss learning-rate schedule")

    args = parser.parse_args(argv)

    try:
        check_options(args)
        from artifact_paths import protect_archived_run

        protect_archived_run(args.models_dir, args.run_name)

        if min(args.epochs, args.batch_size, args.hidden_size) < 1:
            raise ValueError("Epochs, batch size and hidden size must be positive")
        if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not np.isfinite(args.min_delta) or args.min_delta < 0:
            raise ValueError("Minimum improvement must be finite and nonnnegative")

        bundles, provenance = load_training_data(args.results_dir, args.data_dir)
        train, validation = bundles["train"], bundles["validation"]

        if args.check_only:
            print("LSTM inputs and configuration verified. No model fitted.")
            return

        with training_run(args, provenance, "lstm") as directory:
            for horizon in args.horizons:
                column = HORIZONS.index(horizon)
                labels, validation_labels = train["labels"][:, column], validation["labels"][:, column]
                weight = positive_weight(labels, args.class_weight)

                #print(f"t weight: {weight}")

                parameters = {name: getattr(args, name) for name in ("hidden_size", "epochs", "batch_size", "learning_rate", "patience", "min_delta", "seed", "threads")}
                scheduler_config = dict(mode="min",
                                        factor=0.5,
                                        patience=3,
                                        threshold=0.0,
                                        threshold_mode="abs",
                                        cooldown=0,
                                        min_lr=1e-5,
                                        eps=1e-8) if args.plateau_scheduler else None

                model, history, best_epoch, elapsed = fit_lstm(
                    train["lstm"],
                    labels,
                    validation["lstm"],
                    validation_labels,
                    **parameters, weight=weight, scheduler_config=scheduler_config)

                scores = lstm_scores(model, validation["lstm"], args.batch_size)
                thresholds = select_thresholds(validation_labels, scores, args.fpr_budget)

                with staged_artifact(directory, horizon) as staging:
                    torch.save(model.state_dict(), staging / "model.pt")

                    metadata = {"schema_version": 1,
                                "model": "lstm",
                                "horizon": horizon,
                                "provenance": provenance,
                                "environment": environment(),
                                "parameters": {**parameters, "optimizer": "Adam", "gradient_clip_norm": 5.0,
                                               "positive_weight": weight, "loss": "BCEWithLogitsLoss"},
                                "architecture": {"input_size": train["lstm"].shape[2], "hidden_size": args.hidden_size},
                                "scheduler": {"name": "ReduceLROnPlateau", **scheduler_config} if scheduler_config else None,
                                "class_weight_policy": args.class_weight,
                                "best_epoch": best_epoch,
                                "training_seconds": elapsed,
                                "device": "cpu",
                                "thresholds": thresholds,
                                "model_sha256": file_hash(staging / "model.pt")}

                    save_training_report(staging, metadata, history, validation, validation_labels, scores)
                    reloaded = SavedPredictor(staging).predict_inputs(validation["lstm"], args.batch_size)

                    np.testing.assert_allclose(
                        scores,
                        reloaded,
                        rtol=RELATIVE_TOLERANCE,
                        atol=ABSOLUTE_TOLERANCE)

                print(f"saved LSTM H={horizon} to {directory / f'h{horizon}'}", flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, AssertionError) as error:
        parser.exit(1, f"LSTM training failed: {error}\n")


if __name__ == "__main__":
    main()
