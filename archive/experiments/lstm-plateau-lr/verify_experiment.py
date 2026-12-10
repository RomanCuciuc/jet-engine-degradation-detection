"""Verify the isolated scheduler experiment and compare validation results."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2]
sys.path.insert(0, str(SOURCE))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, log_loss
from modeling import SavedPredictor
from training_common import file_hash, read_json, select_thresholds

torch.set_num_threads(2)
plan = read_json(ROOT / "experiment_plan.json")
rows, metrics = [], []
with np.load(SOURCE / "results/windows_validation.npz") as validation:
    for column, h in enumerate((20, 30, 50)):
        path = ROOT / "scheduled/lstm" / f"h{h}"
        reference = SOURCE / plan["references"][str(h)]
        m, old = read_json(path / "metadata.json"), read_json(reference / "metadata.json")
        assert m["parameters"] == old["parameters"]
        assert m["provenance"] == old["provenance"]
        assert m["architecture"] == old["architecture"]
        assert m["scheduler"] == dict(name="ReduceLROnPlateau", **plan["scheduler"])
        with (path / "training_logs.csv").open() as f:
            history = list(csv.DictReader(f))
        with (reference / "training_logs.csv").open() as f:
            old_history = list(csv.DictReader(f))
        lr, best, bad = m["parameters"]["learning_rate"], float("inf"), 0
        reductions, prefix = [], True
        for i, row in enumerate(history):
            assert float(row["learning_rate_used"]) == lr
            if prefix:
                for key in ("train_loss", "validation_loss"):
                    assert float(row[key]) == float(old_history[i][key])
            loss = float(row["validation_loss"])
            if loss < best:
                best, bad = loss, 0
            else:
                bad += 1
            if bad > 3:
                new_lr = max(lr * 0.5, 1e-5)
                if lr - new_lr > 1e-8:
                    lr = new_lr
                    reductions.append(i + 1)
                    prefix = False
                bad = 0
            assert float(row["learning_rate_next"]) == lr
        losses = np.array([float(r["validation_loss"]) for r in history])
        assert np.isfinite(losses).all()
        assert np.argmin(losses) + 1 == m["best_epoch"]
        assert len(history) == 50 or len(history) - m["best_epoch"] == 10
        with np.load(path / "validation_predictions.npz") as p, np.load(reference / "validation_predictions.npz") as op:
            for key in ("engine_id", "cycle"):
                np.testing.assert_array_equal(p[key], validation[key])
            np.testing.assert_array_equal(p["labels"], validation["labels"][:, column])
            np.testing.assert_allclose(SavedPredictor(path).predict_inputs(validation["lstm"]), p["scores"], rtol=1e-6, atol=1e-7)
            assert select_thresholds(p["labels"], p["scores"]) == m["thresholds"]
            loss, old_loss = float(log_loss(p["labels"], p["scores"])), float(log_loss(op["labels"], op["scores"]))
            assert abs(loss - min(losses)) < 1e-6
            result = dict(horizon=h, reference=reference.relative_to(SOURCE).as_posix(), candidate=path.relative_to(SOURCE).as_posix(), old_log_loss=old_loss, new_log_loss=loss, relative_reduction_percent=100*(old_loss-loss)/old_loss, best_epoch=m["best_epoch"], epochs=len(history), lr_reduction_epochs=reductions, improves=loss < old_loss)
            for policy, values in m["thresholds"].items():
                tn, fp, fn, tp = confusion_matrix(p["labels"], p["scores"] >= values["threshold"]).ravel()
                assert [tn, fp, fn, tp] == [values[k] for k in ("tn", "fp", "fn", "tp")]
                if policy == "validation_fpr":
                    assert values["fpr"] <= 0.05
                metrics.append(dict(horizon=h, policy=policy, **{k:v for k,v in values.items() if k != "fpr_budget"}))
            for key in ("precision", "recall", "f1", "fpr"):
                result["old_"+key] = old["thresholds"]["baseline"][key]
                result["new_"+key] = m["thresholds"]["baseline"][key]
            rows.append(result)
for name, digest in {**read_json(ROOT / "preservation_manifest.json"), **plan["code_sha256"]}.items():
    assert file_hash(SOURCE / name) == digest, name
assert not list(ROOT.rglob(".training.lock"))
with (ROOT / "comparison.json").open("x", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
with (ROOT / "validation_summary.csv").open("x", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
    writer.writeheader()
    writer.writerows(metrics)
print(json.dumps(rows, indent=2))
