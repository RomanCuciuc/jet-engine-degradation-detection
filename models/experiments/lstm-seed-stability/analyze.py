"""Verify paired seed runs and summarize validation sensitivity, without seed selection."""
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


def write_csv(name, rows):
    with (ROOT / name).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(values):
    a = np.array(values, dtype=float)
    return dict(mean=float(a.mean()), sample_std=float(a.std(ddof=1)), minimum=float(a.min()), maximum=float(a.max()))


def main():
    torch.set_num_threads(2)
    plan = read_json(ROOT / "experiment_plan.json")
    rows, policy_rows, histories = [], [], {}
    with np.load(SOURCE / "results/windows_validation.npz", allow_pickle=False) as v:
        for seed in [*plan["training_seeds"], 42]:
            for h in (20, 30, 50):
                col = (20, 30, 50).index(h)
                ref = read_json(SOURCE / plan["reference_paths"][str(h)] / "metadata.json")
                for variant in ("fixed", "scheduled"):
                    if seed == 42:
                        path = SOURCE / (plan["reference_paths"][str(h)] if variant == "fixed" else f"models/experiments/lstm-plateau-lr/scheduled/lstm/h{h}")
                    else:
                        path = ROOT / f"{variant}-seed{seed}" / "lstm" / f"h{h}"
                    m = read_json(path / "metadata.json")
                    assert m["parameters"] == dict(ref["parameters"], seed=seed)
                    assert m["provenance"] == ref["provenance"]
                    assert m["architecture"] == ref["architecture"]
                    assert m["class_weight_policy"] == "none" and m["device"] == "cpu"
                    if variant == "scheduled":
                        assert m["scheduler"] == dict(name="ReduceLROnPlateau", **plan["scheduler"])
                    else:
                        assert "scheduler" not in m
                    assert file_hash(SOURCE / "results/windows_validation.npz") == m["provenance"]["input_hashes"]["windows_validation.npz"]
                    with (path / "training_logs.csv").open() as f:
                        hist = list(csv.DictReader(f))
                    histories[seed,h,variant] = hist
                    losses = np.array([float(r["validation_loss"]) for r in hist])
                    assert np.isfinite(losses).all() and np.argmin(losses)+1 == m["best_epoch"]
                    assert len(hist) == 50 or len(hist)-m["best_epoch"] == 10
                    with np.load(path / "validation_predictions.npz", allow_pickle=False) as p:
                        for key in ("engine_id", "cycle"):
                            np.testing.assert_array_equal(p[key], v[key])
                        np.testing.assert_array_equal(p["labels"], v["labels"][:, col])
                        np.testing.assert_allclose(SavedPredictor(path).predict_inputs(v["lstm"]), p["scores"], rtol=1e-6, atol=1e-7)
                        loss = float(log_loss(p["labels"], p["scores"]))
                        assert abs(loss-min(losses)) < 1e-6
                        assert select_thresholds(p["labels"], p["scores"]) == m["thresholds"]
                        rows.append(dict(seed=seed,horizon=h,variant=variant,path=path.relative_to(SOURCE).as_posix(),
                            log_loss=loss,best_epoch=m["best_epoch"],epochs=len(hist),reached_epoch_limit=len(hist)==50,
                            training_seconds=m["training_seconds"],**{k:m["thresholds"]["baseline"][k] for k in ("precision","recall","f1","fpr")}))
                        for policy, values in m["thresholds"].items():
                            tn,fp,fn,tp = confusion_matrix(p["labels"], p["scores"] >= values["threshold"]).ravel()
                            assert [tn,fp,fn,tp] == [values[k] for k in ("tn","fp","fn","tp")]
                            if policy == "validation_fpr":
                                assert values["fpr"] <= .05
                            policy_rows.append(dict(seed=seed,horizon=h,variant=variant,policy=policy,**{k:val for k,val in values.items() if k != "fpr_budget"}))
                fixed, scheduled = histories[seed,h,"fixed"], histories[seed,h,"scheduled"]
                lr, best, bad, prefix = ref["parameters"]["learning_rate"], float("inf"), 0, True
                for i,r in enumerate(scheduled):
                    assert float(r["learning_rate_used"]) == lr
                    if prefix:
                        for k in ("train_loss","validation_loss"):
                            assert float(r[k]) == float(fixed[i][k])
                    value = float(r["validation_loss"])
                    if value < best:
                        best,bad = value,0
                    else:
                        bad += 1
                    if bad > 3:
                        new_lr=max(lr*.5,1e-5)
                        if lr-new_lr > 1e-8:
                            lr,prefix=new_lr,False
                        bad=0
                    assert float(r["learning_rate_next"]) == lr
    pairs=[]
    for seed in [*plan["training_seeds"],42]:
        for h in (20,30,50):
            f=next(r for r in rows if r["seed"]==seed and r["horizon"]==h and r["variant"]=="fixed")
            s=next(r for r in rows if r["seed"]==seed and r["horizon"]==h and r["variant"]=="scheduled")
            pairs.append(dict(seed=seed,horizon=h,fixed_loss=f["log_loss"],scheduled_loss=s["log_loss"],
                loss_delta=s["log_loss"]-f["log_loss"],relative_reduction_percent=100*(f["log_loss"]-s["log_loss"])/f["log_loss"],
                **{k+"_delta_pp":100*(s[k]-f[k]) for k in ("precision","recall","f1","fpr")}))
    aggregate=[]
    for h in (20,30,50):
        p=[r for r in pairs if r["horizon"]==h and r["seed"]!=42]
        result=dict(horizon=h,seeds=plan["training_seeds"],scheduled_wins=sum(r["loss_delta"] < -1e-12 for r in p),
                    ties=sum(abs(r["loss_delta"]) <= 1e-12 for r in p),scheduled_losses=sum(r["loss_delta"] > 1e-12 for r in p),
                    paired_loss_delta=stats([r["loss_delta"] for r in p]))
        for variant in ("fixed","scheduled"):
            r=[r for r in rows if r["horizon"]==h and r["seed"]!=42 and r["variant"]==variant]
            result[variant]={k:stats([x[k] for x in r]) for k in ("log_loss","precision","recall","f1","fpr")}
        aggregate.append(result)
    for name,digest in {**read_json(ROOT/"preservation_manifest.json"),**plan["code_sha256"]}.items():
        assert file_hash(SOURCE/name)==digest,name
    assert not list(ROOT.rglob(".training.lock"))
    write_csv("validation_runs.csv",rows)
    write_csv("threshold_policies.csv",policy_rows)
    write_csv("paired_comparison.csv",pairs)
    with (ROOT/"aggregate.json").open("x",encoding="utf-8") as f:
        json.dump(aggregate,f,indent=2)
    with (ROOT/"verification.json").open("x",encoding="utf-8") as f:
        json.dump(dict(new_models_verified=18,reference_models_verified=6,paired_prefix_exact=True,scheduler_replayed=True,
                       prediction_reload_verified=True,metrics_verified=True,prior_artifacts_unchanged=True,split_seed=42,
                       held_out_evaluated=False,official_test_evaluated=False,best_seed_selected=False),f,indent=2)
    print(json.dumps(dict(pairs=pairs,summary=[{k:v for k,v in a.items() if k not in ("fixed","scheduled")} for a in aggregate]),indent=2))


if __name__ == "__main__":
    main()
