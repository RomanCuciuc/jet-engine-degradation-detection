"""Verify the six-model repeat and compare it with the original baseline."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT.parents[1]
sys.path.insert(0, str(SOURCE))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, log_loss
from modeling import SavedPredictor
from training_common import file_hash, read_json, select_thresholds


def save_csv(name, rows):
    with (ROOT/name).open("x", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    torch.set_num_threads(2)
    plan=read_json(ROOT/"selection_plan.json")
    assert read_json(ROOT/"run.json")==read_json(SOURCE/"models/baseline-cpu/run.json")
    comparisons, metrics, reviews=[],[],[]
    with np.load(SOURCE/"results/windows_validation.npz", allow_pickle=False) as v:
        for h in (20,30,50):
            for kind in ("xgboost","lstm"):
                selected=next(r for r in plan["models"] if r["horizon"]==h and r["model"]==kind)
                path=ROOT/kind/f"h{h}"
                ref=SOURCE/selected["reference"]
                baseline=SOURCE/"models/baseline-cpu"/kind/f"h{h}"
                m,rm,bm=read_json(path/"metadata.json"),read_json(ref/"metadata.json"),read_json(baseline/"metadata.json")
                expected=dict(rm["parameters"])
                if kind=="xgboost":
                    expected.setdefault("reg_lambda",1.0)
                assert m["parameters"]==expected and m["provenance"]==rm["provenance"]
                assert m.get("scheduler")==rm.get("scheduler")
                assert file_hash(SOURCE/"results/windows_validation.npz")==m["provenance"]["input_hashes"]["windows_validation.npz"]
                predictor=SavedPredictor(path)
                if kind=="xgboost":
                    predictor.model.set_params(n_jobs=2)
                with np.load(path/"validation_predictions.npz") as p, np.load(ref/"validation_predictions.npz") as rp:
                    for key in ("engine_id","cycle"):
                        np.testing.assert_array_equal(p[key],v[key])
                    np.testing.assert_array_equal(p["labels"],v["labels"][:,(20,30,50).index(h)])
                    np.testing.assert_allclose(predictor.predict_inputs(v[kind]),p["scores"],rtol=1e-6,atol=1e-7)
                    np.testing.assert_array_equal(p["scores"],rp["scores"])
                    assert select_thresholds(p["labels"],p["scores"])==m["thresholds"]==rm["thresholds"]
                    loss=float(log_loss(p["labels"],p["scores"]))
                    with (path/"training_logs.csv").open() as f:hist=list(csv.DictReader(f))
                    with (ref/"training_logs.csv").open() as f:rhist=list(csv.DictReader(f))
                    assert len(hist)==len(rhist)
                    for a,b in zip(hist,rhist):
                        for key in ("train_loss","validation_loss"):
                            assert float(a[key])==float(b[key])
                    best=m["best_iteration"]+1 if kind=="xgboost" else m["best_epoch"]
                    assert np.argmin([float(r["validation_loss"]) for r in hist])+1==best
                    assert len(hist)-best==10 and abs(loss-float(hist[best-1]["validation_loss"]))<1e-6
                    reviews.append(dict(model=kind,horizon=h,reference=selected["reference"],log_loss=loss,best_step=best,training_steps=len(hist),training_seconds=m["training_seconds"],exact_reference_prediction_match=True))
                    for policy,values in m["thresholds"].items():
                        tn,fp,fn,tp=confusion_matrix(p["labels"],p["scores"]>=values["threshold"]).ravel()
                        assert [tn,fp,fn,tp]==[values[k] for k in ("tn","fp","fn","tp")]
                        if policy=="validation_fpr":assert values["fpr"]<=.05
                        metrics.append(dict(model=kind,horizon=h,policy=policy,**{k:val for k,val in values.items() if k!='fpr_budget'},validation_log_loss=loss))
                row=dict(model=kind,horizon=h)
                for k in ("precision","recall","f1","fpr"):
                    row["baseline_"+k]=bm["thresholds"]["baseline"][k]
                    row["current_"+k]=m["thresholds"]["baseline"][k]
                    row[k+"_delta_pp"]=100*(row["current_"+k]-row["baseline_"+k])
                comparisons.append(row)
    for name,digest in {**read_json(ROOT/"preservation_manifest.json"),**plan["code_sha256"]}.items():
        assert file_hash(SOURCE/name)==digest,name
    assert not (ROOT/".training.lock").exists()
    save_csv("baseline_comparison.csv",comparisons)
    save_csv("validation_summary.csv",metrics)
    with (ROOT/"validation_review.json").open("x",encoding="utf-8") as f:
        json.dump(dict(models=reviews,prior_artifacts_unchanged=True,main_code_unchanged=True,independent_evaluation=False),f,indent=2)
    print(json.dumps(dict(comparison=comparisons,review=reviews),indent=2))


if __name__=="__main__":
    main()
