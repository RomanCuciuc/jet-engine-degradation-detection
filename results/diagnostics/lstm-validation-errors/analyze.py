"""Descriptive error audit of frozen LSTM predictions on validation only."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2]
sys.path.insert(0, str(SOURCE))

import numpy as np
import torch
from sklearn.metrics import log_loss
from modeling import SavedPredictor
from training_common import file_hash, read_json, validation_metrics

REFERENCES = {
    20: "models/experiments/lstm-plateau-lr/scheduled/lstm/h20",
    30: "models/baseline-cpu/lstm/h30",
    50: "models/experiments/lstm-plateau-lr/scheduled/lstm/h50",
}


def save_csv(name, rows):
    with (ROOT / name).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def runs(mask, cycles):
    positions = np.flatnonzero(mask)
    if not len(positions):
        return []
    groups = np.split(positions, np.flatnonzero(np.diff(cycles[positions]) != 1) + 1)
    return [dict(start_cycle=int(cycles[g[0]]), end_cycle=int(cycles[g[-1]]), length=len(g)) for g in groups]


def main():
    torch.set_num_threads(2)
    protected = {str(p.relative_to(SOURCE)): file_hash(p) for p in (SOURCE / "models").rglob("*") if p.is_file()}
    summary, engine_rows, bands, errors = [], [], [], []
    with np.load(SOURCE / "results/windows_validation.npz", allow_pickle=False) as v:
        ids, cycles, rul = v["engine_id"], v["cycle"], v["rul"]
        assert len(ids) == 2875 and len(np.unique(ids)) == 15
        for col, (h, ref) in enumerate(REFERENCES.items()):
            directory = SOURCE / ref
            m = read_json(directory / "metadata.json")
            assert file_hash(SOURCE / "results/windows_validation.npz") == m["provenance"]["input_hashes"]["windows_validation.npz"]
            np.testing.assert_array_equal(np.sort(np.unique(ids)), np.sort(m["provenance"]["splits"]["validation"]))
            with np.load(directory / "validation_predictions.npz", allow_pickle=False) as p:
                for key in ("engine_id", "cycle"):
                    np.testing.assert_array_equal(p[key], v[key])
                y, scores = p["labels"], p["scores"]
                np.testing.assert_array_equal(y, (rul <= h).astype(int))
                np.testing.assert_array_equal(y, v["labels"][:, col])
                np.testing.assert_allclose(SavedPredictor(directory).predict_inputs(v["lstm"]), scores, rtol=1e-6, atol=1e-7)
                q = np.clip(scores, np.finfo(np.float64).eps, 1-np.finfo(np.float64).eps)
                loss = -(y*np.log(q)+(1-y)*np.log1p(-q))
                assert abs(loss.mean() - log_loss(y, scores)) < 1e-12
                margin = rul - h
                for policy, saved in m["thresholds"].items():
                    threshold = saved["threshold"]
                    measured = validation_metrics(y, scores, threshold)
                    assert measured == {k:val for k,val in saved.items() if k != "fpr_budget"}
                    pred = scores >= threshold
                    fp, fn = pred & (y == 0), ~pred & (y == 1)
                    wrong = fp | fn
                    near = np.abs(margin) <= 5
                    confident = (fp & (scores >= .9)) | (fn & (scores <= .1))
                    local = []
                    for eid in np.unique(ids):
                        mask = ids == eid
                        assert np.all(np.diff(cycles[mask]) == 1)
                        assert len(np.unique(cycles[mask]+rul[mask])) == 1
                        r = dict(horizon=h, policy=policy, engine_id=int(eid), windows=int(mask.sum()),
                                 log_loss=float(loss[mask].mean()), total_log_loss=float(loss[mask].sum()),
                                 errors=int(wrong[mask].sum()), near_boundary_errors=int((wrong & near & mask).sum()),
                                 confident_errors=int((confident & mask).sum()),
                                 **validation_metrics(y[mask], scores[mask], threshold))
                        for kind, flags in (("fp", fp), ("fn", fn)):
                            streaks = runs(flags[mask], cycles[mask])
                            longest = max(streaks, key=lambda s:s["length"], default=dict(start_cycle=0,end_cycle=0,length=0))
                            r["longest_"+kind+"_run"] = longest["length"]
                            r["longest_"+kind+"_start"] = longest["start_cycle"]
                            r["longest_"+kind+"_end"] = longest["end_cycle"]
                        engine_rows.append(r)
                        local.append(r)
                    masks = [("RUL-H <= -11", margin <= -11), ("-10 <= RUL-H <= -6", (margin >= -10)&(margin <= -6)),
                             ("-5 <= RUL-H <= 0", (margin >= -5)&(margin <= 0)), ("1 <= RUL-H <= 5", (margin >= 1)&(margin <= 5)),
                             ("6 <= RUL-H <= 10", (margin >= 6)&(margin <= 10)), ("RUL-H >= 11", margin >= 11)]
                    assert sum(int(mask.sum()) for _,mask in masks) == len(y)
                    for name, mask in masks:
                        bands.append(dict(horizon=h,policy=policy,band=name,windows=int(mask.sum()),errors=int((wrong&mask).sum()),
                                          fp=int((fp&mask).sum()),fn=int((fn&mask).sum()),error_rate=float(wrong[mask].mean()) if mask.any() else None))
                    for i in np.flatnonzero(wrong):
                        errors.append(dict(horizon=h,policy=policy,engine_id=int(ids[i]),cycle=int(cycles[i]),rul=int(rul[i]),
                                           distance_from_boundary=int(margin[i]),label=int(y[i]),score=float(scores[i]),threshold=threshold,
                                           error_type="FP" if fp[i] else "FN",near_boundary=bool(near[i]),confident_error=bool(confident[i]),log_loss=float(loss[i])))
                    top_errors = sorted(local,key=lambda r:(-r["errors"],r["engine_id"]))[:3]
                    top_loss = sorted(local,key=lambda r:(-r["total_log_loss"],r["engine_id"]))[:3]
                    summary.append(dict(horizon=h,policy=policy,reference=ref,**measured,log_loss=float(loss.mean()),
                        total_errors=int(wrong.sum()),near_boundary_windows=int(near.sum()),near_boundary_errors=int((wrong&near).sum()),
                        far_fp=int((fp & (margin>10)).sum()),deep_fn=int((fn & (margin < -10)).sum()),
                        confident_fp=int((fp&(scores>=.9)).sum()),confident_fn=int((fn&(scores<=.1)).sum()),
                        confident_far_errors=int((confident & (np.abs(margin)>10)).sum()),
                        last_six_cycles_windows=int((rul<=5).sum()),last_six_cycles_fn=int((fn&(rul<=5)).sum()),
                        top3_error_engines=[r["engine_id"] for r in top_errors],top3_error_count=sum(r["errors"] for r in top_errors),
                        top3_loss_engines=[r["engine_id"] for r in top_loss],top3_loss_share=sum(r["total_log_loss"] for r in top_loss)/loss.sum()))
                    assert sum(r["errors"] for r in local) == int(wrong.sum())
    for name,digest in protected.items():
        assert file_hash(SOURCE/name) == digest
    for name,rows in (("engine_metrics.csv",engine_rows),("boundary_bands.csv",bands),("errors.csv",errors)):
        save_csv(name, rows)
    with (ROOT / "summary.json").open("x",encoding="utf-8") as f:
        json.dump(dict(split="validation",window=20,near_boundary_definition="abs(RUL-H)<=5",far_definition="abs(RUL-H)>10",
                       confident_error_definition="FP with score>=0.9 or FN with score<=0.1; scores are not calibrated confidence guarantees",
                       references=REFERENCES,models_unchanged=True,training_performed=False,independent_evaluation=False,results=summary),f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
