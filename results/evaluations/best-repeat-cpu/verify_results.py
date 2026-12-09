"""Independently audit frozen evaluation CSVs and aggregate paired outcomes."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2]
MODEL = SOURCE / "models/best-repeat-cpu"
read = lambda p: json.loads(p.read_text(encoding="utf-8"))
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
frozen = read(MODEL / "frozen_manifest.json")
for name, value in frozen["artifact_sha256"].items():
    assert digest(MODEL/name) == value
for name, value in frozen["evaluation_code_sha256"].items():
    assert digest(SOURCE/name) == value
config = read(ROOT/"evaluation_config.json")
for name,value in config["result_hashes"].items():
    assert digest(ROOT/name) == value
p = pd.read_csv(ROOT/"predictions.csv")
m = pd.read_csv(ROOT/"metrics.csv")
e = pd.read_csv(ROOT/"engine_metrics.csv")
paired = pd.read_csv(ROOT/"paired_metrics.csv")
keys = ["split","model","horizon","threshold_policy"]
assert len(m)==24 and set(p.run_kind)=={"experiment"}
assert not p.duplicated(keys+["engine_id","cycle"]).any()
records = {}
def close(a,b):
    assert (pd.isna(a) and pd.isna(b)) or np.isclose(a,b,rtol=1e-10,atol=1e-10), (a,b)
for key,g in p.groupby(keys):
    split,model,h,policy=key
    row=m.set_index(keys).loc[key]
    meta=next(x for x in frozen["models"] if x["model"]==model and x["horizon"]==h)
    threshold=meta["thresholds"][policy]["threshold"]
    assert np.allclose(g.threshold,threshold,rtol=0,atol=1e-15)
    assert np.array_equal(g.predicted_label.to_numpy(),(g.warning_score.to_numpy()>=threshold).astype(int))
    assert np.array_equal(g.true_label.to_numpy(),(g.true_rul.to_numpy()<=h).astype(int))
    tn,fp,fn,tp=confusion_matrix(g.true_label,g.predicted_label).ravel()
    for k,v in dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),fpr=fp/(fp+tn)).items():
        close(row[k],v)
    valid_leads=[];raw_leads=[];premature=0;opportunities=0
    for eid,eg in g.groupby("engine_id"):
        eg=eg.sort_values("cycle")
        assert np.all(np.diff(eg.cycle)==1)
        failure=(eg.cycle+eg.true_rul).unique()
        assert len(failure)==1
        actual=e.set_index(keys+["engine_id"]).loc[(*key,eid)]
        all_alarms=eg[eg.predicted_label==1]
        valid=eg[(eg.predicted_label==1)&(eg.true_rul<=h)&(eg.true_rul>0)]
        premature_count=int(((eg.predicted_label==1)&(eg.true_rul>h)).sum())
        raw=float(failure[0]-all_alarms.cycle.iloc[0]) if len(all_alarms) else np.nan
        lead=float(failure[0]-valid.cycle.iloc[0]) if len(valid) else np.nan
        close(actual.raw_first_warning_lead_time,raw)
        close(actual.valid_warning_lead_time,lead)
        close(actual.premature_warning_count,premature_count)
        assert bool(actual.censored)==(split=="official_test")
        if split=="official_test":assert pd.isna(actual.missed_advance_warning)
        else:assert bool(actual.missed_advance_warning)==(len(valid)==0)
        records[(*key,int(eid))]=lead
        if len(valid):valid_leads.append(lead)
        if len(all_alarms):raw_leads.append(raw)
        premature+=premature_count>0
        opportunities+=bool(((eg.true_rul<=h)&(eg.true_rul>0)).any())
    close(row.detected_engines,len(valid_leads))
    close(row.observed_opportunity_engines,opportunities)
    close(row.premature_alarm_engines,premature)
    close(row.mean_valid_lead_time,np.mean(valid_leads))
    close(row.median_valid_lead_time,np.median(valid_leads))
    close(row.mean_raw_lead_time,np.mean(raw_leads))
    if split=="held_out":close(row.missed_engines,15-len(valid_leads))
for r in paired.itertuples():
    a=records[(r.split,"xgboost",r.horizon,r.threshold_policy,r.engine_id)]
    b=records[(r.split,"lstm",r.horizon,r.threshold_policy,r.engine_id)]
    close(r.xgboost_lead_time,a);close(r.lstm_lead_time,b)
    close(r.lead_time_difference,b-a if np.isfinite(a) and np.isfinite(b) else np.nan)
    outcome=("tie" if a==b else "lstm_earlier" if b>a else "xgboost_earlier") if np.isfinite(a) and np.isfinite(b) else ("only_xgboost" if np.isfinite(a) else "only_lstm" if np.isfinite(b) else "neither")
    assert r.outcome==outcome
out=[]
for (split,h,policy),g in paired.groupby(["split","horizon","threshold_policy"]):
    counts=g.outcome.value_counts().to_dict()
    out.append(dict(split=split,horizon=int(h),policy=policy,paired_detected=int(g.lead_time_difference.notna().sum()),
        mean_lstm_minus_xgboost=float(g.lead_time_difference.mean()),median_lstm_minus_xgboost=float(g.lead_time_difference.median()),
        **{k:int(counts.get(k,0)) for k in ("lstm_earlier","xgboost_earlier","tie","only_lstm","only_xgboost","neither")}))
payload=json.dumps(out,indent=2)
with (ROOT/"paired_summary.json").open("w",encoding="utf-8") as f:f.write(payload)
with (ROOT/"verification.json").open("x",encoding="utf-8") as f:json.dump(dict(prediction_rows=len(p),metric_groups=len(m),engine_rows=len(e),paired_rows=len(paired),frozen_models_and_thresholds_unchanged=True,confusion_metrics_verified=True,engine_events_verified=True,paired_results_verified=True),f,indent=2)
print(json.dumps(out,indent=2))
