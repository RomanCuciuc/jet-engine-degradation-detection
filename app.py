# Interactive FD001 input inspection and saved evaluation dashboard.
import numpy as np
import pandas as pd
import streamlit as st

from config import DATA_DIR, RESULTS_DIR, HORIZONS
from preprocessing import load_trajectories, window_features
from training_common import read_json, file_hash
from evaluate import engine_metrics


def timeline_chart(visible, current, events, cycle, failure, horizon, last_observed):
    # Plot observed scores and retrospective annotations without future predictions
    x = {"field": "cycle", "type": "quantitative", "title": "Operating cycle"}
    y = {"field": "warning_score", "type": "quantitative", "title": "Warning score", "scale": {"domain": [0, 1.02]}}

    color = {"field": "model", "type": "nominal", "scale": {
        "domain": ["xgboost", "lstm"], "range": ["#2675bf", "#e88524"]}
             }

    points = []
    for event in events:
        for key, label in (("first_warning_cycle", "First warning"),
                           ("first_valid_warning_cycle", "First valid advance warning")):
            at = event[key]
            if at is not None:
                score = visible[(visible.model == event["model"]) & (visible.cycle == at)].warning_score.iloc[0]
                points.append(dict(cycle=at, warning_score=float(score), model=event["model"], event=label))

    premature = visible[(visible.predicted_label == 1) & (visible.true_rul > horizon)]
    markers = [{"cycle": cycle, "annotation": "Selected cycle"},
               {"cycle": failure, "annotation": "Failure (retrospective ground truth)"},
               {"cycle": last_observed, "annotation": "Last recorded cycle"}]

    st.vega_lite_chart({"height": 310, "layer": [
        {"data": {"values": [{"cycle": failure-horizon, "end": failure}]},
         "mark": {"type": "rect", "color": "#e5aa44", "opacity": 0.12},
         "encoding": {"x": x, "x2": {"field": "end"}}},
        {"data": {"values": visible[["cycle", "model", "warning_score"]].to_dict("records")},
         "mark": "line", "encoding": {"x": x, "y": y, "color": color}},
        {"data": {"values": current[["model", "threshold"]].to_dict("records")},
         "mark": {"type": "rule", "strokeDash": [5, 5]},
         "encoding": {"y": {"field": "threshold", "type": "quantitative"}, "color": color}},
        {"data": {"values": markers}, "mark": {"type": "rule", "color": "#777", "strokeDash": [2, 4]},
         "encoding": {"x": x, "tooltip": [{"field": "annotation"}, {"field": "cycle"}]}},
        {"data": {"values": premature[["cycle", "model", "warning_score"]].to_dict("records")},
         "mark": {"type": "point", "shape": "cross", "size": 45},
         "encoding": {"x": x, "y": y, "color": color}},
        {"data": {"values": points}, "mark": {"type": "point", "size": 160, "filled": True},
         "encoding": {"x": x, "y": y, "color": color, "shape": {"field": "event", "type": "nominal"},
                      "tooltip": [{"field": key} for key in ("model", "event", "cycle", "warning_score")]}}
    ]}, width="stretch")

    st.caption("Shading: true warning region. Crosses: premature warnings. Dashed horizontal lines: thresholds. "
               "Vertical lines: selected cycle, last recorded cycle and failure. Ground truth is retrospective; "
               "no scores or sensor readings are extended beyond the visible observations.")

st.set_page_config(page_title="Engine Degradation Detection", layout="wide")
st.title("Engine Degradation Detection")

evaluations = sorted((RESULTS_DIR / "evaluations").glob("*/evaluation_config.json"))

if not evaluations:
    st.info("Prepared data inspection is available. Evaluate a trained run to display model results.")

    source = st.selectbox("Source", ["train_FD001", "test_FD001"])
    rows = load_trajectories(DATA_DIR / f"{source}.txt")

    metadata_path = RESULTS_DIR / "preprocessing.json"

    if not metadata_path.exists():
        st.warning("Run preprocessing.py to prepare the input configuration.")
        st.stop()

    preprocessing = read_json(metadata_path)

    width = read_json(RESULTS_DIR / "run_config.json")["window"]
    predictions = None
else:
    selected = st.selectbox("Evaluation run", [p.parent.name for p in evaluations])

    folder = next(p.parent for p in evaluations if p.parent.name == selected)
    configuration = read_json(folder / "evaluation_config.json")

    for filename, info in configuration["provenance"]["preparation"]["dataset_files"].items():
        if file_hash(DATA_DIR / filename) != info["sha256"]:
            st.error(f"Dataset differs from the evaluated run: {filename}")
            st.stop()

    st.caption(f"Run: {selected}. Training parameters are available below.")

    for filename, expected_hash in configuration["result_hashes"].items():
        if file_hash(folder / filename) != expected_hash:
            st.error(f"Evaluation artifact changed: {filename}")
            st.stop()

    if configuration["run_kind"] == "verification":
        st.warning("Short verification run. These results are not final research findings.")
    with st.expander("Training parameters"):
        st.json({key: value["parameters"] for key, value in configuration["model_metadata"].items()})

    split = st.selectbox("Partition", ["held_out", "official_test"])
    source = "train_FD001" if split == "held_out" else "test_FD001"
    rows = load_trajectories(DATA_DIR / f"{source}.txt")

    if split == "held_out":
        rows = rows[np.isin(rows[:, 0], configuration["provenance"]["splits"]["held_out"])]

    preprocessing = configuration["provenance"]["preprocessing"]
    width = configuration["provenance"]["preparation"]["window"]
    predictions = pd.read_csv(folder / "predictions.csv")
    metrics = pd.read_csv(folder / "metrics.csv")
    paired = pd.read_csv(folder / "paired_metrics.csv")

st.header("Engine Monitoring")
engine = st.selectbox("Engine ID", np.unique(rows[:, 0]).astype(int))
horizon = st.selectbox("Warning horizon", HORIZONS)

trajectory = rows[rows[:, 0] == engine]

cycle = st.slider("Operating cycle", width, int(trajectory[-1, 1]), width)
raw = trajectory[cycle-width:cycle, preprocessing["column_indices"]]
names = preprocessing["sensors"]

st.write(f"Window {cycle-width+1}-{cycle}, length {width}, horizon {horizon}")

with st.expander("Actual model inputs"):
    st.dataframe(pd.DataFrame(raw, columns=names, index=range(cycle-width+1, cycle+1)))
    st.write("XGBoost features")

    st.dataframe(pd.DataFrame(window_features(raw[None]).astype(np.float32), columns=preprocessing["feature_order"]))

    sequence = ((raw - preprocessing["mean"]) / preprocessing["scale"]).astype(np.float32)

    st.write(f"LSTM tensor shape: (1, {width}, {len(names)})")
    st.dataframe(pd.DataFrame(sequence, columns=names, index=range(cycle-width+1, cycle+1)))
    sensors = st.multiselect("Sensor trajectories", names, default=names[:2])

    if sensors:
        st.line_chart(pd.DataFrame(sequence, columns=names, index=range(cycle-width+1, cycle+1))[sensors])

if predictions is None:
    st.stop()

policy = st.selectbox("Threshold policy", ["baseline", "validation_fpr"])
view = st.radio("Timeline", ["Replay", "Full retrospective"], horizontal=True)

selected_predictions = predictions[
    (predictions.split == split) & (predictions.engine_id == engine) &
    (predictions.horizon == horizon) & (predictions.threshold_policy == policy)]

current = selected_predictions[selected_predictions.cycle == cycle].copy()

current["correctness"] = np.where(current.predicted_label == current.true_label, "Correct", "Incorrect")
current["class"] = current.predicted_label.map({0: "Normal", 1: "Degradation Warning"})
current["warning_percent"] = current.warning_score * 100

st.dataframe(current[["model", "warning_score", "warning_percent", "threshold", "class", "correctness"]], hide_index=True)
st.caption("Scores estimate membership in the selected Warning class, not calibrated real-aircraft failure risk.")

truth = current.iloc[0]

st.subheader("Retrospective ground truth")
st.write({"RUL": int(truth.true_rul), "true_label": int(truth.true_label),
          "inside_warning_window": bool(truth.true_label),
          "failure_cycle": int(cycle+truth.true_rul), "failure_inferred": split == "official_test",
          "last_observed_cycle": int(trajectory[-1, 1])})
visible = selected_predictions[selected_predictions.cycle <= cycle] if view == "Replay" else selected_predictions
event_rows = []

for model, values in visible.groupby("model"):
    event_rows.append(dict(model=model, **engine_metrics(
        values.cycle.to_numpy(), values.true_rul.to_numpy(), values.predicted_label.to_numpy(),
        horizon, censored=split == "official_test" or view == "Replay" and cycle < trajectory[-1, 1])))

timeline_chart(visible, current, event_rows, cycle, int(cycle+truth.true_rul), horizon, int(trajectory[-1, 1]))

st.dataframe(pd.DataFrame(event_rows), hide_index=True)
st.caption("Replay event summaries use only visible cycles. Blank lead times indicate no observed valid advance warning.")

if all(row["valid_warning_lead_time"] is not None for row in event_rows):
    leads = {row["model"]: row["valid_warning_lead_time"] for row in event_rows}
    st.metric("Valid lead-time difference (LSTM minus XGBoost)", leads["lstm"]-leads["xgboost"])

st.header("Overall Performance")
selection = metrics[(metrics.split == split) & (metrics.threshold_policy == policy)]

st.dataframe(selection[selection.horizon == horizon], hide_index=True)
st.caption("Aggregate tables use the entire selected evaluation partition, independently of the replay cycle. "
           "Lead-time means exclude absent alarms; detected_engines and raw_warning_engines give their denominators.")

for column, model in zip(st.columns(2), ("xgboost", "lstm")):
    values = selection[(selection.horizon == horizon) & (selection.model == model)].iloc[0]
    with column:
        st.subheader(f"{model.upper()} confusion matrix")
        st.dataframe(pd.DataFrame([[int(values.tn), int(values.fp)], [int(values.fn), int(values.tp)]],
                                 index=["True Normal", "True Warning"], columns=["Predicted Normal", "Predicted Warning"]))
if split == "official_test":
    st.caption("Official test histories are truncated. Lead times describe observed alarms only.")

st.header("Warning Horizon Analysis")
st.dataframe(selection[["horizon", "model", "precision", "recall", "f1", "fpr",
                        "detection_coverage", "mean_valid_lead_time"]], hide_index=True)

metric_options = ["recall", "precision", "f1", "fpr"]

if split == "held_out":
    metric_options += ["mean_valid_lead_time", "detection_coverage"]

metric = st.selectbox("Horizon comparison metric", metric_options)

st.line_chart(selection.pivot(index="horizon", columns="model", values=metric))
st.caption("Each horizon defines different target labels and class balances. Lead times must be read with detection coverage.")
st.header("Engine-by-Engine Comparison")

comparison = paired[(paired.split == split) & (paired.horizon == horizon) & (paired.threshold_policy == policy)]

st.dataframe(comparison, hide_index=True)
st.write(comparison.outcome.value_counts())
