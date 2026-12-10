import streamlit as st

def timeline_chart(visible, current, events, cycle, failure, horizon, last_observed):
    # Plot observed scores and retrospective annotations without future predictions
    x = {"field": "cycle", "type": "quantitative", "title": "Operating cycle"}
    y = {"field": "warning_score", "type": "quantitative", "title": "Warning score", "scale": {"domain": [0, 1.02]}}

    color = {"field": "model", "type": "nominal", "scale": {
        "domain": ["xgboost", "lstm"], "range": ["#2563a6", "#c76726"]}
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
         "mark": "line", "encoding": {"x": x, "y": y, "color": color,
             "tooltip": [{"field": "model"}, {"field": "cycle"}, {"field": "warning_score", "format": ".4f"}]}},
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

