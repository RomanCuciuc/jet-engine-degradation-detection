import numpy as np
import pandas as pd
import streamlit as st
from preprocessing import window_features
from evaluate import engine_metrics
from dashboard.data import sensor_label
from dashboard.charts import timeline_chart
from dashboard.styles import section, model_card, lead_label, NAMES


def monitoring(ctx):
    section(1, 'Engine Monitoring', 'Select one engine to view the analysis')

    rows, config = ctx['rows'], ctx['config']
    width = config['provenance']['preparation']['window']
    preprocessing = config['provenance']['preprocessing']

    left, right = st.columns([1, 2])

    with left:
        engine = st.selectbox('Engine ID', np.unique(rows[:, 0]).astype(int), key=f"engine_{ctx['run']}_{ctx['split']}")
    trajectory = rows[rows[:, 0] == engine]
    last = int(trajectory[-1, 1])

    with right:
        cycle = st.slider('Operating cycle', width, last, min(last, max(width, last-ctx['horizon'])),
                          key=f"cycle_{ctx['run']}_{ctx['split']}_{engine}")

    view = st.radio('Timeline', ['Replay', 'Full retrospective'], horizontal=True)

    selected = ctx['predictions'][ctx['predictions'].engine_id == engine]
    current = selected[selected.cycle == cycle].sort_values('model', ascending=False)

    for col, model in zip(st.columns(2), ('xgboost', 'lstm')):
        with col:
            model_card(current[current.model == model].iloc[0])

    truth = current.iloc[0]
    failure = int(cycle+truth.true_rul)

    with st.container(border=True):
        st.markdown('**Ground truth — retrospective**')
        columns = st.columns(4)
        for col, label, value in zip(columns,
            ['True remaining life', 'Failure cycle' if ctx['split']=='held_out' else 'Inferred failure cycle', 'True class', 'Last recorded cycle'],
            [f'{int(truth.true_rul)} cycles', str(failure), 'Warning' if truth.true_label else 'Normal', str(last)]):
            col.metric(label, value)
        st.caption('Failure is inferred using NASA’s final-RUL value.' if ctx['split']=='official_test' else 'The complete trajectory ends at failure.')
    visible = selected[selected.cycle <= cycle] if view == 'Replay' else selected

    events = []

    for model in ('xgboost', 'lstm'):
        values = visible[visible.model == model]
        events.append(dict(model=model, **engine_metrics(values.cycle.to_numpy(), values.true_rul.to_numpy(),
            values.predicted_label.to_numpy(), ctx['horizon'],
            censored=ctx['split']=='official_test' or (view=='Replay' and cycle<last))))

    timeline_chart(visible, current, events, cycle, failure, ctx['horizon'], last)
    event_frame = pd.DataFrame(events)
    summary = event_frame[['model', 'first_warning_cycle', 'first_valid_warning_cycle', 'raw_first_warning_lead_time', 'valid_warning_lead_time', 'premature_warning_count']].copy()
    summary['model'] = summary.model.map(NAMES)
    summary.columns = ['Model', 'First warning cycle', 'First valid warning cycle', 'Raw lead (cycles)', 'Valid lead (cycles)', 'Premature cycles']

    st.dataframe(summary, hide_index=True, width='stretch')

    if all(e['valid_warning_lead_time'] is not None for e in events):
        st.info(lead_label(events[1]['valid_warning_lead_time']-events[0]['valid_warning_lead_time']))
    elif ctx['split']=='official_test':
        st.caption('No paired advance detection in the observed prefix. Absent future warnings remain censored.')
    elif view!='Replay' or cycle>=last:
        st.caption('At least one model missed a valid advance warning on this completed history.')
    if not any(e['observed_warning_opportunity'] for e in events):
        st.caption('The displayed history has no observed warning opportunity. It has not yet reached an eligible pre-failure warning cycle.')

    with st.expander('What the models receive'):
        raw = trajectory[cycle-width:cycle, preprocessing['column_indices']]
        names = preprocessing['sensors']

        labels = [sensor_label(n) for n in names]

        st.markdown(f'**Shared input: {width} cycles × {len(names)} sensor channels**')
        st.dataframe(pd.DataFrame(raw, columns=labels, index=range(cycle-width+1,cycle+1)).rename_axis('Cycle'), width='stretch')
        st.markdown('**XGBoost — 90 engineered features**')
        st.caption('Mean, population standard deviation, minimum, maximum, least-squares trend and endpoint rate. Raw sensor units.')

        feature_values = window_features(raw[None]).astype(np.float32)[0]

        st.dataframe(pd.DataFrame({'Feature': preprocessing['feature_order'], 'Value': feature_values}), hide_index=True, width='stretch')


def performance(ctx):
    section(2, 'Overall Performance', 'Compare errors across the complete selected partition. Moving the replay slider does not change these aggregate results.')
    rows = ctx['metrics'][ctx['metrics'].horizon == ctx['horizon']].set_index('model').reindex(['xgboost','lstm'])

    display = rows[['precision','recall','f1','fpr','accuracy']].mul(100).rename(index=NAMES)
    display.columns = ['Precision (%)','Recall (%)','F1 (%)','False positive rate (%)','Accuracy (%)']
    st.dataframe(display.round(2), width='stretch')
