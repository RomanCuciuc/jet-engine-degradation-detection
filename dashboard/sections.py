import numpy as np
import pandas as pd
import streamlit as st
from preprocessing import window_features
from evaluate import engine_metrics
from dashboard.data import sensor_label
from dashboard.charts import timeline_chart
from dashboard.styles import section, model_card, lead_label, NAMES, COLORS


def monitoring(ctx):
    section(1, 'Engine Monitoring', 'Follow one engine through its recorded life. Both models receive the same trailing sensor window.')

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

    st.caption(f"Engine {engine} / cycle {cycle} / input window {cycle-width+1}–{cycle} / {width} cycles / horizon {ctx['horizon']} cycles")
    selected = ctx['predictions'][ctx['predictions'].engine_id == engine]
    current = selected[selected.cycle == cycle].sort_values('model', ascending=False)

    for col, model in zip(st.columns(2), ('xgboost', 'lstm')):
        with col:
            model_card(current[current.model == model].iloc[0])

    st.caption('Scores estimate membership in the selected Warning class. They are not calibrated real-aircraft failure probabilities.')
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
    elif view=='Replay' and cycle<last:
        st.caption('No paired advance detection yet. A later warning may still occur in replay.')
    else:
        st.caption('At least one model missed a valid advance warning on this completed history.')
    if not any(e['observed_warning_opportunity'] for e in events):
        st.caption('The displayed history has no observed warning opportunity. It has not yet reached an eligible pre-failure warning cycle.')

    st.caption('Event summaries use the displayed history. A warning at failure is not an advance detection. Blank values mean no observed event.')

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
        st.markdown(f'**LSTM — ordered standardized sequence, shape (1, {width}, {len(names)})**')
        sequence = ((raw-preprocessing['mean'])/preprocessing['scale']).astype(np.float32)
        st.dataframe(pd.DataFrame(sequence,columns=labels,index=range(cycle-width+1,cycle+1)).rename_axis('Cycle'),width='stretch')
        sensors = st.multiselect('Sensor trajectories', names, default=names[:2], format_func=sensor_label)

        if sensors:
            traces = pd.DataFrame(sequence, columns=names, index=range(cycle-width+1, cycle+1))
            st.line_chart(traces[sensors].rename(columns=sensor_label), x_label='Operating cycle', y_label='Standardized reading (training SD)')
        st.caption('Standardization is fitted only on training engines. IDs, cycle numbers, RUL and future readings are excluded from both inputs.')
    with st.expander('Exact decisions and event records'):
        st.dataframe(current, hide_index=True)
        st.dataframe(event_frame, hide_index=True)


def performance(ctx):
    section(2, 'Overall Performance', 'Compare errors across the complete selected partition. Moving the replay slider does not change these aggregate results.')
    rows = ctx['metrics'][ctx['metrics'].horizon == ctx['horizon']].set_index('model').reindex(['xgboost','lstm'])

    display = rows[['precision','recall','f1','fpr','accuracy']].mul(100).rename(index=NAMES)
    display.columns = ['Precision (%)','Recall (%)','F1 (%)','False positive rate (%)','Accuracy (%)']
    st.dataframe(display.round(2), width='stretch')
    st.caption('Precision: warnings that are correct. Recall: positive windows detected. F1: precision/recall balance. FPR: Normal windows incorrectly warned on.')

    for col, model in zip(st.columns(2), ('xgboost','lstm')):
        r = rows.loc[model]
        with col, st.container(border=True):
            st.subheader(f'{NAMES[model]} · confusion matrix')
            st.dataframe(pd.DataFrame([[int(r.tn),int(r.fp)],[int(r.fn),int(r.tp)]],
                index=['True Normal','True Warning'],columns=['Predicted Normal','Predicted Warning']),width='stretch')

            opportunity = int(r.engines if ctx['split']=='held_out' else r.observed_opportunity_engines)
            st.metric('Advance detections' if ctx['split']=='held_out' else 'Observed advance detections',f'{int(r.detected_engines)} / {opportunity}')
            st.caption(f'{int(r.normal_windows):,} Normal windows / {int(r.warning_windows):,} Warning windows')

            if ctx['split']=='held_out':
                st.write(f"Mean / median valid lead: {r.mean_valid_lead_time:.2f} / {r.median_valid_lead_time:.2f} cycles")
                st.write(f'Missed advance detections: {int(r.missed_engines)}')
            else:
                st.caption(f'{int(r.engines)-opportunity} engines have no observed warning opportunity. Future alarms remain unobserved.')
            st.write(f'Engines with premature alarms: {int(r.premature_alarm_engines)} / {int(r.engines)}')
    with st.expander('Computational cost and complete metric records'):
        costs = rows[['training_seconds','inference_seconds','preparation_seconds','preparation_and_inference_seconds']].rename(index=NAMES)
        costs.columns=['Training (s)','Batch inference (s)','Shared preparation (s)','Preparation + inference (s)']
        st.dataframe(costs.round(4),width='stretch')
        st.caption('Single-run CPU measurements, two threads. Inference excludes loading. Shared preparation constructs both representations. Lead-time summaries exclude absent alarms.')
        st.dataframe(rows, width='stretch')


def horizon_plot(frame, key, title, percent=True):
    values = frame[['model','horizon',key]].dropna().copy()

    values['value'] = values[key]*(100 if percent else 1)

    st.vega_lite_chart({'height':210,'data':{'values':values.to_dict('records')},
        'mark':{'type':'line','point':{'filled':True,'size':80}},
        'encoding':{'x':{'field':'horizon','type':'ordinal','title':'Warning horizon (cycles)'},
        'y':{'field':'value','type':'quantitative','title':title,'scale':{'zero':True}},
        'color':{'field':'model','type':'nominal','scale':{'domain':['xgboost','lstm'],'range':list(COLORS.values())},'legend':None},
        'tooltip':[{'field':'model'},{'field':'horizon'},{'field':'value','format':'.2f','title':title}]}},width='stretch')


def horizons(ctx):
    section(3, 'Warning Horizon Analysis', 'How does the comparison change when the warning requirement moves farther from failure?')
    st.markdown('<div class="legend"><b style="color:#2563a6">● XGBoost</b><b style="color:#c76726">● LSTM</b></div>',unsafe_allow_html=True)

    for col,key,label in zip(st.columns(3),['f1','recall','fpr'],['F1 (%)','Recall (%)','False positive rate (%)']):
        with col:
            st.subheader(label); horizon_plot(ctx['metrics'],key,label)
    if ctx['split']=='held_out':
        left,right=st.columns(2)
        with left:
            st.subheader('Valid advance warning'); horizon_plot(ctx['metrics'],'mean_valid_lead_time','Mean valid lead (cycles)',False)
        with right:
            st.subheader('Detection coverage'); horizon_plot(ctx['metrics'],'detection_coverage','Detected engines (%)')
    else:
        st.info('Official test contains truncated histories. Full-life coverage and timing are not available.')
    st.caption('Each horizon defines different labels and class balances. The same partition and threshold policy are used throughout. A shared validation FPR budget does not guarantee equal evaluation FPR.')


def engines(ctx):
    section(4, 'Engine-by-Engine Comparison', 'A paired comparison of correct advance warnings, with premature alarms kept visible.')
    frame = ctx['paired'].copy()

    if ctx['split']=='official_test':
        events=ctx['engine_metrics']
        opportunities=events.groupby('engine_id').observed_warning_opportunity.any()
        eligible=opportunities[opportunities].index
        no_opportunity=int((~opportunities).sum())
        st.info(f'{no_opportunity} engines have no observed warning opportunity. Outcome counts below use only engines with an observed opportunity. All official-test outcomes describe observed prefixes.')
        counted=frame[frame.engine_id.isin(eligible)]
        frame['Observed opportunity']=frame.engine_id.isin(eligible)
    else:
        counted=frame
    counts=counted.outcome.value_counts()
    for col,label,value in zip(st.columns(6),['LSTM earlier','XGBoost earlier','Same cycle','Only LSTM','Only XGBoost','Neither detected'],
        [counts.get('lstm_earlier',0),counts.get('xgboost_earlier',0),counts.get('tie',0),
         counts.get('only_lstm',0),counts.get('only_xgboost',0),counts.get('neither',0)]):
        col.metric(label,str(value))

    frame['Timing comparison']=frame.lead_time_difference.map(lead_label)

    columns={'engine_id':'Engine','true_failure_cycle':'Failure cycle','xgboost_first_warning_cycle':'XGB first warning',
        'lstm_first_warning_cycle':'LSTM first warning','xgboost_first_valid_warning_cycle':'XGB first valid warning',
        'lstm_first_valid_warning_cycle':'LSTM first valid warning','xgboost_lead_time':'XGB valid lead (cycles)',
        'lstm_lead_time':'LSTM valid lead (cycles)','xgboost_premature_warning_count':'XGB premature cycles',
        'lstm_premature_warning_count':'LSTM premature cycles'}


    compact=['engine_id','Timing comparison','xgboost_lead_time','lstm_lead_time', 'xgboost_premature_warning_count','lstm_premature_warning_count']

    if ctx['split']=='official_test': compact.append('Observed opportunity')

    st.dataframe(frame[compact].rename(columns=columns),hide_index=True,width='stretch')
    st.caption('Lead times are measured in cycles. Sort any column to compare engines. Blank times mean no observed event.')

    with st.expander('Failure cycles and complete warning chronology'):
        st.dataframe(frame[list(columns)+['lead_time_difference']].rename(columns={**columns,
            'lead_time_difference':'Paired lead difference (LSTM - XGB)'}),hide_index=True,width='stretch')
        st.caption('Positive paired differences mean LSTM warned earlier. Failure cycles in official test are inferred from NASA RUL.')
