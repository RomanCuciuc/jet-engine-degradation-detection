import os
import json
import numpy as np
import streamlit as st
import config as project
from dashboard.data import load_evaluation, signature
from dashboard.styles import apply_theme
from dashboard.sections import monitoring, performance


def main():
    st.set_page_config(page_title='FD001 | Engine Degradation', page_icon='✈', layout='wide')
    apply_theme()

    st.markdown('<div class="eyebrow">CS 598: Roman Cuciuc / NASA C-MAPSS FD001</div>',unsafe_allow_html=True)
    st.title('Early Aircraft Engine Degradation Detection')

    st.markdown('<div class="intro">Comparing engineered sensor features with learned temporal patterns.</div>',unsafe_allow_html=True)

    evaluations=sorted((project.RESULTS_DIR/'evaluations').glob('*/evaluation_config.json'))
    archived=sorted((project.ROOT/'archive/verification/evaluations').glob('*/evaluation_config.json'))
    preferred=os.environ.get('CS598_DASHBOARD_RUN','best-repeat-cpu')

    with st.sidebar:
        st.markdown('## Experiment controls')
        show_verification=st.checkbox('Show verification runs', value=preferred in [p.parent.name for p in archived])
    if show_verification:
        evaluations += archived
    else:
        evaluations=[p for p in evaluations if json.loads(p.read_text(encoding='utf-8'))['run_kind']!='verification']
    if not evaluations:
        st.warning('No saved evaluation is available. Run preprocessing.py for input preparation, then use train_and_run.bat or bash train_and_run.sh for the complete experiment.')
        st.stop()
    names=[p.parent.name for p in evaluations]
    with st.sidebar:
        run=st.selectbox('Evaluation run',names,index=names.index(preferred) if preferred in names else 0)
        split=st.selectbox('Partition',['held_out','official_test'],format_func=lambda x: {'held_out':'Held-out · complete histories','official_test':'Official test · observed prefixes'}[x])
        horizon=st.selectbox('Warning horizon',project.HORIZONS,format_func=lambda h:f'{h} cycles')
        threshold_policies = [
            'baseline',
            # 'validation_fpr',
        ]
        policy=st.selectbox('Threshold policy',threshold_policies,format_func=lambda x:{'baseline':'Standard threshold (0.5)','validation_fpr':'Validation-selected thresholds'}[x])
        st.divider()
        #st.caption('INPUT HISTORY')
       # st.caption('TARGET')
        st.markdown('**Warning when true RUL ≤ H**')
        #st.caption('The models predict a warning class. True RUL is retrospective ground truth.')
    folder=next(p.parent for p in evaluations if p.parent.name==run)
    try:
        with st.spinner('Loading verified experiment results…'):
            configuration,frames,trajectories=load_evaluation(str(folder),str(project.DATA_DIR),signature(folder,project.DATA_DIR))
    except (OSError,ValueError,KeyError) as error:
        st.error(f'Cannot display this experiment: {error}'); st.stop()

    if configuration['run_kind']=='verification':
        st.warning('Verification run. These results are not final research findings.')

    rows=trajectories['train' if split=='held_out' else 'test']

    if split=='held_out': rows=rows[np.isin(rows[:,0],configuration['provenance']['splits']['held_out'])]

    def chosen(frame, include_horizon=True):
        mask=(frame.split==split)&(frame.threshold_policy==policy)
        if include_horizon: mask &= frame.horizon==horizon
        return frame[mask].copy()

    ctx=dict(config=configuration,run=run,split=split,horizon=horizon,policy=policy,rows=rows,
             predictions=chosen(frames['predictions']),metrics=chosen(frames['metrics'],False),
             paired=chosen(frames['paired_metrics']),engine_metrics=chosen(frames['engine_metrics']))

    monitoring(ctx)
    performance(ctx)
