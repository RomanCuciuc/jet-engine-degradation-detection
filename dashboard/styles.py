import streamlit as st

COLORS = {"xgboost": "#2563a6", "lstm": "#c76726"}
NAMES = {"xgboost": "XGBoost", "lstm": "LSTM"}


def apply_theme():
    st.markdown('''<style>
    .stApp {background:#f4f6f9; color:#172b41;}
    .block-container {max-width:1320px; padding-top:2.5rem; padding-bottom:3rem;}
    [data-testid="stSidebar"] {background:#14283e;}
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] small {color:#e6edf5;}
    h1 {font-size:2.5rem!important; letter-spacing:-.06rem; line-height:1.12!important;}
    h2 {font-size:1.55rem!important; letter-spacing:-.025rem;}
    h3 {font-size:1.1rem!important;}
    [data-testid="stVerticalBlockBorderWrapper"] > div {border-color:#dce3eb!important; border-radius:14px!important;}
    [data-testid="stMetricValue"] {font-variant-numeric:tabular-nums; font-size:1.7rem;}
    .eyebrow {font-size:.73rem; letter-spacing:.16rem; text-transform:uppercase; font-weight:700; color:#567087; margin-bottom:.65rem;}
    .intro {font-size:1.05rem; color:#567087; max-width:850px; margin-bottom:1.4rem;}
    .model-card {background:white; border:1px solid #dce3eb; border-top:4px solid var(--model); border-radius:14px; padding:22px 25px; margin:5px 0 12px;}
    .model-name {font-size:1.25rem; font-weight:700; color:var(--model);}
    .model-method {color:#61758a; font-size:.85rem; margin:3px 0 18px;}
    .score {font-size:2.4rem; font-weight:700; letter-spacing:-.07rem; line-height:1.15;}
    .score-label {font-size:.8rem; color:#61758a; margin:5px 0 15px;}
    .status {display:inline-block; padding:4px 10px; border-radius:6px; font-size:.85rem; font-weight:600; background:#edf2f7; color:#20384f;}
    .warning {background:#fff1ce; color:#755000;}
    .card-detail {font-size:.84rem; margin-top:14px; color:#546b80;}
    .section-number {border-top:1px solid #d6dfe9; padding-top:25px; margin-top:22px; color:#567087; font-size:.72rem; letter-spacing:.13rem; font-weight:700;}
    .legend {font-size:.85rem; color:#546b80; margin-bottom:12px;}
    .legend b {margin-right:20px;}
    [data-testid="stDataFrame"] {border-radius:8px;}
    @media(max-width:700px) {.block-container {padding:1.2rem;} h1 {font-size:1.9rem!important;} .model-card {padding:16px;}}
    </style>''', unsafe_allow_html=True)


def section(number, title, description):
    st.markdown(f'<div class="section-number">{number:02d} / COMPARISON</div>', unsafe_allow_html=True)
    st.header(title)
    st.caption(description)


def model_card(row):
    model = row.model
    warning = int(row.predicted_label) == 1
    correct = int(row.predicted_label) == int(row.true_label)
    method = "Engineered window features" if model == "xgboost" else "Learned temporal patterns"
    st.markdown(f'''<div class="model-card" style="--model:{COLORS[model]}">
    <div class="model-name">{NAMES[model]}</div><div class="model-method">{method}</div>
    <div class="score">{row.warning_score:.1%}</div><div class="score-label">Warning score</div>
    <span class="status {'warning' if warning else ''}">{'Degradation Warning' if warning else 'Normal'}</span>
    <div class="card-detail">Score {row.warning_score:.6f} &nbsp; / &nbsp; threshold {row.threshold:.6f}<br>
    {'Correct' if correct else 'Incorrect'} against the retrospective label</div></div>''', unsafe_allow_html=True)


def lead_label(value):
    import pandas as pd
    if pd.isna(value):
        return "No paired advance detection"
    if value == 0:
        return "Same cycle"
    name = "LSTM" if value > 0 else "XGBoost"
    return f"{name} earlier by {abs(value):g} cycles"
