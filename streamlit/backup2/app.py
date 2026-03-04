"""
app.py — Wind Power Forecasting Dashboard
SDWPF Dataset | GRU Baseline (PaddleSpatial reproduction)

Run: streamlit run app.py
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
import streamlit as st
import torch

from model import (
    ALL_COLS, TARGET_COL, INPUT_LEN, OUTPUT_LEN, CAPACITY,
    load_model, predict_farm,
)
from utils import (
    clean_raw, fit_scalers, chronological_split,
    make_forecast_timestamps,
    plot_forecast, plot_turbine_map, compute_summary,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Wind Power Forecasting',
    page_icon='🌬️',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
WEIGHTS_PATH = os.path.join(BASE_DIR, 'models', 'baseline_gru.pt')
CACHE_PATH   = os.path.join(BASE_DIR, 'models', 'feat_scaler.pkl')

DEVICE = torch.device('cpu')   # CPU for deployment; change to 'cuda' if available

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #6b7280;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #64748b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.2rem;
    }
    .metric-green { color: #059669; }
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-green { background: #d1fae5; color: #065f46; }
    .badge-yellow { background: #fef3c7; color: #92400e; }
    .badge-red { background: #fee2e2; color: #991b1b; }
    section[data-testid="stSidebar"] { background: #f1f5f9; }
    div[data-testid="stMetric"] label { font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded   = False
if 'scalers_ready' not in st.session_state:
    st.session_state.scalers_ready  = False
if 'forecast_done' not in st.session_state:
    st.session_state.forecast_done  = False


# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner='Loading model weights...')
def load_gru_model():
    if not os.path.exists(WEIGHTS_PATH):
        return None
    return load_model(WEIGHTS_PATH, DEVICE)


@st.cache_data(show_spinner='Processing dataset and fitting scalers...')
def load_and_prepare(_uploaded_file, _location_file):
    """
    Load raw data, clean, split, fit scalers.
    Returns (df_clean, df_train, turb_scalers, turb_medians, turb_ids, df_turb).
    """
    # Main data
    if _uploaded_file.name.endswith('.parquet'):
        df = pd.read_parquet(_uploaded_file)
    else:
        df = pd.read_csv(_uploaded_file)

    df = clean_raw(df)
    df = df.sort_values(['TurbID', 'datetime']).reset_index(drop=True)

    turb_ids  = sorted(df['TurbID'].unique().tolist())
    df_train, _ = chronological_split(df, train_ratio=0.70)

    turb_scalers, turb_medians = fit_scalers(df_train, turb_ids)

    # Location file
    df_turb = pd.read_csv(_location_file) if _location_file is not None else None

    return df, df_train, turb_scalers, turb_medians, turb_ids, df_turb


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('### Configuration')
    st.markdown('---')

    st.markdown('**1. Upload Dataset**')
    uploaded_main = st.file_uploader(
        'Main data (.parquet or .csv)',
        type=['parquet', 'csv'],
        key='main_upload',
    )
    uploaded_loc = st.file_uploader(
        'Turbine location (.csv) — optional',
        type=['csv'],
        key='loc_upload',
    )

    st.markdown('---')
    st.markdown('**2. Forecast Window**')
    st.markdown(
        f'Using the last **{INPUT_LEN} steps (24h)** of uploaded data as input context. '
        f'Forecast horizon: **{OUTPUT_LEN} steps (24h ahead)**.'
    )

    st.markdown('---')
    st.markdown('**3. Model**')
    if os.path.exists(WEIGHTS_PATH):
        st.markdown('<span class="status-badge badge-green">gru_best.pt loaded</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge badge-red">gru_best.pt not found</span>', unsafe_allow_html=True)
        st.caption(f'Place weights at: `{WEIGHTS_PATH}`')

    st.markdown('---')
    run_btn = st.button('Run Forecast', type='primary', use_container_width=True,
                        disabled=(uploaded_main is None or not os.path.exists(WEIGHTS_PATH)))


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">Wind Farm Power Forecasting</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">SDWPF Dataset · GRU Baseline · 24-hour Ahead Forecast</p>',
    unsafe_allow_html=True,
)

# ── Main content ──────────────────────────────────────────────────────────────
if uploaded_main is None:
    st.info('Upload the SDWPF dataset from the sidebar to get started.')
    st.markdown("""
    **Required files:**
    - `sdwpf_2001_2112_full.parquet` (or `.csv`) — main SCADA data
    - `sdwpf_turb_location_elevation.csv` — turbine positions (optional, enables map view)

    **What this app does:**
    1. Cleans the uploaded data using the rules defined in the SDWPF paper
    2. Fits per-turbine scalers on the training portion (first 70%)
    3. Loads the pre-trained GRU model (`gru_best.pt`)
    4. Runs inference using the last 24h of data as context
    5. Outputs the 24h-ahead farm-level power forecast
    """)
    st.stop()


# ── Load data + scalers ───────────────────────────────────────────────────────
with st.spinner('Preparing data...'):
    df, df_train, turb_scalers, turb_medians, turb_ids, df_turb = load_and_prepare(
        uploaded_main, uploaded_loc
    )

n_turbines = len(turb_ids)
st.session_state.scalers_ready = True

# Dataset overview
col1, col2, col3, col4 = st.columns(4)
col1.metric('Turbines',       n_turbines)
col2.metric('Records',        f'{len(df):,}')
col3.metric('Date Range',     f'{df["datetime"].min().date()} → {df["datetime"].max().date()}')
col4.metric('Features',       len(ALL_COLS))

st.markdown('---')

# ── Run forecast ──────────────────────────────────────────────────────────────
if run_btn:
    model = load_gru_model()
    if model is None:
        st.error(f'Model weights not found at `{WEIGHTS_PATH}`. '
                 f'Download `gru_best.pt` from Kaggle and place it in `streamlit_app/models/`.')
        st.stop()

    # Take last INPUT_LEN timesteps per turbine
    last_times = sorted(df['datetime'].unique())[-INPUT_LEN:]
    df_window  = df[df['datetime'].isin(last_times)]

    with st.spinner('Running GRU inference...'):
        t0 = time.time()
        farm_pred_mw, turb_preds_kw = predict_farm(
            df_window, model, turb_scalers, turb_medians, turb_ids, DEVICE
        )
        elapsed = time.time() - t0

    if farm_pred_mw is None:
        st.error('Inference failed. Not enough valid data for one or more turbines.')
        st.stop()

    # Build timestamps
    last_known_ts = pd.Timestamp(last_times[-1])
    forecast_ts   = make_forecast_timestamps(last_known_ts, OUTPUT_LEN)

    # History for context (last 24h)
    history_ts = pd.DatetimeIndex(last_times)
    history_mw = (
        df[df['datetime'].isin(last_times)]
        .groupby('datetime')[TARGET_COL]
        .sum()
        .reindex(history_ts)
        .fillna(0)
        .values / 1000
    )

    st.session_state.forecast_done  = True
    st.session_state.farm_pred_mw   = farm_pred_mw
    st.session_state.turb_preds_kw  = turb_preds_kw
    st.session_state.forecast_ts    = forecast_ts
    st.session_state.history_ts     = history_ts
    st.session_state.history_mw     = history_mw
    st.session_state.elapsed        = elapsed
    st.session_state.n_turbines     = n_turbines
    st.session_state.df_turb        = df_turb


# ── Display results ───────────────────────────────────────────────────────────
if st.session_state.forecast_done:
    farm_pred_mw  = st.session_state.farm_pred_mw
    turb_preds_kw = st.session_state.turb_preds_kw
    forecast_ts   = st.session_state.forecast_ts
    history_ts    = st.session_state.history_ts
    history_mw    = st.session_state.history_mw
    elapsed       = st.session_state.elapsed
    n_turbs       = st.session_state.n_turbines
    df_turb_st    = st.session_state.df_turb

    st.success(f'Forecast generated in {elapsed:.2f}s using {len(turb_preds_kw)} turbines.')

    # ── Summary metrics ────────────────────────────────────────────────────────
    summary = compute_summary(farm_pred_mw, n_turbs)
    cols    = st.columns(len(summary))
    for col, (label, value) in zip(cols, summary.items()):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<br>', unsafe_allow_html=True)

    # ── Forecast chart ─────────────────────────────────────────────────────────
    st.subheader('Forecast Chart')
    fig_forecast = plot_forecast(forecast_ts, farm_pred_mw, history_ts, history_mw)
    st.plotly_chart(fig_forecast, use_container_width=True)

    # ── Tabs: Map + Raw data ───────────────────────────────────────────────────
    tabs = st.tabs(['Turbine Map', 'Forecast Data', 'Per-Turbine Output'])

    with tabs[0]:
        if df_turb_st is not None:
            fig_map = plot_turbine_map(df_turb_st, turb_preds_kw, OUTPUT_LEN)
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info('Upload `sdwpf_turb_location_elevation.csv` to see the turbine map.')

    with tabs[1]:
        df_export = pd.DataFrame({
            'datetime' : forecast_ts,
            'farm_output_mw': np.round(farm_pred_mw, 4),
        })
        st.dataframe(df_export, use_container_width=True, height=400)
        csv_bytes = df_export.to_csv(index=False).encode('utf-8')
        st.download_button(
            label='Download forecast as CSV',
            data=csv_bytes,
            file_name='wind_farm_forecast_24h.csv',
            mime='text/csv',
        )

    with tabs[2]:
        if turb_preds_kw:
            # Heatmap: turbine x time
            turb_matrix = np.array([
                turb_preds_kw.get(tid, np.zeros(OUTPUT_LEN))
                for tid in sorted(turb_preds_kw.keys())
            ])
            fig_heat = go.Figure(data=go.Heatmap(
                z=turb_matrix,
                x=[str(t) for t in forecast_ts],
                y=[str(tid) for tid in sorted(turb_preds_kw.keys())],
                colorscale='RdYlGn',
                colorbar=dict(title='kW'),
            ))
            fig_heat.update_layout(
                title='Per-Turbine Predicted Output (kW)',
                xaxis_title='Time',
                yaxis_title='Turbine ID',
                height=max(400, len(turb_preds_kw) * 4),
                plot_bgcolor='white',
                paper_bgcolor='white',
            )
            st.plotly_chart(fig_heat, use_container_width=True)
