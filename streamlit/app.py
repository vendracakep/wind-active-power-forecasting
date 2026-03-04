import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import json
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wind Active Power Forecasting",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

:root {
    --bg:        #0b0f1a;
    --bg2:       #111827;
    --card:      #141c2e;
    --card2:     #1a2236;
    --border:    #1f2d45;
    --green:     #00d68f;
    --blue:      #4da6ff;
    --amber:     #ffb347;
    --red:       #ff5c7a;
    --dim:       #6b7a96;
    --text:      #dde4f0;
}

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.2rem 2rem 2rem 2rem; }

[data-testid="stSidebar"] {
    background: var(--bg2);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

.app-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1.2rem 1.6rem;
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--green);
    border-radius: 8px;
    margin-bottom: 1.4rem;
}
.app-header-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.3rem;
    font-weight: 600;
    color: var(--text);
    margin: 0;
}
.app-header-sub {
    font-size: 0.8rem;
    color: var(--dim);
    margin: 0.15rem 0 0 0;
}
.app-header-badge {
    margin-left: auto;
    background: rgba(0,214,143,0.12);
    border: 1px solid rgba(0,214,143,0.3);
    color: var(--green);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 1px;
}

.status-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.9rem;
    margin-bottom: 1.4rem;
}
.status-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.9rem;
}
.status-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}
.status-dot.green { background: var(--green); box-shadow: 0 0 8px var(--green); }
.status-dot.blue  { background: var(--blue);  box-shadow: 0 0 8px var(--blue);  }
.status-dot.amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
.status-label {
    font-size: 0.72rem;
    color: var(--dim);
    font-family: 'IBM Plex Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.status-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.0rem;
    font-weight: 600;
    color: var(--text);
    margin-top: 0.1rem;
}

.forecast-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1.2rem;
}
.forecast-card-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: var(--dim);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.8rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border);
}

.fc-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
}
.fc-table th {
    color: var(--dim);
    font-weight: 400;
    text-align: left;
    padding: 0.4rem 0.6rem;
    border-bottom: 1px solid var(--border);
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.fc-table td {
    padding: 0.4rem 0.6rem;
    border-bottom: 1px solid rgba(31,45,69,0.5);
    color: var(--text);
}
.fc-table tr:hover td { background: var(--card2); }
.power-high { color: var(--green); font-weight: 600; }
.power-mid  { color: var(--blue); }
.power-low  { color: var(--amber); }

.stButton > button {
    background: var(--green) !important;
    color: #0b0f1a !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.55rem 1.4rem !important;
    letter-spacing: 0.5px !important;
    width: 100% !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.info-box {
    background: rgba(77,166,255,0.07);
    border: 1px solid rgba(77,166,255,0.2);
    border-left: 3px solid var(--blue);
    border-radius: 6px;
    padding: 0.7rem 1rem;
    font-size: 0.82rem;
    color: var(--dim);
    margin-bottom: 1rem;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

# ── Matplotlib theme ───────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor':  '#141c2e',
    'axes.facecolor':    '#1a2236',
    'axes.edgecolor':    '#1f2d45',
    'axes.labelcolor':   '#6b7a96',
    'xtick.color':       '#6b7a96',
    'ytick.color':       '#6b7a96',
    'grid.color':        '#1f2d45',
    'grid.linewidth':    0.5,
    'text.color':        '#dde4f0',
    'font.family':       'monospace',
    'font.size':         8.5,
    'axes.titlesize':    9.5,
    'axes.titlecolor':   '#dde4f0',
    'figure.dpi':        130,
})

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    base = os.path.dirname(__file__)
    with open(os.path.join(base, "feat_scaler.pkl"), "rb") as f:
        feat_scaler = pickle.load(f)
    with open(os.path.join(base, "target_scaler.pkl"), "rb") as f:
        target_scaler = pickle.load(f)
    with open(os.path.join(base, "model_config.json"), "r") as f:
        config = json.load(f)
    import tensorflow as tf
    model = tf.keras.models.load_model(
        os.path.join(base, "lstm_wind_power.keras")
    )
    return model, feat_scaler, target_scaler, config

@st.cache_data
def load_sample():
    base = os.path.dirname(__file__)
    df = pd.read_csv(os.path.join(base, "sample_turb1.csv"))
    df['Tmstamp'] = pd.to_datetime(df['Tmstamp'])
    return df

# ── Helpers ────────────────────────────────────────────────────────────────────
def preprocess(df, feat_scaler, config):
    df = df.copy().sort_values('Tmstamp').reset_index(drop=True)
    df['hour']     = df['Tmstamp'].dt.hour
    df['month']    = df['Tmstamp'].dt.month
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    for lag in config['lags']:
        df[f'Patv_lag{lag}'] = df['Patv'].shift(lag)
        df[f'Wspd_lag{lag}'] = df['Wspd'].shift(lag)
    df = df.dropna(subset=config['feature_cols']).reset_index(drop=True)
    X = feat_scaler.transform(df[config['feature_cols']]).astype(np.float32)
    return X, df


# ── GANTI fungsi recursive_forecast dengan ini ─────────────────────────────

def direct_forecast(model, last_window, forecast_steps, config, target_scaler):
    """
    Direct multi-output inference.
    Model output shape: (1, FORECAST_STEPS)
    Ambil forecast_steps pertama, clip negatif.
    """
    FORECAST_STEPS = config.get('forecast_steps', 36)

    x_input = last_window[np.newaxis]          # (1, window, features)
    y_scaled = model.predict(x_input, verbose=0)  # (1, FORECAST_STEPS)

    # Inverse transform
    y_kw = target_scaler.inverse_transform(
        y_scaled[0].reshape(-1, 1)
    ).flatten()

    y_kw = np.clip(y_kw, 0, None)

    # Kalau user minta lebih dari FORECAST_STEPS, pad dengan nilai terakhir
    if forecast_steps <= FORECAST_STEPS:
        return y_kw[:forecast_steps]
    else:
        pad = np.full(forecast_steps - FORECAST_STEPS, y_kw[-1])
        return np.concatenate([y_kw, pad])

# ── Load model ─────────────────────────────────────────────────────────────────
try:
    model, feat_scaler, target_scaler, config = load_artifacts()
    WINDOW = config['window_size']
    model_ok = True
except Exception as e:
    model_ok = False
    model_err = str(e)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='font-family:IBM Plex Mono,monospace; font-size:0.95rem;
                color:#00d68f; font-weight:600; margin-bottom:0.2rem;
                padding-bottom:0.8rem; border-bottom:1px solid #1f2d45;'>
        🌬️ Wind Power Forecasting
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.7rem; color:#6b7a96; font-family:IBM Plex Mono,monospace;
                text-transform:uppercase; letter-spacing:1.5px; margin-bottom:0.5rem;'>
        Data Source
    </div>
    """, unsafe_allow_html=True)

    data_src = st.radio("", ["Sample data (Turbine 1)", "Upload CSV"],
                        label_visibility="collapsed")

    uploaded = None
    if data_src == "Upload CSV":
        uploaded = st.file_uploader("", type=['csv'], label_visibility="collapsed")
        st.markdown("""
        <div class="info-box">
            CSV harus mengandung kolom SCADA:<br>
            TurbID, Tmstamp, Wspd, Wdir, Etmp, Itmp, Ndir,
            Pab1–3, Prtv, T2m, Sp, RelH, Wspd_w, Wdir_w,
            Tp, Patv, x, y, Ele
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.7rem; color:#6b7a96; font-family:IBM Plex Mono,monospace;
                text-transform:uppercase; letter-spacing:1.5px; margin-bottom:0.5rem;'>
        Forecast Horizon
    </div>
    """, unsafe_allow_html=True)

    forecast_steps = st.slider("", 6, 144, 36, 6, label_visibility="collapsed")
    hrs  = forecast_steps * 10 // 60
    mins = forecast_steps * 10 % 60
    st.markdown(
        f"<div style='font-size:0.78rem; color:#6b7a96; font-family:IBM Plex Mono,monospace;"
        f"margin-top:-0.3rem;'>{forecast_steps} steps · {hrs}h {mins}m ahead</div>",
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("▶  RUN FORECAST")

    st.markdown("""
    <div style='margin-top:2rem; padding-top:1rem; border-top:1px solid #1f2d45;
                font-size:0.7rem; color:#6b7a96; font-family:IBM Plex Mono,monospace;
                line-height:2;'>
        Model &nbsp;&nbsp;· LSTM 96→48<br>
        Window · 24 steps (4h)<br>
        Feats &nbsp;&nbsp;· 26 columns<br>
        Data &nbsp;&nbsp;&nbsp;· SDWPF 2020–2021<br>
        Turbines · 134 units
    </div>
    """, unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div style='font-size:2rem;'>🌬️</div>
    <div>
        <div class="app-header-title">Wind Active Power Forecasting</div>
        <div class="app-header-sub">
            SDWPF Dataset · LSTM Neural Network · SCADA-based Prediction
        </div>
    </div>
    <div class="app-header-badge">FORECAST SYSTEM</div>
</div>
""", unsafe_allow_html=True)

# ── Model error ────────────────────────────────────────────────────────────────
if not model_ok:
    st.error(f"Gagal load model: {model_err}")
    st.info("Pastikan file berikut ada di direktori yang sama dengan app.py:\n"
            "lstm_wind_power.keras · feat_scaler.pkl · "
            "target_scaler.pkl · model_config.json · sample_turb1.csv")
    st.stop()

# ── Load data ──────────────────────────────────────────────────────────────────
raw_df = None
if data_src == "Upload CSV" and uploaded is not None:
    raw_df = pd.read_csv(uploaded)
    raw_df['Tmstamp'] = pd.to_datetime(raw_df['Tmstamp'])
elif data_src == "Sample data (Turbine 1)":
    try:
        raw_df = load_sample()
    except:
        st.error("sample_turb1.csv tidak ditemukan.")
        st.stop()

# ── Idle state ─────────────────────────────────────────────────────────────────
if raw_df is None or not run_btn:
    if raw_df is not None:
        last_ts  = raw_df['Tmstamp'].max()
        avg_patv = raw_df['Patv'].clip(lower=0).mean()
        st.markdown(f"""
        <div class="status-row">
            <div class="status-card">
                <div class="status-dot green"></div>
                <div>
                    <div class="status-label">Data Loaded</div>
                    <div class="status-value">{len(raw_df):,} rows</div>
                </div>
            </div>
            <div class="status-card">
                <div class="status-dot blue"></div>
                <div>
                    <div class="status-label">Last Timestamp</div>
                    <div class="status-value">{last_ts.strftime('%Y-%m-%d %H:%M')}</div>
                </div>
            </div>
            <div class="status-card">
                <div class="status-dot amber"></div>
                <div>
                    <div class="status-label">Avg Active Power</div>
                    <div class="status-value">{avg_patv:.1f} kW</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        Pilih data source dan klik <b>▶ RUN FORECAST</b> di sidebar untuk memulai prediksi.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    cards = [
        ("#00d68f", "Turbine Type",
         "Sinovel SL1500/82<br>Rated: 1,500 kW<br>Hub height: 70 m<br>Rotor: 82 m"),
        ("#4da6ff", "Dataset",
         "SDWPF · 134 turbines<br>Jan 2020 – Dec 2021<br>10-min SCADA intervals<br>11.4M records"),
        ("#ffb347", "Forecast Method",
         "LSTM · 2 layers (96→48)<br>Input: 24 steps (4h)<br>Recursive multi-step<br>26 SCADA features"),
    ]
    for col, (color, title, body) in zip([c1, c2, c3], cards):
        with col:
            st.markdown(f"""
            <div style='background:#141c2e; border:1px solid #1f2d45; border-radius:8px;
                        padding:1.2rem; height:130px;'>
                <div style='color:{color}; font-family:IBM Plex Mono,monospace;
                            font-size:0.7rem; text-transform:uppercase; letter-spacing:1px;
                            margin-bottom:0.6rem;'>{title}</div>
                <div style='font-size:0.85rem; color:#6b7a96; line-height:1.8;'>{body}</div>
            </div>
            """, unsafe_allow_html=True)
    st.stop()

# ── Run ────────────────────────────────────────────────────────────────────────
with st.spinner("Running LSTM forecast..."):
    try:
        X_scaled, df_proc = preprocess(raw_df, feat_scaler, config)
    except KeyError as e:
        st.error(f"Kolom tidak ditemukan: {e}")
        st.stop()

    if len(X_scaled) < WINDOW + 1:
        st.error(f"Data kurang. Butuh minimal {WINDOW + 1} baris setelah preprocessing.")
        st.stop()

    last_win  = X_scaled[-WINDOW:]
    last_ts   = df_proc['Tmstamp'].iloc[-1]
    future_kw = direct_forecast(
    model, last_win, forecast_steps, config, target_scaler
    )
    future_ts = pd.date_range(
        start=last_ts + pd.Timedelta(minutes=10),
        periods=forecast_steps, freq='10min'
    )

# ── Status row ─────────────────────────────────────────────────────────────────
peak_kw = float(future_kw.max())
avg_kw  = float(future_kw.mean())
peak_at = future_ts[int(np.argmax(future_kw))].strftime('%H:%M')

st.markdown(f"""
<div class="status-row">
    <div class="status-card">
        <div class="status-dot green"></div>
        <div>
            <div class="status-label">Forecast From</div>
            <div class="status-value">{last_ts.strftime('%Y-%m-%d %H:%M')}</div>
        </div>
    </div>
    <div class="status-card">
        <div class="status-dot blue"></div>
        <div>
            <div class="status-label">Peak Forecast</div>
            <div class="status-value">{peak_kw:.0f} kW @ {peak_at}</div>
        </div>
    </div>
    <div class="status-card">
        <div class="status-dot amber"></div>
        <div>
            <div class="status-label">Avg Forecast</div>
            <div class="status-value">{avg_kw:.0f} kW</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Main chart ─────────────────────────────────────────────────────────────────
import plotly.graph_objects as go

st.markdown('<div class="forecast-card">', unsafe_allow_html=True)
st.markdown(
    f'<div class="forecast-card-title">Active Power Forecast · '
    f'Next {hrs}h {mins}m · {forecast_steps} steps × 10 min</div>',
    unsafe_allow_html=True
)

ctx   = min(72, len(df_proc))
ctx_t = df_proc['Tmstamp'].iloc[-ctx:].tolist()
ctx_v = df_proc['Patv'].clip(lower=0).iloc[-ctx:].tolist()

fig = go.Figure()

# Recent actual
fig.add_trace(go.Scatter(
    x=ctx_t, y=ctx_v,
    mode='lines',
    name='Recent Actual',
    line=dict(color='#4da6ff', width=1.2),
    opacity=0.6,
    hovertemplate='<b>%{y:.0f} kW</b><extra>Actual</extra>',
))

# Uncertainty band
fig.add_trace(go.Scatter(
    x=list(future_ts) + list(future_ts[::-1]),
    y=list(np.clip(future_kw + 65, 0, None)) + list(np.clip(future_kw - 65, 0, None)[::-1]),
    fill='toself',
    fillcolor='rgba(0,214,143,0.10)',
    line=dict(color='rgba(0,0,0,0)'),
    name='Uncertainty ±65 kW',
    hoverinfo='skip',
))

# Forecast line
fig.add_trace(go.Scatter(
    x=list(future_ts), y=list(future_kw),
    mode='lines+markers',
    name='LSTM Forecast',
    line=dict(color='#00d68f', width=2.0),
    marker=dict(size=3, color='#00d68f'),
    hovertemplate='<b>%{y:.0f} kW</b><extra>Forecast</extra>',
))

# Rated capacity line
fig.add_hline(
    y=1500,
    line=dict(color='#1f2d45', width=0.8, dash='dot'),
    annotation_text='Rated 1500 kW',
    annotation_font=dict(color='#6b7a96', size=9),
    annotation_position='top right',
)

# Now line
fig.add_vline(
    x=str(last_ts),
    line=dict(color='#1f2d45', width=1.0, dash='dash'),
)

fig.update_layout(
    paper_bgcolor='#141c2e',
    plot_bgcolor='#1a2236',
    margin=dict(l=50, r=20, t=10, b=40),
    height=300,
    hovermode='x unified',
    hoverlabel=dict(
        bgcolor='#141c2e',
        bordercolor='#1f2d45',
        font=dict(family='IBM Plex Mono, monospace', size=12, color='#dde4f0'),
    ),
    legend=dict(
        orientation='h', x=0, y=1.08,
        font=dict(color='#6b7a96', size=10),
        bgcolor='rgba(0,0,0,0)',
    ),
    xaxis=dict(
        color='#6b7a96',
        gridcolor='#1f2d45',
        showgrid=True,
        zeroline=False,
    ),
    yaxis=dict(
        color='#6b7a96',
        gridcolor='#1f2d45',
        showgrid=True,
        zeroline=False,
        rangemode='tozero',
        title='Active Power (kW)',
        title_font=dict(color='#6b7a96', size=10),
    ),
)

st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
st.markdown('</div>', unsafe_allow_html=True)
# ── Table + Distribution ───────────────────────────────────────────────────────
col_l, col_r = st.columns([1.6, 1])

with col_l:
    st.markdown('<div class="forecast-card">', unsafe_allow_html=True)
    st.markdown('<div class="forecast-card-title">Forecast Schedule</div>',
                unsafe_allow_html=True)
    rows = ""
    for i, (ts, kw) in enumerate(zip(future_ts, future_kw)):
        cls   = "power-high" if kw >= 800 else "power-mid" if kw >= 300 else "power-low"
        pct   = min(int(kw / 1500 * 100), 100)
        color = "#00d68f" if kw >= 800 else "#4da6ff" if kw >= 300 else "#ffb347"
        rows += f"""<tr>
            <td style='color:#6b7a96;'>+{(i+1)*10}min</td>
            <td>{ts.strftime('%H:%M')}</td>
            <td class='{cls}'>{kw:.0f} kW</td>
            <td>
                <div style='background:#1f2d45;border-radius:3px;height:6px;width:110px;'>
                    <div style='background:{color};width:{pct}%;height:6px;border-radius:3px;'></div>
                </div>
            </td>
        </tr>"""
    st.markdown(f"""
    <div style='max-height:320px; overflow-y:auto;'>
    <table class="fc-table">
        <thead><tr>
            <th>Step</th><th>Time</th><th>Forecast</th><th>Level</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_r:
    st.markdown('<div class="forecast-card">', unsafe_allow_html=True)
    st.markdown('<div class="forecast-card-title">Power Distribution</div>',
                unsafe_allow_html=True)
    fig2, ax2 = plt.subplots(figsize=(4.5, 3.0))
    ax2.hist(future_kw, bins=20, color='#00d68f', alpha=0.75, edgecolor='none')
    ax2.axvline(avg_kw, color='#ffb347', lw=1.2, ls='--',
                label=f'Avg {avg_kw:.0f} kW')
    ax2.set_xlabel('Forecast Power (kW)')
    ax2.set_ylabel('Count')
    ax2.legend(fontsize=8, framealpha=0.3,
               facecolor='#141c2e', edgecolor='#1f2d45')
    ax2.grid(True, alpha=0.3)
    fig2.patch.set_facecolor('#141c2e')
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    st.markdown(f"""
    <div style='font-family:IBM Plex Mono,monospace; font-size:0.75rem;
                color:#6b7a96; line-height:2.2; margin-top:0.8rem;
                padding-top:0.8rem; border-top:1px solid #1f2d45;'>
        Min &nbsp;&nbsp;&nbsp;: <span style='color:#dde4f0;'>{future_kw.min():.0f} kW</span><br>
        Max &nbsp;&nbsp;&nbsp;: <span style='color:#dde4f0;'>{future_kw.max():.0f} kW</span><br>
        Mean &nbsp;&nbsp;: <span style='color:#dde4f0;'>{future_kw.mean():.0f} kW</span><br>
        Median : <span style='color:#dde4f0;'>{np.median(future_kw):.0f} kW</span><br>
        Steps &nbsp;: <span style='color:#dde4f0;'>{forecast_steps} × 10min</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
