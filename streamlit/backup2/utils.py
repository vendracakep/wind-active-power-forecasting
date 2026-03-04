"""
utils.py - Preprocessing, scaler fitting, and plotting helpers.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler

from model import ALL_COLS, TARGET_COL, INPUT_LEN, CAPACITY, OUTPUT_LEN


def clean_raw(df):
    df = df.copy()
    if 'Tmstamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['Tmstamp'])
    else:
        df['datetime'] = pd.to_datetime(df['datetime'])

    abnormal = (
        (df['Ndir'] > 720) | (df['Ndir'] < -720) |
        (df['Wdir'] > 180) | (df['Wdir'] < -180)
    )
    unknown = (
        ((df['Patv'] <= 0) & (df['Wspd'] > 2.5)) |
        (df['Pab1'] > 89) | (df['Pab2'] > 89) | (df['Pab3'] > 89)
    )
    nan_rows = df[ALL_COLS].isnull().any(axis=1)
    invalid  = abnormal | unknown | nan_rows

    df.loc[invalid, TARGET_COL]                          = np.nan
    df.loc[~invalid & (df[TARGET_COL] < 0), TARGET_COL] = 0.0
    return df


def fit_scalers(df_train, turb_ids):
    """Fit one MinMaxScaler per turbine on training portion only."""
    turb_scalers = {}
    turb_medians = {}
    for tid in turb_ids:
        sub     = df_train[df_train['TurbID'] == tid][ALL_COLS].copy()
        medians = sub.median()
        sub     = sub.fillna(medians)
        scaler  = MinMaxScaler()
        scaler.fit(sub)
        turb_scalers[tid] = scaler
        turb_medians[tid] = medians
    return turb_scalers, turb_medians


def chronological_split(df, train_ratio=0.70):
    times     = sorted(df['datetime'].unique())
    n         = len(times)
    train_end = times[int(n * train_ratio)]
    return df[df['datetime'] <= train_end], df[df['datetime'] > train_end]


def make_forecast_timestamps(last_known, n_steps, freq_min=10):
    return pd.date_range(
        start=last_known + pd.Timedelta(minutes=freq_min),
        periods=n_steps,
        freq=f'{freq_min}min',
    )


def plot_forecast(forecast_ts, farm_pred_mw, history_ts=None, history_mw=None):
    fig = go.Figure()

    if history_ts is not None and history_mw is not None:
        fig.add_trace(go.Scatter(
            x=history_ts, y=history_mw,
            name='Historical (last 24h)',
            line=dict(color='#636EFA', width=1.8),
            opacity=0.8,
        ))

    fig.add_trace(go.Scatter(
        x=forecast_ts, y=farm_pred_mw,
        name='Forecast (next 24h)',
        line=dict(color='#00CC96', width=2.2, dash='dot'),
        fill='tozeroy',
        fillcolor='rgba(0, 204, 150, 0.08)',
    ))

    if history_ts is not None:
        fig.add_vline(
            x=str(history_ts[-1]),
            line_width=1.5, line_dash='dash', line_color='#888',
            annotation_text='Now', annotation_position='top right',
        )

    fig.update_layout(
        title='Wind Farm Power Forecast — Next 24 Hours',
        xaxis_title='Time',
        yaxis_title='Farm Output (MW)',
        legend=dict(orientation='h', y=1.08),
        hovermode='x unified',
        plot_bgcolor='white',
        paper_bgcolor='white',
        height=430,
        margin=dict(l=60, r=30, t=60, b=50),
        xaxis=dict(showgrid=True, gridcolor='#f0f0f0'),
        yaxis=dict(showgrid=True, gridcolor='#f0f0f0', rangemode='tozero'),
    )
    return fig


def plot_turbine_map(df_turb, turb_preds_kw, output_len):
    cols    = df_turb.columns.tolist()
    x_col   = next((c for c in cols if c.lower() in ['x', 'x_m', 'loc_x']), cols[1])
    y_col   = next((c for c in cols if c.lower() in ['y', 'y_m', 'loc_y']), cols[2])
    tid_col = cols[0]

    df_plot = df_turb.copy()
    df_plot['mean_pred_kw'] = df_plot[tid_col].map(
        lambda tid: float(turb_preds_kw.get(tid, np.zeros(output_len)).mean())
    )

    fig = px.scatter(
        df_plot,
        x=x_col, y=y_col,
        color='mean_pred_kw',
        size='mean_pred_kw',
        size_max=20,
        hover_name=tid_col,
        color_continuous_scale='RdYlGn',
        labels={'mean_pred_kw': 'Mean Predicted (kW)'},
        title='Turbine Array — Mean Predicted Output (Next 24h)',
    )
    fig.update_layout(
        plot_bgcolor='#fafafa',
        paper_bgcolor='white',
        height=500,
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig


def compute_summary(farm_pred_mw, n_turbines):
    capacity_mw     = n_turbines * CAPACITY / 1000
    total_energy    = float(farm_pred_mw.sum() * (10 / 60))
    mean_power      = float(farm_pred_mw.mean())
    peak_power      = float(farm_pred_mw.max())
    min_power       = float(farm_pred_mw.min())
    capacity_factor = mean_power / capacity_mw * 100 if capacity_mw > 0 else 0.0
    return {
        'Total Energy (MWh)' : round(total_energy, 2),
        'Mean Power (MW)'    : round(mean_power, 2),
        'Peak Power (MW)'    : round(peak_power, 2),
        'Min Power (MW)'     : round(min_power, 2),
        'Capacity Factor (%)': round(capacity_factor, 1),
        'Rated Capacity (MW)': round(capacity_mw, 1),
    }
