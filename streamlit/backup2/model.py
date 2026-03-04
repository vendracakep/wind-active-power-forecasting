"""
model.py — GRU architecture and inference pipeline.
Reproduces PaddleSpatial wpf_baseline_gru.
"""

import numpy as np
import torch
import torch.nn as nn


# Must match training config exactly
TURB_FEATURE_COLS = [
    'Wspd', 'Wdir', 'Etmp', 'Itmp',
    'Ndir', 'Pab1', 'Pab2', 'Pab3', 'Prtv',
]
TARGET_COL = 'Patv'
ALL_COLS   = TURB_FEATURE_COLS + [TARGET_COL]

INPUT_LEN  = 144
OUTPUT_LEN = 144
CAPACITY   = 1500

IN_VAR     = len(ALL_COLS)
HID_R      = 48
NUM_LAYERS = 2


class BaselineGRU(nn.Module):
    def __init__(self, in_var, hid_r, num_layers, output_len):
        super().__init__()
        self.output_len = output_len
        self.in_var     = in_var
        self.gru = nn.GRU(
            input_size=in_var,
            hidden_size=hid_r,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.projection = nn.Linear(hid_r, 1)

    def forward(self, x):
        zeros  = torch.zeros(x.size(0), self.output_len, self.in_var, device=x.device)
        x_full = torch.cat([x, zeros], dim=1)
        out, _ = self.gru(x_full)
        dec    = out[:, -self.output_len:, :]
        return self.projection(dec).squeeze(-1)


def load_model(weights_path, device):
    model = BaselineGRU(IN_VAR, HID_R, NUM_LAYERS, OUTPUT_LEN).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def predict_farm(df_input, model, turb_scalers, turb_medians, turb_ids, device):
    """
    df_input : DataFrame with [TurbID, datetime] + ALL_COLS.
               Needs at least INPUT_LEN rows per turbine.
    Returns  : (farm_pred_mw, turb_preds_kw)
    """
    t_idx       = ALL_COLS.index(TARGET_COL)
    all_x       = []
    valid_turbs = []

    for tid in turb_ids:
        turb_df = df_input[df_input['TurbID'] == tid].sort_values('datetime')
        if len(turb_df) < INPUT_LEN:
            continue
        raw    = turb_df[ALL_COLS].tail(INPUT_LEN).fillna(turb_medians[tid]).values.astype(np.float32)
        scaled = turb_scalers[tid].transform(raw).astype(np.float32)
        all_x.append(scaled)
        valid_turbs.append(tid)

    if not all_x:
        return None, {}

    X_tensor = torch.tensor(np.array(all_x), dtype=torch.float32).to(device)
    with torch.no_grad():
        y_scaled = model(X_tensor).cpu().numpy()

    turb_preds_kw = {}
    farm_pred_kw  = np.zeros(OUTPUT_LEN)
    n_cols        = len(ALL_COLS)

    for i, tid in enumerate(valid_turbs):
        dummy           = np.zeros((OUTPUT_LEN, n_cols), dtype=np.float32)
        dummy[:, t_idx] = y_scaled[i]
        inv             = turb_scalers[tid].inverse_transform(dummy)[:, t_idx]
        inv             = np.clip(inv, 0, CAPACITY)
        turb_preds_kw[tid] = inv
        farm_pred_kw      += inv

    return farm_pred_kw / 1000, turb_preds_kw
