# WindSight · SDWPF Wind Power Forecasting

Streamlit app untuk prediksi wind power berbasis LSTM menggunakan dataset SDWPF (ACM KDD Cup 2022).

## Setup

### 1. Clone / buat folder project
```
windsight/
├── app.py
├── requirements.txt
├── lstm_wind_power.keras     ← download dari Kaggle
├── feat_scaler.pkl           ← download dari Kaggle
├── target_scaler.pkl         ← download dari Kaggle
├── model_config.json         ← download dari Kaggle
└── sample_turb1.csv          ← download dari Kaggle
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run lokal
```bash
streamlit run app.py
```

### 4. Deploy ke Streamlit Cloud
1. Push semua file ke GitHub (public repo)
2. Buka https://share.streamlit.io
3. Connect repo → set `app.py` sebagai main file
4. Deploy

## Model Info
- Architecture : LSTM 96→48 hidden, 2 layers, Dropout 0.2
- Window size  : 24 steps (4 jam input)
- Forecast     : recursive t+1 hingga N steps ke depan
- Features     : 26 (SCADA + ERA5 + location + lag + time cyclical)
- MAE          : 65.70 kW
- RMSE         : 101.59 kW
- MAPE         : 15.52% (Patv > 150 kW)

## Dataset
SDWPF · China Longyuan Power Group · 134 turbines · Jan 2020 – Dec 2021
Paper: Zhou et al., Scientific Data 2024, doi:10.1038/s41597-024-03427-5
