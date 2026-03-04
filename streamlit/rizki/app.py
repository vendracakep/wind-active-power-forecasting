import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Uncomment baris di bawah ini jika kamu menggunakan format model Keras
# from tensorflow.keras.models import load_model 

# Konfigurasi Halaman
st.set_page_config(page_title="Wind Power Forecasting", layout="wide")

st.title("🌬️ Wind Power Forecasting App")
st.write("Aplikasi ini memprediksi *Active Power* (Patv) dari turbin angin berdasarkan dataset SDWPF.")

# Fungsi untuk memuat model dan di-cache agar tidak di-load berulang kali
@st.cache_resource
def load_forecast_model(model_format):
    if model_format == "Pickle (.pkl)":
        try:
            with open("wind_gru_model.pkl", "rb") as f:
                model = pickle.load(f)
            return model
        except FileNotFoundError:
            st.error("File 'wind_gru_model.pkl' tidak ditemukan di direktori saat ini.")
            return None
    elif model_format == "Keras (.keras / .h5)":
        try:
            # model = load_model("wind_gru_model.keras")
            # return model
            st.info("Silakan hapus komentar (uncomment) fungsi `load_model` dari TensorFlow/Keras di dalam source code untuk menggunakan format ini.")
            return None
        except Exception as e:
            st.error(f"Error memuat model Keras: {e}")
            return None

# Sidebar untuk Pengaturan
st.sidebar.header("1. Pengaturan Model")
model_format = st.sidebar.radio("Pilih Format Model:", ["Pickle (.pkl)", "Keras (.keras / .h5)"])
model = load_forecast_model(model_format)

st.sidebar.header("2. Input Data")
uploaded_file = st.sidebar.file_uploader("Upload file Data (Parquet / CSV)", type=["parquet", "csv"])

if uploaded_file is not None:
    # --- STEP 1: LOAD DATA ---
    with st.spinner("Membaca data..."):
        if uploaded_file.name.endswith('.parquet'):
            df = pd.read_parquet(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file)
            
    st.write("### Preview Data Asli")
    st.dataframe(df.head())
    
    # --- STEP 2: CLEANING & FEATURE ENGINEERING ---
    st.write("### Membersihkan & Mengekstraksi Fitur...")
    df_clean = df.copy()
    
    # Set Patv < 0 menjadi 0
    if "Patv" in df_clean.columns:
        df_clean.loc[df_clean["Patv"] < 0, "Patv"] = 0
        
    # Remove abnormal Wdir dan Ndir (Valid range)
    df_clean = df_clean[(df_clean["Wdir"] >= -180) & (df_clean["Wdir"] <= 180)]
    df_clean = df_clean[(df_clean["Ndir"] >= -720) & (df_clean["Ndir"] <= 720)]
    
    # Ekstraksi Time Feature secara global
    if "Tmstamp" in df_clean.columns:
        df_clean["Tmstamp"] = pd.to_datetime(df_clean["Tmstamp"])
        df_clean["hour"] = df_clean["Tmstamp"].dt.hour
        df_clean["month"] = df_clean["Tmstamp"].dt.month
        
        # Fitur cyclical
        df_clean["hour_sin"] = np.sin(2 * np.pi * df_clean["hour"]/24)
        df_clean["hour_cos"] = np.cos(2 * np.pi * df_clean["hour"]/24)
        df_clean["month_sin"] = np.sin(2 * np.pi * df_clean["month"]/12)
        df_clean["month_cos"] = np.cos(2 * np.pi * df_clean["month"]/12)
        
        # Urutkan berdasarkan Turbin dan Waktu
        df_clean = df_clean.sort_values(["TurbID", "Tmstamp"]).reset_index(drop=True)
        
    st.success(f"Data berhasil diproses! Shape akhir: {df_clean.shape}")
    
    # --- STEP 3: PREDIKSI ---
    # Tentukan fitur yang akan masuk ke dalam model
    # (Pastikan urutan dan jumlah kolomnya sama persis dengan saat model di-training)
    ignore_cols = ["TurbID", "Tmstamp", "Patv", "hour", "month"]
    feature_cols = [col for col in df_clean.columns if col not in ignore_cols]
    
    if st.button("Jalankan Forecasting"):
        X = df_clean[feature_cols]
        
        # Handling sisa missing value (bila ada)
        X = X.fillna(method="ffill").fillna(0) 
        
        X_input = X.values
        
        # CATATAN UNTUK MODEL GRU:
        # Jika model GRU kamu mengharuskan input 3 Dimensi (samples, timesteps, features),
        # aktifkan kode reshape di bawah ini dan sesuaikan dengan `lookback/window_size` kamu:
        # X_input = np.expand_dims(X_input, axis=1)
        
        try:
            if model is not None:
                with st.spinner("Memproses prediksi..."):
                    preds = model.predict(X_input)
                    # Flatten jika model output berupa array 2D
                    df_clean["Predicted_Patv"] = preds.flatten() if len(preds.shape) > 1 else preds
            else:
                # Membuat dummy output untuk tujuan testing UI jika model belum terpasang
                st.warning("Model belum dimuat atau tidak ditemukan. Menampilkan data dummy sebagai contoh.")
                df_clean["Predicted_Patv"] = df_clean["Patv"] * 0.85 + np.random.normal(0, 15, len(df_clean))
                
            st.write("### Hasil Forecasting")
            display_cols = ["TurbID", "Tmstamp", "Predicted_Patv"]
            if "Patv" in df_clean.columns:
                display_cols.append("Patv")
            st.dataframe(df_clean[display_cols].head(10))
            
            # --- STEP 4: VISUALISASI ---
            st.write("### Grafik Prediksi vs Aktual")
            turbines = df_clean["TurbID"].unique()
            selected_turbine = st.selectbox("Pilih Turbin untuk ditampilkan (TurbID):", turbines)
            
            df_plot = df_clean[df_clean["TurbID"] == selected_turbine]
            
            fig, ax = plt.subplots(figsize=(15, 5))
            if "Patv" in df_plot.columns:
                ax.plot(df_plot["Tmstamp"], df_plot["Patv"], label="Actual Patv", alpha=0.7, color="blue")
            
            ax.plot(df_plot["Tmstamp"], df_plot["Predicted_Patv"], label="Predicted Patv", alpha=0.7, color="orange", linestyle="--")
            
            ax.set_title(f"Time Series Forecasting - Turbin {selected_turbine}")
            ax.set_xlabel("Waktu")
            ax.set_ylabel("Active Power (Patv)")
            ax.legend()
            
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memprediksi. Pastikan shape/dimensi input cocok dengan yang diharapkan model. Error: {e}")
else:
    st.info("Silakan upload data uji (CSV/Parquet) melalui menu di sidebar sebelah kiri.")