import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tensorflow as tf
import joblib
import time
from pathlib import Path

# ==============================================================================
# KONSTANTA DAN KONFIGURASI
# ==============================================================================
# Path file disesuaikan dengan struktur proyek yang ada
MODEL_PATH = "models/neutron_best.keras"
FEATURE_SCALER_PATH = "data/processed/feature_scaler.pkl"
TARGET_SCALER_PATH = "data/processed/target_scaler.pkl"

WINDOW_SIZE = 60          # Berdasarkan ringkasan_parameter_model.txt
MAX_HISTORY_DISPLAY = 200  # Titik maksimum yang ditampilkan di grafik
POWER_WARNING_THRESHOLD = 100.0
POWER_ANOMALY_THRESHOLD = 150.0

# Metrik model hasil evaluasi
MODEL_RMSE = 0.518
MODEL_MAE = 0.308
MODEL_R2 = 0.9996

# ==============================================================================
# LOADING MODEL DAN SCALER (CACHED)
# ==============================================================================
@st.cache_resource
def load_resources():
    """Memuat model dan scaler dari disk."""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        
        # Menggunakan joblib karena scaler disimpan dengan joblib.dump di src/preprocessing.py
        feature_scaler = joblib.load(FEATURE_SCALER_PATH)
        target_scaler = joblib.load(TARGET_SCALER_PATH)
            
        return model, feature_scaler, target_scaler
    except Exception as e:
        st.error(f"Gagal memuat resources: {e}")
        return None, None, None

# ==============================================================================
# LOGIKA PREDIKSI
# ==============================================================================
# PERBAIKAN:
def scale_input_row(feature_scaler, rod_safety, rod_komp, rod_peng, power_kw):
    """
    Semua 4 fitur input di-scale dengan feature_scaler,
    sesuai dengan cara preprocessing saat training.
    """
    row_raw = np.array([[rod_safety, rod_komp, rod_peng, power_kw]])
    row_scaled = feature_scaler.transform(row_raw)
    return row_scaled[0]  # shape: (4,)

def predict_one_step(model, feature_scaler, target_scaler, input_buffer_scaled, rod_komp, rod_peng):
    """
    Melakukan prediksi satu langkah ke depan (t+1) dan memperbarui buffer.
    """
    # Prediksi menggunakan buffer yang sudah di-scale
    # Shape: (1, window_size, 4)
    pred_scaled = model.predict(input_buffer_scaled[np.newaxis, :, :], verbose=0)
    
    # Inverse transform untuk mendapatkan nilai dalam kW
    power_pred_kw = target_scaler.inverse_transform(pred_scaled)[0, 0]
    
    # Safety clip
    power_pred_kw = np.clip(power_pred_kw, 0.0, 200.0)
    
    # Scale baris baru untuk timestep t+1
    new_row_scaled = scale_input_row(feature_scaler, target_scaler, 100.0, rod_komp, rod_peng, power_pred_kw)
    
    # Roll buffer: buang baris pertama, tambahkan baris baru di akhir
    new_buffer_scaled = np.roll(input_buffer_scaled, -1, axis=0)
    new_buffer_scaled[-1] = new_row_scaled
    
    return float(power_pred_kw), new_buffer_scaled

def predict_forward(model, feature_scaler, target_scaler, input_buffer_scaled, rod_komp, rod_peng, n_steps):
    """
    Melakukan prediksi autoregresif sebanyak n_steps ke depan.
    """
    forward_predictions = []
    current_buffer = input_buffer_scaled.copy()
    
    for _ in range(n_steps):
        power_pred, current_buffer = predict_one_step(
            model, feature_scaler, target_scaler, current_buffer, rod_komp, rod_peng
        )
        forward_predictions.append(power_pred)
        
    return forward_predictions

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Prediksi Daya Reaktor Kartini",
    page_icon="☢️",
    layout="wide"
)

st.title("☢️ Dashboard Prediksi Daya Reaktor Kartini")
st.markdown("Dashboard pemantauan dan simulasi prediksi daya reaktor berbasis model LSTM Autoregresif.")

# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.header("🎮 Kontrol Simulasi")
    
    # Inisialisasi state kontrol jika belum ada
    if "is_running" not in st.session_state:
        st.session_state["is_running"] = False
    
    col_start, col_reset = st.columns(2)
    
    if col_start.button("▶ Mulai" if not st.session_state["is_running"] else "⏸ Jeda", use_container_width=True):
        st.session_state["is_running"] = not st.session_state["is_running"]
        
    if col_reset.button("🔄 Reset", use_container_width=True):
        st.session_state["is_running"] = False
        st.session_state["tick"] = 0
        st.session_state["power_history"] = []
        st.session_state["rod_komp_history"] = []
        st.session_state["rod_peng_history"] = []
        st.session_state["input_buffer"] = None
        st.rerun()

    sim_speed = st.select_slider(
        "Interval antar prediksi (detik)",
        options=[0.5, 1.0, 2.0, 3.0],
        value=1.0
    )

    st.divider()
    st.header("🕹️ Posisi Batang Kendali (%)")
    st.info("⚠ Hanya satu batang yang digerakkan pada satu waktu")
    
    st.text("Rod Safety: 100% (Terkunci)")
    rod_komp = st.slider("Rod Kompensasi", 0.0, 100.0, 50.0, step=0.5)
    rod_peng = st.slider("Rod Pengatur", 0.0, 100.0, 50.0, step=0.5)

    st.divider()
    st.header("⚙️ Pengaturan")
    initial_power = st.number_input("Daya Awal (kW)", 0.0, 150.0, 50.0)
    n_forward_steps = st.slider("Langkah Prediksi ke Depan", 5, 30, 10)

    st.divider()
    st.header("📊 Info Model")
    st.write(f"**Nama:** {Path(MODEL_PATH).name}")
    st.write(f"**Window Size:** {WINDOW_SIZE} steps")
    st.json({
        "RMSE": MODEL_RMSE,
        "MAE": MODEL_MAE,
        "R2": MODEL_R2
    })

# ==============================================================================
# INISIALISASI SESSION STATE
# ==============================================================================
if "tick" not in st.session_state:
    st.session_state["tick"] = 0
    st.session_state["power_history"] = []
    st.session_state["rod_komp_history"] = []
    st.session_state["rod_peng_history"] = []
    st.session_state["input_buffer"] = None

# Muat model dan scalers
with st.spinner("Memuat model dan scalers..."):
    model, feature_scaler, target_scaler = load_resources()

if model is None:
    st.stop()

# Inisialisasi buffer jika baru mulai atau di-reset
if st.session_state["input_buffer"] is None:
    # Buat buffer awal yang sudah di-scale
    init_buffer_scaled = np.zeros((WINDOW_SIZE, 4))
    
    # Scale baris awal berdasarkan input user
    row_scaled = scale_input_row(feature_scaler, target_scaler, 100.0, rod_komp, rod_peng, initial_power)
    
    # Isi seluruh buffer dengan baris awal yang sama (kondisi steady-state awal)
    for i in range(WINDOW_SIZE):
        init_buffer_scaled[i] = row_scaled
    
    st.session_state["input_buffer"] = init_buffer_scaled
    
    # Tambahkan titik awal ke history
    st.session_state["power_history"].append(initial_power)
    st.session_state["rod_komp_history"].append(rod_komp)
    st.session_state["rod_peng_history"].append(rod_peng)

# ==============================================================================
# LOGIKA SIMULASI
# ==============================================================================
if st.session_state["is_running"]:
    # Jalankan satu langkah prediksi
    power_t1, new_buffer = predict_one_step(
        model, feature_scaler, target_scaler, 
        st.session_state["input_buffer"], 
        rod_komp, rod_peng
    )
    
    # Update state
    st.session_state["tick"] += 1
    st.session_state["power_history"].append(power_t1)
    st.session_state["rod_komp_history"].append(rod_komp)
    st.session_state["rod_peng_history"].append(rod_peng)
    st.session_state["input_buffer"] = new_buffer
    
    # Batasi history display
    if len(st.session_state["power_history"]) > MAX_HISTORY_DISPLAY:
        st.session_state["power_history"].pop(0)
        st.session_state["rod_komp_history"].pop(0)
        st.session_state["rod_peng_history"].pop(0)

# Prediksi ke depan (N langkah) untuk visualisasi
forward_preds = predict_forward(
    model, feature_scaler, target_scaler,
    st.session_state["input_buffer"],
    rod_komp, rod_peng, n_forward_steps
)

# ==============================================================================
# PANEL UTAMA - METRIK
# ==============================================================================
current_power = st.session_state["power_history"][-1]
status = "🟢 NORMAL"
if current_power > POWER_ANOMALY_THRESHOLD:
    status = "🔴 ANOMALI"
elif current_power > POWER_WARNING_THRESHOLD:
    status = "🟡 PERHATIAN"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Daya Saat Ini", f"{current_power:.2f} kW")
m2.metric("Status Reaktor", status)
m3.metric("Total Tick", st.session_state["tick"])
m4.metric("Posisi Rod (K/P)", f"{rod_komp}% / {rod_peng}%")

# ==============================================================================
# PANEL UTAMA - GRAFIK DAYA
# ==============================================================================
fig_power = go.Figure()

# Trace 1: Daya Historis
history_len = len(st.session_state["power_history"])
x_history = list(range(st.session_state["tick"] - history_len + 1, st.session_state["tick"] + 1))
fig_power.add_trace(go.Scatter(
    x=x_history,
    y=st.session_state["power_history"],
    name="Daya Historis",
    line=dict(color="#1f77b4", width=2)
))

# Trace 2: Prediksi ke Depan
x_forward = list(range(st.session_state["tick"] + 1, st.session_state["tick"] + 1 + n_forward_steps))
# Sambungkan dengan titik terakhir history
x_forward_conn = [x_history[-1]] + x_forward
y_forward_conn = [current_power] + forward_preds

fig_power.add_trace(go.Scatter(
    x=x_forward_conn,
    y=y_forward_conn,
    name="Prediksi ke Depan",
    line=dict(color="#ff7f0e", width=2, dash="dash")
))

# Threshold Lines
fig_power.add_hline(y=POWER_WARNING_THRESHOLD, line_dash="dash", line_color="red", 
                   annotation_text="Batas Operasi", annotation_position="top right")
fig_power.add_hline(y=POWER_ANOMALY_THRESHOLD, line_dash="dash", line_color="yellow", 
                   annotation_text="Batas Anomali", annotation_position="top right")

fig_power.update_layout(
    title="Grafik Daya Reaktor Kartini",
    xaxis_title="Timestep",
    yaxis_title="Daya (kW)",
    template="plotly_dark",
    height=400,
    yaxis_range=[0, 160],
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
)

st.plotly_chart(fig_power, use_container_width=True)

# ==============================================================================
# PANEL UTAMA - GRAFIK BATANG KENDALI
# ==============================================================================
fig_rods = go.Figure()

fig_rods.add_trace(go.Scatter(
    x=x_history,
    y=st.session_state["rod_komp_history"],
    name="Rod Kompensasi",
    line=dict(color="#2ca02c", width=2)
))

fig_rods.add_trace(go.Scatter(
    x=x_history,
    y=st.session_state["rod_peng_history"],
    name="Rod Pengatur",
    line=dict(color="#9467bd", width=2)
))

fig_rods.update_layout(
    title="Posisi Batang Kendali",
    xaxis_title="Timestep",
    yaxis_title="Persentase (%)",
    template="plotly_dark",
    height=200,
    yaxis_range=[0, 100],
    margin=dict(t=50, b=30),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig_rods, use_container_width=True)

# ==============================================================================
# PANEL UTAMA - TABEL PREDIKSI
# ==============================================================================
st.subheader("📋 Tabel Prediksi ke Depan")

df_pred = pd.DataFrame({
    "Langkah": [f"t+{i+1}" for i in range(n_forward_steps)],
    "Timestep": x_forward,
    "Prediksi Daya (kW)": [round(p, 3) for p in forward_preds],
})

def get_status(p):
    if p > POWER_ANOMALY_THRESHOLD: return "🔴 ANOMALI"
    if p > POWER_WARNING_THRESHOLD: return "🟡 PERHATIAN"
    return "🟢 NORMAL"

df_pred["Status"] = df_pred["Prediksi Daya (kW)"].apply(get_status)

st.dataframe(df_pred, use_container_width=True, height=200)

# ==============================================================================
# AUTO-REFRESH
# ==============================================================================
if st.session_state["is_running"]:
    time.sleep(sim_speed)
    st.rerun()
