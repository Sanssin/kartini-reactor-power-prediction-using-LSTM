import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tensorflow as tf
import joblib
import time
import sys
from pathlib import Path

# Tambahkan folder 'src' ke path agar modul bisa diimport
src_path = str(Path(__file__).parent / "src")
if src_path not in sys.path:
    sys.path.append(src_path)

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Prediksi Daya Reaktor Kartini",
    page_icon="☢️",
    layout="wide"
)

# ==============================================================================
# KONSTANTA
# ==============================================================================
MODEL_PATH = "models/neutron_best.keras"
ROD_SCALER_PATH = "data/processed/rod_scaler.pkl"
DELTA_SCALER_PATH = "data/processed/delta_scaler.pkl"
TEMP_SCALER_PATH = "data/processed/temp_scaler.pkl"
TARGET_SCALER_PATH = "data/processed/target_scaler.pkl"

from preprocessing import SEQUENCE_LENGTH as WINDOW_SIZE
MAX_HISTORY_DISPLAY = 300
POWER_WARNING_THRESHOLD = 100.0
POWER_ANOMALY_THRESHOLD = 150.0

# Statistik performa model terbaru
MODEL_RMSE = 0.518
MODEL_MAE = 0.308
MODEL_R2 = 0.9996

from preprocessing import (
    IDX_ROD_COLS, 
    IDX_DELTA_COLS, 
    IDX_TEMP_COL,
    DELTA_CLIP_BOUND
)
from predict import load_model as load_neutron_model
from predict import load_inference_scalers, apply_power_guard


# FixedDense sudah didefinisikan dan diregistrasi di predict.py
# saat `from predict import load_neutron_model` dieksekusi di atas.
# Tidak perlu definisi ulang di sini.


# ==============================================================================
# LOAD MODEL & SCALERS
# ==============================================================================
@st.cache_resource
def load_resources():
    try:
        # Gunakan loader standar dari src/predict.py
        model = load_neutron_model(MODEL_PATH)
        scalers = load_inference_scalers()
        return model, scalers
    except Exception as e:
        st.error(f"Gagal memuat resources: {e}")
        return None, None


# ==============================================================================
# FUNGSI PREDIKSI
# ==============================================================================
def prepare_row(scalers, rod_komp, rod_peng, delta_komp, delta_peng, temp_c, power_kw):
    """Membuat satu baris data mentah (6 kolom)."""
    return np.array([
        float(rod_komp), 
        float(rod_peng), 
        float(delta_komp), 
        float(delta_peng), 
        float(temp_c), 
        float(power_kw)
    ])

def predict_one_step(
    model,
    scalers,
    input_buffer,
    rod_komp,
    rod_peng,
    temp_c
):
    # 1. Hitung Delta (selisih dari baris terakhir di buffer)
    last_row = input_buffer[-1]
    delta_komp = np.clip(rod_komp - last_row[0], -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND)
    delta_peng = np.clip(rod_peng - last_row[1], -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND)
    
    # 2. Siapkan baris fitur masa depan (t) untuk digabungkan dengan histori
    # Namun model kita menggunakan (X(t-seq...t-1), Y(t)). 
    # Di arsitektur baru, baris terakhir buffer adalah [rods(t), deltas(t), temp(t), power(t-1)]
    # dan targetnya adalah power(t).
    
    # Scale buffer menggunakan logic src/predict.py
    from predict import prepare_input_sequence
    X_scaled = prepare_input_sequence(input_buffer, scalers, WINDOW_SIZE)
    
    # 3. Prediksi
    power_pred_kw = model.predict(X_scaled, verbose=0)[0, 0]
    
    # Inverse scaling target
    power_pred_kw = scalers["target"].inverse_transform([[power_pred_kw]])[0, 0]
    power_pred_kw = apply_power_guard(power_pred_kw)

    # 4. Update Buffer untuk langkah berikutnya
    # Baris baru: [rod_komp(t), rod_peng(t), delta_komp(t), delta_peng(t), temp(t), power_pred(t)]
    new_row = prepare_row(scalers, rod_komp, rod_peng, delta_komp, delta_peng, temp_c, power_pred_kw)
    new_buffer = np.roll(input_buffer, -1, axis=0)
    new_buffer[-1] = new_row

    return float(power_pred_kw), new_buffer


def predict_forward(
    model,
    scalers,
    input_buffer,
    rod_komp,
    rod_peng,
    temp_c,
    n_steps,
):
    predictions = []
    current_buffer = input_buffer.copy()

    for _ in range(n_steps):
        pred, current_buffer = predict_one_step(
            model,
            scalers,
            current_buffer,
            rod_komp,
            rod_peng,
            temp_c
        )
        predictions.append(pred)

    return predictions


# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.header("🎮 Kontrol Simulasi")

    if "is_running" not in st.session_state:
        st.session_state["is_running"] = False

    col_start, col_reset = st.columns(2)

    if col_start.button(
        "▶ Mulai" if not st.session_state["is_running"] else "⏸ Jeda",
        use_container_width=True,
    ):
        st.session_state["is_running"] = not st.session_state["is_running"]

    if col_reset.button("🔄 Reset", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    sim_speed = st.select_slider(
        "Interval antar prediksi (detik)",
        options=[0.5, 1.0, 2.0, 3.0],
        value=1.0,
    )

    st.divider()

    st.header("🕹️ Posisi Batang Kendali (%)")
    st.info("⚠ Hanya satu batang yang digerakkan pada satu waktu")
    st.text("Rod Safety: 100% (Terkunci)")

    rod_komp = st.number_input(
        "Rod Kompensasi (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.1,
        format="%.2f",
        help="Batas: 0.0 - 100.0%"
    )

    rod_peng = st.number_input(
        "Rod Pengatur (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.1,
        format="%.2f",
        help="Batas: 0.0 - 100.0%"
    )

    st.divider()

    st.header("⚙️ Pengaturan")

    initial_power = st.number_input(
        "Daya Awal (kW)",
        min_value=0.0,
        max_value=150.0,
        value=0.0,
        step=1.0,
    )

    n_forward_steps = st.slider(
        "Langkah Prediksi ke Depan",
        min_value=5,
        max_value=30,
        value=10,
    )

    st.divider()

    st.header("📊 Info Model")
    st.write(f"**Nama:** {Path(MODEL_PATH).name}")
    st.write(f"**Window Size:** {WINDOW_SIZE} steps")
    st.write(
        {
            "RMSE": float(MODEL_RMSE),
            "MAE": float(MODEL_MAE),
            "R²": float(MODEL_R2),
        }
    )


# ==============================================================================
# INISIALISASI SESSION STATE
# ==============================================================================
if "tick" not in st.session_state:
    st.session_state["tick"] = 0
    st.session_state["power_history"] = []
    st.session_state["rod_komp_history"] = []
    st.session_state["rod_peng_history"] = []
    st.session_state["input_buffer"] = None


# ==============================================================================
# LOAD RESOURCES
# ==============================================================================
model, scalers = load_resources()

if model is None:
    st.stop()


# ==============================================================================
# INISIALISASI BUFFER (RAW)
# ==============================================================================
# Gunakan nilai default suhu (35.0 C) jika tidak ada input spesifik
FIXED_TEMP = 35.0

if st.session_state["input_buffer"] is None:
    # ── Inisialisasi Buffer dengan Trajektori Ramp-up Realistis ────────────────
    # MASALAH SEBELUMNYA: buffer diisi 150 baris identik (rod=X, power=Y konstan).
    # Kondisi ini TIDAK PERNAH ADA di data training (dalam training, nilai selalu
    # berubah gradual). Model mendapat input "out-of-distribution" → prediksi bias.
    #
    # FIX: buffer disimulasikan sebagai startup gradual dari (rod=0, power=0)
    # menuju kondisi target (rod=target%, power=initial_power). Ini mereplikasi
    # trajektori startup reaktor nyata yang dilihat model saat training.
    init_buffer = np.zeros((WINDOW_SIZE, 6), dtype=float)

    for i in range(WINDOW_SIZE):
        t = i / max(WINDOW_SIZE - 1, 1)          # progress linier 0.0 → 1.0
        curr_comp = float(rod_komp) * t
        curr_reg  = float(rod_peng) * t
        curr_pow  = float(initial_power) * t

        t_prev    = max(0.0, (i - 1) / max(WINDOW_SIZE - 1, 1))
        prev_comp = float(rod_komp) * t_prev
        prev_reg  = float(rod_peng) * t_prev

        d_comp = float(np.clip(curr_comp - prev_comp, -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))
        d_reg  = float(np.clip(curr_reg  - prev_reg,  -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))

        init_buffer[i] = np.array([curr_comp, curr_reg, d_comp, d_reg, FIXED_TEMP, curr_pow])

    st.session_state["input_buffer"] = init_buffer
    st.session_state["power_history"] = [float(initial_power)]
    st.session_state["rod_komp_history"] = [float(rod_komp)]
    st.session_state["rod_peng_history"] = [float(rod_peng)]


# ==============================================================================
# LOGIKA SIMULASI
# ==============================================================================
if st.session_state["is_running"]:
    power_t1, new_buffer = predict_one_step(
        model,
        scalers,
        st.session_state["input_buffer"],
        rod_komp,
        rod_peng,
        FIXED_TEMP
    )

    st.session_state["tick"] += 1
    st.session_state["input_buffer"] = new_buffer

    st.session_state["power_history"].append(float(power_t1))
    st.session_state["rod_komp_history"].append(float(rod_komp))
    st.session_state["rod_peng_history"].append(float(rod_peng))

    if len(st.session_state["power_history"]) > MAX_HISTORY_DISPLAY:
        st.session_state["power_history"] = st.session_state["power_history"][-MAX_HISTORY_DISPLAY:]
        st.session_state["rod_komp_history"] = st.session_state["rod_komp_history"][-MAX_HISTORY_DISPLAY:]
        st.session_state["rod_peng_history"] = st.session_state["rod_peng_history"][-MAX_HISTORY_DISPLAY:]


# ==============================================================================
# PREDIKSI KE DEPAN
# ==============================================================================
forward_preds = predict_forward(
    model,
    scalers,
    st.session_state["input_buffer"],
    rod_komp,
    rod_peng,
    FIXED_TEMP,
    n_forward_steps,
)


# ==============================================================================
# PANEL UTAMA
# ==============================================================================
st.title("☢️ Dashboard Prediksi Daya Reaktor Kartini")
st.markdown(
    "Dashboard pemantauan dan simulasi prediksi daya reaktor berbasis model LSTM Autoregresif."
)

current_power = float(st.session_state["power_history"][-1])

status_text = "NORMAL"
if current_power > POWER_ANOMALY_THRESHOLD:
    status_text = "ANOMALI"
elif current_power > POWER_WARNING_THRESHOLD:
    status_text = "PERHATIAN"


# ==============================================================================
# METRIC (DIPERBAIKI)
# ==============================================================================
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Daya Saat Ini", f"{current_power:.2f} kW")
col2.metric("Status Reaktor", status_text)
col3.metric("Total Tick", int(st.session_state["tick"]))
col4.metric("Rod Kompensasi", f"{float(rod_komp):.1f}%")
col5.metric("Rod Pengatur", f"{float(rod_peng):.1f}%")


# ==============================================================================
# GRAFIK DAYA
# ==============================================================================
history_len = len(st.session_state["power_history"])

x_history = list(
    range(
        st.session_state["tick"] - history_len + 1,
        st.session_state["tick"] + 1,
    )
)

x_forward = list(
    range(
        st.session_state["tick"] + 1,
        st.session_state["tick"] + 1 + n_forward_steps,
    )
)

fig_power = go.Figure()

fig_power.add_trace(
    go.Scatter(
        x=x_history,
        y=st.session_state["power_history"],
        name="Daya Historis",
        line=dict(width=2),
    )
)

fig_power.add_trace(
    go.Scatter(
        x=[x_history[-1]] + x_forward,
        y=[current_power] + forward_preds,
        name="Prediksi ke Depan",
        line=dict(width=2, dash="dash"),
    )
)

fig_power.add_hline(
    y=POWER_WARNING_THRESHOLD,
    line_dash="dash",
    annotation_text="Batas Operasi",
)

fig_power.add_hline(
    y=POWER_ANOMALY_THRESHOLD,
    line_dash="dash",
    annotation_text="Batas Anomali",
)

fig_power.update_layout(
    title="Grafik Daya Reaktor Kartini",
    xaxis_title="Timestep",
    yaxis_title="Daya (kW)",
    template="plotly_dark",
    height=400,
    yaxis_range=[0, 160],
)

st.plotly_chart(fig_power, use_container_width=True)


# ==============================================================================
# GRAFIK BATANG KENDALI
# ==============================================================================
fig_rods = go.Figure()

fig_rods.add_trace(
    go.Scatter(
        x=x_history,
        y=st.session_state["rod_komp_history"],
        name="Rod Kompensasi",
        line=dict(width=2),
    )
)

fig_rods.add_trace(
    go.Scatter(
        x=x_history,
        y=st.session_state["rod_peng_history"],
        name="Rod Pengatur",
        line=dict(width=2),
    )
)

fig_rods.update_layout(
    title="Posisi Batang Kendali",
    xaxis_title="Timestep",
    yaxis_title="Persentase (%)",
    template="plotly_dark",
    height=250,
    yaxis_range=[0, 100],
)

st.plotly_chart(fig_rods, use_container_width=True)


# ==============================================================================
# TABEL PREDIKSI
# ==============================================================================
st.subheader("📋 Tabel Prediksi ke Depan")

df_pred = pd.DataFrame(
    {
        "Langkah": [f"t+{i+1}" for i in range(n_forward_steps)],
        "Timestep": x_forward,
        "Prediksi Daya (kW)": [round(float(p), 3) for p in forward_preds],
    }
)

st.dataframe(
    df_pred,
    use_container_width=True,
    height=250,
)


# ==============================================================================
# AUTO REFRESH
# ==============================================================================
if st.session_state["is_running"]:
    time.sleep(float(sim_speed))
    st.rerun()

