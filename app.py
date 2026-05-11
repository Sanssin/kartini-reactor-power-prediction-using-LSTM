import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tensorflow as tf
import joblib
import time
from pathlib import Path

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
FEATURE_SCALER_PATH = "data/processed/feature_scaler.pkl"
TARGET_SCALER_PATH = "data/processed/target_scaler.pkl"

WINDOW_SIZE = 60
MAX_HISTORY_DISPLAY = 200
POWER_WARNING_THRESHOLD = 100.0
POWER_ANOMALY_THRESHOLD = 150.0

MODEL_RMSE = 0.518
MODEL_MAE = 0.308
MODEL_R2 = 0.9996


# ==============================================================================
# CUSTOM LAYER
# ==============================================================================
@tf.keras.utils.register_keras_serializable()
class FixedDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


# ==============================================================================
# LOAD MODEL & SCALERS
# ==============================================================================
@st.cache_resource
def load_resources():
    try:
        for file_path in [MODEL_PATH, FEATURE_SCALER_PATH, TARGET_SCALER_PATH]:
            if not Path(file_path).exists():
                raise FileNotFoundError(f"File tidak ditemukan: {file_path}")

        model = tf.keras.models.load_model(
            MODEL_PATH,
            custom_objects={"Dense": FixedDense},
            compile=False,
        )
        feature_scaler = joblib.load(FEATURE_SCALER_PATH)
        target_scaler = joblib.load(TARGET_SCALER_PATH)

        return model, feature_scaler, target_scaler
    except Exception as e:
        st.error(f"Gagal memuat resources: {e}")
        return None, None, None


# ==============================================================================
# FUNGSI PREDIKSI
# ==============================================================================
def scale_input_row(feature_scaler, target_scaler, rod_komp, rod_peng, power_kw):
    rods_raw = np.array([[float(rod_komp), float(rod_peng)]])
    rods_scaled = feature_scaler.transform(rods_raw)

    power_raw = np.array([[float(power_kw)]])
    power_scaled = target_scaler.transform(power_raw)

    return np.array(
        [
            rods_scaled[0, 0],
            rods_scaled[0, 1],
            power_scaled[0, 0],
        ],
        dtype=float,
    )


def predict_one_step(
    model,
    feature_scaler,
    target_scaler,
    input_buffer_scaled,
    rod_komp,
    rod_peng,
):
    pred_scaled = model.predict(
        input_buffer_scaled[np.newaxis, :, :],
        verbose=0,
    )

    power_pred_kw = target_scaler.inverse_transform(pred_scaled)[0, 0]

    if not np.isfinite(power_pred_kw):
        power_pred_kw = 0.0

    power_pred_kw = np.clip(float(power_pred_kw), 0.0, 200.0)

    new_row_scaled = scale_input_row(
        feature_scaler,
        target_scaler,
        rod_komp,
        rod_peng,
        power_pred_kw,
    )

    new_buffer_scaled = np.roll(input_buffer_scaled, -1, axis=0)
    new_buffer_scaled[-1] = new_row_scaled

    return float(power_pred_kw), new_buffer_scaled


def predict_forward(
    model,
    feature_scaler,
    target_scaler,
    input_buffer_scaled,
    rod_komp,
    rod_peng,
    n_steps,
):
    predictions = []
    current_buffer = input_buffer_scaled.copy()

    for _ in range(n_steps):
        pred, current_buffer = predict_one_step(
            model,
            feature_scaler,
            target_scaler,
            current_buffer,
            rod_komp,
            rod_peng,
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

    rod_komp = st.slider(
        "Rod Kompensasi",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=0.5,
    )

    rod_peng = st.slider(
        "Rod Pengatur",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=0.5,
    )

    st.divider()

    st.header("⚙️ Pengaturan")

    initial_power = st.number_input(
        "Daya Awal (kW)",
        min_value=0.0,
        max_value=150.0,
        value=50.0,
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
model, feature_scaler, target_scaler = load_resources()

if model is None:
    st.stop()


# ==============================================================================
# INISIALISASI BUFFER
# ==============================================================================
if st.session_state["input_buffer"] is None:
    init_buffer_scaled = np.zeros((WINDOW_SIZE, 3), dtype=float)

    row_scaled = scale_input_row(
        feature_scaler,
        target_scaler,
        rod_komp,
        rod_peng,
        initial_power,
    )

    for i in range(WINDOW_SIZE):
        init_buffer_scaled[i] = row_scaled

    st.session_state["input_buffer"] = init_buffer_scaled
    st.session_state["power_history"] = [float(initial_power)]
    st.session_state["rod_komp_history"] = [float(rod_komp)]
    st.session_state["rod_peng_history"] = [float(rod_peng)]


# ==============================================================================
# LOGIKA SIMULASI
# ==============================================================================
if st.session_state["is_running"]:
    power_t1, new_buffer = predict_one_step(
        model,
        feature_scaler,
        target_scaler,
        st.session_state["input_buffer"],
        rod_komp,
        rod_peng,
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
    feature_scaler,
    target_scaler,
    st.session_state["input_buffer"],
    rod_komp,
    rod_peng,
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

