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
MODEL_PATH         = "models/neutron_terbaru_best.keras"
ROD_SCALER_PATH    = "data/processed/rod_scaler.pkl"
DELTA_SCALER_PATH  = "data/processed/delta_scaler.pkl"
POWER_LAG_SCALER_PATH = "data/processed/power_lag_scaler.pkl"
TARGET_SCALER_PATH = "data/processed/target_scaler.pkl"
POWER_SEED_PATH    = "data/processed/power_seed.npy"

from preprocessing import SEQUENCE_LENGTH as WINDOW_SIZE
from preprocessing import DELTA_CLIP_BOUND, IDX_ROD_COLS, IDX_DELTA_COLS, IDX_POWER_LAG_COL
from predict import (
    load_model as load_neutron_model,
    load_inference_scalers,
    apply_power_guard,
    prepare_input_sequence,
    predict_next_delta_power,
    reconstruct_absolute_power,
)

MAX_HISTORY_DISPLAY    = 300
POWER_WARNING_THRESHOLD = 100.0
POWER_ANOMALY_THRESHOLD = 150.0

# Statistik performa model terbaru
MODEL_RMSE = 0.518
MODEL_MAE  = 0.308
MODEL_R2   = 0.9996

# Batas perubahan daya per timestep (2s) untuk anti-runaway
# 2.0 kW/2s = 1 kW/s — cukup cepat untuk transisi nyata reaktor TRIGA
MAX_DELTA_PER_STEP = 2.0


# ==============================================================================
# LOAD MODEL & SCALERS
# ==============================================================================
@st.cache_resource
def load_resources():
    try:
        model   = load_neutron_model(MODEL_PATH)
        scalers = load_inference_scalers()
        return model, scalers
    except Exception as e:
        st.error(f"Gagal memuat resources: {e}")
        return None, None


# ==============================================================================
# FUNGSI BANTU BUFFER
# ==============================================================================
def prepare_row(rod_komp: float, rod_peng: float,
                delta_komp: float, delta_peng: float,
                power_kw: float) -> np.ndarray:
    """Membuat satu baris data mentah (5 kolom, belum di-scale).

    Layout: [comp_rod, reg_rod, delta_comp, delta_reg, power_lag]
    """
    return np.array([
        float(rod_komp),
        float(rod_peng),
        float(delta_komp),
        float(delta_peng),
        float(power_kw),
    ])


# ==============================================================================
# FUNGSI PREDIKSI
# ==============================================================================
def predict_one_step(
    model,
    scalers: dict,
    input_buffer: np.ndarray,
    rod_komp: float,
    rod_peng: float,
) -> tuple[float, np.ndarray]:
    """Prediksi satu langkah ke depan dan update buffer.

    Alur:
      1. Hitung delta rod dari baris terakhir buffer
      2. Scale buffer → input LSTM
      3. Prediksi Δpower (model output)
      4. Rekonstruksi daya absolut: power_t = power_(t-1) + Δpower
         dengan clamp ±MAX_DELTA_PER_STEP untuk mencegah runaway
      5. Update buffer: geser 1 baris, tambahkan baris baru di akhir

    Args:
        model: Model LSTM terlatih.
        scalers: Dict scaler inference.
        input_buffer: Array (WINDOW_SIZE, 5) nilai RAW (belum di-scale).
        rod_komp: Posisi rod kompensasi (%) saat ini.
        rod_peng: Posisi rod pengatur (%) saat ini.

    Returns:
        Tuple (power_pred_kw, new_buffer):
            power_pred_kw : daya absolut hasil prediksi (kW)
            new_buffer    : buffer yang sudah diperbarui (WINDOW_SIZE, 5)
    """
    # 1. Delta rod dari posisi terakhir di buffer
    last_row   = input_buffer[-1]
    delta_komp = float(np.clip(rod_komp - last_row[0], -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))
    delta_peng = float(np.clip(rod_peng - last_row[1], -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))

    # 2. Scale buffer dan prediksi
    X_scaled = prepare_input_sequence(input_buffer, scalers, WINDOW_SIZE)

    # 3. Prediksi Δpower (nilai dalam kW, sudah inverse-transform)
    delta_power_kw = predict_next_delta_power(model, X_scaled, scalers)

    # 4. Rekonstruksi daya absolut dari power_lag terakhir di buffer
    prev_power_kw = float(last_row[-1])  # power_lag baris terakhir
    power_pred_kw = reconstruct_absolute_power(
        prev_power_kw, delta_power_kw, MAX_DELTA_PER_STEP
    )

    # 5. Update buffer (geser + tambah baris baru)
    new_row    = prepare_row(rod_komp, rod_peng, delta_komp, delta_peng, power_pred_kw)
    new_buffer = np.roll(input_buffer, -1, axis=0)
    new_buffer[-1] = new_row

    return power_pred_kw, new_buffer


def predict_forward(
    model,
    scalers: dict,
    input_buffer: np.ndarray,
    rod_komp: float,
    rod_peng: float,
    n_steps: int,
) -> list[float]:
    """Prediksi n_steps ke depan secara autoregresif.

    Mengembalikan daya absolut (kW) untuk setiap langkah ke depan,
    cocok untuk ditampilkan sebagai garis prediksi di grafik.
    """
    predictions    = []
    current_buffer = input_buffer.copy()

    for _ in range(n_steps):
        pred, current_buffer = predict_one_step(
            model, scalers, current_buffer, rod_komp, rod_peng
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
        help="Batas: 0.0 – 100.0%",
    )

    rod_peng = st.number_input(
        "Rod Pengatur (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.1,
        format="%.2f",
        help="Batas: 0.0 – 100.0%",
    )

    st.divider()

    st.header("⚙️ Pengaturan Prediksi")

    n_forward_steps = st.slider(
        "Langkah Prediksi ke Depan",
        min_value=5,
        max_value=30,
        value=10,
    )

    initial_power = st.number_input(
        "Daya Awal (kW)",
        min_value=0.0,
        max_value=110.0,
        value=0.0,
        step=1.0,
        help=(
            "Daya awal reaktor saat simulasi dimulai. "
            "Buffer diisi flat: rod=posisi slider, power=nilai ini. "
            "Reset untuk mengubah nilai ini."
        ),
    )

    st.divider()

    st.header("📊 Info Model")
    st.write(f"**Nama:** {Path(MODEL_PATH).name}")
    st.write(f"**Window Size:** {WINDOW_SIZE} steps ({WINDOW_SIZE * 2}s)")
    st.write(f"**Target:** Δpower → rekonstruksi ke kW absolut")
    st.write(
        {
            "RMSE": float(MODEL_RMSE),
            "MAE":  float(MODEL_MAE),
            "R²":   float(MODEL_R2),
        }
    )


# ==============================================================================
# INISIALISASI SESSION STATE
# ==============================================================================
if "tick" not in st.session_state:
    st.session_state["tick"]             = 0
    st.session_state["power_history"]    = []
    st.session_state["rod_komp_history"] = []
    st.session_state["rod_peng_history"] = []
    st.session_state["input_buffer"]     = None


# ==============================================================================
# LOAD RESOURCES
# ==============================================================================
model, scalers = load_resources()

if model is None:
    st.stop()


# ==============================================================================
# INISIALISASI BUFFER
# ==============================================================================
if st.session_state["input_buffer"] is None:
    # Buffer diinisialisasi FLAT: semua 90 baris identik dengan kondisi awal user.
    # Ini memastikan konsistensi antara apa yang user lihat di slider
    # dengan konteks historis yang diterima model.
    #
    # Layout tiap baris: [rod_komp, rod_peng, delta_komp=0, delta_peng=0, power_lag]
    # delta=0 karena diasumsikan rod sudah di posisi ini sejak lama (stabil).
    init_row    = prepare_row(rod_komp, rod_peng, 0.0, 0.0, initial_power)
    init_buffer = np.tile(init_row, (WINDOW_SIZE, 1))  # (90, 5)

    st.session_state["input_buffer"]     = init_buffer
    st.session_state["power_history"]    = [float(initial_power)]
    st.session_state["rod_komp_history"] = [float(rod_komp)]
    st.session_state["rod_peng_history"] = [float(rod_peng)]



# ==============================================================================
# LOGIKA SIMULASI (1 STEP PER RERUN)
# ==============================================================================
if st.session_state["is_running"]:
    power_t1, new_buffer = predict_one_step(
        model,
        scalers,
        st.session_state["input_buffer"],
        rod_komp,
        rod_peng,
    )

    st.session_state["tick"]        += 1
    st.session_state["input_buffer"] = new_buffer

    st.session_state["power_history"].append(float(power_t1))
    st.session_state["rod_komp_history"].append(float(rod_komp))
    st.session_state["rod_peng_history"].append(float(rod_peng))

    # Batasi panjang history yang ditampilkan
    if len(st.session_state["power_history"]) > MAX_HISTORY_DISPLAY:
        st.session_state["power_history"]    = st.session_state["power_history"][-MAX_HISTORY_DISPLAY:]
        st.session_state["rod_komp_history"] = st.session_state["rod_komp_history"][-MAX_HISTORY_DISPLAY:]
        st.session_state["rod_peng_history"] = st.session_state["rod_peng_history"][-MAX_HISTORY_DISPLAY:]


# ==============================================================================
# PREDIKSI KE DEPAN (N STEPS)
# ==============================================================================
forward_preds = predict_forward(
    model,
    scalers,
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
    "Dashboard simulasi prediksi daya reaktor berbasis model **LSTM Δpower** — "
    "memprediksi perubahan daya per langkah lalu merekonstruksi ke nilai absolut (kW)."
)

current_power = float(st.session_state["power_history"][-1])

status_text  = "NORMAL"
status_color = "normal"
if current_power > POWER_ANOMALY_THRESHOLD:
    status_text  = "⛔ ANOMALI"
    status_color = "inverse"
elif current_power > POWER_WARNING_THRESHOLD:
    status_text  = "⚠ PERHATIAN"
    status_color = "off"


# ==============================================================================
# METRIC ROW
# ==============================================================================
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Daya Saat Ini",   f"{current_power:.2f} kW")
col2.metric("Status Reaktor",  status_text)
col3.metric("Total Tick",      int(st.session_state["tick"]))
col4.metric("Rod Kompensasi",  f"{float(rod_komp):.1f}%")
col5.metric("Rod Pengatur",    f"{float(rod_peng):.1f}%")


# ==============================================================================
# GRAFIK DAYA — MENAMPILKAN NILAI ABSOLUT (kW)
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
        name="Daya Historis (kW)",
        line=dict(color="#4FC3F7", width=2),
    )
)

fig_power.add_trace(
    go.Scatter(
        x=[x_history[-1]] + x_forward,
        y=[current_power]  + forward_preds,
        name="Prediksi ke Depan (kW)",
        line=dict(color="#FFB74D", width=2, dash="dash"),
    )
)

fig_power.add_hline(
    y=POWER_WARNING_THRESHOLD,
    line_dash="dot",
    line_color="orange",
    annotation_text="Batas Operasi (100 kW)",
    annotation_position="top right",
)
fig_power.add_hline(
    y=POWER_ANOMALY_THRESHOLD,
    line_dash="dot",
    line_color="red",
    annotation_text="Batas Anomali (150 kW)",
    annotation_position="top right",
)

fig_power.update_layout(
    title="Grafik Daya Reaktor Kartini (kW Absolut)",
    xaxis_title="Timestep",
    yaxis_title="Daya (kW)",
    template="plotly_dark",
    height=400,
    yaxis_range=[0, 160],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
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
        name="Rod Kompensasi (%)",
        line=dict(color="#CE93D8", width=2),
    )
)
fig_rods.add_trace(
    go.Scatter(
        x=x_history,
        y=st.session_state["rod_peng_history"],
        name="Rod Pengatur (%)",
        line=dict(color="#80CBC4", width=2),
    )
)

fig_rods.update_layout(
    title="Posisi Batang Kendali",
    xaxis_title="Timestep",
    yaxis_title="Persentase (%)",
    template="plotly_dark",
    height=250,
    yaxis_range=[0, 100],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

st.plotly_chart(fig_rods, use_container_width=True)


# ==============================================================================
# TABEL PREDIKSI KE DEPAN
# ==============================================================================
st.subheader("📋 Tabel Prediksi ke Depan")

df_pred = pd.DataFrame(
    {
        "Langkah":            [f"t+{i+1}" for i in range(n_forward_steps)],
        "Timestep":           x_forward,
        "Waktu (detik)":      [(i + 1) * 2 for i in range(n_forward_steps)],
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
