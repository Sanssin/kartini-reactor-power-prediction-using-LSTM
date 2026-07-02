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

# Custom CSS untuk memperindah tampilan metrik dan SCRAM
st.markdown("""
    <style>
    div[data-testid="metric-container"] {
        background-color: #1e1e1e;
        border: 1px solid #333;
        padding: 5% 5% 5% 10%;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.5);
    }
    </style>
""", unsafe_allow_html=True)


# ==============================================================================
# KONSTANTA
# ==============================================================================
MODEL_PATH         = "models/neutron_best.keras"

from preprocessing import SEQUENCE_LENGTH as WINDOW_SIZE
from preprocessing import DELTA_CLIP_BOUND, IDX_ROD_COLS, IDX_DELTA_COLS, IDX_REACT_COLS, IDX_POWER_LAG_COL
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
MAX_DELTA_PER_STEP = 2.0

# File log histori lengkap — nama unik per sesi Streamlit
# Disimpan di folder results/ agar tidak tercampur dengan data proyek
LOG_DIR = Path("results/simulasi_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Load Statistik performa model secara dinamis
import json
try:
    _model_stem = Path(MODEL_PATH).stem.replace("_best", "")
    _metrics_path = Path("results") / f"{_model_stem}_metrics.json"
    if not _metrics_path.exists():
        _metrics_path = Path("results/neutron_metrics.json")
        
    with open(_metrics_path, "r", encoding="utf-8") as f:
        _metrics = json.load(f)
    MODEL_RMSE = _metrics.get("rmse", "N/A")
    MODEL_MAE  = _metrics.get("mae", "N/A")
    MODEL_R2   = _metrics.get("r2", "N/A")
except Exception:
    MODEL_RMSE = "N/A"
    MODEL_MAE  = "N/A"
    MODEL_R2   = "N/A"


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
    """Membuat satu baris data mentah dengan S-Curve."""
    import numpy as np
    # Transformasi S-Curve (Sinus Kuadrat) — HARUS IDENTIK dengan preprocessing.py
    rod_komp_eff = float(np.sin((rod_komp / 100.0) * (np.pi / 2)) ** 2)
    rod_peng_eff = float(np.sin((rod_peng / 100.0) * (np.pi / 2)) ** 2)
    
    return np.array([
        float(rod_komp_eff),
        float(rod_peng_eff),
        float(delta_komp),
        float(delta_peng),
        float(delta_komp * power_kw),
        float(delta_peng * power_kw),
        float(power_kw),
    ])


def predict_one_step(
    model,
    scalers: dict,
    input_buffer: np.ndarray,
    rod_komp: float,
    rod_peng: float,
) -> tuple[float, np.ndarray]:
    import numpy as np

    last_row   = input_buffer[-1]
    
    # Transformasi S-Curve (Sinus Kuadrat) — HARUS IDENTIK dengan preprocessing.py
    rod_komp_eff = float(np.sin((rod_komp / 100.0) * (np.pi / 2)) ** 2)
    rod_peng_eff = float(np.sin((rod_peng / 100.0) * (np.pi / 2)) ** 2)
    
    delta_komp = float(rod_komp_eff - last_row[0])
    delta_peng = float(rod_peng_eff - last_row[1])

    X_scaled = prepare_input_sequence(input_buffer, scalers, WINDOW_SIZE)
    delta_power_kw = predict_next_delta_power(model, X_scaled, scalers)

    prev_power_kw = float(last_row[-1])
    power_pred_kw = reconstruct_absolute_power(prev_power_kw, delta_power_kw, MAX_DELTA_PER_STEP)

    new_row    = prepare_row(rod_komp, rod_peng, delta_komp, delta_peng, power_pred_kw)
    new_buffer = np.roll(input_buffer, -1, axis=0)
    new_buffer[-1] = new_row

    return power_pred_kw, new_buffer


def predict_forward(
    model, scalers: dict, input_buffer: np.ndarray,
    rod_komp: float, rod_peng: float, n_steps: int,
) -> list[float]:
    predictions    = []
    current_buffer = input_buffer.copy()
    for _ in range(n_steps):
        pred, current_buffer = predict_one_step(model, scalers, current_buffer, rod_komp, rod_peng)
        predictions.append(pred)
    return predictions


# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.header("🎮 Ruang Kendali")
    
    # Session States untuk Sliders
    if "rk_slider" not in st.session_state: st.session_state["rk_slider"] = 70.0
    if "rp_slider" not in st.session_state: st.session_state["rp_slider"] = 50.0

    if st.button("🔴 SCRAM (DROP ALL RODS)", type="primary", use_container_width=True):
        st.session_state["rk_slider"] = 0.0
        st.session_state["rp_slider"] = 0.0
        
    st.divider()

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
        "Interval Simulasi (detik)",
        options=[0.5, 1.0, 2.0, 3.0],
        value=1.0,
    )

    st.divider()

    st.header("🕹️ Posisi Batang Kendali")
    rod_komp = st.slider("Rod Kompensasi (%)", 0.0, 100.0, step=0.1, key="rk_slider")
    rod_peng = st.slider("Rod Pengatur (%)", 0.0, 100.0, step=0.1, key="rp_slider")

    st.divider()

    st.header("⚙️ Pengaturan Prediksi")
    n_forward_steps = st.slider("Langkah Prediksi ke Depan", 5, 30, 10)
    initial_power = st.number_input(
        "Daya Awal (kW)", 
        min_value=1.0,   # Minimum 1 kW: merepresentasikan source level saat startup
        max_value=110.0, # (reactivity_proxy = delta × 0 = 0 jika mulai dari 0 kW)
        value=1.0, 
        step=1.0,
        help="Daya awal simulasi. Minimal 1 kW (source level) agar model dapat mendeteksi perubahan reaktivitas."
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
    # Buat nama file log unik berdasarkan timestamp sesi ini
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    st.session_state["log_file"] = str(LOG_DIR / f"histori_{ts}.csv")
    st.session_state["log_initialized"] = False

model, scalers = load_resources()
if model is None: st.stop()

if st.session_state["input_buffer"] is None:
    init_row    = prepare_row(rod_komp, rod_peng, 0.0, 0.0, initial_power)
    init_buffer = np.tile(init_row, (WINDOW_SIZE, 1))
    st.session_state["input_buffer"]     = init_buffer
    st.session_state["power_history"]    = [float(initial_power)]
    st.session_state["rod_komp_history"] = [float(rod_komp)]
    st.session_state["rod_peng_history"] = [float(rod_peng)]
    # Tulis header dan baris pertama ke file log
    with open(st.session_state["log_file"], "w", encoding="utf-8") as f:
        f.write("Timestep,Waktu (detik),Rod_Kompensasi (%),Rod_Pengatur (%),Daya (kW)\n")
        f.write(f"0,0,{rod_komp},{rod_peng},{initial_power:.3f}\n")
    st.session_state["log_initialized"] = True


# ==============================================================================
# LOGIKA SIMULASI
# ==============================================================================
if st.session_state["is_running"]:
    power_t1, new_buffer = predict_one_step(
        model, scalers, st.session_state["input_buffer"], rod_komp, rod_peng
    )
    tick = st.session_state["tick"] + 1
    st.session_state["tick"]        = tick
    st.session_state["input_buffer"] = new_buffer
    st.session_state["power_history"].append(float(power_t1))
    st.session_state["rod_komp_history"].append(float(rod_komp))
    st.session_state["rod_peng_history"].append(float(rod_peng))

    # ── Tulis baris baru ke file log di disk (append) ─────────────────────
    # File ini menyimpan SEMUA data sejak awal, tidak terpotong oleh MAX_HISTORY_DISPLAY
    if st.session_state.get("log_initialized"):
        with open(st.session_state["log_file"], "a", encoding="utf-8") as f:
            f.write(f"{tick},{tick * 2},{rod_komp},{rod_peng},{power_t1:.3f}\n")

    # ── Batasi buffer tampilan grafik (performa) ───────────────────────────
    if len(st.session_state["power_history"]) > MAX_HISTORY_DISPLAY:
        st.session_state["power_history"]    = st.session_state["power_history"][-MAX_HISTORY_DISPLAY:]
        st.session_state["rod_komp_history"] = st.session_state["rod_komp_history"][-MAX_HISTORY_DISPLAY:]
        st.session_state["rod_peng_history"] = st.session_state["rod_peng_history"][-MAX_HISTORY_DISPLAY:]

forward_preds = predict_forward(
    model, scalers, st.session_state["input_buffer"], rod_komp, rod_peng, n_forward_steps
)


# ==============================================================================
# PANEL UTAMA
# ==============================================================================
st.title("☢️ Dashboard Operasi Reaktor Kartini")
current_power = float(st.session_state["power_history"][-1])

# Logika Indikator Status
if current_power > POWER_ANOMALY_THRESHOLD:
    status_text = "⛔ SCRAM (OVERPOWER)"
    status_color = "red"
elif current_power > POWER_WARNING_THRESHOLD:
    status_text = "⚠️ PERHATIAN (DAYA TINGGI)"
    status_color = "orange"
elif current_power < 0.1:
    status_text = "💤 SHUTDOWN"
    status_color = "gray"
else:
    status_text = "✅ OPERASI NORMAL"
    status_color = "#00FF00"


# METRIC ROW TINGKAT ATAS
st.markdown(f"<h3 style='text-align: center; color: {status_color};'>{status_text}</h3>", unsafe_allow_html=True)
st.write("")

c1, c2, c3, c4 = st.columns(4)
c1.metric("⚡ Daya Aktual", f"{current_power:.3f} kW")
c2.metric("⏱️ Waktu Operasi", f"{st.session_state['tick'] * 2} detik")
c3.metric("🕹️ Rod Kompensasi", f"{float(rod_komp):.1f} %")
c4.metric("🕹️ Rod Pengatur", f"{float(rod_peng):.1f} %")
st.write("---")

# ==============================================================================
# VISUALISASI UTAMA
# ==============================================================================
col_main, col_side = st.columns([7, 3])

x_history = [x * 2 for x in range(st.session_state["tick"] - len(st.session_state["power_history"]) + 1, st.session_state["tick"] + 1)]
x_forward = [x * 2 for x in range(st.session_state["tick"] + 1, st.session_state["tick"] + 1 + n_forward_steps)]

with col_main:
    st.subheader("📈 Kurva Dinamika Daya")
    fig_power = go.Figure()
    fig_power.add_trace(go.Scatter(
        x=x_history, y=st.session_state["power_history"],
        name="Daya Historis", line=dict(color="#00E5FF", width=3)
    ))
    fig_power.add_trace(go.Scatter(
        x=[x_history[-1]] + x_forward, y=[current_power] + forward_preds,
        name="Prediksi Masa Depan", line=dict(color="#FFC400", width=3, dash="dash")
    ))
    fig_power.add_hline(y=100.0, line_dash="dot", line_color="orange", annotation_text="100 kW")
    fig_power.update_layout(
        template="plotly_dark", height=400, margin=dict(t=10, b=10, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Waktu Operasi (Detik)",
        yaxis_title="Daya Reaktor (kW)"
    )
    st.plotly_chart(fig_power, use_container_width=True)

with col_side:
    st.subheader("🎛️ Instrumen Daya")
    # Gauge Chart
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=current_power,
        number={'suffix': " kW", 'font': {'size': 40}},
        gauge={
            'axis': {'range': [0, 150], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "cyan", 'thickness': 0.25},
            'bgcolor': "black",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 95], 'color': "#004D40"},
                {'range': [95, 105], 'color': "#F57F17"},
                {'range': [105, 150], 'color': "#B71C1C"}],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 100}
        }
    ))
    fig_gauge.update_layout(height=250, template="plotly_dark", margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

# ==============================================================================
# VISUALISASI BATANG KENDALI
# ==============================================================================
st.subheader("📉 Riwayat Posisi Batang Kendali")
fig_rods = go.Figure()
fig_rods.add_trace(go.Scatter(x=x_history, y=st.session_state["rod_komp_history"], name="Rod Kompensasi", line=dict(color="#CE93D8", width=2)))
fig_rods.add_trace(go.Scatter(x=x_history, y=st.session_state["rod_peng_history"], name="Rod Pengatur", line=dict(color="#80CBC4", width=2)))
fig_rods.update_layout(template="plotly_dark", height=250, yaxis_range=[0, 100], margin=dict(t=10, b=10))
st.plotly_chart(fig_rods, use_container_width=True)


# ==============================================================================
# TABEL & EXPORT
# ==============================================================================
c_table, c_download = st.columns([7, 3])

with c_table:
    with st.expander("Tampilkan Angka Prediksi ke Depan"):
        df_pred = pd.DataFrame({
            "Timestep": x_forward,
            "Prediksi Daya (kW)": [round(float(p), 3) for p in forward_preds],
        })
        st.dataframe(df_pred, use_container_width=True)

with c_download:
    st.write("### 💾 Ekspor Data")

    # ── Baca dari file log di disk (bukan session_state yang terpotong) ───
    log_file = st.session_state.get("log_file", "")
    if log_file and Path(log_file).exists():
        with open(log_file, "rb") as f:
            csv_data = f.read()
        n_rows = len(csv_data.decode().strip().split("\n")) - 1  # minus header
        st.caption(f"📊 Total data tersimpan: **{n_rows} langkah** ({n_rows * 2} detik)")
    else:
        # Fallback ke session_state jika file belum ada
        df_history = pd.DataFrame({
            "Timestep"          : list(range(len(st.session_state["power_history"]))),
            "Waktu (detik)"     : [i * 2 for i in range(len(st.session_state["power_history"]))],
            "Rod_Kompensasi (%)" : st.session_state["rod_komp_history"],
            "Rod_Pengatur (%)"  : st.session_state["rod_peng_history"],
            "Daya (kW)"         : [round(float(p), 3) for p in st.session_state["power_history"]]
        })
        csv_data = df_history.to_csv(index=False).encode("utf-8")
        st.caption(f"📊 Total data: **{len(st.session_state['power_history'])} langkah** (dari buffer tampilan)")

    st.download_button(
        "📥 Unduh Histori CSV",
        data=csv_data,
        file_name="histori_simulasi_reaktor.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ==============================================================================
# AUTO REFRESH
# ==============================================================================
if st.session_state["is_running"]:
    time.sleep(float(sim_speed))
    st.rerun()
