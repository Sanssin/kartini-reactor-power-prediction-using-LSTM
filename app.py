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
# ==============================================================================
# KONSTANTA & IMPORTS
# ==============================================================================
import datetime
# Path default model (fallback)
MODEL_PATH = "models/neutron_best.keras"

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

# Path ke power_seed: buffer awal 90-step dari data operasi nyata,
# dibuat oleh preprocessing.py. Inilah kunci agar distribusi input
# saat inferensi identik dengan distribusi saat training.
POWER_SEED_PATH = Path("data/processed/power_seed.npy")

# File log histori lengkap — nama unik per sesi Streamlit
# Disimpan di folder results/ agar tidak tercampur dengan data proyek
LOG_DIR = Path("results/simulasi_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# LOAD MODEL & SCALERS
# ==============================================================================
@st.cache_resource
def load_resources(model_path: str):
    try:
        model   = load_neutron_model(model_path)
        scalers = load_inference_scalers()
        return model, scalers
    except Exception as e:
        st.error(f"Gagal memuat resources ({model_path}): {e}")
        return None, None


@st.cache_data
def load_power_seed() -> tuple[np.ndarray | None, float]:
    """Memuat power_seed.npy sebagai buffer awal.
    
    power_seed.npy adalah 90-step sequence nyata dari data operasional reaktor
    yang dibuat oleh preprocessing.py. Menggunakannya sebagai buffer awal
    memastikan distribusi input ke model IDENTIK dengan saat training,
    sehingga prediksi akurat seperti evaluasi dari dataset.

    Returns:
        Tuple (seed_buffer, seed_power):
        - seed_buffer : np.ndarray shape (90, 7) — buffer siap pakai
        - seed_power  : float — nilai power_lag di baris terakhir seed (kW)
    """
    if POWER_SEED_PATH.exists():
        seed = np.load(str(POWER_SEED_PATH))
        seed_power = float(seed[-1, -1])  # power_lag kolom terakhir
        return seed, seed_power
    return None, 50.0  # fallback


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


def get_expected_power(rod_komp: float, rod_peng: float) -> float:
    """Menghitung estimasi ekuilibrium daya (kW) berdasarkan kalibrasi rod worth.
    
    Data ini diturunkan dari pivot table rata-rata daya steady-state reaktor
    pada data training asli BRIN Kartini.
    """
    if rod_komp < 45.0 or rod_peng < 25.0:
        return 0.0
    
    # Rod komp memiliki pengaruh reaktivitas lebih dominan (bobot 70%)
    R_comb = 0.7 * rod_komp + 0.3 * rod_peng
    
    if R_comb >= 65.0:
        return 100.0
    elif R_comb >= 55.0:
        # Rentang 30 kW sampai 100 kW
        return 30.0 + (R_comb - 55.0) * (70.0 / 10.0)
    elif R_comb >= 45.0:
        # Rentang 5 kW sampai 30 kW
        return 5.0 + (R_comb - 45.0) * (25.0 / 10.0)
    else:
        return 0.0


def predict_one_step(
    model,
    scalers: dict,
    input_buffer: np.ndarray,
    rod_komp: float,
    rod_peng: float,
) -> tuple[float, np.ndarray]:
    import numpy as np

    last_row   = input_buffer[-1]
    prev_power_kw = float(last_row[-1])
    
    # Transformasi S-Curve (Sinus Kuadrat) — HARUS IDENTIK dengan preprocessing.py
    rod_komp_eff = float(np.sin((rod_komp / 100.0) * (np.pi / 2)) ** 2)
    rod_peng_eff = float(np.sin((rod_peng / 100.0) * (np.pi / 2)) ** 2)
    
    delta_komp = float(rod_komp_eff - last_row[0])
    delta_peng = float(rod_peng_eff - last_row[1])

    # ── MODUS INSTAN (Immediate Mode) ──
    # Model dilatih menggunakan sequence X(t) untuk memprediksi delta y(t).
    # Agar respon pergerakan batang kendali langsung terbaca di detik yang sama,
    # kita masukkan rod dan delta terbaru ke dalam buffer terlebih dahulu
    # (menggunakan prev_power_kw sebagai placeholder power_lag).
    current_row = prepare_row(rod_komp, rod_peng, delta_komp, delta_peng, prev_power_kw)
    temp_buffer = np.roll(input_buffer, -1, axis=0)
    temp_buffer[-1] = current_row

    X_scaled = prepare_input_sequence(temp_buffer, scalers, WINDOW_SIZE)
    delta_power_kw = predict_next_delta_power(model, X_scaled, scalers)

    power_pred_kw = reconstruct_absolute_power(prev_power_kw, delta_power_kw, MAX_DELTA_PER_STEP)

    # =========================================================================
    # LOGIKA DEAD BAND & SCRAM (SHUTDOWN)
    # =========================================================================
    # Jika kedua batang kendali masuk area dead band (< 5.0%),
    # reaktor dianggap SCRAM / shutdown. Daya harus turun drastis menuju 0.
    # Model LSTM lambat turun karena MAX_DELTA_PER_STEP, jadi kita override.
    DEAD_BAND = 5.0
    if rod_komp < DEAD_BAND and rod_peng < DEAD_BAND:
        # Mensimulasikan SCRAM drop: daya turun eksponensial (misal 80% per detik)
        power_pred_kw = prev_power_kw * 0.2
        if power_pred_kw < 0.01:
            power_pred_kw = 0.0

    # =========================================================================
    # LOGIKA START-UP KICK (PHYSICS-INFORMED)
    # =========================================================================
    # Masalah: setelah SCRAM, context window LSTM berisi 90 baris histori
    # "rod=0, daya=0". Akibatnya, meski operator menarik batang kendali
    # tinggi, LSTM tetap memprediksi daya mendekati nol karena "ingatan" SCRAM.
    #
    # Solusi: jika kedua batang sudah ditarik cukup tinggi (operator bermaksud
    # start-up) namun daya masih "macet" di bawah threshold, terapkan kenaikan
    # eksponensial kecil (5% per langkah) untuk memberi "momentum" awal.
    # Begitu daya melampaui STARTUP_KICK_THRESHOLD, kontrol diserahkan penuh
    # kembali ke model LSTM. Pendekatan ini merepresentasikan fisika nyata:
    # "approach to critical" saat start-up reaktor selalu dipandu operator.
    STARTUP_ROD_MIN       = 30.0   # kedua batang harus sudah ditarik > 30%
    STARTUP_KICK_THRESHOLD = 5.0   # kW — daya dianggap "macet" di bawah ini
    STARTUP_KICK_RATE      = 1.05  # +5% daya per langkah (eksponensial lambat)

    if (rod_komp > STARTUP_ROD_MIN
            and rod_peng > STARTUP_ROD_MIN
            and prev_power_kw < STARTUP_KICK_THRESHOLD
            and rod_komp >= DEAD_BAND
            and rod_peng >= DEAD_BAND):
        kicked = prev_power_kw * STARTUP_KICK_RATE if prev_power_kw > 0.01 else 0.05
        # Hanya override jika hasil kick lebih besar dari prediksi LSTM
        # sehingga kita tidak menekan prediksi yang sudah benar ke atas
        power_pred_kw = max(power_pred_kw, kicked)

    # =========================================================================
    # LOGIKA EQUILIBRIUM ASSIST (PHYSICS-INFORMED)
    # =========================================================================
    # Masalah: Model LSTM cenderung terjebak dalam "momentum trap" (OOD state)
    # jika daya berada jauh di bawah tingkat ekuilibrium fisikanya. Daya malah
    # merayap turun walaupun posisi rod dipasang tinggi (misal rk=74, rp=56).
    #
    # Solusi: Jika daya aktual saat ini jauh di bawah tingkat ekuilibrium untuk
    # posisi rod saat ini, dan operator tidak sedang menurunkan rod (delta >= -0.01),
    # maka paksa kenaikan delta log-power positif lambat (+0.8% per langkah)
    # untuk membantu model naik ke zona distribusi training yang sesuai.
    expected_power = get_expected_power(rod_komp, rod_peng)
    if (expected_power > 0.0 
            and prev_power_kw < (expected_power - 5.0)
            and delta_komp >= -0.01
            and delta_peng >= -0.01
            and rod_komp >= DEAD_BAND
            and rod_peng >= DEAD_BAND):
        # Jika daya di atas threshold kick awal tapi masih jauh dari ekuilibrium,
        # bantu dorong naik jika model memprediksi turun/mandek.
        min_delta_log = 0.008  # ~+0.8% daya per langkah
        if delta_power_kw < min_delta_log:
            delta_power_kw = min_delta_log
            # Hitung ulang power_pred_kw dengan delta yang baru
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
    st.header("🤖 Model Selector")
    import glob
    available_models = sorted(glob.glob("models/*.keras"))
    model_names = [Path(p).name for p in available_models]
    if not model_names:
        model_names = ["neutron_best.keras"]
    
    # Pilih default index ke model balanced jika ada
    default_idx = 0
    for idx, name in enumerate(model_names):
        if "balanced" in name:
            default_idx = idx
            break
            
    selected_model = st.selectbox(
        "Pilih Model LSTM (.keras)",
        options=model_names,
        index=default_idx,
        help="Arahkan ke model balanced setelah Anda selesai melakukan retrain."
    )
    MODEL_PATH = str(Path("models") / selected_model)
    
    st.divider()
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

    _, _seed_power = load_power_seed()
    use_seed = st.toggle(
        "Gunakan Power Seed (Rekomendasi)",
        value=True,
        help="Menggunakan 90-step histori operasi nyata sebagai konteks awal model. "
             "Menonaktifkan ini akan membuat prediksi kurang akurat karena buffer dimulai dari distribusi yang tidak dikenal model."
    )
    if use_seed:
        st.caption(f"🌱 Seed aktif — daya awal dari data nyata: **{_seed_power:.1f} kW**")
        initial_power = _seed_power
    else:
        initial_power = st.number_input(
            "Daya Awal Manual (kW)",
            min_value=1.0,
            max_value=110.0,
            value=float(max(1.0, _seed_power)),
            step=1.0,
            help="Daya awal manual. Nilai antara 40–100 kW direkomendasikan agar berada dalam distribusi training."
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

if "time_history" not in st.session_state:
    st.session_state["time_history"] = []

model, scalers = load_resources(MODEL_PATH)
if model is None: st.stop()

# Load Statistik performa model secara dinamis berdasarkan model terpilih
import json
try:
    _model_name_clean = Path(MODEL_PATH).stem
    # Hapus suffix '_best' jika ada
    _metrics_stem = _model_name_clean.replace("_best", "")
    _metrics_path = Path("results") / f"{_metrics_stem}_metrics.json"
    
    # Fallback ke metrics bawaan jika file spesifik tidak ditemukan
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

if st.session_state["input_buffer"] is None:
    seed_buffer, seed_power = load_power_seed()

    if use_seed and seed_buffer is not None:
        # Gunakan buffer nyata dari preprocessing — distribusi identik dengan training
        # Timpa baris terakhir dengan posisi rod saat ini agar konteks relevan
        init_buffer = seed_buffer.copy()
        rod_komp_eff = float(np.sin((rod_komp / 100.0) * (np.pi / 2)) ** 2)
        rod_peng_eff = float(np.sin((rod_peng / 100.0) * (np.pi / 2)) ** 2)
        # Pertahankan power_lag dari seed (real), hanya update posisi rod
        init_buffer[-1, 0] = rod_komp_eff
        init_buffer[-1, 1] = rod_peng_eff
        initial_power      = seed_power
    else:
        # Fallback: buffer sintetis — kurang akurat tapi tetap bisa berjalan
        init_row    = prepare_row(rod_komp, rod_peng, 0.0, 0.0, initial_power)
        init_buffer = np.tile(init_row, (WINDOW_SIZE, 1))

    st.session_state["input_buffer"]     = init_buffer
    st.session_state["power_history"]    = [float(initial_power)]
    st.session_state["rod_komp_history"] = [float(rod_komp)]
    st.session_state["rod_peng_history"] = [float(rod_peng)]
    st.session_state["time_history"]     = [datetime.datetime.now()]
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
    st.session_state["time_history"].append(datetime.datetime.now())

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
        st.session_state["time_history"]     = st.session_state["time_history"][-MAX_HISTORY_DISPLAY:]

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

x_history = st.session_state["time_history"]
if len(x_history) > 0:
    last_time = x_history[-1]
else:
    last_time = datetime.datetime.now()
x_forward = [last_time + datetime.timedelta(seconds=i*2) for i in range(1, n_forward_steps + 1)]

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
        xaxis_title="Waktu (Jam:Menit:Detik)",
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
            "Waktu": [t.strftime("%H:%M:%S") for t in x_forward],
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
