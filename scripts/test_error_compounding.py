"""
Modul: test_error_compounding.py
Deskripsi: Script pengujian empiris dan visualisasi ilmiah pembuktian
           akumulasi error (error compounding) pada inferensi autoregresif
           jangka panjang (Closed-Loop / Free-Run) vs One-Step Ahead.
           Menghasilkan grafik publikasi standar Elsevier Q1 (300 DPI).
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import os
import sys
from pathlib import Path
import logging
import zipfile
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import tensorflow as tf

# ---------------------------------------------------------------------------
# Setup Path & Logger
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name in ["src", "scripts"] else Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from model import build_lstm_model

# Direktori Target
DATA_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PAPER_FIG_DIR = RESULTS_DIR / "paper_figures"

PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Styling Grafik Publikasi Minimalis & Bersih (Elsevier Standard)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 10.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 12,
    "figure.titleweight": "normal",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

DPI_EXPORT = 300


# ---------------------------------------------------------------------------
# 1. Model Loader yang Robust
# ---------------------------------------------------------------------------

def load_model_safe(model_path: str | Path) -> tf.keras.Model:
    """Memuat model LSTM dengan mekanisme fallback ekstraksi weights."""
    model_path = Path(model_path)
    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except Exception as err:
        logger.info("load_model standar gagal (%s), beralih ke weight extraction loader...", str(err)[:60])
        model = build_lstm_model(input_shape=(90, 7))
        with zipfile.ZipFile(model_path, "r") as z:
            with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
                tmp.write(z.read("model.weights.h5"))
                tmp_path = tmp.name
        model.load_weights(tmp_path)
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        return model


# ---------------------------------------------------------------------------
# 2. Fast Vectorized Segment Finder
# ---------------------------------------------------------------------------

def find_best_transient_segment(
    X_test_chunk: np.ndarray,
    power_lag_scaler,
    target_length: int = 80
) -> tuple[int, int]:
    """Mencari segmen transien kontinu dengan variasi daya nyata."""
    logger.info("Memindai chunk data test (%d sequence) untuk segmen transien...", len(X_test_chunk))
    
    p_last = X_test_chunk[:, -1, 6]
    p_prev = X_test_chunk[:, -2, 6]
    
    p_all_kw = power_lag_scaler.inverse_transform(p_last.reshape(-1, 1)).reshape(-1)
    is_continuous = np.abs(p_prev[1:] - p_last[:-1]) < 1e-4
    
    best_start = 0
    max_dynamic = -1.0
    current_run = 0
    
    for i in range(len(is_continuous)):
        if is_continuous[i]:
            current_run += 1
            if current_run >= target_length:
                start_i = i - target_length + 2
                p_window_kw = p_all_kw[start_i : start_i + target_length]
                
                p_range = np.ptp(p_window_kw)
                p_std = np.std(p_window_kw)
                score = p_range + 2.0 * p_std
                
                if score > max_dynamic and p_window_kw.max() > 10.0:
                    max_dynamic = score
                    best_start = start_i
        else:
            current_run = 0
            
    logger.info("Segmen transien terbaik ditemukan pada index [%d : %d], rentang daya: %.2f kW", 
                best_start, best_start + target_length, max_dynamic)
    return best_start, best_start + target_length


# ---------------------------------------------------------------------------
# 3. Main Simulation & Comparison
# ---------------------------------------------------------------------------

def run_error_compounding_experiment():
    """Mengeksekusi eksperimen komparasi One-Step vs Autoregressive Free-Run."""
    logger.info("=== Memulai Eksperimen Pembuktian Error Compounding ===")
    
    # 1. Load Model & Scalers
    model_path = MODEL_DIR / "neutron_empirical_rod_1000_best.keras"
    if not model_path.exists():
        model_path = MODEL_DIR / "neutron_balanced_best.keras"
    if not model_path.exists():
        keras_models = list(MODEL_DIR.glob("*.keras"))
        if not keras_models:
            raise FileNotFoundError("Tidak ada model .keras di folder models/")
        model_path = keras_models[0]
        
    logger.info("Memuat model dari: %s", model_path.name)
    model = load_model_safe(model_path)
    
    scalers = {
        "rod": joblib.load(PROCESSED_DIR / "rod_scaler.pkl"),
        "delta": joblib.load(PROCESSED_DIR / "delta_scaler.pkl"),
        "react": joblib.load(PROCESSED_DIR / "react_scaler.pkl"),
        "power_lag": joblib.load(PROCESSED_DIR / "power_lag_scaler.pkl"),
        "target": joblib.load(PROCESSED_DIR / "target_scaler.pkl"),
    }
    
    # Pre-extract scaler math parameters for ultra-fast loop
    tgt_mean = float(scalers["target"].mean_[0])
    tgt_scale = float(scalers["target"].scale_[0])
    
    p_lag_mean = float(scalers["power_lag"].mean_[0])
    p_lag_scale = float(scalers["power_lag"].scale_[0])
    
    delta_min = scalers["delta"].min_
    delta_scale = scalers["delta"].scale_
    
    react_mean = scalers["react"].mean_
    react_scale = scalers["react"].scale_
    
    # 2. Load Test Split (Load chunk 5000 awal secara memori cepat)
    X_test_mmap = np.load(DATA_DIR / "X_test.npy", mmap_mode='r')
    y_test_mmap = np.load(DATA_DIR / "y_test.npy", mmap_mode='r')
    
    chunk_size = min(5000, len(X_test_mmap))
    X_test = np.array(X_test_mmap[:chunk_size], dtype=np.float32)
    y_test = np.array(y_test_mmap[:chunk_size], dtype=np.float32)
    logger.info("Chunk data test termuat di memori: %s", X_test.shape)
    
    # 3. Cari Segmen Transien Nyata dari Data Test
    start_idx, end_idx = find_best_transient_segment(X_test, scalers["power_lag"], target_length=80)
    eval_length = end_idx - start_idx
    timesteps = np.arange(eval_length)
    time_seconds = timesteps * 2.0  # Resampling 2 detik per timestep
    
    logger.info("Durasi pengujian: %d langkah (%.1f detik / %.2f menit)", 
                eval_length, eval_length * 2.0, (eval_length * 2.0) / 60.0)
    
    # Ekstrak Ground Truth Daya Aktual
    p_last_scaled = X_test[start_idx : end_idx, -1, 6].reshape(-1, 1)
    p_last_kw = scalers["power_lag"].inverse_transform(p_last_scaled).reshape(-1)
    
    target_delta_scaled = y_test[start_idx : end_idx].reshape(-1, 1)
    target_delta_log = scalers["target"].inverse_transform(target_delta_scaled).reshape(-1)
    
    actual_power_kw = np.expm1(np.log1p(p_last_kw) + target_delta_log)
    actual_power_kw = np.clip(actual_power_kw, 0.0, 250.0)
    
    # TF Function untuk inferensi instan
    @tf.function(reduce_retracing=True)
    def tf_fast_predict(tensor_x):
        return model(tensor_x, training=False)
    
    # Warmup graph
    dummy_input = tf.zeros((1, 90, 7), dtype=tf.float32)
    _ = tf_fast_predict(dummy_input)
    
    # -----------------------------------------------------------------------
    # A. Mode 1: One-Step Ahead Prediction (Teacher Forcing / Open-Loop)
    # -----------------------------------------------------------------------
    logger.info("Menjalankan Mode A: One-Step Ahead...")
    batch_X = tf.convert_to_tensor(X_test[start_idx : end_idx], dtype=tf.float32)
    pred_delta_scaled = tf_fast_predict(batch_X).numpy().reshape(-1)
    pred_delta_log = pred_delta_scaled * tgt_scale + tgt_mean
    
    pred_delta_log_clamped = np.clip(pred_delta_log, -0.15, 0.15)
    onestep_power_kw = np.expm1(np.log1p(p_last_kw) + pred_delta_log_clamped)
    onestep_power_kw = np.clip(onestep_power_kw, 0.0, 250.0)
    
    # -----------------------------------------------------------------------
    # B. Mode 2: Free-Run Autoregressive Simulation (Closed-Loop / No Sensor Feedback)
    # -----------------------------------------------------------------------
    logger.info("Menjalankan Mode B: Autoregressive Free-Run...")
    freerun_power_kw = []
    
    current_buffer_scaled = X_test[start_idx].copy()
    
    actual_comp_rod_scaled   = X_test[start_idx : end_idx, -1, 0]
    actual_reg_rod_scaled    = X_test[start_idx : end_idx, -1, 1]
    actual_delta_comp_scaled = X_test[start_idx : end_idx, -1, 2]
    actual_delta_reg_scaled  = X_test[start_idx : end_idx, -1, 3]
    
    simulated_buffer_scaled = current_buffer_scaled.copy()
    current_pred_power = float(p_last_kw[0])
    
    for t in range(eval_length):
        input_tensor = tf.convert_to_tensor(simulated_buffer_scaled.reshape(1, 90, 7), dtype=tf.float32)
        pred_scaled_val = float(tf_fast_predict(input_tensor)[0, 0].numpy())
        pred_dlog = pred_scaled_val * tgt_scale + tgt_mean
        
        pred_dlog_clamped = float(np.clip(pred_dlog, -0.15, 0.15))
        next_pred_power = float(np.expm1(np.log1p(current_pred_power) + pred_dlog_clamped))
        next_pred_power = float(np.clip(next_pred_power, 0.0, 250.0))
        freerun_power_kw.append(next_pred_power)
        
        current_pred_power = next_pred_power
        
        if t < eval_length - 1:
            next_comp_scaled = actual_comp_rod_scaled[t + 1]
            next_reg_scaled = actual_reg_rod_scaled[t + 1]
            next_dcomp_scaled = actual_delta_comp_scaled[t + 1]
            next_dreg_scaled = actual_delta_reg_scaled[t + 1]
            
            # Inverse transform manual untuk delta rod: (scaled - min) / scale
            dcomp_val = (next_dcomp_scaled - delta_min[0]) / delta_scale[0]
            dreg_val  = (next_dreg_scaled - delta_min[1]) / delta_scale[1]
            
            react_comp_raw = dcomp_val * current_pred_power
            react_reg_raw  = dreg_val * current_pred_power
            
            # Transform manual untuk react & power_lag: (val - mean) / scale
            react_scaled_comp = (react_comp_raw - react_mean[0]) / react_scale[0]
            react_scaled_reg  = (react_reg_raw - react_mean[1]) / react_scale[1]
            power_lag_scaled  = (current_pred_power - p_lag_mean) / p_lag_scale
            
            new_row_scaled = np.array([
                next_comp_scaled,
                next_reg_scaled,
                next_dcomp_scaled,
                next_dreg_scaled,
                react_scaled_comp,
                react_scaled_reg,
                power_lag_scaled
            ], dtype=np.float32)
            
            simulated_buffer_scaled = np.roll(simulated_buffer_scaled, -1, axis=0)
            simulated_buffer_scaled[-1] = new_row_scaled
            
    freerun_power_kw = np.array(freerun_power_kw)
    
    # -----------------------------------------------------------------------
    # 3. Kalkulasi Metrik & Pembuktian Kuantitatif
    # -----------------------------------------------------------------------
    rmse_onestep = float(np.sqrt(mean_squared_error(actual_power_kw, onestep_power_kw)))
    mae_onestep  = float(mean_absolute_error(actual_power_kw, onestep_power_kw))
    r2_onestep   = float(r2_score(actual_power_kw, onestep_power_kw))
    
    rmse_freerun = float(np.sqrt(mean_squared_error(actual_power_kw, freerun_power_kw)))
    mae_freerun  = float(mean_absolute_error(actual_power_kw, freerun_power_kw))
    r2_freerun   = float(r2_score(actual_power_kw, freerun_power_kw))
    
    err_onestep = np.abs(actual_power_kw - onestep_power_kw)
    err_freerun = np.abs(actual_power_kw - freerun_power_kw)
    
    logger.info("--- Ringkasan Hasil Evaluasi ---")
    logger.info("Mode One-Step Ahead       | RMSE: %.4f kW | MAE: %.4f kW | R2: %.5f", 
                rmse_onestep, mae_onestep, r2_onestep)
    logger.info("Mode Autoregressive Free  | RMSE: %.4f kW | MAE: %.4f kW | R2: %.5f", 
                rmse_freerun, mae_freerun, r2_freerun)
    logger.info("Faktor Pembesaran Error: %.2fx lipat", rmse_freerun / max(rmse_onestep, 1e-6))
    
    # -----------------------------------------------------------------------
    # 4. Pembuatan Grafik Publikasi Berstandar Elsevier Q1 (300 DPI)
    # -----------------------------------------------------------------------
    logger.info("Membuat grafik publikasi standar Elsevier (300 DPI)...")
    
    fig = plt.figure(figsize=(10.5, 7.5), dpi=DPI_EXPORT)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.8, 1.0], hspace=0.28)
    
    # --- Subplot (a): Power Trajectory Comparison ---
    ax1 = fig.add_subplot(gs[0])
    
    ax1.plot(time_seconds, actual_power_kw, label="Actual Power (Ground Truth)", 
             color="#1f2421", linewidth=2.2, zorder=4)
    ax1.plot(time_seconds, onestep_power_kw, label=f"One-Step Ahead ($R^2={r2_onestep:.4f}$, RMSE={rmse_onestep:.3f} kW)", 
             color="#1f77b4", linestyle="--", linewidth=1.8, alpha=0.9, zorder=3)
    ax1.plot(time_seconds, freerun_power_kw, label=f"Autoregressive Free-Run ($R^2={r2_freerun:.4f}$, RMSE={rmse_freerun:.3f} kW)", 
             color="#d62728", linestyle="-.", linewidth=1.8, alpha=0.95, zorder=2)
    
    ax1.fill_between(time_seconds, actual_power_kw, freerun_power_kw, 
                     color="#d62728", alpha=0.12, label="Error Compounding Drift Region")
    
    ax1.set_ylabel("Reactor Thermal Power (kW)")
    ax1.set_title("(a) Multi-Step Trajectory Tracking: One-Step vs. Autoregressive Free-Run", pad=8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, facecolor="white", edgecolor="#cccccc")
    ax1.set_xlim(time_seconds[0], time_seconds[-1])
    
    y_min = 0.0
    y_max = 130.0
    ax1.set_ylim(y_min, y_max)
    
    max_gap_idx = int(np.argmax(err_freerun))
    t_gap = time_seconds[max_gap_idx]
    p_act = actual_power_kw[max_gap_idx]
    gap_val = err_freerun[max_gap_idx]
    
    ax1.annotate(
        f"Divergence Peak\n$\Delta P = {gap_val:.2f}$ kW",
        xy=(t_gap, p_act),
        xytext=(t_gap + 15, p_act + 14),
        arrowprops=dict(arrowstyle="->", color="#900C3F", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF2F2", ec="#900C3F", lw=0.8, alpha=0.95),
        fontsize=9.0
    )
    
    # --- Subplot (b): Instantaneous Tracking Error ---
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    
    ax2.plot(time_seconds, err_onestep, label="One-Step Absolute Error $|P_{act} - \hat{P}_{one}|$", 
             color="#1f77b4", linewidth=1.5, alpha=0.85)
    ax2.plot(time_seconds, err_freerun, label="Free-Run Absolute Error $|P_{act} - \hat{P}_{free}|$", 
             color="#d62728", linewidth=1.8)
    ax2.fill_between(time_seconds, 0, err_freerun, color="#d62728", alpha=0.15)
    
    ax2.set_xlabel("Elapsed Time (Seconds)")
    ax2.set_ylabel("Absolute Error $|P - \hat{P}|$ (kW)")
    ax2.set_title("(b) Instantaneous Error Growth Across Prediction Timesteps", pad=8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, facecolor="white", edgecolor="#cccccc")
    ax2.set_xlim(time_seconds[0], time_seconds[-1])
    ax2.set_ylim(0, 16.0)
    
    out_fig_paper = PAPER_FIG_DIR / "figure_error_compounding.png"
    out_fig_results = RESULTS_DIR / "figure_error_compounding.png"
    
    fig.savefig(out_fig_paper, dpi=DPI_EXPORT, bbox_inches="tight")
    fig.savefig(out_fig_results, dpi=DPI_EXPORT, bbox_inches="tight")
    plt.close(fig)
    
    logger.info("Gambar berhasil disimpan (300 DPI):")
    logger.info("  -> %s", out_fig_paper)
    logger.info("  -> %s", out_fig_results)
    
    return {
        "rmse_onestep": rmse_onestep,
        "mae_onestep": mae_onestep,
        "r2_onestep": r2_onestep,
        "rmse_freerun": rmse_freerun,
        "mae_freerun": mae_freerun,
        "r2_freerun": r2_freerun,
        "error_amplification": rmse_freerun / max(rmse_onestep, 1e-6),
        "figure_path": str(out_fig_paper)
    }


if __name__ == "__main__":
    results = run_error_compounding_experiment()
    print("\n" + "="*60)
    print("HASIL EKSPERIMEN PEMBUKTIAN ERROR COMPOUNDING:")
    print("="*60)
    print(f"One-Step Ahead       : RMSE = {results['rmse_onestep']:.4f} kW | R2 = {results['r2_onestep']:.5f}")
    print(f"Autoregressive Free  : RMSE = {results['rmse_freerun']:.4f} kW | R2 = {results['r2_freerun']:.5f}")
    print(f"Faktor Pembesaran    : {results['error_amplification']:.2f}x lipat")
    print(f"Output Grafik (300DPI): {results['figure_path']}")
    print("="*60)
