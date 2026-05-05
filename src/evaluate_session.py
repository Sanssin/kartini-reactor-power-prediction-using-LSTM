"""
Script: evaluate_session.py
Deskripsi: Evaluasi model pada satu sesi operasi penuh untuk melihat kemampuan model 
           dalam menangkap pola daya reaktor dan mendeteksi overfitting/error akumulatif.
           Membandingkan Daya Aktual vs Prediksi One-Step vs Prediksi Autoregresif.
Author: Gemini CLI
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from typing import Optional
from sklearn.metrics import mean_absolute_error, mean_squared_error

from preprocessing import (
    load_merged_data,
    clean_data,
    apply_differencing,
    create_sequences_for_session,
    SEQUENCE_LENGTH,
    FEATURE_COLS,
    TARGET_COL,
    SESSION_COL
)
from predict import (
    load_model,
    load_inference_scalers,
    predict_multi_step,
    prepare_input_sequence,
    apply_power_guard
)
from runtime_env import (
    MODEL_DIR, 
    RESULT_DIR, 
    PROCESSED_DIR,
    ensure_directories,
    enable_gpu_memory_growth
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

def run_session_evaluation(session_id: Optional[str] = None) -> None:
    ensure_directories()
    enable_gpu_memory_growth()
    
    # 1. Load Artefak
    model_path = MODEL_DIR / "neutron_best.keras"
    if not model_path.exists():
        logger.error(f"Model tidak ditemukan di {model_path}.")
        return

    model = load_model(model_path)
    target_scaler, feature_scaler = load_inference_scalers()

    # 2. Load dan Siapkan Data
    logger.info("Memuat dan membersihkan data...")
    df = load_merged_data(PROCESSED_DIR / "merged_kartini.csv")
    df = clean_data(df)
    
    # Pilih sesi (ambil yang terpanjang jika tidak ditentukan)
    if session_id is None:
        session_counts = df[SESSION_COL].value_counts()
        session_id = session_counts.index[0] # Ambil sesi dengan data terbanyak
        logger.info(f"Otomatis memilih sesi terpanjang: {session_id} ({session_counts.iloc[0]} baris)")
    
    session_df = df[df[SESSION_COL] == session_id].copy().reset_index(drop=True)
    
    # Terapkan differencing untuk mendapatkan power_diff aktual
    session_diff_df = apply_differencing(session_df)
    
    # 3. Prediksi One-Step-Ahead
    # Kita butuh X untuk seluruh sesi
    input_cols = FEATURE_COLS + ["power_diff"]
    session_data = session_diff_df[input_cols].to_numpy()
    
    X_session, y_diff_actual = create_sequences_for_session(session_data, SEQUENCE_LENGTH)
    
    # Scale X_session
    X_scaled = X_session.copy()
    n_samples, seq_len, n_features = X_scaled.shape
    X_2d = X_scaled.reshape(-1, n_features)
    X_2d[:, :3] = feature_scaler.transform(X_2d[:, :3])
    X_2d[:, 3] = target_scaler.transform(X_2d[:, 3].reshape(-1, 1)).reshape(-1)
    X_scaled = X_2d.reshape(n_samples, seq_len, n_features)
    
    logger.info(f"Menjalankan prediksi One-Step untuk {len(X_scaled)} sampel...")
    y_diff_pred_scaled = model.predict(X_scaled, verbose=0).reshape(-1, 1)
    y_diff_pred = target_scaler.inverse_transform(y_diff_pred_scaled).reshape(-1)
    
    # Rekonstruksi Daya Absolut One-Step
    # Start power adalah daya pada index SEQUENCE_LENGTH (karena diff dimulai dari sana)
    # y_diff_actual[i] adalah perubahan daya antara timestep t dan t-1
    # Daya aktual pada index SEQUENCE_LENGTH adalah baseline
    actual_powers = session_diff_df[TARGET_COL].values[SEQUENCE_LENGTH:]
    
    one_step_powers = []
    # Untuk One-Step, daya(t) = daya_aktual(t-1) + diff_pred(t)
    for i in range(len(y_diff_pred)):
        last_actual_power = session_diff_df[TARGET_COL].values[SEQUENCE_LENGTH + i]
        pred_power = last_actual_power + y_diff_pred[i]
        one_step_powers.append(apply_power_guard(pred_power))
    
    one_step_powers = np.array(one_step_powers)

    # 4. Prediksi Autoregresif (Multi-step)
    # Kita mulai dari sequence pertama yang tersedia
    initial_sequence = session_data[:SEQUENCE_LENGTH]
    # Skenario rod diambil dari data aktual sepanjang sisa sesi
    rod_scenario = session_diff_df[FEATURE_COLS].values[SEQUENCE_LENGTH + 1:]
    initial_last_power = session_diff_df[TARGET_COL].values[SEQUENCE_LENGTH]
    
    logger.info(f"Menjalankan prediksi Autoregresif untuk {len(rod_scenario)} langkah...")
    autoregressive_powers = predict_multi_step(
        model=model,
        initial_sequence=initial_sequence,
        rod_scenario=rod_scenario,
        scaler=target_scaler,
        feature_scaler=feature_scaler,
        initial_last_power_kw=initial_last_power
    )
    
    # 5. Hitung Metrik
    # Sesuaikan panjang array karena autoregressive mungkin 1 step lebih pendek/panjang tergantung slicing
    min_len = min(len(actual_powers), len(one_step_powers), len(autoregressive_powers))
    # Ensure arrays are plain numpy floats for sklearn/np functions
    y_true = np.asarray(actual_powers[:min_len], dtype=float)
    y_one_step = np.asarray(one_step_powers[:min_len], dtype=float)
    y_auto = np.asarray(autoregressive_powers[:min_len], dtype=float)
    
    rmse_one = np.sqrt(mean_squared_error(y_true, y_one_step))
    mae_one = mean_absolute_error(y_true, y_one_step)
    
    rmse_auto = np.sqrt(mean_squared_error(y_true, y_auto))
    mae_auto = mean_absolute_error(y_true, y_auto)
    
    logger.info(f"METRIK SESI {session_id}:")
    logger.info(f"One-Step      -> RMSE: {rmse_one:.4f}, MAE: {mae_one:.4f}")
    logger.info(f"Autoregressive -> RMSE: {rmse_auto:.4f}, MAE: {mae_auto:.4f}")

    # 6. Plotting
    plt.figure(figsize=(15, 10))
    
    # Subplot 1: Daya (kW)
    plt.subplot(2, 1, 1)
    time_steps = np.arange(min_len) * 2 # 2 detik per step
    plt.plot(time_steps, y_true, label='Aktual (Real)', color='black', linewidth=2, alpha=0.8)
    plt.plot(time_steps, y_one_step, label='Prediksi One-Step', color='blue', linestyle='--', alpha=0.7)
    plt.plot(time_steps, y_auto, label='Prediksi Autoregresif (Feedback)', color='red', linewidth=1.5, alpha=0.9)
    
    plt.title(f'Evaluasi Sesi Operasi: {session_id}')
    plt.ylabel('Daya Reaktor (kW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot 2: Posisi Batang Kendali
    plt.subplot(2, 1, 2)
    for i, col in enumerate(FEATURE_COLS):
        plt.plot(time_steps, rod_scenario[:min_len, i], label=col)
    plt.xlabel('Waktu (detik)')
    plt.ylabel('Posisi Batang (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = RESULT_DIR / f"eval_session_{session_id}.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    logger.info(f"Plot evaluasi disimpan di: {plot_path}")

if __name__ == "__main__":
    run_session_evaluation()
