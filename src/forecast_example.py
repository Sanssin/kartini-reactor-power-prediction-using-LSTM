"""
Script: forecast_example.py
Deskripsi: Contoh simulasi "What-If" untuk memprediksi daya reaktor 10 menit ke depan
           berdasarkan skenario pergerakan batang kendali.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from pathlib import Path

from predict import (
    load_model, 
    load_inference_scalers, 
    predict_multi_step,
    SEQUENCE_LENGTH
)
from runtime_env import MODEL_DIR, RESULT_DIR, ensure_directories

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

def run_10min_forecast_simulation():
    ensure_directories()
    
    # 1. Load Artefak
    model_path = MODEL_DIR / "neutron_best.keras"
    if not model_path.exists():
        logger.error(f"Model tidak ditemukan di {model_path}. Harap jalankan training terlebih dahulu.")
        return

    model = load_model(model_path)
    target_scaler, feature_scaler = load_inference_scalers()

    # 2. Siapkan Kondisi Awal (T=0)
    # Misal: Reaktor stabil di 50 kW, posisi rod di 50%
    initial_power_kw = 50.0
    initial_rods = np.array([50.0, 50.0, 50.0])
    
    # Buat sequence awal (10 timestep terakhir sebelum simulasi)
    # Asumsi: stabil, jadi power_diff = 0
    initial_sequence = np.zeros((SEQUENCE_LENGTH, 4))
    initial_sequence[:, :3] = initial_rods
    initial_sequence[:, 3] = 0.0

    # 3. Buat Skenario Batang Kendali (10 Menit = 300 langkah @ 2s)
    n_steps = 300 
    time_arr = np.arange(n_steps) * 2  # dalam detik
    
    # Skenario: Operator menarik Regulator Rod secara linear dari 50% ke 60%
    # selama 5 menit pertama, lalu diam.
    rod_scenario = np.zeros((n_steps, 3))
    rod_scenario[:, 0] = 50.0 # Safety Rod tetap
    rod_scenario[:, 1] = 50.0 # Shim Rod tetap
    
    # Regulator Rod (kolom indeks 2)
    reg_start = 50.0
    reg_end = 65.0
    ramp_steps = 150 # 5 menit pertama
    
    rod_scenario[:ramp_steps, 2] = np.linspace(reg_start, reg_end, ramp_steps)
    rod_scenario[ramp_steps:, 2] = reg_end

    # 4. Jalankan Forecasting Autoregresif
    logger.info("Memulai simulasi forecasting 10 menit (300 langkah)...")
    forecast_results = predict_multi_step(
        model=model,
        initial_sequence=initial_sequence,
        rod_scenario=rod_scenario,
        scaler=target_scaler,
        feature_scaler=feature_scaler,
        initial_last_power_kw=initial_power_kw
    )

    # 5. Visualisasi Hasil
    plt.figure(figsize=(12, 8))
    
    # Subplot 1: Daya Reaktor
    plt.subplot(2, 1, 1)
    plt.plot(time_arr / 60, forecast_results, color='red', linewidth=2, label='Prediksi Daya')
    plt.axhline(initial_power_kw, color='black', linestyle='--', alpha=0.5, label='Daya Awal')
    plt.title('Simulasi Forecasting Daya Reaktor (10 Menit)')
    plt.ylabel('Daya (kW)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Subplot 2: Posisi Batang Kendali (Skenario)
    plt.subplot(2, 1, 2)
    plt.plot(time_arr / 60, rod_scenario[:, 2], color='blue', label='Regulating Rod (Skenario)')
    plt.xlabel('Waktu (Menit)')
    plt.ylabel('Posisi (%)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    output_plot = RESULT_DIR / "forecast_10min_simulation.png"
    plt.savefig(output_plot, dpi=150)
    plt.close()
    
    logger.info(f"Simulasi selesai. Hasil plot disimpan di: {output_plot}")
    logger.info(f"Daya akhir setelah 10 menit: {forecast_results[-1]:.2f} kW")

if __name__ == "__main__":
    run_10min_forecast_simulation()
