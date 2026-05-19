"""
Script: forecast_example.py
Deskripsi: Contoh simulasi "What-If" untuk memprediksi daya reaktor 15 menit ke depan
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

def run_15min_forecast_simulation():
    ensure_directories()
    
    # 1. Load Artefak
    model_path = MODEL_DIR / "neutron_best.keras"
    if not model_path.exists():
        logger.error(f"Model tidak ditemukan di {model_path}. Harap jalankan training terlebih dahulu.")
        return

    model = load_model(model_path)
    scalers = load_inference_scalers()

    # 2. Siapkan Kondisi Awal (T=0)
    # Misal: Reaktor stabil di 50 kW, posisi rod di 50%
    # Fitur: [comp_rod, reg_rod, delta_comp, delta_reg, temp, power]
    initial_power_kw = 50.0
    initial_temp_c = 35.0
    
    # Buat sequence awal (150 timestep terakhir sebelum simulasi)
    # Asumsi: stabil, jadi delta = 0
    initial_sequence = np.zeros((SEQUENCE_LENGTH, 6))
    initial_sequence[:, 0] = 50.0  # comp_rod
    initial_sequence[:, 1] = 50.0  # reg_rod
    initial_sequence[:, 2] = 0.0   # delta_comp
    initial_sequence[:, 3] = 0.0   # delta_reg
    initial_sequence[:, 4] = initial_temp_c
    initial_sequence[:, 5] = initial_power_kw

    # 3. Buat Skenario (15 Menit = 450 langkah @ 2s)
    n_steps = 450 
    time_arr = np.arange(n_steps) * 2  # dalam detik
    
    # Skenario pergerakan rod dan suhu bahan bakar
    # Kolom: [comp_rod, reg_rod, delta_comp, delta_reg, temp]
    scenario_data = np.zeros((n_steps, 5))
    scenario_data[:, 0] = 50.0  # comp_rod tetap
    scenario_data[:, 4] = initial_temp_c # temp awal
    
    # Regulator Rod (kolom indeks 1) ditarik perlahan
    reg_start = 50.0
    reg_end = 65.0
    ramp_steps = 150 # 5 menit pertama
    
    scenario_data[:ramp_steps, 1] = np.linspace(reg_start, reg_end, ramp_steps)
    scenario_data[ramp_steps:, 1] = reg_end
    
    # Hitung delta_reg untuk skenario
    scenario_data[1:, 3] = np.diff(scenario_data[:, 1])

    # 4. Jalankan Forecasting Autoregresif
    logger.info("Memulai simulasi forecasting 15 menit (450 langkah)...")
    forecast_results = predict_multi_step(
        model=model,
        initial_sequence=initial_sequence,
        scenario_data=scenario_data,
        scalers=scalers
    )

    # 5. Visualisasi Hasil
    plt.figure(figsize=(12, 8))
    
    # Subplot 1: Daya Reaktor
    plt.subplot(2, 1, 1)
    plt.plot(time_arr / 60, forecast_results, color='red', linewidth=2, label='Prediksi Daya')
    plt.axhline(initial_power_kw, color='black', linestyle='--', alpha=0.5, label='Daya Awal')
    plt.title('Simulasi Forecasting Daya Reaktor (15 Menit)')
    plt.ylabel('Daya (kW)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Subplot 2: Posisi Batang Kendali (Skenario)
    plt.subplot(2, 1, 2)
    plt.plot(time_arr / 60, scenario_data[:, 1], color='blue', label='Regulating Rod (Skenario)')
    plt.xlabel('Waktu (Menit)')
    plt.ylabel('Posisi (%)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    output_plot = RESULT_DIR / "forecast_15min_simulation.png"
    plt.savefig(output_plot, dpi=150)
    plt.close()
    
    logger.info(f"Simulasi selesai. Hasil plot disimpan di: {output_plot}")
    logger.info(f"Daya akhir setelah 15 menit: {forecast_results[-1]:.2f} kW")

if __name__ == "__main__":
    run_15min_forecast_simulation()
