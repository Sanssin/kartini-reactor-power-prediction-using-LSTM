"""
Modul: generate_simulation_figure.py
Deskripsi: Script mandiri untuk mengeksekusi skenario simulasi loop-tertutup (Closed-Loop Autoregressive)
           lengkap 5-fase dengan pergerakan batang kendali bergantian satu per satu (Sequential SOP)
           sesuai dinamika fisis Reaktor Kartini, lalu menghasilkan Figure 9 berstandar Elsevier Q1
           (300 DPI, English, clean non-bold titles).
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import os
import sys
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Setup Path & Logger
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name in ["src", "scripts"] else Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from preprocessing import get_rod_worth, SEQUENCE_LENGTH
from predict import (
    load_model, load_inference_scalers, apply_power_guard,
    prepare_input_sequence, apply_physics_overrides, get_expected_power
)

LOG_DIR = PROJECT_ROOT / "results" / "simulasi_logs"
PAPER_FIG_DIR = PROJECT_ROOT / "results" / "paper_figures"
TRAINING_FIG_DIR = PROJECT_ROOT / "results" / "training"

LOG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Styling Grafik Publikasi Bersih (Elsevier Standard)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "normal",   # Title tidak bold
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


def run_full_scenario_simulation() -> pd.DataFrame:
    """Menjalankan simulasi multi-fase lengkap dengan pergerakan batang bergantian (Sequential)."""
    logger.info("=== Menjalankan Skenario Simulasi Multi-Fase Lengkap (Sequential SOP) ===")

    model_path = PROJECT_ROOT / "models" / "neutron_empirical_rod_1000_best.keras"
    if not model_path.exists():
        model_path = list((PROJECT_ROOT / "models").glob("*.keras"))[0]
    
    model = load_model(model_path)
    scalers = load_inference_scalers()

    seed_path = PROJECT_ROOT / "data" / "processed" / "power_seed.npy"
    if seed_path.exists():
        raw_buffer = np.load(seed_path)  # (90, 7)
    else:
        raw_buffer = np.zeros((SEQUENCE_LENGTH, 7))
        raw_buffer[:, 6] = 100.0

    # Inisialisasi Riwayat (Kondisi Awal Daya Nominal 100 kW: Komp 86%, Peng 80%)
    power_history = [float(raw_buffer[-1, 6])]
    rod_komp_history = [86.0]
    rod_peng_history = [80.0]
    time_sec_history = [0]
    status_history = ["Nominal 100 kW"]

    # =========================================================================
    # Definisi Skenario Operasional Terstruktur (Total 155 Langkah / ~5.1 Menit):
    # =========================================================================
    # 1. Langkah 0 - 10   (t = 0-20s)   : Kondisi Nominal 100 kW Mantap (Komp 86%, Peng 80%)
    # 2. Langkah 10 - 18  (t = 20-36s)  : Overpower Excursion (Pengatur -> 98%, Kompensasi -> 95%) -> SCRAM 110 kW
    # 3. Langkah 18 - 45  (t = 36-90s)  : Periode Padam Subkritis (~1 Menit di Daya 0 kW)
    # 4. Langkah 45 - 65  (t = 90-130s) : Startup: Komp -> 62%, lalu Peng -> 50%
    # 5. Langkah 65 - 85  (t = 130-170s): Mid-Power Plateau ~50 kW Mantap (40 Detik)
    # 6. Langkah 85 - 105 (t = 170-210s): Ascending: Komp -> 86%, lalu Peng -> 80%
    # 7. Langkah 105 - 125(t = 210-250s): Steady-State Plateau 100 kW Mantap (40 Detik)
    # 8. Langkah 125 - 155(t = 250-310s): Controlled Shutdown (Peng -> 0%, lalu Komp -> 0%)
    
    n_steps = 155
    current_komp = 86.0
    current_peng = 80.0
    apply_physics_overrides.scram_triggered = False

    for step in range(1, n_steps):
        t_sec = step * 2
        scrammed = getattr(apply_physics_overrides, "scram_triggered", False)

        if step < 10:
            # Fase 1: Nominal 100 kW Stabil
            current_komp = 86.0
            current_peng = 80.0
            status = "Nominal Holding"
        elif step < 14:
            # Fase 2a: Naikkan Rod Pengatur DULU (80% -> 98%)
            current_peng = min(98.0, current_peng + 4.5)
            current_komp = 86.0
            status = "Regulating Rod Insertion"
        elif step < 18:
            # Fase 2b: Naikkan Rod Kompensasi BERIKUTNYA (86% -> 95%) -> Memicu Overpower > 110 kW
            current_komp = min(96.0, current_komp + 3.0)
            status = "Compensation Rod Insertion (Overpower)"
        elif step < 45:
            # Fase 3: Periode Padam Subkritis (Kedua batang jatuh ke 0% saat SCRAM)
            current_komp = 0.0
            current_peng = 0.0
            status = "Subcritical Shutdown"
        elif step < 55:
            # Fase 4a: Startup penarikan Rod Kompensasi DULU (0% -> 62%)
            apply_physics_overrides.scram_triggered = False
            current_komp = min(62.0, (step - 44) * 6.2)
            current_peng = 0.0
            status = "Compensation Rod Startup"
        elif step < 65:
            # Fase 4b: Penarikan Rod Pengatur BERIKUTNYA (0% -> 50%)
            current_komp = 62.0
            current_peng = min(50.0, (step - 54) * 5.0)
            status = "Regulating Rod Adjustment"
        elif step < 85:
            # Fase 4c: Tahan stabil di daya menengah ~50 kW selama 40 detik (20 steps)
            current_komp = 62.0
            current_peng = 50.0
            status = "Mid-Power Plateau (50 kW)"
        elif step < 95:
            # Fase 5a: Naikkan Rod Kompensasi DULU (62% -> 86%)
            current_komp = min(86.0, 62.0 + (step - 84) * 2.4)
            current_peng = 50.0
            status = "Compensation Rod Ascending"
        elif step < 105:
            # Fase 5b: Naikkan Rod Pengatur BERIKUTNYA (50% -> 80%)
            current_komp = 86.0
            current_peng = min(80.0, 50.0 + (step - 94) * 3.0)
            status = "Regulating Rod Ascending"
        elif step < 125:
            # Fase 5c: Tahan stabil di Steady-State Plateau 100 kW selama 40 detik (20 steps)
            current_komp = 86.0
            current_peng = 80.0
            status = "Steady-State Plateau (100 kW)"
        elif step < 138:
            # Fase 6a: Shutdown - Turunkan Rod Pengatur DULU (80% -> 0%)
            decay_p = (step - 124) / 13.0
            current_peng = max(0.0, 80.0 * (1.0 - decay_p))
            current_komp = 86.0
            status = "Regulating Rod Shutdown"
        else:
            # Fase 6b: Shutdown - Turunkan Rod Kompensasi BERIKUTNYA (86% -> 0%)
            decay_k = (step - 137) / 17.0
            current_komp = max(0.0, 86.0 * (1.0 - decay_k))
            current_peng = 0.0
            status = "Compensation Rod Shutdown"

        # Pastikan saat fase SCRAM (step 18-44) posisi batang langsung 0%
        if scrammed and step < 45:
            current_komp = 0.0
            current_peng = 0.0

        # Hitung reaktivitas S-curve & delta rod
        react_komp = float(get_rod_worth(current_komp, rod_id=2))
        react_peng = float(get_rod_worth(current_peng, rod_id=1))
        prev_komp = raw_buffer[-1, 0]
        prev_peng = raw_buffer[-1, 1]
        delta_komp = (react_komp - prev_komp)
        delta_peng = (react_peng - prev_peng)
        prev_power = power_history[-1]

        # Update baris ke buffer
        new_row = np.array([
            react_komp, react_peng, delta_komp, delta_peng,
            delta_komp * prev_power, delta_peng * prev_power, prev_power
        ])
        raw_buffer = np.vstack([raw_buffer[1:], new_row])

        # Inferensi LSTM & Physics Overrides
        input_scaled = prepare_input_sequence(raw_buffer, scalers)
        pred_scaled = model.predict(input_scaled, verbose=0).reshape(-1, 1)
        pred_delta_log = scalers["target"].inverse_transform(pred_scaled).item()

        log_prev = np.log1p(np.clip(prev_power, 0.0, None))
        next_power = np.expm1(log_prev + pred_delta_log)
        next_power = apply_power_guard(next_power)

        # Terapkan physics override (SCRAM 110 kW, startup, Doppler)
        next_power = apply_physics_overrides(
            prev_power, next_power, react_komp, react_peng,
            delta_komp, delta_peng, pred_delta_log
        )
        
        # Identifikasi SCRAM Trip
        if (prev_power >= 110.0 or getattr(apply_physics_overrides, "scram_triggered", False)) and step < 20:
            status = "SCRAM Trip"

        power_history.append(float(next_power))
        rod_komp_history.append(float(current_komp))
        rod_peng_history.append(float(current_peng))
        time_sec_history.append(t_sec)
        status_history.append(status)

    df_sim = pd.DataFrame({
        "Timestep": list(range(len(time_sec_history))),
        "Waktu (detik)": time_sec_history,
        "Time (min)": [t / 60.0 for t in time_sec_history],
        "Rod_Kompensasi (%)": rod_komp_history,
        "Rod_Pengatur (%)": rod_peng_history,
        "Daya (kW)": power_history,
        "Status": status_history
    })

    log_file = LOG_DIR / "histori_simulasi_reaktor.csv"
    df_sim.to_csv(log_file, index=False)
    logger.info("Log simulasi berhasil disimpan ke: %s", log_file)
    return df_sim


def plot_simulation_telemetry():
    """Menjalankan simulasi skenario dan membuat Figure 9 beresolusi 300 DPI."""
    df = run_full_scenario_simulation()

    logger.info("Membuat grafik Figure 9 publikasi (300 DPI, English)...")
    
    time_min = df["Time (min)"]
    power_kw = df["Daya (kW)"]
    rod_komp = df["Rod_Kompensasi (%)"]
    rod_peng = df["Rod_Pengatur (%)"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.5), sharex=True, 
                                   gridspec_kw={'height_ratios': [1.3, 1.0], 'hspace': 0.14})

    # =========================================================================
    # Panel 1: Reactor Thermal Power Dynamics
    # =========================================================================
    ax1.plot(time_min, power_kw, color="#b22222", linewidth=2.0, label="Predicted Power (Closed-Loop)", zorder=3)
    ax1.axhline(100.0, color="#d95f02", linestyle="--", linewidth=1.2, alpha=0.85, label="Nominal Limit (100 kW)")
    ax1.axhline(110.0, color="#7f0000", linestyle=":", linewidth=1.2, alpha=0.85, label="SCRAM Trip Threshold (110 kW)")

    # Anotasi SCRAM Overpower Trip
    scram_match = df[df["Status"] == "SCRAM Trip"].index
    if len(scram_match) > 0:
        scram_idx = scram_match[0]
        scram_t = time_min.iloc[scram_idx]
        scram_p = power_kw.iloc[scram_idx - 1] if scram_idx > 0 else 110.0
        ax1.axvline(scram_t, color="black", linestyle=":", linewidth=1.2, alpha=0.6)
        ax1.annotate("Emergency SCRAM Trip\n(Power $\geq 110$ kW)", xy=(scram_t, scram_p), xytext=(scram_t + 0.18, 88),
                     arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                     fontsize=9.0, bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor="#aaaaaa", alpha=0.9))

    # Anotasi Fase Operasi Utama (Bebas Tumpang-Tindih & Terposisi Sempurna)
    ax1.text(0.00, 107, "Initial 100 kW", fontsize=8.5, color="#444444", style="italic", ha="left")
    ax1.text(0.90, 8, "Subcritical Decay", fontsize=8.5, color="#444444", style="italic")
    ax1.text(2.35, 56, "Mid-Power (~50 kW)", fontsize=8.5, color="#444444", style="italic")
    ax1.text(3.65, 104, "Steady-State Plateau (100 kW)", fontsize=8.5, color="#444444", style="italic")
    ax1.text(4.75, 20, "Controlled\nShutdown", fontsize=8.5, color="#444444", style="italic", ha="center")

    ax1.set_ylabel("Reactor Power (kW)")
    ax1.set_ylim(-5, 150)  # Rentang hingga 150 kW agar legend bebas tanpa menutupi grafik
    ax1.set_title("(a) Core Thermal Power Trajectory", pad=8)
    ax1.legend(loc="upper right", framealpha=0.9, frameon=True, edgecolor="#cccccc")

    # =========================================================================
    # Panel 2: Control Rod Positions
    # =========================================================================
    ax2.plot(time_min, rod_komp, color="#1f77b4", linewidth=1.8, label="Compensation Rod")
    ax2.plot(time_min, rod_peng, color="#2ca02c", linewidth=1.8, linestyle="-.", label="Regulating Rod")
    
    ax2.set_xlabel("Simulation Time (minutes)")
    ax2.set_ylabel("Rod Position (%)")
    ax2.set_ylim(-5, 130)  # Rentang hingga 130% agar legend bebas tanpa menutupi grafik
    ax2.set_title("(b) Dynamic Control Rod Maneuvering", pad=8)
    ax2.legend(loc="upper right", framealpha=0.9, frameon=True, edgecolor="#cccccc")

    # Export high resolution
    out_fig = PAPER_FIG_DIR / "fig_simulation_telemetry.png"
    plt.savefig(out_fig, dpi=DPI_EXPORT, bbox_inches="tight")
    plt.savefig(TRAINING_FIG_DIR / "analisis_histori_simulasi.png", dpi=DPI_EXPORT, bbox_inches="tight")
    plt.close()

    logger.info("Figure 9 berhasil dibuat dan disimpan: %s", out_fig)
    print("\n=============================================================")
    print(" FIGURE 9 TELEMETRI SIMULASI BERHASIL DIBUAT (300 DPI, ENGLISH)")
    print("=============================================================")
    print(f"File: {out_fig}")
    print("=============================================================\n")


if __name__ == "__main__":
    plot_simulation_telemetry()
