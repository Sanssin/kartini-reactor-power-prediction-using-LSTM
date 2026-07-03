import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import glob
import os

# Setup Path
LOG_DIR = "results/simulasi_logs"
OUTPUT_PATH = "results/analisis_histori_simulasi.png"

def get_latest_csv():
    list_of_files = glob.glob(f"{LOG_DIR}/*.csv")
    if not list_of_files:
        return None
    latest_file = max(list_of_files, key=os.path.getctime)
    return latest_file

def main():
    CSV_PATH = get_latest_csv()
    if not CSV_PATH:
        print(f"Error: Tidak ada file CSV ditemukan di {LOG_DIR}.")
        return
    print(f"Menggunakan file log terbaru: {CSV_PATH}")

    # Load Data
    df = pd.read_csv(CSV_PATH)
    
    # Check if there's enough data
    if len(df) < 2:
        print("Data terlalu sedikit untuk diplot.")
        return

    # Plot
    sns.set_theme(style="darkgrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Plot 1: Daya Reaktor
    ax1.plot(df["Waktu (detik)"], df["Daya (kW)"], color='firebrick', linewidth=2, label="Prediksi Daya")
    ax1.axhline(100, color='red', linestyle='--', alpha=0.5, label="Batas Maks (100 kW)")
    ax1.set_title("Dinamika Daya Reaktor", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Daya (kW)", fontsize=12)
    ax1.legend()

    # Plot 2: Posisi Batang Kendali
    ax2.plot(df["Waktu (detik)"], df["Rod_Kompensasi (%)"], color='steelblue', linewidth=2, label="Rod Kompensasi")
    ax2.plot(df["Waktu (detik)"], df["Rod_Pengatur (%)"], color='darkorange', linewidth=2, label="Rod Pengatur")
    ax2.set_title("Posisi Batang Kendali", fontsize=14, fontweight='bold')
    ax2.set_xlabel("Waktu (detik)", fontsize=12)
    ax2.set_ylabel("Posisi (%)", fontsize=12)
    ax2.set_ylim(-5, 105)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150)
    print(f"Grafik berhasil disimpan di: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
