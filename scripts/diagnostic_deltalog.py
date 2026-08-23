"""
Script diagnostik distribusi Δlog(P) pada data training final (setelah split).
"""

import numpy as np
import joblib
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name in ["scripts", "src", "notebooks"] else Path(__file__).resolve().parent
    splits_dir = base_dir / "data" / "splits"
    processed_dir = base_dir / "data" / "processed"
    
    y_train_path = splits_dir / "y_train.npy"
    scaler_path = processed_dir / "target_scaler.pkl"
    
    if not y_train_path.exists() or not scaler_path.exists():
        print(f"Error: Tidak menemukan file {y_train_path} atau {scaler_path}")
        return
        
    # Memuat scaled y_train dan target scaler
    # Catatan: y_train.npy BUKAN berisi lintas batas sesi karena saat pembuatannya di
    # create_sequences_for_session, Δlog(P) dihitung secara spesifik di dalam tiap sesi.
    print("Memuat dataset training final (setelah steady-state downsampling & GroupShuffleSplit)...")
    y_train_scaled = np.load(y_train_path)
    target_scaler = joblib.load(scaler_path)
    
    # Kembalikan ke nilai aslinya (Delta log(P) mentah)
    print("Menghitung/mengembalikan nilai asli Delta log(P)...")
    delta_log_p = target_scaler.inverse_transform(y_train_scaled.reshape(-1, 1)).flatten()
    
    # Hitung metrik statistik
    n_samples = len(delta_log_p)
    min_val = np.min(delta_log_p)
    max_val = np.max(delta_log_p)
    mean_val = np.mean(delta_log_p)
    std_val = np.std(delta_log_p)
    
    percentiles = [1, 5, 25, 50, 75, 95, 99]
    perc_values = np.percentile(delta_log_p, percentiles)
    
    # Hitung persentase dalam rentang
    ranges = [
        (-0.05, 0.05),
        (-0.1, 0.1),
        (-0.5, 0.5),
        (-1.0, 1.0)
    ]
    
    print(f"\n=== Statistik Distribusi Delta log(P) pada Data Training ===")
    print(f"Jumlah sampel : {n_samples:,}")
    print(f"Min           : {min_val:.6f}")
    print(f"Max           : {max_val:.6f}")
    print(f"Mean          : {mean_val:.6f}")
    print(f"Std Dev       : {std_val:.6f}")
    
    print(f"\n--- Persentil ---")
    for p, v in zip(percentiles, perc_values):
        print(f"P{p:02d}           : {v:.6f}")
        
    print(f"\n--- Persentase dalam rentang ---")
    for r_min, r_max in ranges:
        count = np.sum((delta_log_p >= r_min) & (delta_log_p <= r_max))
        pct = (count / n_samples) * 100
        print(f"[{r_min:>5}, {r_max:>5}] : {pct:6.2f}% ({count:,} sampel)")
        
if __name__ == "__main__":
    main()