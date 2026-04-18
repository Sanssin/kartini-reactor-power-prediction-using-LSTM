import glob
from pathlib import Path

import pandas as pd


def find_project_root() -> Path:
    """Find the repository root from the script location."""

    script_path = Path(__file__).resolve()
    for current_path in [script_path.parent, *script_path.parents]:
        if (current_path / "data").exists() and (current_path / "README.md").exists():
            return current_path

    return script_path.parent.parent


PROJECT_ROOT = find_project_root()

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "data_operasi_reaktor_kartini" / "csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merged_kartini.csv"

COL_NAMES = [
    "timestamp",
    "power_np1000_kw",
    "power_nlw2_kw",
    "safety_rod_pct",
    "compensation_rod_pct",
    "regulator_rod_pct",
    "tank_temp_c",
    "tank_level_cm",
    "reactor_ph",
    "fuel_temp_c",
    "primary_inlet_tube_temp_c",
    "primary_inlet_plat_temp_c",
    "primary_outlet_temp_c",
    "primary_flowrate_lpm",
    "secondary_inlet_tube_temp_c",
    "secondary_outlet_tube_temp_c",
    "secondary_tube_flowrate_lpm",
    "secondary_inlet_plat_temp_c",
    "secondary_outlet_plat_temp_c",
    "secondary_plat_flowrate_lpm",
    "radiation_deck_usvh",
    "radiation_subcritic_usvh",
    "radiation_demin_usvh",
    "radiation_thermal_col_usvh",
    "radiation_bulkshield_usvh",
    "radiation_mcr_usvh",
]

# Kolom yang benar-benar digunakan untuk LSTM
FEATURE_COLS = [
    "safety_rod_pct",
    "compensation_rod_pct",
    "regulator_rod_pct",
]
TARGET_COL = "power_np1000_kw"

all_files = sorted(glob.glob(str(DATA_DIR / "*.csv")))
print(f"Project root: {PROJECT_ROOT}")
print(f"Mencari dataset di: {DATA_DIR}")
print(f"Ditemukan {len(all_files)} file")

if not all_files:
    raise FileNotFoundError(
        f"Tidak ada file CSV di {DATA_DIR}. Pastikan dataset sudah ada di folder itu."
    )

dfs = []
for i, f in enumerate(all_files):
    df = pd.read_csv(
        f,
        header=0,
        names=COL_NAMES,
        skiprows=1,
        encoding="latin-1",
    )

    # Parse timestamp
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        dayfirst=True,
        format="%d/%m/%Y %H:%M:%S.%f",
        errors="coerce",   # baris rusak → NaT, tidak crash
    )

    # Tandai session_id berdasarkan nama file (tanggal operasi)
    df["session_id"] = Path(f).stem  # nama file tanpa ekstensi

    # Urutkan dalam sesi (antisipasi jika ada baris tidak urut)
    df = df.sort_values("timestamp").reset_index(drop=True)

    dfs.append(df)

    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(all_files)} file diproses...")

# Gabungkan semua sesi
merged = pd.concat(dfs, ignore_index=True)

# Kolom final: hanya yang dibutuhkan + metadata sesi
final_cols = ["session_id", "timestamp"] + FEATURE_COLS + [TARGET_COL]
merged_final = merged[final_cols].copy()

# Buang baris yang timestampnya gagal di-parse
n_bad = merged_final["timestamp"].isna().sum()
if n_bad > 0:
    print(f"\nPeringatan: {n_bad} baris dibuang karena timestamp tidak valid")
    merged_final = merged_final.dropna(subset=["timestamp"])

# Laporan
print(f"\n{'='*50}")
print(f"Total baris       : {len(merged_final):,}")
print(f"Total sesi        : {merged_final['session_id'].nunique()}")
print(f"Rentang waktu     : {merged_final['timestamp'].min()}")
print(f"                  → {merged_final['timestamp'].max()}")
print(f"\nStatistik {TARGET_COL}:")
print(merged_final[TARGET_COL].describe().round(3))
print(f"\nCek nilai di luar range fisika (>100 atau <0):")
anomali = merged_final[
    (merged_final[TARGET_COL] > 100) | (merged_final[TARGET_COL] < 0)
]
print(f"  Ditemukan {len(anomali)} baris anomali")

merged_final.to_csv(OUTPUT_FILE, index=False)
print(f"\nFile tersimpan: {OUTPUT_FILE}")