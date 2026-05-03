"""
merge_dataset.py
================
Menggabungkan seluruh file CSV data operasi reaktor Kartini menjadi
satu file dataset yang siap digunakan untuk training model LSTM.

Kriteria filter operasional:
    Baris dianggap data operasi jika safety_rod_pct >= 99.
    Kondisi ini mencerminkan prosedur operasi baku reaktor Kartini:
    safety rod fully withdrawn berarti reaktor berada dalam kondisi
    operasi terkontrol oleh operator. Baris di luar kondisi ini
    (pre-startup dan pasca-shutdown) dibuang.

Kolom session_id dipertahankan di output untuk digunakan saat
membentuk window sequence LSTM — window tidak boleh melintasi
batas antar sesi yang berbeda.
"""

import glob
import os
from pathlib import Path

import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

def find_project_root() -> Path:
    """Temukan root repository dari lokasi script ini."""
    script_path = Path(__file__).resolve()
    for current_path in [script_path.parent, *script_path.parents]:
        if (current_path / "data").exists() and (current_path / "README.md").exists():
            return current_path
    return script_path.parent.parent


IS_COLAB = "COLAB_GPU" in os.environ
BASE_DIR = Path("/content/drive/MyDrive/lstm") if IS_COLAB else find_project_root()
DATA_DIR = BASE_DIR / "data"
RAW_CSV_DIR = DATA_DIR / "raw" / "data_operasi_reaktor_kartini" / "csv"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
OUTPUT_FILE = DATA_DIR / "processed" / "merged_kartini.csv"


# ============================================================
# DEFINISI KOLOM
# ============================================================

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

# Kolom fitur input model LSTM
FEATURE_COLS = [
    "safety_rod_pct",
    "compensation_rod_pct",
    "regulator_rod_pct",
]

# Kolom target prediksi
TARGET_COL = "power_np1000_kw"

# Kolom yang disimpan ke output
OUTPUT_COLS = ["session_id", "timestamp"] + FEATURE_COLS + [TARGET_COL]


# ============================================================
# PARAMETER FILTER OPERASIONAL
# ============================================================

# Threshold safety rod (%) — baris dengan nilai di bawah ini dianggap
# bukan kondisi operasi (safety rod belum fully withdrawn atau sudah
# dijatuhkan kembali saat shutdown/SCRAM).
# Nilai 99 memberi toleransi kecil terhadap noise pembacaan sensor.
SAFETY_ROD_THRESHOLD = 99.0

# Durasi minimum sesi operasional (menit) dihitung dari baris yang
# sudah lolos filter safety rod. Sesi di bawah ini dibuang karena
# terlalu singkat untuk membentuk window sequence yang bermakna.
MIN_SESSION_DURATION_MINUTES = 1.0

# ============================================================
# SETUP DIREKTORI
# ============================================================

for directory in [OUTPUT_FILE.parent, MODEL_DIR, RESULT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# BACA DAN GABUNGKAN SEMUA FILE CSV
# ============================================================

all_files = sorted(glob.glob(str(RAW_CSV_DIR / "*.csv")))

print(f"IS_COLAB    : {IS_COLAB}")
print(f"Base dir    : {BASE_DIR}")
print(f"Raw CSV dir : {RAW_CSV_DIR}")
print(f"Ditemukan   : {len(all_files)} file CSV")
print(f"Filter      : safety_rod_pct >= {SAFETY_ROD_THRESHOLD}")
print()

if not all_files:
    raise FileNotFoundError(
        f"Tidak ada file CSV di {RAW_CSV_DIR}. "
        f"Pastikan dataset sudah ada di folder tersebut."
    )

dfs = []
n_total_rows = 0
n_filtered_rows = 0

for i, file_path in enumerate(all_files):
    session_name = Path(file_path).stem

    df = pd.read_csv(
        file_path,
        header=0,
        names=COL_NAMES,
        skiprows=1,
        encoding="latin-1",
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        dayfirst=True,
        format="%d/%m/%Y %H:%M:%S.%f",
        errors="coerce",
    )

    df = df.sort_values("timestamp").reset_index(drop=True)
    df["session_id"] = session_name

    n_total_rows += len(df)

    # === FILTER OPERASIONAL: safety rod >= threshold ===
    df_op = df[df["safety_rod_pct"] >= SAFETY_ROD_THRESHOLD][OUTPUT_COLS].copy()

    n_filtered_rows += len(df_op)

    # Filter durasi minimum
    if len(df_op) >= 2:
        duration = (df_op["timestamp"].max() - df_op["timestamp"].min()).total_seconds() / 60
        if duration < MIN_SESSION_DURATION_MINUTES:
            df_op = df_op.iloc[0:0]  # kosongkan, sesi terlalu singkat

    if len(df_op) > 0:
        dfs.append(df_op)

    if (i + 1) % 50 == 0:
        print(f"  {i + 1}/{len(all_files)} file diproses...")


# ============================================================
# GABUNGKAN DAN BERSIHKAN
# ============================================================

if not dfs:
    raise ValueError(
        "Tidak ada baris yang lolos filter setelah memproses semua file. "
        f"Periksa apakah kolom '{FEATURE_COLS[0]}' sudah benar "
        f"dan threshold {SAFETY_ROD_THRESHOLD} sesuai dengan data."
    )

merged = pd.concat(dfs, ignore_index=True)

# Buang baris dengan timestamp tidak valid
n_bad_ts = merged["timestamp"].isna().sum()
if n_bad_ts > 0:
    print(f"Peringatan: {n_bad_ts} baris dibuang karena timestamp tidak valid.")
    merged = merged.dropna(subset=["timestamp"])

merged = merged.sort_values(["session_id", "timestamp"]).reset_index(drop=True)


# ============================================================
# RINGKASAN OUTPUT
# ============================================================

n_sessions = merged["session_id"].nunique()
n_rows_discarded = n_total_rows - n_filtered_rows

print(f"\n{'=' * 55}")
print(f"Total baris mentah      : {n_total_rows:,}")
print(f"Baris dibuang (filter)  : {n_rows_discarded:,}  "
      f"({n_rows_discarded / n_total_rows * 100:.1f}%)")
print(f"Baris lolos filter      : {len(merged):,}  "
      f"({len(merged) / n_total_rows * 100:.1f}%)")
print(f"{'=' * 55}")
print(f"Sesi operasional        : {n_sessions}")
print(f"Rentang waktu           : {merged['timestamp'].min()}")
print(f"                       -> {merged['timestamp'].max()}")

print(f"\nStatistik {TARGET_COL}:")
print(merged[TARGET_COL].describe().round(3))

print(f"\nStatistik posisi batang kendali:")
print(merged[FEATURE_COLS].describe().round(2))

print(f"\nCek anomali daya ({TARGET_COL} > 125 kW):")
anomali = merged[merged[TARGET_COL] > 125]
print(f"  Ditemukan {len(anomali)} baris (perlu diperiksa manual jika > 0)")

merged.to_csv(OUTPUT_FILE, index=False)
print(f"\n✓ Dataset tersimpan: {OUTPUT_FILE}")