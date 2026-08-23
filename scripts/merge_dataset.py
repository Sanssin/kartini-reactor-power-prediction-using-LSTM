"""
merge_dataset.py
================
Menggabungkan seluruh file CSV data operasi reaktor Kartini menjadi
satu file dataset yang siap digunakan untuk training model LSTM.

Dua lapis filter operasional diterapkan secara berurutan:

    Filter 1 — Baris (row-level):
        Baris dianggap data operasi jika safety_rod_pct >= 99.
        Kondisi ini mencerminkan prosedur operasi baku reaktor Kartini:
        safety rod fully withdrawn berarti reaktor berada dalam kondisi
        operasi terkontrol oleh operator. Baris di luar kondisi ini
        (pre-startup dan pasca-shutdown/SCRAM) dibuang.
        Catatan: baris dengan daya = 0 namun safety rod >= 99 TETAP
        dipertahankan — ini adalah fase startup yang valid dan diperlukan
        sebagai konteks temporal sebelum daya mulai naik.

    Filter 2 — Sesi (session-level):
        Sesi dibuang jika daya maksimum sepanjang sesi = 0 kW.
        Sesi semacam ini (irradiasi, kalibrasi, uji fungsi tanpa daya)
        tidak relevan untuk melatih model prediksi daya operasional
        karena tidak ada dinamika rod-ke-daya yang bisa dipelajari.
        Filter ini dijalankan SETELAH gabungan, bukan per file, agar
        sesi multi-file tidak salah dibuang karena salah satu segmennya
        kosong.

Kolom session_id dipertahankan di output untuk digunakan saat
membentuk window sequence LSTM — window tidak boleh melintasi
batas antar sesi yang berbeda.

Kolom fitur (safety_rod_pct, compensation_rod_pct, regulator_rod_pct)
dipertahankan seluruhnya. Safety rod dimasukkan karena posisinya
secara fisika mempengaruhi daya output — nilai di bawah 100%
(meskipun masih >= 99 dan lolos filter) memberikan informasi
konteks penting bagi model.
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

# Kolom fitur input model LSTM.
# safety_rod_pct dipertahankan: posisinya secara fisika mempengaruhi
# reaktivitas dan daya output, termasuk saat nilainya antara 99–100%.
FEATURE_COLS = [
    "safety_rod_pct",
    "compensation_rod_pct",
    "regulator_rod_pct",
]

# Kolom target prediksi
TARGET_COL = "power_np1000_kw"

# Kolom yang disimpan ke output
OUTPUT_COLS = ["session_id", "timestamp"] + FEATURE_COLS + ["fuel_temp_c", TARGET_COL]


# ============================================================
# PARAMETER FILTER OPERASIONAL
# ============================================================

# Filter 1 — Threshold safety rod (%) untuk filter baris.
# Baris dengan nilai di bawah ini dianggap bukan kondisi operasi
# (safety rod belum fully withdrawn atau sudah dijatuhkan saat
# shutdown/SCRAM). Nilai 99 memberi toleransi kecil terhadap
# noise pembacaan sensor.
SAFETY_ROD_THRESHOLD = 99.0

# Durasi minimum sesi operasional (menit) dihitung dari baris yang
# sudah lolos filter safety rod. Sesi di bawah ini dibuang karena
# terlalu singkat untuk membentuk window sequence yang bermakna.
MIN_SESSION_DURATION_MINUTES = 1.0

# Filter 2 — Threshold daya maksimum untuk filter sesi (kW).
# Sesi di mana daya tidak pernah melebihi nilai ini dianggap bukan
# sesi operasi reaktor aktual (irradiasi, kalibrasi, uji fungsi).
# Nilai 0 berarti hanya buang sesi yang benar-benar selalu nol.
# Naikkan ke nilai kecil (misal 0.5) jika ada noise sensor yang
# menyebabkan pembacaan non-zero palsu.
MIN_SESSION_PEAK_POWER_KW = 0.0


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
print(f"Filter 1    : safety_rod_pct >= {SAFETY_ROD_THRESHOLD}  (filter baris)")
print(f"Filter 2    : daya_max per sesi > {MIN_SESSION_PEAK_POWER_KW} kW  (filter sesi)")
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

    # === FILTER 1 (BARIS): safety rod >= threshold atau daya > 0.5 kW ===
    # Baris zero-power TETAP masuk jika safety rod sudah >= threshold (startup).
    # Baris safety_rod < threshold (SCRAM) TETAP masuk jika daya masih > 0.5 kW
    # agar model LSTM bisa mempelajari kurva peluruhan eksponensial saat scram.
    kondisi_operasi = df["safety_rod_pct"] >= SAFETY_ROD_THRESHOLD
    kondisi_scram_decay = df[TARGET_COL] > 0.5
    df_op = df[kondisi_operasi | kondisi_scram_decay][OUTPUT_COLS].copy()

    n_filtered_rows += len(df_op)

    # Filter durasi minimum
    if len(df_op) >= 2:
        duration = (
            df_op["timestamp"].max() - df_op["timestamp"].min()
        ).total_seconds() / 60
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
# FILTER 2 (SESI): Buang sesi tanpa daya aktual
# ============================================================
# Sesi di mana reaktor tidak pernah menghasilkan daya (misal sesi
# irradiasi, kalibrasi, atau uji fungsi tanpa daya) tidak relevan
# untuk melatih model prediksi daya operasional.
# Filter ini dijalankan di sini (bukan per file) agar akurat:
# beberapa sesi mungkin tersebar di lebih dari satu file CSV.

session_peak = merged.groupby("session_id")[TARGET_COL].max()
sesi_zero_power = session_peak[session_peak <= MIN_SESSION_PEAK_POWER_KW].index.tolist()

n_sesi_sebelum = merged["session_id"].nunique()
n_baris_sebelum = len(merged)

if sesi_zero_power:
    print(f"\n{'─' * 55}")
    print(f"Filter 2: {len(sesi_zero_power)} sesi dibuang (daya selalu = 0 kW):")
    for s in sorted(sesi_zero_power):
        n_rows = (merged["session_id"] == s).sum()
        print(f"  ✗ {s}  ({n_rows:,} baris)")
    merged = merged[~merged["session_id"].isin(sesi_zero_power)].copy()
    merged = merged.reset_index(drop=True)
    print(f"{'─' * 55}")
else:
    print(f"\n✓ Filter 2: tidak ada sesi dengan daya selalu nol.")

n_sesi_sesudah = merged["session_id"].nunique()
n_baris_dibuang_f2 = n_baris_sebelum - len(merged)


# ============================================================
# RINGKASAN OUTPUT
# ============================================================

n_rows_discarded_f1 = n_total_rows - n_filtered_rows

print(f"\n{'=' * 55}")
print(f"  RINGKASAN FILTER")
print(f"{'=' * 55}")
print(f"Total baris mentah            : {n_total_rows:,}")
print(f"")
print(f"[Filter 1 — baris]")
print(f"  Dibuang (safety_rod < {SAFETY_ROD_THRESHOLD}%) : {n_rows_discarded_f1:,}"
      f"  ({n_rows_discarded_f1 / n_total_rows * 100:.1f}%)")
print(f"  Lolos filter 1              : {n_filtered_rows:,}"
      f"  ({n_filtered_rows / n_total_rows * 100:.1f}%)")
print(f"")
print(f"[Filter 2 — sesi zero-power]")
print(f"  Sesi dibuang                : {len(sesi_zero_power)}"
      f"  (dari {n_sesi_sebelum} sesi)")
print(f"  Baris ikut terbuang         : {n_baris_dibuang_f2:,}")
print(f"")
print(f"{'─' * 55}")
print(f"Baris final                   : {len(merged):,}"
      f"  ({len(merged) / n_total_rows * 100:.1f}% dari mentah)")
print(f"Sesi operasional valid        : {n_sesi_sesudah}")
print(f"Rentang waktu                 : {merged['timestamp'].min()}")
print(f"                             -> {merged['timestamp'].max()}")
print(f"{'=' * 55}")

print(f"\nStatistik {TARGET_COL}:")
print(merged[TARGET_COL].describe().round(3))

print(f"\nStatistik posisi batang kendali:")
print(merged[FEATURE_COLS].describe().round(2))

print(f"\nStatistik suhu bahan bakar:")
print(merged["fuel_temp_c"].describe().round(2))

print(f"\nCek anomali daya ({TARGET_COL} > 125 kW):")
anomali = merged[merged[TARGET_COL] > 125]
print(f"  Ditemukan {len(anomali)} baris (perlu diperiksa manual jika > 0)")

# Distribusi daya maksimum per sesi — berguna untuk EDA Notebook
# mengidentifikasi sesi daya rendah yang mungkin perlu penanganan khusus
print(f"\nDistribusi daya maksimum per sesi ({n_sesi_sesudah} sesi):")
peak_stats = merged.groupby("session_id")[TARGET_COL].max()
bins = [0, 5, 20, 50, 80, 100, float("inf")]
labels = ["0–5 kW", "5–20 kW", "20–50 kW", "50–80 kW", "80–100 kW", ">100 kW"]
for label, count in zip(
    labels,
    pd.cut(peak_stats, bins=bins, labels=labels).value_counts().sort_index(),
):
    print(f"  {label:<12} : {count} sesi")

merged.to_csv(OUTPUT_FILE, index=False)
print(f"\n✓ Dataset tersimpan: {OUTPUT_FILE}")