"""
Script: eda_rod_power_mapping.py
Deskripsi: Menambahkan Bagian D ke notebook 01_explorasi_data.ipynb berisi
           analisis mapping rod position → daya pada data AKTUAL.

           Ini digunakan untuk cross-check dengan hasil diagnostic_rod_power.py:
           - Jika model belajar dengan benar, heatmap model ≈ heatmap data aktual
           - Jika tidak cocok, model perlu diretrain

           Analisis yang ditambahkan:
           D1 - Heatmap 2D: rod_comp × rod_reg → daya rata-rata di data aktual
           D2 - Kondisi steady-state: rod position saat daya STABIL (perubahan kecil)
           D3 - Distribusi rod positions per power region
           D4 - Ringkasan: rod positions target untuk setiap level daya

Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

from pathlib import Path
import nbformat as nbf

notebook_path = "notebooks/01_explorasi_data.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = nbf.read(f, as_version=4)

# Header Bagian D
nb.cells.append(nbf.v4.new_markdown_cell(
    "---\n"
    "## BAGIAN D — Mapping Rod Position → Daya (Data Aktual)\n\n"
    "Cross-check dengan hasil `diagnostic_rod_power.py`:\n"
    "- Heatmap **data aktual** menunjukkan apa yang **seharusnya** dipelajari model\n"
    "- Heatmap **model** menunjukkan apa yang **telah** dipelajari model\n"
    "- Jika keduanya cocok → model OK. Jika tidak cocok → perlu retrain."
))

# SEL D0 — Setup (reuse dari C0 jika sudah ada)
code_d0 = """\
# Jika belum menjalankan SEL C0, jalankan setup ini dulu
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

DATA_PATH    = "../data/processed/merged_kartini.csv"
RESULTS_DIR  = Path("../results")
TARGET_COL   = "power_np1000_kw"
SESSION_COL  = "session_id"
TIME_COL     = "timestamp"
FEATURE_COLS = ["compensation_rod_pct", "regulator_rod_pct"]
RESAMPLE_FREQ = "2s"

def resample_session(group):
    g = group.set_index(TIME_COL)
    cols = FEATURE_COLS + ["fuel_temp_c", TARGET_COL]
    cols = [c for c in cols if c in g.columns]
    r = g[cols].resample(RESAMPLE_FREQ).mean().interpolate("linear")
    r[SESSION_COL] = group[SESSION_COL].iloc[0]
    return r.reset_index()

try:
    _ = df  # jika df sudah ada dari SEL C0
    print("DataFrame df sudah tersedia dari SEL C0.")
except NameError:
    print("Memuat data (SEL C0 belum dijalankan)...")
    df_raw = pd.read_csv(DATA_PATH, parse_dates=[TIME_COL])
    df_raw = df_raw.sort_values([SESSION_COL, TIME_COL]).reset_index(drop=True)
    df = df_raw.groupby(SESSION_COL, group_keys=False).apply(resample_session).reset_index(drop=True)
    print(f"Data siap: {len(df):,} baris")
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL D0 — Setup Data"))
nb.cells.append(nbf.v4.new_code_cell(code_d0))

# SEL D1 — Heatmap 2D data aktual
code_d1 = """\
# D1. HEATMAP ROD POSITION → DAYA RATA-RATA (DATA AKTUAL)
# Bins untuk rod positions: 10 bin masing-masing
comp_bins = np.linspace(0, 100, 11)   # 0-10%, 10-20%, ..., 90-100%
reg_bins  = np.linspace(0, 100, 11)

comp_labels = [f"{int(comp_bins[i])}-{int(comp_bins[i+1])}" for i in range(len(comp_bins)-1)]
reg_labels  = [f"{int(reg_bins[i])}-{int(reg_bins[i+1])}" for i in range(len(reg_bins)-1)]

df_valid = df[df[TARGET_COL] > 1.0].copy()  # exclude zero-power rows
df_valid["comp_bin"] = pd.cut(df_valid[FEATURE_COLS[0]], bins=comp_bins, labels=comp_labels, include_lowest=True)
df_valid["reg_bin"]  = pd.cut(df_valid[FEATURE_COLS[1]], bins=reg_bins,  labels=reg_labels,  include_lowest=True)

# Heatmap rata-rata daya
pivot_mean  = df_valid.pivot_table(values=TARGET_COL, index="comp_bin", columns="reg_bin", aggfunc="mean")
pivot_count = df_valid.pivot_table(values=TARGET_COL, index="comp_bin", columns="reg_bin", aggfunc="count")

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Heatmap rata-rata daya
import seaborn as sns
sns.heatmap(pivot_mean, ax=axes[0], cmap="coolwarm", vmin=0, vmax=110,
            annot=True, fmt=".0f", linewidths=0.5, cbar_kws={"label": "Daya Rata-rata (kW)"})
axes[0].set_title("Heatmap DATA AKTUAL: Rod Position → Daya Rata-rata\n"
                   "(bandingkan dengan heatmap output diagnostic_rod_power.py)", fontsize=11)
axes[0].set_xlabel("Rod Pengatur / Regulating (%)")
axes[0].set_ylabel("Rod Kompensasi / Shim (%)")

# Heatmap jumlah data (coverage)
sns.heatmap(pivot_count, ax=axes[1], cmap="YlOrRd",
            annot=True, fmt=".0f", linewidths=0.5, cbar_kws={"label": "Jumlah Timestep (2s)"})
axes[1].set_title("Coverage Data: Jumlah Timestep per Kombinasi Rod\n"
                   "(cell kosong = tidak ada data di kombinasi ini)", fontsize=11)
axes[1].set_xlabel("Rod Pengatur / Regulating (%)")
axes[1].set_ylabel("Rod Kompensasi / Shim (%)")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "diag_d1_rod_power_heatmap_actual.png", dpi=150, bbox_inches="tight")
plt.show()

# Statistik coverage
total_cells = pivot_count.size
nonempty    = pivot_count.notna().sum().sum()
print(f"\\nCoverage grid: {nonempty}/{total_cells} kombinasi rod ({nonempty/total_cells*100:.0f}%)")
print("Cell kosong = kombinasi rod yang tidak pernah ada di data training!")
"""
nb.cells.append(nbf.v4.new_markdown_cell(
    "### SEL D1 — Heatmap 2D: Rod Position → Daya Rata-rata (Data Aktual)\n\n"
    "**Cara baca**: tiap cell menunjukkan daya rata-rata yang terjadi ketika reaktor "
    "beroperasi di kombinasi rod position tersebut. Bandingkan dengan output `diagnostic_rod_power.py`."
))
nb.cells.append(nbf.v4.new_code_cell(code_d1))

# SEL D2 — Steady-state rod positions
code_d2 = """\
# D2. KONDISI STEADY-STATE: rod positions saat daya STABIL
# Definisi steady-state: delta power < 0.5 kW selama 10 timestep berturut-turut
window = 10
df_ss = df_valid.copy()
df_ss["power_roll_std"] = (
    df_ss.groupby(SESSION_COL)[TARGET_COL]
    .transform(lambda x: x.rolling(window, min_periods=window).std())
)

# Kondisi steady-state: variasi daya kecil
steady_mask = df_ss["power_roll_std"] < 0.5
df_steady   = df_ss[steady_mask].copy()

print(f"Total data: {len(df_valid):,} baris")
print(f"Data steady-state (std < 0.5 kW per 10 step): {len(df_steady):,} baris ({len(df_steady)/len(df_valid)*100:.1f}%)")
print()

# Distribusi rod positions di steady-state per power region
regions = [
    ("rendah (<40 kW)",     df_steady[df_steady[TARGET_COL] < 40]),
    ("menengah (40-80 kW)", df_steady[(df_steady[TARGET_COL] >= 40) & (df_steady[TARGET_COL] < 80)]),
    ("tinggi (>80 kW)",     df_steady[df_steady[TARGET_COL] >= 80]),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (label, sub) in zip(axes, regions):
    if len(sub) == 0:
        ax.text(0.5, 0.5, "Tidak ada data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"Daya {label}")
        continue
    ax.scatter(sub[FEATURE_COLS[1]], sub[FEATURE_COLS[0]],
               c=sub[TARGET_COL], cmap="coolwarm", s=3, alpha=0.3, vmin=0, vmax=110)
    ax.set_xlabel("Rod Pengatur (%)")
    ax.set_ylabel("Rod Kompensasi (%)")
    ax.set_title(f"Rod Positions saat Daya {label}\\n(n={len(sub):,} timestep steady-state)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

plt.suptitle("Posisi Rod Kendali saat Daya STABIL (Steady-State)", fontsize=13)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "diag_d2_steady_rod_positions.png", dpi=150, bbox_inches="tight")
plt.show()

# Tabel ringkasan
print("RINGKASAN POSISI ROD SAAT STEADY-STATE:")
print(f"{'Region':<22} {'n':>7}  {'comp_rod P25':>13} {'comp_rod P75':>13} {'reg_rod P25':>12} {'reg_rod P75':>12}")
print("─" * 85)
for label, sub in regions:
    if len(sub) == 0:
        print(f"{label:<22}     0  (tidak ada data)")
        continue
    c25, c75 = sub[FEATURE_COLS[0]].quantile([0.25, 0.75])
    r25, r75 = sub[FEATURE_COLS[1]].quantile([0.25, 0.75])
    print(f"{label:<22} {len(sub):>7,}  {c25:>12.1f}% {c75:>12.1f}% {r25:>11.1f}% {r75:>11.1f}%")
"""
nb.cells.append(nbf.v4.new_markdown_cell(
    "### SEL D2 — Posisi Rod saat Daya Stabil (Steady-State)\n\n"
    "Analisis ini menunjukkan **di posisi rod berapa reaktor biasanya beroperasi stabil** "
    "pada setiap level daya. Ini adalah 'ground truth' untuk mengevaluasi prediksi model."
))
nb.cells.append(nbf.v4.new_code_cell(code_d2))

# SEL D3 — Cross-check diagnosis
code_d3 = """\
# D3. CROSS-CHECK: Heatmap Aktual vs Heatmap Model
# Panduan membaca hasil:

print("=" * 65)
print("  PANDUAN INTERPRETASI HASIL")
print("=" * 65)
print()
print("Langkah yang perlu dilakukan:")
print()
print("1. Lihat heatmap DATA AKTUAL di atas (SEL D1)")
print("   → Isi tiap cell = daya rata-rata yang SEHARUSNYA diprediksi model")
print()
print("2. Jalankan script diagnostik model:")
print("   cd src")
print("   python diagnostic_rod_power.py")
print("   → Menghasilkan: results/diag_rod_power_heatmap.png")
print("   → Isi tiap cell = daya yang ACTUALLY diprediksi model")
print()
print("3. Bandingkan kedua heatmap:")
print()
print("   JIKA heatmap model ≈ heatmap aktual:")
print("   ✅ Model belajar dengan benar")
print("   → Masalah ada di cara penggunaan di app (buffer init)")
print("   → Perbaikan buffer initialization di app.py sudah dilakukan")
print()
print("   JIKA heatmap model ≠ heatmap aktual (model selalu ~100 kW):")
print("   🔴 Model perlu DIRETRAIN dengan pipeline yang diperbaiki")
print("   → Jalankan: python src/preprocessing.py")
print("   → Jalankan: python src/train.py")
print("   → Pipeline yang diperbaiki TIDAK lagi memfilter data startup")
print()
print("=" * 65)

# Ringkasan coverage untuk membantu diagnosis
missing_combos = pivot_count.isna().sum().sum()
total_combos = pivot_count.size
print()
print("INFO TAMBAHAN:")
print(f"Kombinasi rod yang ADA di data  : {total_combos - missing_combos}/{total_combos}")
print(f"Kombinasi rod yang TIDAK ADA     : {missing_combos}/{total_combos}")
if missing_combos > total_combos * 0.3:
    print()
    print("⚠️  Banyak kombinasi rod tidak ada di data training.")
    print("   Prediksi model untuk kombinasi yang tidak ada = EKSTRAPOLASI")
    print("   → Akurasi tidak terjamin untuk rod positions yang jarang digunakan")
"""
nb.cells.append(nbf.v4.new_markdown_cell(
    "### SEL D3 — Panduan Cross-Check dan Diagnosis\n\n"
    "Cara membandingkan heatmap data aktual dengan heatmap model untuk menentukan "
    "apakah model perlu diretrain."
))
nb.cells.append(nbf.v4.new_code_cell(code_d3))

# Simpan notebook
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("✅ Bagian D berhasil ditambahkan ke notebook.")
print(f"   Buka: {notebook_path}")
print("   Jalankan sel D0 → D1 → D2 → D3 secara berurutan.")
print()
print("LANGKAH SELANJUTNYA:")
print("1. Jalankan notebook Bagian D → lihat heatmap data aktual")
print("2. Jalankan: cd src && python diagnostic_rod_power.py → lihat heatmap model")
print("3. Bandingkan keduanya untuk menentukan apakah model perlu retrain")
