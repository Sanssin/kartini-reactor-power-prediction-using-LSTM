"""
Modul: generate_paper_figures.py
Deskripsi: Menghasilkan gambar berkualitas publikasi (300 DPI) untuk bagian
           Methods paper — Figure 2 (Power Regime Distribution) dan Figure 4
           (Dataset Partition) dengan gaya minimalis, bersih, dan berstandar Elsevier Q1.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name in ["notebooks", "src", "scripts"] else Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "data" / "processed"
SPLITS_DIR = BASE_DIR / "data" / "splits"
OUT_DIR    = BASE_DIR / "results" / "paper_figures"
TRAIN_OUT  = BASE_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Global Minimalist Style (Elsevier Standard) ────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        10.5,
    "axes.titlesize":   11.5,
    "axes.titleweight": "normal",   # Non-bold titles
    "axes.labelsize":   10.5,
    "axes.labelweight": "normal",
    "xtick.labelsize":  9.5,
    "ytick.labelsize":  9.5,
    "legend.fontsize":  9.5,
    "figure.titlesize": 12,
    "figure.titleweight": "normal",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "axes.grid":        True,
    "grid.alpha":       0.25,
    "grid.linestyle":   "--",
})

DPI_SAVE = 300

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("Memuat dataset merged...")
df = pd.read_csv(DATA_DIR / "merged_kartini.csv")
df["power"] = df["power_np1000_kw"]

bins   = [0,  5,   20,  50,  85, 120]
labels = [
    "Shutdown\n(0–5 kW)",
    "Low Power\n(5–20 kW)",
    "Mid-Power\n(20–50 kW)",
    "Ascending\n(50–85 kW)",
    "Steady-State\n(85–110 kW)",
]

df["power_bin"] = pd.cut(df["power"], bins=bins, labels=labels, include_lowest=True)
before_counts   = df["power_bin"].value_counts().reindex(labels)
before_pct      = before_counts / before_counts.sum() * 100

# Steady-state downsampling simulation (10% retention)
after_counts = before_counts.copy()
after_counts.iloc[4] = int(before_counts.iloc[4] * 0.10)
after_pct    = after_counts / after_counts.sum() * 100

# ═══════════════════════════════════════════════════════════════════════════════
# 2. FIGURE 2: POWER REGIME DISTRIBUTION (Clean Side-by-Side Comparison)
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Clean Figure 2: Power Regime Distribution...")

fig, ax = plt.subplots(figsize=(9, 4.5))

x = np.arange(len(labels))
bar_width = 0.36

bars_before = ax.bar(x - bar_width/2, before_pct, width=bar_width, 
                     color="#4c72b0", edgecolor="none", label="Raw Telemetry (Before Downsampling)")
bars_after  = ax.bar(x + bar_width/2, after_pct, width=bar_width, 
                     color="#dd8452", edgecolor="none", label="Balanced Dataset (10% Steady-State Retention)")

# Text percentage labels above bars
for bar in bars_before:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1.2, f"{height:.1f}%",
            ha="center", va="bottom", fontsize=8.5, color="#333333")

for bar in bars_after:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1.2, f"{height:.1f}%",
            ha="center", va="bottom", fontsize=8.5, color="#333333")

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Proportion of Dataset (%)")
ax.set_ylim(0, max(before_pct.max(), after_pct.max()) + 10)
ax.set_title("Operational Power Regime Distribution Before and After Steady-State Downsampling", pad=12)
ax.legend(loc="upper left", framealpha=0.9, frameon=True)

plt.tight_layout()
out_fig2_paper = OUT_DIR / "fig_power_distribution.png"
out_fig2_root  = TRAIN_OUT / "fig_power_distribution.png"
fig.savefig(out_fig2_paper, dpi=DPI_SAVE, bbox_inches="tight")
fig.savefig(out_fig2_root, dpi=DPI_SAVE, bbox_inches="tight")
plt.close(fig)
print(f"  Saved -> {out_fig2_paper}")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. FIGURE 4: DATASET PARTITION COMPOSITION (Clean Horizontal Proportion Bar)
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Clean Figure 4: Dataset Partition...")

split_labels = ["Training", "Validation", "Test"]
split_files  = ["X_train", "X_val", "X_test"]
split_sizes  = [np.load(SPLITS_DIR / f"{f}.npy").shape[0] for f in split_files]
total_seq    = sum(split_sizes)
split_pcts   = [s / total_seq * 100 for s in split_sizes]

n_sessions_total = df["session_id"].nunique()
session_counts   = [round(n_sessions_total * p / 100) for p in [70, 10, 20]]

colors_split = ["#4c72b0", "#55a868", "#c44e52"]

fig, ax = plt.subplots(figsize=(8.8, 3.5))

y_pos = np.arange(len(split_labels))
bar_height = 0.48

bars = ax.barh(y_pos, split_sizes, height=bar_height, color=colors_split, edgecolor="none")

# Labels inside/beside bars
for bar, pct, n_seq, n_sess in zip(bars, split_pcts, split_sizes, session_counts):
    width = bar.get_width()
    text_info = f"{n_seq:,} sequences ({pct:.1f}%)  |  ~{n_sess} sessions"
    ax.text(width + total_seq * 0.015, bar.get_y() + bar.get_height()/2., text_info,
            ha="left", va="center", fontsize=9.5, color="#222222")

ax.set_yticks(y_pos)
ax.set_yticklabels([f"{name} Set" for name in split_labels])
ax.invert_yaxis()  # Training at the top
ax.set_xlabel("Number of Processed Sequences (90 timesteps × 7 features)", labelpad=8)
ax.set_xlim(0, max(split_sizes) * 1.55)
ax.set_title("Dataset Partition Breakdown via Session-Based GroupShuffleSplit\n(Operational sessions are isolated to prevent temporal data leakage)", 
             pad=12, fontsize=10.5)

plt.tight_layout()
out_fig4_paper = OUT_DIR / "fig_dataset_partition.png"
out_fig4_root  = TRAIN_OUT / "fig_dataset_partition.png"
fig.savefig(out_fig4_paper, dpi=DPI_SAVE, bbox_inches="tight")
fig.savefig(out_fig4_root, dpi=DPI_SAVE, bbox_inches="tight")
plt.close(fig)
print(f"  Saved -> {out_fig4_paper}")

print("\nDone! Figures 2 and 4 generated cleanly at 300 DPI.")
