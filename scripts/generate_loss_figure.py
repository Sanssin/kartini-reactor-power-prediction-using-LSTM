"""
Modul: generate_loss_figure.py
Deskripsi: Script mandiri untuk menghasilkan grafik konvergensi pelatihan (Figure 5: Huber Loss Curve)
           dari file riwayat training JSON yang sudah tersimpan tanpa perlu training ulang.
           Format: 300 DPI, label Bahasa Inggris baku, tipografi bersih, dan judul tidak bold.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import os
import sys
import json
from pathlib import Path
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Setup Path & Logger
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name in ["src", "scripts"] else Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TRAINING_DIR = PROJECT_ROOT / "results" / "training"
PAPER_FIG_DIR = PROJECT_ROOT / "results" / "paper_figures"

PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_DIR.mkdir(parents=True, exist_ok=True)

# Styling Minimalis Bersih (Elsevier Standard)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "normal",   # Non-bold title
    "axes.labelsize": 10.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 12,
    "figure.titleweight": "normal",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

DPI_SAVE = 300


def find_latest_history_file() -> tuple[Path, str]:
    """Mencari file JSON riwayat training terbaru dari folder results/training."""
    candidate_files = [
        TRAINING_DIR / "neutron_empirical_rod_1000_training_history.json",
        TRAINING_DIR / "neutron_empirical_rod_100_training_history.json",
        TRAINING_DIR / "neutron_empirical_rod_20_training_history.json",
        TRAINING_DIR / "neutron_balanced_training_history.json",
    ]
    for f in candidate_files:
        if f.exists():
            return f, f.stem.replace("_training_history", "")
            
    all_json = list(TRAINING_DIR.glob("*training_history.json"))
    if all_json:
        return all_json[0], all_json[0].stem.replace("_training_history", "")

    raise FileNotFoundError("Tidak ditemukan file riwayat training (*_training_history.json) di results/training/.")


def generate_huber_loss_figure():
    """Membuat dan menyimpan grafik Huber Loss berkualitas 300 DPI."""
    history_file, model_name = find_latest_history_file()
    logger.info("Memuat riwayat training dari: %s", history_file)

    with open(history_file, "r", encoding="utf-8") as f:
        history_data = json.load(f)

    train_loss = history_data.get("loss", [])
    val_loss = history_data.get("val_loss", [])

    if not train_loss or not val_loss:
        raise ValueError("Data loss atau val_loss tidak ditemukan di file riwayat.")

    epochs = np.arange(1, len(train_loss) + 1)
    best_epoch = int(np.argmin(val_loss) + 1)
    min_val_loss = float(np.min(val_loss))

    logger.info("Total epoch: %d | Best validation loss pada epoch %d: %.4f", len(epochs), best_epoch, min_val_loss)

    # Plot figure
    fig, ax = plt.subplots(figsize=(8.2, 4.6))

    ax.plot(epochs, train_loss, color="#1f77b4", linewidth=1.8, label="Training Loss (Huber, $\delta=1.0$)")
    ax.plot(epochs, val_loss, color="#d95f02", linewidth=1.8, label="Validation Loss (Huber, $\delta=1.0$)")

    # Mark best checkpoint
    ax.scatter([best_epoch], [min_val_loss], color="#c44e52", s=45, zorder=5, 
               label=f"Best Model Checkpoint (Epoch {best_epoch}: {min_val_loss:.4f})")
    ax.axvline(best_epoch, color="#c44e52", linestyle=":", linewidth=1.0, alpha=0.6)

    ax.set_xlabel("Epoch", labelpad=6)
    ax.set_ylabel("Huber Loss", labelpad=6)
    ax.set_xlim(0, len(epochs) + 2)
    ax.set_ylim(0, max(train_loss[0], val_loss[0]) * 1.05)
    ax.set_title("Training and Validation Huber Loss Trajectories Over Epochs", pad=12)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    plt.tight_layout()

    out_paper = PAPER_FIG_DIR / "fig_loss_curve.png"
    out_training = TRAINING_DIR / f"{model_name}_loss_curve.png"

    fig.savefig(out_paper, dpi=DPI_SAVE, bbox_inches="tight")
    fig.savefig(out_training, dpi=DPI_SAVE, bbox_inches="tight")
    plt.close(fig)

    logger.info("Grafik Huber Loss berhasil disimpan: %s", out_paper)
    print("\n=============================================================")
    print(" GRAFIK HUBER LOSS BERHASIL DIBUAT (300 DPI, CLEAN, NON-BOLD)")
    print("=============================================================")
    print(f"File: {out_paper}")
    print("=============================================================\n")


if __name__ == "__main__":
    generate_huber_loss_figure()
