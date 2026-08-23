"""
Modul: generate_results_figures.py
Deskripsi: Script mandiri untuk menghasilkan grafik Scatter Plot dan Distribusi Residu
           berkualitas publikasi (300 DPI) dalam Bahasa Inggris tanpa perlu training ulang.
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
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import tensorflow as tf

# ---------------------------------------------------------------------------
# Setup Path & Logger
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name in ["src", "scripts"] else Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Konfigurasi Direktori
DATA_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PAPER_FIG_DIR = RESULTS_DIR / "paper_figures"
TRAINING_FIG_DIR = RESULTS_DIR / "training"

PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Styling Grafik Publikasi Minimalis & Bersih (Elsevier Standard)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 11.5,
    "axes.titleweight": "normal",   # Title tidak bold (normal weight)
    "axes.labelsize": 11,
    "axes.labelweight": "normal",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 12,
    "figure.titleweight": "normal", # Figure title tidak bold
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

DPI_EXPORT = 300


def load_best_model() -> tuple[tf.keras.Model, str]:
    """Memuat model terbaik yang tersedia di folder models tanpa training ulang."""
    candidate_paths = [
        MODEL_DIR / "neutron_empirical_rod_1000_best.keras",
        MODEL_DIR / "neutron_empirical_rod_100_best.keras",
        MODEL_DIR / "neutron_empirical_rod_20_best.keras",
        MODEL_DIR / "neutron_balanced_best.keras",
    ]
    for path in candidate_paths:
        if path.exists():
            logger.info("Memuat model terlatih dari: %s", path)
            model = tf.keras.models.load_model(path)
            return model, path.stem
            
    all_keras = list(MODEL_DIR.glob("*.keras"))
    if all_keras:
        logger.info("Memuat model fallback dari: %s", all_keras[0])
        return tf.keras.models.load_model(all_keras[0]), all_keras[0].stem

    raise FileNotFoundError("Tidak ditemukan file model .keras di folder models/.")


def generate_scatter_and_residuals():
    """Menghasilkan grafik scatter korelasi dan distribusi residu bersih (300 DPI)."""
    logger.info("=== Menghasilkan Grafik Scatter & Residu (300 DPI) ===")

    # 1. Load Data Splits
    logger.info("Memuat data test splits...")
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    # 2. Load Scalers
    target_scaler = joblib.load(PROCESSED_DIR / "target_scaler.pkl")
    power_lag_scaler = joblib.load(PROCESSED_DIR / "power_lag_scaler.pkl")

    # 3. Load Trained Model
    model, model_name = load_best_model()

    # 4. Predict on Test Set
    logger.info("Menjalankan inferensi pada %d sampel test...", len(X_test))
    y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1, 1)
    y_pred_delta_log = target_scaler.inverse_transform(y_pred_scaled).reshape(-1)
    y_true_delta_log = target_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)

    # 5. Inverse Transform to Physical Absolute Power (kW)
    # Kolom ke-6 adalah power lag
    power_lag_scaled = X_test[:, -1, 6].reshape(-1, 1)
    power_lag_kw = power_lag_scaler.inverse_transform(power_lag_scaled).reshape(-1)

    log_last = np.log1p(np.clip(power_lag_kw, 0.0, None))
    pred_power_kw = np.clip(np.expm1(log_last + y_pred_delta_log), 0.0, 250.0)
    true_power_kw = np.clip(np.expm1(log_last + y_true_delta_log), 0.0, 250.0)

    # 6. Compute Statistical Metrics (Tanpa Satuan)
    rmse = float(np.sqrt(mean_squared_error(true_power_kw, pred_power_kw)))
    mae = float(mean_absolute_error(true_power_kw, pred_power_kw))
    r2 = float(r2_score(true_power_kw, pred_power_kw))
    residuals = true_power_kw - pred_power_kw

    logger.info("Metrik Evaluasi Daya -> RMSE: %.4f | MAE: %.4f | R²: %.6f", rmse, mae, r2)

    # =========================================================================
    # FIGURE: Scatter Correlation & Residual Error Distribution (Clean Composite)
    # =========================================================================
    fig = plt.figure(figsize=(12, 5.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.25)

    # Panel A: Actual vs Prediction Scatter
    ax1 = fig.add_subplot(gs[0])
    min_val, max_val = 0.0, 115.0
    ax1.scatter(true_power_kw, pred_power_kw, s=10, alpha=0.30, color="#1f77b4", edgecolors="none", label="Predictions")
    ax1.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black", linewidth=1.2, label="Ideal (y = x)")
    ax1.set_xlim(-2, 115)
    ax1.set_ylim(-2, 115)
    ax1.set_xlabel("Actual Power (kW)")
    ax1.set_ylabel("Predicted Power (kW)")
    ax1.set_title("(a) Actual vs. Predicted Power Correlation", pad=8)
    ax1.legend(loc="upper left", framealpha=0.85)

    # Clean text metrics (Tanpa Satuan)
    metric_str = f"$R^2 = {r2:.4f}$\n$RMSE = {rmse:.3f}$\n$MAE = {mae:.3f}$"
    ax1.text(0.70, 0.08, metric_str, transform=ax1.transAxes, fontsize=9.5,
             bbox=dict(boxstyle="square,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.85))

    # Panel B: Residual Error Distribution Histogram & Fit
    ax2 = fig.add_subplot(gs[1])
    res_bounded = residuals[np.abs(residuals) <= 5.0]
    ax2.hist(res_bounded, bins=50, density=True, color="#4c72b0", edgecolor="white", linewidth=0.5, alpha=0.7, label="Residuals")

    # Fit Gaussian
    mu_res = float(np.mean(residuals))
    sigma_res = float(np.std(residuals))
    x_pdf = np.linspace(-4, 4, 200)
    pdf = (1.0 / (sigma_res * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_pdf - mu_res) / sigma_res) ** 2)
    ax2.plot(x_pdf, pdf, color="#c44e52", linewidth=1.8, label=f"Normal Fit ($\mu={mu_res:.2f}, \sigma={sigma_res:.2f}$)")

    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    ax2.set_xlim(-4, 4)
    ax2.set_xlabel("Residual Error (kW)")
    ax2.set_ylabel("Probability Density")
    ax2.set_title("(b) Residual Error Distribution", pad=8)
    ax2.legend(loc="upper right", framealpha=0.85)

    # Save Composite Figure
    out_composite = PAPER_FIG_DIR / "fig_scatter_residuals.png"
    plt.savefig(out_composite, dpi=DPI_EXPORT, bbox_inches="tight")
    plt.savefig(TRAINING_FIG_DIR / f"{model_name}_scatter.png", dpi=DPI_EXPORT, bbox_inches="tight")
    plt.close()

    logger.info("Grafik Scatter & Residu berhasil disimpan: %s", out_composite)
    print("\n=============================================================")
    print(" GRAFIK SCATTER & RESIDU BERHASIL DIBUAT (300 DPI, CLEAN)")
    print("=============================================================")
    print(f"Path: {out_composite}")
    print("=============================================================\n")


if __name__ == "__main__":
    generate_scatter_and_residuals()
