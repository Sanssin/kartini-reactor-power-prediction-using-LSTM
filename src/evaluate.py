"""
Modul: evaluate.py
Deskripsi: Evaluasi performa model LSTM pada data test Reaktor Kartini.
           Menghitung metrik kuantitatif dan menghasilkan visualisasi prediksi.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

from preprocessing import load_scaler, load_splits
from runtime_env import (
    BASE_DIR,
    DATA_DIR,
    IS_COLAB,
    MODEL_DIR,
    PROCESSED_DIR,
    RESULT_DIR,
    SPLITS_DIR,
    enable_gpu_memory_growth,
    ensure_directories,
    verify_setup,
)

logger = logging.getLogger(__name__)

RESULTS_DIR = RESULT_DIR
MODELS_DIR  = MODEL_DIR


# ---------------------------------------------------------------------------
# 1. Metrik Evaluasi
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Menghitung metrik evaluasi standar untuk regresi time series.

    Semua input harus sudah dalam satuan asli (kW), bukan nilai yang dinormalisasi.

    Args:
        y_true: Array nilai perubahan daya aktual dalam kW.
        y_pred: Array nilai perubahan daya prediksi dalam kW.

    Returns:
        Dict berisi nilai RMSE, MAE, MAPE, R², dan MDA.
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true dan y_pred harus memiliki shape yang sama.")

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    denominator = np.where(np.abs(y_true) < 1e-8, np.nan, np.abs(y_true))
    mape = float(np.nanmean(np.abs((y_true - y_pred) / denominator)) * 100)
    r2 = float(r2_score(y_true, y_pred))
    
    # Mean Directional Accuracy (MDA)
    sign_true = np.sign(y_true)
    sign_pred = np.sign(y_pred)
    mda = float(np.mean(sign_true == sign_pred) * 100)

    metrics = {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2, "mda": mda}
    logger.info(
        "Metrik evaluasi | RMSE: %.6f | MAE: %.6f | MAPE: %.6f%% | R2: %.6f | MDA: %.2f%%",
        rmse,
        mae,
        mape,
        r2,
        mda,
    )
    return metrics


def save_metrics(metrics: dict[str, float], output_path: str | Path) -> None:
    """Menyimpan dict metrik evaluasi ke file JSON.

    Args:
        metrics: Dict hasil compute_metrics().
        output_path: Path file JSON tujuan (misal: results/metrics.json).
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    logger.info("Metrik tersimpan: %s", output_file)


# ---------------------------------------------------------------------------
# 2. Prediksi pada Data Test
# ---------------------------------------------------------------------------

def predict_on_test(
    model: tf.keras.Model,
    X_test: np.ndarray,
    scaler: MinMaxScaler,
) -> tuple[np.ndarray, np.ndarray]:
    """Menjalankan prediksi model pada data test dan melakukan inverse transform.

    Args:
        model: Model LSTM yang sudah dilatih.
        X_test: Array input test, shape (n_samples, seq_len, n_features).
        scaler: Objek MinMaxScaler yang di-fit pada data training.

    Returns:
        Tuple (y_pred_kw, y_pred_normalized):
            y_pred_kw: Prediksi dalam satuan kW (setelah inverse transform).
            y_pred_normalized: Prediksi dalam skala [0, 1].
    """
    y_pred_normalized = model.predict(X_test, verbose=0).reshape(-1)
    y_pred_kw = scaler.inverse_transform(y_pred_normalized.reshape(-1, 1)).reshape(-1)
    return y_pred_kw, y_pred_normalized


# ---------------------------------------------------------------------------
# 3. Visualisasi
# ---------------------------------------------------------------------------

def plot_predictions(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
    title: str = "Prediksi vs Aktual — Perubahan Daya (∆kW)",
) -> None:
    """Membuat plot perbandingan nilai perubahan daya aktual vs prediksi model.

    Args:
        y_true_kw: Array nilai aktual dalam kW.
        y_pred_kw: Array nilai prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_prediksi.png).
        title: Judul plot.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    rmse = float(np.sqrt(mean_squared_error(y_true_kw, y_pred_kw)))
    mae = float(mean_absolute_error(y_true_kw, y_pred_kw))
    
    sign_true = np.sign(y_true_kw)
    sign_pred = np.sign(y_pred_kw)
    mda = float(np.mean(sign_true == sign_pred) * 100)

    plt.figure(figsize=(12, 5))
    plt.plot(y_true_kw, label="Aktual", color="royalblue", linewidth=1.2)
    plt.plot(y_pred_kw, label="Prediksi", color="orangered", linewidth=1.2, alpha=0.9)
    plt.title(title)
    plt.xlabel("Timestep")
    plt.ylabel("Perubahan Daya (∆kW)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.text(
        0.01,
        0.95,
        f"RMSE: {rmse:.3f} | MAE: {mae:.3f} | MDA: {mda:.1f}%",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "gray"},
    )
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    logger.info("Plot prediksi tersimpan: %s", output_file)


def plot_scatter(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
) -> None:
    """Membuat scatter plot aktual vs prediksi untuk analisis korelasi.

    Titik yang dekat dengan garis diagonal y=x menandakan prediksi yang baik.

    Args:
        y_true_kw: Array nilai aktual dalam kW.
        y_pred_kw: Array nilai prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_scatter.png).
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    r2 = float(r2_score(y_true_kw, y_pred_kw))
    min_val = float(min(np.min(y_true_kw), np.min(y_pred_kw)))
    max_val = float(max(np.max(y_true_kw), np.max(y_pred_kw)))

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_kw, y_pred_kw, s=8, alpha=0.35, color="teal")
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black", linewidth=1.2)
    plt.xlabel("Aktual (∆kW)")
    plt.ylabel("Prediksi (∆kW)")
    plt.title(f"Scatter Aktual vs Prediksi (R²={r2:.4f})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    logger.info("Plot scatter tersimpan: %s", output_file)


def plot_residuals(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
) -> None:
    """Membuat plot residual (error = aktual - prediksi) sepanjang waktu.

    Membantu mengidentifikasi apakah model memiliki bias sistematis
    pada kondisi operasi tertentu (misal: daya tinggi vs rendah).

    Args:
        y_true_kw: Array nilai perubahan daya aktual dalam kW.
        y_pred_kw: Array nilai perubahan daya prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_residual.png).
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    residuals = y_true_kw - y_pred_kw
    timesteps = np.arange(len(residuals))

    plt.figure(figsize=(12, 5))
    plt.plot(timesteps, residuals, color="purple", linewidth=1.0, label="Residual (aktual - prediksi)")
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    plt.fill_between(timesteps, residuals, 0.0, where=(residuals >= 0).tolist(), color="green", alpha=0.2)
    plt.fill_between(timesteps, residuals, 0.0, where=(residuals < 0).tolist(), color="red", alpha=0.2)
    plt.xlabel("Timestep")
    plt.ylabel("Residual (∆kW)")
    plt.title("Residual Perubahan Daya Sepanjang Waktu")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    logger.info("Plot residual tersimpan: %s", output_file)


# ---------------------------------------------------------------------------
# Main — jalankan full evaluasi pipeline
# ---------------------------------------------------------------------------

def run_evaluation_pipeline(model_path: str | Path, model_name: str = "neutron") -> None:
    """Menjalankan seluruh pipeline evaluasi: prediksi → metrik → visualisasi.

    Args:
        model_path: Path ke file model .keras yang akan dievaluasi.
        model_name: Nama versi model, digunakan untuk penamaan file output.
    """
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_file}")

    logger.info("=== Memulai evaluasi model: %s ===", model_name)
    ensure_directories()
    enable_gpu_memory_growth()
    verify_setup()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(model_file)
    splits = load_splits(SPLITS_DIR)
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    target_scaler = load_scaler(PROCESSED_DIR / "target_scaler.pkl")

    y_pred_kw, _ = predict_on_test(model=model, X_test=X_test, scaler=target_scaler)
    y_true_kw = target_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)

    metrics = compute_metrics(y_true=y_true_kw, y_pred=y_pred_kw)
    save_metrics(metrics, RESULTS_DIR / f"{model_name}_metrics.json")
    plot_predictions(y_true_kw, y_pred_kw, RESULTS_DIR / f"{model_name}_pred_vs_actual.png")
    plot_scatter(y_true_kw, y_pred_kw, RESULTS_DIR / f"{model_name}_scatter.png")
    plot_residuals(y_true_kw, y_pred_kw, RESULTS_DIR / f"{model_name}_residuals.png")
    logger.info("=== Evaluasi selesai: %s ===", model_name)


if __name__ == "__main__":
    run_evaluation_pipeline(
        model_path=MODELS_DIR / "neutron_best.keras",
        model_name="neutron"
    )
