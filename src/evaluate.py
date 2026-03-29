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

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
MODELS_DIR  = Path("models")
SPLITS_DIR  = Path("data/splits")


# ---------------------------------------------------------------------------
# 1. Metrik Evaluasi
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Menghitung empat metrik evaluasi standar untuk regresi time series.

    Semua input harus sudah dalam satuan asli (kW), bukan nilai yang dinormalisasi.

    Args:
        y_true: Array nilai daya aktual dalam kW.
        y_pred: Array nilai daya prediksi dalam kW.

    Returns:
        Dict berisi nilai RMSE, MAE, MAPE, dan R².
        Contoh: {'rmse': 1.23, 'mae': 0.98, 'mape': 2.34, 'r2': 0.97}
    """
    # TODO: Hitung keempat metrik:
    #   - rmse  = sqrt(mean_squared_error(y_true, y_pred))
    #   - mae   = mean_absolute_error(y_true, y_pred)
    #   - mape  = mean(|y_true - y_pred| / y_true) * 100  (waspadai y_true = 0)
    #   - r2    = r2_score(y_true, y_pred)
    # Log setiap nilai metrik. Kembalikan sebagai dict.
    raise NotImplementedError


def save_metrics(metrics: dict[str, float], output_path: str | Path) -> None:
    """Menyimpan dict metrik evaluasi ke file JSON.

    Args:
        metrics: Dict hasil compute_metrics().
        output_path: Path file JSON tujuan (misal: results/metrics.json).
    """
    # TODO: Buat direktori jika belum ada. Simpan dengan json.dump(indent=4).
    raise NotImplementedError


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
    # TODO: Panggil model.predict(X_test).
    #       Inverse transform hasilnya: scaler.inverse_transform(y_pred.reshape(-1,1))
    #       Kembalikan keduanya (kW dan normalized) untuk fleksibilitas analisis.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Visualisasi
# ---------------------------------------------------------------------------

def plot_predictions(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
    title: str = "Prediksi vs Aktual — Daya Reaktor Kartini",
) -> None:
    """Membuat plot perbandingan nilai daya aktual vs prediksi model.

    Args:
        y_true_kw: Array nilai aktual dalam kW.
        y_pred_kw: Array nilai prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_prediksi.png).
        title: Judul plot.
    """
    # TODO: Buat line plot dengan dua garis: aktual (biru) dan prediksi (merah oranye).
    #       Tambahkan:
    #         - Label sumbu x: "Timestep" dan sumbu y: "Daya (kW)"
    #         - Legend, grid, dan title
    #         - Anotasi nilai RMSE dan MAE di sudut plot (opsional tapi bagus untuk skripsi)
    #       Simpan dengan dpi=150 untuk resolusi layak laporan.
    raise NotImplementedError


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
    # TODO: Buat scatter plot y_true vs y_pred.
    #       Tambahkan garis diagonal ideal (y=x) sebagai referensi.
    #       Tampilkan nilai R² di judul atau anotasi.
    raise NotImplementedError


def plot_residuals(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
) -> None:
    """Membuat plot residual (error = aktual - prediksi) sepanjang waktu.

    Membantu mengidentifikasi apakah model memiliki bias sistematis
    pada kondisi operasi tertentu (misal: daya tinggi vs rendah).

    Args:
        y_true_kw: Array nilai aktual dalam kW.
        y_pred_kw: Array nilai prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_residual.png).
    """
    # TODO: Hitung residual = y_true - y_pred.
    #       Plot sebagai line chart dengan garis horizontal di y=0.
    #       Warnai area positif dan negatif berbeda untuk keterbacaan.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Main — jalankan full evaluasi pipeline
# ---------------------------------------------------------------------------

def run_evaluation_pipeline(model_path: str | Path, model_name: str = "lstm_v1") -> None:
    """Menjalankan seluruh pipeline evaluasi: prediksi → metrik → visualisasi.

    Args:
        model_path: Path ke file model .h5 yang akan dievaluasi.
        model_name: Nama versi model, digunakan untuk penamaan file output.
    """
    # TODO: Implementasikan langkah-langkah berikut:
    #   1. Load model dari model_path
    #   2. Load X_test dan y_test dari SPLITS_DIR
    #   3. Load scaler dari data/processed/scaler.pkl
    #   4. Panggil predict_on_test() → dapatkan y_pred_kw
    #   5. Inverse transform y_test → y_true_kw
    #   6. Panggil compute_metrics() dan save_metrics()
    #   7. Buat ketiga plot dan simpan ke RESULTS_DIR
    #   8. Log ringkasan hasil evaluasi
    raise NotImplementedError


if __name__ == "__main__":
    run_evaluation_pipeline(
        model_path=MODELS_DIR / "lstm_v1_best.h5",
        model_name="lstm_v1"
    )
