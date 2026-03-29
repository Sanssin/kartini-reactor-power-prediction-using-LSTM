"""
Modul: predict.py
Deskripsi: Inferensi / prediksi daya Reaktor Kartini menggunakan model LSTM terlatih.
           Menerima input sequence baru dan mengembalikan prediksi dalam satuan kW.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

MODELS_DIR    = Path("models")
PROCESSED_DIR = Path("data/processed")
SEQUENCE_LENGTH = 60


# ---------------------------------------------------------------------------
# 1. Load Artefak yang Diperlukan
# ---------------------------------------------------------------------------

def load_model(model_path: str | Path) -> tf.keras.Model:
    """Memuat model LSTM terlatih dari file.

    Args:
        model_path: Path ke file model .h5 atau direktori SavedModel.

    Returns:
        Model Keras yang siap digunakan untuk inferensi.

    Raises:
        FileNotFoundError: Jika file model tidak ditemukan.
    """
    # TODO: Gunakan tf.keras.models.load_model().
    #       Log nama model yang dimuat.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 2. Persiapan Input
# ---------------------------------------------------------------------------

def prepare_input_sequence(
    raw_sequence: np.ndarray | list,
    scaler: MinMaxScaler,
    seq_len: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Mempersiapkan sequence input mentah menjadi format yang siap diprediksi.

    Args:
        raw_sequence: Array atau list berisi seq_len nilai daya historis
                      dalam satuan kW (belum dinormalisasi).
        scaler: Objek MinMaxScaler yang di-fit pada data training.
        seq_len: Panjang sequence yang diharapkan model.

    Returns:
        Array dengan shape (1, seq_len, 1) siap untuk model.predict().

    Raises:
        ValueError: Jika panjang raw_sequence tidak sama dengan seq_len.
    """
    # TODO: Validasi panjang input.
    #       Normalisasi dengan scaler.transform().
    #       Reshape ke (1, seq_len, 1).
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Prediksi
# ---------------------------------------------------------------------------

def predict_next_power(
    model: tf.keras.Model,
    input_sequence: np.ndarray,
    scaler: MinMaxScaler,
) -> float:
    """Memprediksi satu nilai daya berikutnya dari sequence input.

    Args:
        model: Model LSTM terlatih.
        input_sequence: Array dengan shape (1, seq_len, 1) hasil prepare_input_sequence().
        scaler: Objek MinMaxScaler untuk inverse transform hasil prediksi.

    Returns:
        Nilai prediksi daya dalam satuan kW (float).
    """
    # TODO: Panggil model.predict(input_sequence).
    #       Inverse transform hasilnya ke kW.
    #       Kembalikan sebagai float tunggal.
    raise NotImplementedError


def predict_multi_step(
    model: tf.keras.Model,
    initial_sequence: np.ndarray,
    scaler: MinMaxScaler,
    n_steps: int,
) -> np.ndarray:
    """Memprediksi beberapa timestep ke depan secara iteratif (autoregressive).

    Setiap prediksi digunakan sebagai input untuk prediksi berikutnya.
    Catatan: error dapat terakumulasi semakin jauh horizon prediksi.

    Args:
        model: Model LSTM terlatih.
        initial_sequence: Array nilai daya awal dalam kW (belum dinormalisasi),
                          panjang harus == SEQUENCE_LENGTH.
        scaler: Objek MinMaxScaler.
        n_steps: Jumlah timestep ke depan yang ingin diprediksi.

    Returns:
        Array prediksi daya dalam kW dengan panjang n_steps.
    """
    # TODO: Loop sebanyak n_steps:
    #   1. Siapkan input dengan prepare_input_sequence()
    #   2. Prediksi satu step dengan predict_next_power()
    #   3. Geser window: buang elemen pertama, tambahkan prediksi baru di akhir
    #   4. Kumpulkan semua prediksi
    # Kembalikan array prediksi dalam kW.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Main — contoh penggunaan inferensi
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # TODO: Setelah model tersedia, ganti placeholder di bawah ini dengan:
    #   - Path model aktual
    #   - Data sequence input aktual (60 nilai daya historis terakhir dalam kW)

    logger.info("Memuat model dan scaler...")
    # model  = load_model(MODELS_DIR / "lstm_v1_best.h5")
    # scaler = preprocessing.load_scaler(PROCESSED_DIR / "scaler.pkl")

    # Contoh: prediksi 1 step ke depan
    # sample_sequence = [45.2, 45.5, 46.0, ...]   # 60 nilai terakhir dalam kW
    # result = predict_next_power(model, prepare_input_sequence(sample_sequence, scaler), scaler)
    # logger.info(f"Prediksi daya berikutnya: {result:.2f} kW")

    logger.info("Modul predict.py siap — implementasikan setelah model tersedia.")
