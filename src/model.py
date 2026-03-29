"""
Modul: model.py
Deskripsi: Definisi arsitektur model LSTM untuk prediksi daya Reaktor Kartini.
           Semua hyperparameter dapat dikonfigurasi melalui argumen fungsi.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging

import tensorflow as tf
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    Input,
    BatchNormalization,
)
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adam

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konfigurasi default (dapat di-override saat memanggil fungsi)
# ---------------------------------------------------------------------------

DEFAULT_LSTM_UNITS    = [64, 32]   # jumlah unit per layer LSTM
DEFAULT_DROPOUT_RATE  = 0.2
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_LOSS          = "mse"      # mean squared error untuk regresi


# ---------------------------------------------------------------------------
# 1. Arsitektur Utama
# ---------------------------------------------------------------------------

def build_lstm_model(
    input_shape: tuple,
    lstm_units: list[int] = DEFAULT_LSTM_UNITS,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    loss: str = DEFAULT_LOSS,
) -> tf.keras.Model:
    """Membangun dan mengompilasi model LSTM bertumpuk (stacked LSTM).

    Arsitektur: Input → [LSTM → Dropout] × N → Dense(1)

    Args:
        input_shape: Tuple (seq_len, n_features), misal (60, 1) untuk
                     univariate dengan sequence length 60.
        lstm_units: List jumlah unit untuk setiap layer LSTM.
                    Misal [64, 32] → dua layer LSTM dengan 64 dan 32 unit.
        dropout_rate: Proporsi neuron yang di-dropout setelah tiap LSTM layer.
        learning_rate: Learning rate untuk optimizer Adam.
        loss: Fungsi loss ('mse', 'mae', dll).

    Returns:
        Model Keras yang sudah dikompilasi, siap untuk training.
    """
    # TODO: Implementasikan stacked LSTM dengan loop atas lstm_units.
    #       Layer LSTM terakhir harus return_sequences=False.
    #       Layer LSTM sebelumnya harus return_sequences=True.
    #       Tambahkan Dense(1) sebagai output layer (prediksi satu nilai daya).
    #       Kompilasi dengan Adam dan metrik ['mae'].
    #       Log ringkasan model dengan model.summary().
    raise NotImplementedError


def build_lstm_model_with_batchnorm(
    input_shape: tuple,
    lstm_units: list[int] = DEFAULT_LSTM_UNITS,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> tf.keras.Model:
    """Varian model LSTM dengan BatchNormalization setelah tiap layer LSTM.

    BatchNormalization dapat menstabilkan training dan mempercepat konvergensi,
    terutama berguna jika data operasi reaktor memiliki distribusi yang beragam.

    Args:
        input_shape: Tuple (seq_len, n_features).
        lstm_units: List jumlah unit per layer LSTM.
        dropout_rate: Proporsi dropout setelah tiap layer.
        learning_rate: Learning rate untuk Adam optimizer.

    Returns:
        Model Keras yang sudah dikompilasi.
    """
    # TODO: Sama seperti build_lstm_model() tetapi tambahkan BatchNormalization
    #       setelah setiap LSTM layer dan sebelum Dropout.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 2. Utilitas Model
# ---------------------------------------------------------------------------

def get_model_summary(model: tf.keras.Model) -> str:
    """Mengembalikan ringkasan arsitektur model sebagai string.

    Berguna untuk logging ke file atau dicantumkan di laporan skripsi.

    Args:
        model: Model Keras yang sudah dibangun.

    Returns:
        String ringkasan model (output dari model.summary()).
    """
    # TODO: Gunakan StringIO untuk menangkap output model.summary()
    #       dan kembalikan sebagai string.
    raise NotImplementedError


def save_model_summary(model: tf.keras.Model, filepath: str) -> None:
    """Menyimpan ringkasan arsitektur model ke file teks.

    Args:
        model: Model Keras yang sudah dibangun.
        filepath: Path file tujuan (misal: results/model_summary.txt).
    """
    # TODO: Panggil get_model_summary() dan tulis hasilnya ke file.
    raise NotImplementedError


def count_parameters(model: tf.keras.Model) -> dict[str, int]:
    """Menghitung jumlah parameter model yang trainable dan non-trainable.

    Args:
        model: Model Keras yang sudah dibangun.

    Returns:
        Dict dengan keys 'trainable', 'non_trainable', 'total'.
    """
    # TODO: Gunakan model.trainable_weights dan model.non_trainable_weights
    #       untuk menghitung total parameter.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Main — untuk pengujian cepat arsitektur model
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # TODO: Sesuaikan input_shape setelah sequence_length dan jumlah fitur
    #       dari data aktual diketahui.
    SEQUENCE_LENGTH = 60
    N_FEATURES      = 1       # ubah jika multivariate

    model = build_lstm_model(input_shape=(SEQUENCE_LENGTH, N_FEATURES))
    print(model.summary())
