"""
Modul: model.py
Deskripsi: Definisi arsitektur model LSTM untuk prediksi daya Reaktor Kartini.
           Semua hyperparameter dapat dikonfigurasi melalui argumen fungsi.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

from io import StringIO
import logging
from pathlib import Path

import tensorflow as tf

from runtime_env import (
    BASE_DIR,
    DATA_DIR,
    IS_COLAB,
    MODEL_DIR,
    RESULT_DIR,
    enable_gpu_memory_growth,
    ensure_directories,
    verify_setup,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konfigurasi default (dapat di-override saat memanggil fungsi)
# ---------------------------------------------------------------------------

DEFAULT_LSTM_UNITS    = [128, 64]   # jumlah unit per layer LSTM
DEFAULT_DROPOUT_RATE  = 0.1
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_LOSS          = "mse"       # MSE loss untuk akurasi lebih tajam
DEFAULT_L2_REG        = 1e-4       # Regularisasi untuk mencegah overfitting


# ---------------------------------------------------------------------------
# 1. Arsitektur Utama
# ---------------------------------------------------------------------------

def build_lstm_model(
    input_shape: tuple,
    lstm_units: list[int] = DEFAULT_LSTM_UNITS,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    loss: str = DEFAULT_LOSS,
    l2_reg: float = DEFAULT_L2_REG,
) -> tf.keras.Model:
    """Membangun dan mengompilasi model LSTM bertumpuk dengan LayerNormalization.

    Arsitektur: Input → [LSTM → LayerNorm → Dropout] × N → Dense(1)

    LayerNormalization lebih stabil untuk RNN/LSTM dibandingkan BatchNormalization
    karena normalisasi dilakukan per timestep, tidak bergantung pada ukuran batch.

    Args:
        input_shape: Tuple (seq_len, n_features), misal (150, 6).
        lstm_units: List jumlah unit untuk setiap layer LSTM.
        dropout_rate: Proporsi neuron yang di-dropout setelah tiap LSTM layer.
        learning_rate: Learning rate untuk optimizer Adam.
        loss: Fungsi loss ('mse', 'mae', 'huber', dll).
        l2_reg: Koefisien regularisasi L2 untuk kernel setiap LSTM layer.

    Returns:
        Model Keras yang sudah dikompilasi, siap untuk training.
    """
    if not lstm_units:
        raise ValueError("lstm_units tidak boleh kosong.")

    model = tf.keras.Sequential(name="lstm_layernorm_regression")
    for index, units in enumerate(lstm_units):
        if units <= 0:
            raise ValueError(f"Unit LSTM harus > 0. Diterima: {units}")

        return_sequences = index < len(lstm_units) - 1
        if index == 0:
            model.add(
                tf.keras.layers.LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    input_shape=input_shape,
                    kernel_regularizer=tf.keras.regularizers.L2(l2_reg),
                )
            )
        else:
            model.add(
                tf.keras.layers.LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    kernel_regularizer=tf.keras.regularizers.L2(l2_reg),
                )
            )
        model.add(tf.keras.layers.LayerNormalization())
        model.add(tf.keras.layers.Dropout(dropout_rate))

    model.add(tf.keras.layers.Dense(1, name="power_output"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["mae"],
    )
    logger.info("Model berhasil dibangun (LayerNorm, L2=%.1e).", l2_reg)
    logger.info("Ringkasan model:\n%s", get_model_summary(model))
    return model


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
    buffer = StringIO()

    def write_line(line: str) -> None:
        buffer.write(f"{line}\n")

    model.summary(print_fn=write_line)
    return buffer.getvalue()


def save_model_summary(model: tf.keras.Model, filepath: str | Path) -> None:
    """Menyimpan ringkasan arsitektur model ke file teks.

    Args:
        model: Model Keras yang sudah dibangun.
        filepath: Path file tujuan (misal: results/model_summary.txt).
    """
    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(get_model_summary(model), encoding="utf-8")
    logger.info("Ringkasan model tersimpan: %s", output_path)


def count_parameters(model: tf.keras.Model) -> dict[str, int]:
    """Menghitung jumlah parameter model yang trainable dan non-trainable.

    Args:
        model: Model Keras yang sudah dibangun.

    Returns:
        Dict dengan keys 'trainable', 'non_trainable', 'total'.
    """
    trainable = int(sum(tf.keras.backend.count_params(weight) for weight in model.trainable_weights))
    non_trainable = int(
        sum(tf.keras.backend.count_params(weight) for weight in model.non_trainable_weights)
    )
    return {
        "trainable": trainable,
        "non_trainable": non_trainable,
        "total": trainable + non_trainable,
    }


# ---------------------------------------------------------------------------
# Main — untuk pengujian cepat arsitektur model
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ensure_directories()
    enable_gpu_memory_growth()
    verify_setup()

    # Sesuaikan dengan preprocessing.SEQUENCE_LENGTH dan jumlah fitur baru
    SEQUENCE_LENGTH = 90   # 90 timestep × 2s = 3 menit konteks
    N_FEATURES      = 5    # [comp_rod, reg_rod, delta_comp, delta_reg, power_lag]
                           # fuel_temp_c dihapus (dependent variable)

    model = build_lstm_model(input_shape=(SEQUENCE_LENGTH, N_FEATURES))
    print(model.summary())
