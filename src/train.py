"""
Modul: train.py
Deskripsi: Pipeline training model LSTM untuk prediksi daya Reaktor Kartini.
           Load data splits → inisialisasi model → training → simpan hasil.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Reproducibility — WAJIB ada di awal script training
# ---------------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------

SPLITS_DIR  = Path("data/splits")
MODELS_DIR  = Path("models")
RESULTS_DIR = Path("results")

EPOCHS          = 100
BATCH_SIZE      = 32
PATIENCE        = 10    # untuk EarlyStopping

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Setup Callbacks
# ---------------------------------------------------------------------------

def get_callbacks(model_checkpoint_path: str | Path) -> list:
    """Membuat list callback standar untuk proses training.

    Callbacks yang digunakan:
    - EarlyStopping: menghentikan training jika val_loss tidak membaik.
    - ModelCheckpoint: menyimpan model terbaik secara otomatis.
    - ReduceLROnPlateau: menurunkan learning rate jika val_loss stagnan.

    Args:
        model_checkpoint_path: Path tujuan penyimpanan model terbaik (.h5).

    Returns:
        List objek callback Keras siap pakai.
    """
    # TODO: Buat dan kembalikan list berisi:
    #   - EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    #   - ModelCheckpoint(model_checkpoint_path, monitor='val_loss', save_best_only=True)
    #   - ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 2. Training
# ---------------------------------------------------------------------------

def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    model_name: str = "lstm_v1",
) -> tf.keras.callbacks.History:
    """Menjalankan proses training model LSTM.

    Args:
        model: Model Keras yang sudah dikompilasi dari model.py.
        X_train: Array input training, shape (n_samples, seq_len, n_features).
        y_train: Array target training, shape (n_samples,).
        X_val: Array input validasi.
        y_val: Array target validasi.
        epochs: Jumlah epoch maksimum training.
        batch_size: Jumlah sampel per batch.
        model_name: Nama untuk file checkpoint (tanpa ekstensi).

    Returns:
        Objek History berisi riwayat loss dan metrik selama training.
    """
    # TODO: Buat direktori MODELS_DIR jika belum ada.
    #       Tentukan path checkpoint: MODELS_DIR / f"{model_name}_best.h5"
    #       Panggil get_callbacks() dengan path tersebut.
    #       Panggil model.fit() dengan semua argumen dan callbacks.
    #       Log epoch terbaik dan val_loss terbaik setelah selesai.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Simpan Hasil Training
# ---------------------------------------------------------------------------

def save_training_history(
    history: tf.keras.callbacks.History,
    output_path: str | Path,
) -> None:
    """Menyimpan riwayat training (loss per epoch) ke file JSON.

    Berguna untuk analisis dan membuat plot loss di luar sesi training.

    Args:
        history: Objek History dari model.fit().
        output_path: Path file JSON tujuan (misal: results/training_history.json).
    """
    # TODO: Konversi history.history ke dict, simpan dengan json.dump().
    raise NotImplementedError


def plot_training_history(
    history: tf.keras.callbacks.History,
    output_path: str | Path,
) -> None:
    """Membuat dan menyimpan plot loss training vs validasi per epoch.

    Args:
        history: Objek History dari model.fit().
        output_path: Path file gambar tujuan (misal: results/plot_loss.png).
    """
    # TODO: Plot history.history['loss'] dan history.history['val_loss'].
    #       Tambahkan label, grid, dan legend yang informatif.
    #       Simpan dengan plt.savefig() dan tutup figure dengan plt.close().
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Main — jalankan full training pipeline
# ---------------------------------------------------------------------------

def run_training_pipeline(model_name: str = "lstm_v1") -> None:
    """Menjalankan seluruh pipeline training dari load data hingga simpan hasil.

    Args:
        model_name: Nama versi model, digunakan untuk penamaan file output.
    """
    # TODO: Implementasikan langkah-langkah berikut:
    #   1. Load splits dari SPLITS_DIR menggunakan preprocessing.load_splits()
    #   2. Build model menggunakan model.build_lstm_model()
    #   3. Panggil train_model()
    #   4. Simpan history dengan save_training_history()
    #   5. Buat plot loss dengan plot_training_history()
    #   6. Log path model terbaik yang tersimpan
    raise NotImplementedError


if __name__ == "__main__":
    run_training_pipeline(model_name="lstm_v1")
