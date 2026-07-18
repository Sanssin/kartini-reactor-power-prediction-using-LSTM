"""
Modul: train.py
Deskripsi: Pipeline training model LSTM untuk prediksi daya Reaktor Kartini.
           Load data splits → inisialisasi model → training → simpan hasil.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
import random
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from model import build_lstm_model
from preprocessing import load_splits, load_scaler, TARGET_SCALER_PATH
from runtime_env import (
    BASE_DIR,
    DATA_DIR,
    IS_COLAB,
    MODEL_DIR,
    TRAINING_DIR,
    SPLITS_DIR,
    enable_gpu_memory_growth,
    enable_mixed_precision,
    ensure_directories,
    verify_setup,
)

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

# --- SETELAN EPOCH & PATIENCE ---
# Untuk training cepat (100 Epoch):
#   - EPOCHS = 100
#   - PATIENCE = 30
# Untuk training mendalam (1000 Epoch):
#   - EPOCHS = 1000
#   - PATIENCE = 50 s.d 80
EPOCHS          = 1000
BATCH_SIZE      = 64
PATIENCE        = 50    # untuk EarlyStopping


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Setup Callbacks
# ---------------------------------------------------------------------------

def get_callbacks(model_checkpoint_path: str | Path) -> list[tf.keras.callbacks.Callback]:
    """Membuat list callback standar untuk proses training.

    Callbacks yang digunakan:
    - EarlyStopping: menghentikan training jika val_loss tidak membaik.
    - ModelCheckpoint: menyimpan model terbaik secara otomatis.
    - ReduceLROnPlateau: menurunkan learning rate jika val_loss stagnan.

    Args:
        model_checkpoint_path: Path tujuan penyimpanan model terbaik (.keras).

    Returns:
        List objek callback Keras siap pakai.
    """
    checkpoint_path = Path(model_checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            # --- SETELAN LR PATIENCE ---
            # Setel ke 15 untuk 100 Epoch.
            # Setel ke 20 s.d 25 untuk 1000 Epoch.
            patience=25,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    return callbacks


# ---------------------------------------------------------------------------
# 2. Training
# ---------------------------------------------------------------------------

def compute_sample_weights(y_train_unscaled: np.ndarray) -> np.ndarray:
    """Menghitung sample weight berdasarkan magnitude |Δpower|.

    Bobot didesain untuk mengkompensasi IMBALANCE pada distribusi Δpower:
    ~55% sampel memiliki |Δpower| ≤ 0.1 kW (stabil / tidak berubah),
    sedangkan momen transisi penting (rod diangkat/diturunkan) hanya
    2-3% sampel. Tanpa weighting, model cenderung memprediksi Δpower=0.

    Region magnitude |Δpower|:
      stabil      (|Δ| ≤ 0.1 kW) : dominan   ~55% → bobot referensi 1.0
      kecil    (0.1 – 0.5 kW)  : cukup sering ~34% → bobot proporsional
      sedang   (0.5 – 2.0 kW)  : jarang     ~10% → bobot proporsional
      besar    (2.0 – 10.0 kW) : sangat jarang ~2% → bobot tinggi
      ekstrem       (> 10 kW)  : sangat langka  → bobot max (WEIGHT_CAP)

    Bobot dihitung secara otomatis via inverse frequency, di-clip
    pada WEIGHT_CAP:1 agar tidak terlalu ekstrem.
    """
    WEIGHT_CAP = 10.0

    n_total  = len(y_train_unscaled)
    abs_delta = np.abs(y_train_unscaled)

    regions = [
        ("stabil     |Δ| ≤ 0.1 kW",  abs_delta <= 0.1),
        ("kecil   0.1–0.5 kW",       (abs_delta >  0.1) & (abs_delta <= 0.5)),
        ("sedang  0.5–2.0 kW",       (abs_delta >  0.5) & (abs_delta <= 2.0)),
        ("besar   2.0–10.0 kW",      (abs_delta >  2.0) & (abs_delta <= 10.0)),
        ("ekstrem      > 10 kW",      abs_delta >  10.0),
    ]

    # Hitung frekuensi per region
    counts = {label: int(mask.sum()) for label, mask in regions}

    # Referensi = region paling dominan (stabil)
    ref_label = "stabil     |Δ| ≤ 0.1 kW"
    ref_count = counts[ref_label]
    if ref_count == 0:
        ref_count = max(counts.values())

    weights = np.ones(n_total, dtype=float)
    logger.info("Sample weights per |Δpower| region:")
    logger.info("  %-30s %8s  %8s  %8s", "Region", "Count", "Freq%", "Weight")
    for label, mask in regions:
        count = counts[label]
        if count == 0:
            logger.info("  %-30s %8d  %7.2f%%  %8s", label, 0, 0.0, "(skip)")
            continue
        raw_weight    = ref_count / count
        clipped_weight = float(min(raw_weight, WEIGHT_CAP))
        weights[mask] = clipped_weight
        freq_pct = count / n_total * 100
        logger.info("  %-30s %8d  %7.2f%%  %8.2f", label, count, freq_pct, clipped_weight)

    return weights


def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    model_name: str = "neutron",
    sample_weight: np.ndarray | None = None,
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
        sample_weight: Bobot tiap sampel untuk fungsi loss.

    Returns:
        Objek History berisi riwayat loss dan metrik selama training.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = MODEL_DIR / f"{model_name}_best.keras"
    callbacks = get_callbacks(checkpoint_path)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        sample_weight=sample_weight,
        verbose=1,
    )

    val_losses = history.history.get("val_loss", [])
    if val_losses:
        best_epoch = int(np.argmin(val_losses)) + 1
        best_val_loss = float(np.min(val_losses))
        logger.info("Training selesai. Epoch terbaik: %s, val_loss terbaik: %.6f", best_epoch, best_val_loss)

    logger.info("Model terbaik tersimpan di: %s", checkpoint_path)
    return history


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
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(history.history, file, indent=4)

    logger.info("Riwayat training tersimpan: %s", output_file)


def plot_training_history(
    history: tf.keras.callbacks.History,
    output_path: str | Path,
) -> None:
    """Membuat dan menyimpan plot loss training vs validasi per epoch.

    Args:
        history: Objek History dari model.fit().
        output_path: Path file gambar tujuan (misal: results/plot_loss.png).
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    train_loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    if not train_loss or not val_loss:
        raise ValueError("History tidak memiliki data loss/val_loss untuk dipplot.")

    plt.figure(figsize=(10, 5))
    plt.plot(train_loss, label="Train Loss", linewidth=1.5)
    plt.plot(val_loss, label="Validation Loss", linewidth=1.5)
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    logger.info("Plot loss tersimpan: %s", output_file)


# ---------------------------------------------------------------------------
# Main — jalankan full training pipeline
# ---------------------------------------------------------------------------

def run_training_pipeline(model_name: str = "neutron") -> None:
    """Menjalankan seluruh pipeline training dari load data hingga simpan hasil.

    Args:
        model_name: Nama versi model, digunakan untuk penamaan file output.
    """
    logger.info("=== Memulai pipeline training: %s ===", model_name)
    ensure_directories()
    enable_gpu_memory_growth()
    enable_mixed_precision()
    verify_setup()
    # Pastikan direktori output ada
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_splits(SPLITS_DIR)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    input_shape = (X_train.shape[1], X_train.shape[2])

    # Hitung sample weights dari y_train sebelum scaling
    target_scaler = load_scaler(TARGET_SCALER_PATH)
    y_train_unscaled = target_scaler.inverse_transform(y_train.reshape(-1, 1)).reshape(-1)
    sample_weights = compute_sample_weights(y_train_unscaled)

    model = build_lstm_model(input_shape=input_shape)
    total_params = model.count_params()
    logger.info(
        "Parameter model: total=%s",
        total_params,
    )

    history = train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        model_name=model_name,
        sample_weight=sample_weights,
    )

    history_path = TRAINING_DIR / f"{model_name}_training_history.json"
    plot_path = TRAINING_DIR / f"{model_name}_loss_curve.png"
    summary_path = TRAINING_DIR / f"{model_name}_model_summary.txt"
    save_training_history(history, history_path)
    plot_training_history(history, plot_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda x: f.write(x + "\n"))

    logger.info("Model terbaik tersedia di: %s", MODEL_DIR / f"{model_name}_best.keras")
    logger.info("=== Pipeline training selesai ===")


if __name__ == "__main__":
    run_training_pipeline(model_name="neutron_empirical_rod_100")
