"""
Modul: runtime_env.py
Deskripsi: Utilitas deteksi environment (local/Colab), manajemen path dinamis,
           setup GPU TensorFlow, mixed precision, dan verifikasi setup runtime.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import os
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import mixed_precision

IS_COLAB = "COLAB_GPU" in os.environ
COLAB_BASE_DIR = Path("/content/drive/MyDrive/lstm")


def find_local_project_root(start_path: Path | None = None) -> Path:
    """Menemukan root project lokal dari lokasi file saat ini.

    Args:
        start_path: Path awal untuk memulai pencarian ke parent directory.

    Returns:
        Path root project yang memiliki marker `src/` dan `README.md`.
    """
    current_path = (start_path or Path(__file__).resolve()).resolve()
    for candidate in [current_path.parent, *current_path.parents]:
        if (candidate / "src").exists() and (candidate / "README.md").exists():
            return candidate
    return current_path.parent


BASE_DIR = COLAB_BASE_DIR if IS_COLAB else find_local_project_root()
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
EDA_DIR = RESULT_DIR / "eda"
TRAINING_DIR = RESULT_DIR / "training"


def ensure_directories() -> None:
    """Membuat direktori output standar jika belum tersedia."""
    for directory in (DATA_DIR, PROCESSED_DIR, SPLITS_DIR, MODEL_DIR, RESULT_DIR, EDA_DIR, TRAINING_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def enable_gpu_memory_growth() -> None:
    """Mengaktifkan GPU memory growth TensorFlow untuk mencegah OOM awal."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)


def enable_mixed_precision() -> None:
    """Mengaktifkan mixed precision untuk akselerasi training di GPU."""
    mixed_precision.set_global_policy("mixed_float16")


def verify_setup(max_items: int = 10) -> None:
    """Mencetak ringkasan setup runtime TensorFlow, GPU, dan direktori data/model.

    Args:
        max_items: Maksimum jumlah item file yang ditampilkan dari DATA_DIR.
    """
    print(f"IS_COLAB: {IS_COLAB}")
    print(f"BASE_DIR: {BASE_DIR}")
    print(f"TensorFlow version: {tf.__version__}")

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        gpu_name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "Unknown GPU")
        print(f"GPU available: True")
        print(f"GPU name: {gpu_name}")
    else:
        print("GPU available: False")
        print("GPU name: N/A")

    print(f"DATA_DIR exists: {DATA_DIR.exists()}")
    if DATA_DIR.exists():
        items = sorted(DATA_DIR.iterdir(), key=lambda path: path.name.lower())
        print("DATA_DIR files:")
        for item in items[:max_items]:
            suffix = "/" if item.is_dir() else ""
            print(f"- {item.name}{suffix}")
        if len(items) > max_items:
            print(f"... ({len(items) - max_items} item lainnya)")

    print(f"MODEL_DIR exists: {MODEL_DIR.exists()}")

