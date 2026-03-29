"""
Modul: preprocessing.py
Deskripsi: Preprocessing data historis operasi Reaktor Kartini untuk input model LSTM.
           Mencakup loading, cleaning, normalisasi, pembuatan sequences, dan split data.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------

RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
SPLITS_DIR    = Path("data/splits")

SEQUENCE_LENGTH = 60    # jumlah timestep per input sequence
TEST_SIZE       = 0.2   # proporsi data test
VAL_SIZE        = 0.1   # proporsi data validasi (dari total)
RANDOM_SEED     = 42

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------------------------

def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Memuat data historis mentah dari file CSV ke DataFrame.

    Args:
        filepath: Path ke file data mentah (CSV).

    Returns:
        DataFrame berisi data historis operasi reaktor.

    Raises:
        FileNotFoundError: Jika file tidak ditemukan di path yang diberikan.
        ValueError: Jika file kosong atau format tidak dikenali.
    """
    # TODO: Implementasikan setelah format data dari dosen diketahui.
    # Pertimbangkan:
    #   - Separator CSV (koma atau titik koma)
    #   - Encoding file (UTF-8, latin-1, dll)
    #   - Kolom timestamp dan formatnya (strptime pattern)
    #   - Apakah perlu skip baris header tambahan
    raise NotImplementedError


def inspect_data(df: pd.DataFrame) -> None:
    """Mencetak ringkasan statistik dan info struktur DataFrame.

    Berguna untuk eksplorasi awal setelah data dimuat.

    Args:
        df: DataFrame yang akan diinspeksi.
    """
    # TODO: Tampilkan shape, dtypes, describe(), missing values, dan
    #       nilai min/max untuk kolom daya sebagai sanity check fisika.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data mentah: menangani missing values dan outlier.

    Args:
        df: DataFrame mentah hasil load_raw_data().

    Returns:
        DataFrame yang sudah bersih, siap untuk normalisasi.

    Raises:
        ValueError: Jika kolom target (daya) tidak ditemukan di DataFrame.
    """
    # TODO: Implementasikan langkah-langkah berikut:
    #   1. Pastikan kolom target daya ada
    #   2. Handle missing values (drop, forward-fill, atau interpolasi)
    #   3. Deteksi dan tangani outlier (nilai daya < 0 atau > 100 kW)
    #   4. Parse kolom timestamp menjadi datetime index
    #   5. Sort berdasarkan waktu (ascending)
    #   6. Log jumlah baris yang dihapus
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Normalisasi
# ---------------------------------------------------------------------------

def normalize_data(
    data: np.ndarray,
    scaler: MinMaxScaler | None = None
) -> tuple[np.ndarray, MinMaxScaler]:
    """Menormalisasi data ke rentang [0, 1] menggunakan MinMaxScaler.

    Jika scaler belum ada (training), fit sekaligus transform.
    Jika scaler sudah ada (inference), hanya transform.

    Args:
        data: Array 1D atau 2D berisi nilai yang akan dinormalisasi.
        scaler: Objek MinMaxScaler yang sudah di-fit. None jika training.

    Returns:
        Tuple (data_normalized, scaler) di mana scaler sudah di-fit.
    """
    # TODO: Implementasikan fit_transform (jika scaler None)
    #       atau transform saja (jika scaler sudah ada).
    #       Pastikan reshape data ke (-1, 1) sebelum scaling.
    raise NotImplementedError


def save_scaler(scaler: MinMaxScaler, filepath: str | Path) -> None:
    """Menyimpan objek scaler ke file agar bisa dipakai ulang saat inferensi.

    Args:
        scaler: Objek MinMaxScaler yang sudah di-fit pada data training.
        filepath: Path tujuan penyimpanan (disarankan: data/processed/scaler.pkl).
    """
    # TODO: Simpan menggunakan joblib.dump()
    raise NotImplementedError


def load_scaler(filepath: str | Path) -> MinMaxScaler:
    """Memuat objek scaler dari file.

    Args:
        filepath: Path ke file scaler yang tersimpan.

    Returns:
        Objek MinMaxScaler yang sudah di-fit.
    """
    # TODO: Load menggunakan joblib.load()
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 4. Pembuatan Sequences (Sliding Window)
# ---------------------------------------------------------------------------

def create_sequences(
    data: np.ndarray,
    seq_len: int = SEQUENCE_LENGTH
) -> tuple[np.ndarray, np.ndarray]:
    """Membuat pasangan (X, y) dari data time series menggunakan sliding window.

    Setiap X[i] adalah window seq_len timestep, dan y[i] adalah nilai
    satu timestep berikutnya (target prediksi daya).

    Contoh (seq_len=3):
        data = [1, 2, 3, 4, 5]
        X = [[1,2,3], [2,3,4]]
        y = [4, 5]

    Args:
        data: Array 1D hasil normalisasi dengan panjang >= seq_len + 1.
        seq_len: Jumlah timestep per input sequence.

    Returns:
        Tuple (X, y):
            X shape: (n_samples, seq_len, 1)
            y shape: (n_samples,)

    Raises:
        ValueError: Jika panjang data kurang dari seq_len + 1.
    """
    # TODO: Implementasikan sliding window loop.
    #       Reshape X ke (n_samples, seq_len, 1) untuk input LSTM.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 5. Split Data
# ---------------------------------------------------------------------------

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_SEED
) -> dict[str, np.ndarray]:
    """Membagi data menjadi set training, validasi, dan test.

    Split dilakukan secara berurutan (tanpa shuffle) untuk menjaga
    urutan temporal data time series.

    Args:
        X: Array input sequences dengan shape (n_samples, seq_len, 1).
        y: Array target dengan shape (n_samples,).
        test_size: Proporsi data test dari total (default 0.2 = 20%).
        val_size: Proporsi data validasi dari total (default 0.1 = 10%).
        random_state: Seed untuk reproducibility.

    Returns:
        Dict dengan keys: 'X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test'.
    """
    # TODO: Gunakan split berurutan (bukan random shuffle) karena data time series.
    #       Hitung indeks cut-off untuk train/val/test.
    #       Log jumlah sampel di setiap split.
    raise NotImplementedError


def save_splits(splits: dict[str, np.ndarray], output_dir: str | Path) -> None:
    """Menyimpan semua array hasil split ke direktori output sebagai file .npy.

    Args:
        splits: Dict hasil split_data() berisi X_train, X_val, X_test, dll.
        output_dir: Direktori tujuan (default: data/splits/).
    """
    # TODO: Buat direktori jika belum ada.
    #       Simpan setiap array dengan np.save().
    #       Log path file yang disimpan.
    raise NotImplementedError


def load_splits(input_dir: str | Path) -> dict[str, np.ndarray]:
    """Memuat semua array split dari direktori ke dalam dict.

    Args:
        input_dir: Direktori tempat file .npy tersimpan.

    Returns:
        Dict dengan keys: 'X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test'.
    """
    # TODO: Load semua file .npy dari direktori menggunakan np.load().
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Main — jalankan full pipeline preprocessing
# ---------------------------------------------------------------------------

def run_preprocessing_pipeline(raw_filepath: str | Path) -> None:
    """Menjalankan seluruh pipeline preprocessing dari raw data hingga splits tersimpan.

    Args:
        raw_filepath: Path ke file data mentah di data/raw/.
    """
    # TODO: Panggil semua fungsi di atas secara berurutan:
    #       load → inspect → clean → normalize → create_sequences → split → save
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: Ganti dengan nama file data aktual setelah tersedia
    run_preprocessing_pipeline(RAW_DIR / "data_operasi.csv")
