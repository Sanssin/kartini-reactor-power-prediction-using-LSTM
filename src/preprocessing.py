"""
Modul: preprocessing.py
Deskripsi: Preprocessing data historis operasi Reaktor Kartini untuk input model LSTM.
           Mencakup loading, cleaning, differencing, normalisasi, pembuatan sequences,
           dan split data. Seluruh operasi dilakukan per sesi operasi karena data
           tidak kontinu (reaktor riset, bukan reaktor daya).
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from runtime_env import (
    BASE_DIR,
    DATA_DIR,
    IS_COLAB,
    MODEL_DIR,
    PROCESSED_DIR,
    RESULT_DIR,
    SPLITS_DIR,
    ensure_directories,
    verify_setup,
)

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------

TARGET_SCALER_PATH = PROCESSED_DIR / "target_scaler.pkl"
FEATURE_SCALER_PATH = PROCESSED_DIR / "feature_scaler.pkl"

TARGET_COL  = "power_np1000_kw"
SESSION_COL = "session_id"
TIME_COL    = "timestamp"
POWER_MIN_KW = 5.0  # Threshold daya minimum operasional (kW)

# Batas fisika Reaktor Kartini (TRIGA Mark II)
# PHYSICAL_MAX_KW  = kapasitas desain reaktor, bukan batas operasional
# OPERATIONAL_MAX  = batas operasi administratif saat ini (lisensi BRIN)
# Nilai > OPERATIONAL_MAX tapi <= PHYSICAL_MAX_KW adalah VALID, bukan error sensor
PHYSICAL_MIN_KW = 0      # daya tidak mungkin negatif
PHYSICAL_MAX_KW = 250    # kapasitas desain TRIGA Mark II Kartini
OPERATIONAL_MAX = 100    # batas operasi administratif saat ini

# Hyperparameter preprocessing
# SEQUENCE_LENGTH: jumlah timestep per input window LSTM.
# Nilai sementara — harus diperbarui dari hasil ACF/PACF Δdaya di EDA
# Fase B (notebook 01_explorasi_data.ipynb, setelah resampling ke 2s).
# Jangan gunakan hasil cross-correlation data mentah karena interval
# sampling tidak seragam (std ~77 detik) sehingga lag=0 tidak valid.
SEQUENCE_LENGTH     = 150    # sebelumnya 60 (berdasarkan ACF/PACF EDA)
RESAMPLE_FREQ       = "2s"  # Interval resampling 2 detik
GAP_THRESHOLD       = pd.Timedelta(minutes=30)  # Pecah sesi jika gap > 30 menit
ZERO_POWER_CONTEXT  = 10    # Baris zero-power yang disisakan di awal (sebelum daya naik)
                            # dan di akhir (setelah daya turun) setiap sub-sesi.
                            # Nilai 10 × 2s = 20 detik konteks, cukup untuk mencakup
                            # jeda ~30 detik antara gerakan rod pertama dan respons daya.
MIN_SESSION_ROWS    = 155    # sebelumnya 63 (harus > SEQUENCE_LENGTH + buffer)
DELTA_CLIP_BOUND    = 1.0    # batas maksimum laju perubahan rod (pct/2s)
TEST_SIZE           = 0.2   # proporsi sesi untuk test
VAL_SIZE            = 0.1   # proporsi sesi untuk validasi
RANDOM_SEED         = 42

# Kolom fitur dan target (hasil merge script)
FEATURE_COLS = [
    "compensation_rod_pct",
    "regulator_rod_pct",
    "delta_comp_rod",
    "delta_reg_rod",
    "fuel_temp_c",
]

RAW_LOAD_COLS = [
    "safety_rod_pct",
    "compensation_rod_pct",
    "regulator_rod_pct",
    "fuel_temp_c",
    "power_np1000_kw",
    "session_id",
    "timestamp",
]

# Konstanta indeks kolom untuk scaling
IDX_ROD_COLS   = [0, 1]   # comp_rod, reg_rod
IDX_DELTA_COLS = [2, 3]   # delta_comp_rod, delta_reg_rod
IDX_TEMP_COL   = [4]      # fuel_temp_c
# target (power_np1000_kw) selalu kolom terakhir (indeks -1)

# File metadata hasil EDA
ELIGIBLE_SESSIONS_PATH = BASE_DIR / "notebooks" / "results" / "eda_eligible_sessions.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------------------------

def load_merged_data(filepath: str | Path) -> pd.DataFrame:
    """Memuat data gabungan hasil merge script dari file CSV.

    File yang dimuat adalah merged_kartini.csv — hasil penggabungan 370 file
    sesi operasi harian. Setiap sesi diidentifikasi oleh kolom session_id.
    Data sudah dalam format bersih dengan nama kolom standar.

    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {filepath}")

    required_cols = RAW_LOAD_COLS
    df = pd.read_csv(filepath, parse_dates=[TIME_COL])

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_cols}")

    df = df.sort_values([SESSION_COL, TIME_COL]).reset_index(drop=True)

    if df[TIME_COL].isna().any():
        bad_rows = int(df[TIME_COL].isna().sum())
        logger.warning("Ditemukan %s baris dengan timestamp tidak valid; dibuang.", bad_rows)
        df = df.dropna(subset=[TIME_COL]).reset_index(drop=True)

    logger.info("Data dimuat: %s baris, %s sesi unik.", len(df), df[SESSION_COL].nunique())
    return df


def filter_operational_power(
    df: pd.DataFrame,
    min_power_kw: float = POWER_MIN_KW,
) -> pd.DataFrame:
    """Memfilter baris daya di bawah threshold operasional.
    Memastikan model hanya dilatih pada kondisi reaktor bertenaga
    (powered operation). Baris dengan daya < min_power_kw dibuang,
    termasuk timestep nol-daya saat startup sebelum reaktor bertenaga.
    Args:
        df: DataFrame hasil load_merged_data.
        min_power_kw: Threshold daya minimum dalam kW 
                      (default: POWER_MIN_KW).
    Returns:
        DataFrame hanya berisi baris dengan power >= min_power_kw.
    """
    rows_before = len(df)
    df = df[df[TARGET_COL] >= min_power_kw].reset_index(drop=True)
    rows_dropped = rows_before - len(df)
    logger.info(
        "Filter power minimum %.1f kW: %s baris dibuang, "
        "%s baris tersisa, %s sesi aktif.",
        min_power_kw,
        rows_dropped,
        len(df),
        df[SESSION_COL].nunique(),
    )
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Mencetak ringkasan statistik dan info struktur DataFrame.

    Args:
        df: DataFrame hasil load_merged_data().
    """
    logger.info("Shape data: %s", df.shape)
    logger.info("Jumlah sesi unik: %s", df[SESSION_COL].nunique())
    logger.info("Rentang waktu: %s → %s", df[TIME_COL].min(), df[TIME_COL].max())

    missing_values = df.isna().sum()
    if missing_values.any():
        logger.info("Missing values per kolom:\n%s", missing_values[missing_values > 0].to_string())
    else:
        logger.info("Tidak ada missing values.")

    logger.info("Dtypes:\n%s", df.dtypes.to_string())
    
    # Gunakan fitur numerik yang tersedia saat load untuk statistik
    load_features = [c for c in RAW_LOAD_COLS if c not in [SESSION_COL, TIME_COL]]
    logger.info("Statistik deskriptif:\n%s", df[load_features].describe().to_string())

    below_min = int((df[TARGET_COL] < PHYSICAL_MIN_KW).sum())
    above_physical_max = int((df[TARGET_COL] > PHYSICAL_MAX_KW).sum())
    above_operational_max = int(
        ((df[TARGET_COL] > OPERATIONAL_MAX) & (df[TARGET_COL] <= PHYSICAL_MAX_KW)).sum()
    )

    logger.info("Sanity check daya < 0 kW: %s baris", below_min)
    logger.info("Sanity check daya > 250 kW: %s baris", above_physical_max)
    logger.info("Daya valid di atas 100 kW sampai 250 kW: %s baris", above_operational_max)


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------

def _split_session_by_gap(session_df: pd.DataFrame) -> list[pd.DataFrame]:
    """Memecah satu sesi menjadi beberapa sub-sesi jika terdapat gap waktu > GAP_THRESHOLD."""
    session_df = session_df.sort_values(TIME_COL)
    time_diffs = session_df[TIME_COL].diff()
    gap_masks = time_diffs > GAP_THRESHOLD
    
    if not gap_masks.any():
        return [session_df]
    
    # Buat marker grup baru setiap kali gap terlampaui
    group_ids = gap_masks.cumsum()
    sub_sessions = [group for _, group in session_df.groupby(group_ids)]
    return sub_sessions


def _process_sub_session(df: pd.DataFrame, session_id: str, sub_idx: int) -> pd.DataFrame | None:
    """Resampling, interpolasi, dan trimming zero-power untuk satu sub-sesi.

    Urutan operasi:
        A. Resample ke interval seragam (RESAMPLE_FREQ) + interpolasi linear.
           Tanpa resampling, interval yang tidak seragam (std ~77 detik pada
           data mentah) membuat ACF/PACF dan sequence window tidak valid.
        B. Trim prefix zero-power: sisakan ZERO_POWER_CONTEXT baris sebelum
           daya mulai naik. Ini mencakup jeda ~30 detik antara gerakan rod
           pertama dan respons daya yang mulai terukur.
        C. Trim suffix zero-power: sisakan ZERO_POWER_CONTEXT baris setelah
           daya terakhir kali aktif. Baris zero ini muncul karena safety rod
           belum dijatuhkan, tetapi reaktor sudah tidak menghasilkan daya.
           Sisakan 10 baris sebagai konteks simetris dengan prefix.
        D. Validasi panjang minimum setelah kedua trimming dan update session_id.

    Catatan: model digunakan saat operasi normal (bukan saat startup/shutdown),
    namun data startup dimasukkan ke training karena menunjukkan respons
    daya terhadap perubahan rod paling jelas.
    """
    if len(df) < 2:
        return None

    # A. Resampling & Interpolasi Linear
    # Hanya resample kolom numerik (fitur & target) yang tersedia saat load
    cols_to_resample = [c for c in RAW_LOAD_COLS if c not in [SESSION_COL, TIME_COL]]
    df_resampled = df.set_index(TIME_COL)[cols_to_resample].resample(RESAMPLE_FREQ).mean()
    df_resampled[cols_to_resample] = df_resampled[cols_to_resample].interpolate(method="linear")
    df = df_resampled.dropna().reset_index()

    if len(df) < MIN_SESSION_ROWS:
        return None

    # B. Trim prefix zero-power (startup)
    # Cari indeks pertama di mana daya > 0.1 kW.
    # Sisakan ZERO_POWER_CONTEXT baris sebelumnya agar model belajar
    # konteks temporal jeda ~30 detik sebelum daya mulai naik.
    active_mask = df[TARGET_COL] > 0.1
    if not active_mask.any():
        return None

    first_active = df.index[active_mask][0]
    start_trim = max(0, first_active - ZERO_POWER_CONTEXT)
    df = df.iloc[start_trim:].reset_index(drop=True)

    # C. Trim suffix zero-power (post-operasi)
    # Setelah trim prefix, cari indeks terakhir daya masih aktif.
    # Sisakan ZERO_POWER_CONTEXT baris sesudahnya (simetris dengan prefix) —
    # konteks ini menunjukkan pola daya menuju nol sebelum shutdown penuh.
    # Baris setelah ZERO_POWER_CONTEXT terakhir dibuang karena sudah
    # bukan bagian dari dinamika operasional yang relevan.
    active_mask_post = df[TARGET_COL] > 0.1
    if not active_mask_post.any():
        return None

    last_active = df.index[active_mask_post][-1]
    end_trim = min(len(df), last_active + 1 + ZERO_POWER_CONTEXT)
    df = df.iloc[:end_trim].reset_index(drop=True)

    # Validasi panjang minimum setelah kedua trimming
    if len(df) < MIN_SESSION_ROWS:
        return None

    # D. Update Session ID
    df[SESSION_COL] = f"{session_id}_sub{sub_idx}"
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data: filter EDA, splitting gap, resampling, dan trimming.
    """
    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target tidak ditemukan: {TARGET_COL}")

    # 1. Filter Sesi Valid (Berdasarkan EDA)
    if ELIGIBLE_SESSIONS_PATH.exists():
        eligible_df = pd.read_csv(ELIGIBLE_SESSIONS_PATH)
        # Ambil session_id yang memiliki cukup_untuk_lstm == True
        valid_sessions = eligible_df[eligible_df["cukup_untuk_lstm"] == True][SESSION_COL].unique()
        df = df[df[SESSION_COL].isin(valid_sessions)].copy()
        logger.info("Filter EDA: %s sesi dipertahankan.", df[SESSION_COL].nunique())
    else:
        logger.warning("File %s tidak ditemukan, filter EDA dilewati.", ELIGIBLE_SESSIONS_PATH)

    rows_before = len(df)
    sessions_before = df[SESSION_COL].nunique()

    # 2. Proses Per Sesi (Split -> Resample -> Trim)
    processed_dfs = []
    for session_id, session_group in df.groupby(SESSION_COL):
        # A. Split jika ada gap > 30 menit
        sub_sessions = _split_session_by_gap(session_group)
        
        for i, sub_df in enumerate(sub_sessions):
            # B. Resample & Trim
            clean_sub = _process_sub_session(sub_df, str(session_id), i)
            if clean_sub is not None:
                processed_dfs.append(clean_sub)

    if not processed_dfs:
        raise ValueError("Tidak ada data yang tersisa setelah proses cleaning/resampling.")

    new_df = pd.concat(processed_dfs, ignore_index=True)
    
    logger.info(
        "Cleaning & Resampling selesai: %s -> %s baris, %s -> %s sub-sesi.",
        rows_before, len(new_df), sessions_before, new_df[SESSION_COL].nunique()
    )
    return new_df


# ---------------------------------------------------------------------------
# 3. Differencing Per Sesi
# ---------------------------------------------------------------------------

def inverse_differencing(
    last_known_value: float,
    diff_predictions: np.ndarray
) -> np.ndarray:
    """Merekonstruksi nilai daya absolut dari hasil prediksi differenced.

    Karena model memprediksi Δdaya (perubahan), fungsi ini mengembalikan
    prediksi ke skala daya absolut (kW) menggunakan cumulative sum.

    Args:
        last_known_value: Nilai daya aktual terakhir yang diketahui sebelum
                          sequence prediksi dimulai (dalam kW, skala asli).
        diff_predictions: Array prediksi Δdaya dari model LSTM,
                          shape (n_steps,).

    Returns:
        Array nilai daya absolut hasil rekonstruksi, shape (n_steps,).

    Example:
        last_known = 50.0  # kW
        preds_diff = [2.0, -1.0, 0.5]
        hasil      = [52.0, 51.0, 51.5]  # kW
    """
    diff_predictions = np.asarray(diff_predictions, dtype=float)
    return last_known_value + np.cumsum(diff_predictions)


# ---------------------------------------------------------------------------
# 4. Normalisasi Per Sesi
# ---------------------------------------------------------------------------

def normalize_session(
    data: np.ndarray,
    scaler: MinMaxScaler | StandardScaler | None = None,
) -> tuple[np.ndarray, MinMaxScaler | StandardScaler]:
    """Menormalisasi data satu sesi ke rentang standar menggunakan Scaler.

    Normalisasi dilakukan per sesi untuk menangani perbedaan skala antar sesi.
    Saat training: fit scaler pada data sesi tersebut lalu transform.
    Saat inference: hanya transform menggunakan scaler yang sudah di-fit.

    Args:
        data: Array 2D shape (n_timesteps, n_features) untuk satu sesi.
              Kolom urutan: FEATURE_COLS + ['power_np1000_kw'] atau TARGET_COL.
        scaler: Scaler yang sudah di-fit. None jika training (fit baru).

    Returns:
        Tuple (data_normalized, scaler) di mana scaler sudah di-fit.
    """
    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError("data harus berupa array 2D dengan shape (n_timesteps, n_features)")

    if scaler is None:
        scaler = MinMaxScaler()
        data_normalized = scaler.fit_transform(data)
    else:
        data_normalized = scaler.transform(data)

    return data_normalized, scaler


def save_scaler(scaler: MinMaxScaler | StandardScaler, filepath: str | Path) -> None:
    """Menyimpan objek scaler ke file untuk dipakai ulang saat inferensi.

    Args:
        scaler: Objek Scaler yang sudah di-fit pada data training.
        filepath: Path tujuan penyimpanan (disarankan: data/processed/scaler.pkl).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, filepath)
    logger.info("Scaler tersimpan: %s", filepath)


def load_scaler(filepath: str | Path) -> MinMaxScaler | StandardScaler:
    """Memuat objek scaler dari file.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Scaler tidak ditemukan: {filepath}")
    return joblib.load(filepath)


# ---------------------------------------------------------------------------
# 5. Pembuatan Sequences Per Sesi (Sliding Window)
# ---------------------------------------------------------------------------

def compute_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung fitur delta rod (laju perubahan) per sesi.
    Delta dihitung sebagai selisih 1 langkah (2 detik pada sampling 2s).
    Nilai di-clip ke [-DELTA_CLIP_BOUND, DELTA_CLIP_BOUND] sebelum scaling.
    Baris pertama setiap sesi akan bernilai 0 (tidak ada riwayat sebelumnya).
    """
    df = df.copy()
    df["delta_comp_rod"] = (
        df.groupby(SESSION_COL)["compensation_rod_pct"]
        .diff(periods=1)
        .fillna(0)
        .clip(-DELTA_CLIP_BOUND, DELTA_CLIP_BOUND)
    )
    df["delta_reg_rod"] = (
        df.groupby(SESSION_COL)["regulator_rod_pct"]
        .diff(periods=1)
        .fillna(0)
        .clip(-DELTA_CLIP_BOUND, DELTA_CLIP_BOUND)
    )
    return df


def create_sequences_for_session(
    data: np.ndarray,
    seq_len: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Membuat pasangan (X, y) dari data satu sesi menggunakan sliding window.

    Penyelarasan Waktu (Time-Alignment):
    - Fitur Batang Kendali: Menggunakan posisi saat ini (t-seq_len+1 s/d t)
    - Fitur Power Diff: Menggunakan histori perubahan (t-seq_len s/d t-1)
    - Target: Perubahan daya saat ini (t)

    Hal ini memungkinkan model mempelajari dampak langsung aksi batang kendali
    terhadap perubahan daya pada timestep yang sama.

    Args:
        data: Array 2D shape (n_timesteps, 3). Kolom: [comp_rod, reg_rod, power_np1000_kw].
        seq_len: Jumlah timestep per input sequence.

    Returns:
        Tuple (X, y):
            X shape: (n_samples, seq_len, 3)
            y shape: (n_samples,)
    """
    n_timesteps = len(data)
    # Butuh minimal seq_len + 1 baris untuk menyelaraskan rods(t) dengan power(t)
    if n_timesteps <= seq_len:
        logger.warning(
            "Sesi terlalu pendek: %s baris <= seq_len %s, dilewati.",
            n_timesteps,
            seq_len,
        )
        n_features = data.shape[1] if data.ndim == 2 else 0
        empty_X = np.empty((0, seq_len, n_features), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.float32)
        return empty_X, empty_y

    X, y = [], []
    # Loop hingga n_timesteps - seq_len agar data[index + seq_len] (waktu t) tersedia
    for index in range(n_timesteps - seq_len):
        sequence = data[index : index + seq_len, :]
        target   = data[index + seq_len, -1]
        X.append(sequence)
        y.append(target)

    return np.asarray(X), np.asarray(y)


def create_all_sequences(
    df: pd.DataFrame,
    seq_len: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Membuat sequences dari seluruh sesi operasi secara terpisah lalu digabungkan.

    Setiap sesi diproses secara independen dengan create_sequences_for_session()
    untuk mencegah window melintasi batas antar sesi yang tidak kontinu.

    Args:
        df: DataFrame hasil filter_operational_power() and clean_data(),
        berisi kolom power_np1000_kw dalam skala asli (kW).
        seq_len: Jumlah timestep per sequence.

    Returns:
        Tuple (X_all, y_all) gabungan dari seluruh sesi:
            X_all shape: (total_samples, seq_len, n_features)
            y_all shape: (total_samples,)
    """
    all_X: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    input_cols = FEATURE_COLS + [TARGET_COL]

    for session_id, group in df.groupby(SESSION_COL):
        session_data = group[input_cols].to_numpy(dtype=np.float32)
        X_session, y_session = create_sequences_for_session(session_data, seq_len)
        if len(X_session) == 0 or len(y_session) == 0:
            logger.info("Sesi %s dilewati karena tidak cukup panjang.", session_id)
            continue
        all_X.append(X_session)
        all_y.append(y_session)

    if not all_X:
        raise ValueError("Tidak ada sequence yang berhasil dibuat dari data yang tersedia.")

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    del all_X, all_y
    import gc; gc.collect()

    logger.info("Total sequence dibuat: X=%s, y=%s", X_all.shape, y_all.shape)
    return X_all, y_all


# ---------------------------------------------------------------------------
# 6. Split Data
# ---------------------------------------------------------------------------

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    val_size: float  = VAL_SIZE,
) -> dict[str, np.ndarray]:
    """Membagi data menjadi set training, validasi, dan test secara berurutan.

    Split dilakukan TANPA SHUFFLE untuk menjaga urutan temporal. Data awal
    menjadi training, tengah validasi, dan akhir test — mencerminkan skenario
    prediksi nyata (model dilatih pada data lama, diuji pada data baru).

    Args:
        X: Array input sequences, shape (n_samples, seq_len, n_features).
        y: Array target, shape (n_samples,).
        test_size: Proporsi data test dari total (default 0.2 = 20%).
        val_size: Proporsi data validasi dari total (default 0.1 = 10%).

    Returns:
        Dict dengan keys: 'X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test'.
    """
    n_samples = len(X)
    if n_samples == 0:
        raise ValueError("X kosong, tidak bisa melakukan split.")

    n_test = int(n_samples * test_size)
    n_val = int(n_samples * val_size)
    n_train = n_samples - n_val - n_test

    if n_train <= 0:
        raise ValueError("Jumlah sampel terlalu kecil untuk membentuk train/val/test split.")

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    logger.info(
        "Split data: train=%s, val=%s, test=%s (total=%s)",
        len(X_train),
        len(X_val),
        len(X_test),
        n_samples,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def fit_global_scalers(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """
    Fit scaler terpisah untuk setiap kelompok fitur.
    Kolom dalam X_train (urutan wajib sesuai FEATURE_COLS + target):
      [0]   comp_rod_pct      → rod_scaler (MinMaxScaler, fit dari data)
      [1]   reg_rod_pct       → rod_scaler (MinMaxScaler, fit dari data)
      [2]   delta_comp_rod    → delta_scaler (MinMaxScaler, bounds eksplisit [-1,1])
      [3]   delta_reg_rod     → delta_scaler (MinMaxScaler, bounds eksplisit [-1,1])
      [4]   fuel_temp_c       → temp_scaler (StandardScaler, fit dari data)
      [-1]  power_np1000_kw   → target_scaler (StandardScaler, fit dari y_train)
    """
    n_samples = X_train.shape[0] * X_train.shape[1]
    
    # Rod scaler: MinMaxScaler fit dari data aktual
    rod_data = X_train[:, :, IDX_ROD_COLS].reshape(n_samples, len(IDX_ROD_COLS))
    rod_scaler = MinMaxScaler()
    rod_scaler.fit(rod_data)
    
    # Delta scaler: MinMaxScaler dengan bounds EKSPLISIT [-1, 1]
    # Tidak di-fit dari data agar tidak bergantung pada distribusi (63% zero)
    delta_scaler = MinMaxScaler(feature_range=(-1, 1))
    delta_scaler.fit(np.array([[-DELTA_CLIP_BOUND, -DELTA_CLIP_BOUND],
                                [ DELTA_CLIP_BOUND,  DELTA_CLIP_BOUND]]))
    
    # Temperature scaler: StandardScaler fit dari data
    temp_data = X_train[:, :, IDX_TEMP_COL].reshape(n_samples, len(IDX_TEMP_COL))
    temp_scaler = StandardScaler()
    temp_scaler.fit(temp_data)
    
    # Target scaler: StandardScaler fit dari y_train (tidak berubah)
    target_scaler = StandardScaler()
    target_scaler.fit(y_train.reshape(-1, 1))
    
    logger.info("Semua scaler berhasil di-fit dari data training.")
    return {
        "rod": rod_scaler,
        "delta": delta_scaler,
        "temp": temp_scaler,
        "target": target_scaler,
    }


def apply_global_scaling(
    splits: dict[str, np.ndarray],
    scalers: dict,
) -> dict[str, np.ndarray]:
    """
    Menerapkan scaling kolom-spesifik ke semua split (train/val/test).
    Urutan kolom dalam X harus sesuai dengan FEATURE_COLS + [TARGET_COL].
    """
    rod_scaler    = scalers["rod"]
    delta_scaler  = scalers["delta"]
    temp_scaler   = scalers["temp"]
    target_scaler = scalers["target"]
    
    scaled_splits = {}
    required_X = [k for k in splits if k.startswith("X_")]
    required_y = [k for k in splits if k.startswith("y_")]
    
    for x_key in required_X:
        X_array = splits[x_key].copy()
        n, t, f = X_array.shape
        X_2d = X_array.reshape(n * t, f)
        
        X_2d[:, IDX_ROD_COLS]   = rod_scaler.transform(X_2d[:, IDX_ROD_COLS])
        X_2d[:, IDX_DELTA_COLS] = delta_scaler.transform(X_2d[:, IDX_DELTA_COLS])
        X_2d[:, IDX_TEMP_COL]   = temp_scaler.transform(X_2d[:, IDX_TEMP_COL])
        X_2d[:, -1]              = target_scaler.transform(
                                       X_2d[:, -1].reshape(-1, 1)).reshape(-1)
        
        scaled_splits[x_key] = X_2d.reshape(n, t, f)
        
    for y_key in required_y:
        scaled_splits[y_key] = target_scaler.transform(
            splits[y_key].reshape(-1, 1)).reshape(-1)
            
    return scaled_splits


def save_splits(splits: dict[str, np.ndarray], output_dir: str | Path) -> None:
    """Menyimpan semua array hasil split ke direktori sebagai file .npy.

    Args:
        splits: Dict hasil split_data().
        output_dir: Direktori tujuan (default: data/splits/).
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for name, array in splits.items():
        np.save(output_path / f"{name}.npy", array)
        logger.info("Tersimpan: %s.npy shape=%s", name, array.shape)


def load_splits(input_dir: str | Path) -> dict[str, np.ndarray]:
    """Memuat semua array split dari direktori ke dalam dict.

    Args:
        input_dir: Direktori tempat file .npy tersimpan.

    Returns:
        Dict dengan keys: 'X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test'.
    """
    input_path = Path(input_dir)
    keys = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]
    return {key: np.load(input_path / f"{key}.npy") for key in keys}


# ---------------------------------------------------------------------------
# Main — full pipeline preprocessing
# ---------------------------------------------------------------------------

def run_preprocessing_pipeline(merged_filepath: str | Path) -> None:
    """Menjalankan seluruh pipeline preprocessing dari merged data hingga splits tersimpan.

    Urutan pipeline:
        load → filter_power → inspect → clean → compute_delta → create_sequences → split
        → fit scaler global(train only) → scaling split → save scalers → save split

    Args:
        merged_filepath: Path ke merged_kartini.csv di data/processed/.
    """
    logger.info("=== Memulai Pipeline Preprocessing ===")
    ensure_directories()

    df = load_merged_data(merged_filepath)
    df = filter_operational_power(df)
    inspect_data(df)
    df = clean_data(df)
    
    # Tambahkan fitur delta rod
    df = compute_delta_features(df)
    logger.info("Fitur delta rod berhasil ditambahkan. Kolom sekarang: %s", df.columns.tolist())
    # TODO: pastikan fuel_temp_c sudah tersedia dari merge_dataset.py
    
    X, y = create_all_sequences(df, seq_len=SEQUENCE_LENGTH)
    splits = split_data(X, y)
    
    # Fit dan terapkan scaling
    scalers = fit_global_scalers(splits["X_train"], splits["y_train"])
    scaled_splits = apply_global_scaling(splits, scalers)
    
    # Simpan semua scaler terpisah
    joblib.dump(scalers["rod"],    PROCESSED_DIR / "rod_scaler.pkl")
    joblib.dump(scalers["delta"],  PROCESSED_DIR / "delta_scaler.pkl")
    joblib.dump(scalers["temp"],   PROCESSED_DIR / "temp_scaler.pkl")
    joblib.dump(scalers["target"], PROCESSED_DIR / "target_scaler.pkl")
    logger.info("Keempat scaler (rod, delta, temp, target) berhasil disimpan.")
    
    # Simpan hasil split
    save_splits(scaled_splits, SPLITS_DIR)

    logger.info("=== Pipeline Selesai ===")


if __name__ == "__main__":
    verify_setup()
    run_preprocessing_pipeline(PROCESSED_DIR / "merged_kartini.csv")
