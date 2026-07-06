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
from sklearn.model_selection import GroupShuffleSplit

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

TARGET_SCALER_PATH     = PROCESSED_DIR / "target_scaler.pkl"
POWER_LAG_SCALER_PATH  = PROCESSED_DIR / "power_lag_scaler.pkl"
REACT_SCALER_PATH      = PROCESSED_DIR / "react_scaler.pkl"
POWER_SEED_PATH        = PROCESSED_DIR / "power_seed.npy"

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
# Diturunkan dari 150 ke 90 (3 menit @ 2s) untuk:
#   - Lebih banyak sequences per sesi (meningkatkan diversity training)
#   - Training lebih cepat
#   - Cross-correlation menunjukkan lag terpanjang bermakna ≈ 0 detik
SEQUENCE_LENGTH = 10     # 60 × 2s = 2 menit konteks historis (Rekomendasi EDA)
RESAMPLE_FREQ = '2s'  # Interval resampling 2 detik
GAP_THRESHOLD       = pd.Timedelta(minutes=30)  # Pecah sesi jika gap > 30 menit
ZERO_POWER_CONTEXT = 10    # Baris zero-power yang disisakan di awal (sebelum daya naik)
                            # dan di akhir (setelah daya turun) setiap sub-sesi.
                            # Nilai 10 × 2s = 20 detik konteks, cukup untuk mencakup
                            # jeda ~30 detik antara gerakan rod pertama dan respons daya.
MIN_SESSION_ROWS = 13     # harus > SEQUENCE_LENGTH + buffer (60 + 5)
DELTA_CLIP_BOUND    = 1.0    # batas maksimum laju perubahan rod (pct/2s)
TEST_SIZE           = 0.2   # proporsi sesi untuk test
VAL_SIZE            = 0.1   # proporsi sesi untuk validasi
RANDOM_SEED         = 42

# Kolom fitur dan target (hasil merge script)
# fuel_temp_c DIHAPUS: suhu bahan bakar adalah AKIBAT daya (bukan sebab),
# tidak tersedia sebagai input real-time di Streamlit, dan menyebabkan
# distribusi shift saat inference (hardcoded 35°C ≠ suhu operasi nyata).
FEATURE_COLS = [
    "compensation_rod_pct",
    "regulator_rod_pct",
    "delta_comp_rod",
    "delta_reg_rod",
    "reactivity_proxy_comp",
    "reactivity_proxy_reg",
]

RAW_LOAD_COLS = [
    "safety_rod_pct",
    "compensation_rod_pct",
    "regulator_rod_pct",
    "power_np1000_kw",
    "session_id",
    "timestamp",
]

# Konstanta indeks kolom untuk scaling
# Layout kolom X: [comp_rod(0), reg_rod(1), delta_comp(2), delta_reg(3), power_lag(4)]
IDX_ROD_COLS      = [0, 1]  # comp_rod, reg_rod
IDX_DELTA_COLS    = [2, 3]  # delta_comp_rod, delta_reg_rod
IDX_REACT_COLS    = [4, 5]  # reactivity_proxy
IDX_POWER_LAG_COL = [6]     # power_lag
# Target y: Δpower (power_t+1 - power_t) — bukan absolute power
# Target selalu di-scale dengan target_scaler secara terpisah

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
# 4. Utilitas Scaler
# ---------------------------------------------------------------------------

def load_scaler(filepath: str | Path) -> MinMaxScaler | StandardScaler:
    """Memuat objek scaler dari file.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Scaler tidak ditemukan: {filepath}")
    return joblib.load(filepath)


# ---------------------------------------------------------------------------
# Interpolasi Rod Worth Aktual
# ---------------------------------------------------------------------------

from scipy.interpolate import CubicSpline

_ROD_WORTH_DF = None
_SPLINE_CACHE = {}

def _init_splines():
    global _ROD_WORTH_DF, _SPLINE_CACHE
    if _ROD_WORTH_DF is None:
        csv_path = DATA_DIR / "processed" / "latest_rod_worth.csv"
        if not csv_path.exists():
            return False
        _ROD_WORTH_DF = pd.read_csv(csv_path)
        
        for rod_id in [1, 2, 3]:
            subset = _ROD_WORTH_DF[_ROD_WORTH_DF['batang_id'] == rod_id].sort_values('posisi_pct')
            if not subset.empty:
                xp = subset['posisi_pct'].values
                yp = subset['sigma_rho'].values
                
                # Hapus duplikat posisi jika ada agar Spline tidak error
                xp, unique_indices = np.unique(xp, return_index=True)
                yp = yp[unique_indices]
                
                max_val = yp.max() if yp.max() > 0 else 1.0
                
                # bc_type='clamped' membuat turunan di ujung (0% dan 100%) menjadi 0
                # Ini sesuai dengan sifat fisika rod worth (drho/dh = 0 di batas pergerakan)
                _SPLINE_CACHE[rod_id] = CubicSpline(xp, yp / max_val, bc_type='clamped')
                
    return True

def get_rod_worth(pos_pct: float, rod_id: int) -> float:
    """
    Menghitung reaktivitas (worth) aktual dengan metode Cubic Spline Interpolation.
    Lebih halus dan secara fisika turunan diferensialnya (drho/dh) jauh lebih natural.
    """
    if not _SPLINE_CACHE:
        success = _init_splines()
        if not success or rod_id not in _SPLINE_CACHE:
            return float(np.sin((pos_pct / 100.0) * (np.pi / 2)) ** 2)
            
    val = float(_SPLINE_CACHE[rod_id](pos_pct))
    return max(0.0, min(1.0, val))

def get_rod_worth_array(pos_series: pd.Series, rod_id: int) -> pd.Series:
    """Versi array/vectorized dari Cubic Spline untuk DataFrame Pandas."""
    if not _SPLINE_CACHE:
        success = _init_splines()
        if not success or rod_id not in _SPLINE_CACHE:
            return np.sin((pos_series / 100.0) * (np.pi / 2)) ** 2
            
    val = _SPLINE_CACHE[rod_id](pos_series.values)
    val = np.clip(val, 0.0, 1.0)
    return pd.Series(val, index=pos_series.index)


# ---------------------------------------------------------------------------
# 5. Pembuatan Sequences Per Sesi (Sliding Window)
# ---------------------------------------------------------------------------

def compute_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung fitur delta rod (laju perubahan) per sesi.
    Delta dihitung sebagai selisih 1 langkah (2 detik pada sampling 2s).
    Nilai di-clip ke [-DELTA_CLIP_BOUND, DELTA_CLIP_BOUND] sebelum scaling.
    """
    # Transformasi interpolasi nilai aktual reaktivitas (Rod Worth)
    # Transformasi ini harus IDENTIK antara preprocessing (training) dan inference (app.py).
    df["compensation_rod_pct"] = get_rod_worth_array(df["compensation_rod_pct"], rod_id=2)
    df["regulator_rod_pct"] = get_rod_worth_array(df["regulator_rod_pct"], rod_id=1)

    # 2. Hitung laju perubahan rod (efektif)
    df["delta_comp_rod"] = (
        df.groupby(SESSION_COL)["compensation_rod_pct"]
        .diff(periods=1)
        .fillna(0)
    )
    df["delta_reg_rod"] = (
        df.groupby(SESSION_COL)["regulator_rod_pct"]
        .diff(periods=1)
        .fillna(0)
    )
    
    # 2. Fitur Interaksi Fisika Dasar
    df["reactivity_proxy_comp"] = df["delta_comp_rod"] * df["power_np1000_kw"]
    df["reactivity_proxy_reg"]  = df["delta_reg_rod"] * df["power_np1000_kw"]
    
    return df


def create_sequences_for_session(
    data: np.ndarray,
    seq_len: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Membuat pasangan (X, y) dari data satu sesi menggunakan sliding window.

    Layout kolom input `data`:
        [0] comp_rod_pct    — posisi rod kompensasi (%)
        [1] reg_rod_pct     — posisi rod pengatur (%)
        [2] delta_comp_rod  — laju perubahan rod kompensasi (pct/2s)
        [3] delta_reg_rod   — laju perubahan rod pengatur (pct/2s)
        [4] power_lag       — daya reaktor pada timestep t (kW)

    Target y:
        Δpower = power(t + seq_len) − power(t + seq_len − 1)  [kW]
        Model memprediksi PERUBAHAN daya, bukan nilai absolutnya.
        Prediksi ke nilai absolut dilakukan via cumsum di inference.

    Keunggulan prediksi Δpower:
        - Stasioner → konvergen lebih stabil
        - Saat rod tidak berubah → Δpower ≈ 0 → daya stabil (tidak drift ke 100 kW)
        - Tidak ada 'gravitasi' ke nilai dominan training

    Args:
        data: Array 2D shape (n_timesteps, 5).
        seq_len: Jumlah timestep per input sequence.

    Returns:
        Tuple (X, y):
            X shape: (n_samples, seq_len, 5)
            y shape: (n_samples,)  — nilai Δpower dalam kW (belum di-scale)
    """
    n_timesteps = len(data)
    # Butuh seq_len + 1 baris: seq_len untuk window X dan 1 extra untuk hitung Δpower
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
    for index in range(n_timesteps - seq_len):
        sequence  = data[index : index + seq_len, :]       # (seq_len, 5)
        # Target Logaritmik: Δlog(P) = log(1 + P_t) - log(1 + P_{t-1})
        p_t1 = float(data[index + seq_len, -1])
        p_t0 = float(data[index + seq_len - 1, -1])
        import numpy as np
        delta_log_power = np.log1p(p_t1) - np.log1p(p_t0)
        
        X.append(sequence)
        y.append(delta_log_power)

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def create_all_sequences(
    df: pd.DataFrame,
    seq_len: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    all_groups: list[np.ndarray] = []
    input_cols = FEATURE_COLS + [TARGET_COL]

    for session_id, group in df.groupby(SESSION_COL):
        session_data = group[input_cols].to_numpy(dtype=np.float32)
        X_session, y_session = create_sequences_for_session(session_data, seq_len)
        if len(X_session) == 0 or len(y_session) == 0:
            logger.info("Sesi %s dilewati karena tidak cukup panjang.", session_id)
            continue
        all_X.append(X_session)
        all_y.append(y_session)
        # Tambahkan metadata session_id ke list groups
        all_groups.append(np.full(len(X_session), session_id, dtype=object))

    if not all_X:
        raise ValueError("Tidak ada sequence yang berhasil dibuat dari data yang tersedia.")

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    groups_all = np.concatenate(all_groups, axis=0)
    del all_X, all_y, all_groups

    logger.info("Total sequence dibuat: X=%s, y=%s, groups=%s", X_all.shape, y_all.shape, groups_all.shape)
    return X_all, y_all, groups_all


# ---------------------------------------------------------------------------
# 6. Split Data
# ---------------------------------------------------------------------------

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = TEST_SIZE,
    val_size: float  = VAL_SIZE,
) -> dict[str, np.ndarray]:
    """Membagi data berdasarkan session_id secara acak untuk mencegah data leakage."""
    n_samples = len(X)
    if n_samples == 0:
        raise ValueError("X kosong, tidak bisa melakukan split.")

    import gc

    # Generate indices without allocating full array copies
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_SEED)
    train_val_idx, test_idx = next(gss_test.split(groups, groups, groups))
    
    val_fraction = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=RANDOM_SEED)
    train_idx_relative, val_idx_relative = next(gss_val.split(groups[train_val_idx], groups[train_val_idx], groups[train_val_idx]))
    
    train_idx = train_val_idx[train_idx_relative]
    val_idx = train_val_idx[val_idx_relative]
    del train_val_idx, train_idx_relative, val_idx_relative
    
    # Lakukan downsampling HANYA pada data training untuk menyeimbangkan kelas
    keep_fraction = 0.10
    random_seed = RANDOM_SEED
    
    # Kolom delta_comp_rod di index 2, delta_reg_rod di index 3
    # Kita hanya perlu menghitung delta dari train_idx untuk menghemat memori
    max_deltas = np.max(np.abs(X[train_idx, :, 2:4]), axis=(1, 2))
    steady_mask = max_deltas < 0.001
    transient_mask = ~steady_mask

    n_steady = int(np.sum(steady_mask))
    n_transient = int(np.sum(transient_mask))

    if n_steady > 0:
        rng = np.random.default_rng(random_seed)
        steady_indices_relative = np.where(steady_mask)[0]
        n_keep = int(n_steady * keep_fraction)
        keep_steady_indices_relative = rng.choice(steady_indices_relative, size=n_keep, replace=False)
        
        transient_indices_relative = np.where(transient_mask)[0]
        final_indices_relative = np.sort(np.concatenate([transient_indices_relative, keep_steady_indices_relative]))
        
        train_idx_bal = train_idx[final_indices_relative]
    else:
        train_idx_bal = train_idx

    logger.info(
        "Downsampling Training Data: Steady=%d (keep %d%% → %d), Transient=%d. Total baru=%d",
        n_steady,
        int(keep_fraction * 100),
        n_keep if n_steady > 0 else 0,
        n_transient,
        len(train_idx_bal),
    )

    splits = {
        "X_train": X[train_idx_bal],
        "y_train": y[train_idx_bal],
        "X_val": X[val_idx],
        "y_val": y[val_idx],
        "X_test": X[test_idx],
        "y_test": y[test_idx],
    }

    logger.info(
        "Split data (GroupShuffle): train=%s (raw=%s), val=%s, test=%s (total=%s)",
        len(splits["X_train"]),
        len(train_idx),
        len(val_idx),
        len(test_idx),
        n_samples,
    )

    # Free memory
    del train_idx, val_idx, test_idx, train_idx_bal
    gc.collect()

    return splits


def fit_global_scalers(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """
    Fit scaler terpisah untuk setiap kelompok fitur.

    Layout kolom X_train (urutan wajib sesuai FEATURE_COLS + [TARGET_COL]):
      [0]   comp_rod_pct      → rod_scaler    (MinMaxScaler, fit dari data aktual)
      [1]   reg_rod_pct       → rod_scaler    (MinMaxScaler, fit dari data aktual)
      [2]   delta_comp_rod    → delta_scaler  (MinMaxScaler, bounds eksplisit [-1,1])
      [3]   delta_reg_rod     → delta_scaler  (MinMaxScaler, bounds eksplisit [-1,1])
      [4]   power_lag         → power_lag_scaler (StandardScaler, fit dari data aktual)

    y_train: Δpower [kW] → target_scaler (StandardScaler, fit dari y_train)

    Catatan: fuel_temp_c dihapus dari fitur karena merupakan variabel
    dependen (akibat daya) dan tidak tersedia sebagai input real-time.
    """
    n_samples = X_train.shape[0] * X_train.shape[1]

    # Rod scaler: MinMaxScaler fit dari data aktual (rod 0–100%)
    rod_data = X_train[:, :, IDX_ROD_COLS].reshape(n_samples, len(IDX_ROD_COLS))
    rod_scaler = MinMaxScaler()
    rod_scaler.fit(rod_data)

    # Delta scaler: bounds EKSPLISIT [-DELTA_CLIP_BOUND, DELTA_CLIP_BOUND]
    # Tidak di-fit dari data untuk menghindari bias distribusi (mayoritas zero)
    delta_scaler = MinMaxScaler(feature_range=(-1, 1))
    delta_scaler.fit(np.array([[-DELTA_CLIP_BOUND, -DELTA_CLIP_BOUND],
                                [ DELTA_CLIP_BOUND,  DELTA_CLIP_BOUND]]))

    # Power lag scaler: StandardScaler fit dari daya absolut di X (0–110 kW)
    power_lag_data = X_train[:, :, IDX_POWER_LAG_COL].reshape(
        n_samples, len(IDX_POWER_LAG_COL)
    )
    power_lag_scaler = StandardScaler()
    power_lag_scaler.fit(power_lag_data)

    # Reactivity scaler
    react_data = X_train[:, :, IDX_REACT_COLS].reshape(n_samples, len(IDX_REACT_COLS))
    react_scaler = StandardScaler()
    react_scaler.fit(react_data)

    # Target scaler: StandardScaler fit dari Δpower di y_train
    # y_train berisi nilai Δpower mentah (kW) — bukan absolute power
    target_scaler = StandardScaler()
    target_scaler.fit(y_train.reshape(-1, 1))

    logger.info("Semua scaler berhasil di-fit dari data training.")
    logger.info(
        "  rod_scaler range     : [%.2f, %.2f] → [0,1]",
        rod_scaler.data_min_.min(), rod_scaler.data_max_.max()
    )
    logger.info(
        "  power_lag_scaler     : mean=%.2f kW, std=%.2f kW",
        power_lag_scaler.mean_[0], power_lag_scaler.scale_[0]
    )
    logger.info(
        "  target (Δpower)      : mean=%.4f kW, std=%.4f kW",
        target_scaler.mean_[0], target_scaler.scale_[0]
    )
    return {
        "rod":       rod_scaler,
        "delta":     delta_scaler,
        "react":     react_scaler,
        "power_lag": power_lag_scaler,
        "target":    target_scaler,
    }


def apply_global_scaling(
    splits: dict[str, np.ndarray],
    scalers: dict,
) -> dict[str, np.ndarray]:
    """
    Menerapkan scaling kolom-spesifik ke semua split (train/val/test).

    Urutan kolom X: [comp_rod(0), reg_rod(1), delta_comp(2), delta_reg(3), power_lag(4)]
    y: Δpower (kW) → di-scale dengan target_scaler
    """
    rod_scaler       = scalers["rod"]
    delta_scaler     = scalers["delta"]
    power_lag_scaler = scalers["power_lag"]
    target_scaler    = scalers["target"]

    scaled_splits = {}
    required_X = [k for k in splits if k.startswith("X_")]
    required_y = [k for k in splits if k.startswith("y_")]

    for x_key in required_X:
        X_array = splits[x_key].copy()
        n, t, f = X_array.shape
        X_2d = X_array.reshape(n * t, f)

        X_2d[:, IDX_ROD_COLS]      = rod_scaler.transform(X_2d[:, IDX_ROD_COLS])
        X_2d[:, IDX_DELTA_COLS]    = delta_scaler.transform(X_2d[:, IDX_DELTA_COLS])
        X_2d[:, IDX_REACT_COLS]    = scalers["react"].transform(X_2d[:, IDX_REACT_COLS])
        X_2d[:, IDX_POWER_LAG_COL] = power_lag_scaler.transform(X_2d[:, IDX_POWER_LAG_COL])

        scaled_splits[x_key] = X_2d.reshape(n, t, f)

    for y_key in required_y:
        scaled_splits[y_key] = target_scaler.transform(
            splits[y_key].reshape(-1, 1)
        ).reshape(-1)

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
    # CATATAN ARSITEKTUR: filter_operational_power TIDAK dipanggil di sini.
    # Data startup (daya rendah 0–5 kW) adalah fase terpenting untuk training
    # karena menunjukkan kausalitas langsung rod → daya yang paling jelas.
    # Jika data ini dibuang, model hanya melihat kondisi steady-state ~100 kW
    # sehingga selalu memprediksi ~100 kW berapapun posisi rod yang diberikan.
    # Trimming zero-power yang berlebihan sudah ditangani oleh _process_sub_session.
    inspect_data(df)
    df = clean_data(df)
    
    # Tambahkan fitur delta rod
    df = compute_delta_features(df)
    logger.info("Fitur delta rod berhasil ditambahkan. Kolom sekarang: %s", df.columns.tolist())
    # TODO: pastikan fuel_temp_c sudah tersedia dari merge_dataset.py
    
    X, y, groups = create_all_sequences(df, seq_len=SEQUENCE_LENGTH)
    splits = split_data(X, y, groups)
    
    # Simpan power_seed (raw, belum di-scale) sebelum scaling
    # Digunakan sebagai buffer awal Streamlit agar konteks historis realistis
    # Ambil sequence pertama dari X_train (90 timestep dari sesi training awal)
    power_seed = splits["X_train"][0]  # shape (SEQUENCE_LENGTH, 5), nilai raw
    np.save(POWER_SEED_PATH, power_seed)
    logger.info(
        "Power seed tersimpan: %s, shape=%s, power_lag terakhir=%.2f kW",
        POWER_SEED_PATH, power_seed.shape, power_seed[-1, -1]
    )

    # Fit dan terapkan scaling
    scalers = fit_global_scalers(splits["X_train"], splits["y_train"])
    scaled_splits = apply_global_scaling(splits, scalers)

    # Simpan semua scaler (3 scaler: rod, delta, power_lag, target)
    joblib.dump(scalers["rod"],       PROCESSED_DIR / "rod_scaler.pkl")
    joblib.dump(scalers["delta"],     PROCESSED_DIR / "delta_scaler.pkl")
    joblib.dump(scalers["react"],     PROCESSED_DIR / "react_scaler.pkl")
    joblib.dump(scalers["power_lag"], PROCESSED_DIR / "power_lag_scaler.pkl")
    joblib.dump(scalers["target"],    PROCESSED_DIR / "target_scaler.pkl")
    logger.info("Scaler (rod, delta, power_lag, target) berhasil disimpan.")

    # Simpan hasil split
    save_splits(scaled_splits, SPLITS_DIR)

    logger.info("=== Pipeline Selesai ===")


if __name__ == "__main__":
    verify_setup()
    run_preprocessing_pipeline(PROCESSED_DIR / "merged_kartini.csv")
