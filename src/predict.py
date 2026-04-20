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

from preprocessing import load_scaler
from runtime_env import (
    BASE_DIR,
    DATA_DIR,
    IS_COLAB,
    MODEL_DIR,
    PROCESSED_DIR,
    RESULT_DIR,
    enable_gpu_memory_growth,
    ensure_directories,
    verify_setup,
)

logger = logging.getLogger(__name__)

MODELS_DIR    = MODEL_DIR
SEQUENCE_LENGTH = 60
PHYSICAL_MIN_KW = 0.0
PHYSICAL_GUARD_MAX_KW = 120.0


# ---------------------------------------------------------------------------
# 1. Load Artefak yang Diperlukan
# ---------------------------------------------------------------------------

def load_model(model_path: str | Path) -> tf.keras.Model:
    """Memuat model LSTM terlatih dari file.

    Args:
        model_path: Path ke file model .keras atau direktori SavedModel.

    Returns:
        Model Keras yang siap digunakan untuk inferensi.

    Raises:
        FileNotFoundError: Jika file model tidak ditemukan.
    """
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_file}")

    model = tf.keras.models.load_model(model_file)
    logger.info("Model dimuat: %s", model_file)
    return model


def load_inference_scalers(
    target_scaler_path: str | Path = PROCESSED_DIR / "scaler.pkl",
    feature_scaler_path: str | Path = PROCESSED_DIR / "feature_scaler.pkl",
) -> tuple[MinMaxScaler, MinMaxScaler]:
    """Memuat scaler target dan scaler fitur untuk inferensi.

    Args:
        target_scaler_path: Path scaler target (power_diff).
        feature_scaler_path: Path scaler fitur non-target.

    Returns:
        Tuple (target_scaler, feature_scaler).
    """
    target_scaler = load_scaler(target_scaler_path)
    feature_scaler = load_scaler(feature_scaler_path)
    return target_scaler, feature_scaler


def apply_power_guard(power_kw: float) -> float:
    """Menerapkan guard fisika pada prediksi daya absolut.

    Args:
        power_kw: Nilai daya prediksi dalam kW (skala absolut).

    Returns:
        Nilai daya yang sudah dibatasi ke rentang [0, 100] kW.
    """
    clipped_value = float(np.clip(power_kw, PHYSICAL_MIN_KW, PHYSICAL_GUARD_MAX_KW))
    if clipped_value != power_kw:
        logger.warning(
            "Prediksi daya %.3f kW di luar batas guard [%.1f, %.1f] kW. Di-clamp menjadi %.3f kW.",
            power_kw,
            PHYSICAL_MIN_KW,
            PHYSICAL_GUARD_MAX_KW,
            clipped_value,
        )
    return clipped_value


# ---------------------------------------------------------------------------
# 2. Persiapan Input
# ---------------------------------------------------------------------------

def prepare_input_sequence(
    raw_sequence: np.ndarray | list,
    scaler: MinMaxScaler,
    seq_len: int = SEQUENCE_LENGTH,
    feature_scaler: MinMaxScaler | None = None,
) -> np.ndarray:
    """Mempersiapkan sequence input mentah menjadi format yang siap diprediksi.

    Args:
        raw_sequence: Array/list sequence historis.
            - Univariate: shape (seq_len,), berisi power_diff dalam kW.
            - Multivariate: shape (seq_len, n_features), kolom terakhir adalah
              power_diff dalam kW, kolom sebelumnya fitur kontrol batang.
        scaler: Objek MinMaxScaler target (power_diff) hasil training.
        seq_len: Panjang sequence yang diharapkan model.
        feature_scaler: Scaler untuk fitur non-target (wajib jika multivariate).

    Returns:
        Array dengan shape (1, seq_len, n_features) siap untuk model.predict().

    Raises:
        ValueError: Jika panjang raw_sequence tidak sama dengan seq_len.
    """
    sequence = np.asarray(raw_sequence, dtype=float)
    if sequence.ndim == 1:
        sequence = sequence.reshape(-1, 1)

    if sequence.ndim != 2:
        raise ValueError("raw_sequence harus 1D atau 2D.")

    if sequence.shape[0] != seq_len:
        raise ValueError(f"Panjang raw_sequence harus {seq_len}, diterima {sequence.shape[0]}.")

    scaled_sequence = sequence.copy()
    n_features = scaled_sequence.shape[1]
    if n_features == 1:
        scaled_sequence = scaler.transform(scaled_sequence)
    else:
        if feature_scaler is None:
            raise ValueError("feature_scaler wajib disediakan untuk sequence multivariate.")
        n_feature_cols = n_features - 1
        scaled_sequence[:, :n_feature_cols] = feature_scaler.transform(
            scaled_sequence[:, :n_feature_cols]
        )
        scaled_sequence[:, -1] = scaler.transform(scaled_sequence[:, -1].reshape(-1, 1)).reshape(-1)

    return scaled_sequence.reshape(1, seq_len, n_features)


# ---------------------------------------------------------------------------
# 3. Prediksi
# ---------------------------------------------------------------------------

def predict_next_power(
    model: tf.keras.Model,
    input_sequence: np.ndarray,
    scaler: MinMaxScaler,
    last_known_power_kw: float | None = None,
) -> float:
    """Memprediksi satu nilai daya berikutnya dari sequence input.

    Args:
        model: Model LSTM terlatih.
        input_sequence: Array hasil prepare_input_sequence().
        scaler: Objek MinMaxScaler untuk inverse transform hasil prediksi.
        last_known_power_kw: Daya absolut terakhir yang diketahui (kW).
            Jika diberikan, output akan direkonstruksi menjadi daya absolut
            dan diterapkan guard fisika 0..100 kW.

    Returns:
        Nilai prediksi dalam satuan kW:
            - Jika last_known_power_kw diberikan: daya absolut (guarded).
            - Jika None: prediksi power_diff (delta daya).
    """
    prediction_scaled = model.predict(input_sequence, verbose=0).reshape(-1, 1)
    predicted_diff_kw = float(scaler.inverse_transform(prediction_scaled).reshape(-1)[0])

    if last_known_power_kw is None:
        return predicted_diff_kw

    predicted_power_kw = last_known_power_kw + predicted_diff_kw
    return apply_power_guard(predicted_power_kw)


def predict_multi_step(
    model: tf.keras.Model,
    initial_sequence: np.ndarray,
    scaler: MinMaxScaler,
    n_steps: int,
    feature_scaler: MinMaxScaler | None = None,
    initial_last_power_kw: float | None = None,
) -> np.ndarray:
    """Memprediksi beberapa timestep ke depan secara iteratif (autoregressive).

    Setiap prediksi digunakan sebagai input untuk prediksi berikutnya.
    Catatan: error dapat terakumulasi semakin jauh horizon prediksi.

    Args:
        model: Model LSTM terlatih.
        initial_sequence: Sequence awal (belum dinormalisasi), shape (seq_len, n_features)
            atau (seq_len,) untuk univariate.
        scaler: Objek MinMaxScaler target (power_diff).
        n_steps: Jumlah timestep ke depan yang ingin diprediksi.
        feature_scaler: Scaler fitur non-target (wajib jika multivariate).
        initial_last_power_kw: Daya absolut terakhir sebelum prediksi dimulai.
            Jika diberikan, output akan berupa daya absolut dengan guard 0..100 kW.

    Returns:
        Array prediksi (kW) sepanjang n_steps.
    """
    if n_steps <= 0:
        raise ValueError("n_steps harus > 0.")

    sequence = np.asarray(initial_sequence, dtype=float)
    if sequence.ndim == 1:
        sequence = sequence.reshape(-1, 1)
    if sequence.shape[0] != SEQUENCE_LENGTH:
        raise ValueError(
            f"Panjang initial_sequence harus {SEQUENCE_LENGTH}, diterima {sequence.shape[0]}."
        )

    predictions: list[float] = []
    current_sequence = sequence.copy()
    current_last_power = initial_last_power_kw

    for _ in range(n_steps):
        input_sequence = prepare_input_sequence(
            raw_sequence=current_sequence,
            scaler=scaler,
            seq_len=SEQUENCE_LENGTH,
            feature_scaler=feature_scaler,
        )
        next_value = predict_next_power(
            model=model,
            input_sequence=input_sequence,
            scaler=scaler,
            last_known_power_kw=current_last_power,
        )
        predictions.append(next_value)

        if current_last_power is not None:
            predicted_diff = next_value - current_last_power
            current_last_power = next_value
            target_for_window = predicted_diff
        else:
            target_for_window = next_value

        next_row = current_sequence[-1].copy()
        next_row[-1] = target_for_window
        current_sequence = np.vstack([current_sequence[1:], next_row])

    return np.asarray(predictions, dtype=float)


# ---------------------------------------------------------------------------
# Main — contoh penggunaan inferensi
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # TODO: Setelah model tersedia, ganti placeholder di bawah ini dengan:
    #   - Path model aktual
    #   - Data sequence input aktual (60 nilai daya historis terakhir dalam kW)

    ensure_directories()
    enable_gpu_memory_growth()
    verify_setup()
    logger.info("Memuat model dan scaler...")
    # model = load_model(MODELS_DIR / "neutron_best.keras")
    # target_scaler, feature_scaler = load_inference_scalers()

    # Contoh: prediksi 1 step ke depan
    # sample_sequence shape: (60, 4)
    # [safety_rod_pct, compensation_rod_pct, regulator_rod_pct, power_diff_kw]
    # result = predict_next_power(
    #     model=model,
    #     input_sequence=prepare_input_sequence(sample_sequence, target_scaler, feature_scaler=feature_scaler),
    #     scaler=target_scaler,
    #     last_known_power_kw=52.0,
    # )
    # logger.info("Prediksi daya berikutnya: %.2f kW", result)

    logger.info("Modul predict.py siap — implementasikan setelah model tersedia.")
