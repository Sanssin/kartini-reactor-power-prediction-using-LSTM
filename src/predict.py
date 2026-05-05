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

from preprocessing import load_scaler, SEQUENCE_LENGTH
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
PHYSICAL_MIN_KW = 0.0
PHYSICAL_GUARD_MAX_KW = 120.0


# ---------------------------------------------------------------------------
# 1. Load Artefak yang Diperlukan
# ---------------------------------------------------------------------------

@tf.keras.utils.register_keras_serializable()
class FixedDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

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

    custom_objects = {"Dense": FixedDense}
    model = tf.keras.models.load_model(model_file, custom_objects=custom_objects, compile=False)
    logger.info("Model dimuat dengan custom Dense (compile=False): %s", model_file)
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

    PENTING: Fungsi ini mengikuti logika time-alignment baru:
    - Rods(t) disandingkan dengan Power_Diff(t-1)

    Args:
        raw_sequence: Array/list sequence historis shape (seq_len, 4).
                      Kolom: [rod1, rod2, rod3, power_diff]
        scaler: Objek MinMaxScaler target (power_diff) hasil training.
        seq_len: Panjang sequence yang diharapkan model.
        feature_scaler: Scaler untuk fitur non-target.

    Returns:
        Array dengan shape (1, seq_len, 4) siap untuk model.predict().
    """
    sequence = np.asarray(raw_sequence, dtype=float)
    if sequence.ndim != 2 or sequence.shape[1] != 4:
        raise ValueError("raw_sequence harus 2D dengan 4 kolom [rod1, rod2, rod3, power_diff].")

    if sequence.shape[0] != seq_len:
        raise ValueError(f"Panjang raw_sequence harus {seq_len}, diterima {sequence.shape[0]}.")

    scaled_sequence = sequence.copy()
    if feature_scaler is None:
        raise ValueError("feature_scaler wajib disediakan untuk sequence multivariate.")
    
    # Scale rods
    scaled_sequence[:, :3] = feature_scaler.transform(scaled_sequence[:, :3])
    # Scale power_diff
    scaled_sequence[:, 3] = scaler.transform(scaled_sequence[:, 3].reshape(-1, 1)).reshape(-1)

    return scaled_sequence.reshape(1, seq_len, 4)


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

    Returns:
        Nilai prediksi dalam satuan kW (absolut jika last_known diberikan).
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
    rod_scenario: np.ndarray,
    scaler: MinMaxScaler,
    feature_scaler: MinMaxScaler,
    initial_last_power_kw: float,
) -> np.ndarray:
    """Memprediksi daya ke depan secara autoregresif berdasarkan skenario rod.

    Args:
        model: Model LSTM terlatih.
        initial_sequence: Sequence awal shape (seq_len, 4).
        rod_scenario: Array posisi rod masa depan shape (n_steps, 3).
        scaler: Scaler target.
        feature_scaler: Scaler fitur.
        initial_last_power_kw: Daya absolut saat ini (t=0).

    Returns:
        Array daya absolut (kW) sepanjang len(rod_scenario).
    """
    n_steps = len(rod_scenario)
    predictions: list[float] = []
    
    # current_sequence menyimpan [rod(t), power_diff(t-1)]
    current_sequence = initial_sequence.copy()
    current_last_power = initial_last_power_kw

    for t in range(n_steps):
        # 1. Siapkan input
        input_seq = prepare_input_sequence(
            current_sequence, scaler, SEQUENCE_LENGTH, feature_scaler
        )
        
        # 2. Prediksi power_diff(t)
        diff_pred = predict_next_power(model, input_seq, scaler, last_known_power_kw=None)
        
        # 3. Hitung daya absolut(t)
        power_abs = apply_power_guard(current_last_power + diff_pred)
        predictions.append(power_abs)
        
        # 4. Update sequence untuk timestep berikutnya (t+1)
        #    Rods untuk t+1 diambil dari skenario
        #    Power_diff untuk t+1 adalah hasil prediksi t tadi
        if t < n_steps - 1:
            next_rods = rod_scenario[t + 1]
            next_row = np.array([*next_rods, diff_pred])
            current_sequence = np.vstack([current_sequence[1:], next_row])
            current_last_power = power_abs

    return np.asarray(predictions, dtype=float)


# ---------------------------------------------------------------------------
# Main — contoh penggunaan inferensi
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ensure_directories()
    enable_gpu_memory_growth()
    verify_setup()
    logger.info("Modul predict.py siap — gunakan forecast_example.py untuk simulasi 10 menit.")
