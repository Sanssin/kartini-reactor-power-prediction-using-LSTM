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
from sklearn.preprocessing import MinMaxScaler, StandardScaler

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
PHYSICAL_GUARD_MAX_KW = 250.0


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


def load_inference_scalers() -> dict:
    """Memuat semua scaler yang diperlukan untuk inferensi.

    Returns:
        Dict berisi 4 scaler: rod, delta, temp, target.
    """
    return {
        "rod":    load_scaler(PROCESSED_DIR / "rod_scaler.pkl"),
        "delta":  load_scaler(PROCESSED_DIR / "delta_scaler.pkl"),
        "temp":   load_scaler(PROCESSED_DIR / "temp_scaler.pkl"),
        "target": load_scaler(PROCESSED_DIR / "target_scaler.pkl"),
    }


def apply_power_guard(power_kw: float) -> float:
    """Menerapkan guard fisika pada prediksi daya absolut.

    Args:
        power_kw: Nilai daya prediksi dalam kW (skala absolut).

    Returns:
        Nilai daya yang sudah dibatasi ke rentang [0, 250] kW.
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
    scalers: dict,
    seq_len: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Mempersiapkan sequence input mentah menjadi format yang siap diprediksi.

    Input sequence berisi snapshot waktu yang sejajar: setiap baris
    adalah [comp_rod, reg_rod, delta_comp, delta_reg, temp, power]
    pada timestep yang sama.

    Args:
        raw_sequence: Array/list sequence historis shape (seq_len, 6).
        scalers: Dict berisi scaler rod, delta, temp, dan target.
        seq_len: Panjang sequence yang diharapkan model.

    Returns:
        Array with shape (1, seq_len, 6) ready for model.predict().
    """
    sequence = np.asarray(raw_sequence, dtype=float)
    if sequence.ndim != 2 or sequence.shape[1] != 6:
        raise ValueError(f"raw_sequence harus 2D dengan 6 kolom, diterima {sequence.shape[1]}.")

    if sequence.shape[0] != seq_len:
        raise ValueError(f"Panjang raw_sequence harus {seq_len}, diterima {sequence.shape[0]}.")

    scaled_sequence = sequence.copy()
    
    # Scale menggunakan kelompok scaler yang sesuai
    from preprocessing import IDX_ROD_COLS, IDX_DELTA_COLS, IDX_TEMP_COL
    
    scaled_sequence[:, IDX_ROD_COLS]   = scalers["rod"].transform(scaled_sequence[:, IDX_ROD_COLS])
    scaled_sequence[:, IDX_DELTA_COLS] = scalers["delta"].transform(scaled_sequence[:, IDX_DELTA_COLS])
    scaled_sequence[:, IDX_TEMP_COL]   = scalers["temp"].transform(scaled_sequence[:, IDX_TEMP_COL])
    scaled_sequence[:, -1]              = scalers["target"].transform(
                                            scaled_sequence[:, -1].reshape(-1, 1)).reshape(-1)

    return scaled_sequence.reshape(1, seq_len, 6)


# ---------------------------------------------------------------------------
# 3. Prediksi
# ---------------------------------------------------------------------------

def predict_next_power(
    model: tf.keras.Model,
    input_sequence: np.ndarray,
    scalers: dict,
) -> float:
    """Memprediksi satu nilai daya berikutnya dari sequence input.

    Args:
        model: Model LSTM terlatih.
        input_sequence: Array hasil prepare_input_sequence().
        scalers: Dict dengan key: rod, delta, temp, target.

    Returns:
        Nilai prediksi daya absolut dalam satuan kW.
    """
    target_scaler = scalers["target"]
    prediction_scaled = model.predict(input_sequence, verbose=0).reshape(-1, 1)
    predicted_power_kw = float(
        target_scaler.inverse_transform(prediction_scaled).reshape(-1)[0]
    )
    return apply_power_guard(predicted_power_kw)


def predict_multi_step(
    model: tf.keras.Model,
    initial_sequence: np.ndarray,
    scenario_data: np.ndarray,
    scalers: dict,
) -> np.ndarray:
    """Memprediksi daya ke depan secara autoregresif berdasarkan skenario rod & temp.

    Args:
        model: Model LSTM terlatih.
        initial_sequence: Sequence awal shape (seq_len, 6).
        scenario_data: Array data masa depan shape (n_steps, 5).
                       Kolom: [comp_rod, reg_rod, delta_comp, delta_reg, temp].
        scalers: Dict berisi scaler.

    Returns:
        Array daya absolut (kW) sepanjang len(scenario_data).
    """
    n_steps = len(scenario_data)
    predictions: list[float] = []
    
    current_sequence = initial_sequence.copy()

    for t in range(n_steps):
        # 1. Siapkan input
        input_seq = prepare_input_sequence(current_sequence, scalers, SEQUENCE_LENGTH)
        
        # 2. Prediksi daya absolut(t)
        power_pred = predict_next_power(model, input_seq, scalers)
        predictions.append(power_pred)
        
        # 3. Update sequence untuk timestep berikutnya (t+1)
        if t < n_steps - 1:
            next_features = scenario_data[t + 1]
            next_row = np.array([*next_features, power_pred])
            current_sequence = np.vstack([current_sequence[1:], next_row])

    return np.asarray(predictions, dtype=float)


# ---------------------------------------------------------------------------
# Main — contoh penggunaan inferensi
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ensure_directories()
    enable_gpu_memory_growth()
    verify_setup()
    logger.info("Modul predict.py siap — gunakan forecast_example.py untuk simulasi 10 menit.")
