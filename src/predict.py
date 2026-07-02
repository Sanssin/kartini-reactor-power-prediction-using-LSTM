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

from preprocessing import (
    load_scaler,
    SEQUENCE_LENGTH,
    IDX_ROD_COLS,
    IDX_DELTA_COLS,
    IDX_REACT_COLS,
    IDX_POWER_LAG_COL,
)
from runtime_env import MODEL_DIR, PROCESSED_DIR

logger = logging.getLogger(__name__)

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
        Dict berisi 4 scaler: rod, delta, power_lag, target.
        - rod       : MinMaxScaler untuk posisi rod (0–100%)
        - delta     : MinMaxScaler untuk laju perubahan rod ([-1,1])
        - power_lag : StandardScaler untuk daya absolut di X (input lag)
        - target    : StandardScaler untuk Δpower (output prediksi)
    """
    return {
        "rod":       load_scaler(PROCESSED_DIR / "rod_scaler.pkl"),
        "delta":     load_scaler(PROCESSED_DIR / "delta_scaler.pkl"),
        "react":     load_scaler(PROCESSED_DIR / "react_scaler.pkl"),
        "power_lag": load_scaler(PROCESSED_DIR / "power_lag_scaler.pkl"),
        "target":    load_scaler(PROCESSED_DIR / "target_scaler.pkl"),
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

    Setiap baris dalam sequence berisi:
        [comp_rod, reg_rod, delta_comp, delta_reg, power_lag]
    pada timestep yang sama (5 kolom, tanpa fuel_temp_c).

    Args:
        raw_sequence: Array/list shape (seq_len, 5) — nilai BELUM di-scale.
        scalers: Dict berisi scaler rod, delta, power_lag, dan target.
        seq_len: Panjang sequence yang diharapkan model.

    Returns:
        Array shape (1, seq_len, 5) siap untuk model.predict().
    """
    sequence = np.asarray(raw_sequence, dtype=float)
    if sequence.ndim != 2 or sequence.shape[1] != 7:
        raise ValueError(
            f"raw_sequence harus 2D dengan 7 kolom "
            f"[rod×2, delta×2, react×2, power_lag], diterima shape {sequence.shape}."
        )
    if sequence.shape[0] != seq_len:
        raise ValueError(
            f"Panjang raw_sequence harus {seq_len}, diterima {sequence.shape[0]}."
        )

    scaled_sequence = sequence.copy()

    # Scale menggunakan scaler per kelompok kolom
    scaled_sequence[:, IDX_ROD_COLS]      = scalers["rod"].transform(
        scaled_sequence[:, IDX_ROD_COLS]
    )
    scaled_sequence[:, IDX_DELTA_COLS]    = scalers["delta"].transform(
        scaled_sequence[:, IDX_DELTA_COLS]
    )
    scaled_sequence[:, IDX_REACT_COLS]    = scalers["react"].transform(
        scaled_sequence[:, IDX_REACT_COLS]
    )
    # transform langsung tanpa reshape tambahan karena shape sudah (n, 1)
    scaled_sequence[:, IDX_POWER_LAG_COL] = scalers["power_lag"].transform(
        scaled_sequence[:, IDX_POWER_LAG_COL]
    )

    return scaled_sequence.reshape(1, seq_len, 7)


# ---------------------------------------------------------------------------
# 3. Prediksi
# ---------------------------------------------------------------------------

def predict_next_delta_power(
    model: tf.keras.Model,
    input_sequence: np.ndarray,
    scalers: dict,
) -> float:
    """Memprediksi satu nilai Δpower berikutnya dari sequence input.

    Model mengeluarkan Δpower (perubahan daya) dalam skala normalized.
    Fungsi ini mengembalikan nilai dalam satuan kW sesungguhnya.

    Args:
        model: Model LSTM terlatih.
        input_sequence: Array hasil prepare_input_sequence(), shape (1, seq_len, 5).
        scalers: Dict dengan key: rod, delta, power_lag, target.

    Returns:
        Nilai Δpower dalam kW (bisa positif maupun negatif).
        Konversi ke absolute power: power_t = power_(t-1) + Δpower.
    """
    target_scaler = scalers["target"]
    prediction_scaled = model.predict(input_sequence, verbose=0).reshape(-1, 1)
    delta_log_power = float(
        target_scaler.inverse_transform(prediction_scaled).reshape(-1)[0]
    )
    return delta_log_power


def reconstruct_absolute_power(
    last_power_kw: float,
    delta_log_power: float,
    max_delta_per_step: float = 2.0,
) -> float:
    """Merekonstruksi daya absolut dari prediksi Δlog(P)."""
    import numpy as np
    log_last = np.log1p(last_power_kw)
    
    # Mencegah lonjakan logaritma terlalu ekstrem.
    # Nilai 0.3 ≈ maks kenaikan ~35% daya per langkah (cukup responsif untuk startup)
    clamped_delta_log = float(np.clip(delta_log_power, -0.3, 0.3))
    log_new = log_last + clamped_delta_log
    new_power = np.expm1(log_new)
    
    # Pastikan delta absolut tidak melebihi max_delta_per_step
    delta_abs = new_power - last_power_kw
    clamped_abs = float(np.clip(delta_abs, -max_delta_per_step, max_delta_per_step))
    
    return apply_power_guard(last_power_kw + clamped_abs)


def predict_multi_step(
    model: tf.keras.Model,
    initial_sequence: np.ndarray,
    scenario_data: np.ndarray,
    scalers: dict,
    initial_power_kw: float = None,
) -> np.ndarray:
    """Memprediksi daya ke depan secara autoregresif berdasarkan skenario rod.

    Model memprediksi Δlog-power per step; fungsi ini mengakumulasi delta
    untuk menghasilkan prediksi daya absolut (kW).

    Args:
        model: Model LSTM terlatih.
        initial_sequence: Sequence awal shape (seq_len, 7) — nilai RAW (belum di-scale).
                          Kolom: [comp_rod, reg_rod, delta_comp, delta_reg,
                                  react_comp, react_reg, power_lag]
        scenario_data: Array data masa depan shape (n_steps, 6).
                       Kolom: [comp_rod, reg_rod, delta_comp, delta_reg,
                               react_comp, react_reg]
                       Tip: gunakan np.tile(initial_sequence[-1, :6], (N_STEPS, 1))
                       untuk skenario rod konstan.
        scalers: Dict berisi scaler.
        initial_power_kw: Daya absolut pada akhir initial_sequence (kW).
                          Jika None, diambil dari kolom terakhir initial_sequence.

    Returns:
        Array daya absolut (kW) sepanjang len(scenario_data).
    """
    n_steps = len(scenario_data)
    abs_predictions: list[float] = []

    current_sequence = initial_sequence.copy()
    if initial_power_kw is None:
        initial_power_kw = float(current_sequence[-1, -1])
    current_power_kw = float(initial_power_kw)

    for t in range(n_steps):
        # 1. Siapkan input (scale) — shape (seq_len, 7)
        input_seq = prepare_input_sequence(current_sequence, scalers, SEQUENCE_LENGTH)

        # 2. Prediksi Δlog-power
        delta_log_power = predict_next_delta_power(model, input_seq, scalers)

        # 3. Rekonstruksi ke absolute power
        current_power_kw = reconstruct_absolute_power(current_power_kw, delta_log_power)
        abs_predictions.append(current_power_kw)

        # 4. Update sequence untuk step berikutnya
        if t < n_steps - 1:
            # Ambil 6 kolom fitur dari skenario berikutnya
            next_rod = scenario_data[t + 1][:6]
            comp_rod, reg_rod, delta_comp, delta_reg = next_rod[0], next_rod[1], next_rod[2], next_rod[3]
            # Hitung ulang reactivity proxy dengan power terkini
            react_comp = delta_comp * current_power_kw
            react_reg  = delta_reg  * current_power_kw
            next_row = np.array([
                comp_rod, reg_rod,
                delta_comp, delta_reg,
                react_comp, react_reg,
                current_power_kw,
            ])
            current_sequence = np.vstack([current_sequence[1:], next_row])

    return np.asarray(abs_predictions, dtype=float)



# ---------------------------------------------------------------------------
# Main — contoh penggunaan inferensi
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from runtime_env import enable_gpu_memory_growth, ensure_directories, verify_setup
    ensure_directories()
    enable_gpu_memory_growth()
    verify_setup()
    logger.info("Modul predict.py siap — gunakan forecast_example.py untuk simulasi 10 menit.")
