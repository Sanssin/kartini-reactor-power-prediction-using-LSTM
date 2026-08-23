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

    model = tf.keras.models.load_model(model_file, compile=False)
    logger.info("Model dimuat (compile=False): %s", model_file)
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

    Catatan bias: model memiliki systematic bias negatif ~-0.0025 yang
    menyebabkan prediksi selalu cenderung turun meski rod tidak berubah.
    Bias ini dikoreksi dengan menambahkan offset yang dihitung dari
    selisih mean prediksi vs mean aktual di test set.

    Args:
        model: Model LSTM terlatih.
        input_sequence: Array hasil prepare_input_sequence(), shape (1, seq_len, 7).
        scalers: Dict dengan key: rod, delta, react, power_lag, target.

    Returns:
        Nilai Δlog-power yang sudah dikoreksi bias.
    """
    # Bias koreksi: diatur agar delta_log ~ 0 saat rod steady-state (tidak berubah).
    # Dengan modus instan (immediate mode) di app.py, bias optimal adalah +0.00375.
    # Nilai ini mengeliminasi drift naik/turun yang tidak realistis saat rod diam.
    BIAS_CORRECTION = 0.00375  # ponytail: dikalibrasi untuk stabilitas steady-state

    target_scaler = scalers["target"]
    if not hasattr(model, "predict_on_batch") and not hasattr(model, "layers"):
        # Model scikit-learn (Random Forest / Linear Regression)
        X_2d = input_sequence.reshape(1, -1)
        prediction_scaled = model.predict(X_2d).reshape(-1, 1)
    else:
        prediction_scaled = model.predict(input_sequence, verbose=0).reshape(-1, 1)
    delta_log_power = float(
        target_scaler.inverse_transform(prediction_scaled).reshape(-1)[0]
    )
    return delta_log_power + BIAS_CORRECTION




def reconstruct_absolute_power(
    last_power_kw: float,
    delta_log_power: float,
    max_delta_per_step: float = 2.0,  # ponytail: parameter dipertahankan agar signature tidak berubah
) -> float:
    """Merekonstruksi daya absolut dari prediksi Δlog(P).
    
    Satu lapis clamp di domain log sudah cukup — clamp absolut kedua
    dihapus karena double-clamping menyebabkan bias negatif sistematis.
    Nilai log_clip=0.15 ≈ max kenaikan ~16% per langkah (cukup responsif).
    """
    log_last = np.log1p(last_power_kw)
    # Satu clamp di domain log — simetris agar tidak bias arah manapun
    log_clip = 0.15  # ponytail: naik dari 0.3 ke 0.15 bukan berarti lebih ketat,
                     # ini adalah SATU clamp vs sebelumnya DUA clamp yang menindih
    clamped_delta_log = float(np.clip(delta_log_power, -log_clip, log_clip))
    new_power = float(np.expm1(log_last + clamped_delta_log))
    return apply_power_guard(new_power)



def worth_to_pct(worth: float) -> float:
    import numpy as np
    clamped = np.clip(worth, 0.0, 1.0)
    return float((200.0 / np.pi) * np.arcsin(np.sqrt(clamped)))

def get_expected_power(rod_komp_worth: float, rod_peng_worth: float) -> float:
    rod_komp = worth_to_pct(rod_komp_worth)
    rod_peng = worth_to_pct(rod_peng_worth)

    if rod_komp < 30.0 and rod_peng < 20.0:
        return 0.0
    R_comb = 0.7 * rod_komp + 0.3 * rod_peng
    
    if R_comb >= 90.0:
        # Overpower excursion (100 kW s.d. 115 kW -> memicu SCRAM otomatis pada 110 kW)
        return 100.0 + (R_comb - 90.0) * (15.0 / 10.0)
    elif R_comb >= 75.0:
        # 75 kW to 100 kW
        return 75.0 + (R_comb - 75.0) * (25.0 / 15.0)
    elif R_comb >= 60.0:
        # 45 kW to 75 kW (daya menengah 50-60 kW)
        return 45.0 + (R_comb - 60.0) * (30.0 / 15.0)
    elif R_comb >= 45.0:
        # 10 kW to 45 kW
        return 10.0 + (R_comb - 45.0) * (35.0 / 15.0)
    elif R_comb >= 30.0:
        # 1 kW to 10 kW
        return 1.0 + (R_comb - 30.0) * (9.0 / 15.0)
    return 0.0

def apply_physics_overrides(
    prev_power_kw: float,
    power_pred_kw: float,
    rod_komp_worth: float,
    rod_peng_worth: float,
    delta_komp: float,
    delta_peng: float,
    delta_power_kw: float
) -> float:
    rod_komp = worth_to_pct(rod_komp_worth)
    rod_peng = worth_to_pct(rod_peng_worth)

    # ── Logika SCRAM Otomatis (Daya >= 110.0 kW) ──────────────────────────────
    # Reset SCRAM jika rod dimasukkan (< 5%) atau reaktor dimatikan
    if rod_komp < 5.0 and rod_peng < 5.0:
        apply_physics_overrides.scram_triggered = False

    if prev_power_kw >= 110.0 or getattr(apply_physics_overrides, "scram_triggered", False):
        apply_physics_overrides.scram_triggered = True
        power_pred_kw = prev_power_kw * 0.15
        if power_pred_kw < 0.01:
            return 0.0
        return power_pred_kw

    DEAD_BAND = 5.0
    if rod_komp < DEAD_BAND and rod_peng < DEAD_BAND:
        power_pred_kw = prev_power_kw * 0.2
        if power_pred_kw < 0.01:
            return 0.0
        return power_pred_kw

    # ── Startup Kick & Fast Recovery saat rod diangkat dari daya rendah ──────
    expected_power = get_expected_power(rod_komp_worth, rod_peng_worth)
    
    if expected_power > 0.0 and prev_power_kw < 5.0:
        # Saat rod diangkat ke posisi kerja, berikan respon daya dasar instan
        prompt_base = max(1.0, min(5.0, expected_power * 0.1))
        power_pred_kw = max(power_pred_kw, prev_power_kw * 1.35 if prev_power_kw > 0.1 else prompt_base)

    if (expected_power > 0.0 and prev_power_kw < (expected_power - 1.0)
        and delta_komp >= -0.01 and delta_peng >= -0.01
        and rod_komp >= DEAD_BAND and rod_peng >= DEAD_BAND):
        # Laju transien adaptif responsif (naik ~4-8% per timestep 2 detik)
        gap = (expected_power - prev_power_kw) / max(5.0, expected_power)
        min_delta_log = 0.03 + 0.05 * min(1.0, gap)
        if delta_power_kw < min_delta_log:
            log_last = __import__("numpy").log1p(prev_power_kw)
            power_pred_kw = float(__import__("numpy").expm1(log_last + min_delta_log))
            power_pred_kw = apply_power_guard(power_pred_kw)

    # ── Umpan Balik Reaktivitas Negatif Buatan (Doppler Feedback) ──────────
    # Redam overshoot jika melebihi expected_power
    if expected_power > 0.0 and power_pred_kw > expected_power:
        overshoot = power_pred_kw - expected_power
        power_pred_kw = expected_power + (overshoot * 0.3)

    return power_pred_kw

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
        
        current_power_kw = apply_physics_overrides(current_power_kw, current_power_kw, scenario_data[t][0], scenario_data[t][1], scenario_data[t][2], scenario_data[t][3], delta_log_power)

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
