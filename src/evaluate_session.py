"""
Modul: evaluate_session.py
Deskripsi: Evaluasi model pada satu sesi operasi penuh untuk melihat kemampuan model
           dalam menangkap pola daya reaktor dan mendeteksi overfitting/error akumulatif.
           Membandingkan Daya Aktual vs Prediksi One-Step vs Prediksi Autoregresif.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from preprocessing import (
    IDX_DELTA_COLS,
    IDX_ROD_COLS,
    IDX_TEMP_COL,
    FEATURE_COLS,
    SESSION_COL,
    SEQUENCE_LENGTH,
    TARGET_COL,
    clean_data,
    compute_delta_features,
    create_sequences_for_session,
    load_merged_data,
)
from predict import (
    apply_power_guard,
    load_inference_scalers,
    load_model,
    predict_multi_step,
)
from runtime_env import (
    MODEL_DIR,
    PROCESSED_DIR,
    RESULT_DIR,
    enable_gpu_memory_growth,
    ensure_directories,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


def _scale_sequences_batch(
    X_session: np.ndarray,
    scalers: dict,
) -> np.ndarray:
    """Menerapkan 4-scaler ke seluruh batch sequences secara efisien.

    Args:
        X_session: Array raw sequences shape (n_samples, seq_len, n_features).
        scalers: Dict berisi rod, delta, temp, target scalers.

    Returns:
        Array scaled shape sama dengan X_session.
    """
    n_samples, seq_len, n_features = X_session.shape
    X_2d = X_session.copy().astype(float).reshape(n_samples * seq_len, n_features)

    X_2d[:, IDX_ROD_COLS]   = scalers["rod"].transform(X_2d[:, IDX_ROD_COLS])
    X_2d[:, IDX_DELTA_COLS] = scalers["delta"].transform(X_2d[:, IDX_DELTA_COLS])
    X_2d[:, IDX_TEMP_COL]   = scalers["temp"].transform(X_2d[:, IDX_TEMP_COL])
    X_2d[:, -1]              = scalers["target"].transform(
        X_2d[:, -1].reshape(-1, 1)
    ).reshape(-1)

    return X_2d.reshape(n_samples, seq_len, n_features)


def run_session_evaluation(session_id: str | None = None) -> None:
    """Mengevaluasi performa model pada satu sesi operasi penuh.

    Membandingkan tiga jenis prediksi:
    - Aktual: nilai daya yang benar-benar terjadi.
    - One-Step: model diberi input aktual setiap timestep, prediksi 1 langkah ke depan.
    - Autoregresif: model memakai prediksinya sendiri sebagai input (realistic scenario).

    Args:
        session_id: ID sesi yang akan dievaluasi. Jika None, pilih sesi terpanjang.
    """
    ensure_directories()
    enable_gpu_memory_growth()

    # 1. Load Model dan Scaler
    model_path = MODEL_DIR / "neutron_best.keras"
    if not model_path.exists():
        logger.error("Model tidak ditemukan di %s. Jalankan training terlebih dahulu.", model_path)
        return

    model = load_model(model_path)
    scalers = load_inference_scalers()  # dict: {"rod", "delta", "temp", "target"}
    logger.info("Model dan 4 scaler berhasil dimuat.")

    # 2. Load dan Persiapkan Data (dengan delta features!)
    logger.info("Memuat dan membersihkan data...")
    df = load_merged_data(PROCESSED_DIR / "merged_kartini.csv")
    df = clean_data(df)
    df = compute_delta_features(df)  # WAJIB: tambahkan delta_comp_rod & delta_reg_rod

    # Pilih sesi
    if session_id is None:
        session_counts = df[SESSION_COL].value_counts()
        session_id = session_counts.index[0]
        logger.info(
            "Otomatis memilih sesi terpanjang: %s (%s baris)",
            session_id,
            session_counts.iloc[0],
        )

    session_df = df[df[SESSION_COL] == session_id].copy().reset_index(drop=True)
    if len(session_df) <= SEQUENCE_LENGTH:
        logger.error(
            "Sesi %s terlalu pendek (%s baris <= SEQUENCE_LENGTH %s).",
            session_id, len(session_df), SEQUENCE_LENGTH,
        )
        return

    input_cols = FEATURE_COLS + [TARGET_COL]  # 6 kolom
    session_data = session_df[input_cols].to_numpy(dtype=float)

    # 3. Prediksi One-Step-Ahead (batch)
    X_session, y_actual = create_sequences_for_session(session_data, SEQUENCE_LENGTH)
    if len(X_session) == 0:
        logger.error("Tidak ada sequence yang terbentuk untuk sesi %s.", session_id)
        return

    logger.info("Menjalankan prediksi One-Step untuk %s sampel...", len(X_session))
    X_scaled = _scale_sequences_batch(X_session, scalers)
    y_pred_scaled = model.predict(X_scaled, verbose=0).reshape(-1, 1)
    y_pred_kw = scalers["target"].inverse_transform(y_pred_scaled).reshape(-1)
    one_step_powers = np.array([apply_power_guard(p) for p in y_pred_kw])
    actual_powers   = y_actual.astype(float)

    # 4. Prediksi Autoregresif (multi-step, umpan balik)
    # initial_sequence: 6 kolom (FEATURE_COLS + TARGET_COL), shape (seq_len, 6)
    initial_sequence = session_data[:SEQUENCE_LENGTH]
    # scenario_data: 5 kolom (FEATURE_COLS saja, tanpa power), shape (n_steps, 5)
    scenario_data = session_df[FEATURE_COLS].values[SEQUENCE_LENGTH:]

    logger.info("Menjalankan prediksi Autoregresif untuk %s langkah...", len(scenario_data))
    autoregressive_powers = predict_multi_step(
        model=model,
        initial_sequence=initial_sequence,
        scenario_data=scenario_data,
        scalers=scalers,
    )

    # 5. Hitung Metrik
    min_len    = min(len(actual_powers), len(one_step_powers), len(autoregressive_powers))
    y_true     = actual_powers[:min_len]
    y_one_step = np.asarray(one_step_powers[:min_len], dtype=float)
    y_auto     = np.asarray(autoregressive_powers[:min_len], dtype=float)

    rmse_one  = float(np.sqrt(mean_squared_error(y_true, y_one_step)))
    mae_one   = float(mean_absolute_error(y_true, y_one_step))
    rmse_auto = float(np.sqrt(mean_squared_error(y_true, y_auto)))
    mae_auto  = float(mean_absolute_error(y_true, y_auto))

    logger.info("METRIK SESI %s:", session_id)
    logger.info("One-Step      → RMSE: %.4f kW  |  MAE: %.4f kW", rmse_one, mae_one)
    logger.info("Autoregresif  → RMSE: %.4f kW  |  MAE: %.4f kW", rmse_auto, mae_auto)

    # 6. Plotting
    time_steps = np.arange(min_len) * 2  # 2 detik per step

    plt.figure(figsize=(15, 10))

    # Subplot 1: Daya (kW)
    plt.subplot(2, 1, 1)
    plt.plot(time_steps, y_true,     label="Aktual",
             color="black", linewidth=2, alpha=0.85)
    plt.plot(time_steps, y_one_step, label=f"One-Step (RMSE={rmse_one:.2f} kW)",
             color="royalblue", linestyle="--", alpha=0.8)
    plt.plot(time_steps, y_auto,     label=f"Autoregresif (RMSE={rmse_auto:.2f} kW)",
             color="orangered", linewidth=1.5)
    plt.title(f"Evaluasi Sesi Operasi: {session_id}")
    plt.ylabel("Daya Reaktor (kW)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Subplot 2: Posisi Batang Kendali (selama segmen evaluasi)
    plt.subplot(2, 1, 2)
    rod_cols_display = ["compensation_rod_pct", "regulator_rod_pct"]
    for col in rod_cols_display:
        if col in session_df.columns:
            rod_vals = session_df[col].values[SEQUENCE_LENGTH:SEQUENCE_LENGTH + min_len]
            plt.plot(time_steps, rod_vals, label=col)
    plt.xlabel("Waktu (detik)")
    plt.ylabel("Posisi Batang (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = RESULT_DIR / f"eval_session_{session_id}.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    logger.info("Plot evaluasi disimpan di: %s", plot_path)


if __name__ == "__main__":
    run_session_evaluation()
