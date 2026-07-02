"""
Modul: evaluate.py
Deskripsi: Evaluasi performa model LSTM pada data test Reaktor Kartini.
           Menghitung metrik kuantitatif dan menghasilkan visualisasi prediksi.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from preprocessing import load_scaler, load_splits
from runtime_env import (
    MODEL_DIR,
    PROCESSED_DIR,
    RESULT_DIR,
    SPLITS_DIR,
    enable_gpu_memory_growth,
    ensure_directories,
    verify_setup,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Metrik Evaluasi
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Menghitung metrik evaluasi standar untuk regresi time series.

    Semua input harus sudah dalam satuan asli (kW), bukan nilai yang dinormalisasi.

    Args:
        y_true: Array nilai daya reaktor (kW) aktual dalam kW.
        y_pred: Array nilai daya reaktor (kW) prediksi dalam kW.

    Returns:
        Dict berisi nilai RMSE, MAE, MAPE, dan R².
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true dan y_pred harus memiliki shape yang sama.")

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    denominator = np.where(np.abs(y_true) < 1e-8, np.nan, np.abs(y_true))
    mape = float(np.nanmean(np.abs((y_true - y_pred) / denominator)) * 100)
    r2 = float(r2_score(y_true, y_pred))

    metrics = {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}
    logger.info(
        "Metrik evaluasi | RMSE: %.6f | MAE: %.6f | MAPE: %.6f%% | R2: %.6f",
        rmse,
        mae,
        mape,
        r2,
    )
    return metrics


def save_metrics(metrics: dict[str, float], output_path: str | Path) -> None:
    """Menyimpan dict metrik evaluasi ke file JSON.

    Args:
        metrics: Dict hasil compute_metrics().
        output_path: Path file JSON tujuan (misal: results/metrics.json).
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    logger.info("Metrik tersimpan: %s", output_file)


# ---------------------------------------------------------------------------
# 2. Prediksi pada Data Test
# ---------------------------------------------------------------------------

def predict_on_test(
    model: tf.keras.Model,
    X_test: np.ndarray,
    scaler: MinMaxScaler | StandardScaler,
) -> tuple[np.ndarray, np.ndarray]:
    """Menjalankan prediksi model pada data test dan melakukan inverse transform.

    Args:
        model: Model LSTM yang sudah dilatih.
        X_test: Array input test, shape (n_samples, seq_len, n_features).
        scaler: Objek Scaler yang di-fit pada data training.

    Returns:
        Tuple (y_pred_kw, y_pred_normalized):
            y_pred_kw: Prediksi dalam satuan kW (setelah inverse transform).
            y_pred_normalized: Prediksi dalam skala ternormalisasi.
    """
    y_pred_normalized = model.predict(X_test, verbose=0).reshape(-1)
    y_pred_kw = scaler.inverse_transform(y_pred_normalized.reshape(-1, 1)).reshape(-1)
    return y_pred_kw, y_pred_normalized


# ---------------------------------------------------------------------------
# 3. Visualisasi
# ---------------------------------------------------------------------------

def plot_predictions(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
    title: str = "Prediksi vs Aktual — Daya Reaktor Kartini",
) -> None:
    """Membuat plot perbandingan nilai daya reaktor (kW) aktual vs prediksi model.

    Args:
        y_true_kw: Array nilai aktual dalam kW.
        y_pred_kw: Array nilai prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_prediksi.png).
        title: Judul plot.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    rmse = float(np.sqrt(mean_squared_error(y_true_kw, y_pred_kw)))
    mae = float(mean_absolute_error(y_true_kw, y_pred_kw))

    plt.figure(figsize=(12, 5))
    plt.plot(y_true_kw, label="Aktual", color="royalblue", linewidth=1.2)
    plt.plot(y_pred_kw, label="Prediksi", color="orangered", linewidth=1.2, alpha=0.9)
    plt.title(title)
    plt.xlabel("Timestep")
    plt.ylabel("Daya (kW)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.text(
        0.01,
        0.95,
        f"RMSE: {rmse:.3f} | MAE: {mae:.3f}",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "gray"},
    )
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    logger.info("Plot prediksi tersimpan: %s", output_file)


def plot_scatter(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
) -> None:
    """Membuat scatter plot aktual vs prediksi untuk analisis korelasi.

    Titik yang dekat dengan garis diagonal y=x menandakan prediksi yang baik.

    Args:
        y_true_kw: Array nilai aktual dalam kW.
        y_pred_kw: Array nilai prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_scatter.png).
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    r2 = float(r2_score(y_true_kw, y_pred_kw))
    min_val = float(min(np.min(y_true_kw), np.min(y_pred_kw)))
    max_val = float(max(np.max(y_true_kw), np.max(y_pred_kw)))

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_kw, y_pred_kw, s=8, alpha=0.35, color="teal")
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black", linewidth=1.2)
    plt.xlabel("Aktual (kW)")
    plt.ylabel("Daya (kW)")
    plt.title(f"Scatter Aktual vs Prediksi (R²={r2:.4f})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    logger.info("Plot scatter tersimpan: %s", output_file)


def plot_residuals(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    output_path: str | Path,
) -> None:
    """Membuat plot residual (error = aktual - prediksi) sepanjang waktu.

    Membantu mengidentifikasi apakah model memiliki bias sistematis
    pada kondisi operasi tertentu (misal: daya tinggi vs rendah).

    Args:
        y_true_kw: Array nilai daya reaktor (kW) aktual dalam kW.
        y_pred_kw: Array nilai daya reaktor (kW) prediksi dalam kW.
        output_path: Path file gambar tujuan (misal: results/plot_residual.png).
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    residuals = y_true_kw - y_pred_kw
    timesteps = np.arange(len(residuals))

    plt.figure(figsize=(12, 5))
    plt.plot(timesteps, residuals, color="purple", linewidth=1.0, label="Residual (aktual - prediksi)")
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    plt.fill_between(timesteps, residuals, 0.0, where=(residuals >= 0).tolist(), color="green", alpha=0.2)
    plt.fill_between(timesteps, residuals, 0.0, where=(residuals < 0).tolist(), color="red", alpha=0.2)
    plt.xlabel("Timestep")
    plt.ylabel("Daya (kW)")
    plt.title("Residual Daya Reaktor (kW) Sepanjang Waktu")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    logger.info("Plot residual tersimpan: %s", output_file)


# ---------------------------------------------------------------------------
# Main — jalankan full evaluasi pipeline
# ---------------------------------------------------------------------------

def run_evaluation_pipeline(model_path: str | Path, model_name: str = "neutron") -> None:
    """Menjalankan seluruh pipeline evaluasi: prediksi → rekonstruksi daya → metrik → visualisasi.

    Evaluasi dilakukan pada domain DAYA ABSOLUT (kW), bukan delta,
    agar metrik R², RMSE, MAE merepresentasikan akurasi prediksi daya reaktor
    yang sesungguhnya dan dapat dibandingkan dengan literatur.

    Args:
        model_path: Path ke file model .keras yang akan dievaluasi.
        model_name: Nama versi model, digunakan untuk penamaan file output.
    """
    from preprocessing import IDX_POWER_LAG_COL
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_file}")

    logger.info("=== Memulai evaluasi model: %s ===", model_name)
    ensure_directories()
    enable_gpu_memory_growth()
    verify_setup()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(model_file)
    splits = load_splits(SPLITS_DIR)
    X_test = splits["X_test"]   # shape: (n, seq_len, 7) — sudah di-scale
    y_test = splits["y_test"]   # shape: (n,) — Δlog-power, sudah di-scale
    target_scaler = load_scaler(PROCESSED_DIR / "target_scaler.pkl")
    power_lag_scaler = load_scaler(PROCESSED_DIR / "power_lag_scaler.pkl")

    # ── Prediksi Δlog-power (domain model) ──────────────────────────────────
    y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1, 1)
    y_pred_delta_log = target_scaler.inverse_transform(y_pred_scaled).reshape(-1)
    y_true_delta_log = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).reshape(-1)

    # ── Rekonstruksi ke Daya Absolut (kW) ───────────────────────────────────
    # Ambil power_lag dari timestep terakhir sequence (kolom IDX_POWER_LAG_COL)
    # X_test shape: (n, seq_len, 7) → ambil timestep -1 (paling akhir)
    power_lag_scaled = X_test[:, -1, IDX_POWER_LAG_COL[0]].reshape(-1, 1)
    power_lag_kw = power_lag_scaler.inverse_transform(power_lag_scaled).reshape(-1)

    # P_pred = expm1(log1p(P_lag) + Δlog_pred)
    # P_true = expm1(log1p(P_lag) + Δlog_true)
    log_last      = np.log1p(np.clip(power_lag_kw, 0, None))
    pred_power_kw = np.expm1(log_last + y_pred_delta_log)
    true_power_kw = np.expm1(log_last + y_true_delta_log)

    # Clamp ke batas fisika reaktor
    pred_power_kw = np.clip(pred_power_kw, 0.0, 250.0)
    true_power_kw = np.clip(true_power_kw, 0.0, 250.0)

    logger.info("Rekonstruksi daya selesai: pred range [%.2f, %.2f] kW | true range [%.2f, %.2f] kW",
                pred_power_kw.min(), pred_power_kw.max(),
                true_power_kw.min(), true_power_kw.max())

    # ── Hitung Metrik pada Domain Daya Absolut (kW) ─────────────────────────
    metrics = compute_metrics(y_true=true_power_kw, y_pred=pred_power_kw)
    save_metrics(metrics, RESULT_DIR / f"{model_name}_metrics.json")

    # Juga simpan metrik delta (opsional, untuk perbandingan internal)
    metrics_delta = compute_metrics(y_true=y_true_delta_log, y_pred=y_pred_delta_log)
    save_metrics(metrics_delta, RESULT_DIR / f"{model_name}_metrics_delta.json")
    logger.info("Metrik delta (internal): RMSE=%.6f | MAE=%.6f | R²=%.6f",
                metrics_delta["rmse"], metrics_delta["mae"], metrics_delta["r2"])

    # ── Visualisasi ─────────────────────────────────────────────────────────
    plot_predictions(true_power_kw, pred_power_kw, RESULT_DIR / f"{model_name}_pred_vs_actual.png")
    plot_scatter(true_power_kw, pred_power_kw, RESULT_DIR / f"{model_name}_scatter.png")
    plot_residuals(true_power_kw, pred_power_kw, RESULT_DIR / f"{model_name}_residuals.png")
    logger.info("=== Evaluasi selesai: %s ===", model_name)



if __name__ == "__main__":
    run_evaluation_pipeline(
        model_path=MODEL_DIR / "neutron_best.keras",
        model_name="neutron"
    )

# ---------------------------------------------------------------------------
# 4. Evaluasi Sesi Tunggal (Single Session)
# ---------------------------------------------------------------------------
def evaluate_single_session(
    session_id: str,
    model_path: str | Path,
    merged_data_path: str | Path = PROCESSED_DIR / "merged_kartini.csv",
) -> None:
    """Melakukan prediksi dan evaluasi pada satu sesi spesifik.
    Termasuk membuat visualisasi prediksi vs aktual.

    Args:
        session_id: ID Sesi (contoh: '2022_03_30_sub0').
        model_path: Path ke model terlatih.
        merged_data_path: Path ke dataset merged.
    """
    import pandas as pd
    from preprocessing import (
        load_merged_data, filter_operational_power, clean_data,
        compute_delta_features, create_sequences_for_session,
        FEATURE_COLS, TARGET_COL, SESSION_COL, TIME_COL, SEQUENCE_LENGTH,
        IDX_ROD_COLS, IDX_DELTA_COLS, IDX_REACT_COLS, IDX_POWER_LAG_COL
    )
    from predict import load_inference_scalers
    
    model_file = Path(model_path)
    if not model_file.exists():
        logger.error(f"Model tidak ditemukan: {model_file}")
        return
        
    df_raw = load_merged_data(merged_data_path)
    df_raw = filter_operational_power(df_raw)
    df_clean = clean_data(df_raw)
    df_clean = compute_delta_features(df_clean)
    if 'fuel_temp_c' not in df_clean.columns:
        df_clean['fuel_temp_c'] = 35.0
        
    df_sesi = df_clean[df_clean[SESSION_COL] == session_id].copy()
    if len(df_sesi) == 0:
        logger.error(f"Sesi '{session_id}' tidak ditemukan atau terlalu pendek.")
        return

    logger.info(f"Sesi: {session_id} | Baris: {len(df_sesi)} | Rentang: {df_sesi[TIME_COL].min()} -> {df_sesi[TIME_COL].max()}")
    
    scalers = load_inference_scalers()
    model = tf.keras.models.load_model(model_file)
    
    input_cols = FEATURE_COLS + [TARGET_COL]
    data_raw = df_sesi[input_cols].to_numpy(dtype=float)

    # ── Scale fitur untuk X (PERSIS seperti apply_global_scaling di preprocessing) ──
    # Kolom power_lag (kolom terakhir) di-scale dengan power_lag_scaler untuk INPUT model.
    # CATATAN: kolom terakhir TIDAK di-scale dengan target_scaler di sini,
    #          karena target_scaler digunakan untuk Δlog-power (y), BUKAN power absolut.
    data_scaled = data_raw.copy()
    data_scaled[:, IDX_ROD_COLS]      = scalers["rod"].transform(data_raw[:, IDX_ROD_COLS])
    data_scaled[:, IDX_DELTA_COLS]    = scalers["delta"].transform(data_raw[:, IDX_DELTA_COLS])
    data_scaled[:, IDX_REACT_COLS]    = scalers["react"].transform(data_raw[:, IDX_REACT_COLS])
    data_scaled[:, IDX_POWER_LAG_COL] = scalers["power_lag"].transform(data_raw[:, IDX_POWER_LAG_COL])
    # Kolom -1 (power_lag) di data_scaled kini sudah di-scale → siap jadi input X model

    # ── Bangun X dan y SECARA TERPISAH (seperti pipeline training) ──────────────
    n = len(data_raw)
    n_seqs = n - SEQUENCE_LENGTH
    if n_seqs <= 0:
        logger.error("Sesi terlalu pendek untuk sequence length yang diminta.")
        return

    X_list, y_list = [], []
    for i in range(n_seqs):
        # X: fitur scaled (termasuk power_lag scaled di kolom terakhir)
        X_list.append(data_scaled[i : i + SEQUENCE_LENGTH, :])
        # y: Δlog dari RAW power kW — identik dengan cara training di preprocessing.py
        p_t1 = float(data_raw[i + SEQUENCE_LENGTH,     -1])
        p_t0 = float(data_raw[i + SEQUENCE_LENGTH - 1, -1])
        y_list.append(np.log1p(max(p_t1, 0.0)) - np.log1p(max(p_t0, 0.0)))

    X_sesi          = np.array(X_list, dtype=np.float32)
    y_delta_log_raw = np.array(y_list, dtype=np.float32)   # Δlog(power_kw) — belum di-scale

    # Scale y dengan target_scaler (sama seperti training)
    y_scaled = scalers["target"].transform(y_delta_log_raw.reshape(-1, 1)).reshape(-1)

    # ── Prediksi ─────────────────────────────────────────────────────────────────
    y_pred_scaled    = model.predict(X_sesi, verbose=0)
    y_pred_delta_log = scalers["target"].inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).reshape(-1)
    y_true_delta_log = y_delta_log_raw   # sudah dalam satuan Δlog(kW), tidak perlu inverse

    # ── Rekonstruksi ke Daya Absolut (kW) ────────────────────────────────────────
    # P_pred = expm1(log1p(P_lag_raw) + Δlog_pred)
    # P_true = daya terukur sesungguhnya (kolom terakhir data_raw)
    power_lag_raw = data_raw[SEQUENCE_LENGTH - 1 : -1, -1]
    log_last      = np.log1p(np.clip(power_lag_raw, 0.0, None))

    pred_power_kw = np.clip(np.expm1(log_last + y_pred_delta_log), 0.0, 250.0)
    true_power_kw = data_raw[SEQUENCE_LENGTH:, -1]   # ground truth = pengukuran nyata

    metrics = compute_metrics(y_true=true_power_kw, y_pred=pred_power_kw)

    time_min = np.arange(len(true_power_kw)) * 2 / 60

    plt.figure(figsize=(14, 4))
    plt.plot(time_min, true_power_kw, color="steelblue", linewidth=1.5, label="Aktual", zorder=2)
    plt.plot(time_min, pred_power_kw, color="tomato", linewidth=1.2, linestyle="--",
             label="Prediksi (1-step)", alpha=0.85, zorder=3)
    plt.title(
        f"Prediksi vs Aktual — Sesi: {session_id}\n"
        f"RMSE={metrics['rmse']:.4f} kW | MAE={metrics['mae']:.4f} kW | R²={metrics['r2']:.6f}",
        fontsize=12,
    )
    plt.xlabel("Waktu (menit)")
    plt.ylabel("Daya (kW)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


