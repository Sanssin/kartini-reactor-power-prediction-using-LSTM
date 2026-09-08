"""
Modul: benchmark_inference_latency.py
Deskripsi: Mengukur latensi inferensi single-step (ms per sample) untuk model
           prediksi daya Reaktor Kartini, menguji kompatibilitas dengan interval
           sampling real-time 2 detik.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import os
import sys
import time
import logging
from pathlib import Path
import numpy as np

# Suppress TF verbose logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

import joblib
import tensorflow as tf

from preprocessing import SEQUENCE_LENGTH
from predict import (
    load_model,
    load_inference_scalers,
    predict_next_delta_power,
    reconstruct_absolute_power,
)


def benchmark_model_latency(
    model_path: Path,
    model_name: str,
    scalers: dict,
    num_warmup: int = 50,
    num_runs: int = 500,
) -> dict:
    """Mengukur latensi single-step inference untuk sebuah model.

    Args:
        model_path: Path ke file model (.keras atau .pkl).
        model_name: Nama model untuk logging.
        scalers: Dictionary scalers inferensi.
        num_warmup: Jumlah iterasi warm-up.
        num_runs: Jumlah iterasi benchmark.

    Returns:
        Dict berisi metrik latensi (mean, median, std, p95, p99, min, max) dalam ms.
    """
    logger.info("--- Benchmarking model: %s ---", model_name)
    is_keras = model_path.suffix == ".keras"

    if is_keras:
        model = tf.keras.models.load_model(model_path, compile=False)
        # Direct graph call for fast real-time inference
        @tf.function(reduce_retracing=True)
        def fast_step(x):
            return model(x, training=False)
    else:
        model = joblib.load(model_path)
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1

    dummy_input = np.random.randn(1, SEQUENCE_LENGTH, 7).astype(np.float32)

    # 1. Warm-up
    logger.info("Warm-up (%d runs)...", num_warmup)
    for _ in range(num_warmup):
        if is_keras:
            _ = fast_step(tf.convert_to_tensor(dummy_input))
        else:
            _ = model.predict(dummy_input.reshape(1, -1))

    # 2. Benchmark: Direct model forward pass (fast graph inference)
    latencies_forward_ms = []
    tensor_input = tf.convert_to_tensor(dummy_input) if is_keras else None
    input_2d = dummy_input.reshape(1, -1) if not is_keras else None

    for _ in range(num_runs):
        t0 = time.perf_counter()
        if is_keras:
            res = fast_step(tensor_input)
            _ = res.numpy()
        else:
            _ = model.predict(input_2d)
        t1 = time.perf_counter()
        latencies_forward_ms.append((t1 - t0) * 1000.0)

    # 3. Benchmark: Standard model.predict() via full pipeline predict_next_delta_power()
    latencies_pipeline_ms = []
    for _ in range(min(num_runs, 200)):
        t0 = time.perf_counter()
        delta_p = predict_next_delta_power(model, dummy_input, scalers)
        _ = reconstruct_absolute_power(50.0, delta_p)
        t1 = time.perf_counter()
        latencies_pipeline_ms.append((t1 - t0) * 1000.0)

    lat_fwd = np.array(latencies_forward_ms)
    lat_pipe = np.array(latencies_pipeline_ms)

    results = {
        "model_name": model_name,
        "forward_mean_ms": float(np.mean(lat_fwd)),
        "forward_median_ms": float(np.median(lat_fwd)),
        "forward_std_ms": float(np.std(lat_fwd)),
        "forward_p95_ms": float(np.percentile(lat_fwd, 95)),
        "forward_p99_ms": float(np.percentile(lat_fwd, 99)),
        "forward_min_ms": float(np.min(lat_fwd)),
        "forward_max_ms": float(np.max(lat_fwd)),
        "pipeline_mean_ms": float(np.mean(lat_pipe)),
        "pipeline_median_ms": float(np.median(lat_pipe)),
        "pipeline_std_ms": float(np.std(lat_pipe)),
        "pipeline_p95_ms": float(np.percentile(lat_pipe, 95)),
        "pipeline_p99_ms": float(np.percentile(lat_pipe, 99)),
    }

    logger.info(
        "Results for %s:\n"
        "  Forward Pass: %.3f ± %.3f ms (median: %.3f ms, 95th: %.3f ms)\n"
        "  Full Pipeline: %.3f ± %.3f ms (median: %.3f ms, 95th: %.3f ms)",
        model_name,
        results["forward_mean_ms"], results["forward_std_ms"],
        results["forward_median_ms"], results["forward_p95_ms"],
        results["pipeline_mean_ms"], results["pipeline_std_ms"],
        results["pipeline_median_ms"], results["pipeline_p95_ms"],
    )

    return results


def main() -> None:
    """Fungsi utama eksekusi benchmark inferensi untuk semua model."""
    logger.info("Memulai benchmark latensi inferensi single-step...")
    scalers = load_inference_scalers()

    model_dir = PROJECT_ROOT / "models"
    models_to_test = [
        ("PI-LSTM (1000 epoch)", model_dir / "neutron_empirical_rod_1000_best.keras"),
        ("PI-LSTM (Balanced)", model_dir / "neutron_balanced_best.keras"),
        ("GRU (1000 epoch)", model_dir / "neutron_gru_1000_best.keras"),
        ("SimpleRNN (1000 epoch)", model_dir / "neutron_rnn_1000_best.keras"),
        ("Random Forest", model_dir / "neutron_rf_best.pkl"),
        ("Linear Regression", model_dir / "neutron_lr_best.pkl"),
    ]

    all_results = []
    for name, path in models_to_test:
        if path.exists():
            res = benchmark_model_latency(path, name, scalers)
            all_results.append(res)
        else:
            logger.warning("Model tidak ditemukan: %s", path)

    # Simpan hasil ke text summary
    summary_path = PROJECT_ROOT / "results" / "inference_latency_benchmark.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=" * 90 + "\n")
        f.write("KARTINI REACTOR: SINGLE-STEP INFERENCE LATENCY BENCHMARK\n")
        f.write("Sampling Interval: 2.0 s (2000 ms)\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"{'Model':<25} | {'Direct Call (Mean)':<20} | {'Direct (Median)':<17} | {'Full Pipeline':<16}\n")
        f.write("-" * 90 + "\n")
        for r in all_results:
            f.write(
                f"{r['model_name']:<25} | {r['forward_mean_ms']:>8.3f} ± {r['forward_std_ms']:<6.3f} ms | "
                f"{r['forward_median_ms']:>8.3f} ms      | {r['pipeline_mean_ms']:>8.3f} ms\n"
            )
        f.write("\n" + "=" * 90 + "\n")

    logger.info("Summary disimpan di %s", summary_path)
    print("\n" + summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
