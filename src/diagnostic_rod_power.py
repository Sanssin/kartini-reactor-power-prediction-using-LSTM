"""
Modul: diagnostic_rod_power.py
Deskripsi: Script diagnostik untuk memvisualisasikan apa yang telah dipelajari model
           tentang hubungan posisi batang kendali → daya reaktor.

           Menghasilkan:
           1. Heatmap 2D: comp_rod% × reg_rod% → daya equilibrium prediksi
           2. Kurva konvergensi: berapa langkah model mencapai steady-state
           3. Perbandingan dengan distribusi data training aktual
           4. Diagnosis apakah model memetakan rod→power dengan benar

           Cara jalankan:
               cd src
               python diagnostic_rod_power.py

Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from predict import apply_power_guard, load_inference_scalers, load_model
from preprocessing import DELTA_CLIP_BOUND, SEQUENCE_LENGTH
from runtime_env import MODEL_DIR, PROCESSED_DIR, RESULT_DIR, ensure_directories

logging.basicConfig(level=logging.WARNING)  # suppress info logs saat diagnostic
logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────────────
# Konfigurasi diagnostik
# ────────────────────────────────────────────────────────────────────────────
FIXED_TEMP       = 35.0     # suhu bahan bakar default (°C)
N_STEPS_CONVERGE = 400      # langkah simulasi untuk mencapai equilibrium (~13 menit @ 2s)
ROD_STEPS        = 10       # jumlah titik per sumbu pada heatmap (10×10 = 100 simulasi)


def _build_ramp_buffer(
    rod_comp_pct: float,
    rod_reg_pct: float,
    initial_power_kw: float = 0.0,
    temp_c: float = FIXED_TEMP,
) -> np.ndarray:
    """Membangun buffer awal yang mensimulasikan startup realistis.

    Buffer diisi dengan trajektori ramp-up gradual dari (rod=0, power=0) menuju
    kondisi target. Ini mereplikasi data startup yang dilihat model saat training.

    Args:
        rod_comp_pct: Target posisi rod kompensasi (%).
        rod_reg_pct: Target posisi rod pengatur (%).
        initial_power_kw: Daya awal di akhir buffer.
        temp_c: Suhu bahan bakar tetap.

    Returns:
        Array shape (SEQUENCE_LENGTH, 6) berisi trajektori raw (belum di-scale).
    """
    buf = np.zeros((SEQUENCE_LENGTH, 6), dtype=float)
    for i in range(SEQUENCE_LENGTH):
        t = i / max(SEQUENCE_LENGTH - 1, 1)
        t_prev = max(0.0, (i - 1) / max(SEQUENCE_LENGTH - 1, 1))

        curr_comp = rod_comp_pct * t
        curr_reg  = rod_reg_pct  * t
        curr_pow  = initial_power_kw * t

        d_comp = float(np.clip(curr_comp - rod_comp_pct * t_prev, -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))
        d_reg  = float(np.clip(curr_reg  - rod_reg_pct  * t_prev, -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))

        buf[i] = [curr_comp, curr_reg, d_comp, d_reg, temp_c, curr_pow]
    return buf


def simulate_equilibrium(
    model,
    scalers: dict,
    rod_comp_pct: float,
    rod_reg_pct: float,
    n_steps: int = N_STEPS_CONVERGE,
) -> tuple[float, list[float]]:
    """Menjalankan simulasi autoregresif sampai equilibrium tercapai.

    Args:
        model: Model LSTM terlatih.
        scalers: Dict 4 scaler.
        rod_comp_pct: Posisi rod kompensasi tetap (%).
        rod_reg_pct: Posisi rod pengatur tetap (%).
        n_steps: Jumlah langkah simulasi.

    Returns:
        Tuple (equilibrium_power_kw, history_list).
    """
    from predict import prepare_input_sequence

    buffer = _build_ramp_buffer(rod_comp_pct, rod_reg_pct)
    history = []

    for step in range(n_steps):
        # Scale dan prediksi
        X = prepare_input_sequence(buffer, scalers, SEQUENCE_LENGTH)
        pred_scaled = model.predict(X, verbose=0)[0, 0]
        power_kw = apply_power_guard(
            float(scalers["target"].inverse_transform([[pred_scaled]])[0, 0])
        )
        history.append(power_kw)

        # Hitung delta dari baris terakhir buffer
        last = buffer[-1]
        d_comp = float(np.clip(rod_comp_pct - last[0], -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))
        d_reg  = float(np.clip(rod_reg_pct  - last[1], -DELTA_CLIP_BOUND, DELTA_CLIP_BOUND))

        # Geser buffer dan tambahkan baris baru
        new_row = np.array([rod_comp_pct, rod_reg_pct, d_comp, d_reg, FIXED_TEMP, power_kw])
        buffer = np.vstack([buffer[1:], new_row])

    # Equilibrium = rata-rata 50 langkah terakhir
    equilibrium = float(np.mean(history[-50:]))
    return equilibrium, history


def run_heatmap_diagnostic(model, scalers: dict) -> np.ndarray:
    """Menghasilkan heatmap rod_comp × rod_reg → equilibrium power.

    Returns:
        Array shape (ROD_STEPS, ROD_STEPS) berisi equilibrium power (kW).
    """
    rod_values = np.linspace(10, 90, ROD_STEPS)
    heatmap    = np.zeros((ROD_STEPS, ROD_STEPS))
    total      = ROD_STEPS * ROD_STEPS

    print(f"\nMenjalankan {total} simulasi equilibrium ({ROD_STEPS}×{ROD_STEPS} grid)...")
    print(f"Setiap simulasi: {N_STEPS_CONVERGE} langkah × 2s = {N_STEPS_CONVERGE * 2 / 60:.0f} menit reaktor")
    print("Ini mungkin membutuhkan beberapa menit...\n")

    for i, comp in enumerate(rod_values):
        for j, reg in enumerate(rod_values):
            eq_power, _ = simulate_equilibrium(model, scalers, comp, reg)
            heatmap[i, j] = eq_power
            done = i * ROD_STEPS + j + 1
            if done % 10 == 0 or done == total:
                print(f"  [{done:>3}/{total}] comp={comp:.0f}%  reg={reg:.0f}%  → {eq_power:.1f} kW")

    return heatmap, rod_values


def plot_heatmap(heatmap: np.ndarray, rod_values: np.ndarray, output_path: Path) -> None:
    """Plot heatmap equilibrium power."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Heatmap
    im = axes[0].imshow(
        heatmap,
        origin="lower",
        aspect="auto",
        cmap="coolwarm",
        vmin=0, vmax=110,
        extent=[rod_values[0], rod_values[-1], rod_values[0], rod_values[-1]],
    )
    plt.colorbar(im, ax=axes[0], label="Daya Equilibrium (kW)")
    axes[0].set_xlabel("Rod Pengatur / Regulating (%)")
    axes[0].set_ylabel("Rod Kompensasi / Shim (%)")
    axes[0].set_title("Heatmap: Daya Equilibrium yang Diprediksi Model\n(rod positions tetap selama simulasi)", fontsize=11)

    # Tambahkan nilai di tiap cell
    for i in range(ROD_STEPS):
        for j in range(ROD_STEPS):
            axes[0].text(
                rod_values[j], rod_values[i], f"{heatmap[i, j]:.0f}",
                ha="center", va="center", fontsize=7,
                color="white" if heatmap[i, j] > 60 else "black",
            )

    # Distribusi nilai equilibrium
    axes[1].hist(heatmap.flatten(), bins=20, color="#4e79a7", edgecolor="white")
    axes[1].axvline(heatmap.mean(), color="red", linestyle="--",
                    label=f"Mean = {heatmap.mean():.1f} kW")
    axes[1].axvline(heatmap.std(), color="orange", linestyle=":",
                    label=f"Std  = {heatmap.std():.1f} kW")
    axes[1].set_xlabel("Daya Equilibrium (kW)")
    axes[1].set_ylabel("Jumlah Kombinasi Rod")
    axes[1].set_title("Distribusi Daya Equilibrium yang Dipelajari Model")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Diagnostik: Apa yang Dipelajari Model tentang Rod → Daya?", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nHeatmap tersimpan: {output_path}")


def run_convergence_diagnostic(model, scalers: dict, output_path: Path) -> None:
    """Plot kurva konvergensi untuk beberapa kombinasi rod."""
    test_cases = [
        (20, 20, "comp=20%, reg=20% (sangat rendah)"),
        (40, 40, "comp=40%, reg=40% (rendah)"),
        (50, 50, "comp=50%, reg=50% (menengah)"),
        (60, 70, "comp=60%, reg=70% (menengah-tinggi)"),
        (80, 80, "comp=80%, reg=80% (tinggi)"),
        (90, 90, "comp=90%, reg=90% (penuh)"),
    ]

    plt.figure(figsize=(14, 6))
    time_axis = np.arange(N_STEPS_CONVERGE) * 2 / 60  # dalam menit

    print("\nMenjalankan kurva konvergensi untuk 6 kondisi rod...")
    for comp, reg, label in test_cases:
        eq, hist = simulate_equilibrium(model, scalers, comp, reg)
        plt.plot(time_axis, hist, label=f"{label} -> {eq:.1f} kW", linewidth=1.5)
        print(f"  {label} -> equilibrium: {eq:.1f} kW")

    plt.xlabel("Waktu Simulasi (menit)")
    plt.ylabel("Daya Prediksi (kW)")
    plt.title("Kurva Konvergensi: Daya Prediksi Menuju Equilibrium\n"
              "(buffer diinisialisasi dengan ramp-up realistis)")
    plt.legend(loc="right", fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.ylim(-5, 120)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Kurva konvergensi tersimpan: {output_path}")


def print_diagnosis(heatmap: np.ndarray) -> None:
    """Cetak diagnosis berdasarkan hasil heatmap."""
    mean_eq = heatmap.mean()
    std_eq  = heatmap.std()
    min_eq  = heatmap.min()
    max_eq  = heatmap.max()
    near100 = (heatmap > 90).sum() / heatmap.size * 100

    print("\n" + "=" * 60)
    print("  HASIL DIAGNOSIS MODEL")
    print("=" * 60)
    print(f"  Daya equilibrium rata-rata : {mean_eq:.1f} kW")
    print(f"  Standar deviasi            : {std_eq:.1f} kW")
    print(f"  Rentang                    : {min_eq:.1f} – {max_eq:.1f} kW")
    print(f"  % prediksi > 90 kW        : {near100:.1f}%")
    print("=" * 60)

    if std_eq < 5 and near100 > 70:
        print("\n🔴 DIAGNOSIS: Model GAGAL mempelajari hubungan rod->daya.")
        print("   Hampir semua kombinasi rod menghasilkan prediksi ~100 kW.")
        print("\n   KEMUNGKINAN PENYEBAB:")
        print("   1. Model dilatih dengan data yang di-filter (filter_operational_power)")
        print("      → data startup/transisi hilang dari training")
        print("   2. Perlu RETRAIN dengan pipeline yang sudah diperbaiki:")
        print("      python preprocessing.py  (tanpa filter_operational_power)")
        print("      python train.py")
    elif std_eq >= 5 and std_eq < 15:
        print("\n🟡 DIAGNOSIS: Model memiliki variasi terbatas.")
        print("   Ada diferensiasi antar rod positions tapi rentangnya sempit.")
        print("   Kemungkinan model bisa diimprove dengan retraining.")
    else:
        print("\n✅ DIAGNOSIS: Model menunjukkan variasi yang baik.")
        print("   Berbagai rod positions menghasilkan prediksi daya yang berbeda.")
        print("   Masalah mungkin ada di cara pengguna menggunakan simulasi (initial state).")
    print("=" * 60)


def main() -> None:
    """Jalankan seluruh diagnostik."""
    print("=" * 60)
    print("  DIAGNOSTIK: Rod Position -> Equilibrium Power")
    print("=" * 60)

    ensure_directories()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "neutron_best.keras"
    if not model_path.exists():
        print(f"\n❌ Model tidak ditemukan: {model_path}")
        print("   Jalankan training terlebih dahulu.")
        sys.exit(1)

    print(f"\nMemuat model: {model_path}")
    model = load_model(model_path)
    scalers = load_inference_scalers()
    print("Model dan scaler berhasil dimuat.\n")

    # 1. Kurva konvergensi (lebih cepat, jalankan dulu)
    conv_path = RESULT_DIR / "diag_convergence_curves.png"
    run_convergence_diagnostic(model, scalers, conv_path)

    # 2. Heatmap 2D (lebih lama)
    heatmap, rod_values = run_heatmap_diagnostic(model, scalers)
    heat_path = RESULT_DIR / "diag_rod_power_heatmap.png"
    plot_heatmap(heatmap, rod_values, heat_path)

    # 3. Diagnosis
    print_diagnosis(heatmap)


if __name__ == "__main__":
    import io
    import sys
    # Paksa output ke UTF-8 agar karakter non-ASCII tidak crash di Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
