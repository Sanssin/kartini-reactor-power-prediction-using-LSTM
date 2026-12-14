# Reaktor Kartini — LSTM Power Prediction

> **Pengembangan Model Prediksi Dinamika Daya Reaktor Menggunakan Algoritma
> Long Short-Term Memory (LSTM) Berdasarkan Data Historis Operasi**

---

## Deskripsi Proyek & Arsitektur Model

Proyek ini mengimplementasikan model Deep Learning berbasis arsitektur **Stacked LSTM** untuk memprediksi dinamika daya Reaktor Kartini (TRIGA Mark II) berdasarkan pergerakan batang kendali (Compensation & Regulator).

**Spesifikasi Teknis:**
*   **Data Pipeline:** Data historis operasi di-resample ke interval **2 detik**. Pemecahan Train/Val/Test menggunakan **GroupShuffleSplit** (berbasis *Session ID*) untuk mencegah *data leakage*, mempertahankan konteks *zero-power*.
*   **Feature Engineering:** 7 input features per timestep — `compensation_rod_pct`, `regulator_rod_pct`, `delta_comp_rod`, `delta_reg_rod`, `reactivity_proxy_comp`, `reactivity_proxy_reg`, `power_lag`. Reactivity proxy tidak lagi menggunakan tebakan empiris, melainkan dihitung **secara akurat berbasis fisika** menggunakan *Cubic Spline Interpolation* dari data kalibrasi *integral rod worth* reaktor Kartini yang sesungguhnya.
*   **Sequence Construction:** Panjang *sliding window* **90 timestep** (180 detik / 3 menit) untuk memprediksi perubahan daya logaritmik ($\Delta\log(P)$) 1 langkah ke depan (t+1).
*   **Re-balancing:** Downsample *steady-state* region menjadi 10% untuk meningkatkan sensitivitas model terhadap perubahan daya (*transient*).
*   **Arsitektur Model:** `LSTM(64) -> LayerNorm -> Dropout(0.1) -> LSTM(32) -> LayerNorm -> Dropout(0.1) -> Dense(1)`. Total ~31K trainable parameters. L2 regularization: 1e-4.
*   **Training:** Huber Loss, Adam Optimizer, dengan callback `EarlyStopping` dan `ReduceLROnPlateau`.

## Hasil Evaluasi

> Semua angka di bawah bersumber dari berkas di `results/` (lihat kolom *Sumber*). Dokumen ini tidak memuat angka yang tidak dapat ditelusuri ke berkas tersebut.

### 1. Evaluasi satu langkah (test set, split per sesi)

| Model | Skala | RMSE | MAE | R² | Sumber |
|---|---|---:|---:|---:|---|
| LSTM Balanced | Daya absolut (kW) | 0.713 | 0.360 | 0.9995 | `results/training/neutron_balanced_metrics.json` |
| LSTM Balanced | Δlog(P) | 0.0204 | 0.00638 | 0.537 | `neutron_balanced_metrics_delta.json` |
| PI-LSTM (empirical rod, 1000 epoch) | Daya absolut (kW) | 0.613 | 0.250 | 0.9997 | `neutron_empirical_rod_1000_metrics.json` |
| PI-LSTM (empirical rod, 1000 epoch) | Δlog(P) | 0.0269 | 0.00495 | 0.479 | `neutron_empirical_rod_1000_metrics_delta.json` |

> **Catatan:** R² pada skala kW mendekati 1 terutama karena fitur `power_lag` (daya pada langkah sebelumnya) sangat dominan. Metrik yang lebih informatif untuk kualitas dinamika adalah R² pada skala Δlog(P) (≈0.5) dan evaluasi *closed-loop* di bawah.

### 2. Perbandingan model (skala target ter-standardisasi, 1000 epoch)

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.837 | 0.239 | 0.296 |
| SimpleRNN | 0.789 | 0.194 | 0.375 |
| Random Forest | 0.753 | 0.155 | 0.430 |
| GRU | 0.728 | 0.140 | 0.468 |
| **PI-LSTM** | **0.720** | **0.133** | **0.479** |

Sumber: `results/training/model_comparison_metrics_1000.csv` (juga tersedia untuk 20 dan 100 epoch). Selisih GRU vs PI-LSTM kecil dan belum diuji signifikansinya secara statistik.

### 3. Simulasi *closed-loop* autoregresif

RMSE (kW), satu sesi uji per skenario. Sumber: `results/closed_loop_*_benchmark_metrics.csv`.

| Skenario | Horizon | LinReg | RF | SimpleRNN | GRU | PI-LSTM |
|---|---|---:|---:|---:|---:|---:|
| Startup (2022_04_11) | 1 mnt | 61.1 | 11.1 | 47.1 | 5.9 | **1.8** |
| | 5 mnt | 69.8 | 5.1 | 65.3 | 3.4 | **1.1** |
| | 15 mnt | 66.5 | 4.0 | 72.9 | 2.1 | **1.1** |
| Manuver 50→100→50 kW (2022_01_20) | 1 mnt | 2.8 | 0.7 | **0.3** | 2.3 | 1.0 |
| | 5 mnt | 53.9 | 33.9 | 36.5 | **10.7** | 12.9 |
| | 15 mnt | 52.1 | 40.8 | 54.7 | **6.5** | 16.9 |

PI-LSTM paling stabil pada skenario *startup*, namun pada skenario manuver step-up/step-down GRU lebih baik pada horizon 5 dan 15 menit. Latensi inferensi semua model jauh di bawah interval sampling 2 detik (`results/inference_latency_benchmark.txt`).

### Keterbatasan

*   *Closed-loop* hanya diuji pada satu sesi per skenario; belum ada rata-rata ± simpangan baku lintas sesi.
*   Hasil satu kali pelatihan (seed 42), tanpa interval kepercayaan.
*   Simulator memakai koreksi tambahan (bias correction, *equilibrium assist*, clamp Δlog ±0.15) di luar model murni.
*   "Physics-informed" di sini berarti fitur proksi reaktivitas dari kurva *rod worth* kalibrasi; belum ada suku fisika pada loss function.
*   Data hanya dari satu reaktor (TRIGA Kartini) sehingga generalisasi ke reaktor lain belum diuji.

Selain prediksi satu langkah ke depan (t+1), model mendukung **Autoregressive Multi-step Prediction** untuk skenario "What-If" pada *Streamlit Simulator*.

## Landasan Ilmiah (Formulasi Matematika)

Sebagai model berbasis fisika (*physics-informed proxy*), kalkulasi fitur dan target mematuhi rumusan matematis berikut:

**1. Transformasi Batang Kendali (Rod Worth & Reactivity Proxy):**
Posisi fisik batang kendali $h \in [0, 100]$ (dalam %) terlebih dahulu dikonversi menjadi nilai *integral rod worth* ternormalisasi menggunakan *Cubic Spline Interpolation* (`bc_type='clamped'`) dari tabel kalibrasi reaktor Kartini (`data/processed/latest_rod_worth.csv`):

$$
\rho_{\text{worth}}(h) = \frac{\text{Spline}(h)}{\max(\Sigma\rho)}
$$

Selanjutnya, proksi reaktivitas efektif dihitung dari perubahan *rod worth* antar langkah dikalikan daya saat ini untuk merepresentasikan suku kopling *point kinetics*:

$$
\rho_{\text{eff}, t} = \Delta\rho_{\text{worth}, t} \times P_t
$$

**2. Prediksi Target Logaritmik (Stasioneritas Data):**
Target yang dipelajari model bukan daya absolut, melainkan perubahan daya secara logaritmik agar distribusi lebih stabil:

$$
\Delta\log(P) = \log(1 + P_{t+1}) - \log(1 + P_t)
$$

**3. Rekonstruksi Daya Absolut (Inferensi):**
Saat prediksi aktual di Streamlit, perubahan logaritmik dibatasi (clamping) maksimal 15% per langkah, kemudian dikembalikan ke daya aktual (kW):

$$
P_{t+1} = \exp\Big(\log(1 + P_t) + \text{clip}\big(\Delta\log(P), -0.15, 0.15\big)\Big) - 1
$$

**4. Huber Loss (Ketahanan Terhadap Outlier):**
Loss function yang digunakan meminimalkan error kuadrat pada kondisi stabil, namun berubah menjadi *Mean Absolute Error* (linear) saat terjadi anomali ekstrem (transien mendadak), di mana $\delta = 1.0$:

$$
L_\delta(y, \hat{y}) = \begin{cases}
\frac{1}{2}(y - \hat{y})^2, & \text{untuk } |y - \hat{y}| \le \delta \\
\delta |y - \hat{y}| - \frac{1}{2}\delta^2, & \text{untuk } |y - \hat{y}| > \delta
\end{cases}
$$

## Perbandingan Model Baseline

Linear Regression, SimpleRNN, GRU, Random Forest, dan LSTM dibandingkan di notebook `03_baseline_models.ipynb`. Hasil lengkap ada pada bagian *Hasil Evaluasi* di atas.

## Struktur Project

```text
kartini-reactor-power-prediction-using-LSTM/
├── app.py                    # Simulator interaktif Streamlit
├── run_simulasi.py           # Entrypoint pembungkus Executable (.exe)
├── data/
│   ├── raw/                  # Data mentah (TIDAK disertakan, lihat data/raw/README.md)
│   ├── processed/            # Scaler (.pkl) & tabel rod worth; merged_kartini.csv tidak disertakan
│   └── splits/               # Array train/val/test (dihasilkan lokal, tidak disertakan)
├── docs/                     # Dokumentasi teknis
│   ├── Pengembangan_Model_Masa_Depan.md
│   ├── Rekomendasi_Data_Penelitian_Lanjutan.md
│   ├── Ringkasan_Teknis_Project.md
│   └── seq2seq_blueprint.md
├── models/                   # Model tersimpan (.keras, .pkl)
├── notebooks/                # Jupyter Notebooks eksplorasi
│   ├── 01_explorasi_data.ipynb
│   ├── 02_modeling_neutron.ipynb
│   └── 03_baseline_models.ipynb
├── scripts/                  # Script pendukung, diagnostik, ETL & visualisasi paper
│   ├── benchmark_inference_latency.py
│   ├── extract_rod_worth_csv.py
│   ├── generate_closed_loop_figures.py
│   ├── generate_maneuver_figures.py
│   ├── generate_loss_figure.py
│   ├── generate_paper_figures.py
│   ├── generate_results_figures.py
│   ├── generate_simulation_figure.py
│   ├── merge_dataset.py
│   └── test_error_compounding.py
├── results/                  # Metrik, training history, eda/, training/, paper_figures/ (figur untuk paper)
├── src/                      # Modul inti Machine Learning
│   ├── preprocessing.py      # Pipeline data & feature engineering
│   ├── model.py              # Definisi arsitektur LSTM
│   ├── train.py              # Pipeline pelatihan
│   ├── evaluate.py           # Evaluasi & validasi metrik
│   ├── predict.py            # Inferensi & rekonstruksi daya
│   └── runtime_env.py        # Konfigurasi runtime (path, GPU)
├── AGENTS.md
├── CLAUDE.md
├── LICENSE                   # PolyForm Noncommercial License 1.0.0
├── NOTICE                    # Hak cipta, cakupan lisensi & pengecualian data
└── requirements.txt
```

## Ketersediaan Data

Data operasi Reaktor Kartini (BRIN) bersifat terbatas dan **tidak disertakan** di repositori ini. Data dapat diberikan atas permintaan; lihat [`data/raw/README.md`](data/raw/README.md). Model terlatih (`models/`), scaler, dan seluruh hasil evaluasi tersedia sehingga simulator (`app.py`) tetap dapat dijalankan tanpa data mentah. Pelatihan ulang dan notebook EDA memerlukan data mentah.

## Instalasi

```bash
pip install -r requirements.txt
```

## Penggunaan

**A. Menjalankan Simulator Interaktif (langsung jalan tanpa data mentah):**
```bash
streamlit run app.py
```

**B. Reproduksi Pipeline Pelatihan & Evaluasi (memerlukan data mentah di `data/raw/`):**
```bash
# 0. Gabungkan CSV mentah menjadi merged_kartini.csv
python scripts/merge_dataset.py

# 1. Eksplorasi data
jupyter lab notebooks/01_explorasi_data.ipynb

# 2. Preprocessing & Ekstraksi Sequence
python src/preprocessing.py

# 3. Training Model LSTM
python src/train.py

# 4. Evaluasi pada Test Set
python src/evaluate.py

# 5. Prediksi / Inference CLI
python src/predict.py
```

## Deployment (.exe)
Anda dapat mem-paketkan simulator interaktif menjadi satu file `.exe` yang bisa dijalankan di komputer Windows tanpa memerlukan Python/TensorFlow terinstal.

1. Gunakan terminal Windows (Command Prompt / PowerShell).
2. Aktifkan Virtual Environment khusus Windows Anda dan jalankan perintah:
```bash
pyinstaller --onefile --add-data "app.py;." --add-data "models;models" --add-data "data/processed;data/processed" --add-data "src;src" --add-data "results;results" --collect-all streamlit run_simulasi.py
```
3. Tunggu hingga proses selesai, file aplikasi akan berada di dalam folder `dist/` bernama `run_simulasi.exe`.

## Lisensi

Kode sumber, model terlatih, dan dokumentasi pada repositori ini dilisensikan di bawah lisensi standar **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`):

*   **Diizinkan:** Penggunaan, modifikasi, dan distribusi ulang untuk tujuan **non-komersial** (studi pribadi, riset akademik, institusi pendidikan, dan lembaga riset publik/pemerintah).
*   **Dilarang:** Penggunaan komersial atau memperjualbelikan kode, model, maupun turunannya tanpa izin tertulis dari pemilik hak cipta.
*   **Pengecualian Data:** Data historis operasi Reaktor Kartini (BRIN Yogyakarta) **tidak** termasuk dalam lisensi ini dan tidak dipublikasikan di repositori, namun dapat diminta untuk keperluan riset melalui prosedur pada [`data/raw/README.md`](data/raw/README.md). Lihat juga [`NOTICE`](NOTICE).
*   **Disclaimer:** Model dan simulator ini merupakan prototipe penelitian akademik dan tidak boleh digunakan untuk sistem kendali atau keselamatan operasi reaktor sebenarnya.
