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

## Hasil Evaluasi Utama (LSTM Balanced)

Model menunjukkan performa yang sangat presisi pada data uji (Test Set):

**Skala Absolut (Rekonstruksi Daya):**
*   **RMSE:** 0.7133 kW
*   **MAE:** 0.3604 kW
*   **R²:** 0.99950

**Skala Delta (Prediksi Perubahan):**
*   **RMSE:** 0.02037
*   **MAE:** 0.00638
*   **R²:** 0.5375

Selain prediksi satu langkah ke depan (t+1), model juga mendukung **Autoregressive Multi-step Prediction** untuk skenario "What-If" simulasi operator melalui *Streamlit Simulator*.

## Landasan Ilmiah (Formulasi Matematika)

Sebagai model berbasis fisika (*physics-informed proxy*), kalkulasi fitur dan target mematuhi rumusan matematis berikut:

**1. Transformasi Batang Kendali (Reactivity Proxy):**
Model menggunakan metode *Cubic Spline Interpolation* untuk mengonversi posisi rod fisik (0-100%) menjadi nilai reaktivitas (*rod worth*) berdasarkan kurva kalibrasi empiris reaktor Kartini:
$$\rho_{\text{eff}} = \Delta\rho_{\text{proxy}} \times P_t$$
*(Di mana perubahan *rod worth* dikalikan daya saat ini untuk memodelkan *point kinetics*).*

**2. Prediksi Target Logaritmik (Stasioneritas Data):**
Target yang dipelajari model bukan daya absolut, melainkan perubahan daya secara logaritmik agar distribusi lebih stabil:
$$\Delta\log(P) = \log(1 + P_{t+1}) - \log(1 + P_t)$$

**3. Rekonstruksi Daya Absolut (Inferensi):**
Saat prediksi aktual di Streamlit, perubahan logaritmik dibatasi (clamping) maksimal 15% per langkah, kemudian dikembalikan ke daya aktual (kW):
$$P_{t+1} = \exp\Big(\log(1 + P_t) + \text{clip}\big(\Delta\log(P), -0.15, 0.15\big)\Big) - 1$$

**4. Huber Loss (Ketahanan Terhadap Outlier):**
Loss function yang digunakan meminimalkan error kuadrat pada kondisi stabil, namun berubah menjadi *Mean Absolute Error* (linear) saat terjadi anomali ekstrem (transien mendadak), di mana $\delta=1.0$:
$$ L_\delta(y, \hat{y}) = \begin{cases} \frac{1}{2}(y - \hat{y})^2 & \text{untuk } |y - \hat{y}| \le \delta \\ \delta |y - \hat{y}| - \frac{1}{2}\delta^2 & \text{untuk } |y - \hat{y}| > \delta \end{cases} $$

## Perbandingan Model Baseline

Proyek ini membandingkan 5 model untuk menentukan arsitektur terbaik:

| Model | Tipe |
|-------|------|
| Linear Regression | Baseline statistik |
| SimpleRNN | Recurrent sederhana |
| GRU | Gated recurrent |
| Random Forest | Ensemble tree-based |
| **LSTM (Balanced)** | **Model utama** |

Detail perbandingan tersedia di notebook `03_baseline_models.ipynb`.

## Struktur Project

```text
kartini-reactor-power-prediction-using-LSTM/
├── app.py                    # Simulator interaktif Streamlit
├── run_simulasi.py           # Entrypoint pembungkus Executable (.exe)
├── data/
│   ├── raw/                  # Data mentah (read-only)
│   ├── processed/            # Data terproses & scaler (.pkl)
│   └── splits/               # Array numpy train/val/test (.npy)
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
│   ├── analyze_history.py
│   ├── diagnostic_deltalog.py
│   ├── extract_rod_worth_csv.py
│   ├── generate_loss_figure.py
│   ├── generate_paper_figures.py
│   ├── generate_results_figures.py
│   ├── generate_simulation_figure.py
│   └── merge_dataset.py
├── results/                  # Plot, metrik JSON, training history
├── src/                      # Modul inti Machine Learning
│   ├── preprocessing.py      # Pipeline data & feature engineering
│   ├── model.py              # Definisi arsitektur LSTM
│   ├── train.py              # Pipeline pelatihan
│   ├── evaluate.py           # Evaluasi & validasi metrik
│   ├── predict.py            # Inferensi & rekonstruksi daya
│   └── runtime_env.py        # Konfigurasi runtime (path, GPU)
├── AGENTS.md
├── CLAUDE.md
└── requirements.txt
```

## Instalasi

```bash
pip install -r requirements.txt
```

## Penggunaan

```bash
# 1. Eksplorasi data
jupyter lab notebooks/01_explorasi_data.ipynb

# 2. Preprocessing & Ekstraksi Sequence
python src/preprocessing.py

# 3. Training Model LSTM
python src/train.py

# 4. Evaluasi pada Test Set
python src/evaluate.py

# 5. Prediksi / Inference
python src/predict.py

# 6. Menjalankan Simulator Interaktif
streamlit run app.py
```

## Deployment (.exe)
Anda dapat mem-paketkan simulator interaktif menjadi satu file `.exe` yang bisa dijalankan di komputer Windows tanpa memerlukan Python/TensorFlow terinstal.

1. Gunakan terminal Windows (Command Prompt / PowerShell).
2. Aktifkan Virtual Environment khusus Windows Anda dan jalankan perintah:
```bash
pyinstaller --onefile --add-data "app.py;." --add-data "models;models" --add-data "data;data" --add-data "src;src" --add-data "results;results" --collect-all streamlit run_simulasi.py
```
3. Tunggu hingga proses selesai, file aplikasi akan berada di dalam folder `dist/` bernama `run_simulasi.exe`.
