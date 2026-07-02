# Reaktor Kartini — LSTM Power Prediction

> **Pengembangan Model Prediksi Dinamika Daya Reaktor Menggunakan Algoritma
> Long Short-Term Memory (LSTM) Berdasarkan Data Historis Operasi**

---

## Deskripsi Proyek & Arsitektur Model

Proyek ini mengimplementasikan model Deep Learning berbasis arsitektur **Stacked LSTM** untuk memprediksi dinamika daya Reaktor Kartini (TRIGA Mark II) berdasarkan pergerakan tiga batang kendali (Safety, Compensation, Regulator).

**Spesifikasi Teknis:**
*   **Data Pipeline:** Data historis operasi di-resample ke interval **2 detik**. Pemecahan Train/Val/Test menggunakan **GroupShuffleSplit** (berbasis *Session ID*) untuk mencegah *data leakage*, mempertahankan konteks *zero-power*.
*   **Feature Engineering:** Menggunakan posisi batang kendali (MinMaxScaler), *power lag* (StandardScaler), fitur laju perubahan ($\Delta$ rod), serta fitur interaksi fisika (`reactivity_proxy` = $\Delta$ rod $\times$ power) untuk memodelkan kinetika reaktor.
*   **Sequence Construction:** Panjang *sliding window* **90 timestep** (180 detik) untuk memprediksi $\Delta$ daya 1 langkah ke depan (t+1).
*   **Arsitektur Model:** `LSTM(64) -> LayerNorm -> Dropout(0.2) -> LSTM(32) -> LayerNorm -> Dropout(0.2) -> Dense(1)`. Total ~52.6K trainable parameters.
*   **Training:** Huber Loss, Adam Optimizer, dengan callback `EarlyStopping` dan `ReduceLROnPlateau`.

## Hasil Evaluasi Utama

Model menunjukkan performa yang sangat presisi pada pengujian data uji (Test Set) dengan kemampuan memodelkan dinamika reaktor tanpa lag yang signifikan:
*   **RMSE:** ~0.518 kW
*   **MAE:** ~0.307 kW
*   **MAPE:** ~0.533 %
*   **R²:** ~0.999

Selain prediksi satu langkah ke depan (t+1), model juga mendukung **Autoregressive Multi-step Prediction** untuk skenario "What-If" simulasi operator (misalnya, proyeksi daya 10 menit ke depan akibat penarikan batang regulator).

## Struktur Project

```text
reaktor-kartini-lstm/
├── data/
│   ├── raw/          # Data mentah (read-only)
│   ├── processed/    # Data setelah preprocessing (merged & scalers)
│   └── splits/       # Array numpy train/val/test (.npy)
├── notebooks/
│   ├── 01_explorasi_data.ipynb
│   └── merge_dataset.py
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── forecast_example.py  # Script simulasi prediksi multi-step
├── models/           # Model tersimpan (.keras)
├── results/          # Plot, JSON metrik, dan history evaluasi/EDA
├── CLAUDE.md         # Instruksi untuk Claude Code
├── AGENTS.md         # Instruksi umum AI agent
└── requirements.txt
```

## Instalasi

```bash
pip install -r requirements.txt
```

## Menjalankan di Google Colab (GPU T4)

- Runtime Colab dideteksi otomatis dengan `COLAB_GPU` (`os.environ`).
- Base data Colab: `/content/drive/MyDrive/lstm/`
- Mount point Drive: `/content/drive`
- Model terbaik disimpan dalam format `.keras`.

Setup cell notebook akan:
1. Mount Google Drive
2. Clone/pull repo `https://github.com/Sanssin/kartini-reactor-power-prediction-using-LSTM.git`
3. Install dependency dari `requirements.txt`
4. Menambahkan `src/` ke `sys.path`
5. Membuat direktori data/model/results jika belum ada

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

# 6. Simulasi Forecasting (Autoregressive 10 Menit)
python src/forecast_example.py
```
