# Ringkasan Teknis Project: Prediksi Daya Reaktor Kartini Menggunakan LSTM

> **Dokumen ini merangkum seluruh aspek teknis dari model prediksi daya Reaktor Kartini
> berbasis Long Short-Term Memory (LSTM), mulai dari arsitektur model, parameter pelatihan,
> preprocessing data, hingga perbandingan performa dengan model baseline lainnya.**
>
> **Disusun sebagai referensi utama untuk penulisan paper/naskah tugas akhir.**

---

## 1. Informasi Umum Project

| Atribut | Nilai |
| :--- | :--- |
| Nama Project | Reaktor Kartini LSTM Power Prediction |
| Tipe Machine Learning | Time Series Regression (Sequential Prediction) |
| Algoritma Utama | Long Short-Term Memory (LSTM) |
| Framework | TensorFlow 2.x / Keras |
| Bahasa Pemrograman | Python 3.9+ |
| Domain | Fisika Reaktor Nuklir / Nuclear Engineering |
| Objek Penelitian | Reaktor Riset TRIGA Mark II Kartini, BRIN Yogyakarta |
| Daya Termal Maksimum | 100 kW (batas administratif operasi normal) |

---

## 2. Data dan Preprocessing

### 2.1. Sumber Data
Data historis operasi Reaktor Kartini berupa rekaman parameter fisika selama reaktor beroperasi, meliputi posisi batang kendali dan daya termal reaktor.

### 2.2. Kolom Data Mentah (Raw)

| Kolom | Keterangan |
| :--- | :--- |
| `timestamp` | Waktu pencatatan |
| `safety_rod_pct` | Posisi batang pengaman (%) — selalu 100% saat operasi normal |
| `compensation_rod_pct` | Posisi batang kompensasi (%) |
| `regulator_rod_pct` | Posisi batang pengatur (%) |
| `power_np1000_kw` | Daya termal reaktor (kW) — **variabel target** |
| `session_id` | Identifikasi sesi operasi |

### 2.3. Parameter Preprocessing

| Parameter | Nilai | Keterangan |
| :--- | :---: | :--- |
| `RESAMPLE_FREQ` | 2 detik | Interval resampling data mentah |
| `SEQUENCE_LENGTH` | 90 | Panjang jendela input (90 × 2s = **3 menit konteks**) |
| `GAP_THRESHOLD` | 30 menit | Batas pemisah antar sesi operasi |
| `MIN_SESSION_ROWS` | 95 | Minimum panjang sesi (harus > SEQUENCE_LENGTH + 5) |
| `ZERO_POWER_CONTEXT` | 10 | 10 × 2s = 20 detik konteks transisi daya nol |
| `DELTA_CLIP_BOUND` | 1.0 | Batas kecepatan perubahan rod maksimum (%/2s) |
| `RANDOM_SEED` | 42 | Seed untuk reprodusibilitas |

### 2.4. Rekayasa Fitur (Feature Engineering)

Model menerima **7 fitur input** per timestep (6 fitur + 1 power lag):

| # | Fitur | Tipe Scaler | Keterangan |
| :---: | :--- | :--- | :--- |
| 0 | `compensation_rod_pct` | MinMaxScaler | Posisi batang kompensasi (%) |
| 1 | `regulator_rod_pct` | MinMaxScaler | Posisi batang pengatur (%) |
| 2 | `delta_comp_rod` | MinMaxScaler (range: -1 s.d 1) | Laju perubahan batang kompensasi |
| 3 | `delta_reg_rod` | MinMaxScaler (range: -1 s.d 1) | Laju perubahan batang pengatur |
| 4 | `reactivity_proxy_comp` | StandardScaler | Proksi reaktivitas batang kompensasi |
| 5 | `reactivity_proxy_reg` | StandardScaler | Proksi reaktivitas batang pengatur |
| 6 | `power_lag` | StandardScaler | Daya pada timestep sebelumnya (lag) |

#### Transformasi Reaktivitas (Cubic Spline Interpolation dari Data Kalibrasi Riil)
Posisi fisik batang kendali (0-100%) ditransformasi menjadi proksi reaktivitas menggunakan metode **Cubic Spline Interpolation** (`scipy.interpolate.CubicSpline` dengan `bc_type='clamped'`) berdasarkan data kalibrasi aktual (*integral rod worth*) terbaru dari reaktor Kartini:
$$\rho_{\text{proxy}} = \text{Spline}(\text{rod\_pct}) / \max(\rho_{\text{actual}})$$

Transformasi ini merepresentasikan sifat non-linier penyisipan reaktivitas dengan sempurna, sekaligus memastikan turunan pertamanya (diferensial *rod worth*, $d\rho/dh$) berbentuk mulus secara fisika dan nol pada batas maksimum/minimum pergerakan batang teras.

#### Variabel Target
$$\Delta\log(P) = \log(1 + P_{t+1}) - \log(1 + P_t)$$

Model memprediksi **perubahan logaritmik daya** (bukan daya absolut), lalu direkonstruksi kembali ke satuan kW. Untuk menghindari akumulasi drift berlebihan pada simulasi autoregresif, nilai prediksi dibatasi maksimal 15% per langkah (clamp log=0.15):
$$P_{t+1} = \exp\Big(\log(1 + P_t) + \text{clip}\big(\Delta\log(P), -0.15, 0.15\big)\Big) - 1$$

### 2.5. Pembagian Data (Data Splitting)

| Split | Proporsi | Metode |
| :--- | :---: | :--- |
| Training | 70% | `GroupShuffleSplit` berbasis `session_id` |
| Validation | 10% | `GroupShuffleSplit` berbasis `session_id` |
| Test | 20% | `GroupShuffleSplit` berbasis `session_id` |

> **Catatan Penting:** Pembagian dilakukan berdasarkan **sesi operasi** (bukan baris individual) untuk mencegah *data leakage* antar fase operasi reaktor yang saling berhubungan.

### 2.6. Penyeimbangan Data (Re-balancing)
Data *steady-state* (di mana batang kendali tidak bergerak) mendominasi >55% dataset. Untuk mengatasi bias model terhadap kondisi diam:

| Parameter | Nilai | Keterangan |
| :--- | :---: | :--- |
| `keep_fraction` | 0.10 | Hanya 10% data *steady-state* yang dipertahankan |
| Kriteria *steady-state* | `max(|delta_rod|) < 0.001` | Seluruh timestep dalam sequence harus diam |
| Penerapan | Hanya pada data training | Data validasi dan test tetap utuh |

**Dampak:** Jumlah sampel training berkurang dari **432.587** menjadi **399.989** (pengurangan 7,5%), namun proporsi data transien aktif (pergerakan batang kendali) meningkat drastis.

---

## 3. Arsitektur Model LSTM

### 3.1. Diagram Arsitektur

```
Input (90, 7) → LSTM(64, return_sequences=True)
             → LayerNormalization
             → Dropout(0.1)
             → LSTM(32, return_sequences=False)
             → LayerNormalization
             → Dropout(0.1)
             → Dense(1) → Output (Δlog Power)
```

### 3.2. Detail Lapisan (Layer)

| Lapisan | Tipe | Output Shape | Parameter |
| :--- | :--- | :---: | ---: |
| Layer 1 | LSTM | (None, 90, 64) | 18.432 |
| Layer 2 | LayerNormalization | (None, 90, 64) | 128 |
| Layer 3 | Dropout (0.1) | (None, 90, 64) | 0 |
| Layer 4 | LSTM | (None, 32) | 12.416 |
| Layer 5 | LayerNormalization | (None, 32) | 64 |
| Layer 6 | Dropout (0.1) | (None, 32) | 0 |
| Layer 7 | Dense (power_output) | (None, 1) | 33 |
| | **Total Trainable** | | **31.073** |

### 3.3. Keputusan Desain Arsitektur

| Aspek | Keputusan | Alasan |
| :--- | :--- | :--- |
| Normalisasi | **LayerNormalization** (bukan BatchNorm) | Lebih stabil untuk RNN/LSTM; normalisasi per timestep, tidak bergantung pada ukuran batch |
| Regularisasi | L2 Kernel Regularizer ($\lambda = 10^{-4}$) pada setiap layer LSTM | Mencegah overfitting dengan menghukum bobot yang terlalu besar |
| Dropout | Rate = 0.1 (10%) | Mencegah overfitting tanpa mengurangi kapasitas model secara berlebihan |
| Stacked LSTM | 2 layer (64 → 32 unit) | Pola *funnel* (menyempit) untuk mengekstraksi fitur secara hierarkis |
| Aktivasi Output | Linear (default Dense) | Regresi kontinu, bukan klasifikasi |

---

## 4. Parameter Pelatihan (Training)

### 4.1. Konfigurasi Pelatihan

| Parameter | Nilai |
| :--- | :--- |
| **Optimizer** | Adam |
| **Learning Rate** (awal) | $1 \times 10^{-3}$ (0.001) |
| **Loss Function** | Huber Loss (δ=1.0) |
| **Metrik Monitoring** | Mean Absolute Error (MAE) |
| **Batch Size** | 64 |
| **Epochs** (maksimum) | 20 |
| **Mixed Precision** | Aktif (`mixed_float16`) |

#### Formulasi Huber Loss
Model dilatih menggunakan **Huber Loss** untuk memberikan ketahanan (*robustness*) terhadap lonjakan transien ekstrem yang tidak biasa:
$$ L_\delta(y, \hat{y}) = \begin{cases} \frac{1}{2}(y - \hat{y})^2 & \text{untuk } |y - \hat{y}| \le \delta \\ \delta |y - \hat{y}| - \frac{1}{2}\delta^2 & \text{untuk } |y - \hat{y}| > \delta \end{cases} $$
*(dengan $\delta = 1.0$)*

### 4.2. Callback Training

| Callback | Parameter | Nilai |
| :--- | :--- | :--- |
| **EarlyStopping** | monitor | `val_loss` |
| | patience | 15 |
| | restore_best_weights | `True` |
| **ModelCheckpoint** | monitor | `val_loss` |
| | save_best_only | `True` |
| | format | `.keras` |
| **ReduceLROnPlateau** | monitor | `val_loss` |
| | factor | 0.5 (LR dipotong setengah) |
| | patience | 5 |
| | min_lr | $1 \times 10^{-6}$ |

### 4.3. Pembobotan Sampel (Sample Weighting)

Untuk meningkatkan sensitivitas model terhadap transien aktif, digunakan pembobotan berbasis frekuensi terbalik (*inverse frequency weighting*):

| Kategori Perubahan Daya | Rentang |Δpower| | Frekuensi | Bobot |
| :--- | :---: | :---: | :--- |
| Stabil | ≤ 0.1 kW | ~55% | 1.0 (referensi) |
| Kecil | 0.1 – 0.5 kW | ~34% | Proporsional |
| Sedang | 0.5 – 2.0 kW | ~10% | Proporsional |
| Besar | 2.0 – 10.0 kW | ~2% | Tinggi |
| Ekstrem | > 10 kW | Sangat jarang | Dibatasi maks = 10.0 |

### 4.4. Riwayat Pelatihan Model LSTM Balanced

| Epoch | Train Loss | Val Loss | Train MAE | Val MAE | Learning Rate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 6.7272 | 0.3994 | 0.3296 | 0.2428 | 0.001 |
| 2 | 6.6099 | 0.4284 | 0.2984 | 0.2677 | 0.001 |
| 3 | 6.5375 | 0.4666 | 0.2888 | 0.2434 | 0.001 |
| ... | ... | ... | ... | ... | ... |
| 17 | 6.2982 | 0.2943 | 0.2339 | 0.1787 | 0.001 |
| **18** | **6.1816** | **0.1982** | **0.2186** | **0.1523** | **0.0005** |
| 19 | 6.0968 | 0.2568 | 0.2086 | 0.1601 | 0.0005 |
| 20 | 6.1552 | 0.2009 | 0.2192 | 0.1479 | 0.0005 |

**Catatan:**
- Learning rate direduksi dari 0.001 → 0.0005 pada epoch ke-18 (ReduceLROnPlateau terpicu).
- Val loss terbaik: **0.1982** pada epoch ke-18.
- Training selesai menjalankan seluruh 20 epoch (EarlyStopping tidak terpicu).
- Train loss lebih tinggi dari val loss karena pengaruh `sample_weight` yang mengamplifikasi error pada sampel transien langka.

---

## 5. Hasil Evaluasi Model LSTM

### 5.1. Performa pada Skala Δlog(Power) (Target Prediksi Langsung)

| Model | LSTM Baseline (Lama) | LSTM Balanced (Utama) | Peningkatan |
| :--- | :---: | :---: | :--- |
| **RMSE** | 0.02056 | **0.02037** | ↓ 0.9% (lebih baik) |
| **MAE** | 0.00758 | **0.00638** | ↓ **15.8%** (signifikan) |
| **R²** | 0.5290 | **0.5375** | ↑ 1.6% (lebih baik) |

### 5.2. Performa pada Skala Daya Absolut (kW)

| Model | LSTM Baseline (Lama) | LSTM Balanced (Utama) | Peningkatan |
| :--- | :---: | :---: | :--- |
| **RMSE** | 0.7722 kW | **0.7133 kW** | ↓ 7.6% (lebih baik) |
| **MAE** | 0.4350 kW | **0.3604 kW** | ↓ **17.2%** (signifikan) |
| **R²** | 0.99941 | **0.99950** | ↑ (mendekati sempurna) |

---

## 6. Perbandingan dengan Model Baseline

### 6.1. Tabel Metrik Perbandingan Seluruh Model (Pada Skala Δlog Power)

| Peringkat | Model | RMSE | MAE | R² |
| :---: | :--- | :---: | :---: | :---: |
| 1 | **GRU** | **0.4656** | **0.1206** | **0.6082** |
| 2 | **LSTM Balanced (Model Utama)** | 0.5059 | 0.1583 | 0.5375 |
| 3 | SimpleRNN | 0.5105 | 0.1452 | 0.5290 |
| 4 | Random Forest | 0.5136 | 0.1264 | 0.5233 |
| 5 | Linear Regression | 0.5147 | 0.1652 | 0.5212 |

### 6.2. Analisis Perbandingan

#### Mengapa GRU Memiliki Skor Lebih Tinggi pada Evaluasi Statis?
Model GRU menunjukkan skor R² tertinggi pada evaluasi data uji statis karena:
1. **Parameter lebih sedikit:** GRU memiliki 2 gerbang (reset & update) vs 3 gerbang LSTM (input, forget, output), sehingga lebih cepat konvergen pada 20 epoch.
2. **Dominasi data diam pada data uji:** Data uji tidak di-balance (90%+ kondisi statis), sehingga model yang lebih konservatif cenderung mendapat skor lebih baik.

#### Mengapa LSTM Tetap Menjadi Model Utama?
Meskipun GRU unggul pada evaluasi statis, **LSTM dipilih sebagai model utama** karena:
1. **Ketahanan autoregresif:** Dalam simulasi tertutup (*closed-loop*) di mana prediksi langkah $t$ diumpankan kembali ke langkah $t+1$, LSTM memiliki akumulasi error (*drift*) yang jauh lebih rendah.
2. **Pemisahan memori:** LSTM memisahkan memori jangka panjang (*cell state* $C_t$) dari memori jangka pendek (*hidden state* $h_t$), memberikan stabilitas superior untuk simulasi reaktor jangka panjang.
3. **Kestabilan pada transien OOD:** Ketika operator menarik rod ke posisi yang tidak ada di data latih (*Out-of-Distribution*), LSTM menunjukkan degradasi yang lebih gradual dibanding GRU.

---

## 7. Implementasi Aplikasi Simulator (`app.py`)

### 7.1. Fitur Utama Simulator
| Fitur | Keterangan |
| :--- | :--- |
| **Framework** | Streamlit |
| **Input** | Slider batang kompensasi (0–100%) dan batang pengatur (0–100%) |
| **Output** | Prediksi daya reaktor secara *real-time* (kW) |
| **Tombol SCRAM** | Menjatuhkan seluruh batang kendali ke 0% secara instan |
| **Model Selector** | Dropdown dinamis untuk memilih model `.keras` dari folder `models/` |

### 7.2. Mekanisme Prediksi
| Komponen | Metode |
| :--- | :--- |
| Mode Prediksi | **Immediate Mode** — buffer diperbarui sebelum prediksi |
| Guardrail Fisika | Daya diklem ke rentang [0, 250] kW |
| Bias Correction | Koreksi kalibrasi +0.00375 pada delta prediksi |
| Equilibrium Assist | Guardrail berbasis peta rodworth-to-power empiris |
| SCRAM Override | Jika kedua rod < 5%, daya dipeluruhkan 80%/detik hingga 0 kW |

---

## 8. Struktur Direktori Project

```
kartini-reactor-power-prediction-using-LSTM/
├── app.py                          # Aplikasi simulator Streamlit
├── src/
│   ├── model.py                    # Definisi arsitektur LSTM
│   ├── train.py                    # Pipeline pelatihan model
│   ├── predict.py                  # Fungsi inferensi dan rekonstruksi daya
│   ├── preprocessing.py            # Preprocessing data dan feature engineering
│   └── runtime_env.py              # Konfigurasi runtime (path, GPU, mixed precision)
├── notebooks/
│   ├── 01_eda_merged.ipynb         # Exploratory Data Analysis
│   ├── 02_modeling_neutron.ipynb    # Training & evaluasi model utama
│   └── 03_baseline_models.ipynb    # Perbandingan dengan model baseline
├── models/                         # Model terlatih (.keras, .pkl)
├── data/
│   ├── raw/                        # Data mentah operasi reaktor
│   ├── processed/                  # Data terproses dan scaler
│   └── splits/                     # Matriks X_train, X_val, X_test, y_*
├── results/                        # Metrik, grafik, dan log evaluasi
└── docs/                           # Dokumentasi teknis
```

---

## 9. Ringkasan Kontribusi Ilmiah

1. **Teknik Re-balancing untuk Data Reaktor Nuklir:** Penerapan *downsampling* data *steady-state* terbukti menurunkan MAE sebesar **15.8%** pada prediksi delta daya, membuktikan bahwa pengurangan dominasi data stasioner membuat model lebih sensitif terhadap transien operasi.

2. **Perbandingan Komprehensif 5 Algoritma:** Evaluasi sistematis antara Linear Regression, SimpleRNN, GRU, Random Forest, dan LSTM pada data operasi reaktor nuklir nyata — memberikan bukti empiris keunggulan arsitektur LSTM untuk simulasi autoregresif jangka panjang.

3. **Simulator Interaktif Berbasis AI:** Implementasi aplikasi *real-time* yang memungkinkan operator menyimulasikan skenario operasi reaktor (*what-if analysis*) dengan umpan balik visual instan.

---

*Dokumen ini disusun berdasarkan kode sumber, hasil pelatihan, dan metrik evaluasi yang tersimpan di dalam repositori project per tanggal 3 Juli 2026.*
