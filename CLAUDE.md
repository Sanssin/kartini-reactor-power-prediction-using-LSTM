# CLAUDE.md — Panduan AI Agent untuk Project LSTM Reaktor Kartini

> File ini adalah instruksi untuk Claude Code (AI agent) agar memahami konteks,
> konvensi, dan aturan pengembangan project ini secara konsisten.

---

## 🎯 Konteks Project

**Nama Project:** Pengembangan Model Prediksi Dinamika Daya Reaktor Menggunakan
Algoritma Long Short-Term Memory (LSTM) Berdasarkan Data Historis Operasi

**Institusi:** Politeknik Teknologi Nuklir Indonesia (PTNI)

**Domain:** Machine Learning untuk sistem fisika reaktor nuklir — khususnya
Reaktor Kartini (reaktor riset Triga Mark II, Yogyakarta, Indonesia).

**Tujuan utama:** Membangun model LSTM yang mampu memprediksi nilai daya reaktor
(dalam satuan kW atau MW) berdasarkan data historis operasi reaktor. Model ini
digunakan untuk analisis tren dan early warning terhadap anomali operasi.

---

## 🗂️ Struktur Project

```
reaktor-kartini-lstm/
├── app.py              # Streamlit simulator untuk prediksi interaktif
├── run_simulasi.py     # Entrypoint launcher PyInstaller (.exe)
├── data/
│   ├── raw/            # Data historis mentah — JANGAN dimodifikasi
│   ├── processed/      # Hasil preprocessing (cleaned, normalized)
│   └── splits/         # Array numpy hasil split train/val/test
├── docs/               # Dokumentasi teknis
├── models/             # File model tersimpan (.keras / .pkl)
├── notebooks/          # Khusus Jupyter Notebook (.ipynb) eksplorasi
├── scripts/            # Script bantu, diagnostik, ETL & visualisasi paper
├── src/                # Modul inti ML (preprocessing, model, train, evaluate, predict)
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── runtime_env.py    # Konfigurasi runtime environment
├── results/            # Plot, paper figures, metrik evaluasi, laporan
├── requirements.txt
├── CLAUDE.md           # ← kamu sedang baca ini
├── AGENTS.md
└── README.md
```

### Aturan Penting Struktur

- **`data/raw/`** bersifat **read-only**. Jangan pernah mengubah file di sini.
  Semua transformasi harus menghasilkan file baru di `data/processed/`.
- **`notebooks/`** hanya untuk eksplorasi. Kode final dipindahkan ke `src/`.
- **`models/`** menyimpan checkpoint dan model final dengan versioning eksplisit
  (misal: `lstm_v1_epoch50.keras`).
- **`results/`** menyimpan semua artefak output: plot, JSON metrik, laporan.

---

## 🛠️ Tech Stack

| Komponen         | Library / Tool              | Versi Minimum |
|------------------|-----------------------------|---------------|
| Bahasa           | Python                      | 3.9+          |
| Deep Learning    | TensorFlow / Keras          | 2.12+         |
| Preprocessing    | scikit-learn, pandas, numpy | latest stable |
| Visualisasi      | matplotlib, seaborn         | latest stable |
| Notebook         | JupyterLab                  | latest stable |
| Versioning       | Git + GitHub                | —             |

**Catatan:** Gunakan TensorFlow/Keras sebagai framework utama, **bukan PyTorch**.
scikit-learn hanya digunakan untuk preprocessing (MinMaxScaler, train_test_split)
dan evaluasi metrik tambahan.

---

## 📐 Konvensi Kode

### Umum

- Gunakan **Python 3.9+** dengan type hints di semua fungsi di `src/`.
- Ikuti **PEP 8** untuk gaya penulisan kode.
- Semua fungsi di `src/` **wajib memiliki docstring** (Google style).
- Hindari hardcoded value — gunakan konstanta di bagian atas file atau file
  `config.py` jika diperlukan.

### Penamaan

```python
# Variabel & fungsi → snake_case
sequence_length = 90
def build_lstm_model(input_shape, units):

# Konstanta → UPPER_SNAKE_CASE
RANDOM_SEED = 42
SEQUENCE_LENGTH = 90
TEST_SIZE = 0.2

# Kelas → PascalCase
class ReactorDataLoader:
```

### Reproducibility

Selalu set random seed di awal setiap script training:

```python
import random
import numpy as np
import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
```

---

## 🔄 Alur Kerja (Pipeline)

```
data/raw/  →  preprocessing.py  →  data/splits/
                                         ↓
                                     model.py  (definisi arsitektur)
                                         ↓
                                     train.py  (training loop)
                                         ↓
                                     models/*.keras
                                         ↓
                                    evaluate.py → results/
                                         ↓
                                    predict.py  (inferensi)
```

---

## 📋 Deskripsi Tiap File di `src/`

### `preprocessing.py`

Tanggung jawab:
- Load data dari `data/raw/`
- Cleaning: handle missing values, outlier detection
- Normalisasi fitur menggunakan `MinMaxScaler`
- Membuat sliding window sequences `(X, y)` untuk input LSTM
- Split data: train / validation / test
- Simpan hasil ke `data/splits/` dan `data/processed/`

Fungsi utama yang harus ada:
```python
def load_raw_data(filepath: str) -> pd.DataFrame
def clean_data(df: pd.DataFrame) -> pd.DataFrame
def normalize_data(df: pd.DataFrame) -> tuple[np.ndarray, MinMaxScaler]
def create_sequences(data: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]
def split_and_save(X, y, output_dir: str) -> None
```

### `model.py`

Tanggung jawab:
- Definisi arsitektur model LSTM menggunakan Keras
- Fungsi builder yang menerima hyperparameter sebagai argumen

Fungsi utama:
```python
def build_lstm_model(
    input_shape: tuple,
    lstm_units: list[int],
    dropout_rate: float,
    learning_rate: float
) -> tf.keras.Model
```

Arsitektur saat ini (~119.5K trainable params):
```python
model = Sequential([
    LSTM(units=128, return_sequences=True, input_shape=input_shape),
    LayerNormalization(),
    Dropout(0.1),
    LSTM(units=64, return_sequences=False),
    LayerNormalization(),
    Dropout(0.1),
    Dense(1)  # prediksi perubahan daya (Delta power)
])
# Loss function: MSE (Mean Squared Error)
```

### `train.py`

Tanggung jawab:
- Load data dari `data/splits/`
- Inisialisasi model dari `model.py`
- Training dengan callbacks: `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`
- Simpan model final dan history ke `models/` dan `results/`

### `evaluate.py`

Tanggung jawab:
- Load model dari `models/`
- Kalkulasi metrik: **RMSE, MAE, MAPE, R²**
- Inverse transform prediksi ke satuan asli (kW)
- Generate dan simpan plot perbandingan prediksi vs aktual

### `predict.py`

Tanggung jawab:
- Load model terlatih
- Menerima input sequence baru
- Mengembalikan prediksi dalam satuan asli

### `runtime_env.py`

Tanggung jawab:
- Konfigurasi runtime environment (path, device, logging)
- Deteksi otomatis GPU/CPU
- Pengaturan environment variables untuk TensorFlow

### `app.py` (root project)

Tanggung jawab:
- Antarmuka Streamlit untuk simulasi prediksi secara interaktif
- Visualisasi real-time hasil prediksi model
- Load model terlatih dari `models/`

---

## ⚛️ Konteks Domain Reaktor Kartini

Informasi ini penting agar AI agent tidak menghasilkan kode yang tidak relevan
secara fisika:

- **Jenis reaktor:** TRIGA Mark II (Training, Research, Isotope production, GA)
- **Daya nominal:** 100 kW (thermal)
- **Variabel target prediksi:** Daya reaktor (kW)
- **Kemungkinan fitur input (tergantung data historis yang tersedia):**
  - Posisi batang kendali (control rod position)
  - Fluks neutron (neutron flux)
  - Temperatur air pendingin (coolant temperature)
  - Waktu operasi (timestamp / elapsed time)
  - ~~Temperatur bahan bakar (fuel temperature)~~ — **dihapus dari model**
    karena tidak tersedia secara konsisten dalam data historis
- **Rentang nilai daya:** 0 kW (shutdown) hingga ~100 kW (daya penuh)
- **Anomali yang perlu diwaspadai:** lonjakan daya mendadak (power spike),
  fluktuasi yang tidak wajar, tren penurunan/kenaikan tidak normal

> ⚠️ **Penting:** Semua nilai prediksi harus masuk akal secara fisika.
> Jika model memprediksi nilai negatif atau di atas batas nominal, itu
> adalah indikasi masalah pada preprocessing atau arsitektur model.

---

## ✅ Perintah yang Sering Digunakan

```bash
# Install dependensi
pip install -r requirements.txt

# Jalankan preprocessing
python src/preprocessing.py

# Training model
python src/train.py

# Evaluasi model
python src/evaluate.py

# Prediksi
python src/predict.py --model models/lstm_v1.keras --input data/splits/X_test.npy

# Jalankan Streamlit simulator
streamlit run app.py

# Jalankan Jupyter
jupyter lab notebooks/
```

---

## 🚫 Larangan untuk AI Agent

1. **Jangan modifikasi** file apapun di `data/raw/`
2. **Jangan gunakan** PyTorch — project ini menggunakan TensorFlow/Keras
3. **Jangan hardcode** path absolut — selalu gunakan path relatif dari root project
4. **Jangan hapus** file model di `models/` tanpa konfirmasi eksplisit
5. **Jangan asumsikan** nama kolom dataset — selalu cek `data/raw/` terlebih dahulu
6. **Jangan skip** inverse transform saat menampilkan hasil prediksi
7. **Jangan tambah** library baru ke `requirements.txt` tanpa memberitahu developer

---

## 💬 Cara Berinteraksi yang Efektif

Ketika meminta bantuan ke Claude Code, gunakan pola ini:

```
# Baik ✅
"Tambahkan fungsi create_sequences() di src/preprocessing.py 
 dengan parameter seq_len=60, sesuai konvensi yang ada di CLAUDE.md"

# Kurang jelas ❌
"Buat preprocessing"
```

Untuk debugging, selalu sertakan:
- File mana yang bermasalah
- Error message lengkap
- Contoh data input (jika relevan)

---

*Dokumen ini diperbarui seiring perkembangan project.*
*Terakhir diperbarui: Juli 2026*
