# AGENTS.md — Panduan Umum untuk AI Agent

> File ini berlaku untuk semua AI agent yang digunakan dalam project ini,
> termasuk Claude Code, GitHub Copilot, Cursor, dan sejenisnya.
> Untuk instruksi spesifik per tool, lihat CLAUDE.md atau .github/copilot-instructions.md

---

## Identitas Project

| Atribut          | Nilai                                                                 |
|------------------|-----------------------------------------------------------------------|
| Nama project     | Reaktor Kartini LSTM Power Prediction                                 |
| Tipe ML          | Time Series Regression (Sequential Prediction)                        |
| Algoritma utama  | Long Short-Term Memory (LSTM)                                         |
| Framework        | TensorFlow 2.x / Keras                                                |
| Bahasa           | Python 3.9+                                                           |
| Domain           | Fisika reaktor nuklir / Nuclear Engineering                           |
| Status           | Tahap evaluasi & penulisan paper (skripsi S1)                         |

---

## Apa yang Boleh Dilakukan AI Agent

### ✅ Diizinkan

- Membaca semua file di seluruh direktori project
- Membuat file baru di `src/`, `notebooks/`, `results/`
- Memodifikasi file di `src/`, `notebooks/`, `requirements.txt`, `README.md`
- Menjalankan script Python untuk testing dan validasi (WAJIB selalu menggunakan virtual environment di `.\venv\Scripts\python.exe`)
- Menginstal library dari `requirements.txt` atau yang sesuai tech stack
- Membuat visualisasi dan menyimpannya ke `results/`
- Menyimpan model ke `models/` dengan nama yang informatif dan berversi
- Menjalankan aplikasi Streamlit (`app.py`) untuk uji simulator via `.\venv\Scripts\streamlit.exe` atau python venv

### ❌ Dilarang (Tanpa Konfirmasi Eksplisit Developer)

- **Memodifikasi atau menghapus** file apapun di `data/raw/`
- **Menghapus** file model di `models/`
- **Mengganti** framework dari TensorFlow ke PyTorch atau lainnya
- **Menambah** dependensi baru ke `requirements.txt`
- **Mengubah** struktur direktori utama project
- **Commit atau push** ke Git tanpa instruksi

---

## Prioritas saat Ada Konflik Instruksi

```
Instruksi langsung developer (chat/prompt)
        > CLAUDE.md / copilot-instructions.md
                > AGENTS.md
                        > Asumsi default AI agent
```

Artinya: jika developer secara eksplisit meminta sesuatu yang berbeda dari
file ini, ikuti permintaan developer — tapi sampaikan jika ada potensi konflik.

---

## Konteks Domain yang Wajib Dipahami

### Reaktor Kartini

Reaktor Kartini adalah reaktor riset jenis TRIGA Mark II milik BRIN
(Badan Riset dan Inovasi Nasional) yang berlokasi di Yogyakarta, Indonesia.
Dioperasikan pada daya termal maksimum 100 kW.

### Tentang Data Historis Operasi

Data historis operasi reaktor umumnya berisi rekaman parameter fisika
selama reaktor beroperasi. Kemungkinan kolom yang ada:

| Kolom (kemungkinan)   | Satuan       | Keterangan                          |
|-----------------------|--------------|-------------------------------------|
| timestamp             | datetime     | Waktu pencatatan                    |
| daya / power          | kW           | Daya termal reaktor (TARGET)        |
| posisi_batang_kendali | cm / %       | Posisi control rod (kompensasi & regulator) |
| fluks_neutron         | n/cm²·s      | Neutron flux                        |
| temp_pendingin        | °C           | Suhu air pendingin (coolant)        |

> ⚠️ Nama kolom aktual tergantung file data yang tersedia di `data/raw/`.
> Selalu inspeksi file data sebelum menulis kode preprocessing.

### Batasan Fisika yang Harus Dihormati

- Nilai daya tidak boleh negatif → jika prediksi negatif, ada bug
- Nilai daya tidak melebihi 100 kW dalam operasi normal
- Perubahan daya yang sangat tiba-tiba (spike) mungkin anomali, bukan noise biasa
- Reaktor dalam kondisi shutdown memiliki daya ≈ 0 kW

---

## Standar Kualitas Kode

### Setiap file Python di `src/` harus memiliki:

```python
"""
Modul: nama_file.py
Deskripsi: Penjelasan singkat fungsi modul ini.
Author: Ihsan
Project: Reaktor Kartini LSTM Power Prediction
"""

import ...  # stdlib dulu
import ...  # third-party kemudian
```

### Setiap fungsi harus memiliki docstring:

```python
def nama_fungsi(param: tipe) -> tipe_return:
    """Satu kalimat ringkasan fungsi.

    Args:
        param: Penjelasan parameter.

    Returns:
        Penjelasan nilai yang dikembalikan.

    Raises:
        ValueError: Jika kondisi tertentu tidak terpenuhi.
    """
```

### Logging dan Progress

Untuk script training yang lama, gunakan print atau logging yang informatif:

```python
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

logger.info("Memulai preprocessing data...")
logger.info(f"Jumlah sampel: {len(df)}")
logger.info("Preprocessing selesai. Data disimpan ke data/processed/")
```

---

## Cara Melaporkan Masalah ke Developer

Jika AI agent menemukan kondisi yang membutuhkan keputusan developer,
sampaikan dengan format:

```
⚠️  PERLU KEPUTUSAN DEVELOPER

Masalah: [deskripsi masalah]
Lokasi: [file:baris]
Pilihan:
  A) [opsi pertama] → dampak: ...
  B) [opsi kedua]   → dampak: ...

Rekomendasi saya: [pilihan] karena [alasan]
```

---

## Glossary Istilah Project

| Istilah          | Penjelasan                                                   |
|------------------|--------------------------------------------------------------|
| LSTM             | Long Short-Term Memory — jenis RNN untuk data sequential     |
| Sequence length  | Jumlah timestep input untuk satu prediksi (default: 90)      |
| GroupShuffleSplit| Splitting data harus berbasis sesi, bukan baris (mencegah leakage)|
| Sliding window   | Teknik membuat sequences dari data time series               |
| Scaler           | Objek normalisasi data (MinMaxScaler dari sklearn)           |
| Inverse transform| Mengembalikan data normalized ke satuan asli (kW)            |
| Checkpoint       | Snapshot model tersimpan di tengah training                  |
| Early stopping   | Menghentikan training jika val_loss tidak membaik            |
| RMSE             | Root Mean Squared Error — metrik evaluasi utama              |
| MAE              | Mean Absolute Error                                          |
| MAPE             | Mean Absolute Percentage Error                               |
| R²               | Koefisien determinasi (seberapa baik model fit data)         |
| Re-balancing     | Teknik downsampling data steady-state untuk menyeimbangkan proporsi data transien |
| Guardrail        | Batasan fisika yang diterapkan pada prediksi (misal: daya tidak boleh negatif)     |
| Rod Worth        | Ukuran kemampuan batang kendali menyerap neutron pada posisi tertentu              |

---

*File ini adalah panduan hidup — perbarui sesuai perkembangan project.*
