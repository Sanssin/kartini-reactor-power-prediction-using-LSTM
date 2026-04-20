# Reaktor Kartini — LSTM Power Prediction

> **Pengembangan Model Prediksi Dinamika Daya Reaktor Menggunakan Algoritma
> Long Short-Term Memory (LSTM) Berdasarkan Data Historis Operasi**

Politeknik Teknologi Nuklir Indonesia

---

## Status Project

🟡 **Tahap perencanaan** — kerangka kode dan dokumentasi sudah disiapkan.
Implementasi dimulai setelah data historis operasi tersedia.

## Struktur Project

```
reaktor-kartini-lstm/
├── data/
│   ├── raw/          # Data mentah (read-only)
│   ├── processed/    # Data setelah preprocessing
│   └── splits/       # Array numpy train/val/test
├── notebooks/
│   └── 01_explorasi_data.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/           # Model tersimpan (.keras)
├── results/          # Plot dan metrik evaluasi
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

# 2. Preprocessing
python src/preprocessing.py

# 3. Training
python src/train.py

# 4. Evaluasi
python src/evaluate.py

# 5. Prediksi
python src/predict.py
```
