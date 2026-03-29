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
├── models/           # Model tersimpan (.h5)
├── results/          # Plot dan metrik evaluasi
├── CLAUDE.md         # Instruksi untuk Claude Code
├── AGENTS.md         # Instruksi umum AI agent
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

# 2. Preprocessing
python src/preprocessing.py

# 3. Training
python src/train.py

# 4. Evaluasi
python src/evaluate.py

# 5. Prediksi
python src/predict.py
```
