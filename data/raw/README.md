# Data Mentah (Restricted)

Data operasi Reaktor Kartini (BRIN Yogyakarta) **tidak disertakan** di repositori ini.
Data bersifat terbatas dan hanya diberikan atas permintaan.

Untuk meminta akses, hubungi nur.ihsanudin@polteknuklir.ac.id dengan menyebutkan
nama, institusi, dan tujuan penggunaan.

## Struktur yang diharapkan setelah data diterima

```text
data/raw/data_operasi_reaktor_kartini/csv/YYYY_MM_DD.csv
data/processed/merged_kartini.csv   # dihasilkan oleh scripts/merge_dataset.py
```

Setelah menaruh data di `data/raw/`, jalankan:

```bash
python scripts/merge_dataset.py
python src/preprocessing.py
```
