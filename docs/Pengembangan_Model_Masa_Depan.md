# Pengembangan Model Masa Depan (Future Model Developments)

Dokumen ini berisi peta jalan (*roadmap*) strategis untuk pengembangan lanjutan model *Deep Learning* Reaktor Kartini. Pengembangan ini tidak hanya berfokus pada akurasi statistik (seperti MAE atau RMSE), melainkan pada **kepatuhan model terhadap hukum fisika (Physics Compliance)** dan kesiapan model untuk menjadi *Digital Twin* (Kembaran Digital) kelas industri.

---

## 1. Physics-Informed Neural Networks (PINN-LSTM)

### Konsep Masalah Saat Ini
Model LSTM Anda saat ini murni berbasis data (*Data-Driven*). AI hanya belajar dari tren naik/turunnya data CSV, tanpa mengerti apa itu "Reaktor Nuklir". Jika AI tidak pernah melihat data anomali tertentu di masa lalu, ia bisa saja memprediksi daya menjadi **negatif (-5 kW)**, yang mana hal itu mustahil di dunia nyata. Saat ini, perlindungan tersebut masih di-koding secara paksa (manual *guardrail*) di dalam `app.py`.

### Solusi PINN (Physics-Informed)
Pendekatan PINN menyatukan **Persamaan Kinetika Reaktor Titik (Point Kinetics Equations)** langsung ke dalam otak model saat masa pelatihan (*training*).

Alih-alih hanya menghukum model jika tebakannya melenceng dari data asli (MSE Loss biasa), kita **menambah hukuman baru** jika tebakan model melanggar hukum fisika:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda \mathcal{L}_{\text{physics}}
$$

$\mathcal{L}_{\text{physics}}$ dihitung dengan memasukkan hasil prediksi daya model ($n(t)$) ke dalam turunan persamaan diferensial kinetika neutron:

$$
\frac{dn}{dt} = \frac{\rho(t) - \beta}{\Lambda} n(t) + \sum_{i=1}^{6} \lambda_i C_i(t)
$$

**Keunggulan Mutlak:**
Model akan menjadi sangat tangguh saat dihadapkan pada skenario ekstrim (*Out-of-Distribution*) karena insting fisika mencegahnya membuat tebakan yang tidak masuk akal, bahkan jika data pelatihannya terbatas.

---

## 2. Transisi Penuh ke Arsitektur Transformer (Informer / PatchTST)

### Konsep Masalah Saat Ini
Sehebat apapun LSTM atau Seq2Seq, mereka tetap memproses data secara berurutan dari kiri ke kanan (sekuensial). Hal ini memakan waktu (komputasi lambat) dan rentan mengalami fenomena *Vanishing Gradient* jika *sliding window* diperpanjang dari 90 detik menjadi, misalnya, 1000 detik (15 menit).

### Solusi Transformer Time-Series
Mengganti arsitektur *Recurrent* (LSTM) sepenuhnya dengan mekanisme **Self-Attention** yang menjadi tulang punggung model LLM (seperti ChatGPT), yang khusus dimodifikasi untuk angka berurutan (*Time-Series Transformer*).
*   **Informer (ProbSparse Attention):** Alih-alih membandingkan setiap detik dengan detik lainnya (yang sangat berat untuk RAM), Informer menyeleksi titik-titik krusial secara probabilistik. Sangat cocok untuk simulasi reaktor berdurasi panjang.
*   **PatchTST (Patch Time Series Transformer):** Arsitektur paling modern (*State-of-the-Art*). Menggabungkan 5-10 detik data daya reaktor ke dalam satu "Patch" (Kata), lalu biarkan *Self-Attention* mencari hubungan antar "Patch" tersebut layaknya AI membaca sebuah kalimat.

---

## 3. Deteksi Anomali Operasi Secara Mandiri (LSTM Autoencoder)

### Konsep Dasar
Saat ini sistem menggunakan ambang batas manual (misal: jika daya > 100 kW = Peringatan). Namun, bagaimana jika daya masih 80 kW, tetapi laju kenaikannya terlalu cepat secara tidak wajar? 

Kita dapat membangun model AI kedua (pendamping) yang disebut **LSTM Autoencoder** berjenis *Unsupervised Learning*.

### Cara Kerja Teknis
1.  **Encoder:** Melatih AI untuk mengompresi sejarah sensor normal menjadi *barcode* sempit (vektor *Latent Space*).
2.  **Decoder:** Melatih AI merakit ulang *barcode* tersebut kembali menjadi grafik sensor normal.
3.  **Mekanisme Deteksi:** Saat reaktor sedang berjalan, AI pendamping ini terus merekonstruksi data. Jika terjadi anomali (misal sensor rusak atau pendingin mampet), *barcode*-nya tidak akan bisa dirakit dengan sempurna oleh Decoder. Nilai kesalahan rakitan (*Reconstruction Error*) yang melonjak tajam ini akan otomatis membunyikan alarm **sebelum** daya sempat menyentuh batas bahaya 100 kW.

---

## 4. Digital Twin Berbasis MIMO (Multi-Input Multi-Output)

### Konsep Dasar
Keselamatan reaktor nuklir sesungguhnya tidak hanya ditentukan oleh daya neutronik, melainkan oleh parameter termohidrolik (panas). Jika kita ingin membuat simulator yang sempurna, memprediksi daya saja tidak cukup.

### Perluasan Model
Mengubah arsitektur *Output Layer* LSTM dari sekadar menebak 1 nilai (`Dense(1)`), menjadi **memprediksi banyak indikator sekaligus (`Dense(3)`)**:
1.  Daya Termal (kW)
2.  Suhu Elemen Bahan Bakar / *Instrumented Fuel Element* (°C)
3.  Suhu Air Pendingin Keluar (°C)

Tantangannya adalah Anda membutuhkan kumpulan data (*dataset*) dari SCADA reaktor yang mencakup suhu bahan bakar dan pendingin, serta melakukan *scaling* yang kompleks agar ketiga variabel target tersebut tidak saling mendominasi fungsi *Loss* saat pelatihan.
