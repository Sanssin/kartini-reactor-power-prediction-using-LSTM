# Pengembangan Model Masa Depan (Future Model Developments)

Dokumen ini berisi peta jalan (*roadmap*) dan blueprint konseptual untuk pengembangan model kecerdasan buatan Reaktor Kartini di masa depan. Rekomendasi di bawah ini dirancang untuk meningkatkan akurasi, stabilitas fisik (*physics compliance*), keselamatan operasional, dan fungsionalitas model menuju *Digital Twin* yang sesungguhnya.

---

## 1. Physics-Informed Neural Networks (PINN-LSTM)

### Konsep Dasar
Saat ini, model LSTM bersifat *purely data-driven* (hanya belajar dari pola data). Pembatasan fisik reaktor (seperti daya tidak boleh negatif atau laju kenaikan daya dibatasi) dipaksa menggunakan *guardrail* manual di tingkat aplikasi (`app.py`). 

Pendekatan PINN menyisipkan **Persamaan Kinetika Reaktor Titik (Point Kinetics Equations)** dan koefisien umpan balik reaktivitas termal secara langsung ke dalam fungsi kerugian (*loss function*) model saat proses pelatihan.

### Implementasi Teknis
Fungsi kerugian kustom (*custom loss function*) di TensorFlow dapat dirumuskan sebagai berikut:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda \mathcal{L}_{\text{physics}}$$

Di mana $\mathcal{L}_{\text{physics}}$ meminimalkan deviasi prediksi terhadap persamaan diferensial kinetika neutron:
$$\frac{dn}{dt} = \frac{\rho(t) - \beta}{\Lambda} n(t) + \sum_{i=1}^{6} \lambda_i C_i(t)$$

### Keuntungan
* **Physics-Compliant:** Model secara alami akan menolak prediksi perubahan daya yang tidak realistis secara fisika.
* **Generalisasi Lebih Tinggi:** Model dapat memprediksi kondisi transien di luar data latih (Out-of-Distribution) dengan tetap mematuhi hukum kekekalan neutron.

---

## 2. Transformer & Attention-Based Models (Informer / PatchTST)

### Konsep Dasar
Mengganti arsitektur berulang (*recurrent*) seperti LSTM/GRU dengan mekanisme *Self-Attention* yang dirancang khusus untuk runut waktu jangka panjang, seperti arsitektur **Informer** atau **PatchTST**.

### Implementasi Teknis
* Menggunakan representasi *patch* (mengelompokkan beberapa timestep menjadi satu token) untuk mempertahankan konteks lokal dan mengurangi beban komputasi.
* Menerapkan *ProbSparse Self-Attention* (pada Informer) untuk memilah titik-titik waktu penting yang paling memengaruhi dinamika reaktor.

### Keuntungan
* **Long-Term Forecasting:** Sangat unggul dalam memprediksi rentang waktu yang panjang (misalnya 30 menit ke depan) tanpa mengalami penurunan gradien (*vanishing gradient*).
* **Interpretability:** Bobot perhatian (*attention weights*) dapat divisualisasikan dalam bentuk heatmap untuk menganalisis kapan tepatnya pergerakan batang kendali mulai memicu efek reaktivitas balik yang signifikan.

---

## 3. Deteksi Anomali Operasi (LSTM Autoencoder)

### Konsep Dasar
Membangun model pendamping bertipe *unsupervised learning* menggunakan **LSTM Autoencoder** yang bertugas memantau apakah reaktor sedang dioperasikan dalam kondisi aman atau berbahaya.

### Implementasi Teknis
* **Encoder:** Mengompresi sejarah runtun waktu batang kendali dan daya menjadi vektor representasi dimensi rendah (*latent space*).
* **Decoder:** Mencoba merekonstruksi kembali urutan data asli dari *latent space* tersebut.
* **Metode Deteksi:** Jika kesalahan rekonstruksi (*reconstruction error*) melebihi ambang batas tertentu, berarti reaktor sedang berada dalam kondisi transien ekstrem atau tidak stabil (anomali).

### Keuntungan
* **Sistem Peringatan Dini:** Memberikan alarm peringatan kepada operator sebelum daya reaktor melewati batas kritis keselamatan atau memicu *SCRAM* otomatis.

---

## 4. Model MIMO (Multi-Input Multi-Output) Digital Twin

### Konsep Dasar
Meningkatkan model dari memprediksi parameter tunggal (daya reaktor) menjadi model yang mampu memprediksi beberapa parameter termal teras secara bersamaan (daya, suhu bahan bakar, dan suhu pendingin).

### Implementasi Teknis
* Mengubah lapisan keluaran terakhir model (`Dense(1)`) menjadi lapisan dengan beberapa neuron keluaran (misalnya `Dense(3)` untuk daya, suhu bahan bakar IFE, dan suhu air pendingin).
* Menyelaraskan normalisasi (*scaler*) untuk masing-masing parameter target agar proses latihan tetap seimbang.

### Keuntungan
* **Digital Twin Sejati:** Keselamatan reaktor nuklir sesungguhnya ditentukan oleh batas termohidrolika (suhu kelongsong bahan bakar). Dengan memprediksi parameter termal ini secara *real-time*, simulator menjadi representasi reaktor nyata yang jauh lebih akurat.

---

## 5. Pembelajaran Berjalan (Online Learning / Adaptive Prediction)

### Konsep Dasar
Menerapkan mekanisme pembaruan parameter model secara adaptif saat simulasi sedang dijalankan, memanfaatkan data operasi terbaru tanpa perlu melakukan *retrain* penuh dari awal.

### Implementasi Teknis
* Memadukan **Filter Kalman (Kalman Filter)** dengan prediksi LSTM untuk mengoreksi bias secara dinamis.
* Melakukan *fine-tuning* terarah dengan laju pembelajaran (*learning rate*) yang sangat kecil pada batch data beberapa menit terakhir yang sedang berjalan.

### Keuntungan
* **Adaptasi terhadap Fuel Burnup:** Seiring waktu, kandungan bahan bakar reaktor mengalami penyusutan (*burnup*), yang mengubah sensitivitas batang kendali. *Online learning* menjaga model tetap akurat sepanjang siklus hidup teras reaktor tanpa intervensi manual.
