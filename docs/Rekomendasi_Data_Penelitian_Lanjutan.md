# Rekomendasi Pengumpulan Data untuk Pengembangan Model Selanjutnya

Dokumen ini berisi catatan mengenai jenis data lapangan (Reaktor Kartini) yang sangat direkomendasikan untuk dikumpulkan di masa mendatang. Memasukkan data-data ini ke dalam model LSTM akan mengubah model dari sekadar *"Black-Box"* menjadi AI yang benar-benar memahami Termohidrolika dan Kinetika Reaktor (Physics-Informed Neural Network tingkat lanjut).

---

## 1. Tabel Kalibrasi Batang Kendali (Integral Rod Worth)
Saat ini, model menggunakan fungsi Sigmoid (Logistik) tebakan untuk menyimulasikan S-Curve reaktivitas. Ini merupakan pendekatan yang bagus, namun bisa dibuat sempurna jika kita memiliki data kalibrasi asli.
*   **Data yang dibutuhkan:** Tabel atau fungsi matematika yang memetakan **Posisi Batang (%)** menjadi nilai reaktivitas dalam satuan **pcm (per cent mille)** atau **$ (Dollar)**.
*   **Alasan:** Batang kendali tidak memiliki efek yang seragam. 1% tarikan di posisi bawah berbeda dampaknya dengan 1% di posisi tengah. Dengan data pcm, model tidak perlu menebak-nebak seberapa kuat efek batang tersebut.

## 2. Suhu Air Pendingin Primer (Coolant Temperature)
*   **Data yang dibutuhkan:** Suhu air pendingin yang masuk (*inlet*) dan keluar (*outlet*) dari teras reaktor, tercatat secara *real-time* bersisian dengan posisi batang.
*   **Alasan:** Reaktor TRIGA memiliki *Negative Temperature Coefficient* (Koefisien Suhu Negatif). Saat air memanas, reaktivitas akan turun (reaktor mengerem dengan sendirinya). Jika model tahu suhu air sedang naik, ia akan otomatis memprediksi laju kenaikan daya yang lebih lambat meskipun batang ditarik.

## 3. Temperatur Bahan Bakar Aktual (Real-time Fuel Temp)
*   **Data yang dibutuhkan:** Pembacaan termokopel dari *Instrumented Fuel Element* (IFE) secara *real-time*.
*   **Alasan:** Efek *Doppler Broadening*. Saat bahan bakar uranium-zirkonium hidrida (U-ZrH) memanas, ia langsung menyerap lebih banyak neutron seketika. Ini adalah mekanisme keselamatan utama TRIGA. Data ini akan sangat membantu prediksi *overshoot* saat kenaikan daya yang agresif.

## 4. Riwayat Operasi Sebelumnya (Efek Xenon/Samarium Poisoning)
*   **Data yang dibutuhkan:** *Waktu istirahat* (durasi jam) sejak reaktor terakhir kali dimatikan sebelum sesi saat ini dimulai.
*   **Alasan:** Jika reaktor baru saja dimatikan kemarin, akan ada banyak tumpukan gas Xenon-135 (racun neutron) di teras. Akibatnya, operator harus menarik batang kendali **jauh lebih tinggi** untuk mencapai daya 100 kW. Jika reaktor sudah istirahat 1 bulan, Xenon sudah meluruh, sehingga posisi kritis batang akan lebih rendah. LSTM butuh konteks "waktu istirahat" ini untuk menebak *starting point* yang benar.

## 5. Saluran Daya Logaritmik (Log Power Channel)
*   **Data yang dibutuhkan:** Pembacaan daya dari detektor logaritmik (saat ini kemungkinan yang kita gunakan adalah *linear channel* atau kombinasi).
*   **Alasan:** Di daya sangat rendah (1 Watt hingga 10 kW), pergerakan reaktor lebih jelas terlihat di skala logaritmik. Memiliki dua kolom fitur (*Power Linear* dan *Power Log*) akan membuat akurasi model lebih tajam, mulai dari *startup* hingga operasi penuh.

---
**Catatan untuk Penulis (Skripsi):**
Anda dapat melampirkan isi dokumen ini ke dalam Bab Saran (Bab 5) pada naskah skripsi Anda. Hal ini akan menunjukkan bahwa Anda sangat menguasai keterbatasan model saat ini dari perspektif **Teknik Nuklir**, dan memiliki peta jalan (*roadmap*) yang jelas untuk riset lanjutan!
