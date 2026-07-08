# Blueprint Pengembangan Lanjutan: Arsitektur Seq2Seq dengan Attention

Dokumen ini berisi cetak biru (*blueprint*) konseptual dan rincian teknis mendalam untuk meningkatkan model prediksi Reaktor Kartini dari LSTM konvensional menjadi **Sequence-to-Sequence (Seq2Seq) dengan mekanisme Attention**. 

Blueprint ini dirancang khusus sebagai panduan utama jika penelitian ini dilanjutkan untuk **Tugas Akhir (Skripsi) atau Tesis**, karena mengusung nilai kebaruan (*novelty*) yang sangat tinggi dalam pemodelan dinamika reaktor nuklir.

---

## 1. Analisis Kelemahan Model Saat Ini (Autoregresif LSTM)

Model yang Anda bangun saat ini menggunakan pola **Many-to-One (Autoregresif)**:
*   **Cara Kerja:** Model melihat sejarah 90 detik terakhir, lalu memprediksi *hanya 1 detik ke depan* ($t+1$). Untuk memprediksi detik ke-2 ($t+2$), hasil prediksi $t+1$ dimasukkan kembali ke dalam model sebagai input baru. Proses ini diulang terus-menerus.
*   **Kelemahan Fatal:** *Error Accumulation* (Akumulasi Kesalahan). Jika prediksi pada detik ke-1 memiliki sedikit bias/error, error tersebut akan ikut masuk sebagai input untuk tebakan detik ke-2. Akibatnya, untuk prediksi jangka panjang (misal 30 detik ke depan), kurva daya cenderung menyimpang dari kenyataan.
*   **Kelemahan Fisika:** LSTM memiliki keterbatasan memori bawaan. Dalam reaktor, daya saat ini sangat dipengaruhi oleh kejadian di masa lalu akibat efek *delayed neutrons* (neutron kasip). LSTM biasa cenderung "melupakan" kejadian spesifik di awal *sliding window* seiring berjalannya waktu komputasi internal.

---

## 2. Mengapa Seq2Seq + Attention adalah Solusi Sempurna?

Arsitektur **Seq2Seq (Encoder-Decoder)** menggunakan pola **Many-to-Many**. Alih-alih menebak satu demi satu, model ini dirancang untuk langsung "mencetak" sebuah grafik lintasan masa depan sekaligus.

### A. Peran Encoder (Sang Perekam Sejarah)
Encoder bertugas menelan seluruh data masukan 90 detik terakhir (posisi batang kendali, daya). Namun, alih-alih langsung menebak masa depan, Encoder mengubah seluruh informasi tersebut menjadi sebuah vektor matematis padat yang disebut **Context Vector** (Representasi Memori).

### B. Peran Decoder (Sang Peramal Masa Depan)
Decoder menerima *Context Vector* dari Encoder. Berbekal memori padat ini, Decoder secara langsung memproduksi 10 atau 30 langkah prediksi masa depan dalam sekali eksekusi (tanpa perlu *looping* manual). Karena ditebak sekaligus, akumulasi *error* autoregresif dapat dihindari.

### C. Peran Attention (Sang "Mata" Pengamat Fisika)
Inilah bintang utamanya. Tanpa Attention, Decoder hanya bergantung pada satu *Context Vector* statis. 
Dengan **Mekanisme Attention**, setiap kali Decoder ingin menebak daya di detik tertentu di masa depan, ia **diizinkan menoleh kembali (melihat seluruh output Encoder dari detik 1 hingga 90)**. 
*   **Analogi Fisika:** Mekanisme Attention bertindak persis seperti *delayed neutron precursors*. Jika terjadi *SCRAM* (penurunan batang kendali drastis) pada detik ke-15, mekanisme Attention akan memberikan **"Bobot Tinggi"** (*high attention score*) pada detik ke-15 tersebut saat memprediksi penurunan daya di detik ke-20, mengabaikan detik-detik stabil lainnya. 
*   **Interpretability (Kejelasan):** Anda bisa mengekstrak matriks bobot Attention ini dan menggambarnya menjadi *Heatmap* warna-warni di paper Skripsi Anda, membuktikan bahwa AI Anda memahami hukum fisika tanpa diajari rumus!

---

## 3. Rincian Perombakan Kode (*Code Refactoring*)

### A. Perubahan Ekstraksi Data (`src/preprocessing.py`)
Fungsi geser (*sliding window*) harus diubah agar target ($Y$) tidak lagi berupa angka tunggal, melainkan array (urutan waktu masa depan):

```python
# SEBELUMNYA (Target 1 Langkah):
# y.append(log_power[i + seq_len])

# SEQ2SEQ (Target Multi-Langkah):
FORECAST_HORIZON = 10 # Misalnya memprediksi 10 langkah (20 detik) sekaligus
y.append(log_power[i + seq_len : i + seq_len + FORECAST_HORIZON])
```

### B. Perubahan Arsitektur Model (`src/model.py`)
Arsitektur Keras harus dirombak menggunakan *Functional API* untuk mendukung struktur *Encoder-Decoder-Attention*:

```python
from tensorflow.keras.layers import Input, LSTM, Dense, Attention, Concatenate
from tensorflow.keras.models import Model

def build_seq2seq_attention_model(seq_len=90, n_features=5, forecast_horizon=10):
    # 1. ENCODER
    encoder_inputs = Input(shape=(seq_len, n_features), name="Encoder_Input")
    # Return sequences = True sangat penting agar Attention bisa melihat SEMUA timestep
    encoder_lstm, state_h, state_c = LSTM(128, return_sequences=True, return_state=True)(encoder_inputs)
    
    # 2. DECODER
    # Decoder membutuhkan input awal (bisa diisi nol atau nilai terakhir power)
    decoder_inputs = Input(shape=(forecast_horizon, 1), name="Decoder_Input")
    decoder_lstm = LSTM(128, return_sequences=True)(decoder_inputs, initial_state=[state_h, state_c])
    
    # 3. ATTENTION LAYER
    # Decoder_lstm (Query) menoleh kembali ke encoder_lstm (Value & Key)
    attention_out = Attention(name="Attention_Layer")([decoder_lstm, encoder_lstm])
    
    # Gabungkan hasil tebakan Decoder dengan fokus dari Attention
    decoder_combined_context = Concatenate(axis=-1)([decoder_lstm, attention_out])
    
    # 4. OUTPUT LAYER
    decoder_outputs = Dense(1, name="Power_Output")(decoder_combined_context)
    
    model = Model(inputs=[encoder_inputs, decoder_inputs], outputs=decoder_outputs)
    model.compile(optimizer='adam', loss='mse')
    return model
```

### C. Perubahan Inferensi di Aplikasi (`app.py`)
Simulasi prediksi akan menjadi jauh lebih ringan secara komputasi:

```python
# SEBELUMNYA (Looping manual untuk 10 langkah ke depan):
# for t in range(10):
#     pred = model.predict(buffer_sementara)
#     buffer_sementara = update_buffer(pred)

# DENGAN SEQ2SEQ (Satu tembakan komputasi):
# Decoder input kosong disiapkan, model langsung memuntahkan array 10 nilai
decoder_dummy_input = np.zeros((1, 10, 1))
prediksi_10_langkah = model.predict([sequence_sejarah_90_detik, decoder_dummy_input])
```

---

## 4. Evaluasi Kinerja & Saran Publikasi Ilmiah

Jika Anda mengangkat topik ini untuk Skripsi, berikut adalah rancangan eksperimen yang akan membuat penelitian Anda bernilai tinggi ("A"):

1.  **Skenario Eksperimen:** Latih Model LSTM V1.0 (Autoregresif) dan Model Seq2Seq Attention V2.0 menggunakan data yang sama persis.
2.  **Uji Stabilitas Jangka Panjang:** Minta kedua model memprediksi 60 detik (30 langkah) ke depan tanpa melihat data aktual sama sekali.
3.  **Analisis Visual (Hasil yang Diharapkan):**
    *   Grafik model LSTM V1.0 kemungkinan besar akan menukik atau naik terlalu ekstrim di ujungnya karena *error accumulation*.
    *   Grafik model Seq2Seq Attention akan menempel erat dengan kurva daya reaktor yang sesungguhnya.
4.  **Analisis Heatmap Attention:** Ambil satu momen di mana operator melakukan *SCRAM* atau menarik batang kendali secara kasar. Ekstrak bobot (weights) dari layer Attention dan tampilkan sebagai peta panas (*heatmap*). Bahas secara mendalam bagaimana wilayah yang berwarna "merah/terang" pada heatmap berkorelasi erat dengan kelompok waktu (*time-groups*) pelepasan neutron kasip menurut hukum fisika kinetika reaktor.
