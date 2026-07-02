# Blueprint Pengembangan Lanjutan: Arsitektur Seq2Seq (Encoder-Decoder) dengan Attention

Dokumen ini berisi cetak biru (*blueprint*) konseptual dan rincian perubahan teknis jika di masa depan Anda memutuskan untuk meningkatkan model prediksi Reaktor Kartini dari LSTM standar menjadi model **Seq2Seq dengan Attention**.

## 1. Konsep Dasar Seq2Seq
LSTM saat ini menggunakan pola **Many-to-One** (melihat sejarah 90 detik, lalu memuntahkan 1 prediksi di masa depan, kemudian prediksi itu dimasukkan lagi secara berulang/autoregresif). Kelemahannya adalah *error* yang menumpuk.

Seq2Seq menggunakan pola **Many-to-Many**:
*   **Encoder:** Bertugas mencerna sejarah 90 detik dan mengubahnya menjadi vektor padat (*Context Vector* / Memori).
*   **Decoder:** Menerima *Context Vector* dan secara langsung memuntahkan 10 langkah ke depan sekaligus dalam sekali inferensi.
*   **Attention:** Membantu Decoder untuk "memfokuskan perhatian" pada titik-titik krusial di masa lalu (misal: saat batang tiba-tiba dicabut) saat sedang meramal masa depan.

---

## 2. Rincian Perombakan Kode (*Code Refactoring*)

### A. Perubahan Data di `src/preprocessing.py`
Fungsi yang bertugas membuat matriks data geser (*sliding window*) harus diubah:
```python
# SEBELUMNYA (Target 1 Langkah):
# y.append(log_power[i + seq_len])

# SEQ2SEQ (Target Multi-Langkah):
FORECAST_HORIZON = 10
# y akan berisi daftar daya t+1, t+2, ... t+10
y.append(log_power[i + seq_len : i + seq_len + FORECAST_HORIZON])
```
*Output data akan berubah: `y_train` berukuran `(batch_size, 10)`.*

### B. Perubahan Arsitektur di `src/model.py`
Kita harus membuang `Sequential()` dan menggunakan Keras *Functional API*.
```python
from tensorflow.keras.layers import Input, LSTM, Dense, RepeatVector, TimeDistributed, Attention

def build_seq2seq_model(seq_len=90, n_features=5, forecast_horizon=10):
    # 1. ENCODER
    encoder_inputs = Input(shape=(seq_len, n_features))
    # Encoder memuntahkan state terakhir (h dan c) sebagai Context Vector
    encoder_lstm, state_h, state_c = LSTM(128, return_state=True)(encoder_inputs)
    encoder_states = [state_h, state_c]
    
    # 2. MENGHUBUNGKAN (Context Vector digandakan sebanyak langkah prediksi)
    decoder_inputs = RepeatVector(forecast_horizon)(encoder_lstm)
    
    # 3. DECODER
    # Decoder menerima Context Vector dan menghasilkan urutan sequence masa depan
    decoder_lstm = LSTM(128, return_sequences=True)(decoder_inputs, initial_state=encoder_states)
    
    # [OPSIONAL] Mekanisme Attention disisipkan di sini
    
    # 4. OUTPUT LAYER (Disebar ke setiap langkah waktu)
    decoder_outputs = TimeDistributed(Dense(1))(decoder_lstm)
    
    model = tf.keras.Model(encoder_inputs, decoder_outputs)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
```

### C. Perubahan Inferensi di `app.py` & `src/predict.py`
Proses prediksi akan jauh lebih cepat. Fungsi *looping* autoregresif akan dihilangkan seluruhnya:
```python
# SEBELUMNYA (Looping manual):
# for t in range(10):
#     pred_t1 = model.predict(buffer)
#     buffer = append(buffer, pred_t1)

# SEQ2SEQ (Sekali jalan):
# Model langsung mengembalikan array berisi 10 prediksi
prediksi_10_langkah = model.predict(sequence_sejarah_90_detik)
```

---

## 3. Evaluasi Kinerja (Keuntungan vs Kerugian)

**Kelebihan jika diimplementasikan:**
1. **Lebih Stabil untuk Prediksi Jangka Panjang:** *Error* tidak menumpuk layaknya bola salju, karena prediksi langkah ke-10 tidak lagi bergantung pada tebakan langkah ke-9.
2. **Kaya akan Analisis Fisika (Interpretability):** *Attention weights* dapat digambar (*heatmap*) untuk melihat korelasi antara input (pergerakan batang) dan reaksi reaktor di masa depan.
3. **Cepat saat Inferensi:** Tidak perlu *looping* perhitungan `predict()` di antarmuka (dashboard), cukup dipanggil sekali.

**Tantangan Eksekusi:**
1. **Dimensi Matrix Kompleks:** Anda harus berhati-hati saat *inverse_transform* (mengubah kembali skala) karena `y_pred` sekarang matriks 2 Dimensi.
2. **Waktu Training:** Waktu komputasi pelatihan model akan memakan waktu 2x hingga 3x lipat lebih lama. 
3. **Overfitting yang Lebih Agresif:** Karena model menebak banyak titik sekaligus, diperlukan data yang jauh lebih variatif untuk melatihnya.

---
*Catatan ini dapat Anda gunakan sebagai pedoman pengembangan lebih lanjut (Visi/Saran) apabila model V1.0 yang sedang berjalan dirasa belum cukup memuaskan untuk publikasi tugas akhir Anda.*
