# 🧠 BRAINSTORMING: Advanced LSTM Features & Multi-Step Forecasting
## Reaktor Kartini Power Prediction — Enhanced Engineering Strategy

**Status**: Initial Analysis  
**Date**: 2026-05-19  
**Objective**: Plan feature engineering & multi-step forecasting architecture

---

## 📊 CURRENT STATE ANALYSIS

### Pipeline Saat Ini
```
Sampling: 2 detik
Fitur input: [compensation_rod_pct, regulator_rod_pct, power_np1000_kw]
Sequence length: 60 timesteps = 120 detik
Model output: 1-step prediction (t+1, i.e., t+2 detik ke depan)
Architecture: Stacked LSTM(64→32) + LayerNorm + Dropout
Performa: RMSE ~0.518 kW, R² 0.999
```

### Batasan Saat Ini
| Batasan | Implikasi | Impact |
|---------|-----------|--------|
| Sampling 2s | Delta rod sangat kecil | ⚠️ Sulit lihat efek perubahan cepat |
| 1-step output | Prediksi hanya 2s ke depan | ❌ Tidak cukup untuk operator forecast 15 min |
| Range ~[5-100 kW] | Model tidak trained di >100kW | ❌ Extrapolation tidak reliable untuk >100kW |
| Rod range terbatas | Dataset rod dalam rentang sempit | ⚠️ Tidak bisa predict untuk rod position baru |

**Note on Safety Rod**: `safety_rod_pct` tidak dimasukkan sebagai fitur karena nilainya konstan ~99-100% selama operasi (sudah digunakan sebagai filter operasional: `safety_rod_pct >= 99`). Fitur yang konstan tidak memberikan informasi prediktif.

---

## 🎯 USER REQUIREMENTS BREAKDOWN

### 1️⃣ **Forecasting Timeframe**
- **Target**: 15 menit ke depan (max)
- **Rationale**: Rod response tidak instan, ada lag 30-60 detik sampai daya stabil
- **Implication**: Model harus predict **450 steps ke depan** (15 menit × 60 detik ÷ 2 detik per step = 450 steps), bukan 1 step.

### 2️⃣ **Delta Rod Features (Velocity Signal)**
- **Observation**: Sampling 2s terlalu sering → delta terlalu kecil, mengabur signal
- **Goal**: Capture laju perubahan rod yang terukur (not just position)
- **Consideration**: 
  - Δ pada 2s: ~0.01-0.05% per timestep (noise dominated?)
  - Δ pada 5s: ~0.05-0.25% per timestep (more signal?)
  - Δ pada 10s: ~0.1-0.5% per timestep (clearer trend?)

### 3️⃣ **Beyond Operational Range Prediction**
- **Goal**: Predict daya di area distribusi yang tidak terwakili (underrepresented)
- **Challenge**: Dataset mungkin terkonsentrasi di range sempit.
- **Approach**: Physics-informed interpolation untuk mengisi gap distribusi.

### 4️⃣ **Extrapolated Rod Positions**
- **Goal**: Model dapat generalize ke rod positions outside historical dataset
- **Example**: Dataset mungkin hanya punya comp_rod di [40-80%], ingin predict di [0%, 100%]
- **Approach**: Data augmentation + domain-informed synthetic scenarios (Interpolasi)

### 5️⃣ **Fuel Temperature Context**
- **Goal**: Include T_fuel sebagai "known history" untuk capture thermal feedback
- **Type**: Auxiliary/state feature (bukan predictor utama)
- **Benefit**: Multi-step forecast lebih robust (T_fuel evolves slowly)

---

## 🔧 ENGINEERING STRATEGIES

### STRATEGY #1: Sampling Interval Optimization

#### Problem: Current 2s sampling dilema
```
Pro:  ✅ Fine temporal resolution, 120 detik context
Con:  ❌ Rod delta terlalu kecil (noise vs signal ratio rendah)
      ❌ Fitur engineered (delta) tidak informatif
```

#### Options

**Option A: Keep 2s, Add Delta from Coarser Aggregation**
```
# Resample ke 2s, tapi hitung delta dari rolling window (e.g., 5s)
RESAMPLE_FREQ = "2s"
DELTA_WINDOW = 5  # Δrod = rod[t] - rod[t-5/2s] = rod[t-2.5 detik]

Features: [comp_pct, reg_pct, Δcomp_pct(5s window), Δreg_pct(5s window), power_np1000_kw]
Input shape: (60, 5)

Pro:  ✅ Keep fine temporal context (120 detik window)
      ✅ Delta dari coarser window (clearer signal)
      ✅ Can still do 15 min forecast (450 steps @ 2s)
      
Con:  ⚠️ Feature engineering complexity (rolling window delta)
      ⚠️ LSTM units mungkin perlu tuning (32→64)
```

**Option B: Change Sampling to 5s or 10s**
```
RESAMPLE_FREQ = "5s"  # atau "10s"
SEQUENCE_LENGTH = 120 # => 600s = 10 min context (or 1200s = 20 min @ 10s)

Features: [comp_pct, reg_pct, Δcomp_pct, Δreg_pct, power_np1000_kw]
Input shape: (120, 5) @ 5s sampling

Pro:  ✅ Delta signal clearer (∆rod ≈ 0.05-0.25% per step)
      ✅ 15 min forecast => 180 steps (manageable for autoregressive)
      ✅ Simpler engineering (no rolling window delta)
      
Con:  ❌ Lose fine temporal detail (resolution drops)
      ❌ May miss fast transient responses
      ❌ 30 sec lag + latency = 60-90s total delay (operator needs quick response)
      ⚠️ Need validate with ACF/PACF on coarser grid
```

**🏆 RECOMMENDATION**: 
- **Phase 1 (Quick Validation)**: Option A (keep 2s, add 5s-window delta)
- **Phase 2 (If Phase 1 promising)**: Option B (change to 5s sampling)

---

### STRATEGY #2: Multi-Step Forecasting Architecture

#### Current State: 1-Step Model
```
Input: X[t-120:t]  (120 detik history)
Output: y[t+1]    (prediksi power at t+2s)
Training loss: MSE(y_pred[t+1], y_true[t+1])
```

#### Required: Multi-Step Model
```
Input: X[t-120:t]  (120 detik history)
Output: y[t+1:t+450]  (prediksi power untuk next 450 steps = 15 min)
```

#### Options

**Option A: Autoregressive LSTM (Current Implementation)**
- **Pro**: Mendukung conditional forecasting (input rod dari operator).
- **Con**: Akumulasi error di 450 langkah.

**Option B: Sequence-to-Sequence (Seq2Seq) — [TIDAK KOMPATIBEL]**
- **Status**: Tidak direkomendasikan untuk use case utama.
- **Alasan**: Decoder pada arsitektur Seq2Seq standar (RepeatVector + TimeDistributed) tidak menerima input rod position dari operator untuk setiap langkah masa depan.

**Option C: Scheduled Sampling (DIREKOMENDASIKAN)**
- **Approach**: Tetap gunakan autoregressive LSTM, tapi ubah cara training.
- **Mechanism**: Secara bertahap ganti ground truth input dengan prediksi model sendiri selama training.
  - Epoch awal: 80% ground truth, 20% prediksi sendiri.
  - Epoch tengah: 50/50.
  - Epoch akhir: 20% ground truth, 80% prediksi sendiri.
- **Benefit**: Model belajar mengoreksi error-nya sendiri, lebih robust terhadap akumulasi error di 450 langkah. Kompatibel penuh dengan rod scenario.
- **Ref**: Bengio et al., 2015 (Scheduled Sampling for Sequence Prediction).

**Option D: Multi-Step Loss Weighting**
- **Approach**: Hitung loss di beberapa horizon sekaligus selama training (bukan hanya t+1).
- **Mechanism**: Beri bobot lebih tinggi ke horizon dekat: $w_t = exp(-\lambda \times t)$. Horizon jauh tetap dihitung tapi dengan bobot lebih rendah.
- **Benefit**: Tidak mengubah arsitektur model, hanya mengubah training loop.

**🏆 RECOMMENDATION**:
- **Phase 1**: Keep current autoregressive approach + Option D (Multi-step loss weighting).
- **Phase 2**: Implement Option C (Scheduled Sampling) untuk meningkatkan stabilitas 15 menit.

---

### STRATEGY #3: Data Augmentation & Distribution Generalization

#### Problem
```
Dataset range: power ∈ [5, ~100 kW], rod_pos ∈ [40, 80%] approximately
Goal: Generalisasi ke distribusi rod position dan daya yang tidak terwakili dalam dataset.

Masalah utama: 
  - Daya <70 kW mungkin underrepresented.
  - Konfigurasi rod di luar range yang umum digunakan (misalnya comp_rod di luar 60-75%).
```

#### Options

**Option A: Physics-Informed Interpolation (DIREKOMENDASIKAN)**
- **Approach**: Generate data sintetis HANYA di antara konfigurasi yang sudah ada (interpolasi), bukan di luar batasnya (ekstrapolasi).
- **Mechanism**: Gunakan model fisik sederhana (reactivity balance) untuk mengisi gap di antara titik data real.
- **Benefit**: Lebih defensible secara akademik karena tidak melampaui batas data real.

**Option B: Data Augmentation for Underrepresented Regions**
- **Action**: Sebelum augmentasi, wajib EDA distribusi rod position vs daya untuk mengonfirmasi apakah masalah narrow distribution benar-benar ada.

**Option C: Future Work — Extrapolation >100 kW**
- **Status**: Dipindahkan ke saran penelitian lanjutan.
- **Reason**: Prediksi di atas 100 kW memiliki risiko safety yang tinggi dan membutuhkan validasi fisik yang sangat ketat.

**🏆 RECOMMENDATION**:
- **Phase 1**: EDA distribusi untuk identifikasi gap.
- **Phase 2**: Option A (Physics-informed interpolation) untuk mengisi gap distribusi.

---

### STRATEGY #4: Fuel Temperature Integration

#### Integration Options

**Option A: Fuel Temp as Additional Input Feature**
- **Benefit**: Model belajar inersia termal.
- **Note**: Perlu retraining LSTM dengan input (60, 4).

**Option B: Fuel Temp as "Known History" (Recommended)**
- **Setup**: Input X[t-120:t] mengandung rod, power, dan fuel_temp.
- **Inference**: Freeze T_fuel atau gunakan model termal sederhana untuk ekstrapolasi.

**🏆 RECOMMENDATION**: Option B (known history)

---

### STRATEGY #5: Delta Rod Features & Scaling

#### Feature Engineering
```python
df['delta_comp_rod'] = df['compensation_rod_pct'].diff(periods=30) # 1 min @ 2s
df['delta_reg_rod'] = df['regulator_rod_pct'].diff(periods=30)
```

#### Normalization (CRITICAL)
- **Rod positions**: MinMaxScaler [0, 100%]
- **Rod deltas**: **MinMaxScaler dengan batas eksplisit**
  - **Alasan**: Delta rod mayoritas bernilai 0, StandardScaler berisiko scaling collapse karena std yang sangat kecil.
  - **Solusi**: Clip delta ke range [-5, 5], lalu gunakan MinMaxScaler ke (-1, 1) dengan batas tetap [-5, 5].
  - **Catatan**: Hindari RobustScaler (IQR bisa 0) dan QuantileTransformer.
- **Fuel temp & Power**: StandardScaler

---

### STRATEGY #6: Sample Weighting untuk Imbalanced Dataset

#### Problem
Dataset memiliki distribusi tidak seimbang antara **steady-state** (mayoritas, 80-100 kW) dan **transisi/startup** (minoritas, <40 kW). Ini menyebabkan anomali training loss > validation loss.

#### Approach
Gunakan **inverse frequency weighting** untuk memberikan bobot lebih tinggi pada sampel transisi.

**Contoh Rasio Awal (Subject to EDA):**
- Steady-state (80-100 kW): weight = 1.0
- Mid-range (40-80 kW): weight = 2.0
- Transisi (0-40 kW): weight = 3.0

#### Implementation
```python
model.fit(X_train, y_train, sample_weight=weights_array)
```

---

## 📋 PHASE ROADMAP

### **Phase 0: Baseline Optimization** (2-3 hari)
**Goal**: Mendapatkan baseline yang dioptimalkan sebelum menambah fitur baru.
- Retrain model dengan perubahan arsitektur: LSTM units 64→32 dinaikkan ke **128→64**.
- Turunkan Dropout dari 0.2 ke **0.1**.
- Ganti loss function dari Huber ke **MSE**.
- **Output**: Model baseline baru dengan RMSE target **0.15-0.30 kW**.
- *Catatan*: Phase 0 harus selesai dan dievaluasi sebelum ablation test di Phase 1.

### **Phase 1: Sampling, Delta & Weighting Validation** (1-2 minggu)
1. EDA Phase 3: ACF/PACF & Power Distribution Analysis (Q7 & Q8).
2. Quick ablation:
   - Model A: Phase 0 Baseline.
   - Model B: Baseline + Delta Rod (Strategy #5).
   - Model C: Baseline + Delta Rod + Sample Weighting (Strategy #6).
3. Compare RMSE & Multi-step stability.

### **Phase 2: Fuel Temperature Integration** (1 minggu)
- Retrain model dengan (comp, reg, T_fuel, power).
- A/B test vs baseline.

### **Phase 3: Multi-Step Stability** (2-3 minggu)
**Goal**: Meningkatkan stabilitas prediksi 15 menit (450 steps).
- Implement Scheduled Sampling (Strategy #2 - Option C).
- Loss: Multi-step loss weighting (Option D).
- Benchmarking error akumulasi di 450 steps.

### **Phase 4: Distribution Generalization** (1-2 minggu)
- Data augmentation (Physics-informed interpolation).
- Validation pada edge cases rod position.

---

## 🎯 QUICK DECISION MATRIX

| Decision Point | Option A | Option B | Option C | **Recommend** |
|---|---|---|---|---|
| **Sampling** | Keep 2s | Change to 5s | 10s | **Keep 2s + 5s-delta** |
| **Delta Scaling** | StandardScaler | RobustScaler | MinMaxScaler(fixed) | **MinMaxScaler(fixed)** |
| **Multi-step** | Autoregressive | Scheduled Sampling | Multi-Horizon | **Scheduled Sampling** |
| **Fuel Temp** | No | Feature input | Known history | **Known history** |
| **Interpolation** | No | Linear | Physics-Informed | **Physics-Informed** |

---

## ❓ VERIFICATION QUESTIONS & CRITICAL RESEARCH

1. **Power Regions (Q7)**: Berapa persen data di setiap power region (0-40 kW, 40-80 kW, 80-100 kW)? Ini menentukan rasio sample weight.
2. **Rod Distribution (Q8)**: Berapa distribusi aktual rod positions (comp_rod dan reg_rod) di dataset? Apakah memang terkonsentrasi di range sempit?
3. **Data volume**: Total sesi dalam merged_kartini.csv?
4. **Fuel temperature**: Apakah fuel_temp_c tersedia di semua rows?
5. **Safety rod**: Konfirmasi safety rod always ~99-100%.

---

## 💡 KEY INSIGHTS

1. **Scheduled Sampling** → Solusi terbaik untuk error akumulasi tanpa ganti arsitektur.
2. **MinMaxScaler Eksplisit** → Wajib untuk delta rod yang sparse agar tidak terjadi scaling collapse.
3. **Sample Weighting** → Kunci untuk menangani data transisi yang minoritas.
4. **Interpolasi vs Ekstrapolasi** → Fokus pada interpolasi gap distribusi untuk validitas akademik.

---

**End of Strategy Document**
