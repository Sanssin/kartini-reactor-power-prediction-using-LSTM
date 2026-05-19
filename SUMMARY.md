# 📋 BRAINSTORMING SUMMARY — Reaktor Kartini LSTM Enhancement

## 🎯 CURRENT STATE ANALYSIS

### ✅ What's Working Well
- **Preprocessing**: Solid pipeline (2s sampling, cleaning, trimming).
- **Model**: Stacked LSTM(64→32) with LayerNorm.
- **1-step accuracy**: RMSE ~0.518 kW, R² 0.999 ✨.
- **Data**: fuel_temp_c available in all rows.

### ⚠️ What Needs Improvement
- Delta rod signals too small (2s sampling → noise-dominated).
- 15-min forecast (450 steps) stability needs to be improved.
- Model needs better generalization to underrepresented rod/power distributions.
- Steady-state vs transition data imbalance (training loss > validation loss anomaly).

---

## 🔧 6 ENGINEERING STRATEGIES (SUMMARY)

### 1️⃣ Sampling & Delta Features
**Problem**: Δrod ≈ 0.01-0.05% per 2s timestep (too small).
**Recommendation**: Keep 2s sampling + 5s-window delta.

### 2️⃣ Multi-Step Forecasting (15 minutes)
**Problem**: Error accumulation over 450 steps.
**Recommendation**: **Scheduled Sampling** (Phase 3).
- Progressively replace ground truth with model predictions during training.
- Compatible with conditional forecasting (rod scenarios).

### 3️⃣ Distribution Generalization
**Problem**: Underrepresented rod positions and power regions.
**Recommendation**: **Physics-Informed Interpolation**.
- Generate synthetic data ONLY between existing configurations.
- Move extrapolation >100 kW to future work.

### 4️⃣ Fuel Temperature Integration
**Recommendation**: **Known History** (Auxiliary state).
- At inference: freeze T_fuel or extrapolate with simple thermal model.

### 5️⃣ Delta Rod Scaling
**Problem**: Standard scaling collapse due to sparsity.
**Recommendation**: **MinMaxScaler with fixed bounds [-5, 5]**.

### 6️⃣ Sample Weighting
**Problem**: Imbalanced dataset (steady-state vs transition).
**Recommendation**: **Inverse Frequency Weighting**.
- Higher weights for rare transition/low-power samples.

---

## 📅 PHASED ROADMAP

### Phase 0: Baseline Optimization (2-3 days)
- Arsitektur: LSTM 64→32 dinaikkan ke **128→64**.
- Dropout: 0.2 → **0.1**.
- Loss: Huber → **MSE**.
- Output: Baseline yang dioptimalkan (RMSE 0.15-0.30 kW).

### Phase 1: Sampling, Delta & Weighting (1-2 weeks)
- EDA: Power distribution & Rod distribution analysis.
- Ablation: Baseline vs Delta Rod vs Sample Weighting.
- Output: Optimal scaling & weighting parameters.

### Phase 2: Fuel Temperature (1 week)
- Retrain: LSTM with 6 features (including T_fuel).
- Output: Improved multi-step stability.

### Phase 3: Multi-Step Stability (2-3 weeks)
- Implement: **Scheduled Sampling** & Multi-step loss weighting.
- Benchmarking: 15-minute (450 steps) error analysis.

### Phase 4: Distribution Generalization (1-2 weeks)
- Augmentation: Physics-informed interpolation for gap filling.
- Output: Robustness across full operational range.

---

## 📊 FEATURE SET EVOLUTION

```
BASELINE (Now):
  [comp_rod_pct, reg_rod_pct, power_kw]
  Shape: (60, 3) | Predict: 1-step

PHASE 1 (Delta + Weighting):
  [comp_rod, reg_rod, Δcomp, Δreg, power]
  Shape: (60, 5) | Sample Weighting applied

PHASE 2 (Fuel Temp):
  [comp_rod, reg_rod, Δcomp, Δreg, fuel_temp, power]
  Shape: (60, 6)

PHASE 3 (Multi-Step):
  Same features, Scheduled Sampling training
  Predict: 450 steps (15 minutes)
```

---

## ❓ CRITICAL QUESTIONS

1. **Power Regions (Q7)**: Berapa persen data di setiap power region (0-40, 40-80, 80-100 kW)?
2. **Rod Distribution (Q8)**: Bagaimana distribusi aktual rod positions di dataset?
3. **Safety Rod**: Konfirmasi `safety_rod_pct` selalu ~99-100% (Excluded from features).
4. **Latency**: Apakah 450-step forecast acceptable untuk respons real-time?

---

## 💡 KEY INSIGHTS

1. **Scheduled Sampling** is the key to stable 15-min forecasts.
2. **Fixed-bound MinMaxScaler** prevents scaling collapse for sparse delta rods.
3. **Sample Weighting** resolves the training vs validation loss imbalance.
4. **Interpolation** is academically safer than extrapolation for thesis scope.

---

**Status**: Strategy Updated & Verified  
**Date**: 2026-05-19
