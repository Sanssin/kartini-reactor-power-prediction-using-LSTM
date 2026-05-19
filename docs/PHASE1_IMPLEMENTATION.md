# Phase 1 Implementation: Sampling & Delta Validation

**Status**: In Progress  
**Phase**: 1 of 5  
**Start Date**: 2026-05-19  
**Duration**: 1-2 weeks  
**Objective**: Determine optimal sampling interval and delta window for rod velocity features

---

## 📋 Overview

Phase 1 focuses on **feature engineering validation** through empirical analysis and ablation testing. We will:

1. **Analyze signal quality** at different sampling rates (2s, 5s, 10s) using ACF/PACF
2. **Engineer delta features** (rod velocity signals) with configurable window sizes
3. **Train 3 model variants** to compare impact of sampling and delta features
4. **Make data-driven decision** on optimal configuration for next phases

### Rationale

- **Current problem**: 2s sampling produces very small delta values (~0.01-0.05% per step) that may be noise-dominated
- **Hypothesis**: Either coarser sampling (5s/10s) or rolling-window delta computation improves signal quality
- **Expected outcome**: Identified optimal sampling + delta strategy that improves model accuracy or reduces noise

---

## 🔍 Task 1: EDA & ACF/PACF Analysis

### Notebook Location
`notebooks/phase_1_acf_pacf_analysis.ipynb`

### Methodology

#### 1.1 Data Loading & Exploration
```python
# Load merged data
df = pd.read_csv('data/processed/merged_kartini.csv', parse_dates=['timestamp'])

# Select 3-5 representative sessions:
# - Long session (20+ min)
# - Short session (5-10 min)  
# - Various power levels (low: 20kW, medium: 50kW, high: 80+ kW)

sessions_selected = [
    '20240115_session_01',  # Example: 30 min, medium power
    '20240115_session_02',  # Example: 10 min, high power
    '20240116_session_01',  # Example: 25 min, low power
    # ... etc
]
```

#### 1.2 ACF/PACF Computation @ Multiple Sampling Rates

For each selected session and each sampling rate:

```python
def analyze_sampling_rate(df_session, sampling_rate_seconds):
    """
    Resample session to specified interval and compute ACF/PACF
    """
    # Resample to target interval
    resample_freq = f"{sampling_rate_seconds}s"
    df_resampled = df_session.set_index('timestamp').resample(resample_freq).mean()
    df_resampled = df_resampled.interpolate(method='linear')
    
    # Compute deltas
    df_resampled['delta_comp_rod'] = df_resampled['compensation_rod_pct'].diff()
    df_resampled['delta_reg_rod'] = df_resampled['regulator_rod_pct'].diff()
    
    # ACF/PACF for each feature
    features = ['delta_comp_rod', 'delta_reg_rod', 'power_np1000_kw']
    
    results = {}
    for feat in features:
        acf_vals = sm.tsa.acf(df_resampled[feat].dropna(), nlags=20)
        pacf_vals = sm.tsa.pacf(df_resampled[feat].dropna(), nlags=20)
        results[feat] = {'acf': acf_vals, 'pacf': pacf_vals}
    
    return results
```

#### 1.3 Cross-Correlation Analysis

Identify lag between rod movement and power response:

```python
def cross_correlation_lag(df_session, sampling_rate_seconds):
    """
    Find lag between rod delta and power delta
    """
    resample_freq = f"{sampling_rate_seconds}s"
    df_resampled = df_session.set_index('timestamp').resample(resample_freq).mean()
    df_resampled = df_resampled.interpolate(method='linear')
    
    df_resampled['delta_rod'] = (
        df_resampled['compensation_rod_pct'].diff().abs() + 
        df_resampled['regulator_rod_pct'].diff().abs()
    ) / 2  # Average delta
    
    df_resampled['delta_power'] = df_resampled['power_np1000_kw'].diff()
    
    # Cross-correlation
    ccf = correlate(
        df_resampled['delta_rod'].fillna(0), 
        df_resampled['delta_power'].fillna(0),
        mode='full'
    )
    lags = correlation_lags(
        len(df_resampled['delta_rod']), 
        len(df_resampled['delta_power']),
        mode='full'
    )
    
    # Find peak correlation lag
    peak_idx = np.argmax(np.abs(ccf))
    peak_lag = lags[peak_idx]
    peak_lag_seconds = peak_lag * sampling_rate_seconds
    
    return peak_lag, peak_lag_seconds, ccf, lags
```

### Expected Outputs

1. **ACF/PACF Plots**: Grid of plots showing ACF/PACF @ 2s, 5s, 10s for delta_comp, delta_reg, power
2. **Signal-to-Noise Analysis**: Variance of delta features at each sampling rate
3. **Cross-Correlation Results**: Table of peak lag @ each sampling rate
4. **Interpretation Document**: Findings and implications for model design

### Success Criteria
- [ ] ACF/PACF computed for ≥3 sessions @ 3 sampling rates
- [ ] Clear interpretation of results (which sampling has clearest signal?)
- [ ] Cross-correlation lags documented
- [ ] Recommendation on sampling interval based on ACF/PACF

---

## 🔧 Task 2: Delta Feature Implementation

### File: `src/preprocessing.py`

#### 2.1 New Function: `compute_delta_features()`

```python
def compute_delta_features(
    df: pd.DataFrame,
    delta_window_timesteps: int = 30,  # 30 * 2s = 60s window
    feature_cols: list[str] = None
) -> pd.DataFrame:
    """
    Compute lagged delta (velocity) features for specified columns.
    
    Args:
        df: DataFrame with feature columns indexed by sequential order
        delta_window_timesteps: Number of timesteps back to compute delta
                               (e.g., 30 with 2s sampling = 60 second window)
        feature_cols: List of columns to compute deltas for
                     Default: ["compensation_rod_pct", "regulator_rod_pct"]
    
    Returns:
        DataFrame with original + new delta columns added
        
    Example:
        df = compute_delta_features(df, delta_window_timesteps=30)
        # Adds: delta_compensation_rod_pct, delta_regulator_rod_pct
    """
    if feature_cols is None:
        feature_cols = ["compensation_rod_pct", "regulator_rod_pct"]
    
    df = df.copy()
    
    for col in feature_cols:
        delta_col_name = f"delta_{col}"
        df[delta_col_name] = df[col].diff(periods=delta_window_timesteps)
    
    return df
```

#### 2.2 Updated Constants

Modify constants to make sampling and delta configurable:

```python
# Configuration: Sampling & Delta Strategy
RESAMPLE_FREQ = "2s"              # "2s", "5s", or "10s" (testing)
DELTA_WINDOW_SECONDS = 60          # Window for delta computation (seconds)
DELTA_WINDOW_TIMESTEPS = None      # Auto-calculated from RESAMPLE_FREQ

# Calculate delta window timesteps
if DELTA_WINDOW_TIMESTEPS is None:
    resample_seconds = int(RESAMPLE_FREQ[:-1])
    DELTA_WINDOW_TIMESTEPS = DELTA_WINDOW_SECONDS // resample_seconds

# Feature configuration
INCLUDE_DELTA_FEATURES = True       # False = baseline, True = with deltas
FEATURE_COLS_BASE = [
    "compensation_rod_pct",
    "regulator_rod_pct",
]
FEATURE_COLS_DELTA = [
    f"delta_{col}" for col in FEATURE_COLS_BASE
] if INCLUDE_DELTA_FEATURES else []

FEATURE_COLS = FEATURE_COLS_BASE + FEATURE_COLS_DELTA
TARGET_COL = "power_np1000_kw"
```

#### 2.3 Updated Preprocessing Function

```python
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning: filter, split gap, resample, trim, compute deltas."""
    # ... [existing code] ...
    
    # After resampling and trimming, add delta features
    if INCLUDE_DELTA_FEATURES:
        df = compute_delta_features(
            df, 
            delta_window_timesteps=DELTA_WINDOW_TIMESTEPS,
            feature_cols=FEATURE_COLS_BASE
        )
    
    return df
```

#### 2.4 Updated Scaler Strategy

```python
def save_scalers(scaler_dict: dict[str, MinMaxScaler | StandardScaler], 
                 output_dir: str | Path) -> None:
    """Save per-feature scalers to allow proper scaling during inference."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for feature_name, scaler in scaler_dict.items():
        filepath = output_dir / f"scaler_{feature_name}.pkl"
        joblib.dump(scaler, filepath)
        logger.info(f"Scaler saved: {filepath}")

# Usage in preprocessing:
# scalers = {
#     "compensation_rod_pct": MinMaxScaler(),
#     "regulator_rod_pct": MinMaxScaler(),
#     "delta_compensation_rod_pct": StandardScaler(),  # Delta needs StandardScaler
#     "delta_regulator_rod_pct": StandardScaler(),
#     "power_np1000_kw": StandardScaler(),
# }
```

### Success Criteria
- [ ] `compute_delta_features()` function working correctly
- [ ] Constants updated for configurable sampling & delta
- [ ] NaN handling (first N rows) proper
- [ ] Scalers per feature implemented
- [ ] Code tested with sample data

---

## 🤖 Task 3: Ablation Test — 3 Model Variants

### Model Specifications

| Aspect | Model A (Baseline) | Model B (2s + Delta) | Model C (5s Sampling) |
|--------|-------------------|----------------------|----------------------|
| **Features** | comp_rod, reg_rod, power | comp_rod, reg_rod, Δcomp, Δreg, power | comp_rod, reg_rod, Δcomp, Δreg, power |
| **Sampling** | 2s | 2s | 5s |
| **Delta Window** | N/A | 5s (or 30 timesteps @ 2s) | N/A (natural from 5s diff) |
| **Input Shape** | (60, 3) | (60, 5) | (120, 5) |
| **Seq Length (seconds)** | 120s | 120s | 600s |
| **LSTM Units** | (64, 32) | (96, 48) | (96, 48) |

### Training Process
1. Prepare 3 separate data splits from preprocessing
2. Train each model with same hyperparameters (epochs=50, patience=15)
3. Evaluate on same test set
4. Compare metrics: RMSE, MAE, MAPE, R²

---

## 📊 Task 4: Decision Analysis

### Metrics Comparison

| Metric | Model A | Model B | Model C | Winner |
|--------|---------|---------|---------|--------|
| RMSE (kW) | TBD | TBD | TBD | TBD |
| MAE (kW) | TBD | TBD | TBD | TBD |
| MAPE (%) | TBD | TBD | TBD | TBD |
| R² | TBD | TBD | TBD | TBD |
| Inference Time (ms) | TBD | TBD | TBD | TBD |

### Decision Criteria

Weighted scoring:
- **Accuracy (40%)**: RMSE/MAE/MAPE improvement
- **Signal Clarity (20%)**: ACF/PACF findings
- **Speed (15%)**: Inference time
- **Simplicity (15%)**: Model complexity
- **Robustness (10%)**: Variance across folds

**Recommendation**: [To be determined after Task 3]

---

## ✅ Task 5: Code Finalization

### Updates Required
1. Apply chosen configuration to `src/preprocessing.py`
2. Verify code compatibility with train.py
3. Git commit with decision rationale
4. Tag Phase 1 complete

---

## 📅 Timeline

| Week | Days | Task | Status |
|------|------|------|--------|
| 1 | 1-2 | Task 1: EDA & ACF/PACF | Pending |
| 1 | 2-3 | Task 2: Delta Implementation | Pending |
| 1 | 3-5 | Task 3: Model Training | Pending |
| 2 | 1-2 | Task 4: Decision Analysis | Pending |
| 2 | 2-3 | Task 5: Code Finalization | Pending |

---

## 🔮 Next Phase

**Phase 2: Fuel Temperature Integration** — Add fuel_temp_c feature, retrain, A/B test for improved multi-step stability

---

**Status**: Planning Phase Complete | Ready for Implementation  
**Created**: 2026-05-19

