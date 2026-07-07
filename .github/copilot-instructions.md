# GitHub Copilot Instructions
# Reaktor Kartini — LSTM Power Prediction Model

## Project Overview

This is a machine learning research project for predicting nuclear reactor power
dynamics using LSTM (Long Short-Term Memory) neural networks, based on historical
operational data from Reaktor Kartini (TRIGA Mark II, Yogyakarta, Indonesia).

Institution: Polytechnic Institute of Nuclear Technology
Framework: TensorFlow / Keras (NOT PyTorch)
Language: Python 3.9+

---

## Code Style & Conventions

- Follow PEP 8 strictly
- Use type hints on all functions in `src/`
- Write Google-style docstrings for every function
- Use snake_case for variables and functions
- Use UPPER_SNAKE_CASE for constants
- Use PascalCase for class names

### Required docstring format

```python
def create_sequences(data: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding window sequences for LSTM input.

    Args:
        data: Normalized 1D or 2D numpy array of time series data.
        seq_len: Number of timesteps per input sequence.

    Returns:
        Tuple of (X, y) where X has shape (samples, seq_len, features)
        and y has shape (samples,).
    """
```

---

## Domain Context — Critical for Suggestions

- **Target variable:** Reactor power in kW (thermal power)
- **Reactor type:** TRIGA Mark II, nominal power 100 kW
- **Valid power range:** 0 kW (shutdown) to ~100 kW (full power)
- **Possible input features:** control rod position, neutron flux,
  coolant temperature, elapsed operation time
  (fuel temperature has been removed as a feature)
- **Prediction type:** univariate or multivariate time series regression
- **Sequence length (default):** 90 timesteps

> Always ensure predicted values are physically plausible (0–100 kW range).
> Negative predictions or values above nominal = model or preprocessing issue.

---

## ML Pipeline Architecture

```
data/raw/ → preprocessing.py → data/splits/
                                     ↓
                                 model.py
                                     ↓
                                 train.py → models/*.keras
                                     ↓
                                 evaluate.py → results/
                                     ↓
                                 predict.py
                                     ↓
                                 runtime_env.py
```

- **`app.py`** — Streamlit simulator for interactive power prediction

---

## Key Functions Copilot Should Know

### preprocessing.py

```python
# Standard sequence creation pattern for this project
def create_sequences(data, seq_len=90):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)
```

### model.py

```python
# Standard LSTM architecture pattern for this project
# Architecture: LSTM(128)->LayerNorm->Dropout(0.1)->LSTM(64)->LayerNorm->Dropout(0.1)->Dense(1)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, LayerNormalization

def build_lstm_model(input_shape, lstm_units=[128, 64], dropout_rate=0.1):
    model = Sequential()
    for i, units in enumerate(lstm_units):
        return_seq = (i < len(lstm_units) - 1)
        model.add(LSTM(units, return_sequences=return_seq,
                       input_shape=input_shape if i == 0 else None))
        model.add(LayerNormalization())
        model.add(Dropout(dropout_rate))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model
```

### Reproducibility seed (always include at top of training scripts)

```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
```

---

## Preferred Libraries

| Task                  | Library                    |
|-----------------------|----------------------------|
| Deep Learning         | tensorflow, keras          |
| Data manipulation     | pandas, numpy              |
| Preprocessing/scaling | sklearn.preprocessing      |
| Evaluation metrics    | sklearn.metrics            |
| Visualization         | matplotlib, seaborn        |
| Notebook exploration  | jupyterlab                 |

**Do NOT suggest:** PyTorch, Lightning, fastai, or any non-listed deep learning
frameworks.

---

## Evaluation Metrics to Always Include

When writing evaluation code, always compute all four:

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
r2   = r2_score(y_true, y_pred)
```

---

## Training Callbacks (Standard Pattern)

```python
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint('models/lstm_best.keras', monitor='val_loss', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]
```

---

## File Path Rules

- Always use **relative paths** from project root — never absolute paths
- Raw data is **read-only** — never write to `data/raw/`
- Processed outputs go to `data/processed/` or `data/splits/`
- Saved models go to `models/` with version suffix (e.g., `lstm_v1.keras`)
- Plots and metrics go to `results/`

---

## Inverse Transform Reminder

Always inverse-transform predictions before displaying results:

```python
# After predicting with normalized data
y_pred_inv = scaler.inverse_transform(y_pred.reshape(-1, 1))
y_true_inv = scaler.inverse_transform(y_true.reshape(-1, 1))
# Now values are in original kW units
```

---

## Anti-patterns — Do NOT Suggest

- `import torch` or any PyTorch imports
- Writing directly to `data/raw/`
- Hardcoded absolute file paths
- Skipping inverse transform when displaying predictions
- Missing random seed initialization in training scripts
- Functions without docstrings in `src/` files
