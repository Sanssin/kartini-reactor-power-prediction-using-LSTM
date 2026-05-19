import nbformat as nbf
import os

notebook_path = 'notebooks/01_explorasi_data.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# Separator
nb.cells.append(nbf.v4.new_markdown_cell("## ─────────────────────────────────────────\n## BAGIAN B — EDA Pengembangan Model (Tambahan)\n## Analisis untuk kebutuhan pengembangan fitur dan arsitektur\n## ─────────────────────────────────────────"))

# SEL B0
code_b0 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf, ccf
import json
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Config
DATA_PATH = "../data/processed/merged_kartini.csv"
RESULTS_DIR = Path("../results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESAMPLE_FREQ = "2s"
FEATURE_COLS = ["compensation_rod_pct", "regulator_rod_pct"]
TARGET_COL = "power_np1000_kw"
SESSION_COL = "session_id"
TIME_COL = "timestamp"

print("Loading data...")
df_b = pd.read_csv(DATA_PATH, parse_dates=[TIME_COL])
df_b = df_b.sort_values([SESSION_COL, TIME_COL]).reset_index(drop=True)

# Drop zero-power prefix/suffix
df_b = df_b[df_b[TARGET_COL] > 0].reset_index(drop=True)

print("Resampling to 2s...")
def resample_session(group):
    group = group.set_index(TIME_COL)
    cols_to_resample = FEATURE_COLS + ["fuel_temp_c", TARGET_COL]
    resampled = group[cols_to_resample].resample(RESAMPLE_FREQ).mean().interpolate(method='linear')
    resampled[SESSION_COL] = group[SESSION_COL].iloc[0]
    return resampled.reset_index()

resampled_2s = df_b.groupby(SESSION_COL).apply(resample_session).reset_index(drop=True)

print(f"Total sesi: {resampled_2s[SESSION_COL].nunique()}")
print(f"Total baris setelah resampling: {len(resampled_2s)}")
print(f"Konfirmasi fuel_temp_c: {resampled_2s['fuel_temp_c'].notnull().sum()} non-null rows.")
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B0 — Load ulang data terbaru"))
nb.cells.append(nbf.v4.new_code_cell(code_b0))

# SEL B1
code_b1 = """# 1a. Power Region
def assign_region(power):
    if power <= 40: return 'transisi'
    elif power <= 80: return 'mid_range'
    elif power <= 100: return 'steady_state'
    else: return 'above_100'

resampled_2s['power_region'] = resampled_2s[TARGET_COL].apply(assign_region)

# 1b. Stats
total_baris = len(resampled_2s)
region_counts = resampled_2s['power_region'].value_counts().reindex(['transisi', 'mid_range', 'steady_state', 'above_100'])
region_pcts = region_counts / total_baris * 100

print("--- Distribusi Power Region ---")
df_region = pd.DataFrame({'Count': region_counts, 'Pct (%)': region_pcts})
print(df_region)

# Plot
plt.figure(figsize=(10, 5))
plt.hist(resampled_2s[TARGET_COL], bins=50, color='skyblue', edgecolor='black')
plt.axvline(40, color='r', linestyle='--', label='40 kW')
plt.axvline(80, color='g', linestyle='--', label='80 kW')
plt.axvline(100, color='purple', linestyle='--', label='100 kW')
plt.title('Histogram Power dengan Batas Region')
plt.legend()
plt.show()

# Sample weights
raw_weights = 1 / (region_pcts / 100)
min_weight = raw_weights.min()
norm_weights = (raw_weights / min_weight).clip(upper=4.0)

print("\\n--- Rekomendasi Sample Weight ---")
df_weights = pd.DataFrame({'Region': region_pcts.index, 'Count': region_counts.values, 'Pct': region_pcts.values, 'Weight': norm_weights.values})
print(df_weights)

# Save
power_region_results = {
    "counts": region_counts.to_dict(),
    "pcts": region_pcts.to_dict(),
    "recommended_weights": norm_weights.to_dict()
}
with open(RESULTS_DIR / 'eda_power_region.json', 'w') as f:
    json.dump(power_region_results, f, indent=4)
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B1 — Distribusi Power Region"))
nb.cells.append(nbf.v4.new_code_cell(code_b1))

# SEL B2
code_b2 = """# 2. Rod Positions
rod_stats = {}
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

for i, rod in enumerate(FEATURE_COLS):
    data = resampled_2s[rod].dropna()
    stats = data.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    rod_stats[rod] = stats.to_dict()
    
    print(f"--- Stats {rod} ---")
    print(stats)
    
    # Histogram
    axes[0, i].hist(data, bins=50, color='teal', edgecolor='black')
    axes[0, i].set_title(f'Histogram {rod}')
    
    # Scatter
    sc = axes[1, i].scatter(resampled_2s[rod], resampled_2s[TARGET_COL], c=resampled_2s[TARGET_COL], cmap='viridis', s=1, alpha=0.3)
    axes[1, i].set_title(f'{rod} vs Power')
    axes[1, i].set_xlabel(rod)
    axes[1, i].set_ylabel('Power (kW)')

plt.tight_layout()
plt.show()

for rod in FEATURE_COLS:
    p5 = rod_stats[rod]['5%']
    p95 = rod_stats[rod]['95%']
    print(f"Range efektif {rod} (P5-P95): {p5:.2f}% hingga {p95:.2f}%")

with open(RESULTS_DIR / 'eda_rod_distribution.json', 'w') as f:
    # Convert dict keys to strings for JSON serializability if needed
    json.dump(rod_stats, f, indent=4)
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B2 — Distribusi Rod Positions"))
nb.cells.append(nbf.v4.new_code_cell(code_b2))

# SEL B3
code_b3 = """# 3. Delta Rod
delta_stats = {}
windows = {'delta_1step': 1, 'delta_2step': 2, 'delta_5step': 5}
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

rod_to_plot = 'compensation_rod_pct'

for i, (name, period) in enumerate(windows.items()):
    for rod in FEATURE_COLS:
        col_name = f"{name}_{rod}"
        resampled_2s[col_name] = resampled_2s.groupby(SESSION_COL)[rod].diff(periods=period)
        data = resampled_2s[col_name].dropna()
        
        zero_pct = (data == 0).mean() * 100
        stats = data.describe(percentiles=[0.01, 0.05, 0.95, 0.99])
        
        delta_stats[col_name] = {
            "zero_pct": zero_pct,
            "mean": stats['mean'],
            "std": stats['std'],
            "p1": stats['1%'],
            "p5": stats['5%'],
            "p95": stats['95%'],
            "p99": stats['99%']
        }
        
        print(f"--- {col_name} ---")
        print(f"Zero%: {zero_pct:.2f}% | Mean: {stats['mean']:.4f} | Std: {stats['std']:.4f}")
        print(f"P1: {stats['1%']:.4f} | P5: {stats['5%']:.4f} | P95: {stats['95%']:.4f} | P99: {stats['99%']:.4f}\\n")

    # Plot histogram for comp_rod
    axes[i].hist(resampled_2s[f"{name}_{rod_to_plot}"].dropna(), bins=100, range=(-2, 2), color='brown', alpha=0.7)
    axes[i].set_title(f"{rod_to_plot} {name}")
    axes[i].set_xlabel('Delta (%)')

plt.tight_layout()
plt.show()

p99_max = max(abs(delta_stats['delta_1step_compensation_rod_pct']['p1']), abs(delta_stats['delta_1step_compensation_rod_pct']['p99']))
print(f"Batas clip aman untuk MinMaxScaler delta: [-{p99_max:.2f}, {p99_max:.2f}] berdasarkan percentile 99.")

with open(RESULTS_DIR / 'eda_delta_rod.json', 'w') as f:
    json.dump(delta_stats, f, indent=4)
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B3 — Distribusi Delta Rod"))
nb.cells.append(nbf.v4.new_code_cell(code_b3))

# SEL B4
code_b4 = """# 4. ACF/PACF
session_lengths = resampled_2s.groupby(SESSION_COL).size()
top_sessions = session_lengths.sort_values(ascending=False).head(3).index.tolist()
print(f"Sesi representatif: {top_sessions}")

target_session = top_sessions[0]
sess_data = df_b[df_b[SESSION_COL] == target_session].set_index(TIME_COL)

sampling_rates = {"2s": "2s", "5s": "5s", "10s": "10s"}
fig, axes = plt.subplots(3, 2, figsize=(15, 15))
acf_summary = []

for i, (name, freq) in enumerate(sampling_rates.items()):
    resampled = sess_data[TARGET_COL].resample(freq).mean().interpolate(method='linear')
    
    # ACF
    acf_vals, confint = acf(resampled, nlags=150, alpha=0.05)
    plot_acf(resampled, lags=150, ax=axes[i, 0], title=f"ACF {name}")
    
    # Find cutoff
    bounds = confint - acf_vals[:, None]
    sig = np.abs(acf_vals) > bounds[:, 1]
    first_nonsig = np.where(~sig)[0]
    lag_cutoff = first_nonsig[0] if len(first_nonsig) > 0 else 150
    
    multiplier = int(name.replace('s', ''))
    context_dur = lag_cutoff * multiplier
    acf_summary.append({
        "Sampling": name,
        "Lag cutoff": int(lag_cutoff),
        "Durasi konteks": int(context_dur),
        "SEQUENCE_LENGTH": int(lag_cutoff)
    })
    
    # PACF
    plot_pacf(resampled, lags=min(70, len(resampled)//2 - 1), ax=axes[i, 1], title=f"PACF {name}")

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'acf_pacf_comparison.png')
plt.show()

df_acf = pd.DataFrame(acf_summary)
print(df_acf)
with open(RESULTS_DIR / 'eda_acf_summary.json', 'w') as f:
    json.dump(acf_summary, f, indent=4)
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B4 — ACF/PACF Komparasi Sampling Rate"))
nb.cells.append(nbf.v4.new_code_cell(code_b4))

# SEL B5
code_b5 = """# 5. CCF
sess_data_2s = resampled_2s[resampled_2s[SESSION_COL] == target_session]
n = len(sess_data_2s)
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

ccf_results = {}

for i, rod in enumerate(FEATURE_COLS):
    # Statsmodels CCF
    ccf_vals = ccf(sess_data_2s[rod], sess_data_2s[TARGET_COL], adjusted=False)[:151]
    lags = np.arange(len(ccf_vals))
    time_s = lags * 2
    
    axes[i].stem(time_s, ccf_vals)
    axes[i].axhline(1.96/np.sqrt(n), color='r', linestyle='--')
    axes[i].axhline(-1.96/np.sqrt(n), color='r', linestyle='--')
    
    max_lag_idx = np.argmax(np.abs(ccf_vals))
    max_lag_s = time_s[max_lag_idx]
    
    axes[i].set_title(f"CCF {rod} vs Power")
    axes[i].set_xlabel("Delay (detik)")
    axes[i].set_ylabel("Korelasi")
    axes[i].annotate(f"Max at {max_lag_s}s", (max_lag_s, ccf_vals[max_lag_idx]))
    
    print(f"{rod} berpengaruh ke daya setelah ~{max_lag_s} detik")
    ccf_results[rod] = {"max_lag_s": int(max_lag_s), "max_corr": float(ccf_vals[max_lag_idx])}

plt.tight_layout()
plt.show()

with open(RESULTS_DIR / 'eda_ccf_results.json', 'w') as f:
    json.dump(ccf_results, f, indent=4)
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B5 — Cross-Correlation Rod vs Power"))
nb.cells.append(nbf.v4.new_code_cell(code_b5))

# SEL B6
code_b6 = """# 6. fuel_temp_c
data = resampled_2s['fuel_temp_c'].dropna()
stats = data.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
missing_pct = resampled_2s['fuel_temp_c'].isna().mean() * 100

print("--- Stats fuel_temp_c ---")
print(stats)
print(f"Missing: {missing_pct:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].hist(data, bins=50, color='orange', edgecolor='black')
axes[0].set_title('Histogram fuel_temp_c')

axes[1].scatter(resampled_2s['fuel_temp_c'], resampled_2s[TARGET_COL], alpha=0.1, s=1)
axes[1].set_title('fuel_temp_c vs Power')
axes[1].set_xlabel('Temp (C)')
axes[1].set_ylabel('Power (kW)')

corr = resampled_2s[['fuel_temp_c', TARGET_COL]].corr().iloc[0, 1]
print(f"Korelasi Pearson fuel_temp_c vs Power: {corr:.4f}")

plt.tight_layout()
plt.show()

fuel_stats = stats.to_dict()
fuel_stats['missing_pct'] = missing_pct
fuel_stats['pearson_corr'] = corr

with open(RESULTS_DIR / 'eda_fuel_temp.json', 'w') as f:
    json.dump(fuel_stats, f, indent=4)
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B6 — Analisis fuel_temp_c"))
nb.cells.append(nbf.v4.new_code_cell(code_b6))

# SEL B7
code_b7 = """# Ringkasan (Placeholder code to generate final summary)
summary = f\"\"\"
## Ringkasan Temuan EDA Bagian B
### Power Region
- Distribusi: Transisi ({region_pcts['transisi']:.1f}%), Mid ({region_pcts['mid_range']:.1f}%), Steady ({region_pcts['steady_state']:.1f}%), Above ({region_pcts['above_100']:.1f}%)
- Rekomendasi sample weight: Transisi ({norm_weights['transisi']:.2f}), Mid ({norm_weights['mid_range']:.2f}), Steady ({norm_weights['steady_state']:.2f}), Above ({norm_weights['above_100']:.2f})
### Rod Distribution
- Range efektif comp_rod (P5-P95): {rod_stats['compensation_rod_pct']['5%']:.2f}% hingga {rod_stats['compensation_rod_pct']['95%']:.2f}%
- Range efektif reg_rod (P5-P95): {rod_stats['regulator_rod_pct']['5%']:.2f}% hingga {rod_stats['regulator_rod_pct']['95%']:.2f}%
- Kesimpulan narrow distribution: Sebagian besar terkonsentrasi di range tertentu, namun variasi cukup untuk training.
### Delta Rod
- Persen timestep delta == 0: {delta_stats['delta_1step_compensation_rod_pct']['zero_pct']:.1f}% (comp), {delta_stats['delta_1step_regulator_rod_pct']['zero_pct']:.1f}% (reg)
- Window yang direkomendasikan: 2s (delta_1step) untuk sensitivitas tinggi.
- Batas clip MinMaxScaler: [-{p99_max:.2f}, {p99_max:.2f}]
### Sequence Length
- Rekomendasi SEQUENCE_LENGTH dari ACF: {acf_summary[0]['SEQUENCE_LENGTH']} (untuk 2s)
- Lag respons rod ke power (CCF): comp ~{ccf_results['compensation_rod_pct']['max_lag_s']} detik, reg ~{ccf_results['regulator_rod_pct']['max_lag_s']} detik
### Fuel Temperature
- Coverage: {100 - missing_pct:.1f}% non-null
- Range: {stats['min']:.2f} - {stats['max']:.2f} C
- Korelasi dengan power: {corr:.4f}
\"\"\"
print(summary)
"""
nb.cells.append(nbf.v4.new_markdown_cell("### SEL B7 — Ringkasan Rekomendasi"))
nb.cells.append(nbf.v4.new_code_cell(code_b7))

with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook updated successfully.")
