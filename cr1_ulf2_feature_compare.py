"""Statistical comparison: historical vs current ULF2 features."""
import pandas as pd
import numpy as np
import json

H_PATH = r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf2_historical\ulf2_features_window_historical.csv'
C_PATH = r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf2\ulf2_features_window.csv'

KEY_COLS = [
    'H_rms','Z_rms','D_rms',
    'H_energy','Z_energy','D_energy',
    'H_total_power','Z_total_power','D_total_power',
    'H_dominant','Z_dominant','D_dominant',
    'sp_centroid','sp_peak_freq','sp_edge_freq',
    'sp_ratio_Pc2','sp_ratio_Pc3','sp_ratio_Pc4','sp_ratio_Pc5',
    'sp_flatness','sp_entropy_H','sp_entropy_Z','sp_entropy_D',
    'network_R','network_spread','station_synchronization',
    'net_consensus_mean','net_consensus_max','net_dispersion',
    'net_coverage','net_agreement_count',
    'mean_coherence_band','phase_locking_value','pairwise_agreement',
    'pol_ellipticity','pol_planarity','pol_dop','pol_coherence',
    'pol_h_ratio','pol_phase_diff',
    'dyn_sampen','dyn_perm_entropy','dyn_spectral_entropy',
    'burst_count','burst_density','burst_duration','burst_mean_amp','burst_max_amp',
    'consensus_growth_rate','spread_collapse_rate',
]

def load_sample(path, n=20000, seed=42):
    # Reservoir sample via row count
    # Get total rows first
    total = sum(1 for _ in open(path)) - 1
    print(f'{path}: {total} rows')
    rng = np.random.default_rng(seed)
    skip_idx = set(rng.choice(total + 1, size=total - n, replace=False))
    skip_idx.discard(0)  # keep header row
    df = pd.read_csv(path, skiprows=lambda i: i in skip_idx)
    return df, total

print('=== LOADING HISTORICAL SAMPLE ===')
h_df, h_total = load_sample(H_PATH, n=20000)
print('=== LOADING CURRENT SAMPLE ===')
c_df, c_total = load_sample(C_PATH, n=20000)

# Also get date ranges
def get_date_range(path):
    dates = pd.read_csv(path, usecols=['date'], dtype={'date':str})
    return dates['date'].min(), dates['date'].max(), len(dates)

print()
print('=== DATE RANGES ===')
h_min, h_max, h_n = get_date_range(H_PATH)
print(f'Historical: {h_min} -> {h_max}  (n={h_n})')
c_min, c_max, c_n = get_date_range(C_PATH)
print(f'Current:    {c_min} -> {c_max}  (n={c_n})')

# Stations
print()
print('=== STATIONS ===')
print('Historical:', sorted(h_df['station'].unique()))
print('Current:   ', sorted(c_df['station'].unique()))

# Per-station counts in sample
print()
print('=== STATION COUNTS (sample) ===')
print('Historical:')
print(h_df['station'].value_counts().to_dict())
print('Current:')
print(c_df['station'].value_counts().to_dict())

# Descriptive stats
print()
print('=== DESCRIPTIVE STATS (sampled) ===')
results = {}
for col in KEY_COLS:
    if col not in h_df.columns or col not in c_df.columns:
        continue
    h_vals = h_df[col].dropna()
    c_vals = c_df[col].dropna()
    results[col] = {
        'hist_n': int(len(h_vals)),
        'curr_n': int(len(c_vals)),
        'hist_mean': float(h_vals.mean()),
        'curr_mean': float(c_vals.mean()),
        'hist_std':  float(h_vals.std()),
        'curr_std':  float(c_vals.std()),
        'hist_med':  float(h_vals.median()),
        'curr_med':  float(c_vals.median()),
        'hist_p95':  float(h_vals.quantile(0.95)),
        'curr_p95':  float(c_vals.quantile(0.95)),
        'hist_p99':  float(h_vals.quantile(0.99)),
        'curr_p99':  float(c_vals.quantile(0.99)),
        'mean_ratio': float(c_vals.mean() / h_vals.mean()) if h_vals.mean() != 0 else None,
    }

# Print as a table
print(f'{"COL":<28} {"H_MEAN":>12} {"C_MEAN":>12} {"RATIO":>8} {"H_P95":>12} {"C_P95":>12}')
print('-'*90)
for col, s in results.items():
    rm = f'{s["mean_ratio"]:.2f}' if s["mean_ratio"] is not None else 'n/a'
    print(f'{col:<28} {s["hist_mean"]:>12.4g} {s["curr_mean"]:>12.4g} {rm:>8} {s["hist_p95"]:>12.4g} {s["curr_p95"]:>12.4g}')

# Save full
with open(r'D:\multi\scalogramv3\cr1_ulf2_feature_compare.json','w') as f:
    json.dump({
        'historical': {'rows': int(h_total), 'min_date': h_min, 'max_date': h_max},
        'current':    {'rows': int(c_total), 'min_date': c_min, 'max_date': c_max},
        'stations_historical': sorted(h_df['station'].unique().tolist()),
        'stations_current':    sorted(c_df['station'].unique().tolist()),
        'feature_stats':       results,
    }, f, indent=2)
print()
print('Saved: D:\\multi\\scalogramv3\\cr1_ulf2_feature_compare.json')
