#!/usr/bin/env python3
"""
C2 — Merge Historical + Recovered Feature Matrices
===================================================
Load ulf1_labeled_historical.csv (2018-2023) and ulf1_feature_matrix_recovered.csv (2024-2025).
Align columns, handle schema drift, export unified matrix.

Output: ulf1_feature_matrix_complete.csv
"""
import pandas as pd, numpy as np, os, sys, json

BASE = r'D:\multi\scalogramv3'
HIST_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1')
RECV_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1_recovered')
OUT_DIR = RECV_DIR  # same directory for now
OUT_DIR_BASE = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1')

print('=' * 70)
print('  C2: MERGE HISTORICAL + RECOVERED FEATURE MATRICES')
print('=' * 70)

# ── 1. Load Historical ──
hist_path = os.path.join(HIST_DIR, 'ulf1_labeled_historical.csv')
print(f'\nLoading historical: {hist_path}')
hist = pd.read_csv(hist_path)
print(f'  Shape: {hist.shape}')
print(f'  Date range: {hist["date"].min()} -> {hist["date"].max()}')
print(f'  Stations: {sorted(hist["station"].unique())}')

# ── 2. Load Recovered ──
recv_path = os.path.join(RECV_DIR, 'ulf1_feature_matrix.csv')
if not os.path.exists(recv_path):
    print(f'\n[ERROR] Recovered feature matrix not found at:\n  {recv_path}')
    print('  Run ulf1_recovered_pipeline.py first!')
    sys.exit(1)

print(f'\nLoading recovered: {recv_path}')
recv = pd.read_csv(recv_path)
print(f'  Shape: {recv.shape}')
print(f'  Date range: {recv["date"].min()} -> {recv["date"].max()}')
print(f'  Stations: {sorted(recv["station"].unique())}')

# ── 3. Schema Audit ──
print('\n' + '-' * 50)
print('  SCHEMA AUDIT')
print('-' * 50)

# Common index columns
idx_cols_hist = ['station', 'date', 'window_idx', 't_start', 't_end', 'frac_valid']
idx_extra_hist = ['residual', 'residual_pct', 'energy_total']
idx_extra_recv = ['h_rms', 'd_rms', 'z_rms']

# Feature columns (37)
feat_cols_hist = [c for c in hist.columns if not c.startswith('y_') and c not in idx_cols_hist + idx_extra_hist]
feat_cols_recv = [c for c in recv.columns if c not in idx_cols_hist + idx_extra_recv]

# Label columns
label_cols = [c for c in hist.columns if c.startswith('y_')]

print(f'  Common index: {idx_cols_hist}')
print(f'  Historical extra index: {idx_extra_hist}')
print(f'  Recovered extra index: {idx_extra_recv}')
print(f'  Feature cols (hist): {len(feat_cols_hist)}')
print(f'  Feature cols (recv): {len(feat_cols_recv)}')
print(f'  Label cols: {len(label_cols)}')

# Check feature column match
feat_common = sorted(set(feat_cols_hist) & set(feat_cols_recv))
feat_hist_only = sorted(set(feat_cols_hist) - set(feat_cols_recv))
feat_recv_only = sorted(set(feat_cols_recv) - set(feat_cols_hist))

print(f'\n  Feature overlap: {len(feat_common)}/{len(feat_cols_hist)}')
if feat_hist_only:
    print(f'  HIST-ONLY features: {feat_hist_only}')
if feat_recv_only:
    print(f'  RECV-ONLY features: {feat_recv_only}')

# Check dtypes alignment
dtype_mismatches = []
for col in feat_common:
    if col in hist.columns and col in recv.columns:
        dh = hist[col].dtype
        dr = recv[col].dtype
        if dh != dr:
            dtype_mismatches.append((col, dh, dr))
if dtype_mismatches:
    print(f'\n  DTYPE MISMATCHES ({len(dtype_mismatches)}):')
    for col, dh, dr in dtype_mismatches[:10]:
        print(f'    {col}: hist={dh}, recv={dr}')
else:
    print(f'  Dtype check: ALL MATCH')

# ── 4. Prepare merged DataFrame ──
print('\n' + '-' * 50)
print('  MERGING')
print('-' * 50)

# Build unified index columns: common + extra from both
unified_idx = idx_cols_hist + idx_extra_hist + idx_extra_recv

# Historical: add missing extra cols as NaN
for col in idx_extra_recv:
    if col not in hist.columns:
        hist[col] = np.nan

# Recovered: add missing extra cols as NaN
for col in idx_extra_hist + label_cols:
    if col not in recv.columns:
        recv[col] = np.nan

# Ensure all feature columns exist in both
for col in feat_common:
    if col not in recv.columns:
        recv[col] = np.nan

# Subset to same columns
common_features = feat_common  # only use overlapping features
all_cols = idx_cols_hist + idx_extra_hist + idx_extra_recv + common_features + label_cols
hist_subset = [c for c in all_cols if c in hist.columns]
recv_subset = [c for c in all_cols if c in recv.columns]

hist_aligned = hist[hist_subset].copy()
recv_aligned = recv[recv_subset].copy()

# Concatenate
merged = pd.concat([hist_aligned, recv_aligned], ignore_index=True)
merged = merged.sort_values(['date', 'station', 'window_idx']).reset_index(drop=True)

# Ensure date is int64 (YYYYMMDD)
merged['date'] = merged['date'].astype(int)

# Ensure labels are int
for col in label_cols:
    if col in merged.columns:
        merged[col] = merged[col].fillna(0).astype(int)

print(f'  Merged shape: {merged.shape}')
print(f'  Date range: {merged["date"].min()} -> {merged["date"].max()}')
print(f'  Stations: {sorted(merged["station"].unique())}')
print(f'  NaN fraction: {merged.isna().mean().mean():.4f}')

# Check NaN per column
nan_cols = merged.isna().sum()
nan_cols = nan_cols[nan_cols > 0]
if len(nan_cols) > 0:
    print(f'\n  Columns with NaN:')
    for col, n_nan in nan_cols.items():
        pct = n_nan / len(merged) * 100
        print(f'    {col}: {n_nan} ({pct:.1f}%)')
    # Only acceptable: extra index cols
    ok_nan = [c for c in nan_cols.index if c in idx_extra_hist or c in idx_extra_recv]
    bad_nan = [c for c in nan_cols.index if c not in ok_nan]
    if bad_nan:
        print(f'\n  [WARNING] Unexpected NaN in: {bad_nan}')
    else:
        print(f'  NaN check: OK (only expected extra-index cols)')
else:
    print(f'  NaN check: OK (no NaN)')

# ── 5. Export ──
out_path = os.path.join(RECV_DIR, 'ulf1_feature_matrix_complete.csv')
merged.to_csv(out_path, index=False)
print(f'\n  Exported: {out_path}')

out_path2 = os.path.join(OUT_DIR_BASE, 'ulf1_feature_matrix_complete.csv')
merged.to_csv(out_path2, index=False)
print(f'  Exported: {out_path2}')

# ── 6. Summary ──
print(f'\n{"="*50}')
print(f'  C2 SUMMARY')
print(f'='*50)
print(f'  Historical rows: {len(hist)}')
print(f'  Recovered rows: {len(recv)}')
print(f'  Merged rows:    {len(merged)}')
print(f'  Columns:        {len(merged.columns)}')
print(f'  Features:       {len(common_features)}')
print(f'  Labels:         {len(label_cols)}')
print(f'  Date range:     {merged["date"].min()} -> {merged["date"].max()}')
print(f'\n  C2 DONE')
print(f'='*50)
