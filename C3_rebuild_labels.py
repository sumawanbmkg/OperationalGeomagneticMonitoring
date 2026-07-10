#!/usr/bin/env python3
"""
C3 — Rebuild Labels from Catalog for Complete Dataset (2018-2025)
=================================================================
Input:  ulf1_feature_matrix_complete.csv
        catalog_effective_300km.csv

Output: ulf1_complete_labeled.csv (same dir as input)

Labels generated from scratch (NOT copied from old labels):
  y_M50_y7d, y_M55_y7d, y_M60_y7d, y_M65_y7d
  y_M50_y14d, y_M55_y14d, y_M60_y14d, y_M65_y14d

Logic: For each (station, date) row, scan catalog events within
       [date, date+horizon] with magnitude >= threshold and
       min_dist_km <= 300 AND nearest_station matches.
"""
import pandas as pd, numpy as np, os, sys, json
from datetime import datetime, timedelta

BASE = r'D:\multi\scalogramv3'
RECV_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1_recovered')
HIST_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1')
CATALOG_PATH = os.path.join(HIST_DIR, 'catalog_effective_300km.csv')

# Config
THRESHOLDS = [5.0, 5.5, 6.0, 6.5]
HORIZONS = [7, 14]  # days
DIST_CUTOFF = 300  # km

print('=' * 70)
print('  C3: REBUILD LABELS FROM CATALOG (2018-2025)')
print('=' * 70)

# ── 1. Input ──
# Try recovered dir first, then historical
for candidate_dir in [RECV_DIR, HIST_DIR]:
    complete_path = os.path.join(candidate_dir, 'ulf1_feature_matrix_complete.csv')
    if os.path.exists(complete_path):
        FEAT_PATH = complete_path
        OUT_DIR = candidate_dir
        break
else:
    print('\n[FATAL] ulf1_feature_matrix_complete.csv not found')
    print('  Run C2_merge_historical_recovered.py first!')
    sys.exit(1)

print(f'\nInput feature matrix: {FEAT_PATH}')
print(f'Input catalog:        {CATALOG_PATH}')
print(f'Output dir:           {OUT_DIR}')

# ── 2. Load data ──
df = pd.read_csv(FEAT_PATH, low_memory=False)
cat = pd.read_csv(CATALOG_PATH)

print(f'\nFeature matrix: {len(df)} rows, {len(df.columns)} cols')
print(f'  Date range: {df["date"].min()} -> {df["date"].max()}')
print(f'  Stations: {sorted(df["station"].unique())}')

print(f'Catalog: {len(cat)} events')
print(f'  Date range: {cat["datetime"].min()} -> {cat["datetime"].max()}')
print(f'  Mag range: {cat["Magnitude"].min():.1f} - {cat["Magnitude"].max():.1f}')
print(f'  Stations: {sorted(cat["nearest_station"].unique())}')

# ── 3. Convert dates ──
# Feature matrix date is YYYYMMDD int
df['_dt'] = pd.to_datetime(df['date'].astype(str), format='%Y%m%d')

# Catalog datetime
cat['_dt'] = pd.to_datetime(cat['datetime'])
cat['_date_int'] = cat['_dt'].dt.strftime('%Y%m%d').astype(int)

# ── 4. Build labels ──
print('\nBuilding labels...')

label_cols = []
for mag_thresh in THRESHOLDS:
    for horizon in HORIZONS:
        col = f'y_M{mag_thresh*10:.0f}_y{horizon}d'
        label_cols.append(col)
        df[col] = 0

# Progress
N = len(df)
report_interval = max(1, N // 20)

# For each row, check if any catalog event matches
# Optimization: sort catalog by station then date, then scan
cat_sorted = cat.sort_values(['nearest_station', '_dt']).reset_index(drop=True)

# Group catalog by station for faster lookup
cat_by_station = {}
for station in df['station'].unique():
    subset = cat_sorted[cat_sorted['nearest_station'] == station].copy()
    if len(subset) > 0:
        cat_by_station[station] = subset

matched = 0
for i, row in df.iterrows():
    if i % report_interval == 0:
        print(f'  [{i//report_interval}/20] row {i}/{N} ({100*i/N:.0f}%)')

    station = row['station']
    dt = row['_dt']

    if station not in cat_by_station:
        continue

    events = cat_by_station[station]

    # Find events within max horizon
    max_horizon = max(HORIZONS)
    mask = (events['_dt'] >= dt) & (events['_dt'] < dt + timedelta(days=max_horizon))
    candidates = events[mask]

    if len(candidates) == 0:
        continue

    for mag_thresh in THRESHOLDS:
        for horizon in HORIZONS:
            col = f'y_M{mag_thresh*10:.0f}_y{horizon}d'
            h_mask = (candidates['_dt'] >= dt) & (candidates['_dt'] < dt + timedelta(days=horizon)) & (candidates['Magnitude'] >= mag_thresh)
            if h_mask.any():
                df.at[i, col] = 1

    matched += 1

print(f'\n  Rows with matching events: {matched}')

# ── 5. Drop helper columns ──
df = df.drop(columns=['_dt'], errors='ignore')

# ── 6. Summary ──
print('\n' + '-' * 50)
print('  LABEL SUMMARY')
print('-' * 50)
for col in label_cols:
    s = df[col].sum()
    pct = s / len(df) * 100
    print(f'  {col}: {s} ({pct:.2f}%)')

# ── 7. Validate against old labels (overlap period only) ──
if 'y_M50_y7d' in df.columns:
    old_path = os.path.join(HIST_DIR, 'ulf1_labeled_historical.csv')
    if os.path.exists(old_path):
        old_df = pd.read_csv(old_path, low_memory=False)
        merge_cols = ['station', 'date', 'window_idx']
        if all(c in old_df.columns for c in merge_cols):
            # Compare only on overlapping rows
            for col in ['y_M50_y7d', 'y_M50_y14d', 'y_M55_y7d', 'y_M55_y14d']:
                if col in old_df.columns:
                    merged_check = df[merge_cols + [col]].merge(
                        old_df[merge_cols + [col]], on=merge_cols, suffixes=('_new', '_old')
                    )
                    match = (merged_check[f'{col}_new'] == merged_check[f'{col}_old']).mean()
                    print(f'  Label agreement ({col}): {match:.3f}')

# ── 8. Export ──
out_path = os.path.join(OUT_DIR, 'ulf1_complete_labeled.csv')
df.to_csv(out_path, index=False)
print(f'\nExported: {out_path}')
print(f'  Shape: {df.shape}')
print(f'  Labels: {label_cols}')
print('\n  C3 DONE')
