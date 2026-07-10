#!/usr/bin/env python3
"""Check overlap between historical labels and ULF2 historical features."""
import pandas as pd

hist = pd.read_csv('D:/multi/scalogramv3/debug/mag_v2b_swa/ulf1/ulf1_labeled_historical.csv')
ulf2 = pd.read_csv('D:/multi/scalogramv3/debug/mag_v2b_swa/ulf2_historical/ulf2_features_window_historical.csv')

print(f'Historical labeled rows: {len(hist)}')
print(f'ULF2 historical rows: {len(ulf2)}')
print(f'Hist columns: {list(hist.columns)}')
print(f'ULF2 columns: {list(ulf2.columns)}')

# Determine key columns
hist_keys = [c for c in ['station','date','window_idx'] if c in hist.columns]
ulf2_keys = [c for c in ['station','date','window_idx'] if c in ulf2.columns]
print(f'Hist keys: {hist_keys}')
print(f'ULF2 keys: {ulf2_keys}')

merged = hist.merge(ulf2, on=hist_keys, how='inner', suffixes=('_hist','_ulf2'))
print(f'Overlap rows: {len(merged)}')

if len(merged) == 0:
    # Try different join strategies
    for cols in [['station','date'], ['station','date','window_idx']]:
        try:
            m = hist.merge(ulf2, on=cols, how='inner', suffixes=('_hist','_ulf2'))
            print(f'Overlap on {cols}: {len(m)}')
        except:
            pass
    
    print(f'\nHist unique stations: {sorted(hist["station"].unique())}')
    print(f'ULF2 unique stations: {sorted(ulf2["station"].unique())}')
    
    hist['date'] = pd.to_datetime(hist['date'])
    ulf2['date'] = pd.to_datetime(ulf2['date'])
    print(f'\nHist date range: {hist["date"].min()} to {hist["date"].max()}')
    print(f'ULF2 date range: {ulf2["date"].min()} to {ulf2["date"].max()}')
    
    # Check station overlap
    common_st = set(hist['station'].unique()) & set(ulf2['station'].unique())
    print(f'\nCommon stations: {sorted(common_st)}')
else:
    print(f'Merge keys used: {hist_keys}')
    # Show magnitude label stats
    mag_cols = [c for c in merged.columns if 'y_M' in c or 'mag' in c.lower()]
    if mag_cols:
        print(f'Magnitude columns: {mag_cols}')
        print(merged[mag_cols].describe())
