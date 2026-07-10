#!/usr/bin/env python3
"""Diagnose date/station overlap between ULF2 features and historical labels."""
import pandas as pd

HIST = r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
ULF2 = r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf2\ulf2_features_window.csv'

hist = pd.read_csv(HIST, usecols=['station', 'date'])
ulf2 = pd.read_csv(ULF2, usecols=['station', 'date'])

print('=== HISTORICAL LABELED ===')
print(f'Rows: {len(hist)}')
print(f'Stations: {sorted(hist["station"].unique())}')
print(f'Date range: {hist["date"].min()} to {hist["date"].max()}')
print(f'Unique dates: {hist["date"].nunique()}')

print()
print('=== ULF2 FEATURES ===')
print(f'Rows: {len(ulf2)}')
print(f'Stations: {sorted(ulf2["station"].unique())}')
print(f'Date range: {ulf2["date"].min()} to {ulf2["date"].max()}')
print(f'Unique dates: {ulf2["date"].nunique()}')

print()
print('=== OVERLAP ANALYSIS ===')
h_stations = set(hist['station'].unique())
u_stations = set(ulf2['station'].unique())
common_stations = h_stations & u_stations
print(f'Common stations: {sorted(common_stations)}')
print(f'Only in historical: {sorted(h_stations - u_stations)}')
print(f'Only in ULF2: {sorted(u_stations - h_stations)}')

h_dates = set(hist['date'].unique())
u_dates = set(ulf2['date'].unique())
common_dates = h_dates & u_dates
print(f'Common dates: {len(common_dates)} (out of {len(h_dates)} hist, {len(u_dates)} ulf2)')
if common_dates:
    print(f'  Date samples: {sorted(common_dates)[:10]}')
    print(f'  Date range: {min(common_dates)} to {max(common_dates)}')

# Inner join simulation
merged = hist.merge(ulf2, on=['station', 'date'], how='inner')
print(f'\nRows after inner join (station+date): {len(merged)}')
if len(merged) > 0:
    print(f'  Unique stations in join: {sorted(merged["station"].unique())}')
    print(f'  Date range in join: {merged["date"].min()} to {merged["date"].max()}')
else:
    print('  ZERO overlap -- cannot do feature-label join!')
