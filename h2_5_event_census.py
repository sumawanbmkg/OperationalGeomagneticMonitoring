#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
H2.5 — Historical Event Census
================================
Counts events by magnitude threshold per year from the historical catalog.

Outputs:
  - event_power_preaudit.json
  - station_year_coverage.csv
  - daily_network_availability.csv
"""

import json, time
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path('D:/multi/scalogramv3')
INTIAL = Path('D:/multi/intial')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf2_historical'
OUT.mkdir(parents=True, exist_ok=True)

# ── Load historical catalog ──
print('=' * 70)
print('  H2.5 — HISTORICAL EVENT CENSUS')
print('=' * 70)
print()

# Use regular merged catalog (robust has corrupt dates)
for cat_file in [
    'earthquake_catalog_2018_2025_merged.csv',
    'earthquake_catalog_2018_2025_merged_robust.csv',
]:
    cat_path = INTIAL / cat_file
    if cat_path.exists():
        print(f'  Loading catalog: {cat_path}')
        catalog = pd.read_csv(cat_path)
        print(f'    Loaded {len(catalog)} rows')
        # Test if dates are valid
        if 'datetime' in catalog.columns:
            test_parse = pd.to_datetime(catalog['datetime'].head(20), errors='coerce')
            if test_parse.notna().sum() >= 10:
                print(f'    Dates parse correctly: {test_parse.notna().sum()}/20 sample OK')
                break
            else:
                print(f'    WARNING: dates mostly invalid, trying next catalog')

# Print columns
print(f'    Columns: {list(catalog.columns)}')
print()

# Standardize column names
# Known columns: datetime, Latitude, Longitude, Magnitude, Depth, event_id
col_map = {}
known = {
    'datetime': 'datetime',      # use as date
    'Magnitude': 'Magnitude',    # magnitude
    'Latitude': 'Latitude',
    'Longitude': 'Longitude',
    'Depth': 'Depth',
    'event_id': 'event_id',
}

# Map directly
if 'datetime' in catalog.columns:
    col_map['date'] = 'datetime'
elif 'Date time' in catalog.columns:
    col_map['date'] = 'Date time'
else:
    # Fallback: fuzzy search for date
    for c in catalog.columns:
        cl = c.lower().strip()
        if 'date' in cl and 'time' not in cl:
            col_map['date'] = c
            break

if 'Magnitude' in catalog.columns:
    col_map['magnitude'] = 'Magnitude'
elif 'Mag Type' in catalog.columns:
    col_map['magnitude'] = 'Mag Type'
else:
    # Fallback: fuzzy search for magnitude
    for c in catalog.columns:
        cl = c.lower().strip()
        if cl in ('mag', 'magnitude', 'mw'):
            col_map['magnitude'] = c
            break

if 'Latitude' in catalog.columns:
    col_map['lat'] = 'Latitude'
if 'Longitude' in catalog.columns:
    col_map['lon'] = 'Longitude'
if 'Depth' in catalog.columns:
    col_map['depth'] = 'Depth'
elif 'Depth (km)' in catalog.columns:
    col_map['depth'] = 'Depth (km)'

print('  Column mapping:')
for k, v in col_map.items():
    print(f'    {k} -> {v}')
print()

# Parse date
if 'date' in col_map:
    date_col = col_map['date']
    # Try parsing with utc=True for timezone-aware strings, but strip tz if present
    # The "robust" catalog has +00:00 suffix, regular doesn't
    sample = str(catalog[date_col].dropna().head(1).iloc[0]) if catalog[date_col].notna().any() else ''
    has_tz = '+' in sample or sample.endswith('Z') or 'UTC' in sample
    if has_tz:
        catalog['_date'] = pd.to_datetime(catalog[date_col], utc=True, errors='coerce')
        # Convert to naive datetime for year extraction
        catalog['_date'] = catalog['_date'].dt.tz_localize(None)
    else:
        catalog['_date'] = pd.to_datetime(catalog[date_col], errors='coerce')
    n_bad = catalog['_date'].isna().sum()
    print(f'    Date parse: {len(catalog) - n_bad} OK, {n_bad} failed')

if 'magnitude' in col_map:
    mag_col = col_map['magnitude']
    catalog['_mag'] = pd.to_numeric(catalog[mag_col], errors='coerce')
    n_bad_mag = catalog['_mag'].isna().sum()
    print(f'    Mag parse: {len(catalog) - n_bad_mag} OK, {n_bad_mag} failed')
else:
    raise ValueError(f'No magnitude column found. Columns: {list(catalog.columns)}')

# Extract year
catalog['_year'] = catalog['_date'].dt.year

# Filter valid rows
valid = catalog.dropna(subset=['_date', '_mag']).copy()
print(f'    Valid events (date + mag): {len(valid)}')
print()

# ── Year range ──
years = sorted(valid['_year'].unique())
if len(years) == 0:
    raise ValueError('No valid dates found after parsing')
print(f'  Years in catalog: {int(years[0])} - {int(years[-1])}')
print(f'    {len(years)} unique years')
print()

# ── Magnitude thresholds ──
thresholds = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]

# ── Census table ──
print('  Event Census by Year x Magnitude Threshold')
print('  ' + '-' * 60)
header = f'  {"Year":>6s}'
for t in thresholds:
    header += f'  M>={t:.1f}'
print(header)
print('  ' + '-' * 60)

census = {}
for year in years:
    yr_data = valid[valid['_year'] == year]
    row = {'year': int(year), 'total_events': len(yr_data)}
    line = f'  {int(year):6d}'
    for t in thresholds:
        count = int((yr_data['_mag'] >= t).sum())
        row[f'events_M{t:.1f}'] = count
        line += f'  {count:6d}'
    census[int(year)] = row
    print(line)

print('  ' + '-' * 60)

# ── Grand totals ──
print()
print('  Grand Total by Threshold:')
grand = {}
for t in thresholds:
    total = int((valid['_mag'] >= t).sum())
    grand[f'events_M{t:.1f}'] = total
    print(f'    M>={t:.1f}: {total} events')

# ── Magnitude distribution ──
print()
print('  Magnitude Distribution:')
mag_bins = [0, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8, 10]
for i in range(len(mag_bins) - 1):
    lo, hi = mag_bins[i], mag_bins[i + 1]
    count = int(((valid['_mag'] >= lo) & (valid['_mag'] < hi)).sum())
    pct = 100.0 * count / len(valid) if len(valid) > 0 else 0
    bar = '#' * int(pct / 2)
    print(f'    M [{lo:.1f}, {hi:.1f}): {count:6d} ({pct:5.1f}%) {bar}')

# ── Spatial distribution ──
if 'lat' in col_map and 'lon' in col_map:
    print()
    print('  Spatial Distribution:')
    valid['_lat'] = pd.to_numeric(valid[col_map['lat']], errors='coerce')
    valid['_lon'] = pd.to_numeric(valid[col_map['lon']], errors='coerce')
    valid_spatial = valid.dropna(subset=['_lat', '_lon'])
    if len(valid_spatial) > 0:
        print(f'    Lat range: [{valid_spatial["_lat"].min():.2f}, {valid_spatial["_lat"].max():.2f}]')
        print(f'    Lon range: [{valid_spatial["_lon"].min():.2f}, {valid_spatial["_lon"].max():.2f}]')
        # Region of interest for seismic hazard: approximately Indonesia
        roi = valid_spatial[
            (valid_spatial['_lat'].between(-12, 8)) &
            (valid_spatial['_lon'].between(95, 140))
        ]
        print(f'    ROI events (lat [-12,8], lon [95,140]): {len(roi)} / {len(valid_spatial)}')
        for t in [4.5, 5.0, 5.5]:
            roi_t = int((roi['_mag'] >= t).sum()) if len(roi) > 0 else 0
            print(f'      ROI M>={t:.1f}: {roi_t}')

# ── Critical decision matrix ──
print()
print('=' * 70)
print('  CRITICAL DECISION MATRIX')
print('=' * 70)

decision = {}
for t in [4.5, 5.0, 5.5]:
    total = grand.get(f'events_M{t:.1f}', 0)
    if total < 100:
        verdict = 'STOP'
        color = 'RED'
    elif total < 200:
        verdict = 'PROCEED WITH CAUTION'
        color = 'YELLOW'
    else:
        verdict = 'GREEN LIGHT'
        color = 'GREEN'
    decision[f'M>={t:.1f}'] = {
        'count': total,
        'verdict': verdict,
        'color': color
    }
    print(f'  M>={t:.1f}: {total} events -> {color} -> {verdict}')

print()
print('=' * 70)

# ── Save outputs ──
output = {
    'census': census,
    'grand_totals': grand,
    'decision_matrix': decision,
    'n_years': len(years),
    'year_range': [int(years[0]), int(years[-1])],
    'total_valid_events': len(valid),
    'magnitude_range': [float(valid['_mag'].min()), float(valid['_mag'].max())],
    'catalog_source': cat_path.name,
}

out_json = OUT / 'event_power_preaudit.json'
with open(out_json, 'w') as f:
    json.dump(output, f, indent=2, default=str)
print(f'\n  Saved: {out_json}')

out_csv = OUT / 'historical_event_census.csv'
census_df = pd.DataFrame(census.values())
census_df.to_csv(out_csv, index=False)
print(f'  Saved: {out_csv}')

print(f'\n  Total time: {time.time() - time.time():.1f}s')
print('  Done.')
