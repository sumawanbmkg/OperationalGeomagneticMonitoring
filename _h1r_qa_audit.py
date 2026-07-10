#!/usr/bin/env python3
"""Window Metadata QA Audit for ulf1_window_meta.csv."""
import pandas as pd
import numpy as np
import json
from pathlib import Path

OUT = Path('d:/multi/scalogramv3/debug/mag_v2b_swa/ulf1_recovered')
csv_path = OUT / 'ulf1_window_meta.csv'

print('=' * 70)
print('  WINDOW METADATA QA AUDIT')
print('=' * 70)

df = pd.read_csv(csv_path)
print(f'\n  Total rows: {len(df)}')
print(f'  Columns: {list(df.columns)}')
print(f'  Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB')

# ── 1. Distribution of frac_valid ──
print(f'\n── frac_valid Distribution ──')
fv = df['frac_valid']
print(f'  Mean: {fv.mean():.4f}')
print(f'  Median: {fv.median():.4f}')
print(f'  Std: {fv.std():.4f}')
print(f'  Min: {fv.min():.4f}')
print(f'  Max: {fv.max():.4f}')
print(f'  P5: {fv.quantile(0.05):.4f}')
print(f'  P25: {fv.quantile(0.25):.4f}')
print(f'  P75: {fv.quantile(0.75):.4f}')
print(f'  P95: {fv.quantile(0.95):.4f}')

# Histogram buckets
buckets = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
for i in range(len(buckets)-1):
    lo, hi = buckets[i], buckets[i+1]
    cnt = ((fv >= lo) & (fv < hi)).sum()
    pct = 100 * cnt / len(df)
    print(f'  [{lo:.2f}, {hi:.2f}): {cnt:6d} ({pct:5.1f}%)')
# Include 1.0
cnt_10 = (fv == 1.0).sum()
pct_10 = 100 * cnt_10 / len(df)
print(f'  [1.00]:     {cnt_10:6d} ({pct_10:5.1f}%)')

# ── 2. Windows per station ──
print(f'\n── Windows per Station ──')
ws = df['station'].value_counts()
print(f'  Total stations: {len(ws)}')
for st, cnt in ws.items():
    pct = 100 * cnt / len(df)
    print(f'  {st:6s}  {cnt:6d} ({pct:5.1f}%)')

# ── 3. Windows per year ──
print(f'\n── Windows per Year ──')
df['year'] = df['date'].str[:4].astype(int)
df['month'] = df['date'].str[5:7].astype(int)
yp = df.groupby('year').size()
for yr, cnt in yp.items():
    pct = 100 * cnt / len(df)
    print(f'  {yr}  {cnt:6d} ({pct:5.1f}%)')

# ── 4. Windows per month ──
print(f'\n── Windows per Month (all years) ──')
mp = df.groupby(['year', 'month']).size()
for (yr, mo), cnt in mp.items():
    pct = 100 * cnt / len(df)
    print(f'  {yr}-{mo:02d}  {cnt:6d} ({pct:5.1f}%)')

# ── 5. Duplicate check ──
print(f'\n── Duplicate Check ──')
key_cols = ['station', 'date', 'window_idx']
dup = df.duplicated(subset=key_cols, keep=False)
n_dup = dup.sum()
print(f'  Duplicate rows (station+date+window_idx): {n_dup}')
if n_dup > 0:
    dup_rows = df[dup].sort_values(key_cols)
    print(f'  Sample duplicates:')
    for _, row in dup_rows.head(6).iterrows():
        print(f'    {row["station"]} {row["date"]} win={row["window_idx"]}')

# ── 6. Missing dates ──
print(f'\n── Missing Dates Check ──')
df_dates = df[['station', 'date']].drop_duplicates()
all_dates = set()
for _, row in df_dates.iterrows():
    all_dates.add((row['station'], row['date']))
    
# Check per-station date completeness
for st in ws.index:
    st_dates = sorted([d for s, d in all_dates if s == st])
    if len(st_dates) < 2:
        continue
    first = pd.Timestamp(st_dates[0])
    last = pd.Timestamp(st_dates[-1])
    expected = set(pd.date_range(first, last).strftime('%Y-%m-%d'))
    actual = set(st_dates)
    missing = sorted(expected - actual)
    pct_coverage = 100 * len(actual) / len(expected)
    print(f'  {st:6s}: {len(actual):4d} days present, {len(missing):4d} missing ({pct_coverage:.1f}% coverage)')
    if missing and len(missing) <= 20:
        print(f'         Missing: {", ".join(missing[:10])}')
    elif missing:
        print(f'         Missing: {", ".join(missing[:5])} ... (+{len(missing)-5} more)')

# ── 7. Station imbalance ──
print(f'\n── Station Imbalance Metrics ──')
mean_w = ws.mean()
std_w = ws.std()
cv = std_w / mean_w if mean_w > 0 else 0
print(f'  Mean windows/station: {mean_w:.0f}')
print(f'  Std windows/station: {std_w:.0f}')
print(f'  CV: {cv:.3f}')
print(f'  Max: {ws.max()} ({ws.idxmax()})')
print(f'  Min: {ws.min()} ({ws.idxmin()})')
print(f'  Imbalance ratio: {ws.max()/ws.min():.1f}x')

# ── 8. RMS ranges ──
print(f'\n── RMS Value Ranges ──')
for col in ['h_rms', 'd_rms', 'z_rms']:
    v = df[col]
    print(f'  {col:8s}: min={v.min():.2f}  mean={v.mean():.2f}  max={v.max():.2f}  std={v.std():.2f}')

# ── 9. Summary stats ──
print(f'\n── Summary ──')
print(f'  Total windows: {len(df)}')
print(f'  Total stations: {len(ws)}')
print(f'  Date range: {df["date"].min()} to {df["date"].max()}')
print(f'  Total station-days: {df.groupby(["station","date"]).ngroups}')
print(f'  Avg windows/day: {len(df) / df.groupby(["station","date"]).ngroups:.1f}')

print('\n  QA AUDIT DONE')
print('=' * 70)
