#!/usr/bin/env python3
"""
C4 — Dataset Validation Audit for Complete Dataset (2018-2025)
================================================================
Input:  ulf1_complete_labeled.csv
Output: DATASET_VALIDATION_REPORT.md (same dir)

Checks:
  1. Row count and date range
  2. Station coverage
  3. Duplicate rows
  4. Missing feature rate
  5. Label integrity
  6. Event coverage against catalog
"""
import pandas as pd, numpy as np, os, sys, json

BASE = r'D:\multi\scalogramv3'
RECV_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1_recovered')
HIST_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1')
CATALOG_PATH = os.path.join(HIST_DIR, 'catalog_effective_300km.csv')

GATES = {
    'missing_feature_rate': 0.01,
    'duplicate_rows': 0,
    'min_coverage_pct': 95,
}

print('=' * 70)
print('  C4: DATASET VALIDATION AUDIT')
print('=' * 70)

# ── 1. Load ──
for candidate_dir in [RECV_DIR, HIST_DIR]:
    path = os.path.join(candidate_dir, 'ulf1_complete_labeled.csv')
    if os.path.exists(path):
        DATA_PATH = path
        OUT_DIR = candidate_dir
        break
else:
    print('\n[FATAL] ulf1_complete_labeled.csv not found. Run C3 first!')
    sys.exit(1)

df = pd.read_csv(DATA_PATH, low_memory=False)
cat = pd.read_csv(CATALOG_PATH)
print(f'\nData: {DATA_PATH}')
print(f'Rows: {len(df)}, Cols: {len(df.columns)}')

# ── 2. Feature columns ──
idx_cols = ['station', 'date', 'window_idx', 't_start', 't_end', 'frac_valid']
label_cols = [c for c in df.columns if c.startswith('y_')]
feat_cols = [c for c in df.columns if c not in idx_cols + label_cols and c not in ['residual', 'residual_pct', 'energy_total', 'h_rms', 'd_rms', 'z_rms']]

print(f'Features: {len(feat_cols)}')
print(f'Labels: {len(label_cols)}')

# ── 3. Compute metrics ──
report_lines = []
PASS = True

def gate(name, value, threshold, op='le'):
    global PASS
    if op == 'le':
        ok = value <= threshold
    elif op == 'ge':
        ok = value >= threshold
    else:
        ok = value == threshold
    status = 'PASS' if ok else 'FAIL'
    if not ok:
        PASS = False
    return f'| {name} | {value:.6f} | {threshold} | {status} |'

# --- Missing features ---
missing_rate = df[feat_cols].isna().mean().mean()
missing_per_col = df[feat_cols].isna().mean()

# --- Duplicates ---
dup_count = df.duplicated(subset=['station', 'date', 'window_idx']).sum()

# --- Date range ---
dates = pd.to_datetime(df['date'].astype(str), format='%Y%m%d')

# --- Stations ---
stations = sorted(df['station'].unique())
n_stations = len(stations)

# --- Event coverage ---
cat_dt = pd.to_datetime(cat['datetime'])
cat_dates = set(cat_dt.dt.strftime('%Y%m%d').astype(int).values)
df_dates = set(df['date'].values)
covered_events = sum(1 for d in cat_dates if d in df_dates)
event_coverage = covered_events / len(cat_dates) * 100

# --- Year distribution ---
df['year'] = df['date'].astype(str).str[:4].astype(int)
year_dist = df.groupby('year').size()

# --- Label positive rates ---
label_rates = {c: df[c].mean() for c in label_cols}

# --- Label completeness ---
label_nan = df[label_cols].isna().sum().sum()

# ── 4. Build Report ──
report_lines.append('# Dataset Validation Report\n')
report_lines.append(f'Generated: {pd.Timestamp.now()}\n')
report_lines.append(f'Data path: `{DATA_PATH}`\n')

report_lines.append('## Summary\n')
report_lines.append(f'- **Rows**: {len(df):,}')
report_lines.append(f'- **Columns**: {len(df.columns)}')
report_lines.append(f'- **Features**: {len(feat_cols)}')
report_lines.append(f'- **Labels**: {len(label_cols)}')
report_lines.append(f'- **Date range**: {df["date"].min()} → {df["date"].max()}')
report_lines.append(f'- **Period**: {dates.min().date()} → {dates.max().date()}')
report_lines.append(f'- **Stations**: {n_stations} ({", ".join(stations)})')
report_lines.append(f'- **Catalog events**: {len(cat)}')
report_lines.append('')

report_lines.append('## Year Distribution\n')
report_lines.append('| Year | Rows | % |')
report_lines.append('|------|------|---|')
for year, count in year_dist.items():
    report_lines.append(f'| {year} | {count:,} | {count/len(df)*100:.1f}% |')
report_lines.append('')

report_lines.append('## Gate Checks\n')
report_lines.append('| Check | Value | Threshold | Status |')
report_lines.append('|-------|-------|-----------|--------|')
report_lines.append(gate('Missing feature rate', missing_rate, GATES['missing_feature_rate']))
report_lines.append(gate('Duplicate rows', dup_count, GATES['duplicate_rows']))
report_lines.append(gate('Event coverage (%)', event_coverage, GATES['min_coverage_pct'], 'ge'))
report_lines.append(f'| Label NaN total | {label_nan} | 0 | {"PASS" if label_nan == 0 else "FAIL"} |')
report_lines.append('')

report_lines.append('## Label Positive Rates\n')
report_lines.append('| Label | Positive | Rate |')
report_lines.append('|-------|----------|------|')
for c in sorted(label_cols):
    s = df[c].sum()
    r = df[c].mean()
    report_lines.append(f'| {c} | {int(s):,} | {r:.4f} |')
report_lines.append('')

report_lines.append('## Missing Features (per column)\n')
bad_cols = missing_per_col[missing_per_col > 0].sort_values(ascending=False)
if len(bad_cols) > 0:
    report_lines.append('| Feature | Missing Rate |')
    report_lines.append('|---------|-------------|')
    for col, rate in bad_cols.items():
        report_lines.append(f'| {col} | {rate:.4f} |')
else:
    report_lines.append('No missing features.')
report_lines.append('')

# Overall gate
report_lines.append('## Overall Result\n')
report_lines.append(f'**{"PASS" if PASS else "FAIL"}**\n')
if not PASS:
    report_lines.append('> [!WARNING]\n> Dataset validation FAILED. Fix issues before proceeding to PHASE-C.')
else:
    report_lines.append('> [!TIP]\n> Dataset validated. Safe to proceed to Signal Revalidation.')

# ── 5. Write ──
report_path = os.path.join(OUT_DIR, 'DATASET_VALIDATION_REPORT.md')
with open(report_path, 'w') as f:
    f.write('\n'.join(report_lines))

print(f'\nReport: {report_path}')
print(f'Overall: {"PASS" if PASS else "FAIL"}')
print('\n  C4 DONE')
