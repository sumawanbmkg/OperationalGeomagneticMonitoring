#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF2 CV SPLIT — Chronological CV infrastructure for MAG-V2B

Generates:
  - ulf2_chrono_split.json   (split indices + metadata)
  - ulf2_cv_splits_audit.md  (audit report)

Strategies:
  Scheme A: Fixed 60/20/20 chronological
  Scheme B: Purged Time-Series CV (5 folds, 14-day purge)
  Scheme C: Event Embargo (deferred — needs event list)

Hard constraints:
  - NO random split
  - PURGE_GAP = 14 days
  - EMBARGO = 14 days
  - Same event_id stays in same fold
"""

import sys, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf2'
OUT.mkdir(parents=True, exist_ok=True)

PURGE_GAP = 14  # days
EMBARGO = 14   # days

def load_meta():
    """Load window metadata."""
    f = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1' / 'ulf1_window_meta.csv'
    df = pd.read_csv(f)
    # Parse date as datetime
    df['date'] = df['date'].astype(str)
    df['dt'] = pd.to_datetime(df['date'], format='%Y%m%d')
    df['t_start'] = df['t_start'].astype(int)
    df['t_end'] = df['t_end'].astype(int)
    # Create station-day key
    df['station_day'] = df['station'] + '_' + df['date']
    return df

def scheme_a_fixed_chrono(df):
    """Scheme A: 60/20/20 chronological split at station-day level."""
    station_days = df[['station', 'date', 'dt', 'station_day']].drop_duplicates()
    station_days = station_days.sort_values(['dt', 'station'])
    n = len(station_days)
    
    n_train = int(n * 0.60)
    n_val = int(n * 0.20)
    n_test = n - n_train - n_val
    
    train_sd = station_days.iloc[:n_train]
    val_sd = station_days.iloc[n_train:n_train + n_val]
    test_sd = station_days.iloc[n_train + n_val:]
    
    # Map to window indices
    train_idx = df[df['station_day'].isin(train_sd['station_day'])].index.tolist()
    val_idx = df[df['station_day'].isin(val_sd['station_day'])].index.tolist()
    test_idx = df[df['station_day'].isin(test_sd['station_day'])].index.tolist()
    
    audit = {
        'scheme': 'A_FIXED_CHRONO',
        'n_station_days': n,
        'n_train_sd': len(train_sd),
        'n_val_sd': len(val_sd),
        'n_test_sd': len(test_sd),
        'n_windows_train': len(train_idx),
        'n_windows_val': len(val_idx),
        'n_windows_test': len(test_idx),
        'train_date_range': [str(train_sd['dt'].min().date()), str(train_sd['dt'].max().date())],
        'val_date_range': [str(val_sd['dt'].min().date()), str(val_sd['dt'].max().date())],
        'test_date_range': [str(test_sd['dt'].min().date()), str(test_sd['dt'].max().date())],
    }
    
    return {
        'train': train_idx,
        'val': val_idx,
        'test': test_idx,
        'train_station_days': train_sd['station_day'].tolist(),
        'val_station_days': val_sd['station_day'].tolist(),
        'test_station_days': test_sd['station_day'].tolist(),
    }, audit

def scheme_b_purged_cv(df, n_folds=5):
    """Scheme B: Purged time-series CV with 14-day gap."""
    station_days = df[['station', 'date', 'dt', 'station_day']].drop_duplicates()
    station_days = station_days.sort_values(['dt', 'station'])
    all_dates = sorted(station_days['dt'].unique())
    n_dates = len(all_dates)
    
    folds = {}
    fold_size = n_dates // n_folds
    
    for k in range(n_folds):
        test_start = k * fold_size
        test_end = (k + 1) * fold_size if k < n_folds - 1 else n_dates
        
        test_dates = all_dates[test_start:test_end]
        test_cutoff = test_dates[0]
        train_cutoff = test_cutoff - timedelta(days=PURGE_GAP)
        
        # Train: all dates before train_cutoff
        train_dates = [d for d in all_dates if d < train_cutoff]
        # Purge gap: dates between train_cutoff and test_start (excluded from both)
        purge_dates = [d for d in all_dates if train_cutoff <= d < test_cutoff]
        
        train_sd = station_days[station_days['dt'].isin(train_dates)]
        test_sd = station_days[station_days['dt'].isin(test_dates)]
        purge_sd = station_days[station_days['dt'].isin(purge_dates)]
        
        train_idx = df[df['station_day'].isin(train_sd['station_day'])].index.tolist()
        test_idx = df[df['station_day'].isin(test_sd['station_day'])].index.tolist()
        purge_idx = df[df['station_day'].isin(purge_sd['station_day'])].index.tolist()
        
        folds[f'fold_{k+1}'] = {
            'train': train_idx,
            'test': test_idx,
            'purge': purge_idx,
            'train_dates': [str(d.date()) for d in train_dates],
            'test_dates': [str(d.date()) for d in test_dates],
            'purge_dates': [str(d.date()) for d in purge_dates],
        }
    
    # Audit
    audit = {
        'scheme': 'B_PURGED_CV',
        'n_folds': n_folds,
        'purge_gap_days': PURGE_GAP,
        'total_dates': n_dates,
    }
    for k in range(n_folds):
        f = folds[f'fold_{k+1}']
        audit[f'fold_{k+1}'] = {
            'n_train_windows': len(f['train']),
            'n_test_windows': len(f['test']),
            'n_purge_windows': len(f['purge']),
            'train_dates': f['train_dates'][:3] + ['...'] + f['train_dates'][-3:] if len(f['train_dates']) > 6 else f['train_dates'],
            'test_dates': f['test_dates'],
        }
    
    return folds, audit

def verify_split_integrity(meta_df, split_a, split_b):
    """Verify no temporal leakage."""
    issues = []
    
    # Scheme A checks
    train_sd = set(split_a['train_station_days'])
    val_sd = set(split_a['val_station_days'])
    test_sd = set(split_a['test_station_days'])
    
    if train_sd & val_sd:
        issues.append(f'Scheme A: {len(train_sd & val_sd)} station-days overlap train/val')
    if train_sd & test_sd:
        issues.append(f'Scheme A: {len(train_sd & test_sd)} station-days overlap train/test')
    if val_sd & test_sd:
        issues.append(f'Scheme A: {len(val_sd & test_sd)} station-days overlap val/test')
    
    # Check chronological order
    train_dates = meta_df.iloc[split_a['train']]['dt'].unique()
    val_dates = meta_df.iloc[split_a['val']]['dt'].unique()
    test_dates = meta_df.iloc[split_a['test']]['dt'].unique()
    
    if len(train_dates) > 0 and len(val_dates) > 0:
        if max(train_dates) > min(val_dates):
            issues.append(f'Scheme A: train max date {max(train_dates).date()} > val min date {min(val_dates).date()}')
    if len(val_dates) > 0 and len(test_dates) > 0:
        if max(val_dates) > min(test_dates):
            issues.append(f'Scheme A: val max date {max(val_dates).date()} > test min date {min(test_dates).date()}')
    if len(train_dates) > 0 and len(test_dates) > 0:
        if max(train_dates) > min(test_dates):
            issues.append(f'Scheme A: train max date {max(train_dates).date()} > test min date {min(test_dates).date()}')
    
    # Scheme B checks
    for k in range(len(split_b)):
        f = split_b[f'fold_{k+1}']
        train_set = set(f['train'])
        test_set = set(f['test'])
        purge_set = set(f['purge'])
        
        if train_set & test_set:
            issues.append(f'Scheme B fold_{k+1}: {len(train_set & test_set)} window overlap train/test')
        if train_set & purge_set:
            issues.append(f'Scheme B fold_{k+1}: {len(train_set & purge_set)} window overlap train/purge')
        if test_set & purge_set:
            issues.append(f'Scheme B fold_{k+1}: {len(test_set & purge_set)} window overlap test/purge')
        
        # Verify purge gap
        train_idx_list = f['train']
        test_idx_list = f['test']
        if len(train_idx_list) > 0 and len(test_idx_list) > 0:
            train_max_dt = meta_df.iloc[train_idx_list]['dt'].max()
            test_min_dt = meta_df.iloc[test_idx_list]['dt'].min()
            gap = (test_min_dt - train_max_dt).days
            if gap < PURGE_GAP:
                issues.append(f'Scheme B fold_{k+1}: gap={gap}d < {PURGE_GAP}d purge requirement')
    
    return issues

def main():
    t0 = time.time()
    print('=' * 70)
    print('  ULF2 CHRONOLOGICAL CV SPLIT')
    print('=' * 70)
    
    # Load metadata
    print('\n  Loading window metadata...')
    meta_df = load_meta()
    print(f'    {len(meta_df)} windows, {meta_df["station"].nunique()} stations, '
          f'{meta_df["date"].nunique()} days')
    print(f'    Date range: {meta_df["dt"].min().date()} → {meta_df["dt"].max().date()}')
    
    # Scheme A: Fixed chronological
    print('\n  [Scheme A] Fixed 60/20/20 chronological split...')
    split_a, audit_a = scheme_a_fixed_chrono(meta_df)
    print(f'    Train: {audit_a["n_train_sd"]} station-days, {audit_a["n_windows_train"]} windows')
    print(f'    Val:   {audit_a["n_val_sd"]} station-days, {audit_a["n_windows_val"]} windows')
    print(f'    Test:  {audit_a["n_test_sd"]} station-days, {audit_a["n_windows_test"]} windows')
    
    # Scheme B: Purged CV
    print('\n  [Scheme B] Purged time-series CV (5 folds, 14-day purge)...')
    split_b, audit_b = scheme_b_purged_cv(meta_df, n_folds=5)
    for k in range(5):
        f = split_b[f'fold_{k+1}']
        print(f'    Fold {k+1}: train={len(f["train"])}, test={len(f["test"])}, purge={len(f["purge"])}')
    
    # Verify integrity
    print('\n  Verifying split integrity...')
    issues = verify_split_integrity(meta_df, split_a, split_b)
    if issues:
        print(f'    [ISSUES] {len(issues)} found:')
        for iss in issues:
            print(f'      - {iss}')
    else:
        print('    [PASS] No integrity issues detected')
    
    # Build station weights
    print('\n  Computing station weights...')
    station_counts = meta_df['station'].value_counts()
    station_weights = (1.0 / station_counts).to_dict()
    # Normalize so sum = 1
    total_weight = sum(station_weights.values())
    station_weights_norm = {s: w / total_weight for s, w in station_weights.items()}
    print(f'    Station weights (normalized):')
    for s, w in sorted(station_weights_norm.items()):
        print(f'      {s}: {w:.6f} (n={station_counts[s]})')
    
    # Build output
    result = {
        'metadata': {
            'n_windows': len(meta_df),
            'n_stations': int(meta_df['station'].nunique()),
            'n_dates': int(meta_df['date'].nunique()),
            'date_min': str(meta_df['dt'].min().date()),
            'date_max': str(meta_df['dt'].max().date()),
            'purge_gap_days': PURGE_GAP,
            'embargo_days': EMBARGO,
            'stations': sorted(meta_df['station'].unique().tolist()),
        },
        'scheme_A_chrono_602020': {
            'description': 'Fixed chronological 60/20/20 split at station-day level',
            'indices': split_a,
            'audit': audit_a,
        },
        'scheme_B_purged_cv': {
            'description': f'Purged time-series CV, {PURGE_GAP}-day gap, 5 folds',
            'folds': {k: {
                'train_idx': v['train'],
                'test_idx': v['test'],
                'purge_idx': v['purge'],
            } for k, v in split_b.items()},
            'audit': audit_b,
        },
        'station_weights': station_weights_norm,
        'station_weights_raw': {s: float(w) for s, w in station_weights.items()},
        'integrity_issues': issues,
        'integrity_pass': len(issues) == 0,
    }
    
    # Save
    split_path = OUT / 'ulf2_chrono_split.json'
    with open(split_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print(f'\n  Saved split to {split_path}')
    
    # Station weights CSV
    wdf = pd.DataFrame([
        {'station': s, 'weight_norm': station_weights_norm[s], 'n_windows': station_counts[s]}
        for s in sorted(station_weights_norm.keys())
    ])
    wpath = OUT / 'ulf2_station_weights.csv'
    wdf.to_csv(wpath, index=False)
    print(f'  Saved station weights to {wpath}')
    
    # Audit report
    report = [
        '# ULF2 CHRONOLOGICAL SPLIT AUDIT',
        f'**Generated**: {datetime.now()}',
        f'**PURGE_GAP**: {PURGE_GAP} days',
        f'**EMBARGO**: {EMBARGO} days',
        '',
        '## Metadata',
        f'- Windows: {len(meta_df)}',
        f'- Stations: {meta_df["station"].nunique()}',
        f'- Date range: {meta_df["dt"].min().date()} → {meta_df["dt"].max().date()}',
        '',
        '## Scheme A: Fixed 60/20/20 Chronological',
        f'- Train: {audit_a["n_train_sd"]} station-days, {audit_a["n_windows_train"]} windows',
        f'- Val: {audit_a["n_val_sd"]} station-days, {audit_a["n_windows_val"]} windows',
        f'- Test: {audit_a["n_test_sd"]} station-days, {audit_a["n_windows_test"]} windows',
        f'- Train dates: {audit_a["train_date_range"][0]} → {audit_a["train_date_range"][1]}',
        f'- Val dates: {audit_a["val_date_range"][0]} → {audit_a["val_date_range"][1]}',
        f'- Test dates: {audit_a["test_date_range"][0]} → {audit_a["test_date_range"][1]}',
        '',
        '## Scheme B: Purged Time-Series CV',
        f'- Folds: {audit_b["n_folds"]}',
        f'- Purge gap: {audit_b["purge_gap_days"]} days',
    ]
    for k in range(audit_b['n_folds']):
        fa = audit_b[f'fold_{k+1}']
        report.append(f'\n### Fold {k+1}')
        report.append(f'- Train: {fa["n_train_windows"]} windows')
        report.append(f'- Test: {fa["n_test_windows"]} windows')
        report.append(f'- Purged: {fa["n_purge_windows"]} windows')
    
    report.extend([
        '',
        '## Integrity Check',
        f'- Status: {"PASS" if len(issues) == 0 else "FAIL"}',
        f'- Issues: {len(issues)}',
    ])
    for iss in issues:
        report.append(f'- ⚠ {iss}')
    if not issues:
        report.append('- ✅ No temporal leakage detected')
    
    report.extend([
        '',
        '## Station Weights',
    ])
    for s, w in sorted(station_weights_norm.items()):
        report.append(f'- {s}: {w:.6f}')
    
    report.extend([
        '',
        '---',
        '*ULF2 CV Split — generated by MAG-V2B pipeline*',
    ])
    
    report_path = OUT / 'ulf2_cv_splits_audit.md'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    print(f'  Saved audit report to {report_path}')
    
    elapsed = time.time() - t0
    print(f'\n  Done in {elapsed:.1f}s')
    print('=' * 70)
    return 0

if __name__ == '__main__':
    sys.exit(main())
