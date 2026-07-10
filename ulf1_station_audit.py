#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 STATION AUDIT
==================
Per-station quality audit for ULF features.
Tests:
  1. Feature completeness per station (windows, features, NaN rate)
  2. Intra-station temporal autocorrelation (adjacent windows)
  3. Inter-feature correlation within station (multicollinearity check)
  4. Station-level summary statistics

Outputs:
  - ulf1_station_audit.csv (per-station metrics)
  - ulf1_station_audit.json (full audit report)
  - ulf1_intra_station_autocorrelation.csv (temporal autocorrelation per feature per station)

Hard constraint: NO magnitude labels in any output.
"""

import sys, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats



warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'


def load_features():
    """Load feature matrix and metadata."""
    csv_path = OUT / 'ulf1_feature_matrix.csv'
    meta_path = OUT / 'ulf1_feature_metadata.json'

    if not csv_path.exists():
        print(f'  [ERROR] {csv_path} missing')
        return None, None

    df = pd.read_csv(csv_path)
    with open(meta_path) as f:
        feat_meta = json.load(f)

    return df, feat_meta


def compute_feature_completeness(df, station):
    """Compute feature completeness metrics for a station."""
    sdf = df[df['station'] == station]
    feature_cols = [c for c in sdf.columns if c not in
                    ['station', 'date', 'window_idx', 't_start', 't_end',
                     'frac_valid', 'residual', 'residual_pct', 'energy_total']]

    total_cells = len(sdf) * len(feature_cols)
    nan_cells = sdf[feature_cols].isna().sum().sum()
    inf_cells = np.isinf(sdf[feature_cols].select_dtypes(include=[np.number])).sum().sum()

    return {
        'n_windows': len(sdf),
        'n_features': len(feature_cols),
        'total_cells': int(total_cells),
        'nan_cells': int(nan_cells),
        'inf_cells': int(inf_cells),
        'nan_fraction': float(nan_cells / total_cells) if total_cells > 0 else 0.0,
        'inf_fraction': float(inf_cells / total_cells) if total_cells > 0 else 0.0,
        'completeness': float(1.0 - (nan_cells + inf_cells) / total_cells) if total_cells > 0 else 0.0,
    }


def compute_temporal_autocorrelation(df, station, max_lag=5):
    """
    Compute temporal autocorrelation of features within a station.
    Windows are ordered by time within each day, then across days.
    """
    sdf = df[df['station'] == station].copy()
    feature_cols = [c for c in sdf.columns if c not in
                    ['station', 'date', 'window_idx', 't_start', 't_end',
                     'frac_valid', 'residual', 'residual_pct', 'energy_total']]

    # Sort by date then window_idx
    sdf = sdf.sort_values(['date', 'window_idx']).reset_index(drop=True)

    autocorr_results = {}
    for col in feature_cols:
        vals = sdf[col].values
        valid = ~np.isnan(vals) & ~np.isinf(vals)
        if valid.sum() < max_lag + 10:
            autocorr_results[col] = {f'lag_{k}': np.nan for k in range(1, max_lag + 1)}
            continue

        vals_clean = vals[valid]
        autocorr = {}
        for k in range(1, max_lag + 1):
            if len(vals_clean) > k:
                c = np.corrcoef(vals_clean[:-k], vals_clean[k:])[0, 1]
                autocorr[f'lag_{k}'] = float(c) if not np.isnan(c) else 0.0
            else:
                autocorr[f'lag_{k}'] = np.nan

        autocorr_results[col] = autocorr

    return autocorr_results


def compute_feature_correlation(df, station):
    """
    Compute inter-feature correlation within station.
    Returns mean absolute correlation and max correlation pair.
    """
    sdf = df[df['station'] == station]
    feature_cols = [c for c in sdf.columns if c not in
                    ['station', 'date', 'window_idx', 't_start', 't_end',
                     'frac_valid', 'residual', 'residual_pct', 'energy_total']]

    # Only numeric columns
    numeric_cols = sdf[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        return {'mean_abs_corr': 0.0, 'max_corr_pair': None, 'max_corr_val': 0.0}

    corr_matrix = sdf[numeric_cols].corr()

    # Extract upper triangle (excluding diagonal)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    upper_vals = corr_matrix.values[mask]

    # Remove NaN from upper_vals
    upper_vals_clean = upper_vals[~np.isnan(upper_vals)]

    if len(upper_vals_clean) == 0:
        return {'mean_abs_corr': 0.0, 'max_corr_pair': None, 'max_corr_val': 0.0}

    mean_abs = float(np.mean(np.abs(upper_vals_clean)))
    max_idx = np.argmax(np.abs(upper_vals_clean))
    max_val = float(upper_vals_clean[max_idx])

    # Find the pair
    row_idx, col_idx = np.where(mask)
    max_pair = (numeric_cols[row_idx[max_idx]], numeric_cols[col_idx[max_idx]])

    return {
        'mean_abs_corr': mean_abs,
        'max_corr_pair': list(max_pair),
        'max_corr_val': max_val,
        'n_features': len(numeric_cols),
    }


def compute_temporal_stability(df, station):
    """
    Compute temporal stability: correlation of features between consecutive days.
    """
    sdf = df[df['station'] == station].copy()
    feature_cols = [c for c in sdf.columns if c not in
                    ['station', 'date', 'window_idx', 't_start', 't_end',
                     'frac_valid', 'residual', 'residual_pct', 'energy_total']]

    # Get unique dates
    dates = sorted(sdf['date'].unique())
    if len(dates) < 2:
        return {'mean_daily_stability': 0.0, 'n_date_pairs': 0}

    # For each consecutive pair of dates, compute mean feature vector correlation
    stability_corrs = []
    for i in range(len(dates) - 1):
        day1 = sdf[sdf['date'] == dates[i]][feature_cols].mean()
        day2 = sdf[sdf['date'] == dates[i + 1]][feature_cols].mean()

        # Only use valid features
        valid = ~(day1.isna() | day2.isna() | np.isinf(day1) | np.isinf(day2))
        if valid.sum() < 5:
            continue

        c = np.corrcoef(day1[valid].values, day2[valid].values)[0, 1]
        if not np.isnan(c):
            stability_corrs.append(c)

    return {
        'mean_daily_stability': float(np.mean(stability_corrs)) if stability_corrs else 0.0,
        'std_daily_stability': float(np.std(stability_corrs)) if stability_corrs else 0.0,
        'n_date_pairs': len(stability_corrs),
    }


def main():
    print('=' * 70)
    print('  ULF1 STATION AUDIT')
    print('=' * 70)

    df, feat_meta = load_features()
    if df is None:
        return

    stations = sorted(df['station'].unique())
    print(f'  Stations: {stations}')
    print(f'  Total windows: {len(df)}')
    print(f'  Features: {feat_meta["n_features"]}')

    t0 = time.time()

    station_audits = {}
    autocorr_dfs = []

    for station in stations:
        print(f'\n  -- Station: {station} --')

        # Completeness
        comp = compute_feature_completeness(df, station)
        print(f'    Windows: {comp["n_windows"]}, Completeness: {comp["completeness"]:.4f}')

        # Temporal autocorrelation
        autocorr = compute_temporal_autocorrelation(df, station)
        mean_lag1 = np.nanmean([v.get('lag_1', np.nan) for v in autocorr.values()])
        print(f'    Mean lag-1 autocorrelation: {mean_lag1:.4f}')

        # Feature correlation
        fcorr = compute_feature_correlation(df, station)
        print(f'    Mean |correlation|: {fcorr["mean_abs_corr"]:.4f}, '
              f'Max: {fcorr["max_corr_val"]:.4f} ({fcorr["max_corr_pair"]})')

        # Temporal stability
        tstab = compute_temporal_stability(df, station)
        print(f'    Daily stability: {tstab["mean_daily_stability"]:.4f} '
              f'± {tstab["std_daily_stability"]:.4f} ({tstab["n_date_pairs"]} pairs)')

        # Combine
        audit = {
            'station': station,
            **comp,
            'mean_lag1_autocorr': mean_lag1,
            'mean_abs_feature_corr': fcorr['mean_abs_corr'],
            'max_feature_corr': fcorr['max_corr_val'],
            'max_feature_corr_pair': fcorr['max_corr_pair'],
            'daily_stability_mean': tstab['mean_daily_stability'],
            'daily_stability_std': tstab['std_daily_stability'],
            'n_date_pairs': tstab['n_date_pairs'],
        }
        station_audits[station] = audit

        # Save autocorrelation per station
        for feat, lags in autocorr.items():
            row = {'station': station, 'feature': feat}
            row.update(lags)
            autocorr_dfs.append(row)

    # Save station audit CSV
    audit_df = pd.DataFrame(station_audits.values())
    audit_csv = OUT / 'ulf1_station_audit.csv'
    audit_df.to_csv(audit_csv, index=False)
    print(f'\n  Station audit CSV: {audit_csv}')

    # Save autocorrelation CSV
    autocorr_df = pd.DataFrame(autocorr_dfs)
    autocorr_csv = OUT / 'ulf1_intra_station_autocorrelation.csv'
    autocorr_df.to_csv(autocorr_csv, index=False)
    print(f'  Autocorrelation CSV: {autocorr_csv}')

    # Save full JSON report
    elapsed = time.time() - t0
    report = {
        'n_stations': len(stations),
        'stations': stations,
        'total_windows': len(df),
        'n_features': feat_meta['n_features'],
        'elapsed_seconds': elapsed,
        'per_station': station_audits,
        'global_summary': {
            'mean_completeness': float(audit_df['completeness'].mean()),
            'min_completeness': float(audit_df['completeness'].min()),
            'mean_lag1_autocorr': float(audit_df['mean_lag1_autocorr'].mean()),
            'mean_daily_stability': float(audit_df['daily_stability_mean'].mean()),
        },
    }

    json_path = OUT / 'ulf1_station_audit.json'
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f'  Station audit JSON: {json_path}')

    print(f'\n  Global Summary:')
    print(f'    Mean completeness: {report["global_summary"]["mean_completeness"]:.4f}')
    print(f'    Mean lag-1 autocorr: {report["global_summary"]["mean_lag1_autocorr"]:.4f}')
    print(f'    Mean daily stability: {report["global_summary"]["mean_daily_stability"]:.4f}')

    print(f'\n  ULF1 STATION AUDIT DONE ({elapsed:.1f}s)')
    print('=' * 70)


if __name__ == '__main__':
    main()
