#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 OUTPUT WRITER
==================
Finalize ULF1 feature outputs: aggregate station-level statistics,
create analysis-ready datasets, and generate summary reports.

Inputs:
  - ulf1_feature_matrix.csv (from feature_extractor)
  - ulf1_feature_quality.csv (from feature_audit)
  - ulf1_station_audit.csv (from station_audit)
  - ulf1_model_params.json (from residualizer)

Outputs:
  - ulf1_analysis_ready.csv (QC-filtered features for downstream use)
  - ulf1_station_summary.csv (aggregated per-station feature stats)
  - ulf1_pipeline_summary.json (end-to-end pipeline metrics)
  - ulf1_feature_data_dictionary.csv (feature descriptions + stats)

Hard constraint: NO magnitude labels in any output.
"""

import sys, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'


def load_data():
    """Load all required input data."""
    # Feature matrix
    feat_path = OUT / 'ulf1_feature_matrix.csv'
    if not feat_path.exists():
        print(f'  [ERROR] {feat_path} missing')
        return None

    # Feature quality (QC flags)
    qual_path = OUT / 'ulf1_feature_quality.csv'
    if not qual_path.exists():
        print(f'  [WARNING] {qual_path} missing - proceeding without QC filtering')
        qual_df = None
    else:
        qual_df = pd.read_csv(qual_path)

    # Station audit
    station_path = OUT / 'ulf1_station_audit.csv'
    if not station_path.exists():
        print(f'  [WARNING] {station_path} missing - proceeding without station audit')
        station_df = None
    else:
        station_df = pd.read_csv(station_path)

    # Model params (from residualizer)
    model_path = OUT / 'ulf1_model_params.json'
    if not model_path.exists():
        print(f'  [WARNING] {model_path} missing')
        model_params = {}
    else:
        with open(model_path) as f:
            model_params = json.load(f)

    # Feature metadata
    meta_path = OUT / 'ulf1_feature_metadata.json'
    if not meta_path.exists():
        print(f'  [WARNING] {meta_path} missing')
        feat_meta = {}
    else:
        with open(meta_path) as f:
            feat_meta = json.load(f)

    feat_df = pd.read_csv(feat_path)

    return {
        'features': feat_df,
        'quality': qual_df,
        'station_audit': station_df,
        'model_params': model_params,
        'feature_metadata': feat_meta,
    }


def apply_quality_filter(feat_df, qual_df):
    """
    Apply quality control filters to features.
    Returns QC-passed feature matrix.
    """
    if qual_df is None:
        print('  No quality data - returning all features')
        return feat_df.copy()

    # Align by index (assuming same order)
    if len(feat_df) != len(qual_df):
        print(f'  [WARNING] Length mismatch: features={len(feat_df)}, quality={len(qual_df)}')
        # Try to align by station/date/window if columns exist
        join_cols = ['station', 'date', 'window_id'] if 'window_id' in feat_df.columns else \
                   ['station', 'date', 'window_idx'] if 'window_idx' in feat_df.columns else None
        if join_cols and all(c in feat_df.columns for c in join_cols) and \
           all(c in qual_df.columns for c in join_cols):
            merged = feat_df.merge(qual_df[join_cols + ['qc_pass']], on=join_cols, how='left')
            feat_df = merged
            qual_pass = merged['qc_pass']
        else:
            print('  [ERROR] Cannot align features and quality - returning all')
            return feat_df.copy()
    else:
        qual_pass = qual_df['qc_pass']

    # Filter
    passed = feat_df[qual_pass].copy()
    print(f'  QC filtering: {len(feat_df)} -> {len(passed)} windows '
          f'({len(feat_df) - len(passed)} filtered out)')
    
    return passed


def create_analysis_ready(feat_df, qual_df=None):
    """
    Create analysis-ready dataset: QC-filtered, with metadata preserved.
    """
    # Apply QC filter
    analysis_df = apply_quality_filter(feat_df, qual_df)

    # Ensure we have the core metadata columns
    meta_cols = ['station', 'date', 'window_idx', 't_start', 't_end']
    missing_meta = [c for c in meta_cols if c not in analysis_df.columns]
    if missing_meta:
        print(f'  [WARNING] Missing metadata columns: {missing_meta}')

    # Sort for consistency
    sort_cols = [c for c in ['station', 'date', 'window_idx'] if c in analysis_df.columns]
    if sort_cols:
        analysis_df = analysis_df.sort_values(sort_cols).reset_index(drop=True)

    return analysis_df


def create_station_summary(feat_df, station_audit_df=None):
    """
    Create per-station summary statistics from features.
    """
    # Identify feature columns (exclude metadata)
    meta_cols = ['station', 'date', 'window_idx', 't_start', 't_end',
                 'frac_valid', 'residual', 'residual_pct', 'energy_total']
    feature_cols = [c for c in feat_df.columns if c not in meta_cols]

    # Only keep numeric features
    numeric_feat = feat_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_feat:
        print('  [WARNING] No numeric features found')
        return pd.DataFrame()

    # Compute statistics per station
    stats_list = []
    for station in sorted(feat_df['station'].unique()):
        sdf = feat_df[feat_df['station'] == station]
        
        # Basic counts
        n_windows = len(sdf)
        
        # Feature statistics (mean, std, median across windows)
        feat_means = sdf[numeric_feat].mean()
        feat_stds = sdf[numeric_feat].std()
        feat_medians = sdf[numeric_feat].median()
        
        # Create row
        row = {
            'station': station,
            'n_windows': n_windows,
        }
        
        # Add feature statistics with prefix
        for feat in numeric_feat:
            row[f'{feat}_mean'] = feat_means[feat]
            row[f'{feat}_std'] = feat_stds[feat]
            row[f'{feat}_median'] = feat_medians[feat]
        
        stats_list.append(row)

    station_summary = pd.DataFrame(stats_list)
    
    # Merge with station audit if available
    if station_audit_df is not None and not station_audit_df.empty:
        station_summary = station_summary.merge(
            station_audit_df, on='station', how='left', suffixes=('', '_audit')
        )

    return station_summary


def create_data_dictionary(feat_meta):
    """
    Create feature data dictionary from metadata.
    """
    if not feat_meta or 'feature_stats' not in feat_meta:
        print('  [WARNING] No feature metadata for data dictionary')
        return pd.DataFrame(columns=['feature', 'category', 'mean', 'std', 'nan_frac'])

    stats = feat_meta['feature_stats']
    rows = []
    for feat, meta in stats.items():
        # Determine category
        cat = 'other'
        if feat.startswith('td_'):
            cat = 'time_domain'
        elif feat.startswith('sp_'):
            cat = 'spectral'
        elif feat.startswith('dyn_'):
            cat = 'dynamical'
        elif feat.startswith('cx_'):
            cat = 'complexity'
        elif feat.startswith('pol_'):
            cat = 'polarization'
        elif feat.startswith('d_') or feat.startswith('z_'):
            cat = 'time_domain_multi_comp'

        rows.append({
            'feature': feat,
            'category': cat,
            'mean': meta.get('mean', 0.0),
            'std': meta.get('std', 0.0),
            'nan_frac': meta.get('nan_frac', 0.0),
            'description': f'{cat} feature: {feat}'
        })

    return pd.DataFrame(rows)


def main():
    print('=' * 70)
    print('  ULF1 OUTPUT WRITER')
    print('=' * 70)

    t0 = time.time()

    # Load data
    print('  Loading input data...')
    data = load_data()
    if data is None:
        return

    feat_df = data['features']
    qual_df = data['quality']
    station_df = data['station_audit']
    model_params = data['model_params']
    feat_meta = data['feature_metadata']

    print(f'  Loaded: {len(feat_df)} windows, {len(feat_df.columns)} columns')
    if qual_df is not None:
        print(f'  Quality data: {len(qual_df)} rows')
    if station_df is not None:
        print(f'  Station audit: {len(station_df)} stations')

    # 1. Create analysis-ready dataset (QC-filtered features)
    print('\n  Creating analysis-ready dataset...')
    analysis_df = create_analysis_ready(feat_df, qual_df)
    analysis_path = OUT / 'ulf1_analysis_ready.csv'
    analysis_df.to_csv(analysis_path, index=False)
    print(f'  Analysis ready: {analysis_path} ({len(analysis_df)} rows, {len(analysis_df.columns)} cols)')

    # 2. Create per-station summary
    print('\n  Creating station summary...')
    station_summary_df = create_station_summary(feat_df, station_df)
    station_summary_path = OUT / 'ulf1_station_summary.csv'
    station_summary_df.to_csv(station_summary_path, index=False)
    print(f'  Station summary: {station_summary_path} ({len(station_summary_df)} rows, {len(station_summary_df.columns)} cols)')

    # 3. Create feature data dictionary
    print('\n  Creating feature data dictionary...')
    dict_df = create_data_dictionary(feat_meta)
    dict_path = OUT / 'ulf1_feature_data_dictionary.csv'
    dict_df.to_csv(dict_path, index=False)
    print(f'  Data dictionary: {dict_path} ({len(dict_df)} features)')

    # 4. Create pipeline summary
    print('\n  Creating pipeline summary...')
    pipeline_summary = {
        'n_input_windows': len(feat_df),
        'n_output_windows': len(analysis_df),
        'n_features_total': len(feat_df.columns),
        'n_features_analysis': len([c for c in analysis_df.columns if c not in
                                   ['station', 'date', 'window_idx', 't_start', 't_end',
                                    'frac_valid', 'residual', 'residual_pct', 'energy_total']]),
        'n_stations': feat_df['station'].nunique() if 'station' in feat_df.columns else 0,
        'date_range': {
            'min': feat_df['date'].min() if 'date' in feat_df.columns else None,
            'max': feat_df['date'].max() if 'date' in feat_df.columns else None,
        },
        'model_params': model_params,
        'pipeline_steps_completed': [
            'window_loader',
            'feature_extractor', 
            'feature_audit',
            'station_audit',
            'output_writer'
        ],
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'elapsed_seconds': time.time() - t0,
    }

    summary_path = OUT / 'ulf1_pipeline_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(pipeline_summary, f, indent=2, default=str)
    print(f'  Pipeline summary: {summary_path}')

    # Print final summary
    print('\n' + '=' * 70)
    print('  ULF1 OUTPUT WRITER COMPLETE')
    print('=' * 70)
    print(f'  Elapsed time: {time.time() - t0:.1f}s')
    print(f'  Input windows: {len(feat_df)}')
    print(f'  Output windows (QC-passed): {len(analysis_df)}')
    meta_exclude = ['station', 'date', 'window_idx', 't_start', 't_end',
                    'frac_valid', 'residual', 'residual_pct', 'energy_total']
    print(f'  Features per window: {len([c for c in analysis_df.columns if c not in meta_exclude])}')
    print(f'  Stations: {feat_df['station'].nunique() if 'station' in feat_df.columns else 0}')
    print('  Output files:')
    print(f'    - {analysis_path.name}')
    print(f'    - {station_summary_path.name}')
    print(f'    - {dict_path.name}')
    print(f'    - {summary_path.name}')


if __name__ == '__main__':
    main()
