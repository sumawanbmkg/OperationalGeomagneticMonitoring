#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 FEATURE AUDIT
==================
Quality checks on extracted ULF features per window.
Outputs:
  - ulf1_feature_quality.csv (per-window QC flags)
  - ulf1_feature_stats.csv (summary statistics)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from core.compat import legacy_evaluate



def load_features(feature_path):
    """Load extracted features."""
    return pd.read_csv(feature_path)

def audit_features(df):
    """
    Perform quality checks on features.
    Returns DataFrame with QC flags and summary stats.
    """
    # Make a copy to avoid SettingWithCopyWarning
    df = df.copy()
    
    # Initialize QC columns
    df['qc_pass'] = True
    df['qc_reason'] = ''
    
    # 1. Check for NaNs in critical features
    critical_cols = [c for c in df.columns if c not in ['station', 'date', 'window_id']]
    nan_counts = df[critical_cols].isna().sum(axis=1)
    df.loc[nan_counts > 0, 'qc_pass'] = False
    df.loc[nan_counts > 0, 'qc_reason'] = df.loc[nan_counts > 0, 'qc_reason'] + 'has_nan;'
    
    # 2. Check for infinite values (numeric columns only)
    numeric_critical = df[critical_cols].select_dtypes(include=[np.number])
    inf_counts = np.isinf(numeric_critical).sum(axis=1)
    df.loc[inf_counts > 0, 'qc_pass'] = False
    df.loc[inf_counts > 0, 'qc_reason'] = df.loc[inf_counts > 0, 'qc_reason'] + 'has_inf;'
    
    # 3. Check for extreme outliers (beyond 10 sigma)
    # Only for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in ['station', 'date', 'window_id']]
    
    outlier_mask = pd.Series(False, index=df.index)
    for col in numeric_cols:
        if df[col].std() > 0:
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outlier_mask = outlier_mask | (z_scores > 10)
    
    df.loc[outlier_mask, 'qc_pass'] = False
    df.loc[outlier_mask, 'qc_reason'] = df.loc[outlier_mask, 'qc_reason'] + 'extreme_outlier;'
    
    # 4. Check feature ranges (example: kurtosis should be reasonable)
    # Skip for now - can be extended
    
    # Summary statistics per feature
    stats_rows = []
    for col in critical_cols:
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            stats = {
                'feature': col,
                'mean': df[col].mean(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'count_non_nan': df[col].count(),
                'count_nan': df[col].isna().sum()
            }
            stats_rows.append(stats)
    
    stats_df = pd.DataFrame(stats_rows)
    
    # Overall QC summary
    qc_summary = {
        'total_windows': len(df),
        'passed_windows': df['qc_pass'].sum(),
        'failed_windows': (~df['qc_pass']).sum(),
        'pass_rate': df['qc_pass'].mean()
    }
    
    return df, stats_df, qc_summary

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'
OUT.mkdir(parents=True, exist_ok=True)

def main():
    feature_path = OUT / 'ulf1_feature_matrix.csv'
    print(f'Loading features from {feature_path}')
    df = load_features(feature_path)
    
    # Audit
    df_audit, stats_df, qc_summary = audit_features(df)
    
    # Save audited features (with QC flags)
    audit_path = OUT / 'ulf1_feature_quality.csv'
    df_audit.to_csv(audit_path, index=False)
    print(f'Saved audited features to {audit_path}')
    
    # Save feature statistics
    stats_path = OUT / 'ulf1_feature_stats.csv'
    stats_df.to_csv(stats_path, index=False)
    print(f'Saved feature statistics to {stats_path}')
    
    # Save QC summary
    qc_path = OUT / 'ulf1_qc_summary.json'
    with open(qc_path, 'w') as f:
        json.dump(qc_summary, f, indent=2)
    print(f'Saved QC summary to {qc_path}')
    print(f'QC Summary: {qc_summary}')

if __name__ == '__main__':
    main()
