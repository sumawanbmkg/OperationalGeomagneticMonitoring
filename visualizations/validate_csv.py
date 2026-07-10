import argparse
import pandas as pd
import numpy as np
import sys

REQUIRED_COLUMNS = [
    'Event ID', 'Date', 'Confidence', 'Raw Confidence', 'Final Confidence', 'Kp Raw',
    'Soft Gate', 'Gated Confidence', 'Raw Prediction', 'Final Prediction',
    'Suppressed Positive', 'Recovered Positive', 'Pred Azimuth', 'True Azimuth',
    'AzErr', 'Geomagnetic Regime'
]

def validate(csv_path, report_path):
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    errors = []
    warnings = []
    if missing:
        errors.append(f"Missing columns: {missing}")
    # NaN / Inf checks
    if df.isnull().values.any():
        errors.append('NaN values detected')
    if not np.isfinite(df.select_dtypes(include=[np.number])).all().all():
        errors.append('Infinite values detected')
    # Confidence finite
    if not np.isfinite(df['Final Confidence']).all():
        errors.append('Final Confidence contains non‑finite values')
    # Soft Gate bounds
    if not ((df['Soft Gate'] >= 0) & (df['Soft Gate'] <= 1)).all():
        errors.append('Soft Gate out of [0,1] range')
    # AzimuthSTD > 0 (computed if column exists)
    if 'AzimuthSTD' in df.columns:
        if (df['AzimuthSTD'] <= 0).any():
            warnings.append('AzimuthSTD contains non‑positive values')
    # occupancy finite (derived later, skip here)
    # Sigma columns
    sigma_cols = [c for c in df.columns if c.startswith('sigma_') or c in ['s1','s2','s3']]
    for col in sigma_cols:
        if not np.isfinite(df[col]).all():
            errors.append(f'Sigma column {col} contains non‑finite values')
    # Write report
    with open(report_path, 'w') as f:
        if errors:
            f.write('ERRORS:\n')
            for e in errors:
                f.write(f'- {e}\n')
        if warnings:
            f.write('WARNINGS:\n')
            for w in warnings:
                f.write(f'- {w}\n')
        if not errors and not warnings:
            f.write('CSV validation passed with no issues.')
    return errors, warnings


def main():
    parser = argparse.ArgumentParser(description='Validate inference CSV')
    parser.add_argument('--csv', required=True, help='Path to CSV file')
    parser.add_argument('--report', default='validation_report.txt', help='Path to output report')
    args = parser.parse_args()
    errors, warnings = validate(args.csv, args.report)
    if errors:
        sys.exit(1)

if __name__ == '__main__':
    main()
