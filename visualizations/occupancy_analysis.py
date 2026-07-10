import argparse
import pandas as pd
import numpy as np
import os
from pathlib import Path

def compute_quadrant_occupancy(df):
    # Bin azimuth into quadrants Q0-Q3 (0-90,90-180,180-270,270-360)
    bins = [-0.1, 90, 180, 270, 360]
    labels = ['Q0', 'Q1', 'Q2', 'Q3']
    df['Quadrant'] = pd.cut(df['Pred Azimuth'], bins=bins, labels=labels, include_lowest=True)
    counts = df['Quadrant'].value_counts().reindex(labels, fill_value=0)
    total = counts.sum()
    pct = (counts / total * 100).round(2)
    # Quadrant entropy
    probs = pct / 100
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs))
    return pct.to_dict(), entropy

def main():
    parser = argparse.ArgumentParser(description='Occupancy analysis for V8 recovery')
    parser.add_argument('--csv', type=str, default=None, help='Path to inference CSV (optional)')
    parser.add_argument('--output', type=str, default='occupancy_report.csv', help='Output CSV file')
    args = parser.parse_args()

    # Locate CSV if not provided – look in Blind_Test_Evaluation/evidence for the latest file
    csv_path = args.csv
    if csv_path is None:
        evidence_dir = Path('Blind_Test_Evaluation') / 'evidence'
        candidates = list(evidence_dir.glob('raw_results_*.csv'))
        if not candidates:
            raise FileNotFoundError('No inference CSV found in evidence directory')
        csv_path = max(candidates, key=lambda p: p.stat().st_mtime)
    df = pd.read_csv(csv_path)
    occupancy_pct, quad_entropy = compute_quadrant_occupancy(df)
    out = pd.DataFrame({
        'Quadrant': list(occupancy_pct.keys()),
        'Percentage': list(occupancy_pct.values())
    })
    out.loc[len(out)] = ['QuadrantEntropy', quad_entropy]
    out.to_csv(args.output, index=False)
    print(f'Occupancy analysis saved to {args.output}')

if __name__ == '__main__':
    main()
