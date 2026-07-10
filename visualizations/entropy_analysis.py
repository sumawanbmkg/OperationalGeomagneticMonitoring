import argparse
import pandas as pd
import numpy as np
import math
import sys

def compute_quadrant_entropy(df, pred_col='Pred Azimuth'):
    # assign quadrants 0-3
    quadrants = ((df[pred_col] // 90) % 4).astype(int)
    counts = quadrants.value_counts().reindex([0,1,2,3], fill_value=0)
    total = counts.sum()
    probs = counts / total
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

def main():
    parser = argparse.ArgumentParser(description='Entropy analysis for post‑recovery evaluation')
    parser.add_argument('--csv', required=True, help='Path to raw results CSV')
    parser.add_argument('--output', default='entropy_report.csv', help='Output CSV path')
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    # Global entropy based on quadrants
    global_entropy = compute_quadrant_entropy(df)

    # Per‑regime entropy
    regime_groups = df.groupby('Geomagnetic Regime')
    regime_entropy = {}
    for regime, group in regime_groups:
        regime_entropy[regime] = compute_quadrant_entropy(group)

    # Write report
    out_df = pd.DataFrame([
        {'Metric':'GlobalEntropy','Value':global_entropy},
    ] + [{'Metric':f'Entropy_{regime}','Value':val} for regime,val in regime_entropy.items()])
    out_df.to_csv(args.output, index=False)
    print(f'Entropy analysis saved to {args.output}')

if __name__ == '__main__':
    main()
