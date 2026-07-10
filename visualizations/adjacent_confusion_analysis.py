import argparse
import pandas as pd
import numpy as np
from pathlib import Path

def quadrant(val):
    # returns Q0..Q3 based on azimuth value 0-360
    if val < 0:
        val = val % 360
    if val < 90:
        return 'Q0'
    elif val < 180:
        return 'Q1'
    elif val < 270:
        return 'Q2'
    else:
        return 'Q3'

def compute_adjacent_confusion(df):
    # Compute transitions from predicted quadrant to true quadrant
    pred_q = df['Pred Azimuth'].apply(quadrant)
    true_q = df['True Azimuth'].apply(quadrant)
    transitions = pd.crosstab(pred_q, true_q)
    # Count adjacent transitions U->T, T->S, S->B, B->U (here using Q0->Q1, Q1->Q2, Q2->Q3, Q3->Q0)
    count = 0
    count += transitions.at['Q0', 'Q1'] if ('Q0' in transitions.index and 'Q1' in transitions.columns) else 0
    count += transitions.at['Q1', 'Q2'] if ('Q1' in transitions.index and 'Q2' in transitions.columns) else 0
    count += transitions.at['Q2', 'Q3'] if ('Q2' in transitions.index and 'Q3' in transitions.columns) else 0
    count += transitions.at['Q3', 'Q0'] if ('Q3' in transitions.index and 'Q0' in transitions.columns) else 0
    return count, transitions

def main():
    parser = argparse.ArgumentParser(description='Adjacent confusion analysis')
    parser.add_argument('--csv', type=str, default=None, help='Path to inference CSV')
    parser.add_argument('--output', type=str, default='adjacent_confusion_report.csv', help='Output CSV')
    args = parser.parse_args()
    csv_path = args.csv
    if csv_path is None:
        # find latest raw results CSV in evidence folder
        candidates = list(Path('Blind_Test_Evaluation').glob('evidence/raw_results_*.csv'))
        if not candidates:
            raise FileNotFoundError('No inference CSV found')
        csv_path = max(candidates, key=lambda p: p.stat().st_mtime)
    df = pd.read_csv(csv_path)
    count, table = compute_adjacent_confusion(df)
    out = pd.DataFrame({
        'Metric': ['AdjacentConfusionCount'],
        'Value': [count]
    })
    out.to_csv(args.output, index=False)
    print(f'Adjacent confusion count saved to {args.output}')
    # also optionally save the transition matrix for debugging
    table.to_csv('adjacent_confusion_matrix.csv')

if __name__ == '__main__':
    main()
