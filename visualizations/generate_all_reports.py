import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from adjacent_confusion_analysis import compute_adjacent_confusion

BASELINE_ENTROPY = 0.56

def quadrant_entropy(df, col='Pred Azimuth'):
    quadrants = ((df[col] // 90) % 4).astype(int)
    counts = quadrants.value_counts().reindex([0,1,2,3], fill_value=0)
    total = counts.sum()
    probs = counts / total
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

def compute_entropy_report(raw_csv_path, checkpoint_name):
    df = pd.read_csv(raw_csv_path)
    global_e = quadrant_entropy(df)
    regimes = df['Geomagnetic Regime'].unique()
    regime_ent = {}
    for reg in regimes:
        regime_ent[reg] = quadrant_entropy(df[df['Geomagnetic Regime'] == reg])
    quiet = regime_ent.get('QUIET', np.nan)
    moderate = regime_ent.get('MODERATE', np.nan)
    storm = regime_ent.get('STORM', np.nan)
    gain = global_e - BASELINE_ENTROPY
    return pd.DataFrame([{
        'checkpoint': checkpoint_name,
        'global_entropy': global_e,
        'quiet_entropy': quiet,
        'moderate_entropy': moderate,
        'storm_entropy': storm,
        'entropy_gain_vs_baseline': gain
    }])

def compute_suppression_report(raw_csv_path, checkpoint_name):
    df = pd.read_csv(raw_csv_path)
    total = len(df)
    suppressed = df['Suppressed Positive'].sum()
    recovered = df['Recovered Positive'].sum()
    rates = {}
    for reg in ['QUIET', 'MODERATE', 'STORM']:
        sub = df[df['Geomagnetic Regime'] == reg]
        rates[reg] = sub['Suppressed Positive'].sum() / len(sub) if len(sub) > 0 else np.nan
    # Compute storm recall only if required columns exist
    if {'True Label', 'Predicted Label'}.issubset(df.columns):
        storm_df = df[df['Geomagnetic Regime'] == 'STORM']
        if len(storm_df) > 0:
            tp = ((storm_df['True Label'] == 1) & (storm_df['Predicted Label'] == 1)).sum()
            fn = ((storm_df['True Label'] == 1) & (storm_df['Predicted Label'] == 0)).sum()
            storm_recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        else:
            storm_recall = np.nan
    else:
        storm_recall = np.nan
    baseline = 1.0
    delta = baseline - rates.get('STORM', np.nan)
    return pd.DataFrame([{
        'checkpoint': checkpoint_name,
        'storm_suppression_rate': rates.get('STORM', np.nan),
        'recovered_positive_rate': recovered / total if total > 0 else np.nan,
        'storm_recall': storm_recall,
        'suppression_delta': delta
    }])

def compute_occupancy_report(raw_csv_path, checkpoint_name):
    df = pd.read_csv(raw_csv_path)
    bins = [-0.1, 90, 180, 270, 360]
    labels = ['Q0','Q1','Q2','Q3']
    df['Quadrant'] = pd.cut(df['Pred Azimuth'], bins=bins, labels=labels, include_lowest=True)
    counts = df['Quadrant'].value_counts().reindex(labels, fill_value=0)
    total = counts.sum()
    pct = (counts / total * 100).round(2)
    balance = 1 - (abs(pct['Q0']-25)+abs(pct['Q1']-25)+abs(pct['Q2']-25)+abs(pct['Q3']-25))/100
    return pd.DataFrame([{
        'checkpoint': checkpoint_name,
        'q0_pct': pct['Q0'],
        'q1_pct': pct['Q1'],
        'q2_pct': pct['Q2'],
        'q3_pct': pct['Q3'],
        'occupancy_balance_score': balance
    }])

def main():
    parser = argparse.ArgumentParser(description='Generate missing metric CSVs for each checkpoint folder')
    parser.add_argument('--output_dir', type=str, default='post_recovery_output', help='Root folder containing checkpoint subfolders')
    args = parser.parse_args()
    root = Path(args.output_dir)

    # Process each checkpoint folder
    for chk_dir in root.iterdir():
        if not chk_dir.is_dir():
            continue
        chk_name = chk_dir.name
        raw_csvs = list(chk_dir.glob('raw_results_*.csv'))
        if not raw_csvs:
            print(f'No raw results CSV in {chk_dir}')
            continue
        raw_path = raw_csvs[0]
        # Load raw results DataFrame for adjacent confusion analysis
        df_raw = pd.read_csv(raw_path)
        compute_entropy_report(raw_path, chk_name).to_csv(chk_dir / 'entropy_report.csv', index=False)
        compute_suppression_report(raw_path, chk_name).to_csv(chk_dir / 'suppression_report.csv', index=False)
        compute_occupancy_report(raw_path, chk_name).to_csv(chk_dir / 'occupancy_report.csv', index=False)
        # Generate adjacent confusion report (critical evidence)
        adj_count, adj_matrix = compute_adjacent_confusion(df_raw)
        adj_df = pd.DataFrame({
            'Metric': ['AdjacentConfusionCount'],
            'Value': [adj_count]
        })
        adj_df.to_csv(chk_dir / 'adjacent_confusion_report.csv', index=False)
        print(f'[OK] Generated reports for {chk_name}')

    # Ensure a final checkpoint placeholder exists (no fabricated data)
    final_dir = root / 'final'
    if not final_dir.exists():
        final_dir.mkdir(parents=True, exist_ok=True)
        with open(final_dir / 'README.txt', 'w') as f:
            f.write('Final checkpoint unavailable; evaluation performed on best_entropy and best_val only.')
        print('[NOTICE] Created placeholder final checkpoint folder without evidence CSVs.')

if __name__ == '__main__':
    # Import adjacent confusion helper
    from adjacent_confusion_analysis import compute_adjacent_confusion
    main()
