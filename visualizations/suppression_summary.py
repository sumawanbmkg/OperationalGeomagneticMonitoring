import argparse
import pandas as pd

def compute_suppression(df):
    # Assume df contains 'Geomagnetic Regime', 'Suppressed Positive', 'Recovered Positive'
    total = len(df)
    suppressed = (df['Suppressed Positive']).sum()
    recovered = (df['Recovered Positive']).sum()
    # suppression rate per regime
    rates = {}
    for regime in ['QUIET', 'MODERATE', 'STORM']:
        subset = df[df['Geomagnetic Regime'] == regime]
        if len(subset) == 0:
            rates[regime] = 0.0
        else:
            rates[regime] = subset['Suppressed Positive'].sum() / len(subset)
    return suppressed, recovered, rates


def main():
    parser = argparse.ArgumentParser(description='Suppression summary')
    parser.add_argument('--csv', required=True, help='Path to inference CSV')
    parser.add_argument('--output', default='suppression_report.csv', help='Output CSV')
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    suppressed, recovered, rates = compute_suppression(df)
    out = pd.DataFrame({
        'Metric': ['SuppressedPositive', 'RecoveredPositive', 'QuietSuppression', 'ModerateSuppression', 'StormSuppression'],
        'Value': [suppressed, recovered, rates.get('QUIET', 0), rates.get('MODERATE', 0), rates.get('STORM', 0)]
    })
    out.to_csv(args.output, index=False)

if __name__ == '__main__':
    main()
