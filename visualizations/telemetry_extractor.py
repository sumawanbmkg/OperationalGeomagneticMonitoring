import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import re

# Simple parser for a watch_metrics.log file assuming lines like "timestamp,metric,value"

def parse_log(log_path):
    data = []
    pattern = re.compile(r"(\S+)\s*,\s*(\S+)\s*,\s*([\d.eE+-]+)")
    with open(log_path, 'r') as f:
        for line in f:
            m = pattern.search(line)
            if m:
                ts, metric, value = m.groups()
                try:
                    value = float(value)
                except ValueError:
                    continue
                data.append({'timestamp': ts, 'metric': metric, 'value': value})
    return pd.DataFrame(data)


def compute_ema(series, span=10):
    return series.ewm(span=span, adjust=False).mean().iloc[-1]


def main():
    parser = argparse.ArgumentParser(description='Telemetry extractor for recovery evaluation')
    parser.add_argument('--log', type=str, default='watch_metrics.log', help='Path to telemetry log file')
    parser.add_argument('--output', type=str, default='telemetry_summary.csv', help='Output CSV')
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        raise FileNotFoundError(f'Log file not found: {log_path}')
    df = parse_log(log_path)
    # Compute EMA trends for selected metrics
    trends = {}
    for metric in ['entropy', 'azimuth_std', 'attention_std', 'sigma1', 'sigma2', 'sigma3']:
        if metric in df['metric'].unique():
            series = df[df['metric'] == metric].sort_values('timestamp')['value']
            trends[metric] = compute_ema(series)
        else:
            trends[metric] = None
    out = pd.DataFrame(list(trends.items()), columns=['Metric', 'EMA_Value'])
    out.to_csv(args.output, index=False)
    print(f'Telemetry summary saved to {args.output}')

if __name__ == '__main__':
    main()
