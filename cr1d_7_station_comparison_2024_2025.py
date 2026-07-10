#!/usr/bin/env python3
"""
CR1D-7 — Station Comparison: 2024 vs 2025
Compare per-station coverage and footprint contribution between years.

Output:
  - station_comparison_2024_2025.json
  - station_comparison_2024_2025.csv
  - CR1D_7_STATION_COMPARISON.md

Per station:
  - coverage_ratio (2024 vs 2025)
  - avg_daily_coverage (2024 vs 2025)
  - longest_gap (2024 vs 2025)
  - footprint_events (2024 vs 2025)
  - delta metrics
"""

import os
import json
import csv
import numpy as np
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COVERAGE_2024_2025 = os.path.join(BASE_DIR, 'coverage_2024_2025_summary.json')
FOOTPRINT_2024_2025 = os.path.join(BASE_DIR, 'footprint_2024_2025_summary.json')
OUTPUT_JSON = os.path.join(BASE_DIR, 'station_comparison_2024_2025.json')
OUTPUT_CSV = os.path.join(BASE_DIR, 'station_comparison_2024_2025.csv')
OUTPUT_MD = os.path.join(BASE_DIR, 'CR1D_7_STATION_COMPARISON.md')

STATIONS = ['SCN', 'MLB', 'YOG', 'SBG', 'ALR', 'CLP', 'GTO', 'KPY', 'LUT', 'LWA']


def main():
    print("=" * 70)
    print("CR1D-7 — Station Comparison: 2024 vs 2025")
    print("=" * 70)

    # Load coverage data
    if not os.path.exists(COVERAGE_2024_2025):
        print(f"ERROR: {COVERAGE_2024_2025} not found. Run CR1D-4 first.")
        return
    with open(COVERAGE_2024_2025) as f:
        cov = json.load(f)

    # Load footprint data
    fp_data = None
    if os.path.exists(FOOTPRINT_2024_2025):
        with open(FOOTPRINT_2024_2025) as f:
            fp_data = json.load(f)

    comparison = {}
    print(f"\n{'Station':<8} {'2024 Cov':>10} {'2025 Cov':>10} {'Delta':>8} "
          f"{'2024 Gap':>9} {'2025 Gap':>9} {'Status':>8}")
    print("-" * 75)

    for s in STATIONS:
        cov_2024 = cov['2024'].get(s, {})
        cov_2025 = cov['2025'].get(s, {})

        r_2024 = cov_2024.get('coverage_ratio', 0)
        r_2025 = cov_2025.get('coverage_ratio', 0)
        avg_2024 = cov_2024.get('avg_daily_coverage_pct', 0)
        avg_2025 = cov_2025.get('avg_daily_coverage_pct', 0)
        gap_2024 = cov_2024.get('longest_gap_days', 0)
        gap_2025 = cov_2025.get('longest_gap_days', 0)
        miss_2024 = cov_2024.get('missing_days_count', 0)
        miss_2025 = cov_2025.get('missing_days_count', 0)

        delta_cov = r_2025 - r_2024
        delta_avg = avg_2025 - avg_2024
        delta_gap = gap_2025 - gap_2024

        # Footprint contribution
        fp_2024 = fp_data.get('2024', {}).get('per_station_contribution', {}).get(s, 0) if fp_data else 0
        fp_2025 = fp_data.get('2025', {}).get('per_station_contribution', {}).get(s, 0) if fp_data else 0
        delta_fp = fp_2025 - fp_2024

        # Trend classification
        if delta_cov > 0.05:
            trend = "IMPROVED (+)"
        elif delta_cov < -0.05:
            trend = "DECLINED (-)"
        else:
            trend = "STABLE (=)"

        comparison[s] = {
            'coverage_ratio_2024': r_2024,
            'coverage_ratio_2025': r_2025,
            'delta_coverage': round(delta_cov, 4),
            'avg_daily_coverage_2024': avg_2024,
            'avg_daily_coverage_2025': avg_2025,
            'delta_avg_daily': round(delta_avg, 1),
            'longest_gap_days_2024': gap_2024,
            'longest_gap_days_2025': gap_2025,
            'delta_gap_days': delta_gap,
            'missing_days_2024': miss_2024,
            'missing_days_2025': miss_2025,
            'footprint_events_2024': fp_2024,
            'footprint_events_2025': fp_2025,
            'delta_footprint_events': delta_fp,
            'trend': trend
        }

        status_2024 = cov_2024.get('status', '?')
        status_2025 = cov_2025.get('status', '?')
        print(f"{s:<8} {r_2024*100:>8.1f}% {r_2025*100:>8.1f}% {delta_cov*100:>+7.1f}% "
              f"{gap_2024:>7d}d {gap_2025:>7d}d {trend:>8}")

    # Summary stats
    improvements = sum(1 for c in comparison.values() if 'IMPROVED' in c['trend'])
    declines = sum(1 for c in comparison.values() if 'DECLINED' in c['trend'])
    stable = sum(1 for c in comparison.values() if 'STABLE' in c['trend'])

    print(f"\nSummary: {improvements} improved, {declines} declined, {stable} stable")

    # Save JSON
    output = {
        'audit_date': datetime.now().isoformat(),
        'stations': comparison,
        'summary': {
            'improved': improvements,
            'declined': declines,
            'stable': stable
        }
    }
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {OUTPUT_JSON}")

    # Save CSV
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['station', 'cov_2024', 'cov_2025', 'delta_cov',
                    'avg_2024', 'avg_2025', 'gap_2024', 'gap_2025',
                    'fp_2024', 'fp_2025', 'trend'])
        for s in STATIONS:
            c = comparison[s]
            w.writerow([s,
                        c['coverage_ratio_2024'], c['coverage_ratio_2025'],
                        c['delta_coverage'],
                        c['avg_daily_coverage_2024'], c['avg_daily_coverage_2025'],
                        c['longest_gap_days_2024'], c['longest_gap_days_2025'],
                        c['footprint_events_2024'], c['footprint_events_2025'],
                        c['trend']])
    print(f"Saved: {OUTPUT_CSV}")

    # Save Markdown
    md = []
    md.append("# CR1D-7 — Station Comparison 2024 vs 2025\n\n")
    md.append(f"**Audit date:** {datetime.now().isoformat()}\n\n")
    md.append("## Coverage Comparison\n\n")
    md.append("| Station | 2024 Cov | 2025 Cov | Delta | 2024 Avg | 2025 Avg | 2024 Gap | 2025 Gap | Trend |\n")
    md.append("|---------|--------:|--------:|------:|---------:|---------:|---------:|---------:|-------|\n")
    for s in STATIONS:
        c = comparison[s]
        md.append(f"| {s} | {c['coverage_ratio_2024']*100:.1f}% | "
                  f"{c['coverage_ratio_2025']*100:.1f}% | "
                  f"{c['delta_coverage']*100:+.1f}% | "
                  f"{c['avg_daily_coverage_2024']:.1f}% | "
                  f"{c['avg_daily_coverage_2025']:.1f}% | "
                  f"{c['longest_gap_days_2024']}d | "
                  f"{c['longest_gap_days_2025']}d | "
                  f"{c['trend']} |\n")
    if fp_data:
        md.append("\n## Footprint Contribution Comparison\n\n")
        md.append("| Station | 2024 Events | 2025 Events | Delta |\n")
        md.append("|---------|------------:|------------:|------:|\n")
        for s in STATIONS:
            c = comparison[s]
            md.append(f"| {s} | {c['footprint_events_2024']} | "
                      f"{c['footprint_events_2025']} | "
                      f"{c['delta_footprint_events']:+d} |\n")
    md.append(f"\n## Summary\n\n")
    md.append(f"- **Improved:** {improvements} stations\n")
    md.append(f"- **Declined:** {declines} stations\n")
    md.append(f"- **Stable:** {stable} stations\n")

    with open(OUTPUT_MD, 'w') as f:
        f.writelines(md)
    print(f"Saved: {OUTPUT_MD}")


if __name__ == '__main__':
    main()
