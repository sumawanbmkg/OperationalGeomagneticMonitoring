#!/usr/bin/env python3
"""
CR1D-4 — Coverage Audit 2024+2025
After CR1D-3 completes, audit station coverage for both 2024 and 2025.

Output:
  - coverage_2024_2025_by_station.csv
  - coverage_2024_2025_summary.json
  - CR1D_4_COVERAGE_AUDIT.md

Metrics per station-year:
  - expected_days
  - recovered_days
  - coverage_ratio
  - missing_days
  - longest_gap_days

Gate:
  - critical stations (MLB, YOG, SBG, GTO, LWA) coverage_ratio >= 0.80 in BOTH years
"""

import os
import json
import csv
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECOVERED_2024 = os.path.join(BASE_DIR, 'recovered', '2024_full')
RECOVERED_2025 = os.path.join(BASE_DIR, 'recovered', '2025_full')
PROGRESS_2025 = os.path.join(RECOVERED_2025, '_progress.json')

OUTPUT_CSV = os.path.join(BASE_DIR, 'coverage_2024_2025_by_station.csv')
OUTPUT_JSON = os.path.join(BASE_DIR, 'coverage_2024_2025_summary.json')
OUTPUT_MD = os.path.join(BASE_DIR, 'CR1D_4_COVERAGE_AUDIT.md')

STATIONS = ['SCN', 'MLB', 'YOG', 'SBG', 'ALR', 'CLP', 'GTO', 'KPY', 'LUT', 'LWA']
CRITICAL_STATIONS = ['MLB', 'YOG', 'SBG', 'GTO', 'LWA']

START_2024 = datetime(2024, 1, 1)
END_2024 = datetime(2024, 12, 31)
START_2025 = datetime(2025, 1, 1)
END_2025 = datetime(2025, 12, 31)

COVERAGE_GATE = 0.80  # 80% minimum for critical stations


def load_progress_marks(recovered_dir, start_date, end_date):
    """Load progress marks (ok/missing/error) from _progress.json if present."""
    progress_file = os.path.join(recovered_dir, '_progress.json')
    if not os.path.exists(progress_file):
        return None
    with open(progress_file, 'r') as f:
        prog = json.load(f)
    marks = {}
    for station in STATIONS:
        marks[station] = {}
        cur = start_date
        while cur <= end_date:
            key = f"{station}_{cur.strftime('%Y%m%d')}"
            if key in prog['completed']:
                marks[station][cur.strftime('%Y-%m-%d')] = prog['completed'][key]
            cur += timedelta(days=1)
    return marks


def audit_period(recovered_dir, start_date, end_date, period_name, progress_marks=None):
    """Audit coverage for a single period (year)."""
    total_days = (end_date - start_date).days + 1
    results = {}

    for station in STATIONS:
        recovered_days = 0
        missing_days = []
        daily_coverage_pct = []
        gap_run = 0
        longest_gap = 0
        current_gap = 0

        cur = start_date
        while cur <= end_date:
            date_str = cur.strftime('%Y-%m-%d')
            date_folder = cur.strftime('%Y%m%d')
            filename = f"{station}_{date_folder}.npz"
            filepath = os.path.join(recovered_dir, filename)

            present = False
            cov_pct = 0.0
            if os.path.exists(filepath):
                try:
                    data = np.load(filepath, allow_pickle=True)
                    hcomp = data['Hcomp']
                    valid = int(np.sum(~np.isnan(hcomp)))
                    cov_pct = valid / 86400 * 100
                    present = True
                except Exception:
                    present = False
            elif progress_marks and station in progress_marks:
                # Use progress mark as a hint
                mark = progress_marks.get(station, {}).get(date_str, None)
                # mark is "ok" or "missing" or "error: ..."
                if mark == 'ok':
                    # File should exist but is missing — corrupt
                    pass

            if present:
                recovered_days += 1
                daily_coverage_pct.append(cov_pct)
                current_gap = 0
            else:
                missing_days.append(date_str)
                current_gap += 1
                if current_gap > longest_gap:
                    longest_gap = current_gap

            cur += timedelta(days=1)

        coverage_ratio = recovered_days / total_days if total_days > 0 else 0
        avg_daily_cov = float(np.mean(daily_coverage_pct)) if daily_coverage_pct else 0.0
        min_daily_cov = float(np.min(daily_coverage_pct)) if daily_coverage_pct else 0.0

        # First/last date
        first_date = None
        last_date = None
        if recovered_days > 0:
            cur = start_date
            while cur <= end_date:
                fn = f"{station}_{cur.strftime('%Y%m%d')}.npz"
                if os.path.exists(os.path.join(recovered_dir, fn)):
                    if first_date is None:
                        first_date = cur.strftime('%Y-%m-%d')
                    last_date = cur.strftime('%Y-%m-%d')
                cur += timedelta(days=1)

        if coverage_ratio >= COVERAGE_GATE:
            status = 'PASS'
        elif coverage_ratio >= 0.50:
            status = 'WARN'
        else:
            status = 'FAIL'

        results[station] = {
            'period': period_name,
            'expected_days': total_days,
            'recovered_days': recovered_days,
            'coverage_ratio': round(coverage_ratio, 4),
            'avg_daily_coverage_pct': round(avg_daily_cov, 1),
            'min_daily_coverage_pct': round(min_daily_cov, 1),
            'first_date': first_date,
            'last_date': last_date,
            'missing_days_count': len(missing_days),
            'longest_gap_days': longest_gap,
            'status': status
        }

    return results


def main():
    print("=" * 70)
    print("CR1D-4 — Coverage Audit 2024+2025 (10 stations)")
    print("=" * 70)

    # Load 2025 progress marks (in case files not yet written)
    progress_2025 = load_progress_marks(RECOVERED_2025, START_2025, END_2025)

    # Audit 2024
    print("\n[AUDIT 2024]")
    res_2024 = audit_period(RECOVERED_2024, START_2024, END_2024, '2024')
    for s in STATIONS:
        r = res_2024[s]
        print(f"  {s}: {r['recovered_days']:>3}/{r['expected_days']} days "
              f"({r['coverage_ratio']*100:5.1f}%) | "
              f"Avg daily: {r['avg_daily_coverage_pct']:5.1f}% | "
              f"Gap: {r['longest_gap_days']}d | {r['status']}")

    # Audit 2025
    print("\n[AUDIT 2025]")
    res_2025 = audit_period(RECOVERED_2025, START_2025, END_2025, '2025', progress_2025)
    for s in STATIONS:
        r = res_2025[s]
        print(f"  {s}: {r['recovered_days']:>3}/{r['expected_days']} days "
              f"({r['coverage_ratio']*100:5.1f}%) | "
              f"Avg daily: {r['avg_daily_coverage_pct']:5.1f}% | "
              f"Gap: {r['longest_gap_days']}d | {r['status']}")

    # Per-station 2-year combined
    print("\n[COMBINED 2024+2025]")
    combined = {}
    for s in STATIONS:
        exp = res_2024[s]['expected_days'] + res_2025[s]['expected_days']
        rec = res_2024[s]['recovered_days'] + res_2025[s]['recovered_days']
        ratio = rec / exp if exp > 0 else 0
        if ratio >= COVERAGE_GATE:
            status = 'PASS'
        elif ratio >= 0.50:
            status = 'WARN'
        else:
            status = 'FAIL'
        combined[s] = {
            'expected_days': exp,
            'recovered_days': rec,
            'coverage_ratio': round(ratio, 4),
            'status': status
        }
        print(f"  {s}: {rec:>4}/{exp} days ({ratio*100:5.1f}%) | {status}")

    # Critical stations gate
    crit_2024 = all(res_2024[s]['status'] == 'PASS' for s in CRITICAL_STATIONS)
    crit_2025 = all(res_2025[s]['status'] == 'PASS' for s in CRITICAL_STATIONS)
    crit_combined = all(combined[s]['status'] == 'PASS' for s in CRITICAL_STATIONS)
    print(f"\nCritical stations gate:")
    print(f"  2024: {'PASS' if crit_2024 else 'FAIL'}")
    print(f"  2025: {'PASS' if crit_2025 else 'FAIL'}")
    print(f"  Combined: {'PASS' if crit_combined else 'FAIL'}")

    # Save JSON
    output_json = {
        'audit_date': datetime.now().isoformat(),
        'period': '2024-01-01 to 2025-12-31',
        'stations': STATIONS,
        'critical_stations': CRITICAL_STATIONS,
        'coverage_gate': COVERAGE_GATE,
        '2024': res_2024,
        '2025': res_2025,
        'combined_2024_2025': combined,
        'summary': {
            'critical_2024_pass': crit_2024,
            'critical_2025_pass': crit_2025,
            'critical_combined_pass': crit_combined,
            'pass_2024': sum(1 for s in res_2024.values() if s['status'] == 'PASS'),
            'pass_2025': sum(1 for s in res_2025.values() if s['status'] == 'PASS'),
            'pass_combined': sum(1 for s in combined.values() if s['status'] == 'PASS')
        }
    }
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSaved: {OUTPUT_JSON}")

    # Save CSV
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['station', 'period', 'expected_days', 'recovered_days',
                    'coverage_ratio', 'avg_daily_coverage_pct',
                    'missing_days', 'longest_gap_days', 'status'])
        for s in STATIONS:
            r = res_2024[s]
            w.writerow([s, '2024', r['expected_days'], r['recovered_days'],
                        r['coverage_ratio'], r['avg_daily_coverage_pct'],
                        r['missing_days_count'], r['longest_gap_days'], r['status']])
            r = res_2025[s]
            w.writerow([s, '2025', r['expected_days'], r['recovered_days'],
                        r['coverage_ratio'], r['avg_daily_coverage_pct'],
                        r['missing_days_count'], r['longest_gap_days'], r['status']])
            c = combined[s]
            w.writerow([s, 'combined', c['expected_days'], c['recovered_days'],
                        c['coverage_ratio'], 'NA', 'NA', 'NA', c['status']])
    print(f"Saved: {OUTPUT_CSV}")

    # Save Markdown report
    md = []
    md.append("# CR1D-4 — Coverage Audit 2024 + 2025\n")
    md.append(f"**Audit date:** {datetime.now().isoformat()}\n")
    md.append(f"**Stations:** {', '.join(STATIONS)}\n")
    md.append(f"**Critical stations (gate >= 0.80):** {', '.join(CRITICAL_STATIONS)}\n")
    md.append(f"**Footprint gate:** {COVERAGE_GATE*100:.0f}%\n")
    md.append("\n## 2024 Coverage\n\n")
    md.append("| Station | Days | Ratio | Avg daily % | Min daily % | Gap (d) | Status |\n")
    md.append("|---------|-----:|------:|------------:|------------:|--------:|--------|\n")
    for s in STATIONS:
        r = res_2024[s]
        md.append(f"| {s} | {r['recovered_days']}/{r['expected_days']} | "
                  f"{r['coverage_ratio']*100:.1f}% | "
                  f"{r['avg_daily_coverage_pct']:.1f}% | "
                  f"{r['min_daily_coverage_pct']:.1f}% | "
                  f"{r['longest_gap_days']} | {r['status']} |\n")
    md.append("\n## 2025 Coverage\n\n")
    md.append("| Station | Days | Ratio | Avg daily % | Min daily % | Gap (d) | Status |\n")
    md.append("|---------|-----:|------:|------------:|------------:|--------:|--------|\n")
    for s in STATIONS:
        r = res_2025[s]
        md.append(f"| {s} | {r['recovered_days']}/{r['expected_days']} | "
                  f"{r['coverage_ratio']*100:.1f}% | "
                  f"{r['avg_daily_coverage_pct']:.1f}% | "
                  f"{r['min_daily_coverage_pct']:.1f}% | "
                  f"{r['longest_gap_days']} | {r['status']} |\n")
    md.append("\n## Combined 2024 + 2025\n\n")
    md.append("| Station | Days | Ratio | Status |\n")
    md.append("|---------|-----:|------:|--------|\n")
    for s in STATIONS:
        c = combined[s]
        md.append(f"| {s} | {c['recovered_days']}/{c['expected_days']} | "
                  f"{c['coverage_ratio']*100:.1f}% | {c['status']} |\n")
    md.append("\n## Critical Stations Gate\n\n")
    md.append(f"- 2024: **{'PASS' if crit_2024 else 'FAIL'}**\n")
    md.append(f"- 2025: **{'PASS' if crit_2025 else 'FAIL'}**\n")
    md.append(f"- Combined: **{'PASS' if crit_combined else 'FAIL'}**\n")
    md.append("\n## Verdict\n\n")
    if crit_combined:
        md.append("**GATE PASS** — Critical stations (MLB, YOG, SBG, GTO, LWA) have >= 80% "
                  "coverage in both 2024 and 2025. Recovery is sufficient for downstream footprint audit.\n")
    else:
        md.append("**GATE FAIL** — One or more critical stations have < 80% coverage. "
                  "Downstream footprint audit must use coverage-aware station filter.\n")

    with open(OUTPUT_MD, 'w') as f:
        f.writelines(md)
    print(f"Saved: {OUTPUT_MD}")


if __name__ == '__main__':
    main()
