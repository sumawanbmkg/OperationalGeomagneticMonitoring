#!/usr/bin/env python3
"""
CR1D-8 — Data Availability Matrix: 2024+2025
Generate a comprehensive availability matrix showing which station-day combinations
exist and which are missing. Output as CSV + JSON summary.

Output:
  - availability_matrix_2024_2025.csv  (station x date, cell = OK/MISSING/ERROR)
  - availability_matrix_2024_2025.json (summary stats per station, per month)
  - CR1D_8_AVAILABILITY_MATRIX.md

Useful for:
  - Identifying systematic gaps (e.g., SBG missing mid-March)
  - Planning downstream analysis that requires continuous coverage
  - Validating which station pairs can be compared on any given date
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

OUTPUT_CSV = os.path.join(BASE_DIR, 'availability_matrix_2024_2025.csv')
OUTPUT_JSON = os.path.join(BASE_DIR, 'availability_matrix_2024_2025.json')
OUTPUT_MD = os.path.join(BASE_DIR, 'CR1D_8_AVAILABILITY_MATRIX.md')

STATIONS = ['SCN', 'MLB', 'YOG', 'SBG', 'ALR', 'CLP', 'GTO', 'KPY', 'LUT', 'LWA']

START_2024 = datetime(2024, 1, 1)
END_2024 = datetime(2024, 12, 31)
START_2025 = datetime(2025, 1, 1)
END_2025 = datetime(2025, 12, 31)


def get_status(station, date, recovered_dir, progress_marks=None):
    """Check if a station-day file exists and is valid."""
    date_folder = date.strftime('%Y%m%d')
    date_str = date.strftime('%Y-%m-%d')
    filename = f"{station}_{date_folder}.npz"
    filepath = os.path.join(recovered_dir, filename)

    if os.path.exists(filepath):
        try:
            data = np.load(filepath, allow_pickle=True)
            hcomp = data['Hcomp']
            if len(hcomp) >= 86000:  # Reasonable minimum
                return 'OK'
            else:
                return f'SHORT({len(hcomp)})'
        except Exception as e:
            return 'ERROR'
    else:
        return 'MISSING'


def main():
    print("=" * 70)
    print("CR1D-8 — Data Availability Matrix 2024 + 2025")
    print("=" * 70)

    # Load 2025 progress marks if available
    progress_2025 = None
    if os.path.exists(PROGRESS_2025):
        with open(PROGRESS_2025) as f:
            progress_2025 = json.load(f).get('completed', {})

    # Build matrix for 2024
    print("\n[2024]")
    dates_2024 = []
    cur = START_2024
    while cur <= END_2024:
        dates_2024.append(cur)
        cur += timedelta(days=1)

    matrix_2024 = {}
    for s in STATIONS:
        matrix_2024[s] = {}
        ok_count = 0
        for d in dates_2024:
            status = get_status(s, d, RECOVERED_2024)
            matrix_2024[s][d.strftime('%Y-%m-%d')] = status
            if status == 'OK':
                ok_count += 1
        print(f"  {s}: {ok_count}/{len(dates_2024)} OK")

    # Build matrix for 2025
    print("\n[2025]")
    dates_2025 = []
    cur = START_2025
    while cur <= END_2025:
        dates_2025.append(cur)
        cur += timedelta(days=1)

    matrix_2025 = {}
    for s in STATIONS:
        matrix_2025[s] = {}
        ok_count = 0
        for d in dates_2025:
            status = get_status(s, d, RECOVERED_2025)
            matrix_2025[s][d.strftime('%Y-%m-%d')] = status
            if status == 'OK':
                ok_count += 1
        print(f"  {s}: {ok_count}/{len(dates_2025)} OK")

    # Per-month summary for both years
    monthly_summary = {}
    for year, dates, matrix in [(2024, dates_2024, matrix_2024),
                                 (2025, dates_2025, matrix_2025)]:
        monthly_summary[year] = {}
        # Group by month
        months = defaultdict(lambda: defaultdict(int))
        for s in STATIONS:
            for d in dates:
                m = d.month
                if matrix[s][d.strftime('%Y-%m-%d')] == 'OK':
                    months[m][s] += 1
        for m in range(1, 13):
            monthly_summary[year][m] = {}
            days_in_month = 31 if m in (1,3,5,7,8,10,12) else 30 if m in (4,6,9,11) else 28
            for s in STATIONS:
                monthly_summary[year][m][s] = {
                    'ok_days': months[m].get(s, 0),
                    'total_days': days_in_month,
                    'coverage_pct': round(months[m].get(s, 0) / days_in_month * 100, 1)
                }

    # Pair availability: how many dates have BOTH stations OK
    pair_counts = {}
    for i, s1 in enumerate(STATIONS):
        for s2 in STATIONS[i+1:]:
            both_2024 = sum(1 for d in dates_2024
                          if matrix_2024[s1][d.strftime('%Y-%m-%d')] == 'OK'
                          and matrix_2024[s2][d.strftime('%Y-%m-%d')] == 'OK')
            both_2025 = sum(1 for d in dates_2025
                          if matrix_2025[s1][d.strftime('%Y-%m-%d')] == 'OK'
                          and matrix_2025[s2][d.strftime('%Y-%m-%d')] == 'OK')
            pair_counts[f"{s1}-{s2}"] = {'2024': both_2024, '2025': both_2025}

    # Save CSV
    print("\nSaving matrix CSV...")
    all_dates = dates_2024 + dates_2025
    all_matrix = {}
    for s in STATIONS:
        all_matrix[s] = {}
        all_matrix[s].update(matrix_2024[s])
        all_matrix[s].update(matrix_2025[s])

    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        header = ['date'] + STATIONS + ['stations_ok']
        w.writerow(header)
        for d in all_dates:
            ds = d.strftime('%Y-%m-%d')
            row = [ds]
            ok_count = 0
            for s in STATIONS:
                status = all_matrix[s].get(ds, 'UNKNOWN')
                row.append(status)
                if status == 'OK':
                    ok_count += 1
            row.append(ok_count)
            w.writerow(row)
    print(f"Saved: {OUTPUT_CSV}")

    # Save JSON
    output = {
        'audit_date': datetime.now().isoformat(),
        'stations': STATIONS,
        'date_range': '2024-01-01 to 2025-12-31',
        'total_dates': len(all_dates),
        'monthly_summary_2024': monthly_summary.get(2024, {}),
        'monthly_summary_2025': monthly_summary.get(2025, {}),
        'pair_availability': pair_counts,
        'per_station_total': {}
    }
    for s in STATIONS:
        ok_2024 = sum(1 for d in dates_2024 if matrix_2024[s][d.strftime('%Y-%m-%d')] == 'OK')
        ok_2025 = sum(1 for d in dates_2025 if matrix_2025[s][d.strftime('%Y-%m-%d')] == 'OK')
        output['per_station_total'][s] = {
            '2024_ok': ok_2024,
            '2025_ok': ok_2025,
            'total_ok': ok_2024 + ok_2025
        }
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"Saved: {OUTPUT_JSON}")

    # Save Markdown
    md = []
    md.append("# CR1D-8 — Data Availability Matrix 2024 + 2025\n\n")
    md.append(f"**Audit date:** {datetime.now().isoformat()}\n\n")
    md.append(f"**Total dates:** {len(all_dates)}\n\n")
    md.append("## Per-station Total OK Days\n\n")
    md.append("| Station | 2024 OK | 2025 OK | Total OK |\n")
    md.append("|---------|--------:|--------:|---------:|\n")
    for s in STATIONS:
        t = output['per_station_total'][s]
        md.append(f"| {s} | {t['2024_ok']} | {t['2025_ok']} | {t['total_ok']} |\n")
    md.append("\n## Monthly Coverage Heatmap (% of month with OK data)\n\n")
    md.append("| Month | " + " | ".join(STATIONS) + " |\n")
    md.append("|-------|" + "|".join(["-----:" for _ in STATIONS]) + "|\n")
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    md.append("**2024:**\n\n")
    for m in range(1, 13):
        vals = [f"{monthly_summary[2024][m][s]['coverage_pct']}%" for s in STATIONS]
        md.append(f"| {month_names[m-1]} | " + " | ".join(vals) + " |\n")
    md.append("\n**2025:**\n\n")
    for m in range(1, 13):
        vals = [f"{monthly_summary[2025][m][s]['coverage_pct']}%" for s in STATIONS]
        md.append(f"| {month_names[m-1]} | " + " | ".join(vals) + " |\n")

    # Top pairs
    md.append("\n## Top Station Pairs (simultaneous coverage days)\n\n")
    md.append("| Pair | 2024 | 2025 |\n")
    md.append("|------|-----:|-----:|\n")
    sorted_pairs = sorted(pair_counts.items(), key=lambda x: -(x[1]['2024'] + x[1]['2025']))
    for pair, counts in sorted_pairs[:15]:
        md.append(f"| {pair} | {counts['2024']} | {counts['2025']} |\n")

    with open(OUTPUT_MD, 'w') as f:
        f.writelines(md)
    print(f"Saved: {OUTPUT_MD}")


if __name__ == '__main__':
    main()
