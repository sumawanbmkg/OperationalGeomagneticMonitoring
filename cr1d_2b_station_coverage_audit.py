#!/usr/bin/env python3
"""
CR1D-2B — Station Coverage Audit
After CR1D-2A completes, audit which stations have sufficient coverage.

Output: station_year_coverage_2024.json
Target: coverage_ratio >= 0.80 for at least MLB, YOG, SBG, GTO, LWA
"""

import os
import json
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECOVERED_DIR = os.path.join(BASE_DIR, 'recovered', '2024_full')
OUTPUT_FILE = os.path.join(BASE_DIR, 'station_year_coverage_2024.json')

STATIONS = ['SCN', 'MLB', 'YOG', 'SBG', 'ALR', 'CLP', 'GTO', 'KPY', 'LUT', 'LWA']
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 12, 31)

def main():
    """Audit station coverage from recovered .npz files."""
    total_days = (END_DATE - START_DATE).days + 1
    
    results = {}
    
    for station in STATIONS:
        recovered_days = 0
        total_samples = 0
        coverage_values = []
        missing_days = []
        daily_stats = []
        
        current_date = START_DATE
        while current_date <= END_DATE:
            date_folder = current_date.strftime('%Y%m%d')
            filename = f"{station}_{date_folder}.npz"
            filepath = os.path.join(RECOVERED_DIR, filename)
            
            if os.path.exists(filepath):
                try:
                    data = np.load(filepath, allow_pickle=True)
                    hcomp = data['Hcomp']
                    valid = int(np.sum(~np.isnan(hcomp)))
                    coverage_pct = valid / 86400 * 100
                    
                    recovered_days += 1
                    total_samples += valid
                    coverage_values.append(coverage_pct)
                    daily_stats.append({
                        'date': current_date.strftime('%Y-%m-%d'),
                        'valid_samples': valid,
                        'coverage_pct': round(coverage_pct, 1)
                    })
                except Exception as e:
                    missing_days.append(current_date.strftime('%Y-%m-%d'))
            else:
                missing_days.append(current_date.strftime('%Y-%m-%d'))
            
            current_date += timedelta(days=1)
        
        coverage_ratio = recovered_days / total_days if total_days > 0 else 0
        avg_daily_coverage = np.mean(coverage_values) if coverage_values else 0
        
        # Find first/last dates
        first_date = None
        last_date = None
        if coverage_values:
            # Walk through dates again to find first/last
            current_date = START_DATE
            while current_date <= END_DATE:
                date_folder = current_date.strftime('%Y%m%d')
                if os.path.exists(os.path.join(RECOVERED_DIR, f"{station}_{date_folder}.npz")):
                    if first_date is None:
                        first_date = current_date.strftime('%Y-%m-%d')
                    last_date = current_date.strftime('%Y-%m-%d')
                current_date += timedelta(days=1)
        
        results[station] = {
            'expected_days': total_days,
            'recovered_days': recovered_days,
            'coverage_ratio': round(coverage_ratio, 4),
            'avg_daily_coverage_pct': round(float(avg_daily_coverage), 1),
            'total_valid_samples': total_samples,
            'first_date': first_date,
            'last_date': last_date,
            'missing_days_count': len(missing_days),
            'status': 'PASS' if coverage_ratio >= 0.80 else 'WARN' if coverage_ratio >= 0.50 else 'FAIL'
        }
        
        print(f"{station}: {recovered_days}/{total_days} days "
              f"({coverage_ratio*100:.1f}%) | "
              f"Avg daily: {avg_daily_coverage:.1f}% | "
              f"{results[station]['status']}")
    
    # Summary
    print("\n" + "=" * 60)
    print("COVERAGE AUDIT SUMMARY")
    print("=" * 60)
    
    pass_count = sum(1 for s in results.values() if s['status'] == 'PASS')
    warn_count = sum(1 for s in results.values() if s['status'] == 'WARN')
    fail_count = sum(1 for s in results.values() if s['status'] == 'FAIL')
    
    print(f"PASS (>=80%): {pass_count}")
    print(f"WARN (50-80%): {warn_count}")
    print(f"FAIL (<50%): {fail_count}")
    
    # Check critical stations
    critical = ['MLB', 'YOG', 'SBG', 'GTO', 'LWA']
    critical_pass = all(results.get(s, {}).get('status') == 'PASS' for s in critical)
    print(f"\nCritical stations (MLB/YOG/SBG/GTO/LWA) all PASS: {critical_pass}")
    
    # Save
    output = {
        'audit_date': datetime.now().isoformat(),
        'period': f"2024-01-01 to 2024-12-31",
        'total_days': total_days,
        'stations': results,
        'summary': {
            'pass': pass_count,
            'warn': warn_count,
            'fail': fail_count,
            'critical_all_pass': critical_pass
        }
    }
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nSaved to: {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
