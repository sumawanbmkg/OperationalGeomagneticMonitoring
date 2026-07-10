#!/usr/bin/env python3
"""
Gate B Event Alignment Audit
Verify geomagnetic event alignment with ULF windows:
- For each paired event, check coverage at T-14, T-7, T-3, T-1 windows
- Calculate percentage of stations with data at each window offset
- Flag usable if T-14 → T0 coverage ≥ 80% (continuous coverage requirement)

Outputs:
- gate_b_alignment_detail.csv: per-event coverage metrics
- gate_b_alignment_audit.json: summary statistics
- GATEB_EVENT_ALIGNMENT_REPORT.md: human-readable report
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import math

# ============================================================
# CONFIGURATION
# ============================================================
PROJECT_ROOT = r"D:\multi\scalogramv3"
H3A_DETAIL_PATH = os.path.join(PROJECT_ROOT, "h3a_paired_event_detail.csv")
STATION_COORDS_PATH = os.path.join(PROJECT_ROOT, "..", "intial", "lokasi_stasiun.csv")
ULF1_META_PATH = os.path.join(PROJECT_ROOT, "debug", "mag_v2b_swa", "ulf1", "ulf1_window_meta_historical.csv")
OUTPUT_DIR = PROJECT_ROOT
RADIUS_KM = 300  # same as H3A
T_LAG_DAYS = 14  # T-14 to T0

# Gate B threshold: require >=80% coverage across T-14..T0
GATE_B_COVERAGE_THRESHOLD = 80.0

# Window offsets to check (in days before event)
WINDOW_OFFSETS = [14, 7, 3, 1]  # T-14, T-7, T-3, T-1

# Output paths
OUT_CSV = os.path.join(OUTPUT_DIR, "gate_b_alignment_detail.csv")
OUT_JSON = os.path.join(OUTPUT_DIR, "gate_b_alignment_audit.json")
OUT_REPORT = os.path.join(OUTPUT_DIR, "GATEB_EVENT_ALIGNMENT_REPORT.md")

# Haversine distance calculation
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def main():
    print("=" * 70)
    print("GATE B EVENT ALIGNMENT AUDIT")
    print("=" * 70)
    
    # Load station coordinates
    print("\n[1/5] Loading station coordinates...")
    stn_df = pd.read_csv(STATION_COORDS_PATH, sep=';')
    # Clean column names (remove special chars if any)
    stn_df.columns = stn_df.columns.str.strip()
    # Handle encoding issues in latitude/longitude if needed
    stn_df['Latitude'] = pd.to_numeric(stn_df['Latitude'].astype(str).str.replace('�', ''), errors='coerce')
    stn_df['Longitude'] = pd.to_numeric(stn_df['Longitude'].astype(str).str.replace('�', ''), errors='coerce')
    stn_coords = dict(zip(stn_df['Kode Stasiun'], zip(stn_df['Latitude'], stn_df['Longitude'])))
    print(f"  Loaded {len(stn_coords)} stations")
    
    # Load H3A paired events (only paired ones)
    print("\n[2/5] Loading H3A paired events...")
    h3a_df = pd.read_csv(H3A_DETAIL_PATH)
    paired_df = h3a_df[h3a_df['is_paired'] == True].copy()
    paired_df['event_date'] = pd.to_datetime(paired_df['event_date'])
    print(f"  Total H3A events: {len(h3a_df)}")
    print(f"  Paired events: {len(paired_df)}")
    
    # Load ULF1 window metadata to know which station-dates have data
    print("\n[3/5] Loading ULF1 window metadata...")
    ulf1_meta = pd.read_csv(ULF1_META_PATH)
    ulf1_meta['date_str'] = ulf1_meta['date'].astype(str)
    ulf1_meta['date_dt'] = pd.to_datetime(ulf1_meta['date_str'], format='%Y%m%d', errors='coerce')
    # Build station -> set of dates with data
    station_dates = {}
    for stn in ulf1_meta['station'].unique():
        stn_data = ulf1_meta[ulf1_meta['station'] == stn]
        dates = set(stn_data['date_dt'].dt.date.dropna())
        station_dates[stn] = dates
    print(f"  ULF1 metadata: {len(ulf1_meta)} windows")
    print(f"  Stations with data: {len(station_dates)}")
    for stn, dates in station_dates.items():
        print(f"    {stn}: {len(dates)} unique dates")
    
    # Effective stations (those with ULF1 data)
    EFFECTIVE_STATIONS = list(station_dates.keys())
    print(f"  Effective stations: {EFFECTIVE_STATIONS}")
    
    # ============================================================
    # GATE B ANALYSIS
    # ============================================================
    print("\n[4/5] Computing Gate B alignment metrics...")
    
    gate_b_results = []
    
    for idx, evt in paired_df.iterrows():
        evt_lat = evt['latitude']
        evt_lon = evt['longitude']
        evt_date = evt['event_date']
        evt_mag = evt['magnitude']
        evt_year = evt['year']
        evt_idx = evt['event_idx']
        
        # Find stations within radius
        nearby_stations = []
        for stn in EFFECTIVE_STATIONS:
            if stn not in stn_coords:
                continue
            slat, slon = stn_coords[stn]
            dist = haversine_km(evt_lat, evt_lon, slat, slon)
            if dist <= RADIUS_KM:
                nearby_stations.append((stn, dist))
        
        # For each nearby station, check coverage at each window offset
        station_window_data = {}
        for stn, dist in nearby_stations:
            avail_dates = station_dates[stn]
            window_coverage = {}
            for offset in WINDOW_OFFSETS:
                # Check specific window: T-offset
                target_date = evt_date - timedelta(days=offset)
                target_date_only = target_date.date()
                has_data = target_date_only in avail_dates
                window_coverage[f'T-{offset}'] = has_data
            station_window_data[stn] = {
                'distance_km': round(dist, 1),
                'windows': window_coverage
            }
        
        # Compute coverage percentages per window offset
        window_coverage_pct = {}
        for offset in WINDOW_OFFSETS:
            key = f'T-{offset}'
            stations_with_data = sum(1 for stn_data in station_window_data.values() 
                                   if stn_data['windows'].get(key, False))
            total_nearby = len(nearby_stations)
            pct = (stations_with_data / total_nearby * 100) if total_nearby > 0 else 0.0
            window_coverage_pct[key] = round(pct, 1)
        
        # Compute continuous coverage T-14 -> T0 (all windows must have data)
        # For each station, check if it has data at ALL window offsets
        stations_full_coverage = 0
        for stn_data in station_window_data.values():
            windows = stn_data['windows']
            # Check if all required windows have data
            if all(windows.get(f'T-{offset}', False) for offset in WINDOW_OFFSETS):
                stations_full_coverage += 1
        
        continuous_coverage_pct = (stations_full_coverage / len(nearby_stations) * 100) if len(nearby_stations) > 0 else 0.0
        
        # Gate B decision: usable if continuous coverage >= threshold
        is_gate_b_pass = continuous_coverage_pct >= GATE_B_COVERAGE_THRESHOLD
        
        gate_b_results.append({
            'event_idx': evt_idx,
            'event_date': str(evt_date.date()),
            'magnitude': evt_mag,
            'year': evt_year,
            'latitude': evt_lat,
            'longitude': evt_lon,
            'n_nearby_stations': len(nearby_stations),
            'nearby_stations_list': ','.join([s[0] for s in nearby_stations]),
            'coverage_T-14_pct': window_coverage_pct['T-14'],
            'coverage_T-7_pct': window_coverage_pct['T-7'],
            'coverage_T-3_pct': window_coverage_pct['T-3'],
            'coverage_T-1_pct': window_coverage_pct['T-1'],
            'continuous_coverage_pct': round(continuous_coverage_pct, 1),
            'is_gate_b_pass': is_gate_b_pass,
            'usable': is_gate_b_pass  # alias for clarity
        })
    
    results_df = pd.DataFrame(gate_b_results)
    
    # ============================================================
    # SUMMARY STATISTICS
    # ============================================================
    print("\n[5/5] Generating summary statistics...")
    
    total_events = len(results_df)
    passed_events = results_df['is_gate_b_pass'].sum()
    pass_rate = (passed_events / total_events * 100) if total_events > 0 else 0.0
    
    # By magnitude
    summary_by_mag = {}
    for mag_thresh in [4.5, 5.0, 5.5]:
        mask = results_df['magnitude'] >= mag_thresh
        n_total = mask.sum()
        n_passed = results_df.loc[mask, 'is_gate_b_pass'].sum()
        rate = (n_passed / n_total * 100) if n_total > 0 else 0.0
        summary_by_mag[f'M>={mag_thresh}'] = {
            'total': int(n_total),
            'passed': int(n_passed),
            'pass_rate_pct': round(rate, 1)
        }
    
    # By year
    summary_by_year = {}
    for yr in sorted(results_df['year'].unique()):
        mask = results_df['year'] == yr
        n_total = mask.sum()
        n_passed = results_df.loc[mask, 'is_gate_b_pass'].sum()
        rate = (n_passed / n_total * 100) if n_total > 0 else 0.0
        summary_by_year[str(yr)] = {
            'total': int(n_total),
            'passed': int(n_passed),
            'pass_rate_pct': round(rate, 1)
        }
    
    # Coverage statistics
    coverage_stats = {
        'T-14': {
            'mean': round(results_df['coverage_T-14_pct'].mean(), 1),
            'median': round(results_df['coverage_T-14_pct'].median(), 1),
            'min': round(results_df['coverage_T-14_pct'].min(), 1),
            'max': round(results_df['coverage_T-14_pct'].max(), 1)
        },
        'T-7': {
            'mean': round(results_df['coverage_T-7_pct'].mean(), 1),
            'median': round(results_df['coverage_T-7_pct'].median(), 1),
            'min': round(results_df['coverage_T-7_pct'].min(), 1),
            'max': round(results_df['coverage_T-7_pct'].max(), 1)
        },
        'T-3': {
            'mean': round(results_df['coverage_T-3_pct'].mean(), 1),
            'median': round(results_df['coverage_T-3_pct'].median(), 1),
            'min': round(results_df['coverage_T-3_pct'].min(), 1),
            'max': round(results_df['coverage_T-3_pct'].max(), 1)
        },
        'T-1': {
            'mean': round(results_df['coverage_T-1_pct'].mean(), 1),
            'median': round(results_df['coverage_T-1_pct'].median(), 1),
            'min': round(results_df['coverage_T-1_pct'].min(), 1),
            'max': round(results_df['coverage_T-1_pct'].max(), 1)
        },
        'continuous': {
            'mean': round(results_df['continuous_coverage_pct'].mean(), 1),
            'median': round(results_df['continuous_coverage_pct'].median(), 1),
            'min': round(results_df['continuous_coverage_pct'].min(), 1),
            'max': round(results_df['continuous_coverage_pct'].max(), 1)
        }
    }
    
    # Prepare output JSON
    audit_output = {
        'audit_name': 'Gate B Event Alignment Audit',
        'timestamp': datetime.now().isoformat(),
        'config': {
            'radius_km': RADIUS_KM,
            't_lag_days': T_LAG_DAYS,
            'effective_stations': EFFECTIVE_STATIONS,
            'gate_b_coverage_threshold': GATE_B_COVERAGE_THRESHOLD,
            'window_offsets_checked': WINDOW_OFFSETS,
            'pairing_criterion': '>=1 station within radius AND continuous T-14→T0 coverage ≥ 80%'
        },
        'summary': {
            'total_events': int(total_events),
            'passed_events': int(passed_events),
            'pass_rate_pct': round(pass_rate, 1)
        },
        'summary_by_magnitude': summary_by_mag,
        'summary_by_year': summary_by_year,
        'coverage_statistics': coverage_stats,
        'gate_b_failures': {
            'count': int(total_events - passed_events),
            'events': results_df[~results_df['is_gate_b_pass']][['event_idx', 'event_date', 'magnitude', 'continuous_coverage_pct']].to_dict('records')
        }
    }
    
    # ============================================================
    # SAVE OUTPUTS
    # ============================================================
    print(f"\nSaving outputs...")
    
    # Save detailed CSV
    detail_cols = ['event_idx', 'event_date', 'magnitude', 'year', 'latitude', 'longitude',
                   'n_nearby_stations', 'nearby_stations_list',
                   'coverage_T-14_pct', 'coverage_T-7_pct', 'coverage_T-3_pct', 'coverage_T-1_pct',
                   'continuous_coverage_pct', 'is_gate_b_pass', 'usable']
    results_df[detail_cols].to_csv(OUT_CSV, index=False)
    print(f"  [OK] Detailed CSV: {OUT_CSV}")
    
    # Save JSON audit
    with open(OUT_JSON, 'w') as f:
        json.dump(audit_output, f, indent=2)
    print(f"  [OK] JSON audit: {OUT_JSON}")
    
    # Generate markdown report
    with open(OUT_REPORT, 'w') as f:
        f.write("# GATE B EVENT ALIGNMENT AUDIT REPORT\n\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("---\n## SUMMARY\n\n")
        f.write(f"- **Total paired events from H3A**: {total_events}\n")
        f.write(f"- **Events passing Gate B**: {passed_events} ({pass_rate:.1f}%)\n")
        f.write(f"- **Events failing Gate B**: {total_events - passed_events} ({100-pass_rate:.1f}%)\n\n")
        
        f.write("---\n## COVERAGE STATISTICS\n\n")
        f.write("| Window | Mean % | Median % | Min % | Max % |\n")
        f.write("|--------|--------|----------|-------|-------|\n")
        for window in ['T-14', 'T-7', 'T-3', 'T-1', 'continuous']:
            stats = coverage_stats[window]
            f.write(f"| {window} | {stats['mean']} | {stats['median']} | {stats['min']} | {stats['max']} |\n")
        f.write("\n")
        
        f.write("---\n## BY MAGNITUDE THRESHOLD\n\n")
        f.write("| Magnitude | Total | Passed | Pass Rate |\n")
        f.write("|-----------|-------|--------|-----------|\n")
        for thresh, stats in summary_by_mag.items():
            f.write(f"| {thresh} | {stats['total']} | {stats['passed']} | {stats['pass_rate_pct']}% |\n")
        f.write("\n")
        
        f.write("---\n## BY YEAR\n\n")
        f.write("| Year | Total | Passed | Pass Rate |\n")
        f.write("|------|-------|--------|-----------|\n")
        for yr, stats in summary_by_year.items():
            f.write(f"| {yr} | {stats['total']} | {stats['passed']} | {stats['pass_rate_pct']}% |\n")
        f.write("\n")
        
        f.write("---\n## GATE B FAILURES ANALYSIS\n\n")
        failures = results_df[~results_df['is_gate_b_pass']]
        if len(failures) > 0:
            f.write(f"**{len(failures)} events failed Gate B** (continuous coverage < {GATE_B_COVERAGE_THRESHOLD}%)\n\n")
            f.write("| Event ID | Date | Magnitude | Continuous Coverage % |\n")
            f.write("|----------|------|-----------|----------------------|\n")
            for _, row in failures.iterrows():
                f.write(f"| {row['event_idx']} | {row['event_date']} | {row['magnitude']} | {row['continuous_coverage_pct']} |\n")
            f.write("\n")
            
            # Show typical failure patterns
            f.write("### Typical Failure Patterns\n\n")
            low_coverage = failures[failures['continuous_coverage_pct'] < 20]
            if len(low_coverage) > 0:
                f.write(f"- **{len(low_coverage)} events** with <20% continuous coverage\n")
            medium_coverage = failures[(failures['continuous_coverage_pct'] >= 20) & (failures['continuous_coverage_pct'] < 50)]
            if len(medium_coverage) > 0:
                f.write(f"- **{len(medium_coverage)} events** with 20-50% continuous coverage\n")
            high_coverage = failures[(failures['continuous_coverage_pct'] >= 50) & (failures['continuous_coverage_pct'] < GATE_B_COVERAGE_THRESHOLD)]
            if len(high_coverage) > 0:
                f.write(f"- **{len(high_coverage)} events** with 50-79% continuous coverage\n")
        else:
             f.write("[OK] **All events passed Gate B!**\n\n")
        
        f.write("---\n## CONCLUSION\n\n")
        if pass_rate >= 80:
             f.write(f"[OK] **GATE B PASS** - {pass_rate:.1f}% of events have sufficient geomagnetic coverage\n")
             f.write("Proceed to H4 Event Aggregation.\n")
        else:
             f.write(f"[WARN]  **GATE B CONDITIONAL** - Only {pass_rate:.1f}% of events meet coverage threshold\n")
             f.write("Consider:\n")
             f.write("1. Lowering coverage threshold for exploratory analysis\n")
             f.write("2. Investigating why specific events/magnitudes/years fail\n")
             f.write("3. Checking if window offset definition needs adjustment\n")
    
    print(f"  [OK] Markdown report: {OUT_REPORT}")
    
    print("\n" + "=" * 70)
    print("GATE B AUDIT COMPLETE")
    print(f"Results: {passed_events}/{total_events} events passed ({pass_rate:.1f}%)")
    print("=" * 70)

if __name__ == "__main__":
    main()
