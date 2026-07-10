#!/usr/bin/env python3
"""
CR1D-5 — Footprint Audit 2024+2025
For each event in the catalog within 2024-2025, determine if it falls
within the 300 km footprint of any of the recovered stations.

Output:
  - footprint_2024_2025_event_level.csv
  - footprint_2024_2025_summary.json
  - CR1D_5_FOOTPRINT_AUDIT.md

Per event:
  - event_id, datetime, Mw, lat, lon, depth
  - nearest_station, distance_km, in_footprint

Per period (2024, 2025, combined):
  - total events (M>=4.5)
  - events in footprint
  - footprint_rate
  - per-station contribution

Gate:
  - footprint_rate >= 25% to validate CR1C-1.1 projection (31.5%)
"""

import os
import json
import csv
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATALOG_PATH = os.path.join(BASE_DIR, 'intial', 'earthquake_catalog_2018_2025_merged.csv')
COVERAGE_2024 = os.path.join(BASE_DIR, 'station_year_coverage_2024.json')
COVERAGE_2024_2025 = os.path.join(BASE_DIR, 'coverage_2024_2025_summary.json')

OUTPUT_CSV = os.path.join(BASE_DIR, 'footprint_2024_2025_event_level.csv')
OUTPUT_JSON = os.path.join(BASE_DIR, 'footprint_2024_2025_summary.json')
OUTPUT_MD = os.path.join(BASE_DIR, 'CR1D_5_FOOTPRINT_AUDIT.md')

# ═══════════════════════════════════════════════════
# STATION COORDINATES
# ═══════════════════════════════════════════════════
STATION_COORDS = {
    'SCN': (-6.18, 106.84),   # Cibinong, West Java
    'MLB': (-8.63, 115.52),   # Malombok, Bali
    'YOG': (-7.79, 110.37),   # Yogyakarta
    'SBG': (-3.67, 128.17),   # Saparua, Maluku
    'ALR': (-8.53, 124.43),   # Atambua, Timor
    'CLP': (-7.74, 109.00),   # Cilacap, Central Java
    'GTO': (-6.59, 110.21),   # Grobogan, Central Java
    'KPY': (-3.35, 114.59),   # Kayu Tangi, South Kalimantan
    'LUT': (-9.71, 124.27),   # Lautem, Timor-Leste border
    'LWA': (-8.26, 122.97),   # Lewoleba, East Nusa Tenggara
}

FOOTPRINT_RADIUS_KM = 300
MAGNITUDE_THRESHOLD = 4.5
CR1C_11_PROJECTION = 31.5  # %


def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine distance in km."""
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))


def get_active_stations():
    """Get list of stations with PASS/WARN coverage. Prefer combined 2024+2025 audit."""
    if os.path.exists(COVERAGE_2024_2025):
        with open(COVERAGE_2024_2025) as f:
            cov = json.load(f)
        active = []
        for s, info in cov.get('combined_2024_2025', {}).items():
            if info['status'] in ('PASS', 'WARN'):
                active.append(s)
        if active:
            return active, 'coverage_2024_2025_summary.json'
    if os.path.exists(COVERAGE_2024):
        with open(COVERAGE_2024) as f:
            cov = json.load(f)
        active = [s for s, info in cov['stations'].items() if info['status'] in ('PASS', 'WARN')]
        if active:
            return active, 'station_year_coverage_2024.json'
    return list(STATION_COORDS.keys()), 'all_stations_no_audit'


def compute_footprint(df, active_stations, period_name):
    """Compute footprint for a subset of catalog."""
    details = []
    for _, row in df.iterrows():
        ev_lat = row['Latitude']
        ev_lon = row['Longitude']
        ev_mag = row['Magnitude']
        ev_time = row['datetime']
        ev_depth = row.get('Depth', np.nan)
        ev_id = row.get('event_id', ev_time.strftime('%Y%m%d%H%M%S') if pd.notna(ev_time) else 'unknown')

        min_distance = float('inf')
        nearest_station = None
        per_station_dist = {}
        for station in active_stations:
            if station not in STATION_COORDS:
                continue
            stn_lat, stn_lon = STATION_COORDS[station]
            dist = haversine_km(ev_lat, ev_lon, stn_lat, stn_lon)
            per_station_dist[station] = round(dist, 1)
            if dist < min_distance:
                min_distance = dist
                nearest_station = station

        in_footprint = min_distance <= FOOTPRINT_RADIUS_KM
        details.append({
            'event_id': str(ev_id),
            'datetime': ev_time.strftime('%Y-%m-%d %H:%M') if pd.notna(ev_time) else 'unknown',
            'period': period_name,
            'latitude': round(ev_lat, 4),
            'longitude': round(ev_lon, 4),
            'magnitude': round(ev_mag, 2),
            'depth_km': round(ev_depth, 1) if pd.notna(ev_depth) else None,
            'nearest_station': nearest_station,
            'distance_km': round(min_distance, 1),
            'in_footprint': in_footprint,
            'per_station_distances_km': per_station_dist
        })
    return details


def summarize(details, period_name):
    """Summarize footprint for a period."""
    total = len(details)
    in_fp = sum(1 for d in details if d['in_footprint'])
    rate = in_fp / total * 100 if total > 0 else 0
    distances = [d['distance_km'] for d in details]
    per_station = defaultdict(int)
    for d in details:
        if d['in_footprint']:
            per_station[d['nearest_station']] += 1
    return {
        'period': period_name,
        'total_events': total,
        'events_in_footprint': in_fp,
        'footprint_rate_pct': round(rate, 2),
        'min_distance_km': round(float(np.min(distances)), 1) if distances else None,
        'max_distance_km': round(float(np.max(distances)), 1) if distances else None,
        'median_distance_km': round(float(np.median(distances)), 1) if distances else None,
        'mean_distance_km': round(float(np.mean(distances)), 1) if distances else None,
        'per_station_contribution': dict(per_station)
    }


def main():
    print("=" * 70)
    print("CR1D-5 — Footprint Audit 2024 + 2025")
    print("=" * 70)

    # Resolve active stations
    active_stations, audit_source = get_active_stations()
    print(f"\nActive stations ({len(active_stations)}): {active_stations}")
    print(f"Source: {audit_source}")

    # Load catalog
    print(f"\nLoading catalog: {CATALOG_PATH}")
    df = pd.read_csv(CATALOG_PATH)
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df['year'] = df['datetime'].dt.year

    # Filter M>=4.5
    df_m = df[df['Magnitude'] >= MAGNITUDE_THRESHOLD].copy()
    print(f"Total events M>={MAGNITUDE_THRESHOLD}: {len(df_m)}")

    df_2024 = df_m[df_m['year'] == 2024].copy()
    df_2025 = df_m[df_m['year'] == 2025].copy()
    df_combined = pd.concat([df_2024, df_2025]).copy()
    print(f"  2024: {len(df_2024)}")
    print(f"  2025: {len(df_2025)}")

    # Compute footprint
    print("\n[2024]")
    details_2024 = compute_footprint(df_2024, active_stations, '2024')
    s_2024 = summarize(details_2024, '2024')
    print(f"  Events: {s_2024['total_events']}, "
          f"In footprint: {s_2024['events_in_footprint']}, "
          f"Rate: {s_2024['footprint_rate_pct']:.1f}%")

    print("\n[2025]")
    details_2025 = compute_footprint(df_2025, active_stations, '2025')
    s_2025 = summarize(details_2025, '2025')
    print(f"  Events: {s_2025['total_events']}, "
          f"In footprint: {s_2025['events_in_footprint']}, "
          f"Rate: {s_2025['footprint_rate_pct']:.1f}%")

    print("\n[COMBINED 2024+2025]")
    details_combined = compute_footprint(df_combined, active_stations, '2024_2025')
    s_combined = summarize(details_combined, '2024_2025')
    print(f"  Events: {s_combined['total_events']}, "
          f"In footprint: {s_combined['events_in_footprint']}, "
          f"Rate: {s_combined['footprint_rate_pct']:.1f}%")

    # Verdict
    actual = s_combined['footprint_rate_pct']
    diff = actual - CR1C_11_PROJECTION
    if actual >= 25:
        verdict = "VALIDATED — combined footprint >= 25% (above CR1C-1.1 floor)"
    elif actual >= 15:
        verdict = "PARTIALLY VALIDATED — combined below projection but above 15%"
    else:
        verdict = "NOT VALIDATED — combined below 15%"

    print(f"\nCR1C-1.1 projection: {CR1C_11_PROJECTION}%")
    print(f"Actual combined:    {actual:.1f}%")
    print(f"Difference:         {diff:+.1f}%")
    print(f"Verdict:            {verdict}")

    # Save JSON
    out_json = {
        'audit_date': pd.Timestamp.now().isoformat(),
        'magnitude_threshold': MAGNITUDE_THRESHOLD,
        'footprint_radius_km': FOOTPRINT_RADIUS_KM,
        'active_stations': active_stations,
        'station_source': audit_source,
        'cr1c_1_1_projection_pct': CR1C_11_PROJECTION,
        '2024': s_2024,
        '2025': s_2025,
        'combined_2024_2025': s_combined,
        'difference_pct': round(diff, 2),
        'verdict': verdict
    }
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved: {OUTPUT_JSON}")

    # Save CSV (event-level)
    all_details = details_2024 + details_2025
    fieldnames = ['event_id', 'datetime', 'period', 'latitude', 'longitude',
                  'magnitude', 'depth_km', 'nearest_station', 'distance_km',
                  'in_footprint']
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for d in all_details:
            row = {k: d[k] for k in fieldnames}
            w.writerow(row)
    print(f"Saved: {OUTPUT_CSV}")

    # Save Markdown
    md = []
    md.append("# CR1D-5 — Footprint Audit 2024 + 2025\n\n")
    md.append(f"**Audit date:** {pd.Timestamp.now().isoformat()}\n\n")
    md.append(f"**Footprint radius:** {FOOTPRINT_RADIUS_KM} km\n\n")
    md.append(f"**Magnitude threshold:** M >= {MAGNITUDE_THRESHOLD}\n\n")
    md.append(f"**Active stations ({len(active_stations)}):** {', '.join(active_stations)}\n\n")
    md.append(f"**Source:** `{audit_source}`\n\n")
    md.append("## 2024 Footprint\n\n")
    md.append(f"- Events (M>={MAGNITUDE_THRESHOLD}): **{s_2024['total_events']}**\n")
    md.append(f"- Events in footprint: **{s_2024['events_in_footprint']}**\n")
    md.append(f"- Footprint rate: **{s_2024['footprint_rate_pct']:.1f}%**\n")
    md.append(f"- Median distance: {s_2024['median_distance_km']:.0f} km\n")
    md.append(f"- Mean distance: {s_2024['mean_distance_km']:.0f} km\n\n")
    md.append("## 2025 Footprint\n\n")
    md.append(f"- Events (M>={MAGNITUDE_THRESHOLD}): **{s_2025['total_events']}**\n")
    md.append(f"- Events in footprint: **{s_2025['events_in_footprint']}**\n")
    md.append(f"- Footprint rate: **{s_2025['footprint_rate_pct']:.1f}%**\n")
    md.append(f"- Median distance: {s_2025['median_distance_km']:.0f} km\n")
    md.append(f"- Mean distance: {s_2025['mean_distance_km']:.0f} km\n\n")
    md.append("## Combined 2024 + 2025\n\n")
    md.append(f"- Total events: **{s_combined['total_events']}**\n")
    md.append(f"- Events in footprint: **{s_combined['events_in_footprint']}**\n")
    md.append(f"- Footprint rate: **{s_combined['footprint_rate_pct']:.1f}%**\n\n")
    md.append("## Comparison with CR1C-1.1\n\n")
    md.append(f"- CR1C-1.1 projection: **{CR1C_11_PROJECTION}%**\n")
    md.append(f"- Actual combined: **{actual:.1f}%**\n")
    md.append(f"- Difference: **{diff:+.1f}%**\n\n")
    md.append("## Verdict\n\n")
    md.append(f"**{verdict}**\n\n")
    md.append("## Per-station Contribution (combined)\n\n")
    md.append("| Station | Events |\n|---------|-------:|\n")
    for s, c in sorted(s_combined['per_station_contribution'].items(), key=lambda x: -x[1]):
        md.append(f"| {s} | {c} |\n")
    with open(OUTPUT_MD, 'w') as f:
        f.writelines(md)
    print(f"Saved: {OUTPUT_MD}")


if __name__ == '__main__':
    main()
