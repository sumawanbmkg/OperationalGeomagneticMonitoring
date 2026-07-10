#!/usr/bin/env python3
"""
CR1D-2C — Footprint Validation
Validate the 31.5% footprint rate from CR1C-1.1 using actual recovered 2024 data.

Approach:
1. Load authoritative earthquake catalog (2024 events only, M>=4.5)
2. Calculate distance from each event to nearest station in the 10-station network
3. Apply 300km footprint radius
4. Compute actual footprint rate
5. Compare with CR1C-1.1 projection

Output: actual_2024_footprint_rate
Target: footprint >= 25% to validate CR1C-1.1
"""

import os
import json
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATALOG_PATH = os.path.join(BASE_DIR, 'intial', 'earthquake_catalog_2018_2025_merged.csv')
COVERAGE_FILE = os.path.join(BASE_DIR, 'station_year_coverage_2024.json')
OUTPUT_FILE = os.path.join(BASE_DIR, 'actual_2024_footprint_rate.json')

# ═══════════════════════════════════════════════════
# STATION COORDINATES (approximate BMKG station locations)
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

FOOTPRINT_RADIUS_KM = 300  # 300km radius per H2.6

def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate distance between two points on Earth in km."""
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))

def main():
    """Compute actual footprint rate for 2024 using recovered station network."""
    
    # Load earthquake catalog
    print("Loading earthquake catalog...")
    df = pd.read_csv(CATALOG_PATH)
    
    # Filter 2024 events, M>=4.5
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df_2024 = df[(df['datetime'].dt.year == 2024) & (df['Magnitude'] >= 4.5)].copy()
    print(f"2024 M>=4.5 events in catalog: {len(df_2024)}")
    
    if len(df_2024) == 0:
        print("ERROR: No 2024 M>=4.5 events found in catalog")
        return
    
    # Load coverage data if available
    active_stations = list(STATION_COORDS.keys())
    if os.path.exists(COVERAGE_FILE):
        with open(COVERAGE_FILE) as f:
            coverage = json.load(f)
        # Filter to stations with sufficient coverage
        active_stations = [
            s for s, info in coverage['stations'].items()
            if info['status'] in ('PASS', 'WARN')
        ]
        print(f"Active stations (from coverage audit): {active_stations}")
    else:
        print(f"No coverage audit found. Using all {len(active_stations)} stations")
    
    # Calculate footprint
    footprint_count = 0
    event_details = []
    
    for _, row in df_2024.iterrows():
        ev_lat = row['Latitude']
        ev_lon = row['Longitude']
        ev_mag = row['Magnitude']
        ev_time = row['datetime']
        ev_id = row.get('event_id', ev_time.strftime('%Y%m%d%H%M%S') if pd.notna(ev_time) else 'unknown')
        
        min_distance = float('inf')
        nearest_station = None
        
        for station in active_stations:
            if station not in STATION_COORDS:
                continue
            stn_lat, stn_lon = STATION_COORDS[station]
            dist = haversine_km(ev_lat, ev_lon, stn_lat, stn_lon)
            if dist < min_distance:
                min_distance = dist
                nearest_station = station
        
        in_footprint = min_distance <= FOOTPRINT_RADIUS_KM
        if in_footprint:
            footprint_count += 1
        
        event_details.append({
            'event_id': str(ev_id),
            'date': ev_time.strftime('%Y-%m-%d %H:%M') if pd.notna(ev_time) else 'unknown',
            'latitude': ev_lat,
            'longitude': ev_lon,
            'magnitude': ev_mag,
            'nearest_station': nearest_station,
            'distance_km': round(min_distance, 1),
            'in_footprint': in_footprint
        })
    
    total_events = len(df_2024)
    footprint_rate = footprint_count / total_events * 100 if total_events > 0 else 0
    
    # Summary
    print("\n" + "=" * 60)
    print("CR1D-2C — FOOTPRINT VALIDATION")
    print("=" * 60)
    print(f"2024 M>=4.5 events: {total_events}")
    print(f"Events in 300km footprint: {footprint_count}")
    print(f"Actual footprint rate: {footprint_rate:.1f}%")
    print(f"CR1C-1.1 projected: 31.5%")
    print(f"Difference: {footprint_rate - 31.5:+.1f}%")
    
    if footprint_rate >= 25:
        verdict = "VALIDATED — CR1C-1.1 projection confirmed"
    elif footprint_rate >= 15:
        verdict = "PARTIALLY VALIDATED — lower than projected but still viable"
    else:
        verdict = "NOT VALIDATED — CR1C-1.1 was too optimistic"
    
    print(f"\nVerdict: {verdict}")
    
    # Distance distribution
    distances = [e['distance_km'] for e in event_details]
    print(f"\nDistance stats:")
    print(f"  Min: {min(distances):.0f} km")
    print(f"  Max: {max(distances):.0f} km")
    print(f"  Median: {np.median(distances):.0f} km")
    print(f"  Mean: {np.mean(distances):.0f} km")
    
    # Per-station contribution
    station_counts = {}
    for e in event_details:
        if e['in_footprint']:
            s = e['nearest_station']
            station_counts[s] = station_counts.get(s, 0) + 1
    
    print(f"\nStation contribution to footprint:")
    for s, c in sorted(station_counts.items(), key=lambda x: -x[1]):
        print(f"  {s}: {c} events")
    
    # Save
    output = {
        'audit_date': pd.Timestamp.now().isoformat(),
        'period': '2024',
        'magnitude_threshold': 4.5,
        'footprint_radius_km': FOOTPRINT_RADIUS_KM,
        'active_stations': active_stations,
        'total_events': total_events,
        'events_in_footprint': footprint_count,
        'actual_footprint_rate': round(footprint_rate, 1),
        'projected_footprint_rate': 31.5,
        'difference_pct': round(footprint_rate - 31.5, 1),
        'verdict': verdict,
        'station_contributions': station_counts,
        'events': event_details
    }
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nSaved to: {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
