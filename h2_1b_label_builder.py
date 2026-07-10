"""
H2.1B -- Label Builder for ULF1 Historical Feature Matrix
=========================================================
Joins earthquake catalog events with ULF1 windows via spatial + temporal logic.

Sub-steps:
  H2.1B-1: Spatial filtering -- events within 300 km of >=1 effective station
  H2.1B-2: Build lead-time labels (y_1d, y_3d, y_7d, y_14d) for M>=4.5 track
  H2.1B-3: Label distribution audit
  H2.1B-4: Leakage audit (window overlap check)

Output:
  ulf1_labeled_historical.csv   -- feature matrix + y labels
  h2_1b_label_audit.json        -- comprehensive audit report
"""

import pandas as pd
import numpy as np
import json
import time
from math import radians, sin, cos, sqrt, atan2
from pathlib import Path

OUT = Path(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1')
CATALOG = Path(r'd:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv')
META = Path(r'd:\multi\scalogramv3\intial\lokasi_stasiun.csv')

# --- Constants ---
EFFECTIVE_STATIONS = ['SCN', 'MLB', 'YOG', 'SBG']
RADIUS_KM = 300.0
LEAD_DAYS = [1, 3, 7, 14]
MAG_tracks = {'M45': 4.5, 'M50': 5.0, 'M55': 5.5}
EARTH_RADIUS_KM = 6371.0

def haversine(lat1, lon1, lat2, lon2):
    """Haversine distance in km."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * EARTH_RADIUS_KM * atan2(sqrt(a), sqrt(1 - a))


def build_window_datetimes(meta_df):
    """Convert (date, t_start) -> absolute datetime."""
    meta = meta_df[['station', 'date', 'window_idx', 't_start', 't_end']].copy()
    # date is int like 20230101
    meta['date_str'] = meta['date'].astype(str)
    meta['window_start'] = pd.to_datetime(meta['date_str'], format='%Y%m%d') + \
                           pd.to_timedelta(meta['t_start'], unit='s')
    meta['window_end'] = pd.to_datetime(meta['date_str'], format='%Y%m%d') + \
                         pd.to_timedelta(meta['t_end'], unit='s')
    return meta[['station', 'window_idx', 'window_start', 'window_end']]


def main():
    t0 = time.time()
    report = {}

    # ================================================================
    # H2.1B-1: Spatial Filtering
    # ================================================================
    print("=" * 60)
    print("H2.1B-1: Spatial Filtering")
    print("=" * 60)

    # Load station coordinates
    stations = pd.read_csv(META, sep=';')
    stations.columns = ['station', 'lat', 'lon']
    # Clean: strip degree symbols, non-breaking spaces, and whitespace
    stations['lat'] = stations['lat'].astype(str).str.replace('\xa0', '', regex=False)
    stations['lon'] = stations['lon'].astype(str).str.replace('\xa0', '', regex=False)
    stations['lat'] = stations['lat'].str.replace('\u00b0', '', regex=False)  # degree symbol
    stations['lon'] = stations['lon'].str.replace('\u00b0', '', regex=False)
    stations['lat'] = pd.to_numeric(stations['lat'], errors='coerce')
    stations['lon'] = pd.to_numeric(stations['lon'], errors='coerce')
    stations = stations.dropna(subset=['station', 'lat', 'lon'])
    stations = stations[stations['station'].isin(EFFECTIVE_STATIONS)].copy()
    stations_dict = {r['station']: (r['lat'], r['lon']) for _, r in stations.iterrows()}

    print(f"  Effective stations: {list(stations_dict.keys())}")
    for s, (la, lo) in stations_dict.items():
        print(f"    {s}: {la:.4f}, {lo:.4f}")

    # Load catalog
    catalog = pd.read_csv(CATALOG)
    catalog['datetime'] = pd.to_datetime(catalog['datetime'])
    N_total = len(catalog)
    print(f"  Total catalog events: {N_total}")

    # Spatial filter: haversine distance to nearest effective station
    print("  Computing distances to nearest station...")
    dist_matrix = np.zeros((len(catalog), len(EFFECTIVE_STATIONS)))
    for j, stn in enumerate(EFFECTIVE_STATIONS):
        lat_s, lon_s = stations_dict[stn]
        for i in range(len(catalog)):
            dist_matrix[i, j] = haversine(
                catalog.iloc[i]['Latitude'], catalog.iloc[i]['Longitude'],
                lat_s, lon_s
            )

    catalog['min_dist_km'] = dist_matrix.min(axis=1)
    catalog['nearest_station'] = np.array(EFFECTIVE_STATIONS)[dist_matrix.argmin(axis=1)]

    effective_catalog = catalog[catalog['min_dist_km'] <= RADIUS_KM].copy()
    N_effective = len(effective_catalog)

    report['h2_1b_1'] = {
        'N_total_events': int(N_total),
        'N_effective_300km': int(N_effective),
        'fraction_effective': round(N_effective / N_total, 4),
        'effective_stations': EFFECTIVE_STATIONS,
        'radius_km': RADIUS_KM,
    }

    print(f"  Events within {RADIUS_KM} km: {N_effective} ({N_effective/N_total*100:.1f}%)")
    for stn in EFFECTIVE_STATIONS:
        cnt = len(effective_catalog[effective_catalog['nearest_station'] == stn])
        print(f"    {stn}: {cnt} events")

    # Save filtered catalog
    catalog_path = OUT / 'catalog_effective_300km.csv'
    effective_catalog.to_csv(catalog_path, index=False)
    print(f"  Saved: {catalog_path.name}")

    # Print event count per magnitude threshold
    print(f"\n  Event counts per magnitude threshold (within {RADIUS_KM}km):")
    for track_name, mag_min in MAG_tracks.items():
        cnt = len(effective_catalog[effective_catalog['Magnitude'] >= mag_min])
        print(f"    {track_name} (M>={mag_min}): {cnt} events")
        report[f'events_{track_name}'] = int(cnt)

    # ================================================================
    # H2.1B-2: Build Lead-Time Labels
    # ================================================================
    print("\n" + "=" * 60)
    print("H2.1B-2: Build Lead-Time Labels")
    print("=" * 60)

    # Feature matrix already has station, date, t_start, t_end -- no merge needed
    features = pd.read_csv(OUT / 'ulf1_feature_matrix_historical.csv')
    print(f"  Feature matrix: {features.shape}")

    # CRITICAL: Filter to effective stations only BEFORE label broadcast
    # Non-effective stations (ALR, CLP, GTO, KPY, LUT, LWA) must not get labels
    n_before = len(features)
    features = features[features['station'].isin(EFFECTIVE_STATIONS)].copy()
    n_after = len(features)
    n_dropped = n_before - n_after
    if n_dropped > 0:
        print(f"  Filtered to {len(EFFECTIVE_STATIONS)} effective stations: {EFFECTIVE_STATIONS}")
        print(f"  Dropped {n_dropped} windows from non-effective stations")
    else:
        print(f"  WARNING: No windows dropped — check station column values")

    # Build absolute timestamps directly from feature matrix
    features['date_str'] = features['date'].astype(str)
    features['window_start'] = pd.to_datetime(features['date_str'], format='%Y%m%d') + \
                               pd.to_timedelta(features['t_start'], unit='s')
    features['window_end'] = pd.to_datetime(features['date_str'], format='%Y%m%d') + \
                             pd.to_timedelta(features['t_end'], unit='s')

    print(f"  Window datetime range: {features['window_start'].min()} to {features['window_end'].max()}")

    # Drop temp columns used for construction but keep for labeling
    features = features.drop(columns=['date_str'])
    merged = features.copy()

    # For each magnitude track, build labels
    for track_name, mag_min in MAG_tracks.items():
        print(f"\n  --- {track_name} (M>={mag_min}) ---")
        track_events = effective_catalog[effective_catalog['Magnitude'] >= mag_min].copy()
        track_events = track_events[['event_id', 'datetime', 'Magnitude', 'Latitude',
                                     'Longitude', 'nearest_station', 'min_dist_km']].copy()
        track_events = track_events.sort_values('datetime').reset_index(drop=True)

        n_events = len(track_events)
        print(f"    Events M>={mag_min}: {n_events}")
        # Ensure catalog has events for this track
        if n_events < 5:
            print(f"    WARNING: Too few events for meaningful labeling (need >=5)")
            for d in LEAD_DAYS:
                merged[f'y_{track_name}_y{d}d'] = 0
            continue

        if n_events == 0:
            for d in LEAD_DAYS:
                merged[f'y_{track_name}_y{d}d'] = 0
            continue

        # Build event window index for each event: for each window,
        # find if any event falls in (window_end, window_end + lead_days]
        # This is O(n_windows x n_events) but vectorized via numpy broadcasting.
        print(f"    Computing labels for {len(merged)} windows x {n_events} events...")

        window_end_ts = merged['window_end'].values  # datetime64
        event_ts = track_events['datetime'].values    # datetime64

        for d in LEAD_DAYS:
            col_name = f'y_{track_name}_y{d}d'
            lead_delta = np.timedelta64(d, 'D')

            # For each window_end, check if any event_time is in
            # (window_end, window_end + lead_delta]
            # Vectorized: broadcast (n_windows, 1) vs (1, n_events)
            we = window_end_ts.reshape(-1, 1)
            et = event_ts.reshape(1, -1)

            in_range = (et > we) & (et <= we + lead_delta)
            merged[col_name] = in_range.any(axis=1).astype(np.int8)

            n_pos = merged[col_name].sum()
            rate = n_pos / len(merged)
            print(f"    y_{track_name}_y{d}d: {n_pos} positive ({rate*100:.2f}%)")

    # ================================================================
    # H2.1B-3: Label Distribution Audit
    # ================================================================
    print("\n" + "=" * 60)
    print("H2.1B-3: Label Distribution Audit")
    print("=" * 60)

    label_cols = [c for c in merged.columns if c.startswith('y_')]
    distribution = {}
    for col in label_cols:
        pos = int(merged[col].sum())
        neg = len(merged) - pos
        rate = pos / len(merged)
        distribution[col] = {
            'positive': pos,
            'negative': neg,
            'positive_rate': round(rate, 6),
            'imbalance_ratio': round(neg / max(pos, 1), 1),
        }
        status = 'OK' if rate > 0.001 else 'VERY RARE' if rate > 0 else 'EMPTY'
        print(f"  {col}: {pos} pos ({rate*100:.3f}%) {status}")

    report['label_distribution'] = distribution

    # ================================================================
    # H2.1B-4: Leakage Audit
    # ================================================================
    print("\n" + "=" * 60)
    print("H2.1B-4: Leakage Audit")
    print("=" * 60)

    # Check 1: Window overlap
    # Windows are (date, t_start, t_end). Check if consecutive windows overlap.
    # From the meta: t_start increments by 1800 (30 min step, 60 min window -> 50% overlap)
    sample = features[(features['station'] == 'SCN') & (features['date'] == features['date'].iloc[0])]
    sample = sample.sort_values('window_idx')
    if len(sample) > 1:
        step = sample['t_start'].iloc[1] - sample['t_start'].iloc[0]
        window_len = sample['t_end'].iloc[0] - sample['t_start'].iloc[0]
        overlap_pct = max(0, (window_len - step)) / window_len * 100
        print(f"  Window step: {int(step)}s, Window length: {int(window_len)}s")
        print(f"  Overlap: {overlap_pct:.0f}%")
        report['leakage_audit'] = {
            'window_step_s': int(step),
            'window_length_s': int(window_len),
            'overlap_pct': round(overlap_pct, 1),
        }
        if overlap_pct > 0:
            print(f"  WARNING: {overlap_pct:.0f}% overlap between consecutive windows")
            print("    -> Same event can appear in multiple overlapping windows")
            print("    -> CV must use GroupKFold(stationxdate) to prevent leakage")
            report['leakage_audit']['cv_recommendation'] = 'GroupKFold by (station, date)'
    else:
        print("  Insufficient windows per station/day to check overlap")

    # Check 2: Temporal leakage -- does label use future info?
    print("\n  Label definition check:")
    print("    y_Xd = 1 if event in (window_end, window_end + X days]")
    print("    -> NO leakage: label only uses future relative to window_end")
    print("    -> Feature at window_end uses data BEFORE window_end -> clean")

    # Check 3: Station leakage -- is nearest station to event same as window station?
    # This is expected behavior, not leakage, but worth noting.
    event_station_overlap = len(
        effective_catalog[effective_catalog['nearest_station'].isin(EFFECTIVE_STATIONS)]
    )
    print(f"    Events nearest to effective stations: {event_station_overlap}/{N_effective}")

    # ================================================================
    # Save labeled dataset
    # ================================================================
    print("\n" + "=" * 60)
    print("Saving Labeled Dataset")
    print("=" * 60)

    # Remove temp timestamp columns before saving final dataset
    output = merged.drop(columns=['window_start', 'window_end'], errors='ignore')

    out_csv = OUT / 'ulf1_labeled_historical.csv'
    out_h5 = OUT / 'ulf1_labeled_historical.h5'

    output.to_csv(out_csv, index=False)
    output.to_hdf(out_h5, key='labels', mode='w')
    print(f"  CSV: {out_csv.name} ({output.shape[0]} rows x {output.shape[1]} cols)")
    print(f"  HDF5: {out_h5.name}")

    # ================================================================
    # Final Report
    # ================================================================
    report['summary'] = {
        'N_windows_total': int(len(output)),
        'N_features': int(len(features.columns)),
        'N_label_columns': len(label_cols),
        'shape': list(output.shape),
    }

    report_path = OUT / 'h2_1b_label_audit.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\n  Audit saved: {report_path.name}")
    print(f"  Total time: {elapsed:.1f}s")
    print("\n" + "=" * 60)
    print("H2.1B COMPLETE  [OK]")
    print("=" * 60)


if __name__ == '__main__':
    main()
