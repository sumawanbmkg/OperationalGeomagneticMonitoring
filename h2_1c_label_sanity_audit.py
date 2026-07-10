"""
H2.1C — Label Sanity Audit (Replica of Label Builder Logic)
Compute, for each positive window, how many events contributed to its label.
Uses the exact same logic as H2.1B label builder (forward-looking from window_end).
Focus on M45_y1d as primary track.
"""
import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2
from pathlib import Path

# Paths
OUT = Path(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1')
CATALOG = Path(r'd:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv')
META = Path(r'd:\multi\scalogramv3\intial\lokasi_stasiun.csv')

# Constants (same as label builder)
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
    meta['date_str'] = meta['date'].astype(str)
    meta['window_start'] = (pd.to_datetime(meta['date_str'], format='%Y%m%d') +
                            pd.to_timedelta(meta['t_start'], unit='s'))
    meta['window_end'] = (pd.to_datetime(meta['date_str'], format='%Y%m%d') +
                          pd.to_timedelta(meta['t_end'], unit='s'))
    return meta[['station', 'window_idx', 'window_start', 'window_end']]

def main():
    print('=' * 60)
    print('H2.1C: Label Sanity Audit (Replica of Label Builder)')
    print('=' * 60)
    
    # Load station coordinates
    stations = pd.read_csv(META, sep=';')
    stations.columns = ['station', 'lat', 'lon']
    stations['lat'] = stations['lat'].astype(str).str.replace('\xa0', '', regex=False)
    stations['lon'] = stations['lon'].astype(str).str.replace('\xa0', '', regex=False)
    stations['lat'] = stations['lat'].str.replace('\u00b0', '', regex=False)
    stations['lon'] = stations['lon'].str.replace('\u00b0', '', regex=False)
    stations['lat'] = pd.to_numeric(stations['lat'], errors='coerce')
    stations['lon'] = pd.to_numeric(stations['lon'], errors='coerce')
    stations = stations.dropna(subset=['station', 'lat', 'lon'])
    stations = stations[stations['station'].isin(EFFECTIVE_STATIONS)].copy()
    stations_dict = {r['station']: (r['lat'], r['lon']) for _, r in stations.iterrows()}
    print(f'  Effective stations: {list(stations_dict.keys())}')
    
    # Load catalog
    catalog = pd.read_csv(CATALOG)
    catalog['datetime'] = pd.to_datetime(catalog['datetime'])
    N_total = len(catalog)
    print(f'  Total catalog events: {N_total}')
    
    # Spatial filter: haversine distance to nearest effective station
    print('  Computing distances to nearest station...')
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
    print(f'  Events within {RADIUS_KM} km: {N_effective} ({N_effective/N_total*100:.1f}%)')
    for stn in EFFECTIVE_STATIONS:
        cnt = len(effective_catalog[effective_catalog['nearest_station'] == stn])
        print(f'    {stn}: {cnt} events')
    
    # Load feature matrix (has station, date, t_start, t_end)
    features = pd.read_csv(OUT / 'ulf1_feature_matrix_historical.csv')
    print(f'  Feature matrix: {features.shape}')
    
    # Build absolute timestamps
    features['date_str'] = features['date'].astype(str)
    features['window_start'] = (pd.to_datetime(features['date_str'], format='%Y%m%d') +
                                pd.to_timedelta(features['t_start'], unit='s'))
    features['window_end'] = (pd.to_datetime(features['date_str'], format='%Y%m%d') +
                              pd.to_timedelta(features['t_end'], unit='s'))
    features = features.drop(columns=['date_str'])
    
    # Focus on M45_y1d
    track_name = 'M45'
    mag_min = MAG_tracks[track_name]
    track_events = effective_catalog[effective_catalog['Magnitude'] >= mag_min].copy()
    track_events = track_events[['event_id', 'datetime', 'Magnitude', 'Latitude', 'Longitude', 'nearest_station', 'min_dist_km']].copy()
    track_events = track_events.sort_values('datetime').reset_index(drop=True)
    n_events = len(track_events)
    print(f'\\n  --- {track_name} (M>={mag_min}) ---')
    print(f'    Events M>={mag_min}: {n_events}')
    
    # For each window, compute how many events fall in (window_end, window_end + lead_days]
    # We'll do lead_days=1 (y1d) as primary
    lead_days = 1
    col_name = f'y_{track_name}_y{lead_days}d'
    lead_delta = np.timedelta64(lead_days, 'D')
    
    window_end_ts = features['window_end'].values  # datetime64
    event_ts = track_events['datetime'].values     # datetime64
    
    print(f'    Computing labels for {len(features)} windows x {n_events} events...')
    
    # Broadcast comparison: (n_windows, 1) vs (1, n_events)
    we = window_end_ts.reshape(-1, 1)
    et = event_ts.reshape(1, -1)
    
    in_range = (et > we) & (et <= we + lead_delta)
    
    # For each window, sum over events to get contribution count
    event_counts_per_window = in_range.sum(axis=1)  # shape (n_windows,)
    # Binary label: at least one event
    labels = (event_counts_per_window > 0).astype(np.int8)
    
    n_pos = labels.sum()
    rate = n_pos / len(features)
    print(f'    y_{track_name}_y{lead_days}d: {n_pos} positive ({rate*100:.2f}%)')
    
    # Statistics on event counts per positive window
    positive_counts = event_counts_per_window[labels == 1]
    print(f'\\n  Event count distribution for positive windows:')
    if len(positive_counts) > 0:
        max_count = int(positive_counts.max())
        for c in range(1, max_count + 1):
            n_windows = (positive_counts == c).sum()
            pct = n_windows / len(positive_counts) * 100
            print(f'    {c} event(s): {n_windows} windows ({pct:.1f}%)')
        # Also show zeros? Should be none for positives
        n_zero = (positive_counts == 0).sum()
        if n_zero > 0:
            print(f'    WARNING: {n_zero} positive windows have zero events')
        # Overlap statistic: % of positives with >1 event
        n_overlap = (positive_counts > 1).sum()
        overlap_pct = n_overlap / len(positive_counts) * 100
        print(f'    Windows with >1 contributing event: {n_overlap} ({overlap_pct:.1f}%)')
        print(f'    Average events per positive window: {positive_counts.mean():.2f}')
        print(f'    Median events per positive window: {np.median(positive_counts):.1f}')
    else:
        print('    No positive windows found.')
    
    # Save window-level details for inspection
    details = pd.DataFrame({
        'station': features['station'].values,
        'date': features['date'].values,
        't_start': features['t_start'].values,
        'window_end': features['window_end'].values,
        'event_count': event_counts_per_window,
        'label': labels
    })
    details_path = OUT / f'h2_1c_window_details_{track_name}_y{lead_days}d.csv'
    details.to_csv(details_path, index=False)
    print(f'\\n  Saved window details to: {details_path.name}')
    
    # Yearly and Station Breakdown from labels
    print(f'\\n=== Yearly and Station Breakdown ({col_name}) ===')
    details['year'] = pd.to_datetime(details['date'], format='%Y%m%d').dt.year
    yearly = details.groupby('year')['label'].agg(['count', 'sum'])
    yearly['positive_rate'] = (yearly['sum'] / yearly['count'] * 100).round(1)
    print('Yearly:')
    print(yearly.to_string())
    
    print()
    station_totals = details.groupby('station')['label'].agg(['count', 'sum'])
    station_totals['positive_rate'] = (station_totals['sum'] / station_totals['count'] * 100).round(1)
    print('Station totals:')
    print(station_totals.to_string())
    
    print()
    count_pivot = details.groupby(['year', 'station']).size().unstack(fill_value=0)
    print('Station x Year window counts:')
    print(count_pivot.to_string())
    
    # Load station x year positive rate
    rate_pivot = details.groupby(['year', 'station'])['label'].mean().unstack(fill_value=0) * 100
    rate_pivot = rate_pivot.round(1)
    print()
    print('Station x Year positive rate (%):')
    print(rate_pivot.to_string())
    
    # Leakage check: window overlap (already known from metadata)
    print(f'\\n=== Leakage Audit ===')
    sample = features[features['station'] == 'SCN']
    sample = sample[sample['date'] == features['date'].iloc[0]]
    sample = sample.sort_values('t_start')
    if len(sample) > 1:
        step = sample['t_start'].iloc[1] - sample['t_start'].iloc[0]
        window_len = sample['t_end'].iloc[0] - sample['t_start'].iloc[0]
        overlap_pct = max(0, (window_len - step)) / window_len * 100
        print(f'Window step: {int(step)}s, Window length: {int(window_len)}s')
        print(f'Overlap between consecutive windows: {overlap_pct:.0f}%')
        if overlap_pct > 0:
            print('  -> Same event can appear in multiple overlapping windows')
            print('  -> CV must use GroupKFold(station, date) to prevent leakage')
        else:
            print('  -> No overlap between consecutive windows')
    
    print(f'\\nAudit complete.')

if __name__ == '__main__':
    main()
