"""
H2.1C — Label Sanity Audit: Event Overlap Audit
Compute, for each positive window, how many events contributed to its label.
Focus on M45_y1d (lead time 1 day, magnitude >=4.5) as primary track.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import bisect

# Paths
LABELED_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
WINDOW_META_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_window_meta_historical.csv'
CATALOG_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv'
STATION_PATH = r'd:\multi\scalogramv3\intial\lokasi_stasiun.csv'

# Parameters
LEAD_TIME_DAYS = 1
LEAD_TIME_SECONDS = LEAD_TIME_DAYS * 86400
MAG_THRESHOLD = 4.5
STATIONS_OF_INTEREST = {'SCN', 'MLB', 'YOG', 'SBG'}

def main():
    print('Loading data...')
    labeled = pd.read_csv(LABELED_PATH, usecols=['date', 'station', 't_start', 'y_M45_y1d'])
    labeled['date_dt'] = pd.to_datetime(labeled['date'], format='%Y%m%d').dt.date
    labeled['window_ts'] = labeled.apply(
        lambda row: datetime.combine(row['date_dt'], datetime.min.time()) + timedelta(seconds=row['t_start']),
        axis=1
    )
    labeled['window_unix'] = labeled['window_ts'].apply(lambda dt: dt.timestamp())
    print(f'Labeled data shape: {labeled.shape}')
    print(f'Positive M45_y1d: {labeled.y_M45_y1d.sum()} ({labeled.y_M45_y1d.mean()*100:.2f}%)')

    window_meta = pd.read_csv(WINDOW_META_PATH)
    print(f'Window meta shape: {window_meta.shape}')

    catalog = pd.read_csv(CATALOG_PATH)
    print(f'Catalog shape: {catalog.shape}')
    catalog = catalog[catalog['Magnitude'] >= MAG_THRESHOLD].copy()
    print(f'Catalog after magnitude>={MAG_THRESHOLD}: {catalog.shape}')
    catalog['event_ts'] = pd.to_datetime(catalog['datetime'])
    catalog['event_unix'] = catalog['event_ts'].apply(lambda dt: dt.timestamp())
    catalog = catalog[catalog['nearest_station'].isin(STATIONS_OF_INTEREST)]
    print(f'Catalog after station filter: {catalog.shape}')

    # Build sorted window timestamps per station
    station_windows = {}
    for sta in STATIONS_OF_INTEREST:
        times = labeled[labeled['station'] == sta]['window_unix'].values
        times.sort()
        station_windows[sta] = times
        print(f'Station {sta}: {len(times)} windows')

    # Count events per window per station
    station_event_counts = {}
    station_positive_flags = {}

    for sta in STATIONS_OF_INTEREST:
        n_windows = len(station_windows[sta])
        station_event_counts[sta] = np.zeros(n_windows, dtype=int)
        station_positive_flags[sta] = np.zeros(n_windows, dtype=bool)

    total_pairs = 0
    print('Processing events...')
    for idx, event in catalog.iterrows():
        sta = event['nearest_station']
        if sta not in STATIONS_OF_INTEREST:
            continue
        event_time = event['event_unix']
        window_times = station_windows[sta]
        left = event_time - LEAD_TIME_SECONDS
        right = event_time
        lo = bisect.bisect_left(window_times, left)
        hi = bisect.bisect_right(window_times, right)
        count = hi - lo
        if count > 0:
            total_pairs += count
            station_event_counts[sta][lo:hi] += 1
            station_positive_flags[sta][lo:hi] = True

    total_positive_windows = 0
    event_counts_list = []

    for sta in STATIONS_OF_INTEREST:
        flags = station_positive_flags[sta]
        counts = station_event_counts[sta]
        positive_mask = flags
        n_positive = positive_mask.sum()
        total_positive_windows += n_positive
        event_counts_list.extend(counts[positive_mask].tolist())

    print()
    print('=== Results for M45_y1d (lead time 1 day) ===')
    print(f'Total positive windows (labeled): {labeled.y_M45_y1d.sum()}')
    print(f'Total positive windows (computed): {total_positive_windows}')
    print(f'Total (window, event) pairs: {total_pairs}')
    if total_positive_windows > 0:
        avg_events_per_positive = total_pairs / total_positive_windows
        print(f'Average events per positive window: {avg_events_per_positive:.2f}')
        event_counts_arr = np.array(event_counts_list)
        print('Event count distribution:')
        for c in range(1, int(event_counts_arr.max()) + 1 if len(event_counts_arr) > 0 else 1):
            n_windows = (event_counts_arr == c).sum()
            if n_windows > 0:
                print(f'  {c} event(s): {n_windows} windows ({n_windows/total_positive_windows*100:.1f}%)')
    if labeled.y_M45_y1d.sum() > 0:
        recall = total_positive_windows / labeled.y_M45_y1d.sum()
        print(f'Recall (computed/labeled): {recall:.3f}')

    # Save overlap details
    dfs = []
    for sta in STATIONS_OF_INTEREST:
        df_sta = pd.DataFrame({
            'station': sta,
            'window_unix': station_windows[sta],
            'event_count': station_event_counts[sta],
            'is_positive': station_positive_flags[sta]
        })
        df_sta['window_ts'] = pd.to_datetime(df_sta['window_unix'], unit='s')
        dfs.append(df_sta)
    result_df = pd.concat(dfs, ignore_index=True)
    result_df.to_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\h2_1c_overlap_details.csv', index=False)
    print('Saved overlap details CSV.')

    # Yearly breakdown from labeled data
    print()
    print('=== Yearly and Station Breakdown (M45_y1d) ===')
    labeled['year'] = labeled['date_dt'].apply(lambda d: d.year)
    yearly = labeled.groupby('year')['y_M45_y1d'].agg(['count', 'sum'])
    yearly['positive_rate'] = yearly['sum'] / yearly['count'] * 100
    yearly['positive_rate'] = yearly['positive_rate'].round(1)
    print('Yearly:')
    print(yearly.to_string())

    print()
    station_totals = labeled.groupby('station')['y_M45_y1d'].agg(['count', 'sum'])
    station_totals['positive_rate'] = (station_totals['sum'] / station_totals['count'] * 100).round(1)
    print('Station totals:')
    print(station_totals.to_string())

    print()
    count_pivot = labeled.groupby(['year', 'station']).size().unstack(fill_value=0)
    print('Station x Year windows:')
    print(count_pivot.to_string())

    print()
    print('Audit complete.')

if __name__ == '__main__':
    main()
