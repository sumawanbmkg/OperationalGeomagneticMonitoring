import pandas as pd, h5py, numpy as np

# 1. Window meta: understand date coverage per station
meta = pd.read_csv('debug/mag_v2b_swa/ulf1/ulf1_window_meta_historical.csv')
print('=== Window Meta ===')
print('Columns:', list(meta.columns))
print('Rows:', len(meta))
print('Stations:', sorted(meta['station'].unique()))
print('Date range per station:')
for stn in sorted(meta['station'].unique()):
    sdf = meta[meta['station'] == stn]
    dates = sorted(sdf['date'].unique())
    print(f'  {stn}: {dates[0]} - {dates[-1]} ({len(dates)} days, {len(sdf)} windows)')

# 2. HDF5: check what datasets exist and window count
h5_path = 'debug/mag_v2b_swa/ulf1/ulf1_windows_historical.h5'
with h5py.File(h5_path, 'r') as f:
    print('\n=== HDF5 ===')
    for key in sorted(f.keys()):
        print(f'  {key}: shape={f[key].shape}, dtype={f[key].dtype}')
    n_total = f['H_raw'].shape[0]
    win_len = f['H_raw'].shape[1]
    print(f'\n  Total windows: {n_total}')
    print(f'  Window length: {win_len} samples')

# 3. Feature matrix: event dates for y_M55_y7d
df = pd.read_csv('debug/mag_v2b_swa/ulf1/ulf1_labeled_historical.csv', low_memory=False)
event_rows = df[df['y_M55_y7d'] == 1]
event_dates = sorted(event_rows['date'].unique())
print('\n=== Event Info ===')
print(f'y_M55_y7d positive rows: {len(event_rows)}')
print(f'Unique event dates: {len(event_dates)}')
print(f'Date range: {event_dates[0]} - {event_dates[-1]}')
print('Event dates:', event_dates[:10], '...')

# 4. Check: are event dates same across all stations?
print('\nEvent dates per station:')
for stn in sorted(event_rows['station'].unique()):
    stn_dates = sorted(event_rows[event_rows['station'] == stn]['date'].unique())
    print(f'  {stn}: {len(stn_dates)} event dates')
