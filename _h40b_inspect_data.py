import pandas as pd, h5py, numpy as np

# 1. Window meta
meta = pd.read_csv('debug/mag_v2b_swa/ulf1/ulf1_window_meta_historical.csv')
print('=== WINDOW META ===')
print('Columns:', list(meta.columns))
print('Rows:', len(meta))
print('Stations:', sorted(meta['station'].unique()))
print()
for stn in sorted(meta['station'].unique()):
    sdf = meta[meta['station'] == stn]
    dates = sorted(sdf['date'].unique())
    print(f'  {stn}: {dates[0]} - {dates[-1]} ({len(dates)} days, {len(sdf)} windows)')

# 2. HDF5
print()
h5_path = 'debug/mag_v2b_swa/ulf1/ulf1_windows_historical.h5'
with h5py.File(h5_path, 'r') as f:
    print('=== HDF5 DATASETS ===')
    for key in sorted(f.keys()):
        print(f'  {key}: shape={f[key].shape}, dtype={f[key].dtype}')
    n_total = f['H_raw'].shape[0]
    win_len = f['H_raw'].shape[1]
    print(f'  Total windows: {n_total}')
    print(f'  Window length: {win_len} samples (~{win_len/60:.0f} min)')

# 3. Labeled features
df = pd.read_csv('debug/mag_v2b_swa/ulf1/ulf1_labeled_historical.csv', low_memory=False)
print(f'\n=== LABELED FEATURES ===')
print(f'Shape: {df.shape}')
print(f'Columns: {list(df.columns[:10])}...')
event_rows = df[df['y_M55_y7d'] == 1]
print(f'y_M55_y7d==1: {len(event_rows)} rows')
print(f'Unique event dates: {len(event_rows["date"].unique())}')

# 4. Data for event vs non-event comparison
print(f'\n=== EVENT DATE RANGE ===')
print(f'Overall date range: {df["date"].min()} - {df["date"].max()}')
print(f'Event date range: {event_rows["date"].min()} - {event_rows["date"].max()}')

# 5. Check available features
feat_cols = [c for c in df.columns if c not in ['station','date','window_idx','t_start','frac_valid','y_M55_y7d']]
print(f'\n=== FEATURES ===')
print(f'Total feature columns: {len(feat_cols)}')
print(f'Feature names: {feat_cols}')
