import numpy as np
import os

base = r'd:\multi\scalogramv3\recovered'

# 1. Check metadata
samples = [
    ('2024_ALR', os.path.join(base, '2024_full', 'ALR_20240114.npz')),
    ('2025_CLP', os.path.join(base, '2025_full', 'CLP_20250114.npz')),
]
for name, path in samples:
    data = np.load(path, allow_pickle=True)
    date_val = data['date']
    station_val = data['station']
    print(f'{name}:')
    print(f'  date = {date_val}')
    print(f'  station = {station_val}')
    print(f'  date type = {type(date_val.item())}')
    print(f'  station type = {type(station_val.item())}')
    print()

# 2. Check small files
small_files = [
    'CLP_20250701.npz', 'CLP_20250702.npz',
    'CLP_20240514.npz', 'CLP_20241105.npz', 'CLP_20241114.npz',
    'KPY_20240108.npz'
]
print('=== SMALL / ANOMALOUS FILES ===')
for fname in small_files:
    for yr in ['2024_full', '2025_full']:
        path = os.path.join(base, yr, fname)
        if os.path.exists(path):
            data = np.load(path, allow_pickle=True)
            sz = os.path.getsize(path)
            h = data['Hcomp']
            nan_frac = np.isnan(h).mean()
            date_val = str(data['date'])
            station_val = str(data['station'])
            print(f'{yr}/{fname}: size={sz}B, Hcomp_nan%={nan_frac:.2f}, date={date_val}, station={station_val}')
            data.close()

# 3. List all station prefixes in each year
print('\n=== STATION PREFIX COUNTS ===')
for yr in ['2024_full', '2025_full']:
    yrdir = os.path.join(base, yr)
    if not os.path.exists(yrdir):
        continue
    files = sorted(os.listdir(yrdir))
    prefixes = {}
    for f in files:
        p = f.split('_')[0]
        prefixes[p] = prefixes.get(p, 0) + 1
    print(f'{yr}: {prefixes}')

# 4. Date range per station
print('\n=== DATE RANGES PER STATION ===')
for yr in ['2024_full', '2025_full']:
    yrdir = os.path.join(base, yr)
    if not os.path.exists(yrdir):
        continue
    files = sorted(os.listdir(yrdir))
    stations = {}
    for f in files:
        p = f.split('_')[0]
        datepart = f.split('_')[1].replace('.npz', '')
        if p not in stations:
            stations[p] = []
        stations[p].append(datepart)
    for stn, dates in sorted(stations.items()):
        print(f'  {yr}/{stn}: {min(dates)} to {max(dates)} ({len(dates)} days)')

# 5. NaN fraction summary across all files for H/D/Z
print('\n=== NaN FRACTION SUMMARY (sample: first 5 files per station) ===')
for yr in ['2024_full', '2025_full']:
    yrdir = os.path.join(base, yr)
    if not os.path.exists(yrdir):
        continue
    files = sorted(os.listdir(yrdir))
    stations = {}
    for f in files:
        p = f.split('_')[0]
        if p not in stations:
            stations[p] = []
        stations[p].append(f)
    for stn, stn_files in sorted(stations.items()):
        nan_h_list = []
        nan_d_list = []
        nan_z_list = []
        sample_files = stn_files[:5]
        for f in sample_files:
            data = np.load(os.path.join(yrdir, f), allow_pickle=True)
            nan_h_list.append(np.isnan(data['Hcomp']).mean())
            nan_d_list.append(np.isnan(data['Dcomp']).mean())
            nan_z_list.append(np.isnan(data['Zcomp']).mean())
            data.close()
        print(f'  {yr}/{stn}: H_nan={np.mean(nan_h_list):.4f}, D_nan={np.mean(nan_d_list):.4f}, Z_nan={np.mean(nan_z_list):.4f} (n={len(sample_files)} samples)')
