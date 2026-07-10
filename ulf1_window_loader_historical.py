#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 WINDOW LOADER (HISTORICAL)
===============================
Load 1 Hz magnetometer data per station/day from local archives,
slice into 1-hour windows with 50% overlap, cache to HDF5 for fast re-runs.

Inputs:
   - Local geomagnetic data archives (D:/multi/missing/*)
   - No residualizer dependency (residual set to 0)

Outputs:
   - ulf1_windows_historical.h5 (HDF5 cache of windowed data)
   - ulf1_window_meta_historical.csv (per-window metadata)
"""

import sys, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import h5py
import re

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
sys.path.insert(0, str(BASE / 'intial'))
from geomagnetic_fetcher import GeomagneticDataFetcher
from core.compat import legacy_feature

OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'
OUT.mkdir(parents=True, exist_ok=True)

# ── Window parameters ──
WIN_LEN = 3600     # 1 hour at 1 Hz
STRIDE = 1800      # 50% overlap
MIN_COVERAGE = 0.5 # minimum fraction of valid samples per window

AURORAL = {'TRT', 'KPY', 'SKB'}
# Historical stations from inventory: SCN, MLB, YOG, SBG, plus others with zero files
# We'll discover stations from the archives directly.

def discover_local_files():
    """Discover all local .STN and .gz files in the archives.
    Returns list of (station, date_str, file_path, is_gz) tuples.
    """
    LOCAL_DATA_ROOTS = [
        Path('D:/multi/missing/mdata2'),
        Path('D:/multi/missing')
    ]
    
    files_found = []
    pattern = re.compile(r'S(\d{2})(\d{2})(\d{2})\.([A-Z]{3})(\.gz)?$')
    
    for root in LOCAL_DATA_ROOTS:
        if not root.exists():
            continue
        for station_dir in root.iterdir():
            if not station_dir.is_dir():
                continue
            station = station_dir.name.upper()
            for file_path in station_dir.iterdir():
                if not file_path.is_file():
                    continue
                match = pattern.match(file_path.name)
                if match:
                    yy, mm, dd, station_from_file, gz_ext = match.groups()
                    # Convert two-digit year to four-digit (assuming 2000+)
                    year = 2000 + int(yy)
                    month = int(mm)
                    day = int(dd)
                    date_str = f"{year:04d}{month:02d}{day:02d}"
                    # Validate station code matches filename
                    if station_from_file.upper() != station:
                        continue
                    is_gz = gz_ext is not None
                    files_found.append((station, date_str, file_path, is_gz))
    
    # Deduplicate by (station, date) preferring .gz over uncompressed
    dedup = {}
    for station, date_str, file_path, is_gz in files_found:
        key = (station, date_str)
        if key not in dedup:
            dedup[key] = (file_path, is_gz)
        else:
            # Prefer .gz if we have a choice
            existing_path, existing_gz = dedup[key]
            if is_gz and not existing_gz:
                dedup[key] = (file_path, is_gz)
    # Convert back to list
    result = [(station, date_str, path, is_gz) for (station, date_str), (path, is_gz) in dedup.items()]
    return result


def fetch_day_station(fetcher, date_str, station):
    """Fetch 1 Hz data for one station-day from local archive. Returns dict or None."""
    try:
        dt = datetime.strptime(date_str, '%Y%m%d')
        data = fetcher.fetch_data(dt, station)
        if data is None:
            return None
        H = data['Hcomp']
        D = data['Dcomp']
        Z = data['Zcomp']
        valid = ~(np.isnan(H) | np.isnan(D) | np.isnan(Z))
        coverage = valid.sum() / len(H)
        if coverage < 0.3:
            return None
        return {'H': H, 'D': D, 'Z': Z, 'valid': valid, 'coverage': coverage}
    except Exception as e:
        print(f'    [WARN] {station} {date_str}: {e}')
        return None


def slice_windows(day_data, station, date_str):
    """Slice one day of 1 Hz data into overlapping windows.
    Returns list of (window_dict, metadata) tuples.
    """
    H = day_data['H']
    D = day_data['D']
    Z = day_data['Z']
    valid = day_data['valid']

    windows = []
    start = 0
    idx = 0
    while start + WIN_LEN <= len(H):
        end = start + WIN_LEN
        h_win = H[start:end].copy()
        d_win = D[start:end].copy()
        z_win = Z[start:end].copy()
        v_win = valid[start:end]

        frac_valid = v_win.sum() / WIN_LEN

        # Quality filter
        if frac_valid < MIN_COVERAGE:
            start += STRIDE
            idx += 1
            continue

        # Replace NaN with interpolation for feature extraction
        for arr in [h_win, d_win, z_win]:
            nan_mask = np.isnan(arr)
            if nan_mask.any():
                good = ~nan_mask
                if good.sum() > 2:
                    arr[nan_mask] = np.interp(
                        np.where(nan_mask)[0],
                        np.where(good)[0],
                        arr[good]
                    )

        # Detrend: subtract window mean
        h_det = h_win - np.nanmean(h_win)
        d_det = d_win - np.nanmean(d_win)
        z_det = z_win - np.nanmean(z_win)

        # Compute per-window RMS (raw)
        h_rms = float(np.sqrt(np.nanmean(h_det**2)))
        d_rms = float(np.sqrt(np.nanmean(d_det**2)))
        z_rms = float(np.sqrt(np.nanmean(z_det**2)))

        meta = {
            'station': station,
            'date': date_str,
            'window_idx': idx,
            't_start': start,
            't_end': end,
            'frac_valid': float(frac_valid),
            'h_rms': h_rms,
            'd_rms': d_rms,
            'z_rms': z_rms,
            'residual': 0.0,          # placeholder for historical
            'residual_pct': 0.0,
            'energy_total': 0.0,
        }

        windows.append({
            'H_raw': h_win.astype(np.float32),
            'D_raw': d_win.astype(np.float32),
            'Z_raw': z_win.astype(np.float32),
            'H_det': h_det.astype(np.float32),
            'D_det': d_det.astype(np.float32),
            'Z_det': z_det.astype(np.float32),
            'meta': meta,
        })

        start += STRIDE
        idx += 1

    return windows


def write_hdf5(all_windows, meta_rows, h5_path):
    """Write all windows to HDF5 file."""
    print(f'  Writing HDF5: {h5_path}')
    t0 = time.time()

    with h5py.File(h5_path, 'w') as f:
        # Create datasets for raw and detrended data
        n_wins = len(all_windows)
        if n_wins == 0:
            print('  [WARN] No windows to write!')
            return

        ds_H_raw = f.create_dataset('H_raw', shape=(n_wins, WIN_LEN),
                                     dtype='float32', chunks=(1, WIN_LEN))
        ds_D_raw = f.create_dataset('D_raw', shape=(n_wins, WIN_LEN),
                                     dtype='float32', chunks=(1, WIN_LEN))
        ds_Z_raw = f.create_dataset('Z_raw', shape=(n_wins, WIN_LEN),
                                     dtype='float32', chunks=(1, WIN_LEN))
        ds_H_det = f.create_dataset('H_det', shape=(n_wins, WIN_LEN),
                                     dtype='float32', chunks=(1, WIN_LEN))
        ds_D_det = f.create_dataset('D_det', shape=(n_wins, WIN_LEN),
                                     dtype='float32', chunks=(1, WIN_LEN))
        ds_Z_det = f.create_dataset('Z_det', shape=(n_wins, WIN_LEN),
                                     dtype='float32', chunks=(1, WIN_LEN))

        for i, w in enumerate(all_windows):
            ds_H_raw[i] = w['H_raw']
            ds_D_raw[i] = w['D_raw']
            ds_Z_raw[i] = w['Z_raw']
            ds_H_det[i] = w['H_det']
            ds_D_det[i] = w['D_det']
            ds_Z_det[i] = w['Z_det']

        # Global attributes
        f.attrs['win_len'] = WIN_LEN
        f.attrs['stride'] = STRIDE
        f.attrs['n_windows'] = n_wins
        f.attrs['created'] = datetime.now().isoformat()

    elapsed = time.time() - t0
    print(f'  HDF5 written: {n_wins} windows, {elapsed:.1f}s')


def main():
    print('=' * 70)
    print('  ULF1 WINDOW LOADER (HISTORICAL)')
    print('=' * 70)

    h5_path = OUT / 'ulf1_windows_historical.h5'
    meta_path = OUT / 'ulf1_window_meta_historical.csv'

    # Check if cache exists
    if h5_path.exists():
        print(f'  HDF5 cache exists: {h5_path}')
        with h5py.File(h5_path, 'r') as f:
            n_existing = f.attrs.get('n_windows', 0)
        print(f'  Cached windows: {n_existing}')
        print('  To re-fetch, delete ulf1_windows_historical.h5 and re-run.')
        print('  Skipping fetch.')
        # Still need to ensure meta CSV exists
        if meta_path.exists():
            print(f'  Meta CSV exists: {meta_path}')
        else:
            print('  [WARN] Meta CSV missing — run without cache to regenerate')
        return

    # Discover local files
    print('  Discovering local files...')
    files_to_process = discover_local_files()
    print(f'  Found {len(files_to_process)} unique station-days to process')

    # Group by station for progress reporting
    from collections import defaultdict
    station_counts = defaultdict(int)
    for station, date_str, _, _ in files_to_process:
        station_counts[station] += 1
    print(f'  Stations: {dict(station_counts)}')

    all_windows = []
    meta_rows = []

    # Connect to SSH (in local mode) and fetch data
    print('  Initializing local data fetcher...')
    with GeomagneticDataFetcher(use_local=True) as fetcher:
        n_done = 0
        n_total = len(files_to_process)
        n_empty = 0

        for station, date_str, file_path, is_gz in files_to_process:
            n_done += 1
            if n_done % 50 == 1 or n_done == n_total:
                print(f'  [{n_done}/{n_total}] {station} {date_str}...')

            day_data = fetch_day_station(fetcher, date_str, station)
            if day_data is None:
                n_empty += 1
                continue

            wins = slice_windows(day_data, station, date_str)
            if len(wins) == 0:
                n_empty += 1
                continue

            for w in wins:
                all_windows.append(w)
                meta_rows.append(w['meta'])

    print(f'  Processed: {n_done - n_empty}/{n_done} station-days OK, {n_empty} empty/skipped')
    print(f'  Total windows: {len(all_windows)}')

    if len(all_windows) == 0:
        print('  [ERROR] No windows produced!')
        return

    # Write HDF5
    write_hdf5(all_windows, meta_rows, h5_path)

    # Write meta CSV
    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(meta_path, index=False)
    print(f'  Meta CSV: {meta_path} ({len(meta_df)} rows)')

    # Summary stats
    print(f'\n  -- Window Summary --')
    print(f'  Total windows: {len(all_windows)}')
    print(f'  Per station:')
    meta_s = meta_df.groupby('station').agg(
        n_windows=('window_idx', 'count'),
        mean_valid=('frac_valid', 'mean'),
        mean_h_rms=('h_rms', 'mean'),
    )
    for s, r in meta_s.iterrows():
        tag = ' [AUR]' if s in AURORAL else ''
        print(f'    {s}: {int(r["n_windows"])} windows, '
              f'mean_valid={r["mean_valid"]:.2f}, '
              f'mean_h_rms={r["mean_h_rms"]:.1f} nT{tag}')

    print('\n  ULF1 WINDOW LOADER (HISTORICAL) DONE')
    print('=' * 70)


if __name__ == '__main__':
    main()
