#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 WINDOW LOADER
==================
Load 1 Hz magnetometer data per station/day, slice into 1-hour windows
with 50% overlap, cache to HDF5 for fast re-runs.

Inputs:
  - ulf1_residual_light.csv (station-day list with residuals)
  - Remote SSH 1 Hz data via GeomagneticDataFetcher

Outputs:
  - ulf1_windows.h5 (HDF5 cache of windowed data)
  - ulf1_window_meta.csv (per-window metadata)
"""

import sys, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import h5py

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

ALL_STATIONS = ['SCN', 'SBG', 'MLB', 'YOG']


def load_residual_list():
    """Load station-day list from residualizer output."""
    f = OUT / 'ulf1_residual_light.csv'
    if not f.exists():
        raise FileNotFoundError(f'{f} missing — run ulf1_residualizer.py first')
    df = pd.read_csv(f)
    df['date'] = df['date'].astype(str)
    # Convert date string (YYYYMMDD) to datetime
    df['dt'] = pd.to_datetime(df['date'], format='%Y%m%d')
    print(f'  Residual list: {len(df)} station-days, '
          f'{df["station"].nunique()} stations')
    return df


def fetch_day_station(fetcher, date_str, station):
    """Fetch 1 Hz data for one station-day. Returns dict or None."""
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


def slice_windows(day_data, station, date_str, residual_row):
    """
    Slice one day of 1 Hz data into overlapping windows.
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
            'residual': float(residual_row.get('residual', 0)),
            'residual_pct': float(residual_row.get('residual_pct', 0)),
            'energy_total': float(residual_row.get('energy_total', 0)),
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
    print('  ULF1 WINDOW LOADER')
    print('=' * 70)

    h5_path = OUT / 'ulf1_windows.h5'

    # Check if cache exists
    if h5_path.exists():
        print(f'  HDF5 cache exists: {h5_path}')
        with h5py.File(h5_path, 'r') as f:
            n_existing = f.attrs.get('n_windows', 0)
        print(f'  Cached windows: {n_existing}')
        print('  To re-fetch, delete ulf1_windows.h5 and re-run.')
        print('  Skipping fetch.')
        # Still need to ensure meta CSV exists
        meta_path = OUT / 'ulf1_window_meta.csv'
        if meta_path.exists():
            print(f'  Meta CSV exists: {meta_path}')
        else:
            print('  [WARN] Meta CSV missing — run without cache to regenerate')
        return

    residual_df = load_residual_list()

    all_windows = []
    meta_rows = []

    # Connect to data source (local files or SSH)
    print('  Connecting to data source (local files)...')
    with GeomagneticDataFetcher(use_local=True) as fetcher:
        n_done = 0
        n_total = len(residual_df)
        n_empty = 0

        for _, row in residual_df.iterrows():
            station = row['station']
            date_str = row['date']
            n_done += 1

            if n_done % 20 == 1 or n_done == n_total:
                print(f'  [{n_done}/{n_total}] {station} {date_str}...')

            day_data = fetch_day_station(fetcher, date_str, station)
            if day_data is None:
                n_empty += 1
                continue

            wins = slice_windows(day_data, station, date_str, row)
            if len(wins) == 0:
                n_empty += 1
                continue

            for w in wins:
                all_windows.append(w)
                meta_rows.append(w['meta'])

    print(f'  Fetched: {n_done - n_empty}/{n_done} station-days OK, '
          f'{n_empty} empty/skipped')
    print(f'  Total windows: {len(all_windows)}')

    if len(all_windows) == 0:
        print('  [ERROR] No windows produced!')
        return

    # Write HDF5
    write_hdf5(all_windows, meta_rows, h5_path)

    # Write meta CSV
    meta_df = pd.DataFrame(meta_rows)
    meta_path = OUT / 'ulf1_window_meta.csv'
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

    print('\n  ULF1 WINDOW LOADER DONE')
    print('=' * 70)


if __name__ == '__main__':
    main()
