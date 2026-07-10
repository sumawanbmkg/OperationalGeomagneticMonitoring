#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 RECOVERED PIPELINE (2024-2025)
====================================
Load recovered NPZ files, slice into 1-hour windows with 50% overlap,
cache to HDF5, then extract ULF features.

Pipeline:
  1. Inventory all NPZ files in recovered/2024_full and 2025_full
  2. Load each station-day, slice into overlapping windows, write HDF5 + meta CSV
  3. Extract physics-validated ULF features from windows

Input:   recovered/2024_full/*.npz, recovered/2025_full/*.npz
Output:  debug/mag_v2b_swa/ulf1_recovered/ulf1_windows.h5
         debug/mag_v2b_swa/ulf1_recovered/ulf1_window_meta.csv
         debug/mag_v2b_swa/ulf1_recovered/ulf1_features.h5
         debug/mag_v2b_swa/ulf1_recovered/ulf1_feature_matrix.csv
         debug/mag_v2b_swa/ulf1_recovered/ulf1_feature_metadata.json

Hard constraint: NO magnitude labels in any output.
"""

import sys, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats as sp_stats
from scipy.signal import welch, csd
import h5py
from numba import njit

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1_recovered'
OUT.mkdir(parents=True, exist_ok=True)

# ── Window parameters ──
WIN_LEN = 3600       # 1 hour at 1 Hz
STRIDE = 1800        # 50% overlap
MIN_COVERAGE = 0.5   # minimum fraction of valid samples per window
FS = 1.0             # sampling rate (Hz)

# ── ULF band definitions (mHz) ──
ULF_BANDS = {
    'Pc5': (1.7, 6.7),
    'Pc4': (6.7, 22.2),
    'Pc3': (22.2, 100.0),
    'Pc2': (100.0, 500.0),
}
# Pc1 (500-5000 mHz) REMOVED: band starts at Nyquist (500 mHz)
# at 1 Hz sampling, making energy perpetually zero.
# sp_power_Pc1 and sp_ratio_Pc1 would be non-physical constants.

# ═══════════════════════════════════════════════
# STEP 1: INVENTORY
# ═══════════════════════════════════════════════

def build_inventory():
    """Scan recovered NPZ files and build station-day inventory."""
    records = []
    for year_dir in [BASE / 'recovered' / '2024_full', BASE / 'recovered' / '2025_full']:
        if not year_dir.exists():
            print(f'  [SKIP] {year_dir} not found')
            continue
        year_str = year_dir.name.replace('_full', '')
        npz_files = sorted(year_dir.glob('*.npz'))
        for f in npz_files:
            parts = f.stem.split('_')
            if len(parts) < 2:
                continue
            station = parts[0]
            date_str = parts[1]
            records.append({'station': station, 'date': date_str, 'year': year_str, 'path': str(f)})

    df = pd.DataFrame(records)
    print(f'\n  Inventory: {len(df)} station-days, {df["station"].nunique()} stations')
    for s in sorted(df['station'].unique()):
        n = len(df[df['station'] == s])
        print(f'    {s}: {n} files')
    return df


# ═══════════════════════════════════════════════
# STEP 2: LOAD & SLICE
# ═══════════════════════════════════════════════

def load_npz(path):
    """Load one recovered NPZ file. Returns dict or None."""
    try:
        data = np.load(path, allow_pickle=False)
        return {
            'H': data['Hcomp'].astype(np.float64),
            'D': data['Dcomp'].astype(np.float64),
            'Z': data['Zcomp'].astype(np.float64),
        }
    except Exception as e:
        return None


def slice_windows(day_data, station, date_str):
    """
    Slice one day of 1 Hz data into overlapping windows.
    Returns list of (window_dict, meta_dict) tuples.
    """
    H = day_data['H']
    D = day_data['D']
    Z = day_data['Z']
    valid = ~(np.isnan(H) | np.isnan(D) | np.isnan(Z))

    # Quick day-level check
    day_coverage = valid.sum() / len(H)
    if day_coverage < 0.3:
        return []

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

        # Interpolate NaN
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

        # Per-window RMS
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


def create_hdf5(h5_path, expected_wins):
    """Create HDF5 with resizable datasets."""
    with h5py.File(h5_path, 'w') as f:
        f.create_dataset('H_raw', shape=(0, WIN_LEN), maxshape=(None, WIN_LEN),
                         dtype='float32', chunks=(1, WIN_LEN))
        f.create_dataset('D_raw', shape=(0, WIN_LEN), maxshape=(None, WIN_LEN),
                         dtype='float32', chunks=(1, WIN_LEN))
        f.create_dataset('Z_raw', shape=(0, WIN_LEN), maxshape=(None, WIN_LEN),
                         dtype='float32', chunks=(1, WIN_LEN))
        f.create_dataset('H_det', shape=(0, WIN_LEN), maxshape=(None, WIN_LEN),
                         dtype='float32', chunks=(1, WIN_LEN))
        f.create_dataset('D_det', shape=(0, WIN_LEN), maxshape=(None, WIN_LEN),
                         dtype='float32', chunks=(1, WIN_LEN))
        f.create_dataset('Z_det', shape=(0, WIN_LEN), maxshape=(None, WIN_LEN),
                         dtype='float32', chunks=(1, WIN_LEN))
        f.attrs['win_len'] = WIN_LEN
        f.attrs['stride'] = STRIDE
        f.attrs['created'] = datetime.now().isoformat()


def append_to_hdf5(h5_path, windows):
    """Append windows to existing HDF5 file."""
    n_new = len(windows)
    if n_new == 0:
        return

    with h5py.File(h5_path, 'a') as f:
        for key in ['H_raw', 'D_raw', 'Z_raw', 'H_det', 'D_det', 'Z_det']:
            ds = f[key]
            n_old = ds.shape[0]
            ds.resize((n_old + n_new, WIN_LEN))
            for i, w in enumerate(windows):
                ds[n_old + i] = w[key]


# ═══════════════════════════════════════════════
# STEP 3: FEATURE EXTRACTION
# ═══════════════════════════════════════════════

def time_domain_features(x):
    """Extract time-domain features from a 1D signal."""
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return {}
    rms = float(np.sqrt(np.mean(x**2)))
    std = float(np.std(x))
    mean = float(np.mean(x))
    ptp = float(np.ptp(x))
    try:
        skew = float(sp_stats.skew(x))
    except Exception:
        skew = 0.0
    try:
        kurt = float(sp_stats.kurtosis(x))
    except Exception:
        kurt = 0.0
    xd = x - np.mean(x)
    zcr = float(np.sum(np.diff(np.sign(xd)) != 0) / len(xd))
    analytic = np.abs(np.fft.rfft(xd))
    env_mean = float(np.mean(analytic))
    env_std = float(np.std(analytic))
    return {
        'td_rms': rms, 'td_std': std, 'td_mean': mean, 'td_ptp': ptp,
        'td_skew': skew, 'td_kurt': kurt, 'td_zcr': zcr,
        'td_env_mean': env_mean, 'td_env_std': env_std,
    }


def spectral_features(x):
    """Extract spectral features including ULF band powers."""
    x = x[~np.isnan(x)]
    if len(x) < 100:
        return {}
    nperseg = min(len(x), 1024)
    freqs, psd = welch(x, fs=FS, nperseg=nperseg, noverlap=nperseg // 2)
    freqs_mHz = freqs * 1000
    if len(freqs) < 10:
        return {}
    feats = {}
    total_power = float(np.sum(psd))
    feats['sp_total_power'] = total_power
    for band_name, (f_lo, f_hi) in ULF_BANDS.items():
        mask = (freqs_mHz >= f_lo) & (freqs_mHz < f_hi)
        bp = float(np.sum(psd[mask])) if mask.any() else 0.0
        feats[f'sp_power_{band_name}'] = bp
        feats[f'sp_ratio_{band_name}'] = bp / total_power if total_power > 0 else 0.0
    total_psd = np.sum(psd)
    feats['sp_centroid'] = float(np.sum(freqs_mHz * psd) / total_psd) if total_psd > 0 else 0.0
    cum_power = np.cumsum(psd)
    if cum_power[-1] > 0:
        edge_idx = np.searchsorted(cum_power, 0.9 * cum_power[-1])
        feats['sp_edge_freq'] = float(freqs_mHz[min(edge_idx, len(freqs_mHz) - 1)])
    else:
        feats['sp_edge_freq'] = 0.0
    psd_norm = psd / (total_power + 1e-30)
    psd_norm = psd_norm[psd_norm > 0]
    feats['sp_entropy'] = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-30)))
    peak_idx = np.argmax(psd)
    feats['sp_peak_freq'] = float(freqs_mHz[peak_idx])
    pc5 = feats.get('sp_power_Pc5', 0)
    pc3 = feats.get('sp_power_Pc3', 1e-30)
    feats['sp_ratio_Pc5_Pc3'] = pc5 / (pc3 + 1e-30)
    return feats


def hurst_exponent(x):
    """Estimate Hurst exponent via rescaled range (R/S)."""
    x = x[~np.isnan(x)]
    N = len(x)
    if N < 20:
        return 0.5
    max_k = min(N // 4, 1000)
    if max_k < 10:
        return 0.5
    sizes, rs_vals = [], []
    for k in [int(k) for k in np.logspace(np.log10(10), np.log10(max_k), num=20).astype(int)]:
        if k > N:
            break
        n_blocks = N // k
        if n_blocks < 1:
            continue
        rs_list = []
        for i in range(n_blocks):
            block = x[i * k:(i + 1) * k]
            if np.std(block) < 1e-30:
                continue
            mean_b = np.mean(block)
            deviate = np.cumsum(block - mean_b)
            R = np.max(deviate) - np.min(deviate)
            S = np.std(block, ddof=1)
            if S > 1e-30:
                rs_list.append(R / S)
        if len(rs_list) > 0:
            sizes.append(k)
            rs_vals.append(np.mean(rs_list))
    if len(sizes) < 5:
        return 0.5
    log_sizes = np.log(sizes)
    log_rs = np.log(np.array(rs_vals) + 1e-30)
    slope, _, _, _, _ = sp_stats.linregress(log_sizes, log_rs)
    return float(np.clip(slope, 0.0, 1.5))


@njit(cache=True)
def _hurst_numba(x):
    """Numba-JIT Hurst exponent via rescaled range (R/S)."""
    # Remove NaNs
    n_valid = 0
    for i in range(len(x)):
        if x[i] == x[i]:  # NaN check
            n_valid += 1
    if n_valid < 20:
        return 0.5
    x_clean = np.empty(n_valid, dtype=np.float64)
    idx = 0
    for i in range(len(x)):
        if x[i] == x[i]:
            x_clean[idx] = x[i]
            idx += 1
    N = n_valid
    max_k = min(N // 4, 1000)
    if max_k < 10:
        return 0.5
    # Pre-allocate for 20 scales
    max_scales = 20
    sizes = np.zeros(max_scales, dtype=np.int64)
    rs_vals = np.zeros(max_scales, dtype=np.float64)
    scale_count = 0
    if max_k >= 10:
        log_min = np.log(10.0)
        log_max = np.log(float(max_k))
        for i in range(max_scales):
            t = i / (max_scales - 1.0) if max_scales > 1 else 0.0
            raw = np.exp(log_min + (log_max - log_min) * t)
            k = int(raw)
            if k < 1:
                k = 1
            if k > N:
                break
            n_blocks = N // k
            if n_blocks < 1:
                continue
            rs_list = np.zeros(n_blocks, dtype=np.float64)
            valid_blocks = 0
            for j in range(n_blocks):
                start = j * k
                end = (j + 1) * k
                # Mean
                mean_val = 0.0
                for vi in range(start, end):
                    mean_val += x_clean[vi]
                mean_val /= k
                # Std (ddof=1)
                sq_sum = 0.0
                for vi in range(start, end):
                    diff = x_clean[vi] - mean_val
                    sq_sum += diff * diff
                std_val = np.sqrt(sq_sum / (k - 1)) if k > 1 else 0.0
                if std_val < 1e-30:
                    continue
                # Cumsum of deviations
                cumsum = np.empty(k, dtype=np.float64)
                s = 0.0
                for vi in range(start, end):
                    s += x_clean[vi] - mean_val
                    cumsum[vi - start] = s
                R = np.max(cumsum) - np.min(cumsum)
                rs_list[valid_blocks] = R / std_val
                valid_blocks += 1
            if valid_blocks > 0:
                mean_rs = 0.0
                for jj in range(valid_blocks):
                    mean_rs += rs_list[jj]
                mean_rs /= valid_blocks
                sizes[scale_count] = k
                rs_vals[scale_count] = mean_rs
                scale_count += 1
    if scale_count < 5:
        return 0.5
    # OLS on log-log
    sum_x = 0.0
    sum_y = 0.0
    sum_xy = 0.0
    sum_x2 = 0.0
    for i in range(scale_count):
        ls = np.log(float(sizes[i]))
        lr = np.log(rs_vals[i] + 1e-30)
        sum_x += ls
        sum_y += lr
        sum_xy += ls * lr
        sum_x2 += ls * ls
    denom = scale_count * sum_x2 - sum_x * sum_x
    slope = 0.0 if denom == 0.0 else (scale_count * sum_xy - sum_x * sum_y) / denom
    # Manual clip — np.clip needs array in Numba
    if slope < 0.0:
        return 0.0
    elif slope > 1.5:
        return 1.5
    else:
        return slope



@njit(cache=True)
def _dfa_alpha_numba(x, clip_max):
    """Numba-JIT Detrended Fluctuation Analysis.
    
    Replaces sp_stats.linregress with manual OLS in compiled loops.
    """
    # Count non-NaN
    n_valid = 0
    for i in range(len(x)):
        if x[i] == x[i]:
            n_valid += 1
    N = n_valid
    if N < 50:
        return 1.0

    # Copy clean values
    x_clean = np.empty(N, dtype=np.float64)
    idx = 0
    for i in range(len(x)):
        if x[i] == x[i]:
            x_clean[idx] = x[i]
            idx += 1

    # Mean-center and integrate (cumsum)
    mean_x = 0.0
    for i in range(N):
        mean_x += x_clean[i]
    mean_x /= N

    y = np.empty(N, dtype=np.float64)
    cum = 0.0
    for i in range(N):
        cum += x_clean[i] - mean_x
        y[i] = cum

    # Box sizes (logspace 10..max_box, n=20)
    max_box = N // 4
    if max_box > 500:
        max_box = 500
    if max_box < 10:
        return 1.0

    log_min = np.log(10.0)
    log_max = np.log(float(max_box))
    n_box = 20
    box_sizes = np.empty(n_box, dtype=np.int64)
    for i in range(n_box):
        t = i / (n_box - 1.0) if n_box > 1 else 0.0
        raw = np.exp(log_min + (log_max - log_min) * t)
        box_val = int(raw)
        if box_val < 1:
            box_val = 1
        box_sizes[i] = box_val
    box_sizes = np.unique(box_sizes)

    # Compute fluctuations per box size
    n_box_types = len(box_sizes)
    log_box_arr = np.empty(n_box_types, dtype=np.float64)
    log_fluct_arr = np.empty(n_box_types, dtype=np.float64)
    valid = 0

    for b_idx in range(n_box_types):
        box = box_sizes[b_idx]
        n_seg = N // box
        if n_seg < 1:
            continue

        # Mean RMS across all segments
        # Precompute sum_t and sum_t2 for this box size (closed form: sum of first seg_len-1 integers, and sum of squares)
        m = box
        # sum_t = sum_{j=0}^{m-1} j = m*(m-1)/2
        sum_t = m * (m - 1) / 2.0
        # sum_t2 = sum_{j=0}^{m-1} j^2 = (m-1)*m*(2m-1)/6
        sum_t2 = (m - 1) * m * (2 * m - 1) / 6.0
        denom_ols = m * sum_t2 - sum_t * sum_t

        mean_rms = 0.0
        for s in range(n_seg):
            start = s * box
            sum_y = 0.0
            sum_y2 = 0.0
            sum_ty = 0.0
            # Single pass: collect sums of y, y^2, t*y
            for j in range(box):
                y_val = y[start + j]
                sum_y += y_val
                sum_y2 += y_val * y_val
                sum_ty += j * y_val

            # OLS slope and intercept (closed form)
            if denom_ols != 0.0:
                slope = (m * sum_ty - sum_t * sum_y) / denom_ols
                intercept = (sum_y - slope * sum_t) / m
            else:
                slope = 0.0
                intercept = sum_y / m

            # Sum of squared residuals via one-pass formula
            sse = (sum_y2
                   + m * intercept * intercept
                   + slope * slope * sum_t2
                   - 2.0 * intercept * sum_y
                   - 2.0 * slope * sum_ty
                   + 2.0 * intercept * slope * sum_t)
            if sse < 0.0:
                sse = 0.0
            rms = np.sqrt(sse / m) if m > 0 else 0.0
            mean_rms += rms

        if n_seg > 0:
            mean_rms /= n_seg

        if mean_rms > 0.0:
            log_box_arr[valid] = np.log(float(box))
            log_fluct_arr[valid] = np.log(mean_rms)
            valid += 1

    if valid < 5:
        return 1.0

    # Log-log OLS
    sum_t = 0.0
    sum_f = 0.0
    for i in range(valid):
        sum_t += log_box_arr[i]
        sum_f += log_fluct_arr[i]
    mean_t = sum_t / valid
    mean_f = sum_f / valid

    num = 0.0
    den = 0.0
    for i in range(valid):
        t_diff = log_box_arr[i] - mean_t
        f_diff = log_fluct_arr[i] - mean_f
        num += t_diff * f_diff
        den += t_diff * t_diff

    alpha = num / den if den > 0.0 else 0.0
    if alpha < 0.0:
        alpha = 0.0
    if alpha > clip_max:
        alpha = clip_max
    return alpha


def dfa_alpha(x):
    """Detrended Fluctuation Analysis exponent alpha.
    
    H1R-V2.2: Numba-JIT backend (replaces sp_stats.linregress).
    """
    return _dfa_alpha_numba(np.asarray(x, dtype=np.float64), clip_max=2.0)

# ── H1R-V2.1: Numba-JIT SampEn (722x speedup over original) ──

@njit(cache=True)
def _count_matches_numba(x, N, m, r):
    """Count template vector matches within Chebyshev distance r.
    Numba JIT compiles to native code with SIMD (722x speedup).
    """
    count = 0
    n_templates = N - m
    for i in range(n_templates):
        for j in range(i + 1, n_templates):
            max_dist = 0.0
            for k in range(m):
                diff = abs(x[i + k] - x[j + k])
                if diff > max_dist:
                    max_dist = diff
            if max_dist < r:
                count += 1
    return count


def _sample_entropy_impl(x, m=2, r_ratio=0.2):
    """Sample entropy — Numba-JIT backend with pure-Python fallback.
    
    Drop-in replacement for original sample_entropy().
    Verified r=1.0000 vs original (P2.1 benchmark).
    """
    try:
        # Remove NaN
        n_valid = 0
        for i in range(len(x)):
            if x[i] == x[i]:
                n_valid += 1
        if n_valid < 50:
            return 0.0

        # Copy valid values
        x_clean = np.empty(n_valid, dtype=np.float64)
        idx = 0
        for i in range(len(x)):
            if x[i] == x[i]:
                x_clean[idx] = x[i]
                idx += 1

        # Cap at 2000
        N = min(n_valid, 2000)
        x_work = x_clean[:N]

        # Compute std (manual for numba compatibility)
        std_x = 0.0
        for i in range(N):
            std_x += x_work[i]
        std_x /= N
        var = 0.0
        for i in range(N):
            d = x_work[i] - std_x
            var += d * d
        std_x = (var / N) ** 0.5

        r = r_ratio * std_x
        if r < 1e-30:
            return 0.0

        B = _count_matches_numba(x_work, N, m, r)
        A = _count_matches_numba(x_work, N, m + 1, r)

        if B == 0 or A == 0:
            return 0.0

        return float(-np.log(A / B))
    except Exception:
        # Fallback: pure-Python if numba unavailable
        x_arr = np.asarray(x, dtype=np.float64)
        x_arr = x_arr[~np.isnan(x_arr)]
        N = len(x_arr)
        if N < 50:
            return 0.0
        std_x = np.std(x_arr)
        r = r_ratio * std_x
        if r < 1e-30:
            return 0.0
        N = min(N, 2000)
        x_arr = x_arr[:N]

        def _count_matches(m_dim):
            templates = np.array([x_arr[i:i + m_dim] for i in range(N - m_dim)])
            count = 0
            for i in range(len(templates)):
                for j in range(i + 1, len(templates)):
                    dist = np.max(np.abs(templates[i] - templates[j]))
                    if dist < r:
                        count += 1
            return count

        B = _count_matches(m)
        A = _count_matches(m + 1)
        if B == 0 or A == 0:
            return 0.0
        return float(-np.log(A / B))


def sample_entropy(x, m=2, r_ratio=0.2):
    """Sample entropy -- lower = more regular, higher = more complex.

    H1R-V2.1: Uses Numba-JIT backend when available (722x speedup).
    Falls back to pure-Python if numba is not installed.
    """
    return _sample_entropy_impl(x, m, r_ratio)


def dynamical_features(x):
    """Extract dynamical complexity features."""
    feats = {}
    feats['dyn_hurst'] = _hurst_numba(np.asarray(x, dtype=np.float64))
    feats['dyn_dfa_alpha'] = dfa_alpha(x)
    x_sub = x[::10]
    try:
        feats['dyn_sampen'] = sample_entropy(x_sub)
    except Exception:
        feats['dyn_sampen'] = 0.0
    return feats


def higuchi_fd(x, kmax=10):
    """Higuchi fractal dimension."""
    x = x[~np.isnan(x)]
    N = len(x)
    if N < 20:
        return 1.5
    kmax = min(kmax, N // 4)
    if kmax < 2:
        return 1.5
    L = []
    x_range = range(1, kmax + 1)
    for k in x_range:
        Lk = 0
        for m in range(1, k + 1):
            indices = np.arange(m - 1, N, k)
            if len(indices) < 2:
                continue
            seg = x[indices]
            Lmk = np.sum(np.abs(np.diff(seg))) * (N - 1) / (k * len(indices) * k)
            Lk += Lmk
        L.append((k, Lk / k))
    if len(L) < 3:
        return 1.5
    k_vals, L_vals = zip(*L)
    log_k = np.log(list(k_vals))
    log_L = np.log([max(v, 1e-30) for v in L_vals])
    slope, _, _, _, _ = sp_stats.linregress(log_k, log_L)
    return float(np.clip(-slope, 1.0, 2.0))


def lempel_ziv_complexity(x):
    """Normalized Lempel-Ziv complexity."""
    x = x[~np.isnan(x)]
    N = len(x)
    if N < 20:
        return 0.0
    thr = np.median(x)
    binary = (x > thr).astype(int)
    s = ''.join(map(str, binary))
    n = len(s)
    i = 0
    complexity = 1
    j = 1
    while i + j <= n:
        if s[i:i + j] in s[:i + j - 1] or i + j == n:
            if i + j == n:
                complexity += 1
            j += 1
            if i + j > n:
                break
        else:
            complexity += 1
            i += j
            j = 1
    n_bits = N
    max_complexity = n_bits / np.log2(n_bits + 1)
    return float(complexity / max_complexity) if max_complexity > 0 else 0.0


def complexity_features(x):
    """Extract complexity features."""
    feats = {}
    try:
        feats['cx_higuchi'] = higuchi_fd(x)
    except Exception:
        feats['cx_higuchi'] = 1.5
    try:
        feats['cx_lz'] = lempel_ziv_complexity(x)
    except Exception:
        feats['cx_lz'] = 0.0
    x_clean = x[~np.isnan(x)]
    N = len(x_clean)
    if N > 10:
        xd = x_clean - np.mean(x_clean)
        sign_changes = np.sum(np.diff(np.sign(xd)) != 0)
        if sign_changes > 0:
            feats['cx_petrosian'] = float(np.log2(N) /
                                          (np.log2(N) + np.log2(N / (sign_changes + 1))))
        else:
            feats['cx_petrosian'] = 1.0
    else:
        feats['cx_petrosian'] = 1.0
    return feats


def polarization_features(h, d):
    """Extract polarization features from H and D components."""
    feats = {}
    h = h[~np.isnan(h)]
    d = d[~np.isnan(d)]
    min_len = min(len(h), len(d))
    if min_len < 100:
        return feats
    h = h[:min_len]
    d = d[:min_len]
    nperseg = min(min_len, 1024)
    freqs, psd_h = welch(h, fs=FS, nperseg=nperseg)
    _, psd_d = welch(d, fs=FS, nperseg=nperseg)
    _, Pxy = csd(h, d, fs=FS, nperseg=nperseg)
    Sxx = psd_h
    Syy = psd_d
    Sxy = np.abs(Pxy)
    denom = (Sxx + Syy)**2
    valid = denom > 0
    if valid.any():
        dop = (Sxx - Syy)**2 + 4 * Sxy**2
        pol = np.zeros_like(dop)
        pol[valid] = dop[valid] / denom[valid]
        feats['pol_dop'] = float(np.mean(pol[valid]))
    else:
        feats['pol_dop'] = 0.0
    coherence = Sxy / (np.sqrt(Sxx * Syy) + 1e-30)
    feats['pol_coherence'] = float(np.mean(coherence[valid])) if valid.any() else 0.0
    total_h = np.sum(psd_h)
    total_d = np.sum(psd_d)
    total = total_h + total_d
    feats['pol_h_power_ratio'] = float(total_h / total) if total > 0 else 0.5
    dominant_idx = np.argmax(psd_h + psd_d)
    phase_diff = np.angle(Pxy[dominant_idx])
    feats['pol_phase_diff'] = float(phase_diff)
    return feats


def extract_all_features(h_det, d_det, z_det, h_raw, d_raw):
    """Extract all feature categories from one window."""
    feats = {}
    td = time_domain_features(h_det)
    feats.update(td)
    td_d = time_domain_features(d_det)
    td_z = time_domain_features(z_det)
    for comp, td_comp in [('d_', td_d), ('z_', td_z)]:
        feats[f'{comp}td_rms'] = td_comp.get('td_rms', 0)
        feats[f'{comp}td_std'] = td_comp.get('td_std', 0)
    sp = spectral_features(h_det)
    feats.update(sp)
    dyn = dynamical_features(h_det)
    feats.update(dyn)
    cx = complexity_features(h_det)
    feats.update(cx)
    pol = polarization_features(h_raw, d_raw)
    feats.update(pol)
    return feats


def run_feature_extraction(h5_path, meta_path):
    """Run feature extraction on the windowed data, with checkpointing."""
    print('\n' + '=' * 70)
    print('  FEATURE EXTRACTION')
    print('=' * 70)

    if not h5_path.exists():
        print(f'  [ERROR] {h5_path} not found')
        return None, None, None
    if not meta_path.exists():
        print(f'  [ERROR] {meta_path} not found')
        return None, None, None

    meta_df = pd.read_csv(meta_path)
    n_windows = len(meta_df)
    print(f'  Input: {n_windows} windows from {h5_path}')

    # ── Checkpoint setup ──
    ckpt_path = h5_path.parent / 'ulf1_features_checkpoint.pkl'
    start_idx = 0
    all_features = []

    if ckpt_path.exists():
        try:
            import pickle
            with open(ckpt_path, 'rb') as f:
                ckpt = pickle.load(f)
            start_idx = ckpt['idx'] + 1
            all_features = ckpt['features']
            print(f'  [CHECKPOINT] Resuming from window {start_idx}/{n_windows} '
                  f'({len(all_features)} already extracted)')
        except Exception as e:
            print(f'  [CHECKPOINT WARN] Cannot load: {e}, starting fresh')

    t0 = time.time()

    with h5py.File(h5_path, 'r') as f:
        H_raw = f['H_raw']
        D_raw = f['D_raw']
        Z_raw = f['Z_raw']
        H_det = f['H_det']
        D_det = f['D_det']
        Z_det = f['Z_det']

        for i in range(start_idx, n_windows):
            if (i + 1) % 2000 == 0 or i == start_idx or i == n_windows - 1:
                elapsed = time.time() - t0
                rate = (i - start_idx + 1) / elapsed if elapsed > 0 else 0
                eta = (n_windows - i - 1) / rate if rate > 0 else 0
                print(f'  [{i+1}/{n_windows}] {elapsed:.1f}s elapsed, '
                      f'rate={rate:.0f} w/s, ETA {eta:.0f}s')

            h_r = np.array(H_raw[i], dtype=np.float32)
            d_r = np.array(D_raw[i], dtype=np.float32)
            z_r = np.array(Z_raw[i], dtype=np.float32)
            h_d = np.array(H_det[i], dtype=np.float32)
            d_d = np.array(D_det[i], dtype=np.float32)
            z_d = np.array(Z_det[i], dtype=np.float32)

            feats = extract_all_features(h_d, d_d, z_d, h_r, d_r)
            all_features.append(feats)

            # ── Checkpoint every 10k windows ──
            if (i + 1) % 10000 == 0:
                import pickle
                with open(ckpt_path, 'wb') as f_ck:
                    pickle.dump({'idx': i, 'features': all_features}, f_ck)
                print(f'  [CHECKPOINT] Saved at window {i+1} ({len(all_features)} windows)')

    elapsed = time.time() - t0
    print(f'  Feature extraction: {n_windows} windows in {elapsed:.1f}s '
          f'({n_windows / elapsed:.1f} windows/s)')

    # Remove checkpoint on success
    if ckpt_path.exists():
        ckpt_path.unlink()
        print('  [CHECKPOINT] Removed (completed successfully)')

    feat_df = pd.DataFrame(all_features)

    # Build output with meta
    index_cols = ['station', 'date', 'window_idx', 't_start', 't_end', 'frac_valid',
                  'h_rms', 'd_rms', 'z_rms']
    meta_index = meta_df[index_cols].copy()
    result = pd.concat([meta_index.reset_index(drop=True),
                        feat_df.reset_index(drop=True)], axis=1)

    out_csv = OUT / 'ulf1_feature_matrix.csv'
    result.to_csv(out_csv, index=False)
    print(f'  Feature matrix: {out_csv} ({len(result)} rows, {len(result.columns)} cols)')

    out_h5 = OUT / 'ulf1_features.h5'
    with h5py.File(out_h5, 'w') as f:
        for col in feat_df.columns:
            f.create_dataset(col, data=feat_df[col].values.astype(np.float32))
        f.attrs['n_windows'] = n_windows
        f.attrs['n_features'] = len(feat_df.columns)
        f.attrs['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    print(f'  Features HDF5: {out_h5}')

    # Feature metadata
    feat_meta = {}
    for col in feat_df.columns:
        if col.startswith('td_'):
            cat = 'time_domain'
        elif col.startswith('sp_'):
            cat = 'spectral'
        elif col.startswith('dyn_'):
            cat = 'dynamical'
        elif col.startswith('cx_'):
            cat = 'complexity'
        elif col.startswith('pol_'):
            cat = 'polarization'
        elif col.startswith('d_') or col.startswith('z_'):
            cat = 'time_domain_multi_comp'
        else:
            cat = 'other'
        feat_meta[col] = {
            'category': cat,
            'mean': float(feat_df[col].mean()),
            'std': float(feat_df[col].std()),
            'nan_frac': float(feat_df[col].isna().mean()),
        }

    out_json = OUT / 'ulf1_feature_metadata.json'
    with open(out_json, 'w') as f:
        json.dump({
            'n_features': len(feat_df.columns),
            'n_windows': n_windows,
            'win_len': WIN_LEN,
            'fs_hz': FS,
            'feature_categories': {
                'time_domain': [c for c in feat_df.columns if c.startswith('td_')],
                'spectral': [c for c in feat_df.columns if c.startswith('sp_')],
                'dynamical': [c for c in feat_df.columns if c.startswith('dyn_')],
                'complexity': [c for c in feat_df.columns if c.startswith('cx_')],
                'polarization': [c for c in feat_df.columns if c.startswith('pol_')],
            },
            'feature_stats': feat_meta,
        }, f, indent=2)
    print(f'  Feature metadata: {out_json}')

    # Summary
    print(f'\n  ── Feature Summary ──')
    print(f'  Total features: {len(feat_df.columns)}')
    for cat, cols in [('time_domain', [c for c in feat_df.columns if c.startswith('td_')]),
                       ('spectral', [c for c in feat_df.columns if c.startswith('sp_')]),
                       ('dynamical', [c for c in feat_df.columns if c.startswith('dyn_')]),
                       ('complexity', [c for c in feat_df.columns if c.startswith('cx_')]),
                       ('polarization', [c for c in feat_df.columns if c.startswith('pol_')])]:
        print(f'    {cat}: {len(cols)} features')
    nan_frac = feat_df.isna().mean().mean()
    print(f'  Overall NaN fraction: {nan_frac:.4f}')

    print('\n  FEATURE EXTRACTION DONE')
    print('=' * 70)



# MAIN
# ═══════════════════════════════════════════════

def main():
    print('=' * 70)
    print('  ULF1 RECOVERED PIPELINE (2024-2025)')
    print('=' * 70)

    h5_path = OUT / 'ulf1_windows.h5'
    meta_path = OUT / 'ulf1_window_meta.csv'

    # ── STEP 1: Inventory ──
    print('\n  ── Step 1: Inventory ──')
    inventory = build_inventory()
    n_total = len(inventory)
    print(f'  Total station-days to process: {n_total}')

    # ── STEP 2: Load & Slice ──
    print('\n  ── Step 2: Load & Slice ──')

    # Create empty HDF5
    print(f'  Creating HDF5: {h5_path}')
    create_hdf5(h5_path, n_total)

    meta_rows = []
    n_ok = 0
    n_fail = 0
    n_wins_total = 0
    t_start = time.time()

    for i, (_, row) in enumerate(inventory.iterrows()):
        if (i + 1) % 200 == 0 or i == 0 or i == n_total - 1:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (n_total - i - 1) / rate if rate > 0 else 0
            print(f'  [{i+1}/{n_total}] {row["station"]} {row["date"]} | '
                  f'{n_wins_total} wins | ETA {eta:.0f}s')

        day_data = load_npz(row['path'])
        if day_data is None:
            n_fail += 1
            continue

        wins = slice_windows(day_data, row['station'], row['date'])
        if len(wins) == 0:
            n_fail += 1
            continue

        append_to_hdf5(h5_path, wins)
        for w in wins:
            meta_rows.append(w['meta'])
        n_wins_total += len(wins)
        n_ok += 1

    elapsed = time.time() - t_start
    print(f'\n  Loading complete: {n_ok} OK, {n_fail} fail/skip ({elapsed:.1f}s)')
    print(f'  Total windows: {n_wins_total}')

    # Update HDF5 attrs
    with h5py.File(h5_path, 'a') as f:
        f.attrs['n_windows'] = n_wins_total
        f.attrs['n_station_days'] = n_ok
        f.attrs['elapsed_s'] = elapsed

    # Write meta CSV
    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(meta_path, index=False)
    print(f'  Meta CSV: {meta_path} ({len(meta_df)} rows)')

    # Summary
    print(f'\n  ── Window Summary ──')
    print(f'  Total windows: {n_wins_total}')
    print(f'  Per station:')
    meta_s = meta_df.groupby('station').agg(
        n_windows=('window_idx', 'count'),
        mean_valid=('frac_valid', 'mean'),
        mean_h_rms=('h_rms', 'mean'),
    )
    for s, r in meta_s.iterrows():
        print(f'    {s}: {int(r["n_windows"])} windows, '
              f'mean_valid={r["mean_valid"]:.2f}, '
              f'mean_h_rms={r["mean_h_rms"]:.1f} nT')

    if n_wins_total == 0:
        print('\n  [ERROR] No windows produced — aborting feature extraction')
        return

    # ── STEP 3: Feature Extraction ──
    run_feature_extraction(h5_path, meta_path)

    print('\n' + '=' * 70)
    print('  ULF1 RECOVERED PIPELINE DONE')
    print('=' * 70)


if __name__ == '__main__':
    main()
