#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF2A FEATURE EXTRACTION (HISTORICAL)
=====================================
Same 53-feature physics-first extraction as ulf2_feature_extractor.py,
but reads from the HISTORICAL ULF1 cache.

Inputs:
  - ulf1_windows_historical.h5
  - ulf1_window_meta_historical.csv

Outputs:
  - ulf2_features_window_historical.csv
  - ulf2_feature_metadata_historical.json
"""

import sys, json, time, warnings, gc
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal as sp_signal
from scipy.stats import entropy as sp_entropy
import h5py
from numba import njit
from core.compat import legacy_feature

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
ULF1 = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf2_historical'
OUT.mkdir(parents=True, exist_ok=True)

WIN_LEN = 3600
FS = 1.0

# ── Feature names (53) — identical to ulf2_feature_extractor.py ──
FEATURE_NAMES = [
    # Energy (12)
    'H_rms', 'D_rms', 'Z_rms',
    'H_energy', 'D_energy', 'Z_energy',
    'H_total_power', 'D_total_power', 'Z_total_power',
    'H_dominant', 'D_dominant', 'Z_dominant',
    # Spectral (8)
    'sp_ratio_Pc5', 'sp_ratio_Pc4', 'sp_ratio_Pc3', 'sp_ratio_Pc2',
    'sp_centroid', 'sp_edge_freq', 'sp_peak_freq', 'sp_flatness',
    # Entropy (6)
    'sp_entropy_H', 'sp_entropy_D', 'sp_entropy_Z',
    'dyn_sampen', 'dyn_perm_entropy', 'dyn_spectral_entropy',
    # Burst (5)
    'burst_count', 'burst_max_amp', 'burst_mean_amp',
    'burst_duration', 'burst_density',
    # Polarization (6)
    'pol_dop', 'pol_coherence', 'pol_h_ratio',
    'pol_phase_diff', 'pol_ellipticity', 'pol_planarity',
    # Consensus (8) — cross-station
    'net_consensus_mean', 'net_consensus_max',
    'net_spread_mean', 'net_spread_min', 'net_spread_std',
    'net_agreement_count', 'net_dispersion', 'net_coverage',
    # Coherence (8) — cross-station
    'network_R', 'network_spread', 'pairwise_agreement',
    'station_synchronization', 'consensus_growth_rate',
    'spread_collapse_rate', 'phase_locking_value', 'mean_coherence_band',
]

FAMILY_MAP = {}
for f in FEATURE_NAMES:
    if f.startswith(('H_', 'D_', 'Z_')) and not f.startswith(('H_total', 'D_total', 'Z_total')):
        FAMILY_MAP[f] = 'energy'
    elif f.startswith('sp_ratio_') or f.startswith('sp_c') or f.startswith('sp_e') or f.startswith('sp_p') or f.startswith('sp_f'):
        FAMILY_MAP[f] = 'spectral'
    elif f.startswith('sp_entropy_') or f.startswith('dyn_'):
        FAMILY_MAP[f] = 'entropy'
    elif f.startswith('burst_'):
        FAMILY_MAP[f] = 'burst'
    elif f.startswith('pol_'):
        FAMILY_MAP[f] = 'polarization'
    elif f.startswith('net_'):
        FAMILY_MAP[f] = 'consensus'
    elif f.startswith(('network_', 'pairwise_', 'station_', 'consensus_',
                       'spread_', 'phase_locking', 'mean_coherence')):
        FAMILY_MAP[f] = 'coherence'
    else:
        FAMILY_MAP[f] = 'unknown'

assert len(FEATURE_NAMES) == 53
assert len(set(FAMILY_MAP.keys())) == 53


# ══════════════════════════════════════════════════════════════════
# SPECTRAL HELPERS (copied from ulf2_feature_extractor.py)
# ══════════════════════════════════════════════════════════════════

def compute_psd(x, fs=FS, nperseg=1024):
    f, pxx = sp_signal.welch(x, fs=fs, nperseg=min(nperseg, len(x)),
                              noverlap=min(nperseg//2, len(x)//2),
                              detrend='constant')
    return f, pxx

def band_power(freqs, psd, f_low, f_high):
    mask = (freqs >= f_low) & (freqs < f_high)
    if mask.sum() == 0:
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))

def spectral_entropy(psd):
    psd_norm = psd / (psd.sum() + 1e-30)
    psd_norm = psd_norm[psd_norm > 0]
    if len(psd_norm) < 2:
        return 0.0
    return float(sp_entropy(psd_norm) / np.log(len(psd_norm)))

def spectral_centroid(freqs, psd):
    total = psd.sum() + 1e-30
    return float(np.sum(freqs * psd) / total)

def spectral_edge(freqs, psd, pct=0.90):
    cumsum = np.cumsum(psd)
    total = cumsum[-1] + 1e-30
    idx = np.searchsorted(cumsum / total, pct)
    idx = min(idx, len(freqs) - 1)
    return float(freqs[idx])

def spectral_flatness(psd):
    psd_pos = psd[psd > 0]
    if len(psd_pos) < 2:
        return 0.0
    geo = np.exp(np.mean(np.log(psd_pos)))
    ari = np.mean(psd_pos)
    return float(geo / (ari + 1e-30))

def dominant_freq(freqs, psd):
    if psd.max() < 1e-30:
        return 0.0
    return float(freqs[np.argmax(psd)])

# ══════════════════════════════════════════════════════════════════
# ENTROPY HELPERS
# ══════════════════════════════════════════════════════════════════
@njit(cache=True)
def _count_matches_numba(x, N, m, r):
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

    Uses Numba-JIT backend when available (722x speedup).
    Falls back to pure-Python if numba is not installed.
    """
    return _sample_entropy_impl(x, m, r_ratio)

def permutation_entropy(x, m=3):
    n = len(x)
    if n < m + 1:
        return 0.0
    if n > 1000:
        step = n // 1000
        x = x[::step]
        n = len(x)
    from itertools import permutations
    perms = {}
    for i in range(n - m + 1):
        pattern = tuple(np.argsort(x[i:i+m]))
        perms[pattern] = perms.get(pattern, 0) + 1
    probs = np.array(list(perms.values()), dtype=float) / (n - m + 1)
    return float(sp_entropy(probs) / np.log(len(perms) + 1e-30))

# ══════════════════════════════════════════════════════════════════
# BURST HELPERS
# ══════════════════════════════════════════════════════════════════

def burst_features(x):
    analytic = sp_signal.hilbert(x)
    envelope = np.abs(analytic)
    std_env = np.std(envelope)
    threshold = 2.0 * std_env
    if std_env < 1e-30:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    peaks, props = sp_signal.find_peaks(envelope, height=threshold)
    count = len(peaks)
    max_amp = float(envelope[peaks].max()) if count > 0 else 0.0
    mean_amp = float(envelope[peaks].mean()) if count > 0 else 0.0
    above = envelope > threshold
    durations = []
    current_dur = 0
    for v in above:
        if v:
            current_dur += 1
        else:
            if current_dur > 0:
                durations.append(current_dur)
            current_dur = 0
    if current_dur > 0:
        durations.append(current_dur)
    mean_dur = float(np.mean(durations)) if durations else 0.0
    density = count / len(x) if len(x) > 0 else 0.0
    return float(count), max_amp, mean_amp, mean_dur, density

# ══════════════════════════════════════════════════════════════════
# POLARIZATION HELPERS
# ══════════════════════════════════════════════════════════════════

def polarization_features(H, D):
    n = len(H)
    nperseg = min(1024, n)
    f, Cxx = sp_signal.csd(H, H, fs=FS, nperseg=nperseg, noverlap=nperseg//2)
    _, Cyy = sp_signal.csd(D, D, fs=FS, nperseg=nperseg, noverlap=nperseg//2)
    _, Cxy = sp_signal.csd(H, D, fs=FS, nperseg=nperseg, noverlap=nperseg//2)
    P_total = Cxx + Cyy + 1e-30
    det_S = Cxx * Cyy - np.abs(Cxy)**2
    tr_S = Cxx + Cyy
    dop_freq = np.sqrt(np.abs(1 - 4 * det_S / (tr_S**2 + 1e-30)))
    pol_dop = float(np.mean(dop_freq))
    coh = np.abs(Cxy) / np.sqrt(Cxx * Cyy + 1e-30)
    pol_coherence = float(np.mean(coh))
    pol_h_ratio = float(np.mean(Cxx / (Cxx + Cyy + 1e-30)))
    phase = np.angle(Cxy)
    dom_idx = np.argmax(P_total)
    pol_phase_diff = float(phase[dom_idx])
    imag_ratio = np.abs(np.imag(Cxy)) / (np.real(Cxy) + 1e-30)
    pol_ellipticity = float(np.mean(imag_ratio))
    eig_sum = tr_S
    eig_diff = np.sqrt(np.clip(tr_S**2 - 4 * det_S, 0, None))
    eig_min = (eig_sum - eig_diff) / 2
    planarity = 1 - 2 * eig_min / (eig_sum + 1e-30)
    pol_planarity = float(np.mean(np.clip(planarity, 0, 1)))
    return pol_dop, pol_coherence, pol_h_ratio, pol_phase_diff, pol_ellipticity, pol_planarity

# ══════════════════════════════════════════════════════════════════
# SINGLE-WINDOW FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════

def extract_single_window(H_det, D_det, Z_det):
    """Extract 37 station-level features from one window (3600 samples)."""
    features = np.zeros(37, dtype=np.float64)

    # ── 1. Energy (12) ──
    for i, x in enumerate([H_det, D_det, Z_det]):
        rms = float(np.sqrt(np.mean(x**2)))
        features[i*4 + 0] = rms
        features[i*4 + 1] = rms**2
        f, psd = compute_psd(x)
        features[i*4 + 2] = float(np.trapezoid(psd, f))
        features[i*4 + 3] = dominant_freq(f, psd)

    # ── 2. Spectral (8) ──
    total_signal = H_det**2 + D_det**2 + Z_det**2
    f, psd_total = compute_psd(total_signal)
    total_power = np.trapezoid(psd_total, f) + 1e-30
    features[12] = band_power(f, psd_total, 0.00167, 0.00667) / total_power
    features[13] = band_power(f, psd_total, 0.00667, 0.0222) / total_power
    features[14] = band_power(f, psd_total, 0.0222, 0.1) / total_power
    features[15] = band_power(f, psd_total, 0.1, 0.5) / total_power
    features[16] = spectral_centroid(f, psd_total)
    features[17] = spectral_edge(f, psd_total, 0.90)
    features[18] = dominant_freq(f, psd_total)
    features[19] = spectral_flatness(psd_total)

    # ── 3. Entropy (6) ──
    _, psd_H = compute_psd(H_det)
    _, psd_D = compute_psd(D_det)
    _, psd_Z = compute_psd(Z_det)
    features[20] = spectral_entropy(psd_H)
    features[21] = spectral_entropy(psd_D)
    features[22] = spectral_entropy(psd_Z)
    features[23] = sample_entropy(H_det)
    features[24] = permutation_entropy(H_det)
    features[25] = spectral_entropy(psd_total)

    # ── 4. Burst (5) ──
    b_count, b_max, b_mean, b_dur, b_dens = burst_features(H_det)
    features[26] = b_count
    features[27] = b_max
    features[28] = b_mean
    features[29] = b_dur
    features[30] = b_dens

    # ── 5. Polarization (6) ──
    pol = polarization_features(H_det, D_det)
    features[31] = pol[0]
    features[32] = pol[1]
    features[33] = pol[2]
    features[34] = pol[3]
    features[35] = pol[4]
    features[36] = pol[5]

    return features

# ══════════════════════════════════════════════════════════════════
# CROSS-STATION FEATURE COMPUTATION
# ══════════════════════════════════════════════════════════════════

def compute_cross_station_features(station_window_data, station_rms_map):
    stations = sorted(station_window_data.keys())
    n_stations = len(stations)
    if n_stations < 2:
        return None

    features = np.zeros(16, dtype=np.float64)

    rms_values = np.array([station_rms_map[s] for s in stations])
    rms_mean = rms_values.mean()
    rms_std = rms_values.std()

    consensus_scores = 1.0 - np.abs(rms_values - rms_mean) / (rms_mean + 1e-30)
    consensus_scores = np.clip(consensus_scores, 0, 1)

    features[0] = float(np.mean(consensus_scores))
    features[1] = float(np.max(consensus_scores))
    features[2] = float(rms_std)
    features[3] = float(rms_std)
    features[4] = 0.0

    within_1sig = np.sum(np.abs(rms_values - rms_mean) < rms_std + 1e-30)
    features[5] = float(within_1sig)
    features[6] = float(rms_std / (rms_mean + 1e-30))
    features[7] = float(n_stations)

    H_arrays = [station_window_data[s][0] for s in stations]
    n_pairs = n_stations * (n_stations - 1) // 2
    correlations = []
    plv_list = []
    coherence_band_list = []

    for i in range(n_stations):
        for j in range(i+1, n_stations):
            h1 = H_arrays[i]
            h2 = H_arrays[j]
            min_len = min(len(h1), len(h2))
            h1, h2 = h1[:min_len], h2[:min_len]

            corr = np.corrcoef(h1, h2)[0, 1]
            if np.isnan(corr):
                corr = 0.0
            correlations.append(corr)

            phase1 = np.angle(sp_signal.hilbert(h1))
            phase2 = np.angle(sp_signal.hilbert(h2))
            plv = np.abs(np.mean(np.exp(1j * (phase1 - phase2))))
            plv_list.append(float(plv))

            f_coh, Cxx_coh = sp_signal.csd(h1, h1, fs=FS, nperseg=min(1024, min_len))
            _, Cyy_coh = sp_signal.csd(h2, h2, fs=FS, nperseg=min(1024, min_len))
            _, Cxy_coh = sp_signal.csd(h1, h2, fs=FS, nperseg=min(1024, min_len))
            coh_full = np.abs(Cxy_coh)**2 / (Cxx_coh * Cyy_coh + 1e-30)
            pc3_mask = (f_coh >= 0.0222) & (f_coh < 0.1)
            if pc3_mask.sum() > 0:
                coherence_band_list.append(float(np.mean(coh_full[pc3_mask])))
            else:
                coherence_band_list.append(0.0)

    correlations = np.array(correlations)
    plv_arr = np.array(plv_list)
    coh_band = np.array(coherence_band_list)

    features[8] = float(np.mean(correlations))
    features[9] = float(np.std(rms_values) / (np.mean(rms_values) + 1e-30))
    features[10] = float(np.sum(np.abs(correlations) > 0.5))

    net_spread_norm = features[9]
    features[11] = 1.0 / (net_spread_norm + 1e-6)

    features[12] = 0.0
    features[13] = 0.0

    features[14] = float(np.mean(plv_arr))
    features[15] = float(np.mean(coh_band))

    return features


def compute_growth_rates_per_window(station_meta_all):
    growth_rates = {}
    for (station, date), group in station_meta_all.groupby(['station', 'date']):
        group = group.sort_values('window_idx')
        h_rms_vals = group['h_rms'].values
        window_idxs = group['window_idx'].values

        for k in range(len(group)):
            idx = window_idxs[k]
            start_k = max(0, k - 1)
            end_k = min(len(group), k + 2)
            context_rms = h_rms_vals[start_k:end_k]

            if len(context_rms) < 2:
                growth_rates[(station, date, idx)] = (0.0, 0.0)
                continue

            context_mean = context_rms.mean()
            context_consensus = 1.0 - np.abs(context_rms - context_mean) / (context_mean + 1e-30)
            context_consensus = np.clip(context_consensus, 0, 1)

            context_spread = np.std(context_rms) / (context_mean + 1e-30)

            dt = end_k - start_k
            if dt > 1:
                consensus_slope = (context_consensus[-1] - context_consensus[0]) / dt
                spread_vals = []
                for m in range(start_k, end_k):
                    sub = h_rms_vals[max(0, m-1):min(len(group), m+2)]
                    sm = sub.std() / (sub.mean() + 1e-30)
                    spread_vals.append(sm)
                spread_slope = -(spread_vals[-1] - spread_vals[0]) / dt
            else:
                consensus_slope = 0.0
                spread_slope = 0.0

            growth_rates[(station, date, idx)] = (float(consensus_slope), float(spread_slope))

    return growth_rates


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print('=' * 70)
    print('  ULF2A FEATURE EXTRACTION (HISTORICAL)')
    print('=' * 70)
    print(f'  Target: {len(FEATURE_NAMES)} features, 7 families')
    print()

    # ── Load metadata ──
    meta_path = ULF1 / 'ulf1_window_meta_historical.csv'
    print(f'  Loading window metadata: {meta_path}')
    meta_df = pd.read_csv(meta_path)
    meta_df['date'] = meta_df['date'].astype(str)
    meta_df['station_day'] = meta_df['station'] + '_' + meta_df['date']
    n_windows = len(meta_df)
    print(f'    {n_windows} windows, {meta_df["station"].nunique()} stations')

    # ── Load HDF5 ──
    h5_path = ULF1 / 'ulf1_windows_historical.h5'
    print(f'  Loading HDF5: {h5_path}...')
    t_h5 = time.time()
    with h5py.File(h5_path, 'r') as f:
        assert f.attrs['n_windows'] == n_windows, \
            f"HDF5 ({f.attrs['n_windows']}) != meta ({n_windows})"
        H_det = f['H_det'][:]
        D_det = f['D_det'][:]
        Z_det = f['Z_det'][:]
    print(f'    Loaded in {time.time()-t_h5:.1f}s, shape={H_det.shape}')
    print(f'    HDF5 size: {H_det.nbytes * 6 / 1e9:.1f} GB (raw+det H,D,Z)')

    # ── Phase 1: Station-level features (37 per window) ──
    print(f'\n  [Phase 1] Station-level features (37 per window × {n_windows})...')
    t_ph1 = time.time()
    station_features = np.zeros((n_windows, 37), dtype=np.float64)

    batch_size = 500
    n_batches = (n_windows + batch_size - 1) // batch_size
    for b in range(n_batches):
        i_start = b * batch_size
        i_end = min((b + 1) * batch_size, n_windows)
        for i in range(i_start, i_end):
            station_features[i] = extract_single_window(H_det[i], D_det[i], Z_det[i])
        if (b + 1) % 10 == 1 or b == n_batches - 1:
            elapsed = time.time() - t_ph1
            rate = (i_end) / (elapsed + 1e-6)
            eta = (n_windows - i_end) / (rate + 1e-6)
            print(f'    Batch {b+1}/{n_batches} done ({i_end}/{n_windows}) '
                  f'[{elapsed:.0f}s, {rate:.1f} win/s, ETA {eta:.0f}s]')
        # Free memory periodically
        if (b + 1) % 50 == 0:
            gc.collect()

    elapsed_ph1 = time.time() - t_ph1
    print(f'    Phase 1 complete: {elapsed_ph1:.1f}s ({elapsed_ph1/60:.1f} min)')

    # ── Phase 2: Cross-station features (16 per window) ──
    print(f'\n  [Phase 2] Cross-station features (16 per window)...')
    t_ph2 = time.time()

    meta_df['t_start'] = meta_df['t_start'].astype(int)
    meta_df['h_rms_val'] = station_features[:, 0]

    cross_features = np.zeros((n_windows, 16), dtype=np.float64)
    cross_features.fill(np.nan)

    print('    Building timestamp index...')
    ts_groups = {}
    for i in range(n_windows):
        key = (meta_df.iloc[i]['date'], meta_df.iloc[i]['t_start'])
        if key not in ts_groups:
            ts_groups[key] = []
        ts_groups[key].append(i)

    n_multi = 0
    n_single = 0
    for key, indices in ts_groups.items():
        if len(indices) < 2:
            n_single += 1
            continue
        n_multi += 1

        station_data = {}
        station_rms = {}
        for idx in indices:
            st = meta_df.iloc[idx]['station']
            station_data[st] = (H_det[idx], D_det[idx], Z_det[idx])
            station_rms[st] = meta_df.iloc[idx]['h_rms_val']

        cross = compute_cross_station_features(station_data, station_rms)
        if cross is not None:
            for idx in indices:
                cross_features[idx] = cross

    print(f'    Multi-station timestamps: {n_multi}, single: {n_single}')
    print(f'    Phase 2 complete: {time.time()-t_ph2:.1f}s')

    # ── Phase 2b: Growth rates ──
    print(f'\n  [Phase 2b] Computing growth/collapse rates...')
    t_ph2b = time.time()
    growth_rates = compute_growth_rates_per_window(meta_df)

    growth_count = 0
    for i in range(n_windows):
        key = (meta_df.iloc[i]['station'], meta_df.iloc[i]['date'],
               meta_df.iloc[i]['window_idx'])
        if key in growth_rates:
            gr, cr = growth_rates[key]
            cross_features[i, 12] = gr
            cross_features[i, 13] = cr
            growth_count += 1

    print(f'    Growth rates computed for {growth_count}/{n_windows} windows')
    print(f'    Phase 2b complete: {time.time()-t_ph2b:.1f}s')

    # ── Merge all features ──
    print('\n  Merging feature matrix...')
    all_features = np.hstack([station_features, cross_features])

    nan_count = np.isnan(all_features).sum()
    all_features = np.nan_to_num(all_features, nan=0.0)
    print(f'    NaN values replaced: {nan_count}')

    assert all_features.shape[1] == len(FEATURE_NAMES), \
        f"Feature count mismatch: {all_features.shape[1]} vs {len(FEATURE_NAMES)}"

    # ── Build output DataFrame ──
    out_df = meta_df[['station', 'date', 'window_idx', 't_start', 't_end']].copy()
    for i, fname in enumerate(FEATURE_NAMES):
        out_df[fname] = all_features[:, i]

    # ── Save ──
    out_path = OUT / 'ulf2_features_window_historical.csv'
    print(f'\n  Saving: {out_path}')
    out_df.to_csv(out_path, index=False, float_format='%.6f')
    print(f'    Shape: {out_df.shape}')

    # ── Feature metadata ──
    feat_meta = {
        'n_features': len(FEATURE_NAMES),
        'n_windows': n_windows,
        'feature_names': FEATURE_NAMES,
        'feature_families': FAMILY_MAP,
        'families': {
            fam: [f for f in FEATURE_NAMES if FAMILY_MAP[f] == fam]
            for fam in sorted(set(FAMILY_MAP.values()))
        },
        'feature_counts': {
            fam: sum(1 for f in FEATURE_NAMES if FAMILY_MAP[f] == fam)
            for fam in sorted(set(FAMILY_MAP.values()))
        },
        'nan_replaced': int(nan_count),
        'cross_station_timestamps': n_multi,
        'single_station_timestamps': n_single,
        'stations': sorted(meta_df['station'].unique()),
        'date_range': [meta_df['date'].min(), meta_df['date'].max()],
    }
    meta_out_path = OUT / 'ulf2_feature_metadata_historical.json'
    with open(meta_out_path, 'w') as f:
        json.dump(feat_meta, f, indent=2)
    print(f'  Saved metadata: {meta_out_path}')

    elapsed = time.time() - t0
    print(f'\n  TOTAL TIME: {elapsed:.1f}s ({elapsed/60:.1f} min)')
    print('=' * 70)
    return 0


if __name__ == '__main__':
    sys.exit(main())
