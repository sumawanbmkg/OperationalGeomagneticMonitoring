#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 FEATURE EXTRACTOR
======================
Extract physics-validated ULF features from windowed 1 Hz magnetometer data.

Categories:
  1. Time-domain    — RMS, std, skewness, kurtosis, ZCR, peak-to-peak
  2. Spectral       — PSD ULF bands (Pc1-Pc5), spectral centroid, band ratios
  3. Dynamical      — Hurst exponent, DFA alpha, sample entropy
  4. Complexity     — Higuchi fractal, spectral entropy, Lempel-Ziv
  5. Polarization   — ellipticity, degree of polarization, planarity

Inputs:
  - ulf1_windows.h5 (from window_loader)
  - ulf1_window_meta.csv

Outputs:
  - ulf1_features.h5 (window-level features, aligned with windows.h5)
  - ulf1_feature_matrix.csv (final feature matrix with index)
  - ulf1_feature_metadata.json (feature descriptions)

Hard constraint: NO magnitude labels in any output.
"""

import sys, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats
from scipy.signal import welch, detrend as sp_detrend
import h5py
from numba import njit
from core.compat import legacy_feature

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'
OUT.mkdir(parents=True, exist_ok=True)

WIN_LEN = 3600
FS = 1.0  # 1 Hz sampling rate

# ── ULF band definitions (mHz) ──
ULF_BANDS = {
    'Pc5': (1.7, 6.7),     # 150-600 s period
    'Pc4': (6.7, 22.2),    # 45-150 s
    'Pc3': (22.2, 100.0),  # 10-45 s
    'Pc2': (100.0, 500.0), # 2-10 s
}
# Pc1 (500-5000 mHz) REMOVED: band starts at Nyquist (500 mHz)
# at 1 Hz sampling, making energy perpetually zero.
# sp_power_Pc1 and sp_ratio_Pc1 would be non-physical constants.


# ═══════════════════════════════════════════════
# TIME-DOMAIN FEATURES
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

    # Skewness, kurtosis (scipy)
    try:
        skew = float(sp_stats.skew(x))
    except:
        skew = 0.0
    try:
        kurt = float(sp_stats.kurtosis(x))
    except:
        kurt = 0.0

    # Zero-crossing rate (of detrended signal)
    xd = x - np.mean(x)
    zcr = float(np.sum(np.diff(np.sign(xd)) != 0) / len(xd))

    # Envelope statistics (Hilbert approximation via FFT)
    analytic = np.abs(np.fft.rfft(xd))
    env_mean = float(np.mean(analytic))
    env_std = float(np.std(analytic))

    return {
        'td_rms': rms,
        'td_std': std,
        'td_mean': mean,
        'td_ptp': ptp,
        'td_skew': skew,
        'td_kurt': kurt,
        'td_zcr': zcr,
        'td_env_mean': env_mean,
        'td_env_std': env_std,
    }


# ═══════════════════════════════════════════════
# SPECTRAL FEATURES
# ═══════════════════════════════════════════════

def spectral_features(x):
    """Extract spectral features including ULF band powers."""
    x = x[~np.isnan(x)]
    if len(x) < 100:
        return {}

    # Welch PSD
    nperseg = min(len(x), 1024)
    freqs, psd = welch(x, fs=FS, nperseg=nperseg, noverlap=nperseg//2)
    freqs_mHz = freqs * 1000  # Convert to mHz

    if len(freqs) < 10:
        return {}

    feats = {}

    # Total power
    total_power = float(np.sum(psd))
    feats['sp_total_power'] = total_power

    # Band powers
    for band_name, (f_lo, f_hi) in ULF_BANDS.items():
        mask = (freqs_mHz >= f_lo) & (freqs_mHz < f_hi)
        if mask.any():
            bp = float(np.sum(psd[mask]))
        else:
            bp = 0.0
        feats[f'sp_power_{band_name}'] = bp

        # Band power ratio to total
        feats[f'sp_ratio_{band_name}'] = bp / total_power if total_power > 0 else 0.0

    # Spectral centroid (mHz)
    total_psd = np.sum(psd)
    if total_psd > 0:
        feats['sp_centroid'] = float(np.sum(freqs_mHz * psd) / total_psd)
    else:
        feats['sp_centroid'] = 0.0

    # Spectral edge frequency (90% cumulative power)
    cum_power = np.cumsum(psd)
    if cum_power[-1] > 0:
        edge_idx = np.searchsorted(cum_power, 0.9 * cum_power[-1])
        feats['sp_edge_freq'] = float(freqs_mHz[min(edge_idx, len(freqs_mHz)-1)])
    else:
        feats['sp_edge_freq'] = 0.0

    # Spectral entropy
    psd_norm = psd / (total_power + 1e-30)
    psd_norm = psd_norm[psd_norm > 0]
    feats['sp_entropy'] = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-30)))

    # Peak frequency
    peak_idx = np.argmax(psd)
    feats['sp_peak_freq'] = float(freqs_mHz[peak_idx])

    # Pc5/Pc3 ratio (substorm indicator)
    pc5 = feats.get('sp_power_Pc5', 0)
    pc3 = feats.get('sp_power_Pc3', 1e-30)
    feats['sp_ratio_Pc5_Pc3'] = pc5 / (pc3 + 1e-30)

    return feats


# ═══════════════════════════════════════════════
# DYNAMICAL FEATURES
# ═══════════════════════════════════════════════

def hurst_exponent(x):
    """Estimate Hurst exponent via rescaled range (R/S).

    H1R-V2.2: Numba-JIT backend (_hurst_numba).
    Falls back to pure-Python if numba is not installed.
    """
    try:
        return _hurst_numba(np.asarray(x, dtype=np.float64))
    except Exception:
        # Fallback: pure-Python if numba unavailable
        x = x[~np.isnan(x)]
        N = len(x)
        if N < 20:
            return 0.5

        max_k = min(N // 4, 1000)
        if max_k < 10:
            return 0.5

        sizes = []
        rs_vals = []

        for k in [int(k) for k in np.logspace(np.log10(10), np.log10(max_k), num=20).astype(int)]:
            if k > N:
                break
            n_blocks = N // k
            if n_blocks < 1:
                continue

            rs_list = []
            for i in range(n_blocks):
                block = x[i*k:(i+1)*k]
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
        mean_rms = 0.0
        for s in range(n_seg):
            start = s * box
            seg_len = box

            # Manual OLS: t = 0..seg_len-1
            sum_t = 0.0
            sum_y = 0.0
            for j in range(seg_len):
                sum_t += j
                sum_y += y[start + j]
            mean_t = sum_t / seg_len
            mean_y = sum_y / seg_len

            num = 0.0
            den = 0.0
            for j in range(seg_len):
                t_diff = j - mean_t
                y_diff = y[start + j] - mean_y
                num += t_diff * y_diff
                den += t_diff * t_diff

            if den > 0.0:
                slope = num / den
                intercept = mean_y - slope * mean_t
            else:
                slope = 0.0
                intercept = mean_y

            # RMS of residuals
            sum_sq = 0.0
            for j in range(seg_len):
                pred = slope * j + intercept
                resid = y[start + j] - pred
                sum_sq += resid * resid
            rms = np.sqrt(sum_sq / seg_len)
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
    return _dfa_alpha_numba(np.asarray(x, dtype=np.float64), clip_max=3.0)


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


def dynamical_features(x):
    """Extract dynamical complexity features."""
    feats = {}
    feats['dyn_hurst'] = hurst_exponent(x)
    feats['dyn_dfa_alpha'] = dfa_alpha(x)

    # Sample entropy (expensive — use subsampled)
    x_sub = x[::10]  # Subsample to 0.1 Hz for speed
    try:
        feats['dyn_sampen'] = sample_entropy(x_sub)
    except:
        feats['dyn_sampen'] = 0.0

    return feats


# ═══════════════════════════════════════════════
# COMPLEXITY FEATURES
# ═══════════════════════════════════════════════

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
            indices = np.arange(m-1, N, k)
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


def lempel_ziv_complexity(x, threshold='median'):
    """Normalized Lempel-Ziv complexity (binary symbolization)."""
    x = x[~np.isnan(x)]
    N = len(x)
    if N < 20:
        return 0.0

    # Binary symbolization
    if threshold == 'median':
        thr = np.median(x)
    else:
        thr = np.mean(x)

    binary = (x > thr).astype(int)

    # Lempel-Ziv
    s = ''.join(map(str, binary))
    n = len(s)
    i = 0
    complexity = 1
    j = 1
    k = 1

    while i + j <= n:
        if s[i:i+j] in s[:i+j-1] or i + j == n:
            if i + j == n:
                complexity += 1
            j += 1
            if i + j > n:
                break
        else:
            complexity += 1
            i += j
            j = 1
            k = 1

    # Normalize
    n_bits = N
    max_complexity = n_bits / np.log2(n_bits + 1)
    return float(complexity / max_complexity) if max_complexity > 0 else 0.0


def complexity_features(x, x_d=None):
    """Extract complexity features."""
    feats = {}

    try:
        feats['cx_higuchi'] = higuchi_fd(x)
    except:
        feats['cx_higuchi'] = 1.5

    try:
        feats['cx_lz'] = lempel_ziv_complexity(x)
    except:
        feats['cx_lz'] = 0.0

    # Spectral entropy already computed in spectral_features
    # Petrosian FD
    x_clean = x[~np.isnan(x)]
    N = len(x_clean)
    if N > 10:
        # Count sign changes (zero crossings of detrended)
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


# ═══════════════════════════════════════════════
# POLARIZATION FEATURES (H/D components)
# ═══════════════════════════════════════════════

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

    # Cross-spectral analysis
    nperseg = min(min_len, 1024)

    # Auto-spectra
    freqs, psd_h = welch(h, fs=FS, nperseg=nperseg)
    _, psd_d = welch(d, fs=FS, nperseg=nperseg)

    # Cross-spectrum (complex)
    from scipy.signal import csd
    _, Pxy = csd(h, d, fs=FS, nperseg=nperseg)

    # Degree of polarization (per frequency, averaged)
    Sxx = psd_h
    Syy = psd_d
    Sxy = np.abs(Pxy)

    denom = (Sxx + Syy)**2
    valid = denom > 0
    if valid.any():
        dop = (Sxx - Syy)**2 + 4*Sxy**2
        pol = np.zeros_like(dop)
        pol[valid] = dop[valid] / denom[valid]
        feats['pol_dop'] = float(np.mean(pol[valid]))  # degree of polarization
    else:
        feats['pol_dop'] = 0.0

    # Ellipticity from cross-spectrum phase
    # Ellipticity ~ ratio of minor to major axis of polarization ellipse
    # Approximated from coherence
    coherence = Sxy / (np.sqrt(Sxx * Syy) + 1e-30)
    feats['pol_coherence'] = float(np.mean(coherence[valid])) if valid.any() else 0.0

    # Planarity (ratio of total power in H to total power H+D+Z — needs Z too, placeholder)
    total_h = np.sum(psd_h)
    total_d = np.sum(psd_d)
    total = total_h + total_d
    feats['pol_h_power_ratio'] = float(total_h / total) if total > 0 else 0.5

    # Phase difference at dominant frequency
    dominant_idx = np.argmax(psd_h + psd_d)
    phase_diff = np.angle(Pxy[dominant_idx])
    feats['pol_phase_diff'] = float(phase_diff)

    return feats


# ═══════════════════════════════════════════════
# MAIN EXTRACTION PIPELINE
# ═══════════════════════════════════════════════

def extract_all_features(h_det, d_det, z_det, h_raw, d_raw):
    """Extract all feature categories from one window."""
    feats = {}

    # Time-domain (on detrended H component as primary)
    td = time_domain_features(h_det)
    feats.update(td)

    # Also time-domain on D and Z
    td_d = time_domain_features(d_det)
    td_z = time_domain_features(z_det)
    # Keep only RMS and std for D and Z (avoid feature explosion)
    for comp, td_comp in [('d_', td_d), ('z_', td_z)]:
        feats[f'{comp}td_rms'] = td_comp.get('td_rms', 0)
        feats[f'{comp}td_std'] = td_comp.get('td_std', 0)

    # Spectral (on detrended H)
    sp = spectral_features(h_det)
    feats.update(sp)

    # Dynamical (on detrended H)
    dyn = dynamical_features(h_det)
    feats.update(dyn)

    # Complexity (on detrended H)
    cx = complexity_features(h_det)
    feats.update(cx)

    # Polarization (H and D)
    pol = polarization_features(h_raw, d_raw)
    feats.update(pol)

    return feats


def main():
    print('=' * 70)
    print('  ULF1 FEATURE EXTRACTOR')
    print('=' * 70)

    h5_path = OUT / 'ulf1_windows.h5'
    meta_path = OUT / 'ulf1_window_meta.csv'
    out_h5 = OUT / 'ulf1_features.h5'
    out_csv = OUT / 'ulf1_feature_matrix.csv'
    out_json = OUT / 'ulf1_feature_metadata.json'

    if not h5_path.exists():
        print(f'  [ERROR] {h5_path} missing — run window_loader first')
        return
    if not meta_path.exists():
        print(f'  [ERROR] {meta_path} missing — run window_loader first')
        return

    meta_df = pd.read_csv(meta_path)
    n_windows = len(meta_df)
    print(f'  Input: {n_windows} windows from {h5_path}')

    t0 = time.time()
    all_features = []

    with h5py.File(h5_path, 'r') as f:
        H_raw = f['H_raw']
        D_raw = f['D_raw']
        Z_raw = f['Z_raw']
        H_det = f['H_det']
        D_det = f['D_det']
        Z_det = f['Z_det']

        for i in range(n_windows):
            if (i+1) % 500 == 0 or i == 0 or i == n_windows - 1:
                elapsed = time.time() - t0
                rate = (i+1) / elapsed if elapsed > 0 else 0
                eta = (n_windows - i - 1) / rate if rate > 0 else 0
                print(f'  [{i+1}/{n_windows}] {elapsed:.1f}s elapsed, '
                      f'ETA {eta:.0f}s')

            h_r = np.array(H_raw[i], dtype=np.float32)
            d_r = np.array(D_raw[i], dtype=np.float32)
            z_r = np.array(Z_raw[i], dtype=np.float32)
            h_d = np.array(H_det[i], dtype=np.float32)
            d_d = np.array(D_det[i], dtype=np.float32)
            z_d = np.array(Z_det[i], dtype=np.float32)

            feats = extract_all_features(h_d, d_d, z_d, h_r, d_r)
            all_features.append(feats)

    elapsed = time.time() - t0
    print(f'  Feature extraction: {n_windows} windows in {elapsed:.1f}s '
          f'({n_windows/elapsed:.1f} windows/s)')

    # Build feature matrix
    feat_df = pd.DataFrame(all_features)
    # Merge with metadata (but exclude magnitude labels!)
    index_cols = ['station', 'date', 'window_idx', 't_start', 't_end',
                  'frac_valid', 'residual', 'residual_pct', 'energy_total']
    meta_index = meta_df[index_cols].copy()
    result = pd.concat([meta_index.reset_index(drop=True),
                        feat_df.reset_index(drop=True)], axis=1)

    # Save
    result.to_csv(out_csv, index=False)
    print(f'  Feature matrix: {out_csv} ({len(result)} rows, {len(result.columns)} cols)')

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

    # Quick summary
    print(f'\n  ── Feature Summary ──')
    print(f'  Total features: {len(feat_df.columns)}')
    for cat, cols in [('time_domain', [c for c in feat_df.columns if c.startswith('td_')]),
                       ('spectral', [c for c in feat_df.columns if c.startswith('sp_')]),
                       ('dynamical', [c for c in feat_df.columns if c.startswith('dyn_')]),
                       ('complexity', [c for c in feat_df.columns if c.startswith('cx_')]),
                       ('polarization', [c for c in feat_df.columns if c.startswith('pol_')])]:
        print(f'    {cat}: {len(cols)} features')

    # NaN check
    nan_frac = feat_df.isna().mean().mean()
    print(f'  Overall NaN fraction: {nan_frac:.4f}')

    print('\n  ULF1 FEATURE EXTRACTOR DONE')
    print('=' * 70)


if __name__ == '__main__':
    main()
