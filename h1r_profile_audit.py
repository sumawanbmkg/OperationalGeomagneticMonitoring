"""
H1R-P0: Runtime Profiling Audit
================================
Profile feature extraction WITHOUT touching PID 22244's HDF5.
Loads raw NPZ → slices windows → times each feature category.

Usage:
    python h1r_profile_audit.py
"""
import time
import numpy as np
from pathlib import Path
from collections import OrderedDict
import sys, os

# Suppress h5py/logging noise
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

# ═══════════════════════════════════════════════
# CONSTANTS (mirror ulf1_recovered_pipeline.py)
# ═══════════════════════════════════════════════
WIN_LEN = 3600       # 1 hour at 1 Hz
STRIDE = 1800        # 50% overlap
FS = 1.0
ULF_BANDS = OrderedDict([
    ('Pc5', (2.0, 6.0)),
    ('Pc4', (6.0, 15.0)),
    ('Pc3', (15.0, 25.0)),
    ('Pc2', (25.0, 100.0)),
    ('Pc1', (500.0, min(5000.0, FS / 2 * 1000))),
])
COMPONENTS = ['H', 'D', 'Z']

# ═══════════════════════════════════════════════
# FEATURE FUNCTIONS (copied from pipeline)
# ═══════════════════════════════════════════════
from scipy import stats as sp_stats
from scipy.signal import welch, csd
from numba import njit
import importlib

# Import Numba implementations from production pipeline
import ulf1_recovered_pipeline as _pipe
from numba import njit
import importlib

# Import Numba implementations from production pipeline
import ulf1_recovered_pipeline as _pipe

def time_domain_features(x):
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return {}
    rms = float(np.sqrt(np.mean(x**2)))
    std = float(np.std(x))
    mean = float(np.mean(x))
    ptp = float(np.ptp(x))
    try:
        skew = float(sp_stats.skew(x))
    except:
        skew = 0.0
    try:
        kurt = float(sp_stats.kurtosis(x))
    except:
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

def dfa_alpha(x):
    """DFA alpha — delegates to production Numba implementation."""
    return _pipe.dfa_alpha(x)

def sample_entropy(x, m=2, r_ratio=0.2):
    """Sample entropy — delegates to production Numba implementation."""
    return _pipe.sample_entropy(x, m=m, r_ratio=r_ratio)

def higuchi_fd(x, kmax=10):
    x = x[~np.isnan(x)]
    N = len(x)
    if N < 20:
        return 1.5
    kmax = min(kmax, N // 4)
    if kmax < 2:
        return 1.5
    L = []
    for k in range(1, kmax + 1):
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

def polarization_features(h, d):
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


# ═══════════════════════════════════════════════
# LOAD RAW NPZ
# ═══════════════════════════════════════════════
def load_npz(path):
    try:
        data = np.load(str(path), allow_pickle=True)
        # Keys: Hcomp, Dcomp, Zcomp (for recovered NPZ)
        if 'Hcomp' in data and 'Dcomp' in data and 'Zcomp' in data:
            return {k: data[k].astype(np.float32) if data[k].dtype != np.float32 else data[k]
                    for k in ['Hcomp', 'Dcomp', 'Zcomp']}
        # Fallback: H, D, Z
        if 'H' in data and 'D' in data and 'Z' in data:
            return {k: data[k].astype(np.float32) if data[k].dtype != np.float32 else data[k]
                    for k in ['H', 'D', 'Z']}
        return None
    except:
        return None

def slice_windows(day_data, station, date):
    """Slice one day into windows (from pipeline)."""
    # Map recovered keys (Hcomp→H) or pass through
    H = day_data.get('Hcomp', day_data.get('H'))
    D = day_data.get('Dcomp', day_data.get('D'))
    Z = day_data.get('Zcomp', day_data.get('Z'))
    if H is None or D is None or Z is None:
        return []
    n_samples = len(H)
    if n_samples < WIN_LEN:
        return []
    
    windows = []
    start = 0
    idx = 0
    while start + WIN_LEN <= n_samples:
        end = start + WIN_LEN
        h_win = H[start:end].copy()
        d_win = D[start:end].copy()
        z_win = Z[start:end].copy()
        
        # Detrend
        h_det = h_win - np.convolve(h_win, np.ones(60)/60, mode='same')
        d_det = d_win - np.convolve(d_win, np.ones(60)/60, mode='same')
        z_det = z_win - np.convolve(z_win, np.ones(60)/60, mode='same')
        
        # Valid fraction
        v = (~np.isnan(h_win)).astype(float)
        frac_valid = float(v.sum() / WIN_LEN)
        
        windows.append({
            'H_raw': h_win.astype(np.float32),
            'D_raw': d_win.astype(np.float32),
            'Z_raw': z_win.astype(np.float32),
            'H_det': h_det.astype(np.float32),
            'D_det': d_det.astype(np.float32),
            'Z_det': z_det.astype(np.float32),
            'frac_valid': frac_valid,
        })
        
        start += STRIDE
        idx += 1
    return windows


# ═══════════════════════════════════════════════
# PROFILING
# ═══════════════════════════════════════════════
def profile_single_window(h_det, d_det, z_det, h_raw, d_raw):
    """Profile each feature category on one window."""
    timings = OrderedDict()
    
    # 1. Time-domain (H component)
    t0 = time.perf_counter()
    td_h = time_domain_features(h_det)
    t1 = time.perf_counter()
    timings['time_domain_H'] = t1 - t0
    
    # 2. Time-domain (D + Z components)
    t0 = time.perf_counter()
    td_d = time_domain_features(d_det)
    td_z = time_domain_features(z_det)
    t1 = time.perf_counter()
    timings['time_domain_DZ'] = t1 - t0
    
    # 3. Spectral
    t0 = time.perf_counter()
    sp = spectral_features(h_det)
    t1 = time.perf_counter()
    timings['spectral'] = t1 - t0
    
    # 4. Hurst
    t0 = time.perf_counter()
    _ = hurst_exponent(h_det)
    t1 = time.perf_counter()
    timings['hurst'] = t1 - t0
    
    # 5. DFA
    t0 = time.perf_counter()
    _ = dfa_alpha(h_det)
    t1 = time.perf_counter()
    timings['dfa'] = t1 - t0
    
    # 6. Sample Entropy
    t0 = time.perf_counter()
    x_sub = h_det[::10]
    _ = sample_entropy(x_sub)
    t1 = time.perf_counter()
    timings['sample_entropy'] = t1 - t0
    
    # 7. Higuchi
    t0 = time.perf_counter()
    _ = higuchi_fd(h_det)
    t1 = time.perf_counter()
    timings['higuchi'] = t1 - t0
    
    # 8. Lempel-Ziv
    t0 = time.perf_counter()
    _ = lempel_ziv_complexity(h_det)
    t1 = time.perf_counter()
    timings['lempel_ziv'] = t1 - t0
    
    # 9. Polarization
    t0 = time.perf_counter()
    _ = polarization_features(h_raw, d_raw)
    t1 = time.perf_counter()
    timings['polarization'] = t1 - t0
    
    total = sum(timings.values())
    timings['TOTAL'] = total
    
    return timings


def main():
    print('=' * 70)
    print('  H1R-P0: RUNTIME PROFILING AUDIT (H1R-V2.2 Numba)')
    print('=' * 70)
    
    # ── Numba JIT warmup ──
    print('\n  Warming up Numba JIT...')
    _warmup = np.random.randn(3600).astype(np.float64)
    _ = _pipe.dfa_alpha(_warmup)
    _ = _pipe.sample_entropy(_warmup[::10])
    print('  JIT warmup complete.')
    
    # Find NPZ files
    recovered_dir = Path('d:/multi/scalogramv3/recovered')
    npz_files = []
    for year_dir in ['2024_full', '2025_full']:
        year_path = recovered_dir / year_dir
        if year_path.exists():
            npz_files.extend(list(year_path.glob('*.npz')))
    
    print(f'\n  Available NPZ files: {len(npz_files)}')
    if len(npz_files) == 0:
        print('  [ERROR] No NPZ files found')
        return
    
    # Sample: take first 5 NPZ files (diverse stations)
    sample_npz = npz_files[:5]
    print(f'  Sampling: {[f.name for f in sample_npz]}')
    
    # Load and slice windows
    all_windows = []
    for npz_path in sample_npz:
        data = load_npz(npz_path)
        if data is None:
            continue
        station = npz_path.stem.split('_')[0] if '_' in npz_path.stem else npz_path.stem[:4]
        date = 'sample'
        windows = slice_windows(data, station, date)
        all_windows.extend(windows)
    
    print(f'  Total windows from sample: {len(all_windows)}')
    if len(all_windows) == 0:
        print('  [ERROR] No windows produced')
        return
    
    # -----------------------------------------------
    # AUDIT 1: Single-window profiling (first window)
    # -----------------------------------------------
    print('\n' + '-' * 70)
    print('  AUDIT 1: Feature Cost Breakdown (1 window)')
    print('-' * 70)
    
    w = all_windows[0]
    t_single = profile_single_window(
        w['H_det'], w['D_det'], w['Z_det'], w['H_raw'], w['D_raw']
    )
    
    total = t_single['TOTAL']
    print(f'\n  {"Feature":<25} {"Time (ms)":>10} {"% of Total":>12}')
    print(f'  {"-" * 25} {"-" * 10} {"-" * 12}')
    for feat, t in t_single.items():
        if feat == 'TOTAL':
            continue
        pct = t / total * 100
        print(f'  {feat:<25} {t*1000:>10.1f} {pct:>11.1f}%')
    print(f'  {"-" * 25} {"-" * 10} {"-" * 12}')
    print(f'  {"TOTAL":<25} {total*1000:>10.1f} {"100.0%":>12}')
    
    # AUDIT 2
    print('\n' + '-' * 70)
    print('  AUDIT 2: Throughput Measurement')
    print('-' * 70)
    
    for n_windows in [10, 50, min(100, len(all_windows))]:
        subset = all_windows[:n_windows]
        t0 = time.perf_counter()
        for w in subset:
            _ = profile_single_window(
                w['H_det'], w['D_det'], w['Z_det'], w['H_raw'], w['D_raw']
            )
        elapsed = time.perf_counter() - t0
        windows_per_sec = n_windows / elapsed if elapsed > 0 else 0
        
        print(f'\n  {n_windows} windows:')
        print(f'    Total time:     {elapsed:.2f}s')
        print(f'    Per window:     {elapsed/n_windows*1000:.1f}ms')
        print(f'    Throughput:     {windows_per_sec:.2f} windows/s')
        print(f'    Est. for 313k:  {313426/windows_per_sec/3600:.1f} hours')
    
    # AUDIT 3
    print('\n' + '-' * 70)
    print('  AUDIT 3: Cumulative Feature Cost (100 windows)')
    print('-' * 70)
    
    n = min(100, len(all_windows))
    cum_times = OrderedDict()
    for feat in ['time_domain_H', 'time_domain_DZ', 'spectral', 'hurst', 'dfa',
                 'sample_entropy', 'higuchi', 'lempel_ziv', 'polarization']:
        cum_times[feat] = 0.0
    
    t0 = time.perf_counter()
    for w in all_windows[:n]:
        t_profile = profile_single_window(
            w['H_det'], w['D_det'], w['Z_det'], w['H_raw'], w['D_raw']
        )
        for feat in cum_times:
            cum_times[feat] += t_profile[feat]
    total_elapsed = time.perf_counter() - t0
    
    print(f'\n  Total: {total_elapsed:.2f}s for {n} windows')
    print(f'\n  {"Feature":<25} {"Cumul (s)":>10} {"% Total":>10} {"ms/window":>12}')
    print(f'  {"-" * 25} {"-" * 10} {"-" * 10} {"-" * 12}')
    for feat, t in cum_times.items():
        pct = t / total_elapsed * 100
        ms_per = t / n * 1000
        print(f'  {feat:<25} {t:>10.3f} {pct:>9.1f}% {ms_per:>11.1f}ms')
    
    print(f'  {"-" * 25} {"-" * 10} {"-" * 10} {"-" * 12}')
    print(f'  {"TOTAL":<25} {total_elapsed:>10.3f} {"100.0%":>10} {total_elapsed/n*1000:>11.1f}ms')
    
    throughput = n / total_elapsed if total_elapsed > 0 else 0
    est_hours = 313426 / throughput / 3600 if throughput > 0 else float('inf')
    print(f'\n  Throughput: {throughput:.2f} windows/s')
    print(f'  Est. total: {est_hours:.1f} hours for 313,426 windows')
    
    # AUDIT 4
    print('\n' + '-' * 70)
    print('  AUDIT 4: Sample Entropy Deep Profile')
    print('-' * 70)
    
    n_se = min(10, len(all_windows))
    se_times = []
    for w in all_windows[:n_se]:
        x_sub = w['H_det'][::10]
        t0 = time.perf_counter()
        _ = sample_entropy(x_sub)
        elapsed = time.perf_counter() - t0
        se_times.append(elapsed)
        print(f'  Window: N_sub={len(x_sub)}, time={elapsed*1000:.1f}ms')
    
    print(f'\n  Sample entropy alone: {np.mean(se_times)*1000:.1f}ms/window avg')
    print(f'  Estimated for 313k: {np.mean(se_times)*313426/3600:.1f} hours')
    
    print('\n' + '=' * 70)
    print('  H1R-P0 PROFILING AUDIT COMPLETE')
    print('=' * 70)


if __name__ == '__main__':
    main()
