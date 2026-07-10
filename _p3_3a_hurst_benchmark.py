#!/usr/bin/env python3
"""
P3.3A — HURST NUMBA BENCHMARK & VALIDATION
Compare _hurst_numba against hurst_exponent on 100 windows.

Ensures numerical equivalence (float64 vs float64) and measures speedup.

Output:
  - Terminal summary
  - File: debug/mag_v2b_swa/ulf1_profile/hurst_numba_validation.json
"""

import sys, time, json
from pathlib import Path
import numpy as np
import h5py
from scipy import stats as sp_stats

BASE = Path('D:/multi/scalogramv3')
sys.path.append(str(BASE))

# Import from recovered pipeline (has _hurst_numba)
from ulf1_recovered_pipeline import _hurst_numba, hurst_exponent as hurst_original

N_WINDOWS = 100
WARMUP = 5

DATA_DIR = BASE / 'debug/mag_v2b_swa/ulf1_profile'
OUT_PROFILE = DATA_DIR
WINDOWS_FILE = BASE / 'debug/mag_v2b_swa/ulf1_recovered/ulf1_windows.h5'

def load_windows(n):
    """Load N_WINDOWS of magnetic field data from ulf1_windows.h5 (float64)."""
    print(f'  Loading {n} windows from {WINDOWS_FILE.name}...')
    with h5py.File(str(WINDOWS_FILE), 'r') as f:
        H_det = f['H_det']
        n_avail = H_det.shape[0]
        use = min(n, n_avail)
        windows = []
        for i in range(use):
            w = np.array(H_det[i], dtype=np.float64)
            windows.append(w)
    print(f'  Loaded {len(windows)} windows (float64), shape={windows[0].shape}')
    return windows


def main():
    print('=' * 70)
    print('  P3.3A - HURST NUMBA BENCHMARK & VALIDATION')
    print(f'  Windows: {N_WINDOWS}  |  Warmup: {WARMUP}x')
    print('=' * 70)
    print()

    windows = load_windows(N_WINDOWS)

    # Warmup
    print('  [Warmup] Running 5 warmup rounds...')
    for i in range(WARMUP):
        _ = _hurst_numba(windows[i % len(windows)])
        _ = hurst_original(windows[i % len(windows)])
    print('  [Warmup] Done.')
    print()

    # Benchmark
    n = len(windows)
    results_orig = np.zeros(n, dtype=np.float64)
    results_numba = np.zeros(n, dtype=np.float64)

    # Original
    t0 = time.perf_counter()
    for i in range(n):
        results_orig[i] = hurst_original(windows[i])
    t_orig = time.perf_counter() - t0

    # Numba
    t0 = time.perf_counter()
    for i in range(n):
        results_numba[i] = _hurst_numba(windows[i])
    t_numba = time.perf_counter() - t0

    # Stats
    orig_ms = t_orig / n * 1000
    numba_ms = t_numba / n * 1000
    speedup = t_orig / t_numba if t_numba > 0 else float('inf')

    # Accuracy metrics
    diffs = np.abs(results_orig - results_numba)
    mae = float(np.mean(diffs))
    max_err = float(np.max(diffs))
    if np.std(results_orig) > 0 and np.std(results_numba) > 0:
        r_val, p_val = sp_stats.pearsonr(results_orig, results_numba)
    else:
        r_val, p_val = 0.0, 1.0

    # Gates
    gate_corr = bool(r_val >= 0.999)
    gate_mae = bool(mae < 1e-4)
    gate_speed = bool(speedup > 10)
    all_pass = gate_corr and gate_mae and gate_speed

    print('  ========================================')
    print('   HURST NUMBA VALIDATION RESULTS')
    print('  ========================================')
    print(f'  Windows:          {n}')
    print(f'  Original:         {orig_ms:.2f} ms/window  ({t_orig:.3f}s total)')
    print(f'  Numba:            {numba_ms:.2f} ms/window  ({t_numba:.3f}s total)')
    print(f'  Speedup:          {speedup:.1f}x')
    print()
    print(f'  Pearson r:        {r_val:.6f}  (p={p_val:.2e})')
    print(f'  MAE:              {mae:.2e}')
    print(f'  Max error:        {max_err:.2e}')
    print()
    print('  Sample values (first 10):')
    print(f'  {"idx":>5} {"original":>12} {"numba":>12} {"diff":>12}')
    for i in range(min(10, n)):
        d = abs(results_orig[i] - results_numba[i])
        print(f'  {i:>5} {results_orig[i]:>12.6f} {results_numba[i]:>12.6f} {d:>12.2e}')

    print()
    print('  ========================================')
    print('   ACCEPTANCE GATES')
    print('  ========================================')
    print(f'  Correlation r >= 0.999:   {r_val:.6f}  {"PASS" if gate_corr else "FAIL"}')
    print(f'  MAE < 1e-4:               {mae:.2e}  {"PASS" if gate_mae else "FAIL"}')
    print(f'  Speedup > 10x:            {speedup:.1f}x    {"PASS" if gate_speed else "FAIL"}')
    print()

    if all_pass:
        print('  ALL GATES PASSED -- _hurst_numba numerically equivalent & faster')
    else:
        print('  GATES FAILED -- do NOT promote _hurst_numba')
    print()

    # Save report
    report = {
        'n_windows': n,
        'original_ms_per_window': round(orig_ms, 4),
        'numba_ms_per_window': round(numba_ms, 4),
        'speedup': round(speedup, 2),
        'pearson_r': round(float(r_val), 6),
        'pearson_p': float(p_val),
        'mae': mae,
        'max_error': max_err,
        'gates': {
            'correlation_pass': gate_corr,
            'mae_pass': gate_mae,
            'speedup_pass': gate_speed,
            'all_pass': all_pass,
        },
    }
    OUT_PROFILE.mkdir(parents=True, exist_ok=True)
    report_path = OUT_PROFILE / 'hurst_numba_validation.json'
    with open(str(report_path), 'w') as f:
        json.dump(report, f, indent=2)
    print(f'  Report saved: {report_path}')
    print()

    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
