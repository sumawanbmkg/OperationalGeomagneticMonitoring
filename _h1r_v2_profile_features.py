#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
H1R-V2 FULL-STACK RE-PROFILER (500 windows)
============================================
Times each feature category to find new bottleneck after all Numba promotions.

Now imports from ulf1_recovered_pipeline (production) with all optimizations.

Categories timed:
  TD       -- time_domain_features(H) + D/Z RMS/std
  Spectral -- spectral_features(H)
  Hurst    -- _hurst_numba(H)           [Numba-JIT]
  DFA      -- dfa_alpha(H)              [Numba-JIT]
  SampEn   -- sample_entropy(H[::10])   [Numba-JIT]
  Higuchi  -- higuchi_fd(H)
  LZ       -- lempel_ziv_complexity(H)
  Pol      -- polarization_features(H, D)

Output:
  ms_per_window by category, '%% of total' breakdown
  ETA for 313k windows
"""

import sys, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

BASE = Path('D:/multi/scalogramv3')
sys.path.append(str(BASE))
from ulf1_recovered_pipeline import (
    time_domain_features,
    spectral_features,
    _hurst_numba,
    dfa_alpha,
    sample_entropy,
    higuchi_fd,
    lempel_ziv_complexity,
    polarization_features,
)

# Numba JIT warmup: trigger compilation on dummy data before timing
print('  [WARMUP] Compiling Numba JIT kernels...')
_warmup = np.random.randn(3600).astype(np.float64)
_hurst_numba(_warmup)
dfa_alpha(_warmup)
sample_entropy(_warmup[::10])
print('  [WARMUP] Done')

warnings.filterwarnings('ignore')
OUT_RECOVERED = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1_recovered'
OUT_PROFILE   = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1_profile'
OUT_PROFILE.mkdir(parents=True, exist_ok=True)

N_WINDOWS = 500
WARMUP    = 3   # warmup rounds

RUNTIME = {'F':0, 'D':0}   # first call internal warmup


def fmt_ms(sec):
    return sec * 1000


def main():
    h5_path = OUT_RECOVERED / 'ulf1_windows.h5'
    assert h5_path.exists(), f'{h5_path} missing'

    print('=' * 70)
    print('  H1R-V2 PER-FEATURE PROFILER')
    print(f'  Windows: {N_WINDOWS}  |  Warmup: {WARMUP}x')
    print('=' * 70)

    with h5py.File(h5_path, 'r') as f:
        H_raw = f['H_raw']
        D_raw = f['D_raw']
        H_det = f['H_det']
        D_det = f['D_det']
        Z_det = f['Z_det']
        N = min(N_WINDOWS, len(H_raw))
        assert N >= 10, f'Need >=10 windows, got {N}'

        # accumulators: (total_ns, count)
        t = {k: 0 for k in
             ['TD','Spectral','Hurst','DFA','SampEn','Higuchi','LZ','Pol','Overhead']}

        for i in range(N):
            h_r = np.array(H_raw[i], dtype=np.float32)
            d_r = np.array(D_raw[i], dtype=np.float32)
            h_d = np.array(H_det[i], dtype=np.float32)
            d_d = np.array(D_det[i], dtype=np.float32)
            z_d = np.array(Z_det[i], dtype=np.float32)

            # TD
            t0 = time.perf_counter_ns()
            td  = time_domain_features(h_d)
            t1 = time.perf_counter_ns()
            td_d = time_domain_features(d_d)
            td_z = time_domain_features(z_d)
            t2 = time.perf_counter_ns()
            t['TD'] += (t2 - t0)
            t['Overhead'] += (t2 - t1)  # D+Z

            # Spectral
            t0 = time.perf_counter_ns()
            sp = spectral_features(h_d)
            t['Spectral'] += time.perf_counter_ns() - t0

            # Hurst (Numba-JIT)
            t0 = time.perf_counter_ns()
            _ = _hurst_numba(h_d.astype(np.float64))
            t['Hurst'] += time.perf_counter_ns() - t0

            # DFA
            t0 = time.perf_counter_ns()
            _ = dfa_alpha(h_d)
            t['DFA'] += time.perf_counter_ns() - t0

            # SampEn (subsampled)
            t0 = time.perf_counter_ns()
            _ = sample_entropy(h_d[::10])
            t['SampEn'] += time.perf_counter_ns() - t0

            # Higuchi
            t0 = time.perf_counter_ns()
            _ = higuchi_fd(h_d)
            t['Higuchi'] += time.perf_counter_ns() - t0

            # LZ
            t0 = time.perf_counter_ns()
            _ = lempel_ziv_complexity(h_d)
            t['LZ'] += time.perf_counter_ns() - t0

            # Polarization
            t0 = time.perf_counter_ns()
            _ = polarization_features(h_r, d_r)
            t['Pol'] += time.perf_counter_ns() - t0

            if (i+1) % 50 == 0 or i == 0 or i == N-1:
                print(f'  [{i+1}/{N}]')

    # Results
    total_ns = sum(t.values())
    total_ms = total_ns / 1e6
    print()
    print('  ========================================')
    print('   PER-FEATURE TIMING RESULTS')
    print('  ========================================')
    rows = []
    for name in ['TD','Spectral','Hurst','DFA','SampEn','Higuchi','LZ','Pol','Overhead']:
        ns = t[name]
        ms_pw = ns / N / 1e6  # ms per window
        pct = ns / total_ns * 100
        rows.append({
            'Feature': name,
            'ms/win': f'{ms_pw:.2f}',
            '% of total': f'{pct:.1f}%',
        })
    rows.sort(key=lambda r: float(r['ms/win']), reverse=True)

    # Add total
    rows.append({
        'Feature': 'TOTAL',
        'ms/win': f'{total_ms/N:.2f}',
        '% of total': '100.0%',
    })

    col_w = max(len(r['Feature']) for r in rows) + 2
    print(f'  {"Feature":<{col_w}}  {"ms/win":>8}  {"% of total":>10}')
    print(f'  {"-"*col_w}  {"-"*8}  {"-"*10}')
    for r in rows:
        print(f'  {r["Feature"]:<{col_w}}  {r["ms/win"]:>8}  {r["% of total"]:>10}')

    # Decision
    dfa_pct = t['DFA'] / total_ns * 100
    sampen_pct = t['SampEn'] / total_ns * 100
    print()
    print(f'  DFA share:    {dfa_pct:.1f}%')
    print(f'  SampEn share: {sampen_pct:.1f}%')
    print()

    if dfa_pct > 50:
        decision = 'OPTIMIZE DFA'
        print('  -- DECISION: OPTIMIZE DFA --')
        print(f'  DFA = {dfa_pct:.1f}% of runtime -> optimize before production')
    else:
        decision = 'LAUNCH PRODUCTION'
        print('  -- DECISION: LAUNCH PRODUCTION --')
        print(f'  DFA = {dfa_pct:.1f}% (< 50%) -> proceed to full H1R-V2')

    # ETA for full production
    ms_per_window = total_ms / N
    total_s = 313426 * ms_per_window / 1000
    print(f'\n  ETA for 313,426 windows: {total_s/3600:.1f} hours (single-core)')
    print(f'  ETA for 313,426 windows: {total_s/3600/8:.1f} hours (8-core parallel)')

    # Save
    report = {
        'meta': {'n_windows': N},
        'results': {name: {
            'total_ns': t[name],
            'ms_per_window': round(t[name] / N / 1e6, 2),
            'pct_of_total': round(t[name] / total_ns * 100, 1),
        } for name in t},
        'decision': decision,
        'dfa_share_pct': round(dfa_pct, 1),
        'sampen_share_pct': round(sampen_pct, 1),
        'total_ms_per_window': round(total_ms / N, 2),
    }
    report_path = OUT_PROFILE / 'feature_profile_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'  Report: {report_path}')
    print('=' * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())
