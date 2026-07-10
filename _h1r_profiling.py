#!/usr/bin/env python3
"""H1R Runtime Profiling Audit — measure actual extract_all_features throughput."""
import sys, os, time, json
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import h5py
from pathlib import Path

sys.path.insert(0, 'd:/multi/scalogramv3')
from ulf1_recovered_pipeline import extract_all_features, OUT

h5_path = OUT / 'ulf1_windows.h5'
meta_path = OUT / 'ulf1_window_meta.csv'

if not h5_path.exists():
    print(f'ERROR: {h5_path} not found')
    sys.exit(1)

print('=' * 70)
print('  H1R RUNTIME PROFILING AUDIT')
print('=' * 70)
print(f'\n  HDF5: {h5_path}')
print(f'  Size: {h5_path.stat().st_size / 1e9:.1f} GB')

with h5py.File(h5_path, 'r') as f:
    n_windows = f['H_raw'].shape[0]
    print(f'  Windows: {n_windows}')
    
    H_raw = f['H_raw']
    D_raw = f['D_raw']
    Z_raw = f['Z_raw']
    H_det = f['H_det']
    D_det = f['D_det']
    Z_det = f['Z_det']

    # ── Warmup + verify first window ──
    feats0 = extract_all_features(
        np.array(H_det[0]), np.array(D_det[0]), np.array(Z_det[0]),
        np.array(H_raw[0]), np.array(D_raw[0])
    )
    print(f'\n  First window features: {len(feats0)}')
    print(f'  Feature names: {list(feats0.keys())}')

    # ── Benchmark: 10 windows ──
    N10 = 10
    t0 = time.perf_counter()
    for i in range(N10):
        feats = extract_all_features(
            np.array(H_det[i]), np.array(D_det[i]), np.array(Z_det[i]),
            np.array(H_raw[i]), np.array(D_raw[i])
        )
    t10 = time.perf_counter() - t0
    rate10 = N10 / t10
    eta10 = n_windows / rate10

    # ── Benchmark: 100 windows ──
    N100 = 100
    t0 = time.perf_counter()
    for i in range(N100):
        feats = extract_all_features(
            np.array(H_det[i]), np.array(D_det[i]), np.array(Z_det[i]),
            np.array(H_raw[i]), np.array(D_raw[i])
        )
    t100 = time.perf_counter() - t0
    rate100 = N100 / t100
    eta100 = n_windows / rate100

    # ── Per-category timing ──
    # Time each feature group separately (10 windows each, avg)
    from ulf1_recovered_pipeline import (
        time_domain_features, spectral_features,
        dynamical_features, complexity_features, polarization_features
    )
    
    category_times = {}
    for cat_name, feat_fn in [
        ('time_domain', lambda x: time_domain_features(x)),
        ('spectral', lambda x: spectral_features(x)),
        ('dynamical', lambda x: dynamical_features(x)),
        ('complexity', lambda x: complexity_features(x)),
        ('polarization', lambda h,d: polarization_features(h, d)),
    ]:
        n_cat = 10
        t0 = time.perf_counter()
        if cat_name == 'polarization':
            for i in range(n_cat):
                feat_fn(np.array(H_raw[i]), np.array(D_raw[i]))
        else:
            for i in range(n_cat):
                feat_fn(np.array(H_det[i]))
        cat_times[cat_name] = (time.perf_counter() - t0) / n_cat

print(f'\n── Benchmark Results ──')
print(f'  {"Sample":>8s}  {"Total (s)":>10s}  {"Rate (win/s)":>13s}  {"ETA 313k (h)":>13s}')
print(f'  {"──────":>8s}  {"────────":>10s}  {"────────────":>13s}  {"────────────":>13s}')
print(f'  {N10:>8d}  {t10:>10.3f}  {rate10:>13.3f}  {eta10/3600:>13.1f}')
print(f'  {N100:>8d}  {t100:>10.3f}  {rate100:>13.3f}  {eta100/3600:>13.1f}')

print(f'\n── Per-Category Breakdown (avg sec/window) ──')
total_cat = sum(cat_times.values())
for cat, t in sorted(cat_times.items(), key=lambda x: -x[1]):
    pct = 100 * t / total_cat if total_cat > 0 else 0
    print(f'  {cat:20s}  {t*1000:>8.2f} ms  ({pct:5.1f}%)')
print(f'  {"─"*20}  {"─"*8}  {"─"*8}')
print(f'  {"TOTAL":20s}  {total_cat*1000:>8.2f} ms  (100.0%)')

print(f'\n── Projection Summary ──')
print(f'  At 10-window rate: {eta10/3600:.1f} hours ({eta10/86400:.2f} days)')
print(f'  At 100-window rate: {eta100/3600:.1f} hours ({eta100/86400:.2f} days)')

# Save results
results = {
    'n_windows': n_windows,
    'bench_10': {'windows': N10, 'total_s': t10, 'rate': rate10, 'eta_s': eta10},
    'bench_100': {'windows': N100, 'total_s': t100, 'rate': rate100, 'eta_s': eta100},
    'per_category_ms': {k: v*1000 for k, v in cat_times.items()},
}
result_path = OUT / '_h1r_profiling_results.json'
with open(result_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\n  Results saved: {result_path}')
print('\n  PROFILING DONE')
print('=' * 70)
