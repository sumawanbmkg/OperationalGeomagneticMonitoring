#!/usr/bin/env python3
"""Per-feature profiling for H1R optimization."""
import time, sys, numpy as np, h5py
sys.path.insert(0, r'd:\multi\scalogramv3')
from ulf1_recovered_pipeline import (
    time_domain_features, spectral_features, hurst_exponent,
    dfa_alpha, sample_entropy, higuchi_fd,
    lempel_ziv_complexity, polarization_features, dynamical_features,
    complexity_features, FS
)

h5 = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1_recovered\ulf1_windows.h5'
with h5py.File(h5, 'r') as f:
    H_det = f['H_det']
    D_det = f['D_det']
    Z_det = f['Z_det']
    H_raw = f['H_raw']
    D_raw = f['D_raw']
    N = min(100, H_det.shape[0])
    idxs = np.random.RandomState(42).choice(H_det.shape[0], N, replace=False)
    samples = []
    for i in idxs:
        samples.append({
            'h_d': np.array(H_det[i], dtype=np.float64),
            'd_d': np.array(D_det[i], dtype=np.float64),
            'z_d': np.array(Z_det[i], dtype=np.float64),
            'h_r': np.array(H_raw[i], dtype=np.float64),
            'd_r': np.array(D_raw[i], dtype=np.float64),
        })

print(f'Profiling {N} random windows...')
print(f'Window size: {len(samples[0]["h_d"])} samples')
print()

functions = [
    ('TD',        lambda s: time_domain_features(s['h_d'])),
    ('Spectral',  lambda s: spectral_features(s['h_d'])),
    ('D-TD',      lambda s: time_domain_features(s['d_d'])),
    ('Polarization', lambda s: polarization_features(s['h_r'], s['d_r'])),
    ('Hurst',     lambda s: hurst_exponent(s['h_d'])),
    ('DFA',       lambda s: dfa_alpha(s['h_d'])),
    ('SampleEnt', lambda s: sample_entropy(s['h_d'])),
    ('Higuchi',   lambda s: higuchi_fd(s['h_d'])),
    ('LZ',        lambda s: lempel_ziv_complexity(s['h_d'])),
    ('Dynamical', lambda s: dynamical_features(s['h_d'])),
    ('Complexity', lambda s: complexity_features(s['h_d'])),
    ('ALL',       lambda s: (
        time_domain_features(s['h_d']) or {},
        spectral_features(s['h_d']) or {},
        time_domain_features(s['d_d']) or {},
        polarization_features(s['h_r'], s['d_r']) or {},
        dynamical_features(s['h_d']) or {},
        complexity_features(s['h_d']) or {},
    )),
]

results = []
for name, fn in functions:
    t0 = time.perf_counter()
    for s in samples:
        fn(s)
    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000
    per_ms = total_ms / N
    results.append((name, total_ms, per_ms))

# Print results sorted by ms/window descending
print(f"{'Feature':<16s} {'Total (ms)':>10s} {'ms/window':>10s} {'% of ALL':>10s}")
print('-' * 50)
all_ms = results[-1][2]
for name, total, per in sorted(results, key=lambda x: -x[2]):
    pct = 100 * per / all_ms
    print(f'{name:<16s} {total:>10.1f} {per:>10.2f} {pct:>9.1f}%')
print()
print(f'Throughput: {1000/all_ms:.2f} windows/sec')
print(f'Projected 313426 windows: {313426*all_ms/1000/3600:.1f}h')
