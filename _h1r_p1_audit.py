
import time
import h5py
import numpy as np
import sys

print('=' * 70)
print('  H1R-P1 FEATURE COST AUDIT')
print('=' * 70)

H5 = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1_recovered\ulf1_windows.h5'

np.random.seed(42)
N_TOTAL = 313426
N_SAMPLE = 100
indices = np.sort(np.random.choice(N_TOTAL, N_SAMPLE, replace=False))

print(f'\n  HDF5: {H5}')
print(f'  Sample: {N_SAMPLE} random windows')

print('  Loading window data...')
with h5py.File(H5, 'r') as f:
    H_det = f['H_det'][indices]
    D_det = f['D_det'][indices]
    Z_det = f['Z_det'][indices]
    H_raw = f['H_raw'][indices]
    D_raw = f['D_raw'][indices]
print(f'  Shape: {H_det.shape}')

from ulf1_recovered_pipeline import (
    time_domain_features, spectral_features,
    polarization_features, hurst_exponent, dfa_alpha,
    sample_entropy, lempel_ziv_complexity, complexity_features,
    higuchi_fd, dynamical_features
)

def td_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return time_domain_features(x_h)

def spec_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return spectral_features(x_h)

def pol_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return polarization_features(x_h_raw, x_d_raw)

def hurst_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return hurst_exponent(x_h)

def dfa_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return dfa_alpha(x_h)

def sampen_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return sample_entropy(x_h)

def lz_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return lempel_ziv_complexity(x_h)

def higuchi_fn(x_h, x_d, x_z, x_h_raw, x_d_raw):
    return higuchi_fd(x_h)

categories = [
    ('Time Domain',    td_fn),
    ('Spectral',       spec_fn),
    ('Polarization',   pol_fn),
    ('Hurst',          hurst_fn),
    ('DFA',            dfa_fn),
    ('Sample Entropy', sampen_fn),
    ('Lempel-Ziv',     lz_fn),
    ('Higuchi FD',     higuchi_fn),
]

print(f'\n  Profiling {N_SAMPLE} windows per category...\n')

results = {}
for name, fn in categories:
    t0 = time.time()
    ok = 0
    fail = 0
    for i in range(N_SAMPLE):
        try:
            fn(H_det[i], D_det[i], Z_det[i], H_raw[i], D_raw[i])
            ok += 1
        except Exception as e:
            fail += 1
    elapsed = time.time() - t0
    per_window = elapsed / N_SAMPLE
    results[name] = (per_window, elapsed, ok, fail)
    print(f'  {name:20s}: {elapsed:6.2f}s total, {per_window*1000:7.1f}ms/win, ok={ok} fail={fail}')

total_per_win = sum(r[0] for r in results.values())
total_time = sum(r[1] for r in results.values())

print(f'\n{"=" * 70}')
print(f'  {"Feature Group":20s}  {"sec/window":>12s}  {"%":>6s}')
print(f'  {"-" * 20}  {"-" * 12}  {"-" * 6}')
for name, (per_win, elapsed, ok, fail) in results.items():
    pct = (per_win / total_per_win) * 100 if total_per_win > 0 else 0
    print(f'  {name:20s}  {per_win:12.4f}  {pct:5.1f}%')
print(f'  {"-" * 20}  {"-" * 12}  {"-" * 6}')
print(f'  {"TOTAL":20s}  {total_per_win:12.4f}  100.0%')
print(f'\n  Total time: {total_time:.1f}s for {N_SAMPLE} windows')
print(f'  Effective rate: {N_SAMPLE/total_time:.2f} win/s')
print(f'  Projected 313k single-thread: {313426*total_per_win/3600:.1f} hours')

print(f'\n  --- Parallelism Projections ---')
for cores in [1, 2, 4, 8, 12, 16]:
    projected = 313426 * total_per_win / cores / 3600
    print(f'  {cores:2d} cores: {projected:6.1f}h ({projected*60:.0f} min)')

print(f'\n{"=" * 70}')
