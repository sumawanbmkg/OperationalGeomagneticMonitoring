#!/usr/bin/env python3
# Debug: compare hurst_exponent vs _hurst_numba on 1 window with detail
import sys, time
from pathlib import Path
import numpy as np
import h5py

BASE = Path('D:/multi/scalogramv3')
sys.path.append(str(BASE))

from ulf1_recovered_pipeline import _hurst_numba, hurst_exponent as hurst_original

# Load single window
h5_path = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1_recovered' / 'ulf1_windows.h5'
with h5py.File(h5_path, 'r') as f:
    H_det = f['H_det']
    w = np.array(H_det[0], dtype=np.float64)

print(f'Window len={len(w)}, dtype={w.dtype}')
print(f'  min={w.min():.4f}, max={w.max():.4f}, mean={w.mean():.4f}, std={w.std():.4f}')
print(f'  NaN count={np.isnan(w).sum()}')
print()

# Reference: pure-Python float64 R/S
def hurst_py_float64(x):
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
        return 0.5, [], []
    log_sizes = np.log(sizes)
    log_rs = np.log(np.array(rs_vals) + 1e-30)
    from scipy import stats as sp_stats
    slope, _, _, _, _ = sp_stats.linregress(log_sizes, log_rs)
    return float(np.clip(slope, 0.0, 1.5)), sizes, rs_vals

# Run all 3
res_orig = hurst_original(w.astype(np.float32))
res_numba = _hurst_numba(w.astype(np.float32))
res_py64, sizes, rs_vals = hurst_py_float64(w.astype(np.float64))

print('='*60)
print(f'Original (float32):          {res_orig:.8f}')
print(f'Numba (compiled):            {res_numba:.8f}')
print(f'Pure-Python float64:         {res_py64:.8f}')
print('='*60)

# Also run Numba on float64
res_numba_f64 = _hurst_numba(w)
print(f'Numba on float64 input:      {res_numba_f64:.8f}')

# Also run original on float64
res_orig_f64 = hurst_original(w)
print(f'Original on float64 input:   {res_orig_f64:.8f}')
print()

# Compare per-scale
print('Scale  orig_R/S  numba_R/S  f64_R/S')
print('-'*50)
# For original - manually trace
x_clean = w.astype(np.float32)
x_clean = x_clean[~np.isnan(x_clean)]
N = len(x_clean)
max_k = min(N // 4, 1000)
scale_idx = 0
for k_int in [int(k) for k in np.logspace(np.log10(10), np.log10(max_k), num=20).astype(int)]:
    if k_int > N:
        break
    n_blocks = N // k_int
    if n_blocks < 1:
        continue
    rs_orig = []
    for i in range(n_blocks):
        block = x_clean[i*k_int:(i+1)*k_int]
        if np.std(block) < 1e-30:
            continue
        mean_b = np.mean(block)
        deviate = np.cumsum(block - mean_b)
        R = np.max(deviate) - np.min(deviate)
        S = np.std(block, ddof=1)
        if S > 1e-30:
            rs_orig.append(float(R / S))
    if len(rs_orig) > 0:
        mean_rs = np.mean(rs_orig)
        print(f'  {k_int:4d}  {mean_rs:.6f}')
        scale_idx += 1

print()
print(f'sizes:   {sizes}')
print(f'rs_vals: {[round(v,6) for v in rs_vals]}')
