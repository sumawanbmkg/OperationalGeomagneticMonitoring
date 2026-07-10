#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2.1 — Sample Entropy (SampEn) Variant Benchmark - Phase 1 Validation
==================================================
Head-to-head correctness comparison on small N.
"""
import time
import warnings
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings('ignore')

OUT = Path('D:/multi/scalogramv3')
N_WINDOWS = 10   # Phase 1: validation only
N_SAMPLES = 3600  # 1 hour at 1 Hz
RNG_SEED = 42

# Implementations (same as before)
def sample_entropy_original(x, m=2, r_ratio=0.2):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    N = len(x)
    if N < 50:
        return 0.0
    std_x = np.std(x)
    r = r_ratio * std_x
    if r < 1e-30:
        return 0.0
    N = min(N, 2000)
    x = x[:N]

    def _count_matches(m_dim):
        templates = np.array([x[i:i + m_dim] for i in range(N - m_dim)])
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


def sample_entropy_numba(x, m=2, r_ratio=0.2):
    from numba import njit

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

    x_arr = np.asarray(x, dtype=np.float64)
    x_clean = x_arr[~np.isnan(x_arr)]
    n_valid = len(x_clean)
    if n_valid < 50:
        return 0.0

    # Compute std from FULL input (matching Original behavior)
    std_x = float(np.std(x_clean))
    r = r_ratio * std_x
    if r < 1e-30:
        return 0.0

    # THEN trim to N=2000
    N = min(n_valid, 2000)
    x_work = x_clean[:N]

    B = _count_matches_numba(x_work, N, m, r)
    A = _count_matches_numba(x_work, N, m + 1, r)
    if B == 0 or A == 0:
        return 0.0
    return float(-np.log(A / B))


def permutation_entropy(x, m=3):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < m + 1:
        return 0.0
    if n > 2000:
        step = n // 2000
        x = x[::step]
        n = len(x)
    from itertools import permutations
    from collections import Counter
    perms = [tuple(np.argsort(x[i:i + m])) for i in range(n - m + 1)]
    counts = Counter(perms)
    probs = np.array(list(counts.values()), dtype=np.float64) / len(perms)
    from scipy.stats import entropy as sp_entropy
    H = sp_entropy(probs, base=2)
    import math
    H_max = np.log2(math.factorial(m))
    return float(H / H_max) if H_max > 0 else 0.0


def generate_test_windows(n_windows, n_samples, seed):
    rng = np.random.RandomState(seed)
    windows = []
    for _ in range(n_windows):
        trend = np.cumsum(rng.randn(n_samples) * 0.1)
        noise = rng.randn(n_samples) * 5.0
        base = 50000.0 + trend + noise  # nT range
        windows.append(base)
    return windows


def benchmark_variant(func, windows, downsample=1, warmup=3):
    values = []
    for i in range(min(warmup, len(windows))):
        w = windows[i]
        if downsample > 1:
            w = w[::downsample]
        _ = func(w)

    t0 = time.perf_counter()
    for w in windows:
        if downsample > 1:
            w = w[::downsample]
        v = func(w)
        values.append(v)
    elapsed = time.perf_counter() - t0
    return values, elapsed


def main():
    print('=' * 72)
    print('  P2.1 — SampEn Variant Benchmark (PHASE 1 VALIDATION)')
    print(f'  {N_WINDOWS} windows × {N_SAMPLES} samples')
    print('=' * 72)

    windows = generate_test_windows(N_WINDOWS, N_SAMPLES, RNG_SEED)
    print(f'\n[1/3] Generated {N_WINDOWS} windows of {N_SAMPLES} samples each')

    print('\n[2/3] Compiling Numba JIT...')
    t0 = time.perf_counter()
    _ = sample_entropy_numba(windows[0])
    jit_time = time.perf_counter() - t0
    print(f'  JIT compile: {jit_time:.2f}s')

    print('\n[3/3] Running benchmarks...')
    variants = [
        ('Original',     sample_entropy_original, 1),
        ('Numba',        sample_entropy_numba,    1),
        ('DS2+Numba',    sample_entropy_numba,    2),
        ('DS4+Numba',    sample_entropy_numba,    4),
        ('DS10+Numba',   sample_entropy_numba,   10),
    ]

    results = {}
    for name, func, ds in variants:
        print(f'  Running {name}...', end=' ', flush=True)
        vals, elapsed = benchmark_variant(func, windows, downsample=ds)
        sec_per_win = elapsed / N_WINDOWS
        print(f'{elapsed:.2f}s total, {sec_per_win:.4f}s/window')
        results[name] = {'values': np.array(vals), 'elapsed': elapsed, 'sec_per_win': sec_per_win}

    vals_pe, elapsed_pe = benchmark_variant(permutation_entropy, windows, warmup=1)
    sec_pe = elapsed_pe / N_WINDOWS
    print(f'  Running PermEntropy... {elapsed_pe:.2f}s total, {sec_pe:.4f}s/window')
    results['PermEntropy'] = {'values': np.array(vals_pe), 'elapsed': elapsed_pe, 'sec_per_win': sec_pe}

    print('\n' + '=' * 72)
    print('  CORRECTNESS METRICS (vs Original)')
    print('=' * 72)
    header = f"| {'Variant':<15} | {'sec/win':>10} | {'Speedup':>10} | {'r_pearson':>10} | {'MAE':>10} | {'MAX_DIFF':>10} |"
    sep = '|' + '|'.join(['-' * (len(h) - 2) for h in header.split('|')[1:-1]]) + '|'
    print(header)
    print(sep)

    orig_vals = results['Original']['values']
    orig_sec = results['Original']['sec_per_win']

    for name, data in results.items():
        vals = data['values']
        sec = data['sec_per_win']
        speedup = orig_sec / sec if sec > 0 else 0

        if name == 'PermEntropy':
            print(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {'---':>10} | {'---':>10} | {'---':>10} |")
            continue

        mask = (orig_vals > 1e-10) & (vals > 1e-10)
        if mask.sum() < 5:
            r_p, mae, maxd = 0.0, 0.0, 0.0
        else:
            r_p, _ = pearsonr(orig_vals[mask], vals[mask])
            mae = float(np.mean(np.abs(orig_vals - vals)))
            maxd = float(np.max(np.abs(orig_vals - vals)))

        if name == 'Original':
            verdict = 'BASELINE'
        elif r_p >= 0.99 and speedup >= 10:
            verdict = 'KEEP'
        elif r_p >= 0.95 and speedup >= 20:
            verdict = 'OPTIMIZE'
        elif r_p >= 0.90 and speedup >= 100:
            verdict = 'REPLACE'
        elif r_p >= 0.90:
            verdict = 'CANDIDATE'
        else:
            verdict = 'REJECT'

        print(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {r_p:>10.4f} | {mae:>10.6f} | {maxd:>10.6f} |")

    print('\n' + '=' * 72)
    print('  SUMMARY')
    print('=' * 72)
    for name in ['Numba', 'DS2+Numba', 'DS4+Numba', 'DS10+Numba']:
        vals = results[name]['values']
        sec = results[name]['sec_per_win']
        speedup = orig_sec / sec if sec > 0 else 0
        mask = (orig_vals > 1e-10) & (vals > 1e-10)
        if mask.sum() >= 5:
            r_p, _ = pearsonr(orig_vals[mask], vals[mask])
        else:
            r_p = 0.0
        print(f'  {name:<15}: {speedup:>6.1f}x speedup, r={r_p:.4f}')

    out_path = OUT / 'p2_1_sampen_benchmark_phase1_results.txt'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('P2.1 — SampEn Variant Benchmark Phase 1 Results\\n')
        f.write(f'Date: {time.strftime("%Y-%m-%d %H:%M:%S")}\\n')
        f.write(f'Windows: {N_WINDOWS}, Samples: {N_SAMPLES}\\n\\n')
        f.write(header + '\\n')
        f.write(sep + '\\n')
        for name, data in results.items():
            vals = data['values']
            sec = data['sec_per_win']
            speedup = orig_sec / sec if sec > 0 else 0
            if name == 'PermEntropy':
                f.write(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {'---':>10} | {'---':>10} | {'---':>10} |\\n")
                continue
            mask = (orig_vals > 1e-10) & (vals > 1e-10)
            if mask.sum() >= 5:
                r_p, _ = pearsonr(orig_vals[mask], vals[mask])
                mae = float(np.mean(np.abs(orig_vals - vals)))
                maxd = float(np.max(np.abs(orig_vals - vals)))
            else:
                r_p, mae, maxd = 0.0, 0.0, 0.0
            if name == 'Original':
                verdict = 'BASELINE'
            elif r_p >= 0.99 and speedup >= 10:
                verdict = 'KEEP'
            elif r_p >= 0.95 and speedup >= 20:
                verdict = 'OPTIMIZE'
            elif r_p >= 0.90 and speedup >= 100:
                verdict = 'REPLACE'
            elif r_p >= 0.90:
                verdict = 'CANDIDATE'
            else:
                verdict = 'REJECT'
            f.write(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {r_p:>10.4f} | {mae:>10.6f} | {maxd:>10.6f} |\\n")
    print(f'\\n  Results saved: {out_path}')


if __name__ == '__main__':
    main()
