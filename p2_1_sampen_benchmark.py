#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2.1 — Sample Entropy (SampEn) Variant Benchmark
==================================================
Head-to-head correctness + runtime comparison:

  A. Original  — pure Python O(N²), N≤2000, from ulf1_recovered_pipeline.py
  B. Numba     — JIT compiled, N≤2000, from sampen_numba.py
  C. DS2+Numba — downsample x[::2] before Numba
  D. DS4+Numba — downsample x[::4] before Numba
  E. DS10+Numba — downsample x[::10] before Numba
  F. PermEnt   — permutation entropy (scipy-based, for reference)

Acceptance Criteria:
  KEEP:    corr ≥ 0.99, speedup ≥ 10x
  OPTIMIZE: corr ≥ 0.95, speedup ≥ 20x
  REPLACE: corr ≥ 0.90, speedup ≥ 100x + feature importance equiv
"""

import time
import warnings
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings('ignore')

OUT = Path('D:/multi/scalogramv3')
N_WINDOWS = 100
N_SAMPLES = 3600  # 1 hour at 1 Hz
RNG_SEED = 42


# ══════════════════════════════════════════════════════════════════
# IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════════

def sample_entropy_original(x, m=2, r_ratio=0.2):
    """Pure Python O(N²) — copy from ulf1_recovered_pipeline.py:363."""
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
    """Numba JIT compiled — from sampen_numba.py."""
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

    N = min(n_valid, 2000)
    x_work = x_clean[:N]

    std_x = float(np.std(x_work))
    r = r_ratio * std_x
    if r < 1e-30:
        return 0.0

    B = _count_matches_numba(x_work, N, m, r)
    A = _count_matches_numba(x_work, N, m + 1, r)
    if B == 0 or A == 0:
        return 0.0
    return float(-np.log(A / B))


def permutation_entropy(x, m=3):
    """Normalized permutation entropy [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < m + 1:
        return 0.0
    # Subsample for speed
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
    H_max = np.log2(np.math.factorial(m))
    return float(H / H_max) if H_max > 0 else 0.0


# ══════════════════════════════════════════════════════════════════
# BENCHMARK HARNESS
# ══════════════════════════════════════════════════════════════════

def generate_test_windows(n_windows, n_samples, seed):
    """Generate realistic magnetometer-like test windows."""
    rng = np.random.RandomState(seed)
    windows = []
    for _ in range(n_windows):
        # Random walk + noise (mimics 1 Hz magnetometer)
        trend = np.cumsum(rng.randn(n_samples) * 0.1)
        noise = rng.randn(n_samples) * 5.0
        base = 50000.0 + trend + noise  # nT range
        windows.append(base)
    return windows


def benchmark_variant(func, windows, downsample=1, warmup=3):
    """Benchmark one function on all windows.
    
    Returns (values, total_seconds).
    """
    values = []
    # Warmup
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
    print('  P2.1 — SampEn Variant Benchmark')
    print(f'  {N_WINDOWS} windows × {N_SAMPLES} samples')
    print('=' * 72)

    # ── Generate test data ──
    print('\n[1/4] Generating test windows...')
    windows = generate_test_windows(N_WINDOWS, N_SAMPLES, RNG_SEED)
    print(f'  Created {N_WINDOWS} windows of {N_SAMPLES} samples each')
    print(f'  Value range: [{windows[0].min():.1f}, {windows[0].max():.1f}] nT')

    # ── Warmup Numba JIT ──
    print('\n[2/4] Compiling Numba JIT...')
    t0 = time.perf_counter()
    _ = sample_entropy_numba(windows[0])
    jit_time = time.perf_counter() - t0
    print(f'  JIT compile: {jit_time:.2f}s')

    # ── Run benchmarks ──
    print('\n[3/4] Running benchmarks...')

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
        results[name] = {
            'values': np.array(vals),
            'elapsed': elapsed,
            'sec_per_win': sec_per_win,
        }

    # Permutation entropy (reference only — different metric)
    print('  Running PermEntropy...', end=' ', flush=True)
    vals_pe, elapsed_pe = benchmark_variant(permutation_entropy, windows, warmup=1)
    sec_pe = elapsed_pe / N_WINDOWS
    print(f'{elapsed_pe:.2f}s total, {sec_pe:.4f}s/window')
    results['PermEntropy'] = {
        'values': np.array(vals_pe),
        'elapsed': elapsed_pe,
        'sec_per_win': sec_pe,
    }

    # ── Compute correctness metrics ──
    print('\n[4/4] Computing correctness metrics...')
    orig_vals = results['Original']['values']
    orig_sec = results['Original']['sec_per_win']

    # Build comparison table
    header = f"| {'Variant':<15} | {'sec/win':>10} | {'Speedup':>10} | {'r_pearson':>10} | {'r_spearman':>11} | {'MAE':>10} | {'MAX_DIFF':>10} | {'Verdict':>10} |"
    sep = '|' + '|'.join(['-' * (len(h) - 2) for h in header.split('|')[1:-1]]) + '|'

    print(f'\n  ── Benchmark Results ({N_WINDOWS} windows) ──\n')
    print(header)
    print(sep)

    for name, data in results.items():
        vals = data['values']
        sec = data['sec_per_win']
        speedup = orig_sec / sec if sec > 0 else 0

        if name == 'PermEntropy':
            # Different metric — report runtime only
            print(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {'---':>10} | {'---':>11} | {'---':>10} | {'---':>10} | {'REF':>10} |")
            continue

        # Correctness vs original
        # Filter out 0.0/0.0 pairs for correlation
        mask = (orig_vals > 1e-10) & (vals > 1e-10)
        if mask.sum() < 5:
            r_p, r_s, mae, maxd = 0.0, 0.0, 0.0, 0.0
        else:
            r_p, _ = pearsonr(orig_vals[mask], vals[mask])
            r_s, _ = spearmanr(orig_vals[mask], vals[mask])
            mae = float(np.mean(np.abs(orig_vals - vals)))
            maxd = float(np.max(np.abs(orig_vals - vals)))

        # Verdict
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

        print(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {r_p:>10.4f} | {r_s:>11.4f} | {mae:>10.6f} | {maxd:>10.6f} | {verdict:>10} |")

    # ── Summary ──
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

    # Time savings projection
    total_windows = 313426  # from H1R audit
    orig_total_h = orig_sec * total_windows / 3600
    print(f'\n  Projected for {total_windows} windows:')
    print(f'    Original: {orig_total_h:.0f} hours')
    for name in ['Numba', 'DS4+Numba', 'DS10+Numba']:
        sec = results[name]['sec_per_win']
        proj_h = sec * total_windows / 3600
        print(f'    {name:<15}: {proj_h:.1f} hours ({orig_total_h/proj_h:.0f}x faster)')

    # Save results
    out_path = OUT / 'p2_1_sampen_benchmark_results.txt'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('P2.1 — SampEn Variant Benchmark Results\n')
        f.write(f'Date: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'Windows: {N_WINDOWS}, Samples: {N_SAMPLES}\n\n')
        f.write(header + '\n')
        f.write(sep + '\n')
        # Re-generate table for file
        for name, data in results.items():
            vals = data['values']
            sec = data['sec_per_win']
            speedup = orig_sec / sec if sec > 0 else 0
            if name == 'PermEntropy':
                f.write(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {'---':>10} | {'---':>11} | {'---':>10} | {'---':>10} | {'REF':>10} |\n")
                continue
            mask = (orig_vals > 1e-10) & (vals > 1e-10)
            if mask.sum() >= 5:
                r_p, _ = pearsonr(orig_vals[mask], vals[mask])
                r_s, _ = spearmanr(orig_vals[mask], vals[mask])
                mae = float(np.mean(np.abs(orig_vals - vals)))
                maxd = float(np.max(np.abs(orig_vals - vals)))
            else:
                r_p, r_s, mae, maxd = 0.0, 0.0, 0.0, 0.0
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
            f.write(f"| {name:<15} | {sec:>10.4f} | {speedup:>9.1f}x | {r_p:>10.4f} | {r_s:>11.4f} | {mae:>10.6f} | {maxd:>10.6f} | {verdict:>10} |\n")
    print(f'\n  Results saved: {out_path}')
    print('=' * 72)


if __name__ == '__main__':
    main()
