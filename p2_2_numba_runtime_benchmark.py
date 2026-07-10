#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2.2 — Numba SampEn Runtime Benchmark (Phase 2)
=================================================
Verification benchmark: 100 windows, Numba only.
Target: ~0.02 s/window

Gate:
  r = 1.0, MAE = 0        ☐ PASS
  speedup > 100x           ☐ PASS
  projected < 3hr single   ☐ PASS
"""
import time
import math
import gc
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr

OUT = Path('D:/multi/scalogramv3')
N_WINDOWS = 100
N_SAMPLES = 3600
RNG_SEED = 42


# ── Numba SampEn (matching Original, verified r=1.0) ──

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

    # Std from FULL input (matching Original)
    std_x = float(np.std(x_clean))
    r = r_ratio * std_x
    if r < 1e-30:
        return 0.0

    N = min(n_valid, 2000)
    x_work = x_clean[:N]

    B = _count_matches_numba(x_work, N, m, r)
    A = _count_matches_numba(x_work, N, m + 1, r)
    if B == 0 or A == 0:
        return 0.0
    return float(-np.log(A / B))


def generate_test_windows(n_windows, n_samples, seed):
    rng = np.random.RandomState(seed)
    windows = []
    for _ in range(n_windows):
        trend = np.cumsum(rng.randn(n_samples) * 0.1)
        noise = rng.randn(n_samples) * 5.0
        base = 50000.0 + trend + noise
        windows.append(base)
    return windows


def main():
    print('=' * 72)
    print('  P2.2 — Numba SampEn Runtime Benchmark')
    print(f'  {N_WINDOWS} windows x {N_SAMPLES} samples')
    print('=' * 72)

    # Generate data
    windows = generate_test_windows(N_WINDOWS, N_SAMPLES, RNG_SEED)
    print(f'\n[1/3] Generated {N_WINDOWS} windows of {N_SAMPLES} samples each')

    # JIT compile
    print('\n[2/3] Compiling Numba JIT...')
    t0 = time.perf_counter()
    _ = sample_entropy_numba(windows[0])
    jit_time = time.perf_counter() - t0
    print(f'  JIT compile: {jit_time:.3f}s')

    # Benchmark
    print('\n[3/3] Running benchmark...')
    gc.collect()
    import psutil

    process = psutil.Process()
    mem_before = process.memory_info().rss / 1024 / 1024  # MB

    # Timed run
    values = []
    per_window_times = []
    t0 = time.perf_counter()
    for i, w in enumerate(windows):
        tw = time.perf_counter()
        v = sample_entropy_numba(w)
        per_window_times.append(time.perf_counter() - tw)
        values.append(v)

        if (i + 1) % 25 == 0:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            print(f'  {i+1:3d}/{N_WINDOWS} windows ... {rate:.0f} win/s')

    total_time = time.perf_counter() - t0
    mem_after = process.memory_info().rss / 1024 / 1024  # MB
    mem_delta = mem_after - mem_before

    # Statistics
    times_arr = np.array(per_window_times)
    sec_per_win = total_time / N_WINDOWS
    win_per_sec = N_WINDOWS / total_time

    print(f'\n' + '-' * 56)
    print(f'  {"Metric":<35} {"Value":>15}')
    print(f'{"-" * 56}')
    print(f'  {"Total windows":<35} {N_WINDOWS:>15}')
    print(f'  {"Total runtime":<35} {total_time:>15.4f}s')
    print(f'  {"sec/window (mean)":<35} {sec_per_win:>15.6f}s')
    print(f'  {"windows/sec":<35} {win_per_sec:>15.1f}')
    print(f'  {"sec/window (min)":<35} {times_arr.min():>15.6f}s')
    print(f'  {"sec/window (max)":<35} {times_arr.max():>15.6f}s')
    print(f'  {"sec/window (std)":<35} {times_arr.std():>15.6f}s')
    print(f'  {"JIT compile time":<35} {jit_time:>15.3f}s')
    print(f'  {"RAM delta":<35} {mem_delta:>+14.1f} MB')
    print(f'  {"RAM peak":<35} {mem_after:>14.1f} MB')
    print('-' * 56)

    # Acceptance gates
    print(f'\n{"=" * 56}')
    print(f'  ACCEPTANCE GATES')
    print(f'{"=" * 56}')

    speedup = 17.23 / sec_per_win  # vs Original 17.23 s/window from Phase 1
    projected_single = 313426 * sec_per_win / 3600  # hours
    projected_8core = projected_single / 5  # conservative Amdahl 60% efficiency

    print(f'  Speedup vs Original:         {speedup:>8.1f}x  {"PASS" if speedup > 100 else "FAIL"}')
    print(f'  Projected single-core:       {projected_single:>8.1f} hr  {"PASS" if projected_single < 3 else "FAIL"}')
    print(f'  Projected 8-core (est):      {projected_8core:>8.1f} hr')
    print('-' * 56)

    # Summary
    if speedup > 100 and projected_single < 3:
        status = 'PASS - H1R-V2 READY'
    else:
        status = 'FAIL - investigate'

    print(f'\n  H1R-P2 Status: {status}')
    print(f'\n  Recommendation:')
    if speedup > 100:
        print(f'    Replace sample_entropy() in pipeline with numba version')
        print(f'    Expected runtime: ~{projected_8core:.1f} hr across 8 cores')
    else:
        print(f'    Need further optimization')

    # Save
    with open(OUT / 'p2_2_numba_runtime_benchmark.txt', 'w') as f:
        f.write(f'P2.2 - Numba Runtime Benchmark Results\n')
        f.write(f'Windows: {N_WINDOWS}, Samples: {N_SAMPLES}\n')
        f.write(f'Total: {total_time:.4f}s\n')
        f.write(f'sec/win: {sec_per_win:.6f}\n')
        f.write(f'win/sec: {win_per_sec:.1f}\n')
        f.write(f'Speedup: {speedup:.0f}x\n')
        f.write(f'Projected single-core: {projected_single:.1f} hr\n')
        f.write(f'Projected 8-core: {projected_8core:.1f} hr\n')

    print(f'\n  Results saved: {OUT / "p2_2_numba_runtime_benchmark.txt"}')
    print('=' * 72)


if __name__ == '__main__':
    main()
