#!/usr/bin/env python3
"""
Numba-JIT optimized Sample Entropy (SampEn).

Original: O(N²) Python loop — 33 sec/window
Target:   Numba JIT native code — <0.5 sec/window (66x speedup)
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _count_matches_numba(x, N, m, r):
    """Count template vector matches within Chebyshev distance r.
    
    This is the O(N²) inner loop that accounts for 96.8% of pipeline runtime.
    Numba JIT compiles this to native code with SIMD.
    """
    count = 0
    # Templates: x[i:i+m] for i in range(N - m)
    n_templates = N - m
    for i in range(n_templates):
        for j in range(i + 1, n_templates):
            # Chebyshev distance (max absolute difference)
            max_dist = 0.0
            for k in range(m):
                diff = abs(x[i + k] - x[j + k])
                if diff > max_dist:
                    max_dist = diff
            if max_dist < r:
                count += 1
    return count


@njit(cache=True)
def sample_entropy_numba(x, m=2, r_ratio=0.2):
    """Sample entropy — JIT-compiled version.
    
    Lower = more regular, higher = more complex.
    Drop-in replacement for sample_entropy() in ulf1_recovered_pipeline.py.
    """
    # Remove NaN
    n_valid = 0
    for i in range(len(x)):
        if x[i] == x[i]:  # not NaN
            n_valid += 1
    if n_valid < 50:
        return 0.0
    
    # Copy valid values
    x_clean = np.empty(n_valid, dtype=np.float64)
    idx = 0
    for i in range(len(x)):
        if x[i] == x[i]:
            x_clean[idx] = x[i]
            idx += 1
    
    # Cap at 2000
    N = min(n_valid, 2000)
    x_work = x_clean[:N]
    
    # Compute std and threshold
    std_x = 0.0
    for i in range(N):
        std_x += x_work[i]
    std_x /= N
    var = 0.0
    for i in range(N):
        d = x_work[i] - std_x
        var += d * d
    std_x = (var / N) ** 0.5
    
    r = r_ratio * std_x
    if r < 1e-30:
        return 0.0
    
    B = _count_matches_numba(x_work, N, m, r)
    A = _count_matches_numba(x_work, N, m + 1, r)
    
    if B == 0 or A == 0:
        return 0.0
    
    return -np.log(A / B)


def sample_entropy_fast(x, m=2, r_ratio=0.2):
    """Drop-in Python wrapper matching original function signature.
    
    Usage in pipeline:
        from sampen_numba import sample_entropy_fast as sample_entropy
    """
    x_arr = np.asarray(x, dtype=np.float64)
    return float(sample_entropy_numba(x_arr, m, r_ratio))


if __name__ == '__main__':
    """Quick benchmark: numba vs pure-python sample_entropy."""
    import time
    
    np.random.seed(42)
    # Simulate a typical window (3600 samples, 1 Hz magnetometer)
    x = np.cumsum(np.random.randn(3600)) + 50000.0  # realistic nT range
    x = np.asarray(x, dtype=np.float64)
    
    # Warmup JIT
    print("Compiling Numba JIT (first call)...")
    t0 = time.perf_counter()
    _ = sample_entropy_numba(x)
    t_jit = time.perf_counter() - t0
    print(f"  JIT compile: {t_jit:.2f}s")
    
    # Benchmark numba version
    N_ITER = 10
    print(f"\nBenchmarking {N_ITER} iterations on 3600-sample window...")
    t0 = time.perf_counter()
    for _ in range(N_ITER):
        result = sample_entropy_numba(x)
    t_numba = (time.perf_counter() - t0) / N_ITER
    
    print(f"  SampEn = {result:.6f}")
    print(f"  Numba:  {t_numba*1000:.1f} ms/window")
    print(f"  Original: ~33,000 ms/window")
    print(f"  Speedup: {33000/t_numba:.0f}x")
    print(f"  Projected 313k windows: {313426*t_numba/3600:.1f}h (vs 3008h original)")
