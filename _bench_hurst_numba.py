"""Quick benchmark: extract_all_features with Numba optimizations."""
import numpy as np
import time
from ulf1_feature_extractor import extract_all_features

np.random.seed(123)
h_det = np.random.randn(3600).astype(np.float32)
d_det = np.random.randn(3600).astype(np.float32)
z_det = np.random.randn(3600).astype(np.float32)
h_raw = np.random.randn(3600).astype(np.float32)
d_raw = np.random.randn(3600).astype(np.float32)

# Warmup Numba JIT
for _ in range(5):
    extract_all_features(h_det, d_det, z_det, h_raw, d_raw)

# Benchmark 100 windows
times = []
for i in range(100):
    t0 = time.perf_counter()
    extract_all_features(h_det, d_det, z_det, h_raw, d_raw)
    times.append(time.perf_counter() - t0)

avg_ms = np.mean(times) * 1000
std_ms = np.std(times) * 1000

# Fetch a result for display
feats = extract_all_features(h_det, d_det, z_det, h_raw, d_raw)

print(f"extract_all_features: {avg_ms:.2f} +/- {std_ms:.2f} ms/window")
print(f"Total features: {len(feats)}")
print(f"dyn_hurst:      {feats['dyn_hurst']:.4f}")
print(f"dyn_dfa_alpha:  {feats['dyn_dfa_alpha']:.4f}")
print(f"dyn_sampen:     {feats['dyn_sampen']:.4f}")

# Estimate full production
est_hours = 313426 * avg_ms / 1000 / 3600
print(f"Estimated 313426 windows: {est_hours:.1f} hours (single-core)")
print(f"Estimated with 8 cores:   {est_hours/8:.1f} hours")
