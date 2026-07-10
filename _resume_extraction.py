#!/usr/bin/env python3
"""Resume 2024-2025 feature extraction from checkpoint."""
import sys, time
sys.path.insert(0, r'D:\multi\scalogramv3')
from ulf1_recovered_pipeline import run_feature_extraction, OUT

h5_path = OUT / 'ulf1_windows.h5'
meta_path = OUT / 'ulf1_window_meta.csv'

t0 = time.time()
run_feature_extraction(h5_path, meta_path)
elapsed = time.time() - t0
print(f'\nTotal resume time: {elapsed:.1f}s ({elapsed/60:.1f} min)')
