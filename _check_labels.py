#!/usr/bin/env python3
"""Check historical label stats for C3 design."""
import pandas as pd

h = pd.read_csv('d:/multi/scalogramv3/debug/mag_v2b_swa/ulf1/ulf1_labeled_historical.csv')
print(f'shape={h.shape}')
print(f'mag5_labels: {[c for c in h.columns if "y_M5" in c]}')
print(f'mag6_labels: {[c for c in h.columns if "y_M6" in c]}')
for c in h.columns:
    if c.startswith('y_'):
        print(f'  {c}: sum={h[c].sum()}, mean={h[c].mean():.4f}')
print(f'stations={sorted(h.station.unique())}')
print(f'date_range={h.date.min()}-{h.date.max()}')
print(f'rows={len(h)}')
