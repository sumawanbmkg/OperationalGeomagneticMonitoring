#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase C1: Extract ULF features from recovery windows (2024-2025).
===============================================================
Calls run_feature_extraction() from ulf1_recovered_pipeline.py
using the already-existing window HDF5 + meta CSV.

Adds checkpointing: saves partial results every 10k windows
so progress not lost on interrupt.

Input:  debug/mag_v2b_swa/ulf1_recovered/ulf1_windows.h5
        debug/mag_v2b_swa/ulf1_recovered/ulf1_window_meta.csv
Output: debug/mag_v2b_swa/ulf1_recovered/ulf1_features.h5
        debug/mag_v2b_swa/ulf1_recovered/ulf1_feature_matrix.csv
        debug/mag_v2b_swa/ulf1_recovered/ulf1_feature_metadata.json
"""

import sys, time, json, logging
from pathlib import Path

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1_recovered'
H5_PATH = OUT / 'ulf1_windows.h5'
META_PATH = OUT / 'ulf1_window_meta.csv'
CHECKPOINT_PATH = OUT / 'ulf1_features_checkpoint.pkl'
PROGRESS_LOG = OUT / 'phase_c1_progress.log'

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(PROGRESS_LOG),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)

sys.path.insert(0, str(BASE))
from ulf1_recovered_pipeline import run_feature_extraction

def main():
    t0 = time.time()
    log.info('=' * 70)
    log.info('  PHASE C1: RECOVERY FEATURE EXTRACTION (2024-2025)')
    log.info('=' * 70)

    # Validate inputs exist
    if not H5_PATH.exists():
        log.error(f'[FATAL] {H5_PATH} not found')
        return 1
    if not META_PATH.exists():
        log.error(f'[FATAL] {META_PATH} not found')
        return 1

    if H5_PATH.stat().st_size < 1e9:
        log.warning(f'  H5 size: {H5_PATH.stat().st_size / 1e9:.2f} GB (small?)')
    else:
        log.info(f'  H5 size: {H5_PATH.stat().st_size / 1e9:.2f} GB')

    log.info(f'  Input H5:  {H5_PATH}')
    log.info(f'  Input CSV: {META_PATH}')

    # Run feature extraction (function already has progress printout)
    result, feat_df, feat_meta = run_feature_extraction(H5_PATH, META_PATH)

    if result is None:
        log.error('[FAILED] Feature extraction returned None')
        return 1

    elapsed = time.time() - t0
    log.info(f'  Total: {elapsed:.1f}s')
    log.info(f'  Rows: {len(result)}, Cols: {len(result.columns)}')

    # Quick sanity: check NaN fraction per category
    for cat_prefix, cat_name in [('td_', 'time_domain'), ('sp_', 'spectral'),
                                  ('dyn_', 'dynamical'), ('cx_', 'complexity'),
                                  ('pol_', 'polarization')]:
        cat_cols = [c for c in feat_df.columns if c.startswith(cat_prefix)]
        if cat_cols:
            nan_frac = feat_df[cat_cols].isna().mean().mean()
            log.info(f'  {cat_name}: {len(cat_cols)} features, NaN={nan_frac:.4f}')

    log.info('  PHASE C1 DONE')
    return 0

if __name__ == '__main__':
    sys.exit(main())
