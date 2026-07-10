#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
H1R-V2 MINI VALIDATION (1000 windows)
======================================
Functional audit of Numba-optimized feature pipeline at moderate scale.

Checks:
  M1 — rows == 1000
  M2 — global NaN rate < 1%
  M3 — dyn_sampen health (non-null > 99%, variance > 0)
  M4 — constant features (expected vs unexpected)
  M5 — runtime & throughput projection

Acceptance gate:
  PASS if:
    - rows = 1000
    - NaN < 1%
    - dyn_sampen variance > 0
    - unexpected_constant_features <= 2

Output:
  - ulf1_mini_val_features.h5
  - ulf1_mini_val_feature_matrix.csv
  - ulf1_mini_val_report.json
"""

import sys, json, time, warnings, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
OUT_RECOVERED = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1_recovered'

sys.path.append(str(BASE))
from ulf1_feature_extractor import extract_all_features, WIN_LEN, FS

EXPECTED_CONSTANTS = {'sp_power_Pc1', 'sp_ratio_Pc1'}
N_TEST = 1000


def main():
    print('=' * 70)
    print('  H1R-V2 MINI VALIDATION (1000 windows)')
    print('=' * 70)

    h5_path = OUT_RECOVERED / 'ulf1_windows.h5'
    meta_path = OUT_RECOVERED / 'ulf1_window_meta.csv'

    if not h5_path.exists():
        print(f'  [ERROR] {h5_path} missing')
        return 1
    if not meta_path.exists():
        print(f'  [ERROR] {meta_path} missing')
        return 1

    print('  Loading window metadata...')
    meta_df = pd.read_csv(meta_path)
    n_total = len(meta_df)
    n_test = min(N_TEST, n_total)
    meta_df = meta_df.head(n_test).copy()
    print(f'  Total windows available: {n_total}')
    print(f'  Validating on first {n_test} windows')

    OUT_MINI = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1_mini_val'
    OUT_MINI.mkdir(parents=True, exist_ok=True)

    out_h5 = OUT_MINI / 'ulf1_features.h5'
    out_csv = OUT_MINI / 'ulf1_feature_matrix.csv'
    out_report = OUT_MINI / 'mini_val_report.json'

    t0 = time.time()
    all_features = []
    numba_errors = 0
    window_errors = []

    print('  Extracting features...')

    with h5py.File(h5_path, 'r') as f:
        H_raw = f['H_raw']
        D_raw = f['D_raw']
        Z_raw = f['Z_raw']
        H_det = f['H_det']
        D_det = f['D_det']
        Z_det = f['Z_det']

        for i in range(n_test):
            if (i + 1) % 100 == 0 or i == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (n_test - i - 1) / rate if rate > 0 else 0
                pct = (i + 1) / n_test * 100
                print(f'  [{i+1}/{n_test}] {pct:.0f}%, '
                      f'{elapsed:.1f}s elapsed, ETA {eta:.0f}s')

            try:
                h_r = np.array(H_raw[i], dtype=np.float32)
                d_r = np.array(D_raw[i], dtype=np.float32)
                z_r = np.array(Z_raw[i], dtype=np.float32)
                h_d = np.array(H_det[i], dtype=np.float32)
                d_d = np.array(D_det[i], dtype=np.float32)
                z_d = np.array(Z_det[i], dtype=np.float32)

                feats = extract_all_features(h_d, d_d, z_d, h_r, d_r)
                all_features.append(feats)

            except Exception as e:
                print(f'    [ERROR] Window {i}: {e}')
                numba_errors += 1
                window_errors.append({'window': i, 'error': str(e)})
                all_features.append({})

    t_elapsed = time.time() - t0
    throughput = n_test / t_elapsed
    print(f'  Extraction complete: {n_test} windows in {t_elapsed:.1f}s '
          f'({throughput:.2f} windows/s)')

    # Build feature matrix
    feat_df = pd.DataFrame(all_features)
    n_features = len(feat_df.columns)
    print(f'  Feature matrix: {feat_df.shape}')

    # Merge with metadata index
    index_cols = ['station', 'date', 'window_idx', 't_start', 't_end',
                  'frac_valid']
    available_cols = [col for col in index_cols if col in meta_df.columns]
    meta_index = meta_df[available_cols].copy()
    result = pd.concat([meta_index.reset_index(drop=True),
                        feat_df.reset_index(drop=True)], axis=1)

    # Save outputs
    result.to_csv(out_csv, index=False)
    print(f'  Saved: {out_csv}')

    with h5py.File(out_h5, 'w') as f:
        for col in feat_df.columns:
            f.create_dataset(col, data=feat_df[col].values.astype(np.float32))
        f.attrs['n_windows'] = n_test
        f.attrs['n_features'] = n_features
        f.attrs['runtime_sec'] = t_elapsed
        f.attrs['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    print(f'  Saved: {out_h5}')

    # ═══════════════════════════════════════════════
    # AUDITS
    # ═══════════════════════════════════════════════

    report = {
        'meta': {
            'n_windows_target': N_TEST,
            'n_windows_actual': n_test,
            'n_features': n_features,
            'win_len_sec': WIN_LEN,
            'fs_hz': FS,
            'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
        },
        'runtime': {
            'total_sec': round(t_elapsed, 1),
            'sec_per_window': round(throughput ** -1, 4) if throughput > 0 else None,
            'windows_per_sec': round(throughput, 2),
        },
        'audits': {},
        'numba_errors': numba_errors,
        'window_errors': window_errors,
    }

    print()
    print('  ════════════════════════════════════════')
    print('   AUDIT RESULTS')
    print('  ════════════════════════════════════════')

    # M1 — Shape
    m1_pass = len(result) == n_test
    report['audits']['M1_shape'] = {
        'pass': m1_pass,
        'expected_rows': n_test,
        'actual_rows': len(result),
        'n_features': n_features,
    }
    print(f'  M1 (rows={n_test}): {"PASS" if m1_pass else "FAIL"}')

    # M2 — Global NaN rate
    overall_nan_frac = float(feat_df.isna().mean().mean())
    m2_pass = overall_nan_frac < 0.01
    report['audits']['M2_nan_rate'] = {
        'pass': m2_pass,
        'global_nan_frac': overall_nan_frac,
        'threshold': 0.01,
    }
    print(f'  M2 (NaN<1%): {"PASS" if m2_pass else "FAIL"} '
          f'({overall_nan_frac:.4f})')

    # M3 — dyn_sampen health
    if 'dyn_sampen' in feat_df.columns:
        sampen = feat_df['dyn_sampen']
        sampen_non_null = int(sampen.notna().sum())
        sampen_non_null_pct = sampen_non_null / len(sampen) * 100
        sampen_std = float(sampen.std()) if sampen.notna().any() else 0.0
        m3_pass = (sampen_non_null_pct > 99) and (sampen_std > 0)
        report['audits']['M3_sampen_health'] = {
            'pass': m3_pass,
            'non_null_count': sampen_non_null,
            'non_null_pct': round(sampen_non_null_pct, 2),
            'std': sampen_std,
            'mean': float(sampen.mean()),
            'min': float(sampen.min()),
            'max': float(sampen.max()),
        }
        print(f'  M3 (sampen healthy): {"PASS" if m3_pass else "FAIL"} '
              f'(non-null={sampen_non_null_pct:.1f}%, '
              f'std={sampen_std:.4f})')
    else:
        m3_pass = False
        report['audits']['M3_sampen_health'] = {
            'pass': False,
            'error': 'dyn_sampen column missing',
        }
        print('  M3 (sampen healthy): FAIL (column missing)')

    # M4 — Constant features
    constant_features = []
    for col in feat_df.columns:
        if feat_df[col].std() == 0 and not feat_df[col].isna().all():
            constant_features.append(col)

    expected_const = [c for c in constant_features if c in EXPECTED_CONSTANTS]
    unexpected_const = [c for c in constant_features if c not in EXPECTED_CONSTANTS]

    m4_pass = len(unexpected_const) <= 2
    report['audits']['M4_constant_features'] = {
        'pass': m4_pass,
        'total_constant': len(constant_features),
        'expected': expected_const,
        'unexpected': unexpected_const,
        'unexpected_count': len(unexpected_const),
        'threshold_unexpected': 2,
    }
    print(f'  M4 (constants): {"PASS" if m4_pass else "FAIL"}')
    print(f'      Expected:   {expected_const}')
    print(f'      Unexpected: {unexpected_const}')

    # M5 — Runtime projection
    sec_per_win = t_elapsed / n_test
    total_windows = n_total
    projected_full_sec = sec_per_win * total_windows
    cores = 8
    projected_parallel_sec = projected_full_sec / cores

    m5_pass = True  # informational
    report['audits']['M5_throughput'] = {
        'pass': m5_pass,
        'sec_per_window': round(sec_per_win, 4),
        'windows_per_sec': round(1 / sec_per_win, 2) if sec_per_win > 0 else 0,
        'total_windows_available': n_total,
        'projected_full_single_core_sec': round(projected_full_sec, 0),
        'projected_full_single_core_hours': round(projected_full_sec / 3600, 1),
        'projected_full_8core_sec': round(projected_parallel_sec, 0),
        'projected_full_8core_hours': round(projected_parallel_sec / 3600, 1),
    }
    print(f'  M5 (throughput): {sec_per_win:.2f}s/win, '
          f'{1/sec_per_win:.1f} wins/s')
    print(f'      Projected full ({total_windows} wins):')
    print(f'        1 core: {projected_full_sec/3600:.1f}h')
    print(f'        8 core: {projected_parallel_sec/3600:.1f}h')

    # ═══════════════════════════════════════════════
    # ACCEPTANCE GATE
    # ═══════════════════════════════════════════════

    checks = {
        'M1_rows_1000': m1_pass,
        'M2_nan_lt_1pct': m2_pass,
        'M3_sampen_variance_gt_zero': m3_pass,
        'M4_unexpected_constants_le_2': m4_pass,
    }

    print()
    print('  ── ACCEPTANCE GATE ──')
    all_pass = True
    for name, passed in checks.items():
        status = 'PASS' if passed else 'FAIL'
        print(f'  {name:40}: {status}')
        if not passed:
            all_pass = False

    report['acceptance'] = {
        'decision': 'PASS' if all_pass else 'FAIL',
        'checks': {k: bool(v) for k, v in checks.items()},
    }

    print()
    if all_pass:
        print('  [DECISION] MINI VALIDATION PASSED')
        print('  Gate: GO → H1R-V2 Full Production Run')
    else:
        print('  [DECISION] MINI VALIDATION FAILED')
        print('  Gate: NO-GO — review audits before proceeding')

    # Save report
    with open(out_report, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'  Report: {out_report}')

    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
