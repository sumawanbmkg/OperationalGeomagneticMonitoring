#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 WINDOW LAYER VALIDATION — W1 through W9
=============================================
Critical data integrity protocol for ULF1 window dataset.

Stages:
  W1  Single Writer Verification
  W2  Fetch Completeness Audit
  W3  Window Count Audit
  W4  HDF5 Structural Audit
  W5  Dimension Audit
  W6  Signal Audit
  W7  Station Balance Audit
  W8  Chronological Audit
  W9  Reproducibility Checkpoint

Outputs:
  ULF1_VALIDATION_REPORT.md
  ulf1_validation_audit/ (all intermediate JSON/CSV files)
"""

import sys, os, json, hashlib, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

try:
    import h5py
except ImportError:
    print('[FATAL] h5py not installed')
    sys.exit(1)

# ── Paths ──
BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'
AUDIT_DIR = OUT / 'ulf1_validation_audit'
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

H5_PATH = OUT / 'ulf1_windows.h5'
META_PATH = OUT / 'ulf1_window_meta.csv'
RESIDUAL_PATH = OUT / 'ulf1_residual_light.csv'

WIN_LEN = 3600   # 1 hour at 1 Hz
STRIDE = 1800    # 50% overlap
AURORAL = {'TRT', 'KPY', 'SKB'}
ALL_STATIONS = ['ALR', 'GTO', 'KPY', 'SCN', 'SKB', 'SRG', 'TRT']

results = {}   # stage_name -> {PASS/FAIL, details}
errors = []    # critical errors list


def log(msg):
    print(f'  {msg}')


def save_json(name, data):
    p = AUDIT_DIR / f'{name}.json'
    with open(p, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    log(f'Saved: {p.name}')
    return p


# ================================================================
# W1 — SINGLE WRITER VERIFICATION
# ================================================================
def stage_w1():
    log('\n' + '='*70)
    log('W1: SINGLE WRITER VERIFICATION')
    log('='*70)

    try:
        import subprocess
        result = subprocess.run(
            ['powershell', '-Command',
             'Get-Process python -ErrorAction SilentlyContinue | '
             'Select-Object Id, ProcessName, StartTime, '
             "@{N='CmdLine';E={(Get-CimInstance Win32_Process -Filter \"ProcessId=$($_.Id)\").CommandLine}} | "
             "Where-Object { $_.CmdLine -match 'ulf1_window_loader' } | "
             "Format-Table -AutoSize"],
            capture_output=True, text=True, timeout=15
        )
        output = result.stdout.strip()
        log(f'Python processes with ulf1_window_loader:')
        log(output if output else '  (none)')

        # Count lines that look like PIDs
        pid_lines = [l for l in output.split('\n')
                     if l.strip() and l.strip().startswith((' ', '\t'))]
        # Heuristic: count non-header lines
        count = len([l for l in output.split('\n')
                     if l.strip() and not l.strip().startswith('Id') and not l.strip().startswith('---')])

    except Exception as e:
        log(f'  Process check failed: {e}')
        count = -1  # unknown
        output = str(e)

    status = 'PASS' if count <= 1 else 'FAIL'
    if count < 0:
        status = 'WARN'

    results['W1'] = {
        'stage': 'SINGLE_WRITER_VERIFICATION',
        'status': status,
        'writer_count': count,
        'raw_output': output,
        'message': 'Single writer confirmed' if count == 1 else
                   'No writers found (may have finished)' if count == 0 else
                   f'WARNING: {count} writers detected' if count > 0 else
                   'Could not determine writer count',
    }
    save_json('w1_writer_audit', results['W1'])
    log(f'  Result: {status}')
    return status


# ================================================================
# W2 — FETCH COMPLETENESS AUDIT
# ================================================================
def stage_w2():
    log('\n' + '='*70)
    log('W2: FETCH COMPLETENESS AUDIT')
    log('='*70)

    if not H5_PATH.exists():
        results['W2'] = {'stage': 'FETCH_COMPLETENESS', 'status': 'FAIL',
                         'message': 'HDF5 file not found'}
        log('  FAIL: HDF5 file not found')
        return 'FAIL'

    residual_df = pd.read_csv(RESIDUAL_PATH)
    residual_df['date'] = residual_df['date'].astype(str)
    expected_days = set(zip(residual_df['station'], residual_df['date']))

    # Read metadata to find which station-days are in HDF5
    meta_df = pd.read_csv(META_PATH)
    meta_df['date'] = meta_df['date'].astype(str)
    actual_days = set(zip(meta_df['station'], meta_df['date']))

    missing = expected_days - actual_days
    extra = actual_days - expected_days

    pct = len(actual_days) / len(expected_days) * 100 if expected_days else 0
    status = 'PASS' if pct >= 95 else 'FAIL'

    audit_df = pd.DataFrame([
        {'metric': 'expected_station_days', 'value': len(expected_days)},
        {'metric': 'actual_station_days', 'value': len(actual_days)},
        {'metric': 'coverage_pct', 'value': round(pct, 2)},
        {'metric': 'missing_count', 'value': len(missing)},
        {'metric': 'extra_count', 'value': len(extra)},
    ])
    audit_df.to_csv(AUDIT_DIR / 'ulf1_fetch_audit.csv', index=False)

    results['W2'] = {
        'stage': 'FETCH_COMPLETENESS',
        'status': status,
        'expected': len(expected_days),
        'actual': len(actual_days),
        'coverage_pct': round(pct, 2),
        'missing_sample': [f'{s} {d}' for s, d in list(missing)[:10]],
        'extra_sample': [f'{s} {d}' for s, d in list(extra)[:10]],
    }
    save_json('w2_fetch_audit', results['W2'])

    log(f'  Expected station-days: {len(expected_days)}')
    log(f'  Actual station-days:   {len(actual_days)}')
    log(f'  Coverage: {pct:.1f}%')
    log(f'  Missing: {len(missing)}  Extra: {len(extra)}')
    log(f'  Result: {status}')
    return status


# ================================================================
# W3 — WINDOW COUNT AUDIT
# ================================================================
def stage_w3():
    log('\n' + '='*70)
    log('W3: WINDOW COUNT AUDIT')
    log('='*70)

    meta_df = pd.read_csv(META_PATH)

    # Expected windows per station-day: 86400 / STRIDE - 1 = 47
    # (86400 - 3600) / 1800 + 1 = 47
    expected_per_day = (86400 - WIN_LEN) // STRIDE + 1  # = 47

    station_day_counts = meta_df.groupby(['station', 'date']).size().reset_index(name='n_windows')
    station_day_counts['expected'] = expected_per_day
    station_day_counts['ratio'] = station_day_counts['n_windows'] / expected_per_day

    total_expected = len(station_day_counts) * expected_per_day
    total_actual = meta_df.shape[0]
    total_pct = total_actual / total_expected * 100 if total_expected else 0

    # Find outliers
    outliers = station_day_counts[station_day_counts['ratio'] < 0.95]

    status = 'PASS' if total_pct >= 99 else 'FAIL'

    station_day_counts.to_csv(AUDIT_DIR / 'ulf1_window_count_audit.csv', index=False)

    results['W3'] = {
        'stage': 'WINDOW_COUNT_AUDIT',
        'status': status,
        'expected_per_day': expected_per_day,
        'total_expected': int(total_expected),
        'total_actual': int(total_actual),
        'coverage_pct': round(total_pct, 2),
        'outlier_count': int(len(outliers)),
        'outliers': outliers[['station', 'date', 'n_windows', 'ratio']].to_dict('records')[:20],
    }
    save_json('w3_window_count_audit', results['W3'])

    log(f'  Expected per day: {expected_per_day}')
    log(f'  Total expected:   {total_expected}')
    log(f'  Total actual:     {total_actual}')
    log(f'  Coverage: {total_pct:.1f}%')
    log(f'  Outliers (<95%):  {len(outliers)}')
    log(f'  Result: {status}')
    return status


# ================================================================
# W4 — HDF5 STRUCTURAL AUDIT
# ================================================================
def stage_w4():
    log('\n' + '='*70)
    log('W4: HDF5 STRUCTURAL AUDIT')
    log('='*70)

    issues = []

    # Check file size
    file_size = H5_PATH.stat().st_size
    log(f'  File size: {file_size:,} bytes ({file_size/1e6:.1f} MB)')
    if file_size < 1000:
        issues.append('File too small to be valid HDF5')

    # Check magic bytes
    with open(H5_PATH, 'rb') as f:
        magic = f.read(8)
    magic_hex = magic.hex(' ')
    expected_magic = '89 48 44 46 20 0d 0a 1a 0a'
    magic_ok = magic[:4] == b'\x89HDF'
    log(f'  Magic bytes: {magic_hex}')
    log(f'  Expected:    {expected_magic}')
    if not magic_ok:
        issues.append(f'Invalid magic bytes: {magic_hex}')

    # Try opening with h5py
    try:
        with h5py.File(H5_PATH, 'r') as f:
            keys = list(f.keys())
            n_windows = f.attrs.get('n_windows', -1)
            win_len = f.attrs.get('win_len', -1)
            stride_attr = f.attrs.get('stride', -1)
            created = f.attrs.get('created', 'unknown')

            log(f'  Keys: {keys}')
            log(f'  n_windows attr: {n_windows}')
            log(f'  win_len attr: {win_len}')
            log(f'  stride attr: {stride_attr}')
            log(f'  created: {created}')

            # Check each dataset
            for k in keys:
                ds = f[k]
                log(f'  Dataset {k}: shape={ds.shape}, dtype={ds.dtype}')

    except Exception as e:
        issues.append(f'h5py open failed: {e}')
        keys = []
        n_windows = -1

    status = 'PASS' if not issues else 'FAIL'

    results['W4'] = {
        'stage': 'HDF5_STRUCTURAL_AUDIT',
        'status': status,
        'file_size': file_size,
        'magic_hex': magic_hex,
        'magic_valid': magic_ok,
        'h5py_openable': len(issues) == 0 or 'h5py open failed' not in str(issues),
        'datasets': keys,
        'n_windows_attr': int(n_windows),
        'issues': issues,
    }
    save_json('w4_hdf5_audit', results['W4'])

    log(f'  Issues: {len(issues)}')
    for i in issues:
        log(f'    - {i}')
    log(f'  Result: {status}')
    return status


# ================================================================
# W5 — DIMENSION AUDIT
# ================================================================
def stage_w5():
    log('\n' + '='*70)
    log('W5: DIMENSION AUDIT (100 random windows)')
    log('='*70)

    try:
        with h5py.File(H5_PATH, 'r') as f:
            n_total = f.attrs['n_windows']
            ds_H = f['H_det']
            ds_D = f['D_det']
            ds_Z = f['Z_det']

            n_sample = min(100, n_total)
            rng = np.random.default_rng(42)
            indices = sorted(rng.choice(n_total, size=n_sample, replace=False))

            H = ds_H[indices]
            D = ds_D[indices]
            Z = ds_Z[indices]

        issues = []
        all_data = {'H_det': H, 'D_det': D, 'Z_det': Z}

        for name, data in all_data.items():
            # Check shape
            if data.shape != (n_sample, WIN_LEN):
                issues.append(f'{name}: unexpected shape {data.shape}')

            # Check dtype
            if data.dtype != np.float32:
                issues.append(f'{name}: unexpected dtype {data.dtype}')

            # Check NaN
            n_nan = np.isnan(data).sum()
            if n_nan > 0:
                issues.append(f'{name}: {n_nan} NaN values')

            # Check Inf
            n_inf = np.isinf(data).sum()
            if n_inf > 0:
                issues.append(f'{name}: {n_inf} Inf values')

            log(f'  {name}: shape={data.shape}, dtype={data.dtype}, '
                f'NaN={n_nan}, Inf={n_inf}')

        status = 'PASS' if not issues else 'FAIL'

        results['W5'] = {
            'stage': 'DIMENSION_AUDIT',
            'status': status,
            'n_sampled': n_sample,
            'n_total': int(n_total),
            'issues': issues,
        }
        save_json('w5_dimension_audit', results['W5'])

    except Exception as e:
        status = 'FAIL'
        results['W5'] = {'stage': 'DIMENSION_AUDIT', 'status': 'FAIL',
                         'error': str(e)}
        save_json('w5_dimension_audit', results['W5'])

    log(f'  Result: {status}')
    return status


# ================================================================
# W6 — SIGNAL AUDIT
# ================================================================
def stage_w6():
    log('\n' + '='*70)
    log('W6: SIGNAL AUDIT (100 random windows)')
    log('='*70)

    try:
        with h5py.File(H5_PATH, 'r') as f:
            n_total = f.attrs['n_windows']
            ds_H = f['H_det']
            ds_D = f['D_det']
            ds_Z = f['Z_det']

            n_sample = min(100, n_total)
            rng = np.random.default_rng(42)
            indices = sorted(rng.choice(n_total, size=n_sample, replace=False))

            H = ds_H[indices]
            D = ds_D[indices]
            Z = ds_Z[indices]

        issues = []
        audit_rows = []

        for name, data in [('H_det', H), ('D_det', D), ('Z_det', Z)]:
            means = np.nanmean(data, axis=1)
            stds = np.nanstd(data, axis=1)
            mins = np.nanmin(data, axis=1)
            maxs = np.nanmax(data, axis=1)
            rms = np.sqrt(np.nanmean(data**2, axis=1))

            # Check for all-zero windows
            n_zero = np.sum(stds == 0)
            # Check for constant windows
            n_constant = np.sum((maxs - mins) == 0)

            if n_zero > 0:
                issues.append(f'{name}: {n_zero} all-zero windows (std=0)')
            if n_constant > 0:
                issues.append(f'{name}: {n_constant} constant windows')

            stats = {
                'component': name,
                'mean_of_means': float(np.nanmean(means)),
                'std_of_means': float(np.nanstd(means)),
                'mean_of_stds': float(np.nanstd(data, axis=1).mean()),
                'min_of_mins': float(np.nanmin(mins)),
                'max_of_maxs': float(np.nanmax(maxs)),
                'mean_rms': float(np.nanmean(rms)),
                'n_zero_std': int(n_zero),
                'n_constant': int(n_constant),
            }
            audit_rows.append(stats)
            log(f'  {name}: mean={stats["mean_of_means"]:.4f}, '
                f'std={stats["mean_of_stds"]:.4f}, '
                f'RMS={stats["mean_rms"]:.4f}, '
                f'zero_std={n_zero}')

        audit_df = pd.DataFrame(audit_rows)
        audit_df.to_csv(AUDIT_DIR / 'ulf1_signal_audit.csv', index=False)

        status = 'PASS' if not issues else 'FAIL'

        results['W6'] = {
            'stage': 'SIGNAL_AUDIT',
            'status': status,
            'n_sampled': n_sample,
            'issues': issues,
            'stats': audit_rows,
        }
        save_json('w6_signal_audit', results['W6'])

    except Exception as e:
        status = 'FAIL'
        results['W6'] = {'stage': 'SIGNAL_AUDIT', 'status': 'FAIL',
                         'error': str(e)}
        save_json('w6_signal_audit', results['W6'])

    log(f'  Result: {status}')
    return status


# ================================================================
# W7 — STATION BALANCE AUDIT
# ================================================================
def stage_w7():
    log('\n' + '='*70)
    log('W7: STATION BALANCE AUDIT')
    log('='*70)

    meta_df = pd.read_csv(META_PATH)
    station_counts = meta_df.groupby('station').size().reset_index(name='n_windows')
    station_counts = station_counts.sort_values('n_windows', ascending=False)

    total = station_counts['n_windows'].sum()
    station_counts['pct'] = (station_counts['n_windows'] / total * 100).round(1)

    max_count = station_counts['n_windows'].max()
    min_count = station_counts['n_windows'].min()
    ratio = max_count / min_count if min_count > 0 else float('inf')

    # Check for missing stations
    found_stations = set(station_counts['station'].values)
    missing = set(ALL_STATIONS) - found_stations

    station_counts.to_csv(AUDIT_DIR / 'ulf1_station_balance.csv', index=False)

    status = 'PASS' if ratio < 3.0 and not missing else 'FAIL'

    log(f'  Station windows:')
    for _, row in station_counts.iterrows():
        tag = ' [AUR]' if row['station'] in AURORAL else ''
        log(f'    {row["station"]}: {row["n_windows"]} ({row["pct"]}%){tag}')
    log(f'  Max/Min ratio: {ratio:.2f}')
    log(f'  Missing stations: {missing if missing else "none"}')

    results['W7'] = {
        'stage': 'STATION_BALANCE',
        'status': status,
        'per_station': station_counts.to_dict('records'),
        'max_min_ratio': round(ratio, 2),
        'missing': list(missing),
    }
    save_json('w7_station_balance', results['W7'])
    log(f'  Result: {status}')
    return status


# ================================================================
# W8 — CHRONOLOGICAL AUDIT
# ================================================================
def stage_w8():
    log('\n' + '='*70)
    log('W8: CHRONOLOGICAL AUDIT')
    log('='*70)

    meta_df = pd.read_csv(META_PATH)

    issues = []

    # Check required metadata columns
    required_cols = ['station', 'date', 'window_idx', 't_start', 't_end']
    missing_cols = [c for c in required_cols if c not in meta_df.columns]
    if missing_cols:
        issues.append(f'Missing metadata columns: {missing_cols}')

    # Check date format
    if 'date' in meta_df.columns:
        try:
            dates = pd.to_datetime(meta_df['date'].astype(str), format='%Y%m%d')
            # Check for cross-date boundary (should not happen with 1-hour windows within a day)
            # t_end should never exceed 86400 (24 hours in seconds)
            if 't_end' in meta_df.columns:
                over_day = meta_df[meta_df['t_end'] > 86400]
                if len(over_day) > 0:
                    issues.append(f'{len(over_day)} windows with t_end > 86400')
                else:
                    log('  All windows within day boundary (t_end <= 86400)')
        except Exception as e:
            issues.append(f'Date parsing failed: {e}')

    # Check window_idx continuity per station-day
    if all(c in meta_df.columns for c in ['station', 'date', 'window_idx']):
        groups = meta_df.groupby(['station', 'date'])
        gaps_found = 0
        for (station, date), gdf in groups:
            idxs = sorted(gdf['window_idx'].values)
            expected = list(range(len(idxs)))
            if idxs != expected:
                gaps_found += 1
        if gaps_found > 0:
            issues.append(f'{gaps_found} station-days with non-contiguous window indices')
        else:
            log(f'  Window indices contiguous in all {len(groups)} station-days')

    # Save audit
    status = 'PASS' if not issues else 'FAIL'

    results['W8'] = {
        'stage': 'CHRONOLOGICAL_AUDIT',
        'status': status,
        'issues': issues,
        'n_station_days': meta_df.groupby(['station', 'date']).ngroups,
    }
    save_json('w8_temporal_audit', results['W8'])
    log(f'  Result: {status}')
    return status


# ================================================================
# W9 — REPRODUCIBILITY CHECKPOINT
# ================================================================
def stage_w9():
    log('\n' + '='*70)
    log('W9: REPRODUCIBILITY CHECKPOINT')
    log('='*70)

    import subprocess

    def file_hashes(path):
        md5 = hashlib.md5()
        sha256 = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                md5.update(chunk)
                sha256.update(chunk)
        return md5.hexdigest(), sha256.hexdigest()

    h5_md5, h5_sha = file_hashes(H5_PATH)
    meta_md5, meta_sha = file_hashes(META_PATH)

    log(f'  HDF5 MD5:    {h5_md5}')
    log(f'  HDF5 SHA256: {h5_sha}')
    log(f'  Meta MD5:    {meta_md5}')
    log(f'  Meta SHA256: {meta_sha}')

    # Get Python/h5py/numpy versions
    import h5py as _h5, numpy as _np
    py_ver = sys.version
    h5_ver = _h5.__version__
    np_ver = _np.__version__

    log(f'  Python: {py_ver}')
    log(f'  h5py:   {h5_ver}')
    log(f'  numpy:  {np_ver}')

    # Window count from meta
    meta_df = pd.read_csv(META_PATH)
    n_windows = len(meta_df)
    n_station_days = meta_df.groupby(['station', 'date']).ngroups

    checkpoint = {
        'creation_time': datetime.now().isoformat(),
        'python_version': py_ver,
        'h5py_version': h5_ver,
        'numpy_version': np_ver,
        'n_station_days': int(n_station_days),
        'n_windows': int(n_windows),
        'ulf1_windows_h5': {
            'md5': h5_md5,
            'sha256': h5_sha,
            'size_bytes': H5_PATH.stat().st_size,
        },
        'ulf1_window_meta_csv': {
            'md5': meta_md5,
            'sha256': meta_sha,
            'size_bytes': META_PATH.stat().st_size,
        },
    }

    save_json('ULF1_CHECKPOINT_MANIFEST', checkpoint)
    results['W9'] = {
        'stage': 'REPRODUCIBILITY_CHECKPOINT',
        'status': 'PASS',
        'checkpoint': checkpoint,
    }
    log(f'  Result: PASS')
    return 'PASS'


# ================================================================
# REPORT GENERATOR
# ================================================================
def generate_report():
    log('\n' + '='*70)
    log('GENERATING ULF1_VALIDATION_REPORT.md')
    log('='*70)

    all_pass = all(r.get('status') == 'PASS' for r in results.values())
    verdict = 'ULF1_READY_FOR_FEATURE_EXTRACTION' if all_pass else 'ULF1_REBUILD_REQUIRED'

    lines = [
        '# ULF1 WINDOW LAYER VALIDATION REPORT',
        '',
        f'**Generated**: {datetime.now().isoformat()}',
        f'**Verdict**: `{verdict}`',
        '',
        '## Summary',
        '',
        '| Stage | Name | Status |',
        '|-------|------|--------|',
    ]

    for stage_key in ['W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'W8', 'W9']:
        r = results.get(stage_key, {'status': 'NOT_RUN', 'stage': 'UNKNOWN'})
        status_icon = '✅' if r['status'] == 'PASS' else '❌' if r['status'] == 'FAIL' else '⚠️'
        lines.append(f'| {stage_key} | {r["stage"]} | {status_icon} {r["status"]} |')

    lines.extend([
        '',
        '## Stage Details',
        '',
    ])

    for stage_key in ['W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'W8', 'W9']:
        r = results.get(stage_key, {})
        lines.append(f'### {stage_key}: {r.get("stage", "UNKNOWN")}')
        lines.append(f'**Status**: {r.get("status", "NOT_RUN")}')
        if r.get('issues'):
            lines.append('**Issues**:')
            for i in r['issues']:
                lines.append(f'- {i}')
        lines.append('')

    lines.extend([
        '---',
        '',
        '## Verdict',
        '',
        f'```',
        verdict,
        f'```',
        '',
    ])

    if all_pass:
        lines.append('> All W1–W9 audits passed. Safe to proceed to ULF2 Feature Extraction.')
    else:
        lines.append('> One or more audits FAILED. Do NOT proceed. Rebuild required.')

    report_path = OUT / 'ULF1_VALIDATION_REPORT.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    log(f'Report saved: {report_path}')
    return report_path


# ================================================================
# MAIN
# ================================================================
def main():
    print('=' * 70)
    print('  ULF1 WINDOW LAYER VALIDATION — W1 through W9')
    print('=' * 70)

    # Pre-check: does HDF5 exist?
    if not H5_PATH.exists():
        print(f'\n  [BLOCKED] HDF5 not found: {H5_PATH}')
        print('  Window loader still running or failed.')
        print('  Cannot run validation.')
        sys.exit(1)

    # Pre-check: does meta CSV exist?
    if not META_PATH.exists():
        print(f'\n  [BLOCKED] Meta CSV not found: {META_PATH}')
        print('  Window loader may have crashed during meta write.')
        sys.exit(1)

    t0 = time.time()

    # Run all stages
    stage_w1()
    stage_w2()
    stage_w3()
    stage_w4()
    stage_w5()
    stage_w6()
    stage_w7()
    stage_w8()
    stage_w9()

    # Generate report
    generate_report()

    elapsed = time.time() - t0
    all_pass = all(r.get('status') == 'PASS' for r in results.values())
    verdict = 'ULF1_READY_FOR_FEATURE_EXTRACTION' if all_pass else 'ULF1_REBUILD_REQUIRED'

    print('\n' + '=' * 70)
    print(f'  VALIDATION COMPLETE — {elapsed:.1f}s')
    print(f'  VERDICT: {verdict}')
    print('=' * 70)


if __name__ == '__main__':
    main()
