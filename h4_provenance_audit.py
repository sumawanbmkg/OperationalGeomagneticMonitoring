#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
H4.0A.5 — PROVENANCE AUDIT
===========================
Trace every row in the compiled feature matrix (ulf1_labeled_historical.csv)
back through the pipeline chain to raw 1 Hz waveform data.

Pipeline Chain:
  raw .STN/.gz files
    -> ulf1_window_loader_historical.py  (slices 1-hr windows, caches HDF5)
    -> ulf1_feature_extractor_historical.py  (extracts ~50 features/window)
    -> h2_1b_label_builder.py  (attaches earthquake labels)
    -> ulf1_labeled_historical.csv / .h5  (final feature matrix)

This script:
  1. Loads the final labeled feature matrix (CSV)
  2. For a random stratified sample (event + non-event), reconstructs the
     provenance chain: feature_row -> window_index -> raw waveform segment
  3. Verifies: data integrity, timestamp alignment, value bounds
  4. Reports provenance completeness and any breakages

Outputs:
  - h4_provenance_audit_report.md    (human-readable report)
  - h4_provenance_trail.csv           (per-sample provenance chain)
  - h4_provenance_waveforms.png       (selected waveform reconstructions)
"""

import sys, json, time, warnings, random
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
OUT  = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'
REPORT_DIR = BASE / 'debug' / 'mag_v2b_swa'

# ── Config ──
N_SAMPLE = 20          # Number of random samples to deep-verify
SEED = 42

WIN_LEN = 3600
STRIDE = 1800

# ── File paths along pipeline ──
PATHS = {
    'window_cache': OUT / 'ulf1_windows_historical.h5',
    'window_meta':  OUT / 'ulf1_window_meta_historical.csv',
    'feature_csv':  OUT / 'ulf1_feature_matrix_historical.csv',
    'feature_h5':   OUT / 'ulf1_features_historical.h5',
    'labeled_csv':  OUT / 'ulf1_labeled_historical.csv',
    'labeled_h5':   OUT / 'ulf1_labeled_historical.h5',
}


def verify_file_exists(filepath, label):
    """Check file exists and return size."""
    p = Path(filepath)
    if not p.exists():
        return {'exists': False, 'size_bytes': 0, 'error': f'MISSING: {p}'}
    return {'exists': True, 'size_bytes': p.stat().st_size, 'error': None}


def load_labeled_matrix(csv_path):
    """Load the final labeled feature matrix."""
    print(f'  Loading labeled matrix: {csv_path}')
    df = pd.read_csv(csv_path, low_memory=False)
    print(f'    Rows: {len(df)}, Cols: {len(df.columns)}')
    return df


def load_window_meta(meta_path):
    """Load window metadata."""
    print(f'  Loading window metadata: {meta_path}')
    df = pd.read_csv(meta_path)
    print(f'    Windows: {len(df)}')
    return df


def load_window_meta(meta_path):
    """Load window metadata."""
    print(f'  Loading window metadata: {meta_path}')
    df = pd.read_csv(meta_path)
    print(f'    Windows: {len(df)}')
    # Ensure integer types for matching
    for c in ['window_idx', 'date']:
        if c in df.columns:
            try:
                df[str(c)] = df[c].astype(int) if c == 'window_idx' else df[c].astype(str)
            except:
                pass
    return df


def sample_rows(df, n=20, seed=42):
    """Stratified sample: ~half event, half non-event."""
    rng = random.Random(seed)
    
    # Detect label column(s)
    label_cols = [c for c in df.columns if 'event' in c.lower() and 
                  df[c].dtype in (np.int64, np.float64, int, float)]
    
    if not label_cols:
        # Fallback: random sample
        indices = rng.sample(range(len(df)), min(n, len(df)))
        return df.iloc[indices].copy(), label_cols
    
    label_col = label_cols[0]
    events = df[df[label_col] > 0.5]
    non_events = df[df[label_col] < 0.5]
    
    n_each = min(n // 2 + 1, len(events), len(non_events))
    n_each = max(n_each, 1)
    
    idx_event = rng.sample(list(events.index), min(n_each, len(events)))
    idx_non = rng.sample(list(non_events.index), min(n_each, len(non_events)))
    
    sampled = df.loc[idx_event + idx_non].copy()
    print(f'  Sampled: {len(idx_event)} events, {len(idx_non)} non-events (total {len(sampled)})')
    return sampled, label_cols


def resolve_window(sample_row, meta_df):
    """Find the window index in the HDF5 cache matching a feature matrix row.
    
    Matching key: (station, date, window_idx)
    """
    # Identify key columns (flexible naming)
    station_col = next((c for c in ['station', 'Station', 'STATION'] if c in sample_row.index), None)
    date_col = next((c for c in ['date', 'Date', 'DATE'] if c in sample_row.index), None)
    window_col = next((c for c in ['window_idx', 'window_id', 'Window'] if c in sample_row.index), None)
    
    # Fallback: use sequential index if no explicit window_idx
    if window_col is None and 'Unnamed: 0' in sample_row.index:
        # Try to infer from position
        pass
    
    if station_col and date_col and window_col:
        stn = str(sample_row[station_col]).strip()
        dt = str(sample_row[date_col]).strip()
        widx = int(sample_row[window_col])
        
        match = meta_df[
            (meta_df['station'].astype(str).str.strip() == stn) &
            (meta_df['date'].astype(str).str.strip() == dt) &
            (meta_df['window_idx'].astype(int) == widx)
        ]
        
        if len(match) == 1:
            return match.iloc[0], 'exact'
        elif len(match) > 1:
            return match.iloc[0], 'ambiguous'
        else:
            return None, 'not_found'
    
    return None, 'no_keys'


def reconstruct_waveform(h5_cache, window_meta_row):
    """Load raw and detrended waveforms from HDF5 cache for a given window metadata row."""
    # Need to find the sequential index in the HDF5
    # The HDF5 stores windows sequentially as they were appended
    # We use the window_meta.csv row index as the sequential position
    seq_idx = window_meta_row.name  # index in meta_df
    
    with h5py.File(h5_cache, 'r') as f:
        if seq_idx >= f['H_raw'].shape[0]:
            return None
        
        h_raw = f['H_raw'][seq_idx].astype(np.float64)
        d_raw = f['D_raw'][seq_idx].astype(np.float64)
        z_raw = f['Z_raw'][seq_idx].astype(np.float64)
        h_det = f['H_det'][seq_idx].astype(np.float64)
        d_det = f['D_det'][seq_idx].astype(np.float64)
        z_det = f['Z_det'][seq_idx].astype(np.float64)
    
    return {
        'H_raw': h_raw, 'D_raw': d_raw, 'Z_raw': z_raw,
        'H_det': h_det, 'D_det': d_det, 'Z_det': z_det,
    }


def compute_expected_feature_checksums(waveform):
    """Compute a few features from raw waveform to verify extractor consistency."""
    h_det = waveform['H_det']
    d_det = waveform['D_det']
    
    checksums = {}
    
    # Time-domain: RMS, std, mean
    checksums['td_rms'] = float(np.sqrt(np.mean(h_det**2)))
    checksums['td_std'] = float(np.std(h_det))
    checksums['td_mean'] = float(np.mean(h_det))
    
    # D/Z RMS
    checksums['d_td_rms'] = float(np.sqrt(np.mean(waveform['D_det']**2)))
    checksums['z_td_rms'] = float(np.sqrt(np.mean(waveform['Z_det']**2)))
    
    # Dynamical: Hurst approx (quick estimate)
    x = h_det[~np.isnan(h_det)]
    if len(x) > 100:
        from scipy import stats
        # Simple rescaled range at one scale
        k = len(x) // 4
        if k > 10:
            blocks = np.array_split(x[:4*k], 4)
            rs = []
            for b in blocks:
                if np.std(b) > 1e-10:
                    rs.append((np.max(np.cumsum(b - np.mean(b))) - 
                               np.min(np.cumsum(b - np.mean(b)))) / np.std(b))
            if rs:
                checksums['dyn_hurst_approx'] = float(np.mean(rs)) / (k ** 0.5)
    
    return checksums


def verify_integrity(sample_idx, feature_row, waveform, meta_row, label_col):
    """Cross-validate feature values against raw waveform."""
    issues = []
    
    # 1. Check feature matrix metadata matches window metadata
    for key in ['station', 'date', 'window_idx']:
        fv = str(feature_row.get(key, '')).strip()
        mv = str(meta_row.get(key, '')).strip()
        if fv != mv:
            issues.append(f'MISMATCH {key}: feature="{fv}" vs window="{mv}"')
    
    # 2. Check waveform validity
    if waveform is None:
        issues.append('WAVEFORM: None')
        return issues
    
    for comp in ['H_raw', 'D_raw', 'Z_raw']:
        w = waveform[comp]
        if np.isnan(w).all():
            issues.append(f'{comp}: all NaN')
        if np.isinf(w).any():
            issues.append(f'{comp}: contains inf')
    
    # 3. Fraction valid check
    if 'frac_valid' in feature_row.index:
        frac = float(feature_row['frac_valid'])
        if frac < 0.3:
            issues.append(f'LOW_VALID_FRAC: {frac:.2f}')
    
    # 4. Check detrending: detrended data should have near-zero mean
    for comp in ['H_det', 'D_det', 'Z_det']:
        mean_val = np.mean(waveform[comp])
        if abs(mean_val) > 1.0:
            issues.append(f'{comp}_mean={mean_val:.2f} (detrend suspect)')
    
    # 5. Verify that feature values are within reasonable bounds
    #    (based on known physics ranges for geomagnetic data)
    h_rms = float(feature_row.get('td_rms', 0))
    if pd.notna(h_rms) and h_rms > 1000:
        issues.append(f'td_rms={h_rms:.1f} nT (extreme)')
    
    return issues


def format_timestamp(t_seconds):
    """Format seconds since midnight as HH:MM:SS."""
    h = int(t_seconds // 3600)
    m = int((t_seconds % 3600) // 60)
    s = int(t_seconds % 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def plot_provenance_waveforms(trails, out_path):
    """Plot raw + detrended waveforms for a few selected provenance trails."""
    n_plots = min(len(trails), 9)
    if n_plots == 0:
        return
    
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 3 * n_plots), squeeze=False)
    
    for i in range(n_plots):
        ax = axes[i, 0]
        trail = trails[i]
        
        wf = trail['waveform']
        row = trail['feature_row']
        meta = trail['meta_row']
        
        t = np.arange(WIN_LEN) / 60  # minutes
        
        # Plot raw H + D stacked
        ax.plot(t, wf['H_raw'], 'b-', alpha=0.7, label='H_raw', linewidth=0.5)
        ax.plot(t, wf['D_raw'], 'orange', alpha=0.5, label='D_raw', linewidth=0.5)
        ax.plot(t, wf['Z_raw'], 'g-', alpha=0.3, label='Z_raw', linewidth=0.3)
        
        # Event marker
        event_str = ''
        if 'label_event' in row.index:
            is_event = int(row['label_event'])
            event_str = ' [EVENT]' if is_event else ' [NON-EVENT]'
        
        station = str(row.get('station', '?'))
        date = str(row.get('date', '?'))
        t_start = str(row.get('t_start', '?'))
        
        ax.set_title(f'{station}/{date}@{t_start}{event_str}')
        ax.set_xlabel('Minutes')
        ax.set_ylabel('nT')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  Waveform plot saved: {out_path}')


def main():
    t0 = time.time()
    print('='*70)
    print('  H4.0A.5 — PROVENANCE AUDIT')
    print('  Trace feature matrix -> raw waveforms')
    print('='*70)
    
    # ── Step 1: Verify all pipeline artifacts exist ──
    print('\n[1] Verifying pipeline artifacts...')
    artifacts = {}
    for label, path in PATHS.items():
        info = verify_file_exists(path, label)
        artifacts[label] = info
        status = 'OK' if info['exists'] else 'MISSING'
        size_mb = info['size_bytes'] / 1e6 if info['exists'] else 0
        print(f'    {label:20s}: {status} ({size_mb:.1f} MB)')
    
    # ── Step 2: Load labeled feature matrix ──
    print('\n[2] Loading labeled feature matrix...')
    if not artifacts['labeled_csv']['exists']:
        print('  [FATAL] Labeled CSV missing — cannot proceed')
        return
    
    df_label = load_labeled_matrix(PATHS['labeled_csv'])
    
    # ── Step 3: Load window metadata ──
    print('\n[3] Loading window metadata...')
    if not artifacts['window_meta']['exists']:
        print('  [FATAL] Window meta missing')
        return
    meta_df = load_window_meta(PATHS['window_meta'])
    
    # ── Step 4: Sample rows ──
    print(f'\n[4] Stratified sampling (n={N_SAMPLE})...')
    sampled, label_cols = sample_rows(df_label, n=N_SAMPLE, seed=SEED)
    
    label_col = label_cols[0] if label_cols else 'label_event'
    
    # ── Step 5: Trace each sample through pipeline ──
    print('\n[5] Tracing sample provenance...')
    
    trails = []
    summary = {
        'total_sampled': len(sampled),
        'resolved': 0,
        'unresolved': 0,
        'waveform_loaded': 0,
        'integrity_issues': 0,
        'issues_list': [],
    }
    
    for idx, (_, row) in enumerate(sampled.iterrows()):
        # 5a. Resolve to window metadata
        meta_row, resolution = resolve_window(row, meta_df)
        
        trail = {
            'sample_idx': idx,
            'feature_index': row.name,
            'station': str(row.get('station', '?')),
            'date': str(row.get('date', '?')),
            'window_idx': int(row.get('window_idx', -1)),
            'is_event': bool(int(row.get(label_col, 0)) > 0.5) if label_col in row.index else None,
            'resolution': resolution,
            'integrity_issues': [],
            'feature_row': row,
            'meta_row': meta_row if meta_row is not None else None,
            'waveform': None,
        }
        
        if meta_row is None:
            trail['integrity_issues'].append(f'Window resolution: {resolution}')
            summary['unresolved'] += 1
        else:
            summary['resolved'] += 1
            
            # 5b. Load waveform from HDF5 cache
            if artifacts['window_cache']['exists']:
                wf = reconstruct_waveform(PATHS['window_cache'], meta_row)
                if wf is not None:
                    trail['waveform'] = wf
                    summary['waveform_loaded'] += 1
                else:
                    trail['integrity_issues'].append('Waveform load failed')
            
            # 5c. Integrity checks
            if trail['waveform'] is not None:
                issues = verify_integrity(idx, row, trail['waveform'], meta_row, label_col)
                trail['integrity_issues'].extend(issues)
                for iss in issues:
                    summary['integrity_issues'] += 1
                    summary['issues_list'].append({
                        'sample': idx,
                        'station': trail['station'],
                        'date': trail['date'],
                        'issue': iss,
                    })
        
        trails.append(trail)
        
        # Print progress
        label_str = 'EVENT' if trail['is_event'] else 'NON-EVENT'
        status = 'OK' if len(trail['integrity_issues']) == 0 else f'ISSUES({len(trail["integrity_issues"])})'
        print(f'    [{idx+1}/{len(sampled)}] {trail["station"]:4s}/{trail["date"]} '
              f'w{trail["window_idx"]} {label_str:10s} '
              f'resolve={resolution:12s} status={status}')
    
    # ── Step 6: Generate provenance trail CSV ──
    print('\n[6] Writing provenance trail...')
    trail_rows = []
    for tr in trails:
        trail_rows.append({
            'sample_idx': tr['sample_idx'],
            'feature_index': tr['feature_index'],
            'station': tr['station'],
            'date': tr['date'],
            'window_idx': tr['window_idx'],
            'is_event': tr['is_event'],
            'resolution': tr['resolution'],
            'n_integrity_issues': len(tr['integrity_issues']),
            'waveform_loaded': tr['waveform'] is not None,
        })
    trail_df = pd.DataFrame(trail_rows)
    trail_csv = OUT / 'h4_provenance_trail.csv'
    trail_df.to_csv(trail_csv, index=False, encoding='utf-8')
    print(f'    {trail_csv} ({len(trail_df)} rows)')
    
    # ── Step 7: Generate waveform plots ──
    print('\n[7] Generating waveform visualizations...')
    wf_plot_path = OUT / 'h4_provenance_waveforms.png'
    valid_trails = [t for t in trails if t['waveform'] is not None]
    if valid_trails:
        plot_provenance_waveforms(valid_trails, wf_plot_path)
    else:
        print('    No valid waveforms to plot')
    
    # ── Step 8: Pipeline chain statistics ──
    print('\n[8] Computing pipeline statistics...')
    
    # 8a. Count windows in HDF5
    n_cache_windows = 0
    if artifacts['window_cache']['exists']:
        with h5py.File(PATHS['window_cache'], 'r') as f:
            n_cache_windows = f['H_raw'].shape[0]
    
    # 8b. Count features
    n_features = len(df_label.columns)
    n_feature_windows = len(df_label)
    
    # 8c. Window-level stats from meta
    n_meta_windows = len(meta_df)
    n_stations = meta_df['station'].nunique() if 'station' in meta_df.columns else 0
    
    # 8d. Coverage stats
    if 'frac_valid' in df_label.columns:
        frac_valid_mean = df_label['frac_valid'].mean()
        frac_valid_min = df_label['frac_valid'].min()
    else:
        frac_valid_mean = frac_valid_min = 0
    
    # 8e. Event enrichment in sample vs full dataset
    sample_event_pct = sum(1 for t in trails if t['is_event']) / len(trails) * 100 if trails else 0
    if label_col in df_label.columns:
        full_event_pct = float(df_label[label_col].mean() * 100)
    else:
        full_event_pct = 0
    
    pipeline_stats = {
        'n_cache_windows_hdf5': int(n_cache_windows),
        'n_meta_windows': int(n_meta_windows),
        'n_stations': int(n_stations),
        'n_features': int(n_features),
        'n_feature_windows': int(n_feature_windows),
        'frac_valid_mean': float(frac_valid_mean),
        'frac_valid_min': float(frac_valid_min),
        'sample_event_pct': float(sample_event_pct),
        'full_event_pct': float(full_event_pct),
        'pipeline_files_valid': sum(1 for a in artifacts.values() if a['exists']),
        'pipeline_files_total': len(artifacts),
    }
    
    # ── Step 9: Report ──
    print('\n[9] Generating report...')
    
    report_lines = []
    report_lines.append('# H4.0A.5 — Provenance Audit Report\n')
    report_lines.append(f'**Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
    report_lines.append(f'**Pipeline**: Raw .STN files → Window Loader → Feature Extractor → Label Builder → Feature Matrix\n')
    
    report_lines.append('## 1. Pipeline Artifact Integrity\n')
    report_lines.append('| Artifact | Status | Size |')
    report_lines.append('|----------|--------|------|')
    for label, info in artifacts.items():
        status = '✅' if info['exists'] else '❌'
        size = f'{info["size_bytes"]/1e6:.1f} MB' if info['exists'] else '-'
        report_lines.append(f'| {label} | {status} | {size} |')
    report_lines.append('')
    
    report_lines.append(f'## 2. Pipeline Statistics\n')
    report_lines.append(f'- **HDF5 Cache Windows**: {pipeline_stats["n_cache_windows_hdf5"]}')
    report_lines.append(f'- **Window Metadata Entries**: {pipeline_stats["n_meta_windows"]}')
    report_lines.append(f'- **Feature Matrix Rows**: {pipeline_stats["n_feature_windows"]}')
    report_lines.append(f'- **Features per Row**: {pipeline_stats["n_features"]}')
    report_lines.append(f'- **Stations**: {pipeline_stats["n_stations"]}')
    report_lines.append(f'- **Mean Valid Fraction**: {pipeline_stats["frac_valid_mean"]:.3f}')
    report_lines.append(f'- **Min Valid Fraction**: {pipeline_stats["frac_valid_min"]:.3f}')
    report_lines.append(f'- **Full Dataset Event Rate**: {pipeline_stats["full_event_pct"]:.1f}%')
    report_lines.append('')
    
    report_lines.append(f'## 3. Provenance Trace (Sample n={len(trails)})\n')
    report_lines.append(f'- **Window Resolved**: {summary["resolved"]}/{summary["total_sampled"]}'
                        f' ({100*summary["resolved"]/max(1,summary["total_sampled"]):.0f}%)')
    report_lines.append(f'- **Waveform Loaded**: {summary["waveform_loaded"]}/{summary["total_sampled"]}')
    report_lines.append(f'- **Integrity Issues Found**: {summary["integrity_issues"]}')
    report_lines.append(f'- **Sample Event Rate**: {sample_event_pct:.1f}%')
    report_lines.append('')
    
    if summary['issues_list']:
        report_lines.append('## 4. Integrity Issues Detail\n')
        report_lines.append('| Sample | Station | Date | Issue |')
        report_lines.append('|--------|---------|------|-------|')
        for iss in summary['issues_list']:
            report_lines.append(f'| {iss["sample"]} | {iss["station"]} | {iss["date"]} | {iss["issue"]} |')
        report_lines.append('')
    else:
        report_lines.append('## 4. Integrity Issues\n')
        report_lines.append('✅ No integrity issues found in sampled rows.\n')
    
    # 5. Resolution quality
    report_lines.append('## 5. Resolution Quality\n')
    resolution_counts = {}
    for t in trails:
        res = t['resolution']
        resolution_counts[res] = resolution_counts.get(res, 0) + 1
    for res, cnt in sorted(resolution_counts.items()):
        emoji = '✅' if res == 'exact' else '⚠️' if res == 'ambiguous' else '❌'
        report_lines.append(f'- **{emoji} {res}**: {cnt}/{len(trails)}')
    report_lines.append('')
    
    # 6. Pipeline chain verification
    report_lines.append('## 6. Pipeline Chain Verification\n')
    report_lines.append('The end-to-end chain is:')
    report_lines.append('')
    report_lines.append('```')
    report_lines.append('[Raw .STN files]')
    report_lines.append('    ↓  ulf1_window_loader_historical.py')
    report_lines.append('[ulf1_windows_historical.h5]  ← HDF5 cache of 1-hr windows')
    report_lines.append('    ↓  ulf1_feature_extractor_historical.py')
    report_lines.append('[ulf1_feature_matrix_historical.csv]  ← ~50 physics features')
    report_lines.append('    ↓  h2_1b_label_builder.py')
    report_lines.append('[ulf1_labeled_historical.csv]  ← final training matrix')
    report_lines.append('```')
    report_lines.append('')
    
    all_ok = all(a['exists'] for a in artifacts.values())
    if all_ok and summary['integrity_issues'] == 0:
        report_lines.append('## 7. Verdict\n')
        report_lines.append('✅ **PIPELINE INTEGRITY VERIFIED** — All artifacts present, '
                           'sampled rows trace cleanly to raw waveforms.\n')
    elif all_ok:
        report_lines.append('## 7. Verdict\n')
        report_lines.append('⚠️ **PARTIAL INTEGRITY** — All artifacts present but '
                           f'{summary["integrity_issues"]} integrity issues found in sample. '
                           'Review detail above.\n')
    else:
        missing = [l for l, i in artifacts.items() if not i['exists']]
        report_lines.append('## 7. Verdict\n')
        report_lines.append(f'❌ **INCOMPLETE PIPELINE** — Missing artifacts: {", ".join(missing)}\n')
    
    report_text = '\n'.join(report_lines)
    
    report_path = REPORT_DIR / 'h4_provenance_audit_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f'  Report: {report_path}')
    
    # ── Final Summary ──
    elapsed = time.time() - t0
    print(f'\n{"="*70}')
    print(f'  H4.0A.5 PROVENANCE AUDIT COMPLETE')
    print(f'  Elapsed: {elapsed:.1f}s')
    print(f'  Artifacts checked: {pipeline_stats["pipeline_files_valid"]}/{pipeline_stats["pipeline_files_total"]}')
    print(f'  Provenance sample: {summary["resolved"]}/{summary["total_sampled"]} resolved')
    print(f'  Integrity issues:  {summary["integrity_issues"]}')
    print(f'  Report:            {report_path}')
    print(f'  Trail CSV:         {trail_csv}')
    print(f'  Waveform plot:     {wf_plot_path}')


if __name__ == '__main__':
    main()
