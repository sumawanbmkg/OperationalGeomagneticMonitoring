#!/usr/bin/env python3
"""
MAGNITU V4.3 — Pre-Seismic Quiescence Hypothesis Audit
=========================================================
Goal: Determine if earthquake preparation is characterized by
  INCREASING COHERENCE (quiescence) vs INCREASING CHAOS (chaotic precursor)

Phases:
  A: Pre-event trajectory extraction (T-30 to T-1)
  B: Monotonic trend tests (Spearman, Kendall, Theil-Sen)
  C: Event stacking by magnitude bin
  D: Control comparison (event vs non-event windows)
  E: Station consistency
  F: Physics hypothesis test

Output: debug/mag_v2b_swa/v43_quiescence/
"""

import pandas as pd
import numpy as np
import json
import os
import time
import warnings
from pathlib import Path
from math import radians, sin, cos, sqrt, atan2
from collections import defaultdict

from scipy.stats import (
    spearmanr, kendalltau, mannwhitneyu, ks_2samp,
    pearsonr, theilslopes, zscore
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS
# ============================================================================
ROOT = Path(r'd:\multi\scalogramv3')
FEAT_PATH = ROOT / 'debug' / 'mag_v2b_swa' / 'ulf2_historical' / 'ulf2_features_window_historical.csv'
FULL_CATALOG_PATH = ROOT / 'intial' / 'earthquake_catalog_2018_2025_merged.csv'
STATION_META_PATH = ROOT / 'intial' / 'lokasi_stasiun.csv'
OUT_DIR = ROOT / 'debug' / 'mag_v2b_swa' / 'v43_quiescence'

EFFECTIVE_STATIONS = ['SCN', 'MLB', 'YOG', 'SBG']
MAG_THRESHOLD = 4.5
RADIUS_KM = 300.0
PRE_EVENT_DAYS = 30  # extract T-30 to T-1
EARTH_RADIUS_KM = 6371.0

META_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']

# Windows per day (12 windows × 30min = 6h, so ~4 windows per day with 2h overlap)
# Actually need to check: 12 windows per day in ULF2 features
WINDOWS_PER_DAY = 12

# ============================================================================
# FEATURE CATEGORIES
# ============================================================================
FEATURE_CATEGORIES = {
    'entropy': [
        'sp_entropy_H', 'sp_entropy_D', 'sp_entropy_Z',
        'dyn_sampen', 'dyn_perm_entropy', 'dyn_spectral_entropy',
        'sp_flatness'
    ],
    'coherence': [
        'net_consensus_mean', 'net_consensus_max', 'net_agreement_count',
        'network_R', 'station_synchronization', 'pairwise_agreement',
        'phase_locking_value', 'mean_coherence_band', 'consensus_growth_rate'
    ],
    'spread': [
        'net_spread_mean', 'net_spread_min', 'net_spread_std',
        'net_dispersion', 'network_spread', 'spread_collapse_rate'
    ],
    'power': [
        'H_rms', 'D_rms', 'Z_rms',
        'H_energy', 'D_energy', 'Z_energy',
        'H_total_power', 'D_total_power', 'Z_total_power',
        'burst_count', 'burst_max_amp', 'burst_mean_amp',
        'burst_duration', 'burst_density'
    ],
    'spectral': [
        'sp_centroid', 'sp_edge_freq', 'sp_peak_freq',
        'sp_ratio_Pc2', 'sp_ratio_Pc3', 'sp_ratio_Pc4', 'sp_ratio_Pc5'
    ],
    'polarization': [
        'pol_dop', 'pol_coherence', 'pol_h_ratio',
        'pol_phase_diff', 'pol_ellipticity', 'pol_planarity'
    ],
    'dominance': [
        'H_dominant', 'D_dominant', 'Z_dominant'
    ]
}


# ============================================================================
# HELPERS
# ============================================================================

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * EARTH_RADIUS_KM * atan2(sqrt(a), sqrt(1 - a))


def window_to_datetime(date_int, t_seconds):
    base = pd.to_datetime(date_int.astype(str), format='%Y%m%d')
    return base + pd.to_timedelta(t_seconds, unit='s')


def make_fig_dir():
    fig_dir = OUT_DIR / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def save_fig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  Saved figure: {Path(path).name}")


def get_all_features(df):
    """Return feature column names (non-meta)."""
    return [c for c in df.columns if c not in META_COLS + ['tte_days', 'nearest_event_mag', 'window_start', 'window_end', 'day_offset']]


# ============================================================================
# DATA LOADING (reused from V4.1)
# ============================================================================

def load_features():
    print("\n[Data] Loading ULF2 features...")
    df = pd.read_csv(FEAT_PATH)
    n_before = len(df)
    df = df[df['station'].isin(EFFECTIVE_STATIONS)].copy()
    print(f"  Loaded {n_before:,} rows, kept {len(df):,}")

    feat_cols = [c for c in df.columns if c not in META_COLS]
    df['window_start'] = window_to_datetime(df['date'], df['t_start'])
    df['window_end'] = window_to_datetime(df['date'], df['t_end'])

    nan_pct = df[feat_cols].isnull().mean()
    n_nan = (nan_pct > 0).sum()
    if n_nan > 0:
        print(f"  WARNING: {n_nan} columns have NaN, filling with 0")
        df[feat_cols] = df[feat_cols].fillna(0)

    print(f"  Features: {len(feat_cols)}")
    return df, feat_cols


def load_catalog():
    print("\n[Data] Loading earthquake catalog...")
    catalog = pd.read_csv(FULL_CATALOG_PATH)
    catalog['datetime'] = pd.to_datetime(catalog['datetime'])
    print(f"  Full catalog: {len(catalog):,} events")

    stations = pd.read_csv(STATION_META_PATH, sep=';')
    stations.columns = ['station', 'lat', 'lon']
    for col in ['lat', 'lon']:
        stations[col] = stations[col].astype(str).str.replace('\xa0', '', regex=False)
        stations[col] = stations[col].str.replace('\u00b0', '', regex=False)
        stations[col] = pd.to_numeric(stations[col], errors='coerce')
    stations = stations.dropna()
    stations = stations[stations['station'].isin(EFFECTIVE_STATIONS)]
    stations_dict = {r['station']: (r['lat'], r['lon']) for _, r in stations.iterrows()}

    print(f"  Station coordinates:")
    for s, (la, lo) in stations_dict.items():
        print(f"    {s}: ({la:.4f}, {lo:.4f})")

    eq_catalog = catalog[catalog['Magnitude'] >= MAG_THRESHOLD].copy()
    print(f"  Events M>={MAG_THRESHOLD}: {len(eq_catalog):,}")

    assignments = []
    for _, eq in eq_catalog.iterrows():
        best_dist, best_station = 1e9, None
        for stn, (sla, slo) in stations_dict.items():
            d = haversine(eq['Latitude'], eq['Longitude'], sla, slo)
            if d < best_dist:
                best_dist, best_station = d, stn
        if best_dist <= RADIUS_KM:
            assignments.append({
                'event_id': eq['event_id'],
                'datetime': eq['datetime'],
                'Magnitude': eq['Magnitude'],
                'Latitude': eq['Latitude'],
                'Longitude': eq['Longitude'],
                'Depth': eq['Depth'],
                'nearest_station': best_station,
                'min_dist_km': best_dist,
            })

    eff_cat = pd.DataFrame(assignments)
    print(f"  Events within {RADIUS_KM}km: {len(eff_cat):,}")
    for stn in EFFECTIVE_STATIONS:
        cnt = len(eff_cat[eff_cat['nearest_station'] == stn])
        print(f"    {stn}: {cnt} events")
    return eff_cat


# ============================================================================
# PHASE A: PRE-EVENT TRAJECTORY EXTRACTION
# ============================================================================

def extract_pre_event_trajectories(features, catalog, feat_cols):
    """
    For every event, extract windows from T-30 to T-1 days.
    Returns a list of dicts: {event_id, station, mag, day_offset, features...}
    """
    print("\n[Phase A] Extracting pre-event trajectories...")
    print(f"  Lookback window: {PRE_EVENT_DAYS} days")

    trajectories = []
    events_with_data = 0

    for _, ev in catalog.iterrows():
        stn = ev['nearest_station']
        ev_time = ev['datetime']
        mag = ev['Magnitude']
        ev_id = ev['event_id']

        # Get all windows for this station
        stn_mask = features['station'] == stn
        stn_feats = features.loc[stn_mask].copy()

        if len(stn_feats) == 0:
            continue

        # Compute hours before event for each window
        stn_feats['hours_before'] = (ev_time - stn_feats['window_start']).dt.total_seconds() / 3600.0

        # Select windows in range: [1, PRE_EVENT_DAYS*24] hours before event
        # (i.e., at least 1 hour before, at most PRE_EVENT_DAYS days before)
        pre_mask = (stn_feats['hours_before'] >= 1) & (stn_feats['hours_before'] <= PRE_EVENT_DAYS * 24)
        pre_windows = stn_feats.loc[pre_mask]

        if len(pre_windows) == 0:
            continue

        events_with_data += 1

        # Compute day offset (T-30 to T-1)
        pre_windows = pre_windows.copy()
        pre_windows['day_offset'] = -(pre_windows['hours_before'] / 24.0).round(1)

        for _, row in pre_windows.iterrows():
            rec = {
                'event_id': ev_id,
                'station': stn,
                'Magnitude': mag,
                'day_offset': row['day_offset'],
                'hours_before': row['hours_before'],
                'window_start': row['window_start'],
            }
            for fc in feat_cols:
                rec[fc] = row[fc]
            trajectories.append(rec)

    traj_df = pd.DataFrame(trajectories)
    print(f"  Events with pre-event data: {events_with_data}/{len(catalog)}")
    print(f"  Total pre-event windows: {len(traj_df):,}")

    if len(traj_df) > 0:
        print(f"  Day offset range: [{traj_df['day_offset'].min():.1f}, {traj_df['day_offset'].max():.1f}]")
        print(f"  Magnitude range: [{traj_df['Magnitude'].min():.1f}, {traj_df['Magnitude'].max():.1f}]")

    return traj_df


def compute_daily_trajectories(traj_df, feat_cols):
    """
    Aggregate pre-event windows to daily averages.
    Returns DataFrame: event × day_offset × feature (averaged within day).
    """
    print("\n[Phase A] Computing daily average trajectories...")

    # Round day_offset to integer days for grouping
    traj_df = traj_df.copy()
    traj_df['day_int'] = traj_df['day_offset'].apply(lambda x: int(round(x)))

    # Group by event, day, station
    group_cols = ['event_id', 'day_int', 'station', 'Magnitude']
    daily = traj_df.groupby(group_cols)[feat_cols].mean().reset_index()

    # Rename day_int to day_offset
    daily.rename(columns={'day_int': 'day_offset'}, inplace=True)

    print(f"  Daily trajectory points: {len(daily):,}")
    print(f"  Unique events: {daily['event_id'].nunique()}")

    return daily


def build_trajectory_matrix(daily, feat_cols):
    """
    Build a matrix: for each event, compute mean feature value per day offset.
    Returns: {event_id: {'mag': ..., 'station': ..., 'day_values': DataFrame(day_offset × features)}}
    """
    event_trajectories = {}
    for ev_id, grp in daily.groupby('event_id'):
        grp = grp.sort_values('day_offset')
        mag = grp['Magnitude'].iloc[0]
        stn = grp['station'].iloc[0]
        event_trajectories[ev_id] = {
            'mag': mag,
            'station': stn,
            'day_values': grp.set_index('day_offset')[feat_cols]
        }
    return event_trajectories


def generate_trajectory_report(event_trajectories, feat_cols):
    """Phase A output: PRE_EVENT_TRAJECTORIES.md"""
    print("\n[Phase A] Generating trajectory report...")

    # Key physics metrics
    key_metrics = ['sp_entropy_H', 'sp_entropy_D', 'dyn_sampen', 'net_consensus_mean',
                   'station_synchronization', 'network_R', 'phase_locking_value',
                   'pol_coherence', 'H_total_power', 'burst_count']

    key_metrics = [m for m in key_metrics if m in feat_cols]

    # Aggregate across all events: mean trajectory per day_offset
    all_day_means = defaultdict(list)
    for ev_id, traj in event_trajectories.items():
        dv = traj['day_values']
        for day_off in dv.index:
            if day_off in [-1, -2, -3, -5, -7, -10, -14, -21, -28]:
                all_day_means[day_off].append(dv.loc[day_off][key_metrics].values)

    # Compute mean and std per day
    trajectory_stats = {}
    for day_off in sorted(all_day_means.keys()):
        vals = np.array(all_day_means[day_off])
        trajectory_stats[day_off] = {
            'n_events': len(vals),
            'mean': dict(zip(key_metrics, vals.mean(axis=0))),
            'std': dict(zip(key_metrics, vals.std(axis=0))),
        }

    # Write report
    report = []
    report.append("# PRE-EVENT TRAJECTORY ANALYSIS\n")
    report.append(f"Events analyzed: {len(event_trajectories)}")
    report.append(f"Day offsets: {sorted(trajectory_stats.keys())}\n")

    report.append("## Mean Trajectory (selected metrics)\n")
    header = "| Day | " + " | ".join(key_metrics) + " |"
    sep = "|-----|" + "|".join(["-----"] * len(key_metrics)) + "|"
    report.append(header)
    report.append(sep)

    for day_off in sorted(trajectory_stats.keys()):
        ts = trajectory_stats[day_off]
        vals = " | ".join([f"{ts['mean'][m]:.4f}" for m in key_metrics])
        report.append(f"| T{day_off:+d} | {vals} |")

    # Trend summary: compare T-1 vs T-14
    if -1 in trajectory_stats and -14 in trajectory_stats:
        report.append("\n## Trend Summary (T-1 vs T-14)\n")
        report.append("| Metric | T-14 mean | T-1 mean | Change | Direction |")
        report.append("|--------|-----------|----------|--------|-----------|")
        for m in key_metrics:
            v14 = trajectory_stats[-14]['mean'].get(m, 0)
            v1 = trajectory_stats[-1]['mean'].get(m, 0)
            change = v1 - v14
            direction = "↑" if change > 0 else "↓"
            report.append(f"| {m} | {v14:.4f} | {v1:.4f} | {change:+.4f} | {direction} |")

    report_text = "\n".join(report)
    return report_text, trajectory_stats


# ============================================================================
# PHASE B: MONOTONIC TREND TESTS
# ============================================================================

def compute_monotonic_trends(daily, feat_cols):
    """
    For every feature, compute correlation with days_to_event across all event-day pairs.
    Uses Spearman, Kendall tau, Theil-Sen.
    """
    print("\n[Phase B] Computing monotonic trend tests...")

    # day_offset is negative (T-1, T-2, ...). Convert to positive days_to_event
    daily = daily.copy()
    daily['days_to_event'] = -daily['day_offset']

    results = []
    for fc in feat_cols:
        x = daily['days_to_event'].values
        y = daily[fc].values

        # Remove NaN/Inf
        mask = np.isfinite(x) & np.isfinite(y)
        x_clean, y_clean = x[mask], y[mask]

        if len(x_clean) < 20:
            results.append({
                'feature': fc, 'category': 'unknown',
                'spearman_r': np.nan, 'spearman_p': np.nan,
                'kendall_tau': np.nan, 'kendall_p': np.nan,
                'theil_slope': np.nan, 'theil_intercept': np.nan,
                'n_samples': len(x_clean),
                'direction': 'insufficient_data'
            })
            continue

        # Spearman
        sp_r, sp_p = spearmanr(x_clean, y_clean)

        # Kendall
        kd_tau, kd_p = kendalltau(x_clean, y_clean)

        # Theil-Sen
        ts_slope, ts_intercept, _, _ = theilslopes(y_clean, x_clean)

        # Direction interpretation:
        # days_to_event increases = further from event
        # If spearman_r > 0: feature increases as we move AWAY from event = feature DECREASES near event = quiescence
        # If spearman_r < 0: feature increases approaching event = chaos near event

        # But direction depends on what the feature means.
        # For entropy: positive r = entropy higher far from event = lower near event = quiescence
        # For coherence: positive r = coherence higher far from event = lower near event = NOT quiescence

        if sp_r > 0.05:
            direction = 'decreases_near_event'
        elif sp_r < -0.05:
            direction = 'increases_near_event'
        else:
            direction = 'no_trend'

        results.append({
            'feature': fc,
            'spearman_r': sp_r,
            'spearman_p': sp_p,
            'kendall_tau': kd_tau,
            'kendall_p': kd_p,
            'theil_slope': ts_slope,
            'theil_intercept': ts_intercept,
            'n_samples': len(x_clean),
            'direction': direction,
        })

    trend_df = pd.DataFrame(results)
    print(f"  Computed trends for {len(trend_df)} features")

    n_decrease = (trend_df['direction'] == 'decreases_near_event').sum()
    n_increase = (trend_df['direction'] == 'increases_near_event').sum()
    n_flat = (trend_df['direction'] == 'no_trend').sum()
    print(f"  Decreases near event (quiescence): {n_decrease}")
    print(f"  Increases near event (chaos): {n_increase}")
    print(f"  No trend: {n_flat}")

    return trend_df


def generate_trend_report(trend_df):
    """Phase B output: MONOTONIC_TRENDS.csv and summary."""
    print("\n[Phase B] Generating trend report...")

    # Save CSV
    trend_df.to_csv(OUT_DIR / 'MONOTONIC_TRENDS.csv', index=False)

    # Generate text summary
    report = []
    report.append("# MONOTONIC TREND TESTS\n")
    report.append("Spearman, Kendall tau, Theil-Sen for each feature vs days_to_event\n")
    report.append("Direction: 'decreases_near_event' = feature value drops as event approaches (quiescence signal)")
    report.append("Direction: 'increases_near_event' = feature value rises as event approaches (chaos signal)\n")

    # Significant trends
    sig = trend_df[trend_df['spearman_p'] < 0.05].copy()
    sig = sig.sort_values('spearman_r', key=abs, ascending=False)

    report.append(f"## Significant trends (p<0.05): {len(sig)}/{len(trend_df)}\n")
    report.append("| Feature | Spearman r | Kendall tau | Theil slope | Direction | n |")
    report.append("|---------|-----------|-------------|-------------|-----------|---|")
    for _, row in sig.iterrows():
        report.append(
            f"| {row['feature']} | {row['spearman_r']:+.4f} | {row['kendall_tau']:+.4f} | "
            f"{row['theil_slope']:+.6f} | {row['direction']} | {row['n_samples']} |"
        )

    # Category summary
    report.append("\n## Category Summary\n")
    report.append("| Category | Features | Quiescence | Chaos | No Trend |")
    report.append("|----------|----------|------------|-------|----------|")

    for cat_name, cat_feats in FEATURE_CATEGORIES.items():
        cat_trends = trend_df[trend_df['feature'].isin(cat_feats)]
        n_qui = (cat_trends['direction'] == 'decreases_near_event').sum()
        n_cha = (cat_trends['direction'] == 'increases_near_event').sum()
        n_no = (cat_trends['direction'] == 'no_trend').sum()
        report.append(f"| {cat_name} | {len(cat_trends)} | {n_qui} | {n_cha} | {n_no} |")

    report_text = "\n".join(report)
    return report_text


# ============================================================================
# PHASE C: EVENT STACKING
# ============================================================================

def event_stacking(daily, feat_cols):
    """
    Stack all events. Compute average trajectory per magnitude bin.
    """
    print("\n[Phase C] Event stacking analysis...")

    daily = daily.copy()
    daily['days_to_event'] = -daily['day_offset']

    # Magnitude bins
    bins = {
        'M4.0-4.9': (4.0, 4.9),
        'M5.0-5.4': (5.0, 5.4),
        'M5.5+': (5.5, 9.0),
        'M6.0+': (6.0, 9.0),
    }

    key_metrics = [
        'sp_entropy_H', 'sp_entropy_D', 'dyn_sampen',
        'net_consensus_mean', 'station_synchronization', 'network_R',
        'phase_locking_value', 'pol_coherence', 'H_total_power', 'burst_count'
    ]
    key_metrics = [m for m in key_metrics if m in feat_cols]

    bin_results = {}
    for bin_name, (lo, hi) in bins.items():
        mask = (daily['Magnitude'] >= lo) & (daily['Magnitude'] <= hi)
        sub = daily.loc[mask]
        n_events = sub['event_id'].nunique()

        if n_events < 3:
            print(f"  {bin_name}: {n_events} events (skipping, need >=3)")
            bin_results[bin_name] = {'n_events': n_events, 'trajectory': None}
            continue

        # Average trajectory per day
        traj = sub.groupby('days_to_event')[key_metrics].agg(['mean', 'std', 'count'])
        traj.columns = [f"{c[0]}_{c[1]}" for c in traj.columns]

        bin_results[bin_name] = {
            'n_events': n_events,
            'n_windows': len(sub),
            'trajectory': traj,
        }
        print(f"  {bin_name}: {n_events} events, {len(sub)} windows")

    # Compare T-1 values across bins
    report = []
    report.append("# STACKED EVENT ANALYSIS\n")
    report.append("## Magnitude Bin Comparison\n")

    report.append("### T-1 Day Values (closest to event)\n")
    header = "| Bin | n_events | " + " | ".join(key_metrics) + " |"
    sep = "|-----|----------|" + "|".join(["-----"] * len(key_metrics)) + "|"
    report.append(header)
    report.append(sep)

    for bin_name, res in bin_results.items():
        if res['trajectory'] is None or 1 not in res['trajectory'].index:
            continue
        vals = []
        for m in key_metrics:
            col = f"{m}_mean"
            if col in res['trajectory'].columns:
                vals.append(f"{res['trajectory'].loc[1, col]:.4f}")
            else:
                vals.append("N/A")
        report.append(f"| {bin_name} | {res['n_events']} | " + " | ".join(vals) + " |")

    report.append("\n### T-14 Day Values (background)\n")
    header = "| Bin | n_events | " + " | ".join(key_metrics) + " |"
    report.append(header)
    report.append(sep)

    for bin_name, res in bin_results.items():
        if res['trajectory'] is None or 14 not in res['trajectory'].index:
            continue
        vals = []
        for m in key_metrics:
            col = f"{m}_mean"
            if col in res['trajectory'].columns:
                vals.append(f"{res['trajectory'].loc[14, col]:.4f}")
            else:
                vals.append("N/A")
        report.append(f"| {bin_name} | {res['n_events']} | " + " | ".join(vals) + " |")

    # Quiescence strength per magnitude
    report.append("\n### Quiescence Strength (T-1 minus T-14)\n")
    report.append("Positive = feature decreases near event (quiescence for entropy)")
    report.append("Negative = feature increases near event (chaos for entropy)\n")

    report.append("| Bin | " + " | ".join(key_metrics) + " |")
    report.append("|-----|" + "|".join(["-----"] * len(key_metrics)) + "|")

    for bin_name, res in bin_results.items():
        if res['trajectory'] is None:
            continue
        if 1 not in res['trajectory'].index or 14 not in res['trajectory'].index:
            continue
        vals = []
        for m in key_metrics:
            col = f"{m}_mean"
            if col in res['trajectory'].columns:
                diff = res['trajectory'].loc[14, col] - res['trajectory'].loc[1, col]
                vals.append(f"{diff:+.4f}")
            else:
                vals.append("N/A")
        report.append(f"| {bin_name} | " + " | ".join(vals) + " |")

    report_text = "\n".join(report)
    return report_text, bin_results


# ============================================================================
# PHASE D: CONTROL COMPARISON
# ============================================================================

def control_comparison(features, catalog, feat_cols):
    """
    Compare event windows (TTE < 3d) vs control windows (TTE > 10d).
    Compute effect sizes (Cohen d), Mann-Whitney U, KS test.
    """
    print("\n[Phase D] Control comparison (event vs non-event)...")

    # Compute TTE
    catalog = catalog.sort_values(['nearest_station', 'datetime']).reset_index(drop=True)

    tte = np.full(len(features), 30.0, dtype=np.float64)
    for stn in EFFECTIVE_STATIONS:
        stn_events = catalog[catalog['nearest_station'] == stn]
        stn_mask = features['station'] == stn
        stn_windows = features.loc[stn_mask]

        if len(stn_events) == 0 or len(stn_windows) == 0:
            continue

        event_times = stn_events['datetime'].values
        event_mags = stn_events['Magnitude'].values
        idx_sorted = np.argsort(event_times)
        event_times = event_times[idx_sorted]

        window_ends = stn_windows['window_end'].values
        for i, (feat_idx, we) in enumerate(zip(stn_windows.index, window_ends)):
            pos = np.searchsorted(event_times, we, side='right')
            if pos < len(event_times):
                dt = (event_times[pos] - we) / np.timedelta64(1, 'D')
                if dt <= 30:
                    tte[features.index.get_loc(feat_idx)] = dt

    features = features.copy()
    features['tte_days'] = tte

    # Split: event (TTE < 3d) vs control (TTE > 10d)
    event_mask = features['tte_days'] < 3
    control_mask = features['tte_days'] > 10

    event_df = features.loc[event_mask]
    control_df = features.loc[control_mask]

    print(f"  Event windows (TTE<3d): {len(event_df):,}")
    print(f"  Control windows (TTE>10d): {len(control_df):,}")

    results = []
    for fc in feat_cols:
        ev_vals = event_df[fc].dropna().values
        ct_vals = control_df[fc].dropna().values

        if len(ev_vals) < 10 or len(ct_vals) < 10:
            continue

        # Cohen d (pooled std)
        pooled_std = np.sqrt(((len(ev_vals)-1)*np.std(ev_vals, ddof=1)**2 +
                              (len(ct_vals)-1)*np.std(ct_vals, ddof=1)**2) /
                             (len(ev_vals)+len(ct_vals)-2))
        if pooled_std > 0:
            cohens_d = (np.mean(ev_vals) - np.mean(ct_vals)) / pooled_std
        else:
            cohens_d = 0.0

        # Mann-Whitney U
        try:
            u_stat, u_p = mannwhitneyu(ev_vals, ct_vals, alternative='two-sided')
        except:
            u_stat, u_p = 0, 1

        # KS test
        try:
            ks_stat, ks_p = ks_2samp(ev_vals, ct_vals)
        except:
            ks_stat, ks_p = 0, 1

        # Direction: event_mean < control_mean means quiescence
        if np.mean(ev_vals) < np.mean(ct_vals):
            direction = 'lower_in_event'
        elif np.mean(ev_vals) > np.mean(ct_vals):
            direction = 'higher_in_event'
        else:
            direction = 'same'

        results.append({
            'feature': fc,
            'event_mean': np.mean(ev_vals),
            'control_mean': np.mean(ct_vals),
            'cohens_d': cohens_d,
            'abs_cohens_d': abs(cohens_d),
            'mann_whitney_u': u_stat,
            'mann_whitney_p': u_p,
            'ks_stat': ks_stat,
            'ks_p': ks_p,
            'direction': direction,
        })

    effect_df = pd.DataFrame(results).sort_values('abs_cohens_d', ascending=False)
    print(f"  Computed effect sizes for {len(effect_df)} features")
    print(f"  Large effects (|d|>0.5): {(effect_df['abs_cohens_d']>0.5).sum()}")
    print(f"  Medium effects (|d|>0.2): {(effect_df['abs_cohens_d']>0.2).sum()}")

    return effect_df, features


def generate_control_report(effect_df):
    """Phase D output."""
    report = []
    report.append("# QUIESCENCE EFFECT SIZE ANALYSIS\n")
    report.append("Event windows (TTE<3d) vs Control windows (TTE>10d)\n")

    # Large effects
    large = effect_df[effect_df['abs_cohens_d'] > 0.5]
    report.append(f"## Large effects (|d| > 0.5): {len(large)}\n")
    report.append("| Feature | Event mean | Control mean | Cohen d | Direction | KS p |")
    report.append("|---------|-----------|-------------|---------|-----------|------|")
    for _, row in large.iterrows():
        report.append(
            f"| {row['feature']} | {row['event_mean']:.4f} | {row['control_mean']:.4f} | "
            f"{row['cohens_d']:+.3f} | {row['direction']} | {row['ks_p']:.2e} |"
        )

    # Medium effects
    medium = effect_df[(effect_df['abs_cohens_d'] > 0.2) & (effect_df['abs_cohens_d'] <= 0.5)]
    report.append(f"\n## Medium effects (0.2 < |d| ≤ 0.5): {len(medium)}\n")
    report.append("| Feature | Cohen d | Direction | Mann-Whitney p |")
    report.append("|---------|---------|-----------|----------------|")
    for _, row in medium.iterrows():
        report.append(
            f"| {row['feature']} | {row['cohens_d']:+.3f} | {row['direction']} | {row['mann_whitney_p']:.2e} |"
        )

    # Quiescence summary by category
    report.append("\n## Quiescence Signal by Category\n")
    report.append("| Category | Lower in Event (quiescence) | Higher in Event (chaos) | Neutral |")
    report.append("|----------|----------------------------|------------------------|---------|")

    for cat_name, cat_feats in FEATURE_CATEGORIES.items():
        cat_df = effect_df[effect_df['feature'].isin(cat_feats)]
        n_lower = (cat_df['direction'] == 'lower_in_event').sum()
        n_higher = (cat_df['direction'] == 'higher_in_event').sum()
        n_neutral = len(cat_df) - n_lower - n_higher
        report.append(f"| {cat_name} | {n_lower} | {n_higher} | {n_neutral} |")

    report_text = "\n".join(report)
    return report_text


# ============================================================================
# PHASE E: STATION CONSISTENCY
# ============================================================================

def station_consistency(daily, feat_cols):
    """
    Repeat Phase B trend analysis per station.
    Check if trends are consistent across stations.
    """
    print("\n[Phase E] Station consistency analysis...")

    key_metrics = [
        'sp_entropy_H', 'sp_entropy_D', 'dyn_sampen',
        'net_consensus_mean', 'station_synchronization', 'network_R',
        'phase_locking_value', 'pol_coherence', 'H_total_power'
    ]
    key_metrics = [m for m in key_metrics if m in feat_cols]

    daily = daily.copy()
    daily['days_to_event'] = -daily['day_offset']

    station_results = {}
    for stn in EFFECTIVE_STATIONS:
        stn_data = daily[daily['station'] == stn]
        n_events = stn_data['event_id'].nunique()
        n_windows = len(stn_data)
        print(f"  {stn}: {n_events} events, {n_windows} windows")

        trends = {}
        for fc in key_metrics:
            x = stn_data['days_to_event'].values
            y = stn_data[fc].values
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 20:
                trends[fc] = {'spearman_r': np.nan, 'direction': 'insufficient'}
                continue

            sp_r, sp_p = spearmanr(x[mask], y[mask])
            if sp_r > 0.05:
                direction = 'decreases_near_event'
            elif sp_r < -0.05:
                direction = 'increases_near_event'
            else:
                direction = 'no_trend'
            trends[fc] = {'spearman_r': sp_r, 'spearman_p': sp_p, 'direction': direction}

        station_results[stn] = trends

    # Consistency analysis
    report = []
    report.append("# STATION CONSISTENCY REPORT\n")

    report.append("## Per-Station Trend Directions\n")
    header = "| Feature | " + " | ".join(EFFECTIVE_STATIONS) + " | Consistent? |"
    sep = "|---------|" + "|".join(["--------"] * len(EFFECTIVE_STATIONS)) + "|------------|"
    report.append(header)
    report.append(sep)

    consistency_scores = {}
    for fc in key_metrics:
        directions = []
        for stn in EFFECTIVE_STATIONS:
            d = station_results[stn].get(fc, {}).get('direction', 'unknown')
            directions.append(d)

        # Check consistency: majority direction
        from collections import Counter
        counts = Counter(directions)
        most_common_dir, most_common_count = counts.most_common(1)[0]
        consistency = most_common_count / len(EFFECTIVE_STATIONS)
        consistent = "YES" if consistency >= 0.75 else "PARTIAL" if consistency >= 0.5 else "NO"

        consistency_scores[fc] = {
            'directions': dict(zip(EFFECTIVE_STATIONS, directions)),
            'consistency': consistency,
            'most_common': most_common_dir,
        }

        dir_short = {'decreases_near_event': 'v_near', 'increases_near_event': '^_near',
                     'no_trend': '~flat', 'unknown': '?'}
        dir_strs = [dir_short.get(d, d) for d in directions]
        report.append(f"| {fc} | " + " | ".join(dir_strs) + f" | {consistent} |")

    # Overall consistency score
    n_consistent = sum(1 for v in consistency_scores.values() if v['consistency'] >= 0.75)
    overall = n_consistent / len(consistency_scores) if consistency_scores else 0
    report.append(f"\n## Overall Consistency: {overall*100:.1f}% ({n_consistent}/{len(consistency_scores)} features)\n")

    # Per-station Spearman values
    report.append("## Per-Station Spearman Values\n")
    header = "| Feature | " + " | ".join(EFFECTIVE_STATIONS) + " |"
    report.append(header)
    report.append(sep)

    for fc in key_metrics:
        vals = []
        for stn in EFFECTIVE_STATIONS:
            sp_r = station_results[stn].get(fc, {}).get('spearman_r', np.nan)
            vals.append(f"{sp_r:+.4f}" if not np.isnan(sp_r) else "N/A")
        report.append(f"| {fc} | " + " | ".join(vals) + " |")

    report_text = "\n".join(report)
    return report_text, consistency_scores


# ============================================================================
# PHASE F: PHYSICS HYPOTHESIS TEST
# ============================================================================

def physics_hypothesis_test(trend_df, effect_df, consistency_scores):
    """
    Test H1 (Chaotic precursor) vs H2 (Quiescent precursor).
    Compute evidence scores.
    """
    print("\n[Phase F] Physics hypothesis testing...")

    # H1: Chaotic precursor
    #   Entropy/features INCREASE near event
    #   Coherence DECREASES near event

    # H2: Quiescent precursor
    #   Entropy/features DECREASE near event
    #   Coherence INCREASES near event

    # Score from monotonic trends
    qui_trend_score = 0
    cha_trend_score = 0
    total_trend = 0

    for _, row in trend_df.iterrows():
        if row['spearman_p'] > 0.05 or np.isnan(row['spearman_p']):
            continue
        total_trend += 1

        cat = None
        for cat_name, cat_feats in FEATURE_CATEGORIES.items():
            if row['feature'] in cat_feats:
                cat = cat_name
                break

        # Quiescence features: entropy, power, burst → should DECREASE near event
        if cat in ['entropy', 'power', 'spectral']:
            if row['direction'] == 'decreases_near_event':
                qui_trend_score += 1
            elif row['direction'] == 'increases_near_event':
                cha_trend_score += 1

        # Coherence features: should INCREASE near event → direction=increases_near_event means higher far from event = LOWER near event = NOT quiescence
        # Wait, let me re-check direction interpretation:
        # direction='decreases_near_event' means: as days_to_event decreases (approaching event), feature decreases
        # For coherence: if coherence decreases near event → NOT quiescence → supports chaos
        # For entropy: if entropy decreases near event → quiescence → supports H2

        if cat in ['coherence', 'polarization']:
            if row['direction'] == 'decreases_near_event':
                cha_trend_score += 1  # coherence drops near event = chaos
            elif row['direction'] == 'increases_near_event':
                qui_trend_score += 1  # coherence rises near event = quiescence

        if cat in ['spread']:
            # Higher spread near event = chaos
            if row['direction'] == 'increases_near_event':
                cha_trend_score += 1
            elif row['direction'] == 'decreases_near_event':
                qui_trend_score += 1

    # Score from effect sizes
    qui_effect_score = 0
    cha_effect_score = 0
    total_effect = 0

    for _, row in effect_df.iterrows():
        if row['abs_cohens_d'] < 0.2:
            continue
        total_effect += 1

        cat = None
        for cat_name, cat_feats in FEATURE_CATEGORIES.items():
            if row['feature'] in cat_feats:
                cat = cat_name
                break

        if cat in ['entropy', 'power', 'spectral']:
            if row['direction'] == 'lower_in_event':
                qui_effect_score += 1
            elif row['direction'] == 'higher_in_event':
                cha_effect_score += 1

        if cat in ['coherence', 'polarization']:
            if row['direction'] == 'higher_in_event':
                qui_effect_score += 1
            elif row['direction'] == 'lower_in_event':
                cha_effect_score += 1

        if cat in ['spread']:
            if row['direction'] == 'higher_in_event':
                cha_effect_score += 1
            elif row['direction'] == 'lower_in_event':
                qui_effect_score += 1

    # Score from station consistency
    qui_consistency = 0
    cha_consistency = 0
    total_consistency = 0

    for fc, info in consistency_scores.items():
        if info['consistency'] < 0.5:
            continue
        total_consistency += 1

        cat = None
        for cat_name, cat_feats in FEATURE_CATEGORIES.items():
            if fc in cat_feats:
                cat = cat_name
                break

        mc = info['most_common']

        if cat in ['entropy', 'power', 'spectral']:
            if mc == 'decreases_near_event':
                qui_consistency += 1
            elif mc == 'increases_near_event':
                cha_consistency += 1

        if cat in ['coherence', 'polarization']:
            if mc == 'increases_near_event':
                qui_consistency += 1
            elif mc == 'decreases_near_event':
                cha_consistency += 1

        if cat in ['spread']:
            if mc == 'decreases_near_event':
                qui_consistency += 1
            elif mc == 'increases_near_event':
                cha_consistency += 1

    # Combined evidence
    total_qui = qui_trend_score + qui_effect_score + qui_consistency
    total_cha = cha_trend_score + cha_effect_score + cha_consistency
    total_all = total_trend + total_effect + total_consistency

    qui_ratio = total_qui / max(total_all, 1)
    cha_ratio = total_cha / max(total_all, 1)

    # Verdict
    if qui_ratio > 0.6:
        verdict = "B. QUIESCENT PRECURSOR SUPPORTED"
        confidence = min(qui_ratio * 100, 95)
    elif cha_ratio > 0.6:
        verdict = "A. CHAOTIC PRECURSOR SUPPORTED"
        confidence = min(cha_ratio * 100, 95)
    else:
        verdict = "C. NO CONSISTENT PRECURSOR"
        confidence = max(qui_ratio, cha_ratio) * 100

    print(f"  Quiescence score: {total_qui}/{total_all} ({qui_ratio*100:.1f}%)")
    print(f"  Chaos score: {total_cha}/{total_all} ({cha_ratio*100:.1f}%)")
    print(f"  VERDICT: {verdict} (confidence: {confidence:.1f}%)")

    report = []
    report.append("# PHYSICS HYPOTHESIS TEST\n")
    report.append("## Competing Hypotheses\n")
    report.append("**H1: CHAOTIC PRECURSOR** — Entropy rises, coherence falls before events")
    report.append("**H2: QUIESCENT PRECURSOR** — Entropy falls, coherence rises before events\n")

    report.append("## Evidence from Monotonic Trends\n")
    report.append(f"- Total significant features: {total_trend}")
    report.append(f"- Supporting quiescence (H2): {qui_trend_score}")
    report.append(f"- Supporting chaos (H1): {cha_trend_score}")
    report.append(f"- Quiescence ratio: {qui_trend_score/max(total_trend,1)*100:.1f}%\n")

    report.append("## Evidence from Effect Sizes\n")
    report.append(f"- Total features with |d|>0.2: {total_effect}")
    report.append(f"- Supporting quiescence (H2): {qui_effect_score}")
    report.append(f"- Supporting chaos (H1): {cha_effect_score}")
    report.append(f"- Quiescence ratio: {qui_effect_score/max(total_effect,1)*100:.1f}%\n")

    report.append("## Evidence from Station Consistency\n")
    report.append(f"- Total consistent features: {total_consistency}")
    report.append(f"- Supporting quiescence (H2): {qui_consistency}")
    report.append(f"- Supporting chaos (H1): {cha_consistency}")
    report.append(f"- Quiescence ratio: {qui_consistency/max(total_consistency,1)*100:.1f}%\n")

    report.append("## Combined Evidence\n")
    report.append(f"| Metric | Quiescence (H2) | Chaos (H1) |")
    report.append(f"|--------|-----------------|------------|")
    report.append(f"| Trend scores | {qui_trend_score}/{total_trend} | {cha_trend_score}/{total_trend} |")
    report.append(f"| Effect scores | {qui_effect_score}/{total_effect} | {cha_effect_score}/{total_effect} |")
    report.append(f"| Consistency scores | {qui_consistency}/{total_consistency} | {cha_consistency}/{total_consistency} |")
    report.append(f"| **TOTAL** | **{total_qui}/{total_all}** | **{total_cha}/{total_all}** |")
    report.append(f"| Ratio | **{qui_ratio*100:.1f}%** | **{cha_ratio*100:.1f}%** |\n")

    report.append(f"## VERDICT: {verdict}")
    report.append(f"**Confidence: {confidence:.1f}%**\n")

    # Detailed breakdown
    report.append("## Detailed Breakdown\n")
    report.append("### Features Supporting Quiescence (H2)\n")
    qui_features = []
    for _, row in trend_df.iterrows():
        if row['spearman_p'] < 0.05 and row['direction'] == 'decreases_near_event':
            cat = 'unknown'
            for cn, cf in FEATURE_CATEGORIES.items():
                if row['feature'] in cf:
                    cat = cn
                    break
            if cat in ['entropy', 'power', 'spectral']:
                qui_features.append(f"- {row['feature']} ({cat}): r={row['spearman_r']:+.4f}, p={row['spearman_p']:.2e}")
        elif row['spearman_p'] < 0.05 and row['direction'] == 'increases_near_event':
            cat = 'unknown'
            for cn, cf in FEATURE_CATEGORIES.items():
                if row['feature'] in cf:
                    cat = cn
                    break
            if cat in ['coherence', 'polarization']:
                qui_features.append(f"- {row['feature']} ({cat}): r={row['spearman_r']:+.4f}, p={row['spearman_p']:.2e}")

    if qui_features:
        report.extend(qui_features)
    else:
        report.append("- None")

    report.append("\n### Features Supporting Chaos (H1)\n")
    cha_features = []
    for _, row in trend_df.iterrows():
        if row['spearman_p'] < 0.05 and row['direction'] == 'increases_near_event':
            cat = 'unknown'
            for cn, cf in FEATURE_CATEGORIES.items():
                if row['feature'] in cf:
                    cat = cn
                    break
            if cat in ['entropy', 'power', 'spectral']:
                cha_features.append(f"- {row['feature']} ({cat}): r={row['spearman_r']:+.4f}, p={row['spearman_p']:.2e}")
        elif row['spearman_p'] < 0.05 and row['direction'] == 'decreases_near_event':
            cat = 'unknown'
            for cn, cf in FEATURE_CATEGORIES.items():
                if row['feature'] in cf:
                    cat = cn
                    break
            if cat in ['coherence', 'polarization']:
                cha_features.append(f"- {row['feature']} ({cat}): r={row['spearman_r']:+.4f}, p={row['spearman_p']:.2e}")

    if cha_features:
        report.extend(cha_features)
    else:
        report.append("- None")

    report_text = "\n".join(report)
    return report_text, {
        'verdict': verdict,
        'confidence': confidence,
        'qui_ratio': qui_ratio,
        'cha_ratio': cha_ratio,
        'total_qui': total_qui,
        'total_cha': total_cha,
        'total_all': total_all,
    }


# ============================================================================
# FIGURES
# ============================================================================

def generate_figures(event_trajectories, daily, trend_df, effect_df, feat_cols):
    """Generate all figures."""
    print("\n[Figures] Generating plots...")
    fig_dir = make_fig_dir()

    key_metrics = [
        'sp_entropy_H', 'dyn_sampen', 'net_consensus_mean',
        'station_synchronization', 'phase_locking_value', 'H_total_power'
    ]
    key_metrics = [m for m in key_metrics if m in feat_cols]

    # --- Figure 1: Average trajectory for key metrics ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Pre-Event Trajectory: Key Metrics', fontsize=14, fontweight='bold')

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx // 3, idx % 3]

        # Aggregate across all events per day_offset
        day_means = defaultdict(list)
        for ev_id, traj in event_trajectories.items():
            dv = traj['day_values']
            if metric in dv.columns:
                for day_off in dv.index:
                    day_means[day_off].append(dv.loc[day_off, metric])

        if not day_means:
            continue

        days = sorted(day_means.keys())
        means = [np.mean(day_means[d]) for d in days]
        stds = [np.std(day_means[d]) for d in days]

        ax.plot(days, means, 'b-o', markersize=3, linewidth=1.5, label='Mean')
        ax.fill_between(days, np.array(means)-np.array(stds), np.array(means)+np.array(stds),
                        alpha=0.2, color='blue')
        ax.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Event')
        ax.set_xlabel('Days before event')
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_fig(fig, fig_dir / 'p1_trajectory_key_metrics.png')

    # --- Figure 2: Trend bar chart ---
    fig, ax = plt.subplots(figsize=(14, 8))

    # Sort by abs Spearman r
    sig_trends = trend_df[trend_df['spearman_p'] < 0.05].sort_values('spearman_r', key=abs, ascending=True)
    if len(sig_trends) > 30:
        sig_trends = sig_trends.tail(30)

    colors = ['green' if d == 'decreases_near_event' else 'red' if d == 'increases_near_event' else 'gray'
              for d in sig_trends['direction']]

    ax.barh(sig_trends['feature'], sig_trends['spearman_r'], color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.set_xlabel('Spearman r (days_to_event vs feature)')
    ax.set_title('Monotonic Trends: Green=Quiescence Signal, Red=Chaos Signal', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    save_fig(fig, fig_dir / 'p2_monotonic_trends.png')

    # --- Figure 3: Effect sizes ---
    fig, ax = plt.subplots(figsize=(14, 8))

    top_effects = effect_df.head(25).sort_values('cohens_d')
    colors = ['green' if d == 'lower_in_event' else 'red' if d == 'higher_in_event' else 'gray'
              for d in top_effects['direction']]

    ax.barh(top_effects['feature'], top_effects['cohens_d'], color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.axvline(x=-0.5, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Cohen's d (event - control)")
    ax.set_title('Effect Sizes: Event vs Control Windows', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    save_fig(fig, fig_dir / 'p3_effect_sizes.png')

    # --- Figure 4: Category quiescence score ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 4a: Trend direction by category
    cat_data = []
    for cat_name, cat_feats in FEATURE_CATEGORIES.items():
        cat_trends = trend_df[trend_df['feature'].isin(cat_feats) & (trend_df['spearman_p'] < 0.05)]
        n_qui = (cat_trends['direction'] == 'decreases_near_event').sum()
        n_cha = (cat_trends['direction'] == 'increases_near_event').sum()
        cat_data.append({'category': cat_name, 'quiescence': n_qui, 'chaos': n_cha})

    cat_df = pd.DataFrame(cat_data)
    x = range(len(cat_df))
    w = 0.35
    axes[0].bar([i-w/2 for i in x], cat_df['quiescence'], w, label='Quiescence', color='green', alpha=0.7)
    axes[0].bar([i+w/2 for i in x], cat_df['chaos'], w, label='Chaos', color='red', alpha=0.7)
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(cat_df['category'], rotation=45, ha='right')
    axes[0].set_ylabel('Number of significant features')
    axes[0].set_title('Trend Direction by Feature Category')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # 4b: Effect direction by category
    cat_eff = []
    for cat_name, cat_feats in FEATURE_CATEGORIES.items():
        cat_effects = effect_df[effect_df['feature'].isin(cat_feats) & (effect_df['abs_cohens_d'] > 0.2)]
        n_lower = (cat_effects['direction'] == 'lower_in_event').sum()
        n_higher = (cat_effects['direction'] == 'higher_in_event').sum()
        cat_eff.append({'category': cat_name, 'quiescence': n_lower, 'chaos': n_higher})

    cat_eff_df = pd.DataFrame(cat_eff)
    axes[1].bar([i-w/2 for i in x], cat_eff_df['quiescence'], w, label='Quiescence', color='green', alpha=0.7)
    axes[1].bar([i+w/2 for i in x], cat_eff_df['chaos'], w, label='Chaos', color='red', alpha=0.7)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(cat_eff_df['category'], rotation=45, ha='right')
    axes[1].set_ylabel('Number of features')
    axes[1].set_title('Effect Direction by Feature Category')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_fig(fig, fig_dir / 'p4_category_scores.png')

    # --- Figure 5: Station consistency heatmap ---
    fig, ax = plt.subplots(figsize=(10, 8))

    key_metrics_plot = [m for m in [
        'sp_entropy_H', 'sp_entropy_D', 'dyn_sampen',
        'net_consensus_mean', 'station_synchronization', 'network_R',
        'phase_locking_value', 'H_total_power', 'burst_count',
        'pol_coherence'
    ] if m in feat_cols]

    # Build heatmap: rows=features, cols=stations, values=spearman r
    daily_plot = daily.copy()
    daily_plot['days_to_event'] = -daily_plot['day_offset']

    heat_data = []
    for fc in key_metrics_plot:
        row = []
        for stn in EFFECTIVE_STATIONS:
            stn_data = daily_plot[daily_plot['station'] == stn]
            x = stn_data['days_to_event'].values
            y = stn_data[fc].values
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 20:
                row.append(0)
            else:
                sp_r, _ = spearmanr(x[mask], y[mask])
                row.append(sp_r)
        heat_data.append(row)

    heat_df = pd.DataFrame(heat_data, index=key_metrics_plot, columns=EFFECTIVE_STATIONS)
    sns.heatmap(heat_df, annot=True, fmt='.3f', cmap='RdYlGn_r', center=0,
                ax=ax, linewidths=0.5, vmin=-0.3, vmax=0.3)
    ax.set_title('Station Consistency: Spearman r (days_to_event vs feature)\nGreen=near quiescence, Red=near chaos',
                 fontsize=12, fontweight='bold')

    plt.tight_layout()
    save_fig(fig, fig_dir / 'p5_station_consistency.png')

    print(f"  Generated 5 figures")


# ============================================================================
# FINAL VERDICT
# ============================================================================

def generate_final_verdict(physics_result, trend_df, effect_df, consistency_scores):
    """Generate MAGNITU_V43_FINAL_VERDICT.md"""
    print("\n[Final] Generating verdict...")

    report = []
    report.append("# MAGNITU V4.3 — FINAL VERDICT\n")
    report.append(f"## {physics_result['verdict']}")
    report.append(f"**Confidence: {physics_result['confidence']:.1f}%**\n")

    report.append("---\n")

    report.append("## Evidence Summary\n")
    report.append(f"| Evidence Type | Quiescence (H2) | Chaos (H1) |")
    report.append(f"|---------------|-----------------|------------|")
    report.append(f"| Monotonic trends | {physics_result['total_qui']} | {physics_result['total_cha']} |")
    report.append(f"| **Quiescence ratio** | **{physics_result['qui_ratio']*100:.1f}%** | **{physics_result['cha_ratio']*100:.1f}%** |\n")

    # Success criteria
    report.append("## Success Criteria\n")

    # Trend consistency
    n_sig = len(trend_df[trend_df['spearman_p'] < 0.05])
    trend_consistency = n_sig / max(len(trend_df), 1)
    report.append(f"- Trend significance rate: {n_sig}/{len(trend_df)} = {trend_consistency*100:.1f}% {'✅' if trend_consistency > 0.7 else '❌'}")

    # Station consistency
    n_consist = sum(1 for v in consistency_scores.values() if v['consistency'] >= 0.75)
    station_consistency = n_consist / max(len(consistency_scores), 1)
    report.append(f"- Station consistency: {n_consist}/{len(consistency_scores)} = {station_consistency*100:.1f}% {'✅' if station_consistency > 0.7 else '❌'}")

    # Effect size
    n_large = len(effect_df[effect_df['abs_cohens_d'] > 0.5])
    report.append(f"- Large effect sizes (|d|>0.5): {n_large} {'✅' if n_large > 5 else '❌'}")

    n_medium = len(effect_df[effect_df['abs_cohens_d'] > 0.2])
    report.append(f"- Medium+ effect sizes (|d|>0.2): {n_medium} {'✅' if n_medium > 10 else '❌'}")

    # Consistent direction
    n_directional = len(trend_df[(trend_df['spearman_p'] < 0.05) & (trend_df['direction'] != 'no_trend')])
    report.append(f"- Directional trends (p<0.05): {n_directional} {'✅' if n_directional > 10 else '❌'}")

    report.append("\n---\n")

    report.append("## Recommendation\n")
    if physics_result['verdict'].startswith('B'):
        report.append("### PROCEED TO MAGNITU V5: Pre-Seismic Quiescence Detector\n")
        report.append("Evidence supports quiescence precursor hypothesis.")
        report.append("Recommended architecture:\n")
        report.append("1. Quiescence State Classifier (not magnitude regressor)")
        report.append("2. Feature selection: coherence metrics + entropy metrics")
        report.append("3. Binary classifier: quiescent vs normal state")
        report.append("4. Warning system: alert when coherence exceeds threshold")
        report.append("5. Probability-based magnitude risk (not direct regression)")
    elif physics_result['verdict'].startswith('A'):
        report.append("### PROCEED TO CHAOTIC PRECURSOR MODEL\n")
        report.append("Evidence supports chaotic precursor hypothesis.")
        report.append("Recommended architecture:\n")
        report.append("1. Entropy-based anomaly detector")
        report.append("2. Monitor for entropy spikes before events")
    else:
        report.append("### NO STRONG EVIDENCE FOR EITHER HYPOTHESIS\n")
        report.append("Consider:")
        report.append("1. Longer time baselines needed")
        report.append("2. Additional stations")
        report.append("3. Multi-scale temporal analysis")
        report.append("4. Different feature engineering approaches")

    report.append("\n---\n")
    report.append(f"*Generated by MAGNITU V4.3 Pre-Seismic Quiescence Hypothesis Audit*")

    report_text = "\n".join(report)
    return report_text


# ============================================================================
# MAIN
# ============================================================================

def main():
    t0 = time.time()
    print("=" * 70)
    print("MAGNITU V4.3 — PRE-SEISMIC QUIESCENCE HYPOTHESIS AUDIT")
    print("=" * 70)
    print(f"Root: {ROOT}")
    print(f"Output: {OUT_DIR}")
    print(f"Pre-event window: {PRE_EVENT_DAYS} days")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    features, feat_cols = load_features()
    catalog = load_catalog()

    # Phase A: Trajectory extraction
    traj_df = extract_pre_event_trajectories(features, catalog, feat_cols)
    daily = compute_daily_trajectories(traj_df, feat_cols)
    event_trajectories = build_trajectory_matrix(daily, feat_cols)

    traj_report, trajectory_stats = generate_trajectory_report(event_trajectories, feat_cols)
    with open(OUT_DIR / 'PRE_EVENT_TRAJECTORIES.md', 'w', encoding='utf-8') as f:
        f.write(traj_report)
    print(f"  Saved PRE_EVENT_TRAJECTORIES.md")

    # Phase B: Monotonic trends
    trend_df = compute_monotonic_trends(daily, feat_cols)
    trend_report = generate_trend_report(trend_df)
    with open(OUT_DIR / 'MONOTONIC_TRENDS_SUMMARY.md', 'w', encoding='utf-8') as f:
        f.write(trend_report)
    print(f"  Saved MONOTONIC_TRENDS.csv + summary")

    # Phase C: Event stacking
    stack_report, bin_results = event_stacking(daily, feat_cols)
    with open(OUT_DIR / 'STACKED_EVENT_ANALYSIS.md', 'w', encoding='utf-8') as f:
        f.write(stack_report)
    print(f"  Saved STACKED_EVENT_ANALYSIS.md")

    # Phase D: Control comparison
    effect_df, features_with_tte = control_comparison(features, catalog, feat_cols)
    ctrl_report = generate_control_report(effect_df)
    with open(OUT_DIR / 'QUIESCENCE_EFFECT_SIZE.md', 'w', encoding='utf-8') as f:
        f.write(ctrl_report)
    print(f"  Saved QUIESCENCE_EFFECT_SIZE.md")

    # Phase E: Station consistency
    station_report, consistency_scores = station_consistency(daily, feat_cols)
    with open(OUT_DIR / 'STATION_CONSISTENCY.md', 'w', encoding='utf-8') as f:
        f.write(station_report)
    print(f"  Saved STATION_CONSISTENCY.md")

    # Phase F: Physics hypothesis test
    physics_result, physics_score = physics_hypothesis_test(trend_df, effect_df, consistency_scores)
    with open(OUT_DIR / 'PHYSICS_HYPOTHESIS_TEST.md', 'w', encoding='utf-8') as f:
        f.write(physics_result)
    print(f"  Saved PHYSICS_HYPOTHESIS_TEST.md")

    # Figures
    generate_figures(event_trajectories, daily, trend_df, effect_df, feat_cols)

    # Final verdict
    verdict = generate_final_verdict(physics_score, trend_df, effect_df, consistency_scores)
    with open(OUT_DIR / 'MAGNITU_V43_FINAL_VERDICT.md', 'w', encoding='utf-8') as f:
        f.write(verdict)
    print(f"  Saved MAGNITU_V43_FINAL_VERDICT.md")

    # Metadata
    metadata = {
        'verdict': physics_score['verdict'],
        'confidence': physics_score['confidence'],
        'qui_ratio': physics_score['qui_ratio'],
        'cha_ratio': physics_score['cha_ratio'],
        'total_qui': physics_score['total_qui'],
        'total_cha': physics_score['total_cha'],
        'n_features': len(feat_cols),
        'n_events': len(catalog),
        'pre_event_days': PRE_EVENT_DAYS,
        'n_trend_sig': int((trend_df['spearman_p'] < 0.05).sum()),
        'n_large_effect': int((effect_df['abs_cohens_d'] > 0.5).sum()),
        'elapsed_sec': time.time() - t0,
    }
    with open(OUT_DIR / 'v43_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 70)
    print(f"V4.3 COMPLETE — {time.time()-t0:.1f}s")
    print(f"VERDICT: {physics_score['verdict']}")
    print(f"CONFIDENCE: {physics_score['confidence']:.1f}%")
    print(f"Quiescence ratio: {physics_score['qui_ratio']*100:.1f}%")
    print("=" * 70)


if __name__ == '__main__':
    main()
