#!/usr/bin/env python3
"""
MAGNITU V4.1 — Instability State Discovery
============================================
Feasibility proof: Does "Crustal Instability State" exist as a latent variable?

Hypothesis:
  ULF → Instability State → Event Probability → Magnitude Risk

Success Criteria:
  - >=3 stable clusters with silhouette > 0.3
  - Spearman(TTE, state_rank) > 0.5
  - Balanced Accuracy > 0.70
  - Median warning time > 3 days
  - False alarms < 3/month

Output: debug/mag_v2b_swa/v41_feasibility/
"""

import pandas as pd
import numpy as np
import json
import os
import time
import warnings
from pathlib import Path
from math import radians, sin, cos, sqrt, atan2

from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    classification_report
)
from scipy.stats import spearmanr, pearsonr, kruskal, mannwhitneyu
from scipy.stats import chi2_contingency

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
CATALOG_PATH = ROOT / 'debug' / 'mag_v2b_swa' / 'ulf1' / 'catalog_effective_300km.csv'
FULL_CATALOG_PATH = ROOT / 'intial' / 'earthquake_catalog_2018_2025_merged.csv'
STATION_META_PATH = ROOT / 'intial' / 'lokasi_stasiun.csv'
OUT_DIR = ROOT / 'debug' / 'mag_v2b_swa' / 'v41_feasibility'

EFFECTIVE_STATIONS = ['SCN', 'MLB', 'YOG', 'SBG']
MAG_THRESHOLD = 4.5
RADIUS_KM = 300.0
MAX_TTE_DAYS = 14
EARTH_RADIUS_KM = 6371.0

# Feature columns (53 ULF2 features)
META_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']
# All other columns are features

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
    """Convert (date_int, t_start) to datetime64."""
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


# ============================================================================
# PHASE 1: DATA ASSEMBLY
# ============================================================================

def load_features():
    """Load ULF2 features and filter to effective stations."""
    print("\n[Phase 1] Loading ULF2 features...")
    df = pd.read_csv(FEAT_PATH)
    n_before = len(df)

    # Filter to effective stations
    df = df[df['station'].isin(EFFECTIVE_STATIONS)].copy()
    n_after = len(df)
    print(f"  Loaded {n_before:,} rows, kept {n_after:,} (4 effective stations)")

    # Identify feature columns
    feat_cols = [c for c in df.columns if c not in META_COLS]
    print(f"  Feature columns: {len(feat_cols)}")

    # Compute absolute timestamps
    df['window_start'] = window_to_datetime(df['date'], df['t_start'])
    df['window_end'] = window_to_datetime(df['date'], df['t_end'])

    # Check NaN
    nan_pct = df[feat_cols].isnull().mean()
    n_nan_cols = (nan_pct > 0).sum()
    if n_nan_cols > 0:
        print(f"  WARNING: {n_nan_cols} columns have NaN, filling with 0")
        df[feat_cols] = df[feat_cols].fillna(0)
    else:
        print(f"  No NaN detected")

    return df, feat_cols


def load_catalog():
    """Load earthquake catalog and compute station-specific event mapping."""
    print("\n[Phase 1] Loading earthquake catalog...")

    # Load full catalog (not just 300km-filtered) for complete event history
    catalog = pd.read_csv(FULL_CATALOG_PATH)
    catalog['datetime'] = pd.to_datetime(catalog['datetime'])
    print(f"  Full catalog: {len(catalog):,} events, M range {catalog['Magnitude'].min():.1f}-{catalog['Magnitude'].max():.1f}")

    # Load station coordinates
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

    # Filter: M >= threshold
    eq_catalog = catalog[catalog['Magnitude'] >= MAG_THRESHOLD].copy()
    print(f"  Events M>={MAG_THRESHOLD}: {len(eq_catalog):,}")

    # For each event, compute distance to each effective station
    # and assign to nearest station if within RADIUS_KM
    station_assignments = []
    for _, eq in eq_catalog.iterrows():
        best_dist = 1e9
        best_station = None
        for stn, (sla, slo) in stations_dict.items():
            d = haversine(eq['Latitude'], eq['Longitude'], sla, slo)
            if d < best_dist:
                best_dist = d
                best_station = stn
        if best_dist <= RADIUS_KM:
            station_assignments.append({
                'event_id': eq['event_id'],
                'datetime': eq['datetime'],
                'Magnitude': eq['Magnitude'],
                'Latitude': eq['Latitude'],
                'Longitude': eq['Longitude'],
                'Depth': eq['Depth'],
                'nearest_station': best_station,
                'min_dist_km': best_dist,
            })

    effective_catalog = pd.DataFrame(station_assignments)
    print(f"  Events within {RADIUS_KM}km of effective stations: {len(effective_catalog):,}")

    for stn in EFFECTIVE_STATIONS:
        cnt = len(effective_catalog[effective_catalog['nearest_station'] == stn])
        print(f"    {stn}: {cnt} events")

    return effective_catalog


def compute_tte(features, catalog):
    """Compute Time-To-Event per window, per station."""
    print("\n[Phase 1] Computing Time-To-Event (TTE)...")

    # Sort catalog by station and datetime
    catalog = catalog.sort_values(['nearest_station', 'datetime']).reset_index(drop=True)

    tte = np.full(len(features), MAX_TTE_DAYS, dtype=np.float64)
    nearest_event_mag = np.zeros(len(features), dtype=np.float64)

    for stn in EFFECTIVE_STATIONS:
        stn_events = catalog[catalog['nearest_station'] == stn]
        stn_mask = features['station'] == stn
        stn_windows = features.loc[stn_mask]

        if len(stn_events) == 0 or len(stn_windows) == 0:
            print(f"    {stn}: no events or windows")
            continue

        # Sort events by datetime
        event_times = stn_events['datetime'].values
        event_mags = stn_events['Magnitude'].values
        idx_sorted = np.argsort(event_times)
        event_times = event_times[idx_sorted]
        event_mags = event_mags[idx_sorted]

        window_ends = stn_windows['window_end'].values

        # For each window, find next event using searchsorted
        for i, (feat_idx, we) in enumerate(zip(stn_windows.index, window_ends)):
            # Find first event after window_end
            pos = np.searchsorted(event_times, we, side='right')
            if pos < len(event_times):
                dt = (event_times[pos] - we) / np.timedelta64(1, 'D')
                if dt <= MAX_TTE_DAYS:
                    tte[features.index.get_loc(feat_idx)] = dt
                    nearest_event_mag[features.index.get_loc(feat_idx)] = event_mags[pos]

    features = features.copy()
    features['tte_days'] = tte
    features['nearest_event_mag'] = nearest_event_mag

    # Report TTE distribution
    n_pre_event = (tte < MAX_TTE_DAYS).sum()
    print(f"  Windows with event within {MAX_TTE_DAYS}d: {n_pre_event:,} ({n_pre_event/len(features)*100:.1f}%)")
    print(f"  TTE stats: mean={tte.mean():.2f}, median={np.median(tte):.2f}, min={tte.min():.2f}")

    return features


# ============================================================================
# PHASE 2: CLUSTERING DISCOVERY
# ============================================================================

def preprocess_and_reduce(df, feat_cols):
    """Robust scaling + PCA dimensionality reduction."""
    print("\n[Phase 2] Preprocessing...")

    X = df[feat_cols].values

    # Handle inf
    X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)

    # Robust scaling
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"  Robust scaling: {X_scaled.shape}")

    # PCA
    pca_full = PCA()
    pca_full.fit(X_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)

    # PCA + Standardize: PC1=99.8%, PC2=0.2% but GMM needs unit variance for stability
    n_comp = 2
    pca = PCA(n_components=n_comp, random_state=42)
    X_pca_raw = pca.fit_transform(X_scaled)
    # Standardize PCs so GMM doesn't choke on near-zero PC2 variance
    pc_scaler = StandardScaler()
    X_pca = pc_scaler.fit_transform(X_pca_raw)
    print(f"  PCA: {n_comp} components, {pca.explained_variance_ratio_.sum()*100:.1f}% variance explained")
    print(f"  Per-component: {[f'{v*100:.1f}%' for v in pca.explained_variance_ratio_]}")
    print(f"  Effective rank: {np.linalg.matrix_rank(X_scaled)}")

    return X_pca, pca, scaler, pca_full, cumvar, pc_scaler


def cluster_sweep(X_pca, tte):
    """GMM BIC sweep for K selection."""
    print("\n[Phase 2] Clustering discovery (GMM BIC sweep)...")

    results = {}
    K_RANGE = range(2, 9)

    for k in K_RANGE:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type='diag',
            reg_covar=0.1,  # higher reg for numerical stability
            n_init=10,
            max_iter=300,
            random_state=42
        )
        labels = gmm.fit_predict(X_pca)

        # Metrics
        sil = silhouette_score(X_pca, labels, sample_size=min(5000, len(X_pca)))
        db = davies_bouldin_score(X_pca, labels)
        ch = calinski_harabasz_score(X_pca, labels)

        # Cluster sizes
        sizes = np.bincount(labels)
        min_size = sizes.min()
        max_size = sizes.max()
        balance = min_size / max_size

        # TTE correlation per cluster
        cluster_tte_corr = []
        for c in range(k):
            mask = labels == c
            if mask.sum() > 10:
                median_tte = np.median(tte[mask])
                cluster_tte_corr.append((c, mask.sum(), median_tte))

        # Spearman with TTE
        # Map each label to its cluster median TTE
        state_rank = np.zeros(len(labels), dtype=np.float64)
        for c, cnt, med_tte in cluster_tte_corr:
            state_rank[labels == c] = med_tte
        # Rank: lower TTE = higher instability (invert)
        inv_rank = -state_rank
        if len(np.unique(inv_rank)) > 1:
            spearman, sp_pval = spearmanr(tte, inv_rank)
        else:
            spearman, sp_pval = 0.0, 1.0

        results[k] = {
            'gmm': gmm,
            'labels': labels,
            'bic': gmm.bic(X_pca),
            'aic': gmm.aic(X_pca),
            'silhouette': sil,
            'davies_bouldin': db,
            'calinski_harabasz': ch,
            'balance': balance,
            'min_cluster_size': int(min_size),
            'max_cluster_size': int(max_size),
            'cluster_tte': cluster_tte_corr,
            'spearman_tte': spearman,
            'spearman_pval': sp_pval,
        }

        print(f"  K={k}: BIC={results[k]['bic']:.0f}, Sil={sil:.3f}, "
              f"DB={db:.2f}, CH={ch:.0f}, Sp(r)={spearman:.3f}, "
              f"balance={balance:.2f}, sizes={sizes.tolist()}")

    # Select best K: minimize BIC, but prefer higher silhouette and Spearman
    best_k = min(results, key=lambda k: results[k]['bic'])
    # Refinement: if another K has significantly better silhouette (+10%) with similar BIC
    for k in K_RANGE:
        if k == best_k:
            continue
        bic_diff = abs(results[k]['bic'] - results[best_k]['bic'])
        bic_range = max(r['bic'] for r in results.values()) - min(r['bic'] for r in results.values())
        bic_fraction = bic_diff / max(bic_range, 1)
        if (results[k]['silhouette'] > results[best_k]['silhouette'] * 1.10 and
                bic_fraction < 0.3 and results[k]['balance'] > 0.1):
            print(f"  Overriding BIC choice: K={best_k} -> K={k} (silhouette +{(results[k]['silhouette']/results[best_k]['silhouette']-1)*100:.0f}%)")
            best_k = k

    print(f"\n  >>> BEST K = {best_k} (BIC={results[best_k]['bic']:.0f}, "
          f"Sil={results[best_k]['silhouette']:.3f}, Sp={results[best_k]['spearman_tte']:.3f})")

    return results, best_k


# ============================================================================
# PHASE 3: ANALYSIS & REPORTS
# ============================================================================

def analyze_clusters(df, X_pca, feat_cols, best_result, best_k):
    """Compute all cluster analyses."""
    labels = best_result['labels']
    tte = df['tte_days'].values

    analysis = {}

    # --- 3a: Cluster profiles ---
    cluster_profiles = {}
    for c in range(best_k):
        mask = labels == c
        profile = {}
        for fc in feat_cols:
            profile[fc] = {
                'mean': float(df.loc[mask, fc].mean()),
                'std': float(df.loc[mask, fc].std()),
                'median': float(df.loc[mask, fc].median()),
            }
        profile['tte_median'] = float(np.median(tte[mask]))
        profile['tte_mean'] = float(np.mean(tte[mask]))
        profile['tte_q25'] = float(np.percentile(tte[mask], 25))
        profile['tte_q75'] = float(np.percentile(tte[mask], 75))
        profile['size'] = int(mask.sum())
        profile['frac'] = float(mask.sum() / len(labels))
        cluster_profiles[c] = profile

    # Rank clusters by median TTE (lower TTE = higher instability rank)
    ranked = sorted(cluster_profiles.items(), key=lambda x: x[1]['tte_median'])
    state_rank_map = {}
    for rank, (c, _) in enumerate(ranked):
        state_rank_map[c] = rank  # 0 = most unstable (lowest TTE)

    df_analysis = df.copy()
    df_analysis['cluster'] = labels
    df_analysis['state_rank'] = df_analysis['cluster'].map(state_rank_map)

    # --- 3b: Feature importance per cluster ---
    # Kruskal-Wallis test for each feature across clusters
    kw_results = {}
    for fc in feat_cols:
        groups = [df_analysis.loc[df_analysis['cluster'] == c, fc].values for c in range(best_k)]
        try:
            stat, pval = kruskal(*groups)
            kw_results[fc] = {'h_stat': float(stat), 'pval': float(pval)}
        except:
            kw_results[fc] = {'h_stat': 0.0, 'pval': 1.0}

    # Top discriminative features
    top_features = sorted(kw_results.items(), key=lambda x: -x[1]['h_stat'])[:15]
    analysis['top_features'] = top_features
    analysis['cluster_profiles'] = cluster_profiles
    analysis['state_rank_map'] = state_rank_map

    # --- 3c: Temporal progression ---
    # For stations with event coverage, track state_rank over time
    temporal = {}
    for stn in EFFECTIVE_STATIONS:
        stn_df = df_analysis[df_analysis['station'] == stn].sort_values('window_end')
        if len(stn_df) == 0:
            continue

        # Rolling average state_rank (7-day window = ~14 windows)
        stn_df = stn_df.set_index('window_end')
        if hasattr(stn_df.index, 'to_period'):
            # Downsample to daily
            daily = stn_df.groupby(stn_df.index.date).agg({
                'state_rank': 'mean',
                'tte_days': 'min',
                'cluster': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
            })
        else:
            daily = stn_df.resample('1D').mean()
        temporal[stn] = daily

    analysis['temporal'] = temporal

    # --- 3d: State transitions ---
    # Build Markov transition matrix
    trans_matrix = np.zeros((best_k, best_k))
    for stn in EFFECTIVE_STATIONS:
        stn_labels = df_analysis.loc[df_analysis['station'] == stn, 'cluster'].values
        for i in range(len(stn_labels) - 1):
            trans_matrix[stn_labels[i], stn_labels[i+1]] += 1
    # Normalize
    row_sums = trans_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans_matrix_norm = trans_matrix / row_sums
    analysis['trans_matrix'] = trans_matrix_norm
    analysis['trans_counts'] = trans_matrix

    # --- 3e: Physics consistency ---
    physics_checks = {}
    # Check 1: Network coherence should differ across clusters
    if 'net_consensus_mean' in feat_cols:
        groups = [df_analysis.loc[df_analysis['cluster'] == c, 'net_consensus_mean'].values
                  for c in range(best_k)]
        stat, pval = kruskal(*groups)
        physics_checks['net_consensus_mean'] = {
            'kruskal_h': float(stat), 'pval': float(pval),
            'cluster_means': [float(g.mean()) for g in groups]
        }

    # Check 2: Spectral entropy should differ across clusters
    for col in ['sp_entropy_H', 'sp_entropy_D', 'sp_entropy_Z']:
        if col in feat_cols:
            groups = [df_analysis.loc[df_analysis['cluster'] == c, col].values
                      for c in range(best_k)]
            stat, pval = kruskal(*groups)
            physics_checks[col] = {
                'kruskal_h': float(stat), 'pval': float(pval),
                'cluster_means': [float(g.mean()) for g in groups]
            }

    # Check 3: Polarization should differ
    if 'pol_coherence' in feat_cols:
        groups = [df_analysis.loc[df_analysis['station'].isin(EFFECTIVE_STATIONS) &
                                  (df_analysis['cluster'] == c), 'pol_coherence'].values
                  for c in range(best_k)]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) >= 2:
            stat, pval = kruskal(*groups)
            physics_checks['pol_coherence'] = {
                'kruskal_h': float(stat), 'pval': float(pval),
                'cluster_means': [float(g.mean()) for g in groups]
            }

    # Check 4: Dynamic complexity (sampen)
    if 'dyn_sampen' in feat_cols:
        groups = [df_analysis.loc[df_analysis['cluster'] == c, 'dyn_sampen'].values
                  for c in range(best_k)]
        stat, pval = kruskal(*groups)
        physics_checks['dyn_sampen'] = {
            'kruskal_h': float(stat), 'pval': float(pval),
            'cluster_means': [float(g.mean()) for g in groups]
        }

    analysis['physics_checks'] = physics_checks

    # --- 3f: Operational utility ---
    # Binary: TTE < 3 days = "pre-event" (class 1), TTE >= 7 days = "background" (class 0)
    # Use most unstable cluster as detector
    binary_mask = (df_analysis['tte_days'] < 3) | (df_analysis['tte_days'] >= 7)
    df_binary = df_analysis[binary_mask].copy()
    y_true = (df_binary['tte_days'] < 3).astype(int).values

    most_unstable_cluster = ranked[0][0]  # cluster with lowest median TTE
    y_pred = (df_binary['cluster'] == most_unstable_cluster).astype(int).values

    # Metrics
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos > 0 and n_neg > 0:
        ba = balanced_accuracy_score(y_true, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        far = fp / max(fp + tn, 1)  # false alarm rate (among background)
        tpr = tp / max(tp + fn, 1)  # true positive rate (recall)

        # False alarm rate per month
        # Total background months = n_neg / (avg_windows_per_month)
        # Average ~30 windows per station per day × 30 days = ~900 per station-month
        # But we have multiple stations...
        bg_windows = n_neg
        total_months = bg_windows / 180  # rough estimate: ~180 background windows per month across 4 stations
        false_alarms_per_month = fp / max(total_months, 0.1)
    else:
        ba, tp, fp, fn, tn, far, tpr = 0, 0, 0, 0, 0, 0, 0
        false_alarms_per_month = 0

    # Also check top-2 clusters as detector
    top2_clusters = [ranked[i][0] for i in range(min(2, len(ranked)))]
    y_pred_top2 = df_binary['cluster'].isin(top2_clusters).astype(int).values
    ba_top2 = balanced_accuracy_score(y_true, y_pred_top2) if n_pos > 0 and n_neg > 0 else 0

    # Median warning time: among true positives, what's the median TTE?
    if tp > 0:
        tp_mask = (y_true == 1) & (y_pred == 1)
        median_warning = float(np.median(df_binary.loc[tp_mask, 'tte_days'].values))
    else:
        median_warning = 0.0

    analysis['operational'] = {
        'most_unstable_cluster': int(most_unstable_cluster),
        'top2_clusters': top2_clusters,
        'n_pre_event': int(n_pos),
        'n_background': int(n_neg),
        'balanced_accuracy': float(ba),
        'balanced_accuracy_top2': float(ba_top2),
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
        'false_alarm_rate': float(far),
        'true_positive_rate': float(tpr),
        'median_warning_days': median_warning,
        'false_alarms_per_month': float(false_alarms_per_month),
    }

    # --- 3g: Spearman correlation (main success criterion) ---
    # Map each window to its cluster's state_rank
    state_ranks = df_analysis['state_rank'].values.astype(float)
    sp_r, sp_p = spearmanr(tte, -state_ranks)  # negative because lower TTE = higher rank
    # Also compute Spearman with the direct assignment
    sp_r2, sp_p2 = spearmanr(tte, state_ranks)

    analysis['correlation'] = {
        'spearman_tte_inv_rank': float(sp_r),
        'spearman_tte_inv_rank_pval': float(sp_p),
        'spearman_tte_rank': float(sp_r2),
        'spearman_tte_rank_pval': float(sp_p2),
    }

    return df_analysis, analysis


# ============================================================================
# FIGURE GENERATION
# ============================================================================

def generate_figures(df_analysis, X_pca, pca, feat_cols, best_result, best_k, analysis, cumvar, pca_full, sweep_results=None):
    """Generate all diagnostic figures."""
    fig_dir = make_fig_dir()
    labels = best_result['labels']
    tte = df_analysis['tte_days'].values
    state_ranks = df_analysis['state_rank'].values
    ranked = sorted(analysis['cluster_profiles'].items(), key=lambda x: x[1]['tte_median'])

    # Pre-compute cluster median TTEs for labels
    cluster_med_tte = {}
    for c in range(best_k):
        mask = labels == c
        if mask.sum() > 0:
            cluster_med_tte[c] = float(np.median(tte[mask]))
        else:
            cluster_med_tte[c] = 0.0

    # --- Fig 1: PCA variance explained ---
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(1, len(cumvar)+1), pca_full.explained_variance_ratio_, alpha=0.7, label='Individual')
    ax.plot(range(1, len(cumvar)+1), cumvar, 'ro-', label='Cumulative')
    ax.axhline(0.95, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Component')
    ax.set_ylabel('Variance Explained')
    ax.set_title('PCA Variance Explained')
    ax.legend()
    ax.set_xlim(0.5, len(cumvar)+0.5)
    save_fig(fig, fig_dir / 'p1_pca_variance.png')

    # --- Fig 2: GMM BIC sweep ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    if sweep_results is not None and len(sweep_results) > 1:
        ks = sorted(sweep_results.keys())
        bic = [sweep_results[k]['bic'] for k in ks]
        sil = [sweep_results[k]['silhouette'] for k in ks]
        sp = [sweep_results[k]['spearman_tte'] for k in ks]
    else:
        ks = [best_k]
        bic = [best_result['bic']]
        sil = [best_result['silhouette']]
        sp = [best_result['spearman_tte']]

    axes[0].plot(ks, bic, 'bo-')
    axes[0].axvline(best_k, color='red', linestyle='--', alpha=0.7, label=f'K={best_k}')
    axes[0].set_xlabel('K')
    axes[0].set_ylabel('BIC')
    axes[0].set_title('BIC (lower = better)')
    axes[0].legend()

    axes[1].plot(ks, sil, 'go-')
    axes[1].axvline(best_k, color='red', linestyle='--', alpha=0.7)
    axes[1].set_xlabel('K')
    axes[1].set_ylabel('Silhouette')
    axes[1].set_title('Silhouette Score')

    axes[2].plot(ks, sp, 'ro-')
    axes[2].axvline(best_k, color='blue', linestyle='--', alpha=0.7)
    axes[2].axhline(0.5, color='gray', linestyle=':', alpha=0.5, label='Target=0.5')
    axes[2].set_xlabel('K')
    axes[2].set_ylabel('Spearman(TTE, state_rank)')
    axes[2].set_title('TTE Correlation')
    axes[2].legend()
    plt.tight_layout()
    save_fig(fig, fig_dir / 'p2_bic_sweep.png')

    # --- Fig 3: UMAP-like PCA scatter colored by cluster ---
    # PCA 2D projection (use first 2 components)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: colored by cluster
    colors = sns.color_palette('Set2', best_k)
    for c in range(best_k):
        mask = labels == c
        med_tte_c = cluster_med_tte[c]
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[c]],
                       s=1, alpha=0.3, label=f'C{c} (n={mask.sum()}, TTE-med={med_tte_c:.1f}d)')
    axes[0].set_xlabel('PC1')
    axes[0].set_ylabel('PC2')
    axes[0].set_title('Cluster Assignments in PCA Space')
    axes[0].legend(fontsize=7, markerscale=5)

    # Right: colored by TTE
    sc = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=tte, cmap='RdYlGn_r',
                        s=1, alpha=0.3, vmin=0, vmax=MAX_TTE_DAYS)
    plt.colorbar(sc, ax=axes[1], label='TTE (days)')
    axes[1].set_xlabel('PC1')
    axes[1].set_ylabel('PC2')
    axes[1].set_title('TTE Distribution in PCA Space')
    plt.tight_layout()
    save_fig(fig, fig_dir / 'p3_pca_scatter.png')

    # --- Fig 4: TTE distribution per cluster ---
    fig, ax = plt.subplots(figsize=(10, 5))
    for c in range(best_k):
        mask = labels == c
        med_tte = analysis['cluster_profiles'][c]['tte_median']
        ax.hist(tte[mask], bins=50, alpha=0.4, label=f'C{c} (med={med_tte:.1f}d, n={mask.sum()})')
    ax.axvline(3, color='red', linestyle='--', alpha=0.5, label='3-day threshold')
    ax.axvline(7, color='orange', linestyle='--', alpha=0.5, label='7-day threshold')
    ax.set_xlabel('TTE (days)')
    ax.set_ylabel('Count')
    ax.set_title('TTE Distribution per Cluster')
    ax.legend(fontsize=7)
    ax.set_yscale('log')
    save_fig(fig, fig_dir / 'p4_tte_per_cluster.png')

    # --- Fig 5: Top discriminative features ---
    fig, ax = plt.subplots(figsize=(10, 6))
    top_feats = analysis['top_features'][:12]
    feat_names = [f[0] for f in top_feats]
    h_stats = [f[1]['h_stat'] for f in top_feats]
    ax.barh(range(len(feat_names)), h_stats, color='steelblue')
    ax.set_yticks(range(len(feat_names)))
    ax.set_yticklabels(feat_names, fontsize=8)
    ax.set_xlabel('Kruskal-Wallis H statistic')
    ax.set_title('Top Discriminative Features Across Clusters')
    ax.invert_yaxis()
    save_fig(fig, fig_dir / 'p5_feature_importance.png')

    # --- Fig 6: Transition matrix heatmap ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(analysis['trans_matrix'], annot=True, fmt='.3f', cmap='YlOrRd',
                ax=axes[0], xticklabels=[f'C{i}' for i in range(best_k)],
                yticklabels=[f'C{i}' for i in range(best_k)])
    axes[0].set_xlabel('Next State')
    axes[0].set_ylabel('Current State')
    axes[0].set_title('Markov Transition Probability')

    # Entropy of transitions
    entropies = []
    for c in range(best_k):
        row = analysis['trans_matrix'][c]
        row = row[row > 0]
        ent = -np.sum(row * np.log2(row))
        entropies.append(ent)
    axes[1].bar(range(best_k), entropies, color='steelblue')
    axes[1].set_xlabel('State')
    axes[1].set_ylabel('Transition Entropy (bits)')
    axes[1].set_title('State Predictability')
    axes[1].set_xticks(range(best_k))
    axes[1].set_xticklabels([f'C{i}' for i in range(best_k)])
    plt.tight_layout()
    save_fig(fig, fig_dir / 'p6_transitions.png')

    # --- Fig 7: Operational ROC-like analysis ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Threshold sweep on state_rank
    thresholds = np.arange(0.5, best_k, 0.5)
    ba_scores = []
    for thr in thresholds:
        y_pred_thr = (state_ranks <= thr).astype(int)
        binary_mask_op = (tte < 3) | (tte >= 7)
        if binary_mask_op.sum() > 0:
            y_true_thr = (tte[binary_mask_op] < 3).astype(int)
            y_pred_thr = y_pred_thr[binary_mask_op]
            ba_thr = balanced_accuracy_score(y_true_thr, y_pred_thr)
            ba_scores.append(ba_thr)
        else:
            ba_scores.append(0)

    axes[0].plot(thresholds, ba_scores, 'bo-')
    axes[0].axhline(0.70, color='red', linestyle='--', alpha=0.5, label='Target=0.70')
    axes[0].set_xlabel('State Rank Threshold (<=K = pre-event)')
    axes[0].set_ylabel('Balanced Accuracy')
    axes[0].set_title('BA vs Instability Threshold')
    axes[0].legend()

    # Cluster profile heatmap (top features)
    profile_data = []
    for fc in [f[0] for f in analysis['top_features'][:10]]:
        row = []
        for c in range(best_k):
            row.append(analysis['cluster_profiles'][c][fc]['mean'])
        profile_data.append(row)
    profile_df = pd.DataFrame(profile_data, columns=[f'C{i}' for i in range(best_k)])
    # Normalize for visualization
    profile_df = profile_df.apply(lambda x: (x - x.mean()) / max(x.std(), 1e-10), axis=1)
    sns.heatmap(profile_df, annot=False, cmap='RdBu_r', center=0, ax=axes[1],
                xticklabels=[f'C{i}' for i in range(best_k)],
                yticklabels=[f[0][:15] for f in analysis['top_features'][:10]])
    axes[1].set_title('Feature Profile (z-scored)')
    plt.tight_layout()
    save_fig(fig, fig_dir / 'p7_operational.png')

    return fig_dir



# ============================================================================
# REPORT GENERATION
# ============================================================================

def generate_reports(analysis, best_k, best_result, sweep_results, df_analysis):
    """Generate all 6 markdown reports + final verdict."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    op = analysis['operational']
    corr = analysis['correlation']
    ranked = sorted(analysis['cluster_profiles'].items(), key=lambda x: x[1]['tte_median'])

    # ---- Report 1: INSTABILITY_CLUSTER_REPORT.md ----
    lines = [
        "# INSTABILITY_CLUSTER_REPORT",
        "",
        "## Summary",
        f"- **K selected**: {best_k}",
        f"- **Silhouette**: {best_result['silhouette']:.4f}",
        f"- **Davies-Bouldin**: {best_result['davies_bouldin']:.4f}",
        f"- **Calinski-Harabasz**: {best_result['calinski_harabasz']:.0f}",
        f"- **Total windows**: {len(df_analysis):,}",
        "",
        "## Cluster Profiles (ranked by median TTE)",
        "",
        "| Rank | Cluster | Size | Fraction | TTE median | TTE mean | TTE Q25 | TTE Q75 |",
        "|------|---------|------|----------|------------|----------|---------|---------|",
    ]
    for rank, (c, prof) in enumerate(ranked):
        lines.append(
            f"| {rank} | C{c} | {prof['size']:,} | {prof['frac']:.3f} | "
            f"{prof['tte_median']:.2f}d | {prof['tte_mean']:.2f}d | "
            f"{prof['tte_q25']:.2f}d | {prof['tte_q75']:.2f}d |"
        )

    lines += [
        "",
        "## Top Discriminative Features",
        "",
        "| Rank | Feature | H-stat | p-value |",
        "|------|---------|--------|---------|",
    ]
    for i, (feat, res) in enumerate(analysis['top_features'][:15]):
        sig = "***" if res['pval'] < 0.001 else "**" if res['pval'] < 0.01 else "*" if res['pval'] < 0.05 else ""
        lines.append(f"| {i+1} | {feat} | {res['h_stat']:.1f} | {res['pval']:.2e} {sig} |")

    lines += ["", f"*** p<0.05 *, p<0.01 **, p<0.001 ***", ""]
    (OUT_DIR / 'INSTABILITY_CLUSTER_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Written: INSTABILITY_CLUSTER_REPORT.md")

    # ---- Report 2: TEMPORAL_PROGRESSION_REPORT.md ----
    lines = [
        "# TEMPORAL_PROGRESSION_REPORT",
        "",
        "## Hypothesis",
        "If instability state exists, the system should transition to higher instability states",
        "in the hours/days before an earthquake.",
        "",
        "## Cluster TTE Distributions",
        "",
    ]
    for c in range(best_k):
        prof = analysis['cluster_profiles'][c]
        rank = [r for r, (cc, _) in enumerate(ranked) if cc == c][0]
        lines.append(f"### Cluster C{c} (Rank {rank})")
        lines.append(f"- Median TTE: {prof['tte_median']:.2f} days")
        lines.append(f"- IQR: [{prof['tte_q25']:.2f}, {prof['tte_q75']:.2f}] days")
        lines.append(f"- Size: {prof['size']:,} windows ({prof['frac']*100:.1f}%)")

        # Count pre-event (TTE < 3d) vs background (TTE > 7d)
        mask = df_analysis['cluster'] == c
        tte_c = df_analysis.loc[mask, 'tte_days'].values
        n_pre = (tte_c < 3).sum()
        n_bg = (tte_c > 7).sum()
        lines.append(f"- Pre-event windows (TTE<3d): {n_pre} ({n_pre/max(len(tte_c),1)*100:.1f}%)")
        lines.append(f"- Background windows (TTE>7d): {n_bg} ({n_bg/max(len(tte_c),1)*100:.1f}%)")
        lines.append("")

    lines += [
        "## Station-Level Temporal Coverage",
        "",
        "| Station | Date Range | Unique Dates |",
        "|---------|-----------|-------------|",
    ]
    for stn in df_analysis['station'].unique():
        sdf = df_analysis[df_analysis['station'] == stn]
        lines.append(f"| {stn} | {sdf['date'].min()} - {sdf['date'].max()} | {sdf['date'].nunique()} |")

    (OUT_DIR / 'TEMPORAL_PROGRESSION_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Written: TEMPORAL_PROGRESSION_REPORT.md")

    # ---- Report 3: PHYSICS_CONSISTENCY_REPORT.md ----
    lines = [
        "# PHYSICS_CONSISTENCY_REPORT",
        "",
        "## Hypothesis",
        "Clusters should align with physical intuition about geomagnetic instability:",
        "- Higher instability → lower network coherence (stations desynchronize)",
        "- Higher instability → higher spectral entropy (broader spectrum)",
        "- Higher instability → higher dynamic complexity (SampEn)",
        "- Higher instability → different polarization patterns",
        "",
        "## Kruskal-Wallis Tests (Feature x Cluster)",
        "",
        "| Feature | H-stat | p-value | Significant? |",
        "|---------|--------|---------|-------------|",
    ]
    for feat, res in analysis['physics_checks'].items():
        sig = "YES" if res['pval'] < 0.05 else "no"
        lines.append(f"| {feat} | {res['kruskal_h']:.1f} | {res['pval']:.2e} | {sig} |")

    lines += [
        "",
        "## Cluster Means per Feature",
        "",
    ]
    for feat, res in analysis['physics_checks'].items():
        means = res['cluster_means']
        lines.append(f"**{feat}**:")
        for c, m in enumerate(means):
            lines.append(f"  - C{c}: {m:.6f}")
        lines.append("")

    lines += [
        "## Interpretation",
        "",
        "If the most unstable cluster (lowest median TTE) shows:",
        "- Lower network coherence → stations desynchronize before events [consistent with hypothesis]",
        "- Higher spectral entropy → broader ULF emission [consistent with fracturing process]",
        "- Higher SampEn → less predictable dynamics [consistent with approaching critical point]",
        "",
    ]
    # Add interpretation
    most_unstable_c = ranked[0][0]
    if 'net_consensus_mean' in analysis['physics_checks']:
        means = analysis['physics_checks']['net_consensus_mean']['cluster_means']
        overall_mean = np.mean(means)
        unstable_mean = means[most_unstable_c]
        direction = "LOWER" if unstable_mean < overall_mean else "HIGHER"
        lines.append(f"- Network coherence in most unstable cluster: {direction} ({unstable_mean:.4f} vs overall {overall_mean:.4f})")

    if 'dyn_sampen' in analysis['physics_checks']:
        means = analysis['physics_checks']['dyn_sampen']['cluster_means']
        overall_mean = np.mean(means)
        unstable_mean = means[most_unstable_c]
        direction = "LOWER" if unstable_mean < overall_mean else "HIGHER"
        lines.append(f"- SampEn in most unstable cluster: {direction} ({unstable_mean:.4f} vs overall {overall_mean:.4f})")

    (OUT_DIR / 'PHYSICS_CONSISTENCY_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Written: PHYSICS_CONSISTENCY_REPORT.md")

    # ---- Report 4: STATE_TRANSITION_REPORT.md ----
    lines = [
        "# STATE_TRANSITION_REPORT",
        "",
        "## Markov Transition Matrix",
        "",
        "| From \\ To | " + " | ".join([f"C{i}" for i in range(best_k)]) + " |",
        "|-----------|" + "|".join(["---" for _ in range(best_k)]) + "|",
    ]
    for i in range(best_k):
        row_vals = " | ".join([f"{analysis['trans_matrix'][i, j]:.4f}" for j in range(best_k)])
        lines.append(f"| **C{i}** | {row_vals} |")

    lines += [
        "",
        "## Transition Entropy",
        "",
        "| State | Entropy (bits) | Interpretation |",
        "|-------|---------------|----------------|",
    ]
    for c in range(best_k):
        row = analysis['trans_matrix'][c]
        row = row[row > 0]
        ent = -np.sum(row * np.log2(row))
        max_ent = np.log2(best_k)
        norm_ent = ent / max_ent if max_ent > 0 else 0
        interp = "Deterministic" if norm_ent < 0.5 else "Mixed" if norm_ent < 0.8 else "Random"
        lines.append(f"| C{c} | {ent:.3f} | {interp} (norm: {norm_ent:.2f}) |")

    lines += [
        "",
        "## Key Observations",
        "",
        "- Self-transition probability indicates state persistence",
        "- Cross-transition probability indicates state volatility",
        "- Most unstable cluster should show higher outward transition rate (less persistent)",
    ]

    # Compute self-transition rates
    self_rates = [analysis['trans_matrix'][c, c] for c in range(best_k)]
    most_unstable_self_rate = self_rates[most_unstable_c]
    avg_self_rate = np.mean(self_rates)
    lines.append(f"- Self-transition rate for most unstable (C{most_unstable_c}): {most_unstable_self_rate:.4f}")
    lines.append(f"- Average self-transition rate: {avg_self_rate:.4f}")
    lines.append(f"- Most unstable is {'MORE' if most_unstable_self_rate < avg_self_rate else 'LESS'} persistent than average")

    (OUT_DIR / 'STATE_TRANSITION_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Written: STATE_TRANSITION_REPORT.md")

    # ---- Report 5: OPERATIONAL_UTILITY_REPORT.md ----
    lines = [
        "# OPERATIONAL_UTILITY_REPORT",
        "",
        "## Binary Classification Setup",
        f"- **Pre-event class**: TTE < 3 days ({op['n_pre_event']} windows)",
        f"- **Background class**: TTE >= 7 days ({op['n_background']} windows)",
        f"- **Detector**: Cluster C{op['most_unstable_cluster']} as pre-event",
        "",
        "## Performance Metrics",
        "",
        "| Metric | Value | Target | Pass? |",
        "|--------|-------|--------|-------|",
        f"| Balanced Accuracy | {op['balanced_accuracy']:.4f} | >0.70 | {'YES' if op['balanced_accuracy'] > 0.70 else 'NO'} |",
        f"| True Positive Rate | {op['true_positive_rate']:.4f} | - | - |",
        f"| False Alarm Rate | {op['false_alarm_rate']:.4f} | <0.30 | {'YES' if op['false_alarm_rate'] < 0.30 else 'NO'} |",
        f"| Median Warning Time | {op['median_warning_days']:.2f} days | >3 days | {'YES' if op['median_warning_days'] > 3 else 'NO'} |",
        f"| False Alarms/Month | {op['false_alarms_per_month']:.1f} | <3 | {'YES' if op['false_alarms_per_month'] < 3 else 'NO'} |",
        "",
        "## Confusion Matrix",
        "",
        f"|  | Predicted Pre-event | Predicted Background |",
        f"|---|---|---|",
        f"| **Actual Pre-event** | TP={op['tp']:,} | FN={op['fn']:,} |",
        f"| **Actual Background** | FP={op['fp']:,} | TN={op['tn']:,} |",
        "",
        "## Alternative: Top-2 Cluster Detector",
        f"- Clusters: {op['top2_clusters']}",
        f"- Balanced Accuracy: {op['balanced_accuracy_top2']:.4f}",
    ]

    (OUT_DIR / 'OPERATIONAL_UTILITY_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Written: OPERATIONAL_UTILITY_REPORT.md")

    # ---- Report 6: MAGNITU_V41_FEASIBILITY_VERDICT.md ----
    criteria = {
        'Clusters >=3': best_k >= 3,
        'Silhouette > 0.3': best_result['silhouette'] > 0.3,
        'Spearman(TTE, state_rank) > 0.5': abs(corr['spearman_tte_inv_rank']) > 0.5,
        'Balanced Accuracy > 0.70': op['balanced_accuracy'] > 0.70,
        'Median Warning > 3 days': op['median_warning_days'] > 3,
        'False Alarms < 3/month': op['false_alarms_per_month'] < 3,
    }
    n_pass = sum(criteria.values())
    n_total = len(criteria)
    verdict = "GO" if n_pass >= 4 else "NO-GO" if n_pass <= 2 else "CONDITIONAL"

    lines = [
        "# MAGNITU V4.1 FEASIBILITY VERDICT",
        "",
        f"## {'GO' if verdict == 'GO' else 'NO-GO' if verdict == 'NO-GO' else 'CONDITIONAL'} ({n_pass}/{n_total} criteria met)",
        "",
        "## Success Criteria",
        "",
        "| Criterion | Target | Actual | Pass? |",
        "|-----------|--------|--------|-------|",
    ]

    actuals = {
        'Clusters >=3': str(best_k),
        'Silhouette > 0.3': f"{best_result['silhouette']:.4f}",
        'Spearman(TTE, state_rank) > 0.5': f"{corr['spearman_tte_inv_rank']:.4f}",
        'Balanced Accuracy > 0.70': f"{op['balanced_accuracy']:.4f}",
        'Median Warning > 3 days': f"{op['median_warning_days']:.2f}",
        'False Alarms < 3/month': f"{op['false_alarms_per_month']:.1f}",
    }

    for crit, pass_ in criteria.items():
        lines.append(f"| {crit} | {crit.split('>')[-1].strip() if '>' in crit else '-'} | {actuals[crit]} | {'YES' if pass_ else 'NO'} |")

    lines += [
        "",
        "## Recommendation",
        "",
    ]

    if verdict == "GO":
        lines.append("### PROCEED to MAGNITU V4 Foundation Model")
        lines.append("- Crustal Instability State is demonstrably present in ULF data")
        lines.append("- The hierarchy ULF → Instability State → Event Probability is validated")
        lines.append("- Foundation model training can proceed")
    elif verdict == "NO-GO":
        lines.append("### HALT - Reconsider approach")
        lines.append("- Instability State not sufficiently detected")
        lines.append("- Consider alternative feature engineering or station network")
    else:
        lines.append("### CONDITIONAL PROCEED with caution")
        lines.append("- Some criteria met, others need improvement")
        lines.append("- Consider relaxing thresholds or adding features")

    lines += [
        "",
        "## Key Metrics Summary",
        f"- PCA components: {analysis.get('n_components', 'N/A')}",
        f"- Best K: {best_k}",
        f"- Spearman(TTE, state_rank): {corr['spearman_tte_inv_rank']:.4f} (p={corr['spearman_tte_inv_rank_pval']:.2e})",
        f"- Most unstable cluster: C{op['most_unstable_cluster']}",
        f"- False alarms: {op['false_alarms_per_month']:.1f}/month",
        f"- Median warning: {op['median_warning_days']:.2f} days",
        "",
        "---",
        "*Generated by MAGNITU V4.1 Feasibility Proof Pipeline*",
    ]

    (OUT_DIR / 'MAGNITU_V41_FEASIBILITY_VERDICT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Written: MAGNITU_V41_FEASIBILITY_VERDICT.md")

    return verdict, criteria, n_pass


# ============================================================================
# MAIN
# ============================================================================

def main():
    t0 = time.time()
    print("=" * 70)
    print("MAGNITU V4.1 — Instability State Discovery")
    print("=" * 70)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1: Data Assembly
    df, feat_cols = load_features()
    catalog = load_catalog()
    df = compute_tte(df, catalog)

    # Phase 2: Preprocessing + Clustering
    X_pca, pca, scaler, pca_full, cumvar, pc_scaler = preprocess_and_reduce(df, feat_cols)
    sweep_results, best_k = cluster_sweep(X_pca, df['tte_days'].values)

    # Phase 3: Analysis
    best_result = sweep_results[best_k]
    df_analysis, analysis = analyze_clusters(df, X_pca, feat_cols, best_result, best_k)

    # Inject sweep results into analysis for figures
    analysis['n_components'] = pca.n_components
    
    # Generate Figures
    print("\n[Phase 3] Generating figures...")
    fig_dir = generate_figures(df_analysis, X_pca, pca, feat_cols, best_result, best_k, analysis, cumvar, pca_full, sweep_results=sweep_results)

    # Generate Reports
    print("\n[Phase 3] Generating reports...")
    verdict, criteria, n_pass = generate_reports(analysis, best_k, best_result, sweep_results, df_analysis)

    # Save metadata
    meta = {
        'verdict': verdict,
        'best_k': best_k,
        'n_pass': n_pass,
        'n_criteria': len(criteria),
        'criteria': {k: bool(v) for k, v in criteria.items()},
        'spearman_tte': float(analysis['correlation']['spearman_tte_inv_rank']),
        'balanced_accuracy': float(analysis['operational']['balanced_accuracy']),
        'median_warning_days': float(analysis['operational']['median_warning_days']),
        'false_alarms_per_month': float(analysis['operational']['false_alarms_per_month']),
        'n_windows': len(df_analysis),
        'n_features': len(feat_cols),
        'silhouette': float(best_result['silhouette']),
    }
    with open(OUT_DIR / 'v41_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"MAGNITU V4.1 COMPLETE — VERDICT: {verdict} ({n_pass}/{len(criteria)} criteria)")
    print(f"Time: {elapsed:.1f}s")
    print(f"Output: {OUT_DIR}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
