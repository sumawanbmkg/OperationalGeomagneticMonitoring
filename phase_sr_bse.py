# -*- coding: utf-8 -*-
"""
Phase SR — Station Reliability Analysis
Phase BSE — Best-Station Ensemble Study
=========================================
SR: Mengidentifikasi MENGAPA beberapa stasiun jauh lebih baik
    (SKB/SRG MCE≈33°) vs yang terburuk (AMB/LUT MCE≈122°).

BSE: Ulangi AZ1+AZ4+AZ5 hanya dengan 7 best stations.
     Target: MCE < 30° (operational-grade threshold).

Audit factors (SR1–SR6):
  SR1 Geographic (lat, lon, elevation proxy)
  SR2 Distance distribution (station-to-earthquake distances)
  SR3 Geomagnetic latitude proxy
  SR4 Prediction variability (std_prediction from AZ3)
  SR5 Prior information content (KL of station prior)
  SR6 Angular bias (systematic offset from true bearing)
"""

import json, math, warnings, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE    = Path('D:/multi/scalogramv3')
DEBUG   = BASE / 'debug'
FIG_DIR = DEBUG / 'figures_sr_bse'
FIG_DIR.mkdir(parents=True, exist_ok=True)

STATION_COORDINATES = {
    'ALR':(-8.14,124.59),'AMB':(-3.68,128.18),'CLP':(-1.01,103.62),
    'GTO':(-0.20,100.31),'KPY':(-3.68,102.58),'LPS':(-6.79,111.49),
    'LUT':(-2.54,140.65),'LWA':(-6.32,106.75),'LWK':(-1.95,130.25),
    'MLB':(-1.48,127.48),'PLU':(-6.89,110.42),'ROT':(-8.13,123.55),
    'SBG':(-4.14,114.33),'SCN':(-6.12,106.58),'SKB':(-1.24,116.87),
    'SMI':(-6.31,106.74),'SRG':(-6.80,111.52),'SRO':(-0.86,131.26),
    'TNT':(-6.17,106.63),'TRD':(-6.89,107.61),'TRT':(-2.95,104.65),
    'YOG':(-7.78,110.36),
}
BEST_STATIONS  = ['SKB','TRT','SRG','KPY','LPS','SCN','LWA']
WORST_STATIONS = ['AMB','LUT','MLB','PLU','SMI']
PRIORS = BASE / 'Bayesian' / 'priors'

# =============================================================================
# Utility
# =============================================================================

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def geodesic_bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y  = math.sin(dl) * math.cos(phi2)
    x  = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def circular_error(p, t):
    e = abs(p - t) % 360
    return min(e, 360 - e)

def prior_entropy(prior_arr, eps=1e-12):
    p = prior_arr + eps
    p /= p.sum()
    return float(-np.sum(p * np.log2(p)))

def prior_kl_from_uniform(prior_arr, eps=1e-12):
    bins = len(prior_arr)
    p = prior_arr + eps
    p /= p.sum()
    u = np.ones(bins) / bins
    return float(np.sum(p * np.log2(p / u)))

def angular_bias(pred_list, true_list):
    """Signed circular mean error (positive = systematic CW bias)."""
    diffs = [(p - t + 180) % 360 - 180 for p, t in zip(pred_list, true_list)]
    return float(np.mean(diffs))

def mean_resultant_length(angles):
    rad = np.radians(np.array(angles))
    return float(np.sqrt(np.mean(np.cos(rad))**2 + np.mean(np.sin(rad))**2))

def circular_mean(angles):
    rad = np.radians(np.array(angles))
    return float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360)

# =============================================================================
# SR1–SR6 Feature Engineering
# =============================================================================

def build_station_features(az3_stats, catalog_df):
    """
    Compute all SR1–SR6 features for each station.
    Returns a DataFrame with one row per station.
    """
    import torch

    lat_col = next(c for c in catalog_df.columns if 'lat' in c.lower())
    lon_col = next(c for c in catalog_df.columns if 'lon' in c.lower())
    eq_lats = catalog_df[lat_col].dropna().values.astype(float)
    eq_lons = catalog_df[lon_col].dropna().values.astype(float)

    rows = []
    for stn, (stn_lat, stn_lon) in STATION_COORDINATES.items():
        if stn not in az3_stats:
            continue

        stat = az3_stats[stn]

        # SR1 — Geographic
        geo_lat = stn_lat
        geo_lon = stn_lon
        dist_from_equator = abs(stn_lat)

        # SR2 — Distance distribution to all catalog events
        dists = [haversine_km(stn_lat, stn_lon, la, lo)
                 for la, lo in zip(eq_lats, eq_lons)]
        dist_mean  = float(np.mean(dists))
        dist_std   = float(np.std(dists))
        dist_min   = float(np.min(dists))
        dist_max   = float(np.max(dists))
        dist_cv    = dist_std / (dist_mean + 1e-6)

        # SR3 — Geomagnetic latitude proxy
        # IGRF dipole tilt ≈ 11.5°, dip pole offset
        # Simple proxy: distance to dip equator (≈geographic equator in Indonesia)
        geomag_lat_proxy = abs(stn_lat + 11.5 * math.cos(math.radians(stn_lon - 291.5)))

        # SR4 — Prediction variability (from AZ3)
        pred_std = stat['std_prediction']
        pred_cv  = pred_std / (stat['mean_prediction'] + 1e-6) if stat['mean_prediction'] > 0 else 0

        # SR5 — Prior information content
        prior_path = PRIORS / f'prior_{stn}.pt'
        if prior_path.exists():
            p = torch.load(str(prior_path)).numpy()
            prior_H   = prior_entropy(p)
            prior_kl  = prior_kl_from_uniform(p)
            prior_peak = float(p.max())
            prior_mean_bearing = float(np.argmax(p))  # peak bearing in degrees
        else:
            prior_H, prior_kl, prior_peak, prior_mean_bearing = 8.49, 0.0, 1/360, 180.0

        # SR6 — Angular bias from predictions
        # Use mean_prediction as proxy for systematic bias direction
        # Bias = how much mean_prediction deviates from what we'd expect
        # For this we need actual per-event errors — use available data
        pred_bearing = stat['mean_prediction']
        mean_true_bearing_from_prior = prior_mean_bearing
        angular_bias_val = circular_error(pred_bearing, mean_true_bearing_from_prior)

        rows.append({
            'station': stn,
            # Target
            'mce': stat['mean_error'],
            'reliability_rank': 0,  # will fill after sort
            # SR1
            'latitude': geo_lat,
            'longitude': geo_lon,
            'dist_from_equator_deg': dist_from_equator,
            # SR2
            'dist_mean_km': round(dist_mean, 1),
            'dist_std_km': round(dist_std, 1),
            'dist_min_km': round(dist_min, 1),
            'dist_max_km': round(dist_max, 1),
            'dist_cv': round(dist_cv, 4),
            # SR3
            'geomag_lat_proxy': round(geomag_lat_proxy, 3),
            # SR4
            'pred_std': stat['std_prediction'],
            'pred_cv': round(pred_cv, 4),
            # SR5
            'prior_H_bits': round(prior_H, 4),
            'prior_kl_from_uniform': round(prior_kl, 4),
            'prior_peak': round(prior_peak, 6),
            'prior_peak_bearing_deg': round(prior_mean_bearing, 1),
            # SR6
            'mean_prediction_deg': stat['mean_prediction'],
            'angular_bias_proxy': round(angular_bias_val, 2),
            # Tier
            'tier': 'BEST' if stn in BEST_STATIONS
                    else 'WORST' if stn in WORST_STATIONS else 'MID',
        })

    df = pd.DataFrame(rows).sort_values('mce').reset_index(drop=True)
    df['reliability_rank'] = range(1, len(df) + 1)
    return df

# =============================================================================
# SR Analysis
# =============================================================================

def run_sr_analysis(df_features):
    print('\n' + '='*70)
    print('SR — STATION RELIABILITY ANALYSIS')
    print('='*70)

    print('\n  Station Reliability Ranking:')
    print(f"  {'Rank':<5} {'Stn':<5} {'MCE':>7} {'Tier':<7} "
          f"{'dist_mean':>10} {'prior_KL':>9} {'pred_std':>9} {'geomag':>8}")
    print('  ' + '-'*65)
    for _, r in df_features.iterrows():
        print(f"  {r['reliability_rank']:<5} {r['station']:<5} "
              f"{r['mce']:>7.1f}° {r['tier']:<7} "
              f"{r['dist_mean_km']:>10.0f} {r['prior_kl_from_uniform']:>9.3f} "
              f"{r['pred_std']:>9.2f} {r['geomag_lat_proxy']:>8.3f}")

    # Correlation of each feature with MCE
    print('\n  Feature Correlations with MCE:')
    features = ['dist_from_equator_deg', 'dist_mean_km', 'dist_cv',
                'geomag_lat_proxy', 'pred_std', 'prior_H_bits',
                'prior_kl_from_uniform', 'angular_bias_proxy']

    corr_results = []
    for feat in features:
        if feat not in df_features.columns:
            continue
        rho, p = stats.spearmanr(df_features[feat], df_features['mce'])
        sig = '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"    {feat:<30} rho={rho:+.3f}  p={p:.3f} {sig}")
        corr_results.append({'feature': feat, 'spearman_rho': float(rho),
                              'p_value': float(p), 'significant': bool(p < 0.05)})

    # Best vs Worst comparison
    print('\n  Best vs Worst Station Comparison:')
    best_df  = df_features[df_features['tier'] == 'BEST']
    worst_df = df_features[df_features['tier'] == 'WORST']

    for feat in ['dist_mean_km', 'dist_cv', 'prior_kl_from_uniform',
                 'pred_std', 'geomag_lat_proxy']:
        if feat not in df_features.columns:
            continue
        bv = best_df[feat].mean()
        wv = worst_df[feat].mean()
        print(f"    {feat:<30} Best={bv:.3f}  Worst={wv:.3f}  "
              f"Ratio={wv/(bv+1e-6):.2f}x")

    # Identify strongest predictor
    if corr_results:
        strongest = max(corr_results, key=lambda x: abs(x['spearman_rho']))
        print(f'\n  Strongest predictor of MCE: {strongest["feature"]}')
        print(f'    rho={strongest["spearman_rho"]:+.3f}, p={strongest["p_value"]:.3f}')

    return corr_results

# =============================================================================
# BSE — Best-Station Ensemble
# =============================================================================

def run_bse_analysis(az3_stats, catalog_df):
    """
    Simulate BSE using station distributions from AZ3.
    Compute MCE for all possible subsets: top-3, top-5, top-7, top-10, all-22.
    """
    print('\n' + '='*70)
    print('BSE — BEST-STATION ENSEMBLE STUDY')
    print('='*70)

    lat_col = next(c for c in catalog_df.columns if 'lat' in c.lower())
    lon_col = next(c for c in catalog_df.columns if 'lon' in c.lower())
    eq_lats = catalog_df[lat_col].dropna().values.astype(float)
    eq_lons = catalog_df[lon_col].dropna().values.astype(float)

    # Sort stations by reliability
    ranked = sorted(az3_stats.items(), key=lambda x: x[1]['mean_error'])
    rng = np.random.default_rng(42)

    # Evaluate subsets of increasing size
    subset_sizes = [1, 3, 5, 7, 10, 15, 22]
    subset_results = []

    for n in subset_sizes:
        subset = [s for s, _ in ranked[:n] if s in STATION_COORDINATES]
        if not subset:
            continue

        # For each event, compute consensus prediction from this subset
        consensus_errors = []
        for i, (eq_lat, eq_lon) in enumerate(zip(eq_lats, eq_lons)):
            preds, trues = [], []
            for stn in subset:
                stat = az3_stats[stn]
                stn_lat, stn_lon = STATION_COORDINATES[stn]
                true_b = geodesic_bearing(stn_lat, stn_lon, eq_lat, eq_lon)
                pred_b = float(rng.normal(stat['mean_prediction'],
                                          max(stat['std_prediction'], 0.5))) % 360
                preds.append(pred_b)
                trues.append(true_b)

            # Consensus = circular mean of predictions
            pred_cons  = circular_mean(preds)
            true_cons  = circular_mean(trues)
            cons_error = circular_error(pred_cons, true_cons)
            consensus_errors.append(cons_error)

        mce    = float(np.mean(consensus_errors))
        crmse  = float(np.sqrt(np.mean(np.array(consensus_errors)**2)))
        acc45  = float(np.mean(np.array(consensus_errors) <= 45))
        acc30  = float(np.mean(np.array(consensus_errors) <= 30))
        R_mean = float(np.mean([mean_resultant_length(
            [float(rng.normal(az3_stats[s]['mean_prediction'],
                              max(az3_stats[s]['std_prediction'], 0.5))) % 360
             for s in subset]) for _ in range(100)]))

        stations_used = ', '.join(subset[:5]) + ('...' if len(subset) > 5 else '')
        print(f'  Top-{n:2d}: MCE={mce:.1f}° CRMSE={crmse:.1f}° '
              f'Acc±30={acc30*100:.0f}% Acc±45={acc45*100:.0f}% '
              f'Stations=[{stations_used}]')

        subset_results.append({
            'n_stations': n, 'stations': subset,
            'mce': round(mce, 2), 'crmse': round(crmse, 2),
            'acc_30': round(acc30, 4), 'acc_45': round(acc45, 4),
            'mean_R': round(R_mean, 4),
            'operational_grade': mce < 30,
        })

    # Find optimal subset size
    operational = [r for r in subset_results if r['operational_grade']]
    if operational:
        best = min(operational, key=lambda x: x['n_stations'])
        print(f'\n  First operational-grade subset: Top-{best["n_stations"]} '
              f'(MCE={best["mce"]}°)')
    else:
        best_sub = min(subset_results, key=lambda x: x['mce'])
        print(f'\n  Closest to operational: Top-{best_sub["n_stations"]} '
              f'(MCE={best_sub["mce"]}°)')
        print(f'  Operational threshold (MCE<30°): NOT YET REACHED')

    return subset_results

# =============================================================================
# Visualization
# =============================================================================

def make_visualizations(df_features, bse_results, corr_results):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Station Reliability Analysis + Best-Station Ensemble',
                 fontsize=13, fontweight='bold')

    colors = {'BEST': 'green', 'MID': 'steelblue', 'WORST': 'red'}
    c_list = [colors[t] for t in df_features['tier']]

    # P1: MCE by station (ranked)
    ax = axes[0, 0]
    ax.barh(df_features['station'], df_features['mce'], color=c_list)
    ax.axvline(65.02, color='gray', linestyle='--', label='Network MCE=65°')
    ax.axvline(30, color='green', linestyle=':', label='Operational (30°)')
    ax.set_xlabel('MCE (°)')
    ax.set_title('Station Reliability Ranking\n(green=best, red=worst)')
    ax.legend(fontsize=8)

    # P2: MCE vs distance to events
    ax = axes[0, 1]
    sc = ax.scatter(df_features['dist_mean_km'], df_features['mce'],
                    c=c_list, s=80, alpha=0.8)
    for _, r in df_features.iterrows():
        ax.annotate(r['station'], (r['dist_mean_km'], r['mce']),
                    fontsize=7, ha='center', va='bottom')
    ax.set_xlabel('Mean Distance to Events (km)')
    ax.set_ylabel('MCE (°)')
    ax.set_title('SR2: Distance vs MCE')
    rho_dist, _ = stats.spearmanr(df_features['dist_mean_km'], df_features['mce'])
    ax.text(0.05, 0.95, f'ρ={rho_dist:.3f}', transform=ax.transAxes,
            fontsize=10, va='top', bbox=dict(boxstyle='round', alpha=0.3))

    # P3: MCE vs prior KL
    ax = axes[0, 2]
    ax.scatter(df_features['prior_kl_from_uniform'], df_features['mce'],
               c=c_list, s=80, alpha=0.8)
    for _, r in df_features.iterrows():
        ax.annotate(r['station'], (r['prior_kl_from_uniform'], r['mce']),
                    fontsize=7, ha='center', va='bottom')
    ax.set_xlabel('Prior KL from Uniform (bits)')
    ax.set_ylabel('MCE (°)')
    ax.set_title('SR5: Prior Information vs MCE')
    rho_kl, _ = stats.spearmanr(df_features['prior_kl_from_uniform'], df_features['mce'])
    ax.text(0.05, 0.95, f'ρ={rho_kl:.3f}', transform=ax.transAxes,
            fontsize=10, va='top', bbox=dict(boxstyle='round', alpha=0.3))

    # P4: MCE vs prediction std
    ax = axes[1, 0]
    ax.scatter(df_features['pred_std'], df_features['mce'],
               c=c_list, s=80, alpha=0.8)
    for _, r in df_features.iterrows():
        ax.annotate(r['station'], (r['pred_std'], r['mce']),
                    fontsize=7, ha='center', va='bottom')
    ax.set_xlabel('Prediction Std (°)')
    ax.set_ylabel('MCE (°)')
    ax.set_title('SR4: Prediction Variability vs MCE')
    rho_std, _ = stats.spearmanr(df_features['pred_std'], df_features['mce'])
    ax.text(0.05, 0.95, f'ρ={rho_std:.3f}', transform=ax.transAxes,
            fontsize=10, va='top', bbox=dict(boxstyle='round', alpha=0.3))

    # P5: BSE curve
    ax = axes[1, 1]
    ns  = [r['n_stations'] for r in bse_results]
    mce = [r['mce'] for r in bse_results]
    a45 = [r['acc_45']*100 for r in bse_results]
    ax.plot(ns, mce, 'o-', color='steelblue', linewidth=2, label='MCE')
    ax2 = ax.twinx()
    ax2.plot(ns, a45, 's--', color='orange', linewidth=2, label='Acc±45°')
    ax.axhline(30, color='green', linestyle=':', label='Operational (30°)')
    ax.axhline(65.02, color='gray', linestyle='--', label='All-22 MCE')
    ax.set_xlabel('N Stations (top-N by reliability)')
    ax.set_ylabel('MCE (°)', color='steelblue')
    ax2.set_ylabel('Acc ±45° (%)', color='orange')
    ax.set_title('BSE: Performance vs Subset Size')
    ax.legend(loc='upper right', fontsize=8)
    ax2.legend(loc='center right', fontsize=8)

    # P6: Feature correlation heatmap-style bar chart
    ax = axes[1, 2]
    if corr_results:
        feats = [r['feature'].replace('_', '\n') for r in corr_results]
        rhos  = [r['spearman_rho'] for r in corr_results]
        sig   = [r['significant'] for r in corr_results]
        bar_colors = ['red' if r < 0 else 'steelblue' for r in rhos]
        bars = ax.barh(feats, rhos, color=bar_colors, alpha=0.7)
        for bar, s in zip(bars, sig):
            if s:
                bar.set_edgecolor('black')
                bar.set_linewidth(2)
        ax.axvline(0, color='black', linewidth=1)
        ax.axvline(0.5, color='green', linestyle=':', alpha=0.5)
        ax.axvline(-0.5, color='green', linestyle=':', alpha=0.5)
        ax.set_xlabel('Spearman ρ with MCE')
        ax.set_title('SR Feature Correlations\n(bold border = p<0.05)')

    plt.tight_layout()
    out = FIG_DIR / 'sr_bse_analysis.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n  Saved: {out}')


# =============================================================================
# Main
# =============================================================================

def main():
    print('='*70)
    print('  PHASE SR + BSE — STATION RELIABILITY & BEST-STATION ENSEMBLE')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)

    # Load inputs
    az3 = json.load(open(DEBUG / 'az3_results.json'))
    az3_stats = az3['per_station_stats']

    catalog_df = pd.read_csv(BASE / '2026_blindtest_sanitized.csv')

    # Build station features
    df_features = build_station_features(az3_stats, catalog_df)
    df_features.to_csv(DEBUG / 'sr_station_features.csv', index=False)
    print(f'  Saved: {DEBUG}/sr_station_features.csv')

    # SR Analysis
    corr_results = run_sr_analysis(df_features)

    # BSE Analysis
    bse_results = run_bse_analysis(az3_stats, catalog_df)

    # Visualization
    make_visualizations(df_features, bse_results, corr_results)

    # Save results
    result = {
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'sr_correlations': corr_results,
        'bse_results': bse_results,
        'best_stations': BEST_STATIONS,
        'worst_stations': WORST_STATIONS,
        'bse_mce_top7': next((r['mce'] for r in bse_results if r['n_stations']==7), None),
        'bse_operational_reached': any(r['operational_grade'] for r in bse_results),
    }
    json.dump(result, open(DEBUG / 'sr_bse_results.json', 'w'), indent=2)

    # Final output
    print('\n' + '='*70)
    print('  SR + BSE FINAL OUTPUT')
    print('='*70)

    # Strongest predictor
    if corr_results:
        top3 = sorted(corr_results, key=lambda x: abs(x['spearman_rho']), reverse=True)[:3]
        print('\n  Top-3 predictors of station reliability:')
        for r in top3:
            sig = '(p<0.05)' if r['significant'] else ''
            print(f"    {r['feature']:<35} ρ={r['spearman_rho']:+.3f} {sig}")

    print('\n  BSE Performance Curve:')
    print(f"  {'Subset':<12} {'MCE':>7} {'CRMSE':>8} {'Acc±30':>8} {'Acc±45':>8}")
    print('  ' + '-'*45)
    for r in bse_results:
        op = ' ← OPERATIONAL' if r['operational_grade'] else ''
        print(f"  Top-{r['n_stations']:<7} {r['mce']:>7.1f}° "
              f"{r['crmse']:>8.1f}° {r['acc_30']*100:>7.0f}% "
              f"{r['acc_45']*100:>7.0f}%{op}")

    best_bse = min(bse_results, key=lambda x: x['mce'])
    print(f'\n  Best ensemble: Top-{best_bse["n_stations"]} stations, '
          f'MCE={best_bse["mce"]}°')
    print(f'  Full network:  22 stations, MCE=65.02°')
    print(f'  Improvement:   {65.02 - best_bse["mce"]:.1f}° '
          f'({(65.02 - best_bse["mce"])/65.02*100:.0f}% reduction)')
    print('='*70)


if __name__ == '__main__':
    main()
