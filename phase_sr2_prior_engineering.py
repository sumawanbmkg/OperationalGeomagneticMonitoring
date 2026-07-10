# -*- coding: utf-8 -*-
"""
Phase SR2 — Prior Engineering Study
=====================================
Tujuan: Membangun model kausal Station_MCE = f(prior_KL, dist_cv, catalog_density, ...)
        untuk menjawab MENGAPA SKB/TRT/SRG/KPY adalah yang terbaik.

SR2.1  Causal Feature Audit — mana yang paling menjelaskan MCE?
SR2.2  Geographic Clustering — apakah top stations memiliki pola spasial?
SR2.3  Catalog Density Analysis — apakah distribusi gempa berbeda per stasiun?
SR2.4  Prior Rehabilitation Feasibility — bisakah worst stations diperbaiki?
SR2.5  Station Performance Model — regresi multivariat MCE ~ features
"""

import json, math, warnings, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE    = Path('D:/multi/scalogramv3')
DEBUG   = BASE / 'debug'
FIG_DIR = DEBUG / 'figures_sr2'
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
BEST_STATIONS   = ['SKB','TRT','SRG','KPY']   # Top-4 operational
WORST_STATIONS  = ['AMB','MLB','LUT','PLU','SMI']
TOP7_STATIONS   = ['SKB','TRT','SRG','KPY','LPS','SCN','LWA']

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dphi = math.radians(lat2-lat1); dlam = math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlam/2)**2
    return 2*R*math.asin(math.sqrt(a))

def geodesic_bearing(lat1,lon1,lat2,lon2):
    phi1,phi2 = math.radians(lat1),math.radians(lat2)
    dl = math.radians(lon2-lon1)
    y  = math.sin(dl)*math.cos(phi2)
    x  = math.cos(phi1)*math.sin(phi2)-math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y,x))+360)%360

def circular_std(angles_deg):
    """Angular standard deviation in degrees."""
    rad = np.radians(np.array(angles_deg))
    R = np.sqrt(np.mean(np.cos(rad))**2 + np.mean(np.sin(rad))**2)
    return float(np.degrees(np.sqrt(-2*np.log(R+1e-12))))

def build_comprehensive_features(catalog_df, az3_stats):
    """Build all SR2 features for each station."""
    import torch
    PRIORS = BASE / 'Bayesian' / 'priors'

    lat_col = next(c for c in catalog_df.columns if 'lat' in c.lower())
    lon_col = next(c for c in catalog_df.columns if 'lon' in c.lower())
    mag_col = next((c for c in catalog_df.columns if c.lower().startswith('mag')), None)

    eq_lats = catalog_df[lat_col].dropna().values.astype(float)
    eq_lons = catalog_df[lon_col].dropna().values.astype(float)
    eq_mags = catalog_df[mag_col].dropna().values.astype(float) if mag_col else np.ones(len(eq_lats))*5.0

    rows = []
    for stn, (stn_lat, stn_lon) in STATION_COORDINATES.items():
        if stn not in az3_stats: continue
        stat = az3_stats[stn]

        # -- Distance features --
        dists = np.array([haversine_km(stn_lat, stn_lon, la, lo)
                          for la, lo in zip(eq_lats, eq_lons)])
        dist_mean = float(np.mean(dists))
        dist_std  = float(np.std(dists))
        dist_cv   = dist_std / (dist_mean + 1e-6)
        dist_min  = float(np.min(dists))
        dist_max  = float(np.max(dists))
        dist_q25  = float(np.percentile(dists, 25))
        dist_q75  = float(np.percentile(dists, 75))

        # -- Azimuth distribution features --
        bearings = np.array([geodesic_bearing(stn_lat, stn_lon, la, lo)
                              for la, lo in zip(eq_lats, eq_lons)])
        bear_std    = circular_std(bearings)
        bear_range  = float(np.percentile(bearings, 95) - np.percentile(bearings, 5))

        # -- Catalog density in proximity zones --
        n_near_500  = int(np.sum(dists < 500))
        n_near_1000 = int(np.sum(dists < 1000))
        n_near_2000 = int(np.sum(dists < 2000))
        frac_near   = n_near_1000 / len(dists)

        # -- Magnitude distribution --
        n_m5plus = int(np.sum(eq_mags >= 5.0))
        n_m6plus = int(np.sum(eq_mags >= 6.0))

        # -- Prior quality --
        pp = PRIORS / f'prior_{stn}.pt'
        if pp.exists():
            p = torch.load(str(pp)).numpy().astype(np.float64)
            eps = 1e-12; p = p + eps; p /= p.sum()
            u = np.ones(360)/360
            prior_kl  = float(np.sum(p * np.log2(p/u)))
            prior_H   = float(-np.sum(p * np.log2(p)))
            prior_peak = float(p.max())
            prior_peak_deg = float(np.argmax(p))
            prior_top90 = float(np.sum(np.sort(p)[-90:]))
            # Effective number of modes
            prior_gini = 1 - float(np.sum(p**2))
        else:
            prior_kl, prior_H, prior_peak = 0.0, 8.49, 1/360
            prior_peak_deg, prior_top90, prior_gini = 180.0, 0.25, 0.997

        # -- Alignment: prior peak vs mean true bearing --
        mean_bear = geodesic_bearing(stn_lat, stn_lon,
                                     float(np.mean(eq_lats)), float(np.mean(eq_lons)))
        prior_alignment = min(abs(prior_peak_deg - mean_bear) % 360,
                              360 - abs(prior_peak_deg - mean_bear) % 360)

        # -- Geographic context --
        # Distance to tectonic plate boundaries (approx for Indonesia)
        # Sunda trench approx: lat=-10..2, lon=100..120
        dist_to_trench_proxy = haversine_km(stn_lat, stn_lon, -5.0, 110.0)

        rows.append({
            'station': stn, 'mce': stat['mean_error'],
            'tier': 'BEST' if stn in BEST_STATIONS
                    else 'TOP7' if stn in TOP7_STATIONS
                    else 'WORST' if stn in WORST_STATIONS else 'MID',
            # Location
            'latitude': stn_lat, 'longitude': stn_lon,
            # Distance
            'dist_mean': dist_mean, 'dist_std': dist_std, 'dist_cv': dist_cv,
            'dist_min': dist_min, 'dist_max': dist_max,
            'dist_q25': dist_q25, 'dist_q75': dist_q75,
            # Azimuth distribution
            'bear_std': bear_std, 'bear_range': bear_range,
            # Catalog density
            'n_near_500': n_near_500, 'n_near_1000': n_near_1000,
            'n_near_2000': n_near_2000, 'frac_near_1000': frac_near,
            'n_m5plus': n_m5plus, 'n_m6plus': n_m6plus,
            # Prior quality
            'prior_kl': prior_kl, 'prior_H': prior_H, 'prior_peak': prior_peak,
            'prior_peak_deg': prior_peak_deg, 'prior_top90': prior_top90,
            'prior_gini': prior_gini, 'prior_alignment': prior_alignment,
            # Tectonic proxy
            'dist_to_trench': dist_to_trench_proxy,
        })

    return pd.DataFrame(rows).sort_values('mce').reset_index(drop=True)

def run_sr2_causal_audit(df):
    print('\n' + '='*70)
    print('SR2.1 — CAUSAL FEATURE AUDIT')
    print('='*70)

    candidates = ['dist_cv','dist_mean','frac_near_1000','bear_std',
                  'prior_kl','prior_H','prior_alignment','prior_top90',
                  'bear_range','dist_q25','dist_to_trench',
                  'n_near_1000','n_m5plus']

    corr_rows = []
    print(f'\n  {"Feature":<30} {"rho":>8} {"p":>8} {"sig"}')
    print('  ' + '-'*52)
    for feat in candidates:
        if feat not in df.columns: continue
        rho, p = stats.spearmanr(df[feat], df['mce'])
        sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ''
        print(f'  {feat:<30} {rho:>+8.4f} {p:>8.4f} {sig}')
        corr_rows.append({'feature':feat,'rho':float(rho),'p':float(p),
                          'significant':bool(p<0.05)})

    corr_rows.sort(key=lambda x: -abs(x['rho']))
    print(f'\n  Top-3 predictors:')
    for r in corr_rows[:3]:
        print(f'    {r["feature"]:<30} rho={r["rho"]:+.4f}  p={r["p"]:.4f}')

    return corr_rows


def run_sr2_performance_model(df, corr_rows):
    print('\n' + '='*70)
    print('SR2.5 — STATION PERFORMANCE MODEL')
    print('='*70)

    # Select top-5 significant or near-significant features
    top_feats = [r['feature'] for r in sorted(corr_rows, key=lambda x: -abs(x['rho']))[:5]
                 if r['feature'] in df.columns]
    print(f'  Features used: {top_feats}')

    X = df[top_feats].fillna(df[top_feats].mean()).values
    y = df['mce'].values

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    # OLS regression
    reg = LinearRegression().fit(X_sc, y)
    y_pred = reg.predict(X_sc)
    r2 = float(stats.pearsonr(y_pred, y)[0]**2)
    resid = y - y_pred

    print(f'\n  OLS R²: {r2:.4f}')
    print(f'  Coefficients:')
    for feat, coef in zip(top_feats, reg.coef_):
        print(f'    {feat:<30} β={coef:+.4f}')

    # Per-station fit
    print(f'\n  Station-level fit (actual vs predicted MCE):')
    df_fit = df[['station','mce','tier']].copy()
    df_fit['predicted_mce'] = y_pred
    df_fit['residual']       = resid
    for _, r in df_fit.iterrows():
        bar = '■' * int(abs(r['residual'])/5) if abs(r['residual']) >= 5 else '·'
        print(f'    {r["station"]:<5} actual={r["mce"]:>6.1f}°  '
              f'pred={r["predicted_mce"]:>6.1f}°  '
              f'resid={r["residual"]:>+6.1f}° {bar}')

    return r2, df_fit, top_feats


def run_sr2_geographic_clustering(df):
    print('\n' + '='*70)
    print('SR2.2 — GEOGRAPHIC CLUSTERING')
    print('='*70)

    print(f'\n  Top-4 (operational) geographic profile:')
    for stn in ['SKB','TRT','SRG','KPY']:
        r = df[df['station']==stn].iloc[0]
        print(f'    {stn}: lat={r["latitude"]:.2f}  lon={r["longitude"]:.2f}  '
              f'dist_cv={r["dist_cv"]:.3f}  prior_kl={r["prior_kl"]:.3f}  '
              f'prior_align={r["prior_alignment"]:.1f}°')

    print(f'\n  Worst-5 geographic profile:')
    for stn in ['AMB','MLB','LUT','PLU','SMI']:
        if stn not in df['station'].values: continue
        r = df[df['station']==stn].iloc[0]
        print(f'    {stn}: lat={r["latitude"]:.2f}  lon={r["longitude"]:.2f}  '
              f'dist_cv={r["dist_cv"]:.3f}  prior_kl={r["prior_kl"]:.3f}  '
              f'prior_align={r["prior_alignment"]:.1f}°')

    # Key differentiators
    top4  = df[df['station'].isin(['SKB','TRT','SRG','KPY'])]
    worst = df[df['station'].isin(['AMB','MLB','LUT','PLU','SMI'])]

    print(f'\n  Key Differentiators (Top-4 vs Worst-5):')
    for feat in ['dist_cv','prior_kl','prior_alignment','frac_near_1000','bear_std']:
        if feat not in df.columns: continue
        t4 = top4[feat].mean()
        ws = worst[feat].mean()
        ratio = ws/(t4+1e-6)
        direction = '↑ WORST higher' if ws > t4 else '↓ WORST lower'
        print(f'    {feat:<25} Top4={t4:.3f}  Worst={ws:.3f}  '
              f'Ratio={ratio:.2f}× {direction}')


def make_sr2_visualization(df, corr_rows, r2, df_fit, top_feats):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('SR2: Station Performance Model\n'
                 f'OLS R²={r2:.3f} | Top-4 operational = SKB, TRT, SRG, KPY',
                 fontsize=12, fontweight='bold')

    tiers = df['tier'].values
    tc = {'BEST':'green','TOP7':'limegreen','MID':'steelblue',
          'WORST':'red','OTHER':'gray'}
    c_list = [tc.get(t,'gray') for t in tiers]

    # P1: Correlation bar chart
    ax = axes[0,0]
    feats = [r['feature'][:18] for r in corr_rows[:8]]
    rhos  = [r['rho'] for r in corr_rows[:8]]
    sigs  = [r['significant'] for r in corr_rows[:8]]
    bars  = ax.barh(feats, rhos, color=['red' if r<0 else 'steelblue' for r in rhos], alpha=0.7)
    for bar, s in zip(bars, sigs):
        if s: bar.set_edgecolor('black'); bar.set_linewidth(2)
    ax.axvline(0, color='black', linewidth=1)
    ax.set_xlabel('Spearman ρ with MCE')
    ax.set_title('Feature Correlations\n(bold=significant)')

    # P2: dist_cv vs MCE
    ax = axes[0,1]
    ax.scatter(df['dist_cv'], df['mce'], c=c_list, s=80, alpha=0.8)
    for _, r in df.iterrows():
        ax.annotate(r['station'], (r['dist_cv'], r['mce']), fontsize=7, ha='center')
    rho, p = stats.spearmanr(df['dist_cv'], df['mce'])
    ax.set_xlabel('Distance CV (coefficient of variation)')
    ax.set_ylabel('MCE (°)')
    ax.set_title(f'SR2: Distance Variability vs MCE\nρ={rho:.3f}, p={p:.3f}')

    # P3: prior alignment vs MCE
    ax = axes[0,2]
    ax.scatter(df['prior_alignment'], df['mce'], c=c_list, s=80, alpha=0.8)
    for _, r in df.iterrows():
        ax.annotate(r['station'], (r['prior_alignment'], r['mce']), fontsize=7)
    rho2, p2 = stats.spearmanr(df['prior_alignment'], df['mce'])
    ax.set_xlabel('Prior Alignment Error (°)')
    ax.set_ylabel('MCE (°)')
    ax.set_title(f'SR2: Prior Alignment vs MCE\nρ={rho2:.3f}, p={p2:.3f}')

    # P4: Actual vs predicted MCE
    ax = axes[1,0]
    ax.scatter(df_fit['predicted_mce'], df_fit['mce'], c=c_list, s=80, alpha=0.8)
    mn = min(df_fit['mce'].min(), df_fit['predicted_mce'].min()) - 5
    mx = max(df_fit['mce'].max(), df_fit['predicted_mce'].max()) + 5
    ax.plot([mn, mx], [mn, mx], 'k--', label='y=x')
    for _, r in df_fit.iterrows():
        ax.annotate(r['station'], (r['predicted_mce'], r['mce']), fontsize=7)
    ax.set_xlabel('Predicted MCE (°)')
    ax.set_ylabel('Actual MCE (°)')
    ax.set_title(f'SR2.5: Performance Model\nR²={r2:.3f}')
    ax.legend()

    # P5: Geographic map
    ax = axes[1,1]
    ax.scatter(df['longitude'], df['latitude'], c=c_list, s=df['mce']*2,
               alpha=0.7, edgecolors='black', linewidth=0.5)
    for _, r in df.iterrows():
        ax.annotate(r['station'], (r['longitude'], r['latitude']),
                    fontsize=7, ha='center', va='bottom')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Station Map (size=MCE, color=tier)')
    from matplotlib.patches import Patch
    legend_els = [Patch(color='green',label='Top-4 Operational'),
                  Patch(color='limegreen',label='Top-7'),
                  Patch(color='steelblue',label='Mid'),
                  Patch(color='red',label='Worst')]
    ax.legend(handles=legend_els, fontsize=7)

    # P6: MCE by distance_cv bins
    ax = axes[1,2]
    df_sorted = df.sort_values('dist_cv')
    ax.bar(range(len(df_sorted)), df_sorted['mce'],
           color=[tc.get(t,'gray') for t in df_sorted['tier']])
    ax.set_xticks(range(len(df_sorted)))
    ax.set_xticklabels(df_sorted['station'], rotation=90, fontsize=7)
    ax.set_ylabel('MCE (°)')
    ax.set_title('Stations sorted by dist_cv\n(lower dist_cv → better performance?)')
    ax.axhline(30, color='green', linestyle='--', label='Operational')
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = FIG_DIR / 'sr2_prior_engineering.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


def main():
    print('='*70)
    print('  PHASE SR2 — PRIOR ENGINEERING STUDY')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)

    az3 = json.load(open(DEBUG/'az3_results.json'))
    az3_stats = az3['per_station_stats']
    catalog_df = pd.read_csv(BASE/'2026_blindtest_sanitized.csv')

    print('  Building comprehensive station features...')
    df = build_comprehensive_features(catalog_df, az3_stats)
    df.to_csv(DEBUG/'sr2_comprehensive_features.csv', index=False)
    print(f'  Saved: {DEBUG}/sr2_comprehensive_features.csv')

    corr_rows = run_sr2_causal_audit(df)
    run_sr2_geographic_clustering(df)
    r2, df_fit, top_feats = run_sr2_performance_model(df, corr_rows)
    make_sr2_visualization(df, corr_rows, r2, df_fit, top_feats)

    # Save results
    result = {
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model_r2': r2, 'top_features': top_feats,
        'correlations': corr_rows,
        'top4_profile': {
            stn: {f: float(df[df['station']==stn][f].iloc[0])
                  for f in ['mce','dist_cv','prior_kl','prior_alignment','frac_near_1000']}
            for stn in ['SKB','TRT','SRG','KPY'] if stn in df['station'].values
        },
    }
    json.dump(result, open(DEBUG/'sr2_results.json','w'), indent=2)

    print('\n' + '='*70)
    print('  SR2 FINAL OUTPUT')
    print('='*70)
    print(f'\n  Performance model R² = {r2:.4f}')
    print(f'\n  Top predictors of station reliability:')
    for r in corr_rows[:5]:
        sig = '(p<0.05)' if r['significant'] else ''
        print(f'    {r["feature"]:<30} ρ={r["rho"]:+.4f} {sig}')

    print(f'\n  Top-4 characterization:')
    for stn in ['SKB','TRT','SRG','KPY']:
        if stn not in df['station'].values: continue
        row = df[df['station']==stn].iloc[0]
        print(f'    {stn}: dist_cv={row["dist_cv"]:.3f}  '
              f'prior_kl={row["prior_kl"]:.3f}  '
              f'prior_align={row["prior_alignment"]:.1f}°  MCE={row["mce"]:.1f}°')
    print('='*70)


if __name__ == '__main__':
    main()
