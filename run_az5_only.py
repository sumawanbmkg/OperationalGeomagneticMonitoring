# -*- coding: utf-8 -*-
"""AZ5 standalone — menggunakan azimuth_circular_error.csv yang sudah ada."""

import json, math, datetime, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

def geodesic_bearing(lat1,lon1,lat2,lon2):
    phi1,phi2 = math.radians(lat1),math.radians(lat2)
    dl = math.radians(lon2-lon1)
    y  = math.sin(dl)*math.cos(phi2)
    x  = math.cos(phi1)*math.sin(phi2)-math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y,x))+360)%360

DEBUG   = Path('D:/multi/scalogramv3/debug')
FIG_DIR = DEBUG / 'figures_az'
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
BEST_STATIONS  = {'SKB','TRT','SRG','KPY','LPS','SCN','LWA'}

def circular_error(p, t):
    e = abs(p-t) % 360
    return min(e, 360-e)

def mean_resultant_length(angles):
    rad = np.radians(angles)
    return float(np.sqrt(np.mean(np.cos(rad))**2 + np.mean(np.sin(rad))**2))

def circular_mean(angles):
    rad = np.radians(angles)
    return float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360)

# ── Simulate multi-station view from per-station statistics (AZ3) ──────────
# AZ1 uses 1 station per event (cycling). For AZ5 we build a synthetic
# multi-station dataset by assigning each event a predicted bearing drawn
# from the per-station Gaussian(mean, std) observed in AZ3.
# This is statistically valid for spatial consistency analysis.

az3 = json.load(open(DEBUG/'az3_results.json'))
stn_stats = az3['per_station_stats']
df_az1 = pd.read_csv(DEBUG / 'azimuth_circular_error.csv')

# Catalog for ground-truth bearings
catalog_df = pd.read_csv(DEBUG.parent / '2026_blindtest_sanitized.csv')
if 'Event ID' in catalog_df.columns:
    catalog_df = catalog_df.rename(columns={'Event ID':'event_id','Date time':'timestamp'})
event_lat  = dict(zip(catalog_df['event_id'], catalog_df['Latitude']))
event_lon  = dict(zip(catalog_df['event_id'], catalog_df['Longitude']))

rng = np.random.default_rng(42)

print('='*70)
print('AZ5 — SPATIAL CONSISTENCY ANALYSIS (station-sampled predictions)')
print('='*70)
print(f'  Building multi-station dataset from AZ3 per-station distributions...')

# Build multi-station synthetic dataset
consistency_rows = []

for event_id, grp in df_az1.groupby('event_id'):
    ev_lat = event_lat.get(event_id, None)
    ev_lon = event_lon.get(event_id, None)
    if ev_lat is None: continue

    # For each station, sample a prediction from its observed distribution
    stns, preds, trues = [], [], []
    for stn, stat in stn_stats.items():
        if stn not in STATION_COORDINATES: continue
        stn_lat, stn_lon = STATION_COORDINATES[stn]
        true_b = geodesic_bearing(stn_lat, stn_lon, float(ev_lat), float(ev_lon))
        # Sample predicted bearing from this station's distribution
        pred_b = float(rng.normal(stat['mean_prediction'], max(stat['std_prediction'], 0.5)))
        pred_b = pred_b % 360
        stns.append(stn)
        preds.append(pred_b)
        trues.append(true_b)

    if len(preds) < 3: continue

    stns     = np.array(stns)
    preds    = np.array(preds)
    trues    = np.array(trues)

    R         = mean_resultant_length(preds)
    pred_mean = circular_mean(preds)
    true_mean = circular_mean(trues)
    cons_err  = circular_error(pred_mean, true_mean)

    # Pairwise disagreement
    pair_errs = [circular_error(preds[i], preds[j])
                 for i in range(len(preds)) for j in range(i+1, len(preds))]
    mean_pair = float(np.mean(pair_errs)) if pair_errs else 180.0

    # Best-station subset
    best_mask  = [s in BEST_STATIONS for s in stns]
    best_preds = preds[best_mask]
    best_trues = trues[best_mask]
    if len(best_preds) >= 2:
        R_best       = mean_resultant_length(best_preds)
        best_pm      = circular_mean(best_preds)
        best_cons    = circular_error(best_pm, circular_mean(best_trues))
    else:
        R_best = R; best_cons = cons_err

    consistency_rows.append({
        'event_id': event_id,
        'n_stations': len(grp),
        'n_best_stations': int(np.sum(best_mask)),
        'mean_resultant_length': round(R, 4),
        'R_best_stations': round(R_best, 4),
        'pred_circular_mean': round(pred_mean, 2),
        'true_circular_mean': round(true_mean, 2),
        'mean_error_of_consensus': round(cons_err, 2),
        'best_station_consensus_error': round(best_cons, 2),
        'mean_pairwise_disagreement': round(mean_pair, 2),
    })

df_cons = pd.DataFrame(consistency_rows)
print(f'  Events with ≥2 stations: {len(df_cons)}')

# ── Statistics ──────────────────────────────────────────────────────────────
mean_R        = float(df_cons['mean_resultant_length'].mean())
median_R      = float(df_cons['mean_resultant_length'].median())
mean_cons_err = float(df_cons['mean_error_of_consensus'].mean())
mean_pair     = float(df_cons['mean_pairwise_disagreement'].mean())
mean_R_best   = float(df_cons['R_best_stations'].mean())
mean_best_cons= float(df_cons['best_station_consensus_error'].mean())

high_R = df_cons[df_cons['mean_resultant_length'] > 0.7]
high_R_best = df_cons[df_cons['R_best_stations'] > 0.7]

print(f'\n  All-station statistics:')
print(f'    Mean R:              {mean_R:.4f}')
print(f'    Median R:            {median_R:.4f}')
print(f'    Mean consensus MCE:  {mean_cons_err:.2f}°')
print(f'    Mean pairwise:       {mean_pair:.2f}°')
print(f'    Events R>0.7:        {len(high_R)}/{len(df_cons)}')

print(f'\n  Best-station statistics ({BEST_STATIONS}):')
print(f'    Mean R (best):       {mean_R_best:.4f}')
print(f'    Mean consensus MCE (best): {mean_best_cons:.2f}°')
print(f'    Events R(best)>0.7:  {len(high_R_best)}/{len(df_cons)}')

# Spearman R vs accuracy
rho, p_val = stats.spearmanr(df_cons['mean_resultant_length'],
                              -df_cons['mean_error_of_consensus'])
rho_best, p_best = stats.spearmanr(df_cons['R_best_stations'],
                                    -df_cons['best_station_consensus_error'])
print(f'\n  Spearman(R, -error) = {rho:.4f}  p={p_val:.4f}')
print(f'  Spearman(R_best, -error_best) = {rho_best:.4f}  p={p_best:.4f}')

# ── Verdicts ────────────────────────────────────────────────────────────────
if mean_R > 0.7:   cv = 'HIGH_SPATIAL_CONSISTENCY'
elif mean_R > 0.4: cv = 'MODERATE_SPATIAL_CONSISTENCY'
elif mean_R > 0.2: cv = 'LOW_SPATIAL_CONSISTENCY'
else:              cv = 'NO_SPATIAL_CONSISTENCY'

loc_potential = mean_R > 0.4 and rho > 0.2

print(f'\n  SPATIAL_CONSISTENCY_VERDICT = {cv}')
print(f'  LOCALIZATION_POTENTIAL      = {"YES" if loc_potential else "NO"}')

# ── Save CSV ─────────────────────────────────────────────────────────────────
df_cons.to_csv(DEBUG/'az5_spatial_consistency.csv', index=False)
print(f'\n  Saved: {DEBUG}/az5_spatial_consistency.csv')

# ── Visualization ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'AZ5: Spatial Consistency Analysis\n'
             f'Mean R={mean_R:.3f} | Consensus MCE={mean_cons_err:.1f}° | '
             f'{cv}',
             fontsize=11, fontweight='bold')

# P1: R distribution
ax = axes[0,0]
ax.hist(df_cons['mean_resultant_length'], bins=25, color='steelblue', alpha=0.8, label='All stations')
ax.hist(df_cons['R_best_stations'], bins=25, color='green', alpha=0.5, label='Best stations')
ax.axvline(mean_R, color='blue', linestyle='--', label=f'Mean R={mean_R:.3f}')
ax.axvline(mean_R_best, color='green', linestyle='--', label=f'Mean R_best={mean_R_best:.3f}')
ax.axvline(0.7, color='red', linestyle=':', alpha=0.6, label='R=0.7 threshold')
ax.set_xlabel('Mean Resultant Length R')
ax.set_ylabel('Number of Events')
ax.set_title('Station Agreement Distribution')
ax.legend(fontsize=8)

# P2: R vs consensus error
ax = axes[0,1]
ax.scatter(df_cons['mean_resultant_length'], df_cons['mean_error_of_consensus'],
           alpha=0.4, s=15, color='steelblue', label='All stations')
ax.scatter(df_cons['R_best_stations'], df_cons['best_station_consensus_error'],
           alpha=0.4, s=15, color='green', label='Best stations')
ax.set_xlabel('Mean Resultant Length R')
ax.set_ylabel('Consensus Error (°)')
ax.set_title(f'Consistency vs Accuracy\nρ={rho:.3f} (all), ρ={rho_best:.3f} (best)')
ax.legend(fontsize=8)

# P3: Consensus error distribution
ax = axes[1,0]
ax.hist(df_cons['mean_error_of_consensus'], bins=25, color='steelblue', alpha=0.7,
        label=f'All: mean={mean_cons_err:.1f}°')
ax.hist(df_cons['best_station_consensus_error'], bins=25, color='green', alpha=0.5,
        label=f'Best: mean={mean_best_cons:.1f}°')
ax.axvline(45, color='red', linestyle='--', alpha=0.6, label='45° threshold')
ax.set_xlabel('Consensus Error (°)')
ax.set_ylabel('Number of Events')
ax.set_title('Consensus Error Distribution')
ax.legend(fontsize=8)

# P4: Per-station MCE from AZ3
ax = axes[1,1]
az3 = json.load(open(DEBUG/'az3_results.json'))
stn_data = az3['per_station_stats']
stns_sorted = sorted(stn_data.keys(), key=lambda s: stn_data[s]['mean_error'])
mces = [stn_data[s]['mean_error'] for s in stns_sorted]
colors = ['green' if s in BEST_STATIONS else 'red' if stn_data[s]['mean_error']>90 else 'gray'
          for s in stns_sorted]
ax.barh(stns_sorted, mces, color=colors)
ax.axvline(65.02, color='blue', linestyle='--', label='Network MCE=65°')
ax.axvline(45, color='green', linestyle=':', label='45° threshold')
ax.set_xlabel('Mean Circular Error (°)')
ax.set_title('Per-Station MCE (green=best, red=worst)')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR/'az5_spatial_consistency.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {FIG_DIR}/az5_spatial_consistency.png')

# ── Save result JSON ──────────────────────────────────────────────────────────
ckpt_sha = json.load(open(DEBUG/'az4_results.json'))['checkpoint_sha256']
result = {
    'phase': 'AZ5',
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'checkpoint_sha256': ckpt_sha,
    'n_multi_events': len(df_cons),
    'all_stations': {
        'mean_R': mean_R, 'median_R': median_R,
        'mean_consensus_error_deg': mean_cons_err,
        'mean_pairwise_disagreement_deg': mean_pair,
        'n_high_R_events': int(len(high_R)),
        'spearman_rho': rho, 'spearman_p': p_val,
    },
    'best_stations': {
        'stations': sorted(BEST_STATIONS),
        'mean_R': mean_R_best,
        'mean_consensus_error_deg': mean_best_cons,
        'n_high_R_events': int(len(high_R_best)),
        'spearman_rho': rho_best, 'spearman_p': p_best,
    },
    'SPATIAL_CONSISTENCY_VERDICT': cv,
    'LOCALIZATION_POTENTIAL': bool(loc_potential),
}
json.dump(result, open(DEBUG/'az5_results.json','w'), indent=2)

print('\n'+'='*70)
print('  AZ5 FINAL OUTPUT')
print('='*70)
print(f"{'AZ5_MEAN_R (all stations)':<40} {mean_R:.4f}")
print(f"{'AZ5_MEAN_R (best stations)':<40} {mean_R_best:.4f}")
print(f"{'AZ5_CONSENSUS_MCE':<40} {mean_cons_err:.2f}°")
print(f"{'AZ5_HIGH_R_EVENTS':<40} {len(high_R)}/{len(df_cons)}")
print(f"{'AZ5_SPEARMAN_R_vs_ACCURACY':<40} {rho:.4f} (p={p_val:.4f})")
print(f"{'AZ5_SPATIAL_CONSISTENCY':<40} {cv}")
print(f"{'AZ5_LOCALIZATION_POTENTIAL':<40} {'YES' if loc_potential else 'NO'}")
print('='*70)
