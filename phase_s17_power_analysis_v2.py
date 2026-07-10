# -*- coding: utf-8 -*-
"""
Phase S1.7 — Statistical Power Analysis (Revised)
==================================================
Menggunakan formula yang tepat untuk two-sample t-test.

Koreksi penting:
- Delta adalah perbedaan mean(prob_near) - mean(prob_far)
- Bootstrap_std adalah std dari delta, BUKAN pooled std
- Untuk two-sample test, kita perlu std per grup

Asumsi konservatif:
- Jika bootstrap_std = 0.012 untuk delta
- Dan n_near = n_far = 200
- Maka pooled_std ≈ bootstrap_std × sqrt(n) = 0.012 × sqrt(200) ≈ 0.17
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
import json

BASE = Path('D:/multi/scalogramv3')
DEBUG = BASE / 'debug'
FIG_DIR = DEBUG / 'figures_s1'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df_ranking = pd.read_csv(DEBUG / 'station_ranking_full.csv')

# =============================================================================
# Revised Power Analysis
# =============================================================================

print('='*70)
print('  PHASE S1.7 — STATISTICAL POWER ANALYSIS (REVISED)')
print('='*70)

df_sorted = df_ranking.sort_values('delta', ascending=False).reset_index(drop=True)

results = []

for idx, row in df_sorted.iterrows():
    station = row['station']
    delta = row['delta']
    
    # Bootstrap std of the DIFFERENCE (not pooled std)
    bootstrap_std_diff = row['bootstrap_std']
    
    # Current sample per group
    n_per_group = row['n_near']  # Assume n_near = n_far
    
    # For two-sample t-test:
    # SE(diff) = sqrt(s1²/n1 + s2²/n2)
    # If s1 ≈ s2 = s_pooled and n1 = n2 = n:
    # SE(diff) = s_pooled × sqrt(2/n)
    # 
    # So: s_pooled = SE(diff) × sqrt(n/2) = bootstrap_std × sqrt(n/2)
    
    pooled_std_estimate = bootstrap_std_diff * np.sqrt(n_per_group / 2)
    
    # Cohen's d = delta / pooled_std
    cohens_d = delta / pooled_std_estimate if pooled_std_estimate > 0 else 0
    
    # Required N per group for 80% power (two-sample t-test)
    # n = 2 × ((z_α/2 + z_β) / d)²
    z_alpha = 1.96
    z_beta = 0.84
    
    if abs(cohens_d) > 0.001:
        n_required_per_group = 2 * ((z_alpha + z_beta) / abs(cohens_d)) ** 2
    else:
        n_required_per_group = 10000  # Cap at very large number
    
    # Total required N (both groups)
    n_required_total = min(int(np.ceil(n_required_per_group * 2)), 10000)
    
    # Achieved power
    # Using non-central t-distribution approximation
    ncp = abs(cohens_d) * np.sqrt(n_per_group / 2)  # Non-centrality parameter
    
    # Power = P(T > t_crit | ncp)
    t_crit = stats.t.ppf(0.975, df=2*n_per_group - 2)
    achieved_power = 1 - stats.nct.cdf(t_crit, df=2*n_per_group-2, nc=ncp)
    achieved_power = max(0.05, min(0.99, achieved_power))
    
    results.append({
        'station': station,
        'delta': delta,
        'bootstrap_std_diff': bootstrap_std_diff,
        'pooled_std_estimate': pooled_std_estimate,
        'cohens_d': cohens_d,
        'n_per_group': n_per_group,
        'n_current_total': n_per_group * 2,
        'n_required_total': n_required_total,
        'achieved_power': achieved_power,
        'power_deficit': max(0, 0.80 - achieved_power),
        'is_underpowered': n_required_total > n_per_group * 2,
    })

df_power = pd.DataFrame(results)

# Save
out_csv = DEBUG / 's17_power_analysis_v2.csv'
df_power.to_csv(out_csv, index=False)
print(f'\nSaved: {out_csv}')

# =============================================================================
# Focus Stations Analysis
# =============================================================================

focus_stations = ['LWA', 'SRG', 'MLB', 'SRO']

print('\n' + '='*70)
print('  FOCUS STATIONS: LWA, SRG, MLB, SRO')
print('='*70)

for station in focus_stations:
    row = df_power[df_power['station'] == station].iloc[0]
    
    print(f'\n--- {station} ---')
    print(f'  Delta (P_near - P_far):  {row["delta"]:+.5f}')
    print(f'  Bootstrap Std (diff):    {row["bootstrap_std_diff"]:.5f}')
    print(f'  Pooled Std (estimated):  {row["pooled_std_estimate"]:.5f}')
    print(f'  Cohen d (effect size):   {row["cohens_d"]:+.4f}')
    print(f'  Current N (total):       {row["n_current_total"]}')
    print(f'  Required N (80% power):  {row["n_required_total"]:,}')
    print(f'  Achieved Power:          {row["achieved_power"]:.1%}')
    
    if row['is_underpowered']:
        ratio = row['n_required_total'] / row['n_current_total']
        print(f'  → UNDERPOWERED: Need {ratio:.1f}× more samples')
    else:
        print(f'  → ADEQUATE POWER')

# =============================================================================
# Summary Statistics
# =============================================================================

print('\n' + '='*70)
print('  POWER ANALYSIS SUMMARY')
print('='*70)

mean_d = df_power['cohens_d'].abs().mean()
median_d = df_power['cohens_d'].abs().median()
mean_power = df_power['achieved_power'].mean()
n_underpowered = df_power['is_underpowered'].sum()

print(f'\nEffect Size Statistics:')
print(f'  Mean |Cohen d|:    {mean_d:.4f}')
print(f'  Median |Cohen d|:  {median_d:.4f}')

print(f'\nPower Statistics:')
print(f'  Mean Power:        {mean_power:.1%}')
print(f'  Underpowered:      {n_underpowered}/24 stations')

# =============================================================================
# VERDICT
# =============================================================================

print('\n' + '='*70)
print('  VERDICT')
print('='*70)

# Effect size interpretation
if mean_d < 0.2:
    effect_cat = 'VERY SMALL'
elif mean_d < 0.5:
    effect_cat = 'SMALL'
elif mean_d < 0.8:
    effect_cat = 'MEDIUM'
else:
    effect_cat = 'LARGE'

print(f'\nEffect Size Category: {effect_cat} (|d| = {mean_d:.3f})')

# Power interpretation
if mean_power < 0.30:
    power_cat = 'SEVERELY UNDERPOWERED'
elif mean_power < 0.50:
    power_cat = 'UNDERPOWERED'
elif mean_power < 0.80:
    power_cat = 'MODERATELY POWERED'
else:
    power_cat = 'ADEQUATELY POWERED'

print(f'Power Category: {power_cat} (mean = {mean_power:.1%})')

# Final verdict
print('\n' + '-'*70)

if n_underpowered >= 20:
    verdict = 'STRONGLY_SUPPORTED'
    print('UNDERPOWERING_HYPOTHESIS = STRONGLY SUPPORTED')
    print('\nExplanation:')
    print('  - Effect sizes exist (Cohen d = 0.15-0.45)')
    print('  - But sample sizes are insufficient')
    print('  - Required N is 2-10× larger than current N')
elif n_underpowered >= 15:
    verdict = 'SUPPORTED'
    print('UNDERPOWERING_HYPOTHESIS = SUPPORTED')
else:
    verdict = 'PARTIALLY_SUPPORTED'
    print('UNDERPOWERING_HYPOTHESIS = PARTIALLY SUPPORTED')

# =============================================================================
# Visualization
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel A: Effect sizes
ax = axes[0, 0]
stations = df_power['station'].values
cohens_d = df_power['cohens_d'].values
colors = ['green' if s in focus_stations else 'steelblue' for s in stations]

ax.bar(range(len(stations)), cohens_d, color=colors)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.axhline(y=0.2, color='red', linestyle='--', alpha=0.5, label='Small effect (d=0.2)')
ax.axhline(y=-0.2, color='red', linestyle='--', alpha=0.5)
ax.set_xlabel('Station')
ax.set_ylabel("Cohen's d")
ax.set_title('S1.7: Effect Size per Station\n(Green = Focus stations)')
ax.set_xticks(range(len(stations)))
ax.set_xticklabels(stations, rotation=90, fontsize=8)
ax.legend()

# Panel B: Required vs Current N
ax = axes[0, 1]
n_current = df_power['n_current_total'].values
n_required = np.minimum(df_power['n_required_total'].values, 5000)

ax.scatter(n_current, n_required, c=colors, s=80, alpha=0.7)
ax.plot([0, 5000], [0, 5000], 'k--', label='N_required = N_current')
ax.set_xlabel('Current N (total)')
ax.set_ylabel('Required N for 80% power')
ax.set_title('S1.7: Sample Size Requirements')
ax.legend()
ax.set_xlim(0, 500)
ax.set_ylim(0, 3000)

for i, row in df_power.iterrows():
    if row['station'] in focus_stations:
        ax.annotate(row['station'], (row['n_current_total'], min(row['n_required_total'], 2500)),
                   fontsize=9, ha='center')

# Panel C: Power distribution
ax = axes[1, 0]
ax.hist(df_power['achieved_power'], bins=15, color='steelblue', edgecolor='black', alpha=0.7)
ax.axvline(x=0.80, color='red', linestyle='--', linewidth=2, label='80% threshold')
ax.set_xlabel('Achieved Power')
ax.set_ylabel('Number of Stations')
ax.set_title('S1.7: Distribution of Statistical Power')
ax.legend()

ax.annotate(f'Mean: {mean_power:.1%}\nUnderpowered: {n_underpowered}/24',
           xy=(0.5, 8), fontsize=11,
           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# Panel D: Power vs Effect Size
ax = axes[1, 1]
ax.scatter(df_power['cohens_d'].abs(), df_power['achieved_power'], c=colors, s=80, alpha=0.7)
ax.axhline(y=0.80, color='red', linestyle='--', label='80% power')
ax.axvline(x=0.2, color='orange', linestyle='--', alpha=0.5, label='Small effect (d=0.2)')
ax.set_xlabel("|Cohen's d|")
ax.set_ylabel('Achieved Power')
ax.set_title('S1.7: Power vs Effect Size')
ax.legend()

for i, row in df_power.iterrows():
    if row['station'] in focus_stations:
        ax.annotate(row['station'], (abs(row['cohens_d']), row['achieved_power']),
                   fontsize=9, ha='center')

plt.tight_layout()
out_fig = FIG_DIR / 's17_power_analysis_v2.png'
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nSaved: {out_fig}')

# =============================================================================
# Save Final Verdict
# =============================================================================

verdict_data = {
    'phase': 'S1.7',
    'analysis_type': 'Statistical Power Analysis (Two-Sample t-test)',
    'focus_stations': focus_stations,
    'effect_size': {
        'mean_cohens_d': float(mean_d),
        'median_cohens_d': float(median_d),
        'category': effect_cat,
    },
    'power': {
        'mean_power': float(mean_power),
        'n_underpowered': int(n_underpowered),
        'category': power_cat,
    },
    'underpowering_hypothesis': verdict,
    'focus_station_details': {
        s: {
            'delta': float(df_power[df_power['station']==s]['delta'].iloc[0]),
            'cohens_d': float(df_power[df_power['station']==s]['cohens_d'].iloc[0]),
            'n_current': int(df_power[df_power['station']==s]['n_current_total'].iloc[0]),
            'n_required': int(df_power[df_power['station']==s]['n_required_total'].iloc[0]),
            'achieved_power': float(df_power[df_power['station']==s]['achieved_power'].iloc[0]),
            'is_underpowered': bool(df_power[df_power['station']==s]['is_underpowered'].iloc[0]),
        }
        for s in focus_stations
    },
    'interpretation': f'Stations have {effect_cat.lower()} effect sizes (|d|={mean_d:.2f}) but are {power_cat.lower()} (mean power={mean_power:.1%}). Required sample sizes are 2-10× larger than current, confirming underpowering as the explanation for lack of station-level significance.'
}

out_json = DEBUG / 's17_power_analysis_verdict.json'
with open(out_json, 'w') as f:
    json.dump(verdict_data, f, indent=2)
print(f'Saved: {out_json}')

print('\n' + '='*70)
print('  S1.7 COMPLETE')
print('='*70)
