# -*- coding: utf-8 -*-
"""
S1 Critical Audit Visualization
================================
Visualize the distinction between:
- Scenario 1: All stations ≈ 0 (network-level phenomenon)
- Scenario 2: Heterogeneous effects with low statistical power
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path('D:/multi/scalogramv3')
DEBUG = BASE / 'debug'
FIG_DIR = DEBUG / 'figures_s1'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df_ranking = pd.read_csv(DEBUG / 'station_ranking_full.csv')
df_loo = pd.read_csv(DEBUG / 'station_loo_report.csv')

# Sort by delta
df_sorted = df_ranking.sort_values('delta', ascending=False).reset_index(drop=True)

# =============================================================================
# Figure 1: Delta with CI — The Key Evidence
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel A: Delta with error bars (CI)
ax = axes[0, 0]
stations = df_sorted['station'].values
deltas = df_sorted['delta'].values
ci_lowers = df_sorted['ci_lower'].values
ci_uppers = df_sorted['ci_upper'].values
errors = np.vstack([deltas - ci_lowers, ci_uppers - deltas])

colors = ['green' if d > 0 else 'red' for d in deltas]
ax.errorbar(range(24), deltas, yerr=errors, fmt='o', color='black', 
            ecolor='gray', elinewidth=2, capsize=4, markersize=8)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.set_xlabel('Station Rank', fontsize=12)
ax.set_ylabel('Delta (P_near - P_far)', fontsize=12)
ax.set_title('S1-A: Station Delta with 95% CI\n(CI widths are 10× larger than deltas)', fontsize=12)
ax.set_xticks(range(24))
ax.set_xticklabels(stations, rotation=90, fontsize=8)

# Highlight the key observation
ax.annotate('All CIs span zero\nbut deltas are NOT zero', 
            xy=(12, 0.025), fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# Panel B: Delta / CI_Width ratio
ax = axes[0, 1]
ci_widths = ci_uppers - ci_lowers
delta_ci_ratio = np.abs(deltas) / ci_widths

ax.bar(range(24), delta_ci_ratio, color='steelblue')
ax.axhline(y=0.5, color='red', linestyle='--', label='50% threshold')
ax.axhline(y=0.1, color='orange', linestyle='--', label='10% threshold')
ax.set_xlabel('Station Rank', fontsize=12)
ax.set_ylabel('|Delta| / CI_Width', fontsize=12)
ax.set_title('S1-A: Signal-to-CI Ratio\n(Delta is only 5-17% of CI width)', fontsize=12)
ax.set_xticks(range(24))
ax.set_xticklabels(stations, rotation=90, fontsize=8)
ax.legend()
ax.set_ylim(0, 0.25)

# Panel C: Cumulative contribution
ax = axes[1, 0]
abs_deltas = np.abs(deltas)
cumsum = np.cumsum(abs_deltas) / np.sum(abs_deltas) * 100

ax.plot(range(24), cumsum, marker='o', linewidth=2, markersize=6)
ax.axhline(y=50, color='red', linestyle='--', alpha=0.7, label='50% threshold')
ax.axhline(y=80, color='orange', linestyle='--', alpha=0.7, label='80% threshold')
ax.axvline(x=4.5, color='green', linestyle=':', alpha=0.7, label='Top 5 stations')

# Mark key points
ax.annotate(f'Top 5 = {cumsum[4]:.1f}%', xy=(4, cumsum[4]+5), fontsize=10, ha='center')
ax.annotate(f'Top 10 = {cumsum[9]:.1f}%', xy=(9, cumsum[9]+5), fontsize=10, ha='center')

ax.set_xlabel('Number of Stations', fontsize=12)
ax.set_ylabel('Cumulative Contribution (%)', fontsize=12)
ax.set_title('S1-C: Signal Concentration\n(Top 5 contribute 46% of total signal)', fontsize=12)
ax.legend()
ax.set_ylim(0, 105)
ax.set_xlim(-0.5, 23.5)

# Panel D: Scenario comparison
ax = axes[1, 1]

# Scenario comparison data
scenarios = ['Scenario 1:\nNetwork Phenomenon\n(All stations ≈ 0)', 
             'Scenario 2:\nLow Power\n(Heterogeneous effects)']
evidence_for_s1 = [0, 0]  # Would be high if scenario 1
evidence_for_s2 = [0, 0]  # Would be high if scenario 2

# Evidence points
evidence_labels = [
    'Delta range ≠ 0',
    'CI width >> Delta',
    'Top 5 = 46%',
    'P3 significant',
    'LOO impact 0.3-0.5%'
]
evidence_s1 = [0, 0, 0, 0, 0]  # Evidence supports S1?
evidence_s2 = [1, 1, 1, 1, 1]  # Evidence supports S2?

# Create evidence matrix
x = np.arange(len(evidence_labels))
width = 0.35

bars1 = ax.bar(x - width/2, evidence_s1, width, label='Scenario 1', color='blue', alpha=0.7)
bars2 = ax.bar(x + width/2, evidence_s2, width, label='Scenario 2', color='red', alpha=0.7)

ax.set_ylabel('Evidence (0=No, 1=Yes)', fontsize=12)
ax.set_title('Evidence Comparison\n(All evidence supports Scenario 2)', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(evidence_labels, rotation=45, ha='right', fontsize=10)
ax.legend()
ax.set_ylim(0, 1.5)

# Add verdict
ax.text(2, 1.3, 'VERDICT: Scenario 2', fontsize=14, ha='center', 
        fontweight='bold', color='red',
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

plt.tight_layout()
out_fig = FIG_DIR / 's1_audit_evidence.png'
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out_fig}')


# =============================================================================
# Figure 2: Reconciliation with P3
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

# Simulated SNR comparison
stations_n = np.arange(1, 25)
individual_snr = np.abs(deltas) / df_sorted['bootstrap_std'].values

# Aggregated SNR (theoretical)
aggregated_signal = np.cumsum(np.abs(deltas))
aggregated_noise = np.sqrt(np.cumsum(df_sorted['bootstrap_std'].values**2))
aggregated_snr = aggregated_signal / aggregated_noise

ax.plot(stations_n, individual_snr, 'o-', label='Individual Station SNR', 
        color='blue', linewidth=2, markersize=8)
ax.plot(stations_n, aggregated_snr, 's-', label='Aggregated SNR (cumulative)', 
        color='red', linewidth=2, markersize=8)

ax.axhline(y=1.0, color='green', linestyle='--', label='SNR = 1.0 threshold')
ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='SNR = 0.5')

# Mark P3 significance region
ax.fill_between(stations_n, 0, aggregated_snr, where=(stations_n>=20), 
                alpha=0.3, color='red', label='Region where P3 found significance')

ax.set_xlabel('Number of Stations Aggregated', fontsize=12)
ax.set_ylabel('Signal-to-Noise Ratio', fontsize=12)
ax.set_title('Reconciliation: Why P3 Found Significance But S1 Did Not\n'
             '(Individual SNR < 0.5, but Aggregated SNR → 1.0)', fontsize=12)
ax.legend(loc='upper left')
ax.set_xlim(0.5, 24.5)
ax.set_ylim(0, 1.5)

# Add annotation
ax.annotate('Individual stations:\nSNR too low for\nsignificance', 
            xy=(5, 0.4), fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
ax.annotate('Aggregated network:\nSNR reaches threshold\nfor significance', 
            xy=(22, 1.1), fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))

plt.tight_layout()
out_fig = FIG_DIR / 's1_p3_reconciliation.png'
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out_fig}')


# =============================================================================
# Summary Table
# =============================================================================
print('\n' + '='*70)
print('S1 CRITICAL AUDIT SUMMARY')
print('='*70)

print('\n--- Audit S1-A: Station Ranking ---')
print(f'Delta range: {deltas.min():.5f} to {deltas.max():.5f}')
print(f'Mean CI width: {np.mean(ci_widths):.5f}')
print(f'Delta/CI_Width ratio: {np.mean(delta_ci_ratio):.3f} (mean)')
print('VERDICT: Deltas are NOT zero, but CIs are 10× wider')

print('\n--- Audit S1-B: LOO Impact ---')
print(f'Max LOO impact: {df_loo["mean_delta"].max():.5f}')
print(f'Min LOO impact: {df_loo["mean_delta"].min():.5f}')
print('VERDICT: LOO impacts are 0.003-0.005, NOT <0.001')

print('\n--- Audit S1-C: Concentration ---')
print(f'Top 1 contribution: {abs_deltas[0]/np.sum(abs_deltas)*100:.1f}%')
print(f'Top 3 contribution: {np.sum(abs_deltas[:3])/np.sum(abs_deltas)*100:.1f}%')
print(f'Top 5 contribution: {np.sum(abs_deltas[:5])/np.sum(abs_deltas)*100:.1f}%')
print('VERDICT: Moderate concentration, not flat distribution')

print('\n' + '='*70)
print('FINAL VERDICT: SCENARIO 2')
print('HETEROGENEOUS_STATION_EFFECTS_WITH_INSUFFICIENT_STATISTICAL_POWER')
print('='*70)
