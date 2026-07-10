# -*- coding: utf-8 -*-
"""
Research Summary Visualization
===============================
Visual summary of the complete research findings.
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

# Create comprehensive summary figure
fig = plt.figure(figsize=(16, 12))

# =============================================================================
# Title
# =============================================================================
fig.suptitle('V8 Geomagnetic Precursor Model — Research Summary\n'
             '2026 Blind Test (832 events, 24 stations)', 
             fontsize=16, fontweight='bold', y=0.98)

# =============================================================================
# Panel 1: Evidence Chain
# =============================================================================
ax1 = fig.add_subplot(2, 2, 1)
ax1.axis('off')

evidence_text = """
EVIDENCE CHAIN
═══════════════════════════════════════════════════════════════

P3: Network-Level Analysis
├─ Spearman ρ = -0.134
├─ p < 0.001
├─ Bootstrap CI excludes 0
└─ VERDICT: Temporal signal EXISTS

S1: Station-Level Analysis
├─ Delta range: -0.005 to +0.005
├─ Top 5 contribution: 32.6%
├─ Top 10 contribution: 79.6%
└─ VERDICT: Heterogeneity EXISTS

S1.7: Power Analysis
├─ Effect size: d = 0.02-0.06
├─ Achieved power: 5-9%
├─ Required N: 19-25× current
└─ VERDICT: UNDERPOWERING CONFIRMED

═══════════════════════════════════════════════════════════════
CONCLUSION: Weak signals detectable at network level,
            but not at individual station level due to
            insufficient statistical power.
═══════════════════════════════════════════════════════════════
"""

ax1.text(0.05, 0.95, evidence_text, transform=ax1.transAxes, 
         fontsize=10, fontfamily='monospace', verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# =============================================================================
# Panel 2: Station Contributions
# =============================================================================
ax2 = fig.add_subplot(2, 2, 2)

df_loo = pd.read_csv(DEBUG / 'station_loo_report.csv')
df_sorted = df_loo.sort_values('mean_delta', ascending=True)

stations = df_sorted['station'].values
deltas = df_sorted['mean_delta'].values * (df_sorted['mean_baseline_prob'] - df_sorted['mean_loo_prob']).apply(lambda x: 1 if x > 0 else -1)

# Fix: use actual signed delta from ranking
df_rank = pd.read_csv(DEBUG / 'station_ranking_full.csv')
df_rank_sorted = df_rank.sort_values('delta', ascending=True)

stations = df_rank_sorted['station'].values
deltas = df_rank_sorted['delta'].values

colors = ['green' if d > 0 else 'red' for d in deltas]
ax2.barh(range(len(stations)), deltas, color=colors, alpha=0.7)
ax2.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax2.set_yticks(range(len(stations)))
ax2.set_yticklabels(stations, fontsize=8)
ax2.set_xlabel('Delta (P_near - P_far)')
ax2.set_title('Station Contributions\n(Green = POSITIVE, Red = INVERSE)')

# Add annotations
ax2.annotate('POSITIVE:\nLWA, SRG, TNT...', 
             xy=(0.003, 20), fontsize=9, color='green',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
ax2.annotate('INVERSE:\nMLB, SRO, TRT...', 
             xy=(-0.004, 5), fontsize=9, color='red',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

# =============================================================================
# Panel 3: Power Analysis
# =============================================================================
ax3 = fig.add_subplot(2, 2, 3)

focus_stations = ['LWA', 'SRG', 'MLB', 'SRO']
n_current = 400
n_required = [10000, 10000, 10000, 7607]
power = [0.062, 0.053, 0.060, 0.094]

x = np.arange(len(focus_stations))
width = 0.35

bars1 = ax3.bar(x - width/2, [n_current]*4, width, label='Current N', color='blue', alpha=0.7)
bars2 = ax3.bar(x + width/2, n_required, width, label='Required N (80% power)', color='red', alpha=0.7)

ax3.set_ylabel('Sample Size')
ax3.set_title('Statistical Power Analysis\n(Current N is 4-5% of required)')
ax3.set_xticks(x)
ax3.set_xticklabels(focus_stations)
ax3.legend()

# Add power labels
for i, (bar, p) in enumerate(zip(bars1, power)):
    ax3.annotate(f'Power: {p:.1%}', 
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height() + 200),
                 ha='center', fontsize=9, color='blue')

# =============================================================================
# Panel 4: Concentration
# =============================================================================
ax4 = fig.add_subplot(2, 2, 4)

ranks = [1, 3, 5, 10, 15, 20, 24]
contributions = [9.6, 23.5, 32.6, 79.6, 90.2, 97.5, 100]
expected_uniform = [r/24*100 for r in ranks]

ax4.plot(ranks, contributions, 'o-', linewidth=2, markersize=8, label='Observed')
ax4.plot(ranks, expected_uniform, '--', linewidth=2, label='Expected if uniform')
ax4.fill_between(ranks, contributions, expected_uniform, alpha=0.3, color='red',
                  label='Excess concentration')

ax4.axhline(y=50, color='gray', linestyle=':', alpha=0.5)
ax4.axhline(y=80, color='gray', linestyle=':', alpha=0.5)
ax4.set_xlabel('Number of Stations')
ax4.set_ylabel('Cumulative Contribution (%)')
ax4.set_title('Signal Concentration\n(Non-uniform distribution)')
ax4.legend()

# Annotate key points
ax4.annotate('Top 5 = 32.6%\n(vs 20.8% expected)', 
             xy=(5, 32.6), xytext=(7, 40),
             fontsize=9, arrowprops=dict(arrowstyle='->', color='black'))

# =============================================================================
# Final Status Box
# =============================================================================
fig.text(0.5, 0.02, 
         'STATUS: P3=VALIDATED | S1=CONSISTENT | UNDERPOWERING=CONFIRMED | NEXT=R1 Independent Validation',
         ha='center', fontsize=12, fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

plt.tight_layout(rect=[0, 0.05, 1, 0.95])

out_fig = DEBUG / 'RESEARCH_SUMMARY_VISUAL.png'
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
plt.close()

print(f'Saved: {out_fig}')
print('\nResearch summary visualization complete.')
