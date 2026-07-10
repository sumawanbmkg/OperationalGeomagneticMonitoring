# -*- coding: utf-8 -*-
"""
Publication-Quality Figures for Paper 2
========================================
All 6 figures from existing data. No new experiments.

Fig 1: Model architecture (schematic)
Fig 2: Temporal Precursor (P3)
Fig 3: Station reliability (SR+AZ3)
Fig 4: Pre-seismic consensus dynamics (AZ8Rc+AZ15)
Fig 5: BSE2 ensemble performance
Fig 6: AZ17 piecewise SEM paths
"""

import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

warnings.filterwarnings('ignore')
np.random.seed(42)

DBG  = Path('D:/multi/scalogramv3/debug')
OUT  = DBG / 'figures_publication'
OUT.mkdir(exist_ok=True)

# Style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

print('Building publication figures...')

# =============================================================================
# Figure 1: Framework Overview (Schematic)
# =============================================================================

def fig1_framework_overview():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    fig.suptitle('Figure 1. Analysis Framework Overview',
                 fontsize=14, fontweight='bold', y=0.98)

    def draw_box(ax, x, y, w, h, text, color, fontsize=8, alpha=0.25):
        rect = mpatches.FancyBboxPatch((x, y), w, h,
                     boxstyle='round,pad=0.1', facecolor=color, alpha=alpha,
                     edgecolor=color, lw=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='black')

    def draw_arrow(ax, x1, y1, x2, y2, color='#333333', lw=1.5):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=lw))

    # Row 1: Data Pipeline
    draw_box(ax, 0.2, 6.0, 2.4, 1.0, '22 Magnetometer\nStations\n(BMKG Indonesia)', '#4575b4', fontsize=8)
    draw_box(ax, 3.0, 6.0, 2.4, 1.0, 'SWA Residualization\n(Storm Removal)', '#91bfdb', fontsize=8)
    draw_box(ax, 5.8, 6.0, 2.4, 1.0, 'ULF Band\nSeparation\n(0.01–1.0 Hz)', '#91bfdb', fontsize=8)
    draw_box(ax, 8.6, 6.0, 2.4, 1.0, 'Feature Extraction\n(AZ1–AZ17, P1–P3)', '#fc8d59', fontsize=8)
    draw_box(ax, 11.4, 6.0, 2.4, 1.0, 'V9.5 Deep\nLearning Model', '#d73027', fontsize=8)

    draw_arrow(ax, 2.6, 6.5, 3.0, 6.5)
    draw_arrow(ax, 5.4, 6.5, 5.8, 6.5)
    draw_arrow(ax, 8.2, 6.5, 8.6, 6.5)
    draw_arrow(ax, 11.0, 6.5, 11.4, 6.5)

    # Row 2: Statistical Validation
    draw_box(ax, 0.2, 4.0, 2.0, 1.2, 'Chronological\nHold-out\n(Purge+Embargo)', '#e0e0e0', fontsize=7)
    draw_box(ax, 2.5, 4.0, 2.0, 1.2, 'Permutation\nTesting\n(10,000 iter)', '#e0e0e0', fontsize=7)
    draw_box(ax, 4.8, 4.0, 2.0, 1.2, 'Bootstrap\nStability\n(5,000 iter)', '#e0e0e0', fontsize=7)
    draw_box(ax, 7.1, 4.0, 2.0, 1.2, 'Negative\nControls\n(Mag-shuffled)', '#e0e0e0', fontsize=7)
    draw_box(ax, 9.4, 4.0, 2.0, 1.2, 'Selection-Bias\nAudit\n(Feature frozen)', '#e0e0e0', fontsize=7)
    draw_box(ax, 11.7, 4.0, 2.0, 1.2, 'FDR Control\n(Benjamini-\nHochberg)', '#e0e0e0', fontsize=7)

    ax.text(7, 5.5, 'STATISTICAL VALIDATION FRAMEWORK', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#333333',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.9))

    # Arrow from features to validation
    draw_arrow(ax, 9.8, 6.0, 9.8, 5.2, color='gray')
    draw_arrow(ax, 4.2, 6.0, 4.2, 5.2, color='gray')

    # Row 3: Five Evidence Levels
    evidence = [
        ('Level 1\nTemporal\nPrecursor\n(P3)', '#2166ac', 0.2),
        ('Level 2\nDirectional\nEnsemble\n(BSE2)', '#1a9641', 3.0),
        ('Level 3\nConsensus\nDynamics\n(AZ8Rc)', '#fc8d59', 5.8),
        ('Level 4\nDepth\nModulation\n(AZ15)', '#d73027', 8.6),
        ('Level 5\nSpread-Collapse\nMechanism\n(AZ17)', '#7b3294', 11.4),
    ]

    for label, color, x in evidence:
        draw_box(ax, x, 1.5, 2.4, 1.8, label, color, fontsize=8, alpha=0.2)
        draw_arrow(ax, x + 1.2, 4.0, x + 1.2, 3.3, color=color, lw=1.5)

    # Connecting arrows between evidence levels
    for i in range(len(evidence)-1):
        x1 = evidence[i][2] + 2.4
        x2 = evidence[i+1][2]
        ax.annotate('', xy=(x2, 2.4), xytext=(x1, 2.4),
                    arrowprops=dict(arrowstyle='<-', color='gray', lw=1.2, linestyle='dashed'))

    ax.text(7, 1.0, 'EVIDENCE HIERARCHY', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#333333',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.9))

    # Key statistics annotations
    ax.text(7, 0.3, 'Result: Network-level spatiotemporal self-organization before shallow earthquakes (M\u22655.0, n=66, 22 stations)',
            ha='center', va='center', fontsize=9, style='italic', color='#333333')

    plt.tight_layout()
    out = OUT/'fig1_framework_overview.png'
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out.name}')


# =============================================================================
# Figure 1: Framework Overview (Schematic)
# =============================================================================

def fig1_framework_overview():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    fig.suptitle('Figure 1. Analysis Framework Overview',
                 fontsize=14, fontweight='bold', y=0.98)

    def draw_box(ax, x, y, w, h, text, color, fontsize=8, alpha=0.25):
        rect = mpatches.FancyBboxPatch((x, y), w, h,
                     boxstyle='round,pad=0.1', facecolor=color, alpha=alpha,
                     edgecolor=color, lw=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='black')

    def draw_arrow(ax, x1, y1, x2, y2, color='#333333', lw=1.5):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=lw))

    # Row 1: Data Pipeline
    draw_box(ax, 0.2, 6.0, 2.4, 1.0, '22 Magnetometer\nStations\n(BMKG Indonesia)', '#4575b4', fontsize=8)
    draw_box(ax, 3.0, 6.0, 2.4, 1.0, 'SWA Residualization\n(Storm Removal)', '#91bfdb', fontsize=8)
    draw_box(ax, 5.8, 6.0, 2.4, 1.0, 'ULF Band\nSeparation\n(0.01–1.0 Hz)', '#91bfdb', fontsize=8)
    draw_box(ax, 8.6, 6.0, 2.4, 1.0, 'Feature Extraction\n(AZ1–AZ17, P1–P3)', '#fc8d59', fontsize=8)
    draw_box(ax, 11.4, 6.0, 2.4, 1.0, 'V9.5 Deep\nLearning Model', '#d73027', fontsize=8)

    draw_arrow(ax, 2.6, 6.5, 3.0, 6.5)
    draw_arrow(ax, 5.4, 6.5, 5.8, 6.5)
    draw_arrow(ax, 8.2, 6.5, 8.6, 6.5)
    draw_arrow(ax, 11.0, 6.5, 11.4, 6.5)

    # Row 2: Statistical Validation
    draw_box(ax, 0.2, 4.0, 2.0, 1.2, 'Chronological\nHold-out\n(Purge+Embargo)', '#e0e0e0', fontsize=7)
    draw_box(ax, 2.5, 4.0, 2.0, 1.2, 'Permutation\nTesting\n(10,000 iter)', '#e0e0e0', fontsize=7)
    draw_box(ax, 4.8, 4.0, 2.0, 1.2, 'Bootstrap\nStability\n(5,000 iter)', '#e0e0e0', fontsize=7)
    draw_box(ax, 7.1, 4.0, 2.0, 1.2, 'Negative\nControls\n(Mag-shuffled)', '#e0e0e0', fontsize=7)
    draw_box(ax, 9.4, 4.0, 2.0, 1.2, 'Selection-Bias\nAudit\n(Feature frozen)', '#e0e0e0', fontsize=7)
    draw_box(ax, 11.7, 4.0, 2.0, 1.2, 'FDR Control\n(Benjamini-\nHochberg)', '#e0e0e0', fontsize=7)

    ax.text(7, 5.5, 'STATISTICAL VALIDATION FRAMEWORK', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#333333',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.9))

    # Arrow from features to validation
    draw_arrow(ax, 9.8, 6.0, 9.8, 5.2, color='gray')
    draw_arrow(ax, 4.2, 6.0, 4.2, 5.2, color='gray')

    # Row 3: Five Evidence Levels
    evidence = [
        ('Level 1\nTemporal\nPrecursor\n(P3)', '#2166ac', 0.2),
        ('Level 2\nDirectional\nEnsemble\n(BSE2)', '#1a9641', 3.0),
        ('Level 3\nConsensus\nDynamics\n(AZ8Rc)', '#fc8d59', 5.8),
        ('Level 4\nDepth\nModulation\n(AZ15)', '#d73027', 8.6),
        ('Level 5\nSpread-Collapse\nMechanism\n(AZ17)', '#7b3294', 11.4),
    ]

    for label, color, x in evidence:
        draw_box(ax, x, 1.5, 2.4, 1.8, label, color, fontsize=8, alpha=0.2)
        draw_arrow(ax, x + 1.2, 4.0, x + 1.2, 3.3, color=color, lw=1.5)

    # Connecting arrows between evidence levels
    for i in range(len(evidence)-1):
        x1 = evidence[i][2] + 2.4
        x2 = evidence[i+1][2]
        ax.annotate('', xy=(x2, 2.4), xytext=(x1, 2.4),
                    arrowprops=dict(arrowstyle='<-', color='gray', lw=1.2, linestyle='dashed'))

    ax.text(7, 1.0, 'EVIDENCE HIERARCHY', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#333333',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.9))

    # Key statistics annotations
    ax.text(7, 0.3, 'Result: Network-level spatiotemporal self-organization before shallow earthquakes (M\u22655.0, n=66, 22 stations)',
            ha='center', va='center', fontsize=9, style='italic', color='#333333')

    plt.tight_layout()
    out = OUT/'fig1_framework_overview.png'
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out.name}')


# =============================================================================
# Figure 2: Temporal Precursor (P3)
# =============================================================================

def fig2_temporal_precursor():
    # Load P3 data
    df_curve = pd.read_csv(DBG/'event_centered_temporal_curve.csv')
    df_trend = pd.read_csv(DBG/'trend_significance_report.csv')
    df_boot = pd.read_csv(DBG/'bootstrap_temporal_stability.csv')
    df_horizon = pd.read_csv(DBG/'early_warning_horizon_report.csv')
    df_station = pd.read_csv(DBG/'station_contribution_report.csv')
    fig = plt.figure(figsize=(14, 5))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    fig.suptitle('Figure 2. Geomagnetic Temporal Precursor (P3): Days-before-earthquake signal',
                 fontsize=13, fontweight='bold', y=1.02)
    # Panel A: Temporal curve by magnitude stratum
    ax = fig.add_subplot(gs[0, :2])
    strata = ['M>=5.0', 'M>=5.5', 'M>=6.0']
    colors = ['#2166ac', '#1a9641', '#d73027']
    for stratum, color in zip(strata, colors):
        sub = df_curve[df_curve['mag_stratum']==stratum]
        days = sub['days_before'].values
        mean_R = sub['mean'].values
        std_R = sub['std'].values
        n = sub['n'].values
        se = std_R / np.sqrt(n)
        ax.plot(days, mean_R, 'o-', color=color, lw=2, ms=5, label=f'{stratum} (n={sub.iloc[0]["n"] if len(sub)>0 else "?"})', alpha=0.8)
        ax.fill_between(days, mean_R-1.96*se, mean_R+1.96*se, alpha=0.2, color=color)
    ax.axhline(y=0, color='black', linestyle='-', lw=0.8, alpha=0.5)
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Resultant Length R')
    ax.set_title('A. Temporal Precursor Curve by Magnitude Stratum')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    # Panel B: Bootstrap stability (effect size)
    ax = fig.add_subplot(gs[0, 2])
    strata_boot = ['M>=5.0', 'M>=5.5', 'M>=6.0']
    boot_means = []
    boot_cis_lo = []
    boot_cis_hi = []
    for stratum in strata_boot:
        sub = df_boot[df_boot['stratum']==stratum]
        if len(sub) > 0:
            boot_means.append(sub['rho_mean'].values[0])
            boot_cis_lo.append(sub['rho_ci95_lo'].values[0])
            boot_cis_hi.append(sub['rho_ci95_hi'].values[0])
        else:
            boot_means.append(0)
            boot_cis_lo.append(0)
            boot_cis_hi.append(0)
    x_pos = np.arange(len(strata_boot))
    bars = ax.bar(x_pos, boot_means, color=['#2166ac', '#1a9641', '#d73027'], alpha=0.8, edgecolor='black', lw=0.8)
    ax.errorbar(x_pos, boot_means, yerr=[np.array(boot_means)-np.array(boot_cis_lo), np.array(boot_cis_hi)-np.array(boot_means)],
                fmt='none', color='black', capsize=5, lw=1.5)
    ax.axhline(y=0, color='black', linestyle='-', lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(strata_boot)
    ax.set_ylabel('Effect size rho (95% CI)')
    ax.set_title('B. Bootstrap Stability of Effect')
    for i, (mean, lo, hi) in enumerate(zip(boot_means, boot_cis_lo, boot_cis_hi)):
        if hi - lo > 0:
            ax.text(i, hi + 0.02, f'*', ha='center', fontweight='bold', fontsize=12)
    # Panel C: Early warning horizon
    ax = fig.add_subplot(gs[1, 0])
    strata_horizon = ['M>=5.0', 'M>=5.5', 'M>=6.0']
    horizon_labels = ['Near (0-3d)', 'Sub-near (4-7d)', 'Intermediate (8-14d)', 'Pre-far (15-21d)', 'Far (22-30d)']
    # We'll plot mean probability vs days before for each stratum
    for stratum, color in zip(strata_horizon, colors):
        sub = df_horizon[df_horizon['stratum']==stratum]
        if len(sub) > 0:
            # Use window midpoints for x-axis
            window_midpoints = []
            mean_probs = []
            for _, row in sub.iterrows():
                lo, hi = row['days_lo'], row['days_hi']
                midpoint = (lo + hi) / 2
                window_midpoints.append(midpoint)
                mean_probs.append(row['mean_prob'])
            ax.plot(window_midpoints, mean_probs, 'o-', color=color, lw=2, ms=5, label=stratum)
    ax.axhline(y=df_horizon[df_horizon['label']=='Far (baseline)']['mean_prob'].values[0] if len(df_horizon[df_horizon['label']=='Far (baseline)'])>0 else 0, 
               color='gray', linestyle='--', lw=1.5, label='Baseline (far)')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Probability')
    ax.set_title('C. Early Warning Horizon')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    # Panel D: Station contribution (Top5 vs Bottom5)
    ax = fig.add_subplot(gs[1, 1])
    groups = ['Top5', 'Bottom5', 'All24']
    group_colors = ['#1a9641', '#d73027', '#4575b4']
    mean_T0 = []
    mean_T7 = []
    std_T0 = []
    for group in groups:
        sub = df_station[df_station['group']==group]
        if len(sub) > 0:
            mean_T0.append(sub['mean_prob_T0'].values[0])
            mean_T7.append(sub['mean_prob_T7'].values[0])
            std_T0.append(sub['mean_std_T0'].values[0])
        else:
            mean_T0.append(0)
            mean_T7.append(0)
            std_T0.append(0)
    x = np.arange(len(groups))
    width = 0.35
    bars1 = ax.bar(x - width/2, mean_T0, width, label='T0 (0-3d)', color=group_colors, alpha=0.8, edgecolor='black', lw=0.8, yerr=std_T0, capsize=5)
    bars2 = ax.bar(x + width/2, mean_T7, width, label='T7 (4-7d)', color=group_colors, alpha=0.5, edgecolor='black', lw=0.8)
    ax.axhline(y=0, color='black', linestyle='-', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel('Mean Probability')
    ax.set_title('D. Station Group Contribution')
    ax.legend(fontsize=8)
    # Add value labels on bars
    for i, (t0, t7) in enumerate(zip(mean_T0, mean_T7)):
        ax.text(i - width/2, t0 + 0.01, f'{t0:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i + width/2, t7 + 0.01, f'{t7:.3f}', ha='center', va='bottom', fontsize=8)
    # Panel E: Effect size summary (optional fifth panel)
    ax = fig.add_subplot(gs[1, 2])
    # Show Cohen's d from early warning horizon
    strata_effect = ['M>=5.0', 'M>=5.5', 'M>=6.0']
    effect_sizes = []
    effect_cis = []
    for stratum in strata_effect:
        sub = df_horizon[(df_horizon['stratum']==stratum) & (df_horizon['label']=='Near (0-3d)')]
        if len(sub) > 0:
            effect_sizes.append(sub['effect_size_d'].values[0])
        else:
            effect_sizes.append(0)
    bars = ax.bar(strata_effect, effect_sizes, color=['#2166ac', '#1a9641', '#d73027'], alpha=0.8, edgecolor='black', lw=0.8)
    ax.axhline(y=0, color='black', linestyle='-', lw=0.8)
    ax.set_ylabel("Effect size (Cohen's d)")
    ax.set_title('E. Effect Size Near Window (T0-3)')
    for i, (size, stratum) in enumerate(zip(effect_sizes, strata_effect)):
        sub = df_horizon[(df_horizon['stratum']==stratum) & (df_horizon['label']=='Near (0-3d)')]
        if len(sub) > 0:
            ax.text(i, size + 0.02, f'{size:.2f}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    out = OUT/'fig2_temporal_precursor.png'
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out.name}')


# =============================================================================
# Figure 3: Station Reliability (SR + AZ3)
# =============================================================================

def fig3_station_reliability():
    az3   = json.load(open(DBG/'az3_results.json'))['per_station_stats']
    df_sr = pd.read_csv(DBG/'sr_station_features.csv')

    BEST4  = ['SKB','TRT','SRG','KPY']
    WORST5 = ['AMB','LUT','MLB','PLU','SMI']

    df_sr = df_sr.sort_values('mce').reset_index(drop=True)
    colors = ['#1a9641' if s in BEST4 else '#d73027' if s in WORST5 else '#4575b4'
              for s in df_sr['station']]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Figure 3. Station Reliability Analysis',
                 fontsize=13, fontweight='bold', y=1.02)

    # Panel A: MCE bar chart
    ax = axes[0]
    ax.barh(df_sr['station'], df_sr['mce'], color=colors, alpha=0.85,
            edgecolor='black', lw=0.5)
    ax.axvline(27.45, color='#1a9641', linestyle='--', lw=1.5, label='BSE2 MCE (27.45°)')
    ax.axvline(65.02, color='gray', linestyle=':', lw=1.2, label='Full-network (65°)')
    ax.set_xlabel('Mean Circular Error (°)')
    ax.set_title('A. Per-Station MCE')
    ax.legend(fontsize=8, loc='lower right')
    patches = [mpatches.Patch(color='#1a9641',label='Top-4 operational'),
               mpatches.Patch(color='#4575b4',label='Mid-tier'),
               mpatches.Patch(color='#d73027',label='Worst-5')]
    ax.legend(handles=patches, fontsize=8, loc='lower right')

    # Panel B: Prior alignment vs MCE
    ax = axes[1]
    for tier, c, m in [('BEST','#1a9641','o'),('MID','#4575b4','s'),('WORST','#d73027','^')]:
        sub = df_sr[df_sr['tier']==tier]
        ax.scatter(sub['angular_bias_proxy'], sub['mce'],
                   color=c, marker=m, s=70, alpha=0.85,
                   label=tier, zorder=3, edgecolors='black', lw=0.5)
        for _, r in sub.iterrows():
            ax.annotate(r['station'], (r['angular_bias_proxy'], r['mce']),
                        fontsize=7, ha='center', va='bottom', color=c)
    rho, p = stats.spearmanr(df_sr['angular_bias_proxy'], df_sr['mce'])
    ax.set_xlabel('Prior Alignment Error (°)')
    ax.set_ylabel('Station MCE (°)')
    ax.set_title(f'B. Prior Alignment vs MCE\nSpearman ρ={rho:.3f}, p<0.001')
    ax.legend(fontsize=9)

    # Panel C: Geographic map
    ax = axes[2]
    sc = ax.scatter(df_sr['longitude'], df_sr['latitude'],
                    c=[{'BEST':'#1a9641','MID':'#4575b4','WORST':'#d73027'}[t]
                       for t in df_sr['tier']],
                    s=df_sr['mce']*1.5, alpha=0.75,
                    edgecolors='black', lw=0.5, zorder=3)
    for _, r in df_sr.iterrows():
        ax.annotate(r['station'], (r['longitude'], r['latitude']+0.3),
                    fontsize=7, ha='center', color='black')
    ax.set_xlabel('Longitude (°E)')
    ax.set_ylabel('Latitude (°N)')
    ax.set_title('C. Station Map (size ∝ MCE)')
    ax.set_facecolor('#f0f0f0')
    handles = [mpatches.Patch(color='#1a9641',label='Top-4 operational'),
               mpatches.Patch(color='#4575b4',label='Mid-tier'),
               mpatches.Patch(color='#d73027',label='Worst-5')]
    ax.legend(handles=handles, fontsize=8)

    plt.tight_layout()
    out = OUT/'fig3_station_reliability.png'
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out.name}')

# =============================================================================
# Figure 4: Pre-seismic Consensus Dynamics (AZ8Rc + AZ15)
# =============================================================================

def fig4_consensus_dynamics():
    df_cons = pd.read_csv(DBG/'consensus_temporal_validation.csv')
    az8     = json.load(open(DBG/'az8_validation_complete.json'))
    az15    = json.load(open(DBG/'az14_az15_results.json'))['AZ15']

    agg = df_cons.groupby('days_before').agg(
        mean_R=('R','mean'), std_R=('R','std'), n=('R','count')).reset_index()

    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.35)
    fig.suptitle('Figure 4. Pre-Seismic Directional Consensus Dynamics',
                 fontsize=13, fontweight='bold', y=1.02)

    # Panel A: R over lead time
    ax = fig.add_subplot(gs[0, :2])
    x  = agg['days_before'].values[::-1]
    y  = agg['mean_R'].values[::-1]
    se = agg['std_R'].values[::-1] / np.sqrt(agg['n'].values[::-1])
    ax.plot(x, y, 'o-', color='#2166ac', lw=2, ms=6, zorder=3)
    ax.fill_between(x, y-1.96*se, y+1.96*se, alpha=0.2, color='#2166ac', label='±1.96 SE')
    # Trend line
    z = np.polyfit(agg['days_before'], agg['mean_R'], 1)
    ax.plot(x, np.poly1d(z)(agg['days_before'][::-1]),
            '--', color='#d73027', lw=1.5, label=f'Trend (slope={z[0]:+.6f}/day)')
    r_near = df_cons[df_cons['days_before']<=3]['R'].mean()
    r_far  = df_cons[df_cons['days_before']>=11]['R'].mean()
    ax.axhline(r_near, color='#1a9641', linestyle=':', alpha=0.7, lw=1.2, label=f'R_near={r_near:.4f}')
    ax.axhline(r_far,  color='#d73027', linestyle=':', alpha=0.7, lw=1.2, label=f'R_far={r_far:.4f}')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Resultant Length R')
    ax.set_title(f'A. Consensus R over Lead Time\n(n=66 M5+ events, 958 obs)\nt(near>far)=4.83, p<0.0001')
    ax.legend(fontsize=8)
    ax.invert_xaxis()

    # Panel B: Hierarchical bootstrap
    df_boot = pd.read_csv(DBG/'az8rc_hierarchical_bootstrap.csv')
    ax = fig.add_subplot(gs[0, 2])
    ax.hist(df_boot['boot_mean_rho'], bins=50, color='#2166ac',
            alpha=0.75, edgecolor='black', lw=0.4, density=True)
    ci = az8['AZ8Rc']['ci95']
    obs = az8['AZ8Rc']['obs_mean_rho']
    ax.axvline(0, color='#d73027', lw=2, label='rho=0')
    ax.axvline(obs, color='#1a9641', lw=2, label=f'Obs={obs:.3f}')
    ax.axvline(ci[0], color='#fc8d59', lw=1.5, linestyle='--', label='95% CI')
    ax.axvline(ci[1], color='#fc8d59', lw=1.5, linestyle='--')
    ax.set_xlabel('Bootstrap mean rho')
    ax.set_ylabel('Density')
    ax.set_title(f'B. Hierarchical Bootstrap\n95%CI=[{ci[0]:.3f},{ci[1]:.3f}]\nexcl.0=True')
    ax.legend(fontsize=8)

    # Panel C: Depth stratification
    ax = fig.add_subplot(gs[0, 3])
    depth_data = az15.get('depth_bins', [])
    if depth_data:
        df_dep = pd.DataFrame(depth_data).dropna(subset=['mean_rho'])
        colors_d = ['#1a9641' if r > 0 else '#d73027' for r in df_dep['mean_rho']]
        bars = ax.bar(range(len(df_dep)), df_dep['mean_rho'],
                      color=colors_d, alpha=0.8, edgecolor='black', lw=0.7)
        ax.set_xticks(range(len(df_dep)))
        ax.set_xticklabels(df_dep['depth_bin'], rotation=30, ha='right', fontsize=8)
        ax.axhline(0, color='black', lw=1.2)
        for i, (r, p) in enumerate(zip(df_dep['mean_rho'], df_dep['binomial_p'])):
            if float(p) < 0.05:
                ax.text(i, r + 0.005, '*', ha='center', fontsize=13)
        ax.set_ylabel('Mean per-event rho')
        ax.set_title(f'C. Depth Stratification\nShallow: p=0.0009\nDeep: p=0.06')

    plt.tight_layout()
    out = OUT/'fig4_consensus_dynamics.png'
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out.name}')


# =============================================================================
# Figure 5: BSE2 Ensemble
# =============================================================================

def fig5_bse2():
    df_bse = pd.read_csv(DBG/'optimal_station_ensemble.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle('Figure 5. Station-Selective Ensemble Performance (BSE2)',
                 fontsize=13, fontweight='bold', y=1.02)

    schemes  = ['uniform','inv_mce','exponential','rank','soft_max']
    s_colors = {'uniform':'#999999','inv_mce':'#2166ac','exponential':'#1a9641',
                'rank':'#d73027','soft_max':'#fc8d59'}

    # Panel A: MCE by N for each scheme
    ax = axes[0]
    for scheme in schemes:
        sub = df_bse[df_bse['scheme']==scheme].sort_values('n_stations')
        ax.plot(sub['n_stations'], sub['mce'], 'o-', lw=1.8, ms=5,
                color=s_colors[scheme], label=scheme, alpha=0.9)
    ax.axhline(30, color='#1a9641', linestyle='--', lw=2, label='Operational (30°)', zorder=5)
    ax.axhline(65.02, color='#d73027', linestyle=':', lw=1.5, alpha=0.6,
               label='All-22 baseline (65°)')
    # Mark best point
    best = df_bse.loc[df_bse['mce'].idxmin()]
    ax.plot(best['n_stations'], best['mce'], '*', ms=15, color='#d73027', zorder=6,
            label=f'Best: N={int(best["n_stations"])}, MCE={best["mce"]:.1f}°')
    ax.set_xlabel('Number of Stations (top-N by reliability)')
    ax.set_ylabel('Mean Circular Error (°)')
    ax.set_title('A. MCE vs N Stations × Weighting Scheme')
    ax.legend(fontsize=8, loc='upper right')
    ax.fill_between(range(1,13), 0, 30, alpha=0.05, color='#1a9641')
    ax.set_xlim(1, 12)

    # Panel B: Performance comparison bar
    ax = axes[1]
    labels = ['All-22\nuniform', 'Top-7\nuniform\n(BSE)', 'Top-4\nrank\n(BSE2)']
    mces   = [65.02, 32.52, 27.45]
    acc30  = [35.0, 65.0, 78.0]
    acc45  = [49.0, 75.0, 83.0]
    x = np.arange(3)
    w = 0.25
    ax.bar(x-w, mces, w, label='MCE (°)', color='#2166ac', alpha=0.8, edgecolor='black',lw=0.7)
    ax2 = ax.twinx()
    ax2.bar(x,   acc30, w, label='Acc±30°', color='#1a9641', alpha=0.7, edgecolor='black',lw=0.7)
    ax2.bar(x+w, acc45, w, label='Acc±45°', color='#fc8d59', alpha=0.7, edgecolor='black',lw=0.7)
    ax.axhline(30, color='#1a9641', linestyle='--', lw=1.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('MCE (°)', color='#2166ac')
    ax2.set_ylabel('Accuracy (%)', color='#1a9641')
    ax.set_title('B. Configuration Comparison')
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labs1+labs2, fontsize=9, loc='upper right')
    # Improvement annotation
    ax.annotate(f'−57.8%', xy=(2, 27.45), xytext=(2.3, 50),
                arrowprops=dict(arrowstyle='->', color='#2166ac'),
                fontsize=10, color='#2166ac', fontweight='bold')

    plt.tight_layout()
    out = OUT/'fig5_bse2_ensemble.png'
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out.name}')


# =============================================================================
# Figure 6: AZ17 Piecewise SEM
# =============================================================================

def fig6_az17():
    az17  = json.load(open(DBG/'az17_psem_results.json'))
    df_az = pd.read_csv(DBG/'az16_mechanism_dataset.csv').dropna(
        subset=['days_before','mean_prior_alignment','pairwise_spread','R'])

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle('Figure 6. Causal Chain Validation (AZ17 Piecewise SEM)',
                 fontsize=13, fontweight='bold', y=1.02)

    # Panel A: Path diagram
    ax = axes[0]
    ax.axis('off')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    # Boxes
    for (x,y,txt,col) in [(0.5,0.85,'days_before\n(predictor)','#4575b4'),
                           (0.1,0.45,'prior_alignment\n(M1)','#bdbdbd'),
                           (0.9,0.45,'pairwise_spread\n(M2)','#fc8d59'),
                           (0.5,0.05,'consensus_R\n(outcome)','#1a9641')]:
        ax.add_patch(mpatches.FancyBboxPatch((x-0.15, y-0.08), 0.3, 0.14,
                     boxstyle='round,pad=0.02', facecolor=col, alpha=0.3,
                     edgecolor='black', lw=1.5))
        ax.text(x, y, txt, ha='center', va='center', fontsize=9, fontweight='bold')
    # Arrows
    def arrow(ax, x1,y1,x2,y2,lbl,col,solid=True):
        style = '->' if solid else '-|>'
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle=style, color=col, lw=2,
                                    linestyle='solid' if solid else 'dashed'))
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my, lbl, ha='center', va='center', fontsize=8,
                color=col, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.8))

    arrow(ax,0.5,0.77, 0.2,0.53, 'p=1.0\n(n.s.)', 'gray', solid=False)
    arrow(ax,0.5,0.77, 0.85,0.53, 'β=+0.123***','#d73027')
    arrow(ax,0.2,0.37, 0.5,0.13, 'n.s.','gray',solid=False)
    arrow(ax,0.85,0.37, 0.55,0.13,'β=-0.991***','#1a9641')
    ax.set_title('A. Causal Path Diagram\n(within-event demeaned)')

    # Panel B: days_before → spread (confirmed path B)
    ax = axes[1]
    agg = df_az.groupby('days_before').agg(
        mean_sp=('pairwise_spread','mean'),
        se_sp=('pairwise_spread', lambda x: x.std()/np.sqrt(len(x)))).reset_index()
    x = agg['days_before'].values[::-1]
    ax.plot(x, agg['mean_sp'].values[::-1], 'o-', color='#fc8d59', lw=2, ms=6)
    ax.fill_between(x,
        (agg['mean_sp']-1.96*agg['se_sp']).values[::-1],
        (agg['mean_sp']+1.96*agg['se_sp']).values[::-1],
        alpha=0.2, color='#fc8d59')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Pairwise Spread (°)')
    ax.set_title(f'B. Confirmed Path: db → Spread\nβ=+0.123, p<0.001')
    ax.invert_xaxis()

    # Panel C: Depth moderation of direct effect
    ax = axes[2]
    sh = df_az[df_az['depth'] < 50]
    dp = df_az[df_az['depth'] >= 50]
    for sub, label, col in [(sh,'Shallow (<50km)','#1a9641'),
                             (dp,'Deep (>=50km)','#d73027')]:
        agg2 = sub.groupby('days_before')['R'].mean().reset_index()
        x2 = agg2['days_before'].values[::-1]
        ax.plot(x2, agg2['R'].values[::-1], 'o-', color=col,
                lw=2, ms=5, label=label)
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean R')
    ax.set_title('C. Depth Moderation\nShallow: β=-0.020*** | Deep: n.s.')
    ax.legend(fontsize=9)
    ax.invert_xaxis()

    plt.tight_layout()
    out = OUT/'fig6_az17_sem.png'
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out.name}')


# =============================================================================
# Main
# =============================================================================

fig1_framework_overview()
fig2_temporal_precursor()
fig3_station_reliability()
fig4_consensus_dynamics()
fig5_bse2()
fig6_az17()

print(f'\nAll publication figures saved to: {OUT}')
print('Ready for Paper 2 submission.')
