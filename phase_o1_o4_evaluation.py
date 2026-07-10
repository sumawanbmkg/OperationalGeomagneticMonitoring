# -*- coding: utf-8 -*-
"""
Phase O1A/O1B/O2/O3/O4 — Threshold-Free Evaluation
=====================================================
LABEL_TYPE = PROXY  (Magnitude >= 5.0 → label=1)
All metrics are threshold-free or explicitly noted as threshold-dependent.

O1A  ROC-AUC
O1B  PR-AUC
O2   Calibration (Reliability Diagram, Brier Score, ECE)
O3   Probability Distribution Analysis
O4   Checkpoint Ranking
"""

import json, datetime, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings('ignore')

BASE      = Path('D:/multi/scalogramv3')
DEBUG_DIR = BASE / 'debug'
FIG_DIR   = DEBUG_DIR / 'figures_o1_o4'
FIG_DIR.mkdir(parents=True, exist_ok=True)

PRED_FILES = {
    'best_entropy':    BASE / 'predictions_best_entropy.csv',
    'best_validation': BASE / 'predictions_best_validation.csv',
    'final':           BASE / 'predictions_final.csv',
}
CATALOG = BASE / '2026_blindtest_sanitized.csv'
LABEL_RULE = 'Magnitude >= 5.0'

# ── Load data ─────────────────────────────────────────────────────────────
df_cat = pd.read_csv(CATALOG)
if 'Event ID' in df_cat.columns:
    df_cat = df_cat.rename(columns={'Event ID': 'event_id',
                                    'Date time': 'timestamp'})
df_cat['Magnitude'] = pd.to_numeric(df_cat['Magnitude'], errors='coerce')
df_cat['gt_label']  = (df_cat['Magnitude'] >= 5.0).astype(int)

preds = {}
for name, path in PRED_FILES.items():
    if path.is_file():
        df_p = pd.read_csv(path)
        merged = df_p.merge(
            df_cat[['event_id', 'gt_label', 'Magnitude']],
            on='event_id', how='left')
        preds[name] = merged

COLORS = {'best_entropy': '#1f77b4', 'best_validation': '#ff7f0e', 'final': '#2ca02c'}
N_POS = int(df_cat['gt_label'].sum())
N_NEG = int((df_cat['gt_label'] == 0).sum())
print(f'GT: {N_POS} positive (M>=5), {N_NEG} negative (M<5)')
print(f'Checkpoints loaded: {list(preds.keys())}')


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def roc_curve_manual(y_true, y_score):
    thresholds = np.sort(np.unique(y_score))[::-1]
    tprs, fprs = [0.0], [0.0]
    P = y_true.sum(); N = len(y_true) - P
    for th in thresholds:
        pred = (y_score >= th).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        tprs.append(tp / P if P > 0 else 0)
        fprs.append(fp / N if N > 0 else 0)
    tprs.append(1.0); fprs.append(1.0)
    return np.array(fprs), np.array(tprs), thresholds

def pr_curve_manual(y_true, y_score):
    thresholds = np.sort(np.unique(y_score))[::-1]
    precisions, recalls = [], []
    P = y_true.sum()
    for th in thresholds:
        pred = (y_score >= th).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(prec); recalls.append(rec)
    return np.array(recalls), np.array(precisions), thresholds

def auc_trapz(x, y):
    order = np.argsort(x)
    _trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return float(_trapz(y[order], x[order]))

def brier_score(y_true, y_prob):
    return float(np.mean((y_prob - y_true) ** 2))

def ece_score(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i+1])
        if mask.sum() == 0:
            bin_data.append({'bin_mid': (bins[i]+bins[i+1])/2,
                             'count': 0, 'mean_conf': 0, 'mean_acc': 0})
            continue
        mean_conf = float(y_prob[mask].mean())
        mean_acc  = float(y_true[mask].mean())
        ece += (mask.sum() / len(y_true)) * abs(mean_conf - mean_acc)
        bin_data.append({'bin_mid': (bins[i]+bins[i+1])/2,
                         'count': int(mask.sum()),
                         'mean_conf': round(mean_conf, 4),
                         'mean_acc':  round(mean_acc, 4)})
    return float(ece), bin_data


# ─────────────────────────────────────────────────────────────────────────────
# O1A — ROC-AUC  |  O1B — PR-AUC
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('O1A — ROC-AUC  |  O1B — PR-AUC')
print('='*70)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
ax_roc, ax_pr = axes

# Baseline
ax_roc.plot([0,1],[0,1],'k--',lw=0.8,label='Random (AUC=0.50)')
baseline_pr = N_POS / (N_POS + N_NEG)
ax_pr.axhline(baseline_pr, color='k', ls='--', lw=0.8,
              label=f'Random (AP={baseline_pr:.3f})')

roc_results = {}
pr_results  = {}

for name, df_p in preds.items():
    y_true = df_p['gt_label'].values
    y_prob = df_p['predicted_detection_probability'].values
    col    = COLORS[name]

    # ROC
    fprs, tprs, _ = roc_curve_manual(y_true, y_prob)
    roc_auc = auc_trapz(fprs, tprs)
    roc_results[name] = round(roc_auc, 4)
    ax_roc.plot(fprs, tprs, color=col, lw=1.8,
                label=f'{name}  AUC={roc_auc:.4f}')

    # PR
    recalls, precisions, _ = pr_curve_manual(y_true, y_prob)
    pr_auc = auc_trapz(recalls, precisions)
    pr_results[name] = round(pr_auc, 4)
    ax_pr.plot(recalls, precisions, color=col, lw=1.8,
               label=f'{name}  AP={pr_auc:.4f}')

    print(f'  {name:<20} ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}')

ax_roc.set_xlabel('False Positive Rate'); ax_roc.set_ylabel('True Positive Rate')
ax_roc.set_title('O1A — ROC Curve\n(LABEL_TYPE=PROXY, M≥5.0)')
ax_roc.legend(fontsize=8); ax_roc.grid(alpha=0.3)

ax_pr.set_xlabel('Recall'); ax_pr.set_ylabel('Precision')
ax_pr.set_title('O1B — Precision-Recall Curve\n(LABEL_TYPE=PROXY, M≥5.0)')
ax_pr.legend(fontsize=8); ax_pr.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / 'o1_roc_pr_curves.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'  -> Saved: o1_roc_pr_curves.png')


# ─────────────────────────────────────────────────────────────────────────────
# O2 — Calibration: Reliability Diagram, Brier Score, ECE
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('O2 — CALIBRATION ANALYSIS')
print('='*70)

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
cal_results = {}

for i, (name, df_p) in enumerate(preds.items()):
    y_true = df_p['gt_label'].values
    y_prob = df_p['predicted_detection_probability'].values
    col    = COLORS[name]

    bs          = brier_score(y_true, y_prob)
    ece, bins_d = ece_score(y_true, y_prob, n_bins=10)

    cal_results[name] = {
        'brier_score': round(bs, 6),
        'ece':         round(ece, 6),
        'bin_data':    bins_d,
    }
    print(f'  {name:<20} Brier={bs:.6f}  ECE={ece:.6f}')

    # Reliability diagram
    ax = axes2[i]
    bin_mids  = [b['bin_mid']  for b in bins_d if b['count'] > 0]
    mean_conf = [b['mean_conf'] for b in bins_d if b['count'] > 0]
    mean_acc  = [b['mean_acc']  for b in bins_d if b['count'] > 0]
    counts    = [b['count']     for b in bins_d if b['count'] > 0]

    ax.plot([0,1],[0,1],'k--',lw=0.8,label='Perfect calibration')
    sc = ax.scatter(mean_conf, mean_acc, c=counts, cmap='YlOrRd',
                    s=80, zorder=5, edgecolors='black', linewidths=0.4)
    ax.plot(mean_conf, mean_acc, color=col, lw=1.4, alpha=0.7)
    plt.colorbar(sc, ax=ax, label='Count')
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title(f'{name}\nBrier={bs:.4f}  ECE={ece:.4f}')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax.set_xlim(0,1); ax.set_ylim(0,1)

plt.suptitle('O2 — Reliability Diagrams (LABEL_TYPE=PROXY, M≥5.0)',
             fontsize=11, y=1.01)
plt.tight_layout()
fig2.savefig(FIG_DIR / 'o2_calibration.png', dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  -> Saved: o2_calibration.png')


# ─────────────────────────────────────────────────────────────────────────────
# O3 — Probability Distribution Analysis
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('O3 — PROBABILITY DISTRIBUTION ANALYSIS')
print('='*70)

fig3, axes3 = plt.subplots(2, 3, figsize=(15, 9))
dist_results = {}

for i, (name, df_p) in enumerate(preds.items()):
    y_true = df_p['gt_label'].values
    y_prob = df_p['predicted_detection_probability'].values
    col    = COLORS[name]

    prob_pos = y_prob[y_true == 1]
    prob_neg = y_prob[y_true == 0]

    # Separation metrics
    sep_mean = float(prob_pos.mean() - prob_neg.mean()) if len(prob_pos) > 0 else 0
    sep_std  = float(prob_pos.std())  if len(prob_pos) > 0 else 0

    # KS statistic (manual)
    all_vals = np.sort(np.unique(y_prob))
    ks_stat  = 0.0
    for v in all_vals:
        cdf_pos = float((prob_pos <= v).mean()) if len(prob_pos) > 0 else 0
        cdf_neg = float((prob_neg <= v).mean()) if len(prob_neg) > 0 else 0
        ks_stat = max(ks_stat, abs(cdf_pos - cdf_neg))

    dist_results[name] = {
        'n_positive':       int(len(prob_pos)),
        'n_negative':       int(len(prob_neg)),
        'prob_all_mean':    round(float(y_prob.mean()), 6),
        'prob_all_std':     round(float(y_prob.std()),  6),
        'prob_all_min':     round(float(y_prob.min()),  6),
        'prob_all_max':     round(float(y_prob.max()),  6),
        'prob_pos_mean':    round(float(prob_pos.mean()), 6) if len(prob_pos) > 0 else None,
        'prob_pos_std':     round(float(prob_pos.std()),  6) if len(prob_pos) > 0 else None,
        'prob_neg_mean':    round(float(prob_neg.mean()), 6) if len(prob_neg) > 0 else None,
        'prob_neg_std':     round(float(prob_neg.std()),  6) if len(prob_neg) > 0 else None,
        'separation_mean':  round(sep_mean, 6),
        'ks_statistic':     round(ks_stat,  6),
    }

    print(f'  {name:<20} '
          f'pos_mean={prob_pos.mean():.4f}  neg_mean={prob_neg.mean():.4f}  '
          f'sep={sep_mean:.4f}  KS={ks_stat:.4f}')

    # Row 0: histogram by class
    ax_hist = axes3[0, i]
    bins = np.linspace(y_prob.min() - 0.01, y_prob.max() + 0.01, 30)
    if len(prob_neg) > 0:
        ax_hist.hist(prob_neg, bins=bins, alpha=0.6, color='steelblue',
                     label=f'M<5 (n={len(prob_neg)})', density=True)
    if len(prob_pos) > 0:
        ax_hist.hist(prob_pos, bins=bins, alpha=0.6, color='tomato',
                     label=f'M≥5 (n={len(prob_pos)})', density=True)
    ax_hist.set_title(f'{name}\nKS={ks_stat:.4f}  sep={sep_mean:.4f}')
    ax_hist.set_xlabel('Predicted Probability')
    ax_hist.set_ylabel('Density')
    ax_hist.legend(fontsize=7); ax_hist.grid(alpha=0.3)

    # Row 1: CDF by class
    ax_cdf = axes3[1, i]
    for arr, lbl, c in [(prob_neg, 'M<5', 'steelblue'),
                        (prob_pos, 'M≥5', 'tomato')]:
        if len(arr) > 0:
            xs = np.sort(arr)
            ys = np.arange(1, len(xs)+1) / len(xs)
            ax_cdf.plot(xs, ys, color=c, lw=1.6, label=lbl)
    ax_cdf.set_title(f'{name} — CDF')
    ax_cdf.set_xlabel('Predicted Probability')
    ax_cdf.set_ylabel('Cumulative Fraction')
    ax_cdf.legend(fontsize=7); ax_cdf.grid(alpha=0.3)

plt.suptitle('O3 — Probability Distribution by Class (LABEL_TYPE=PROXY)',
             fontsize=11, y=1.01)
plt.tight_layout()
fig3.savefig(FIG_DIR / 'o3_distribution.png', dpi=200, bbox_inches='tight')
plt.close(fig3)
print(f'  -> Saved: o3_distribution.png')


# ─────────────────────────────────────────────────────────────────────────────
# O4 — Checkpoint Ranking
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('O4 — CHECKPOINT RANKING')
print('='*70)

ranking_rows = []
for name in preds:
    row = {
        'checkpoint':    name,
        'roc_auc':       roc_results[name],
        'pr_auc':        pr_results[name],
        'brier_score':   cal_results[name]['brier_score'],
        'ece':           cal_results[name]['ece'],
        'prob_std':      dist_results[name]['prob_all_std'],
        'separation':    dist_results[name]['separation_mean'],
        'ks_statistic':  dist_results[name]['ks_statistic'],
    }
    ranking_rows.append(row)

df_rank = pd.DataFrame(ranking_rows)

# Rank: higher ROC-AUC better, lower Brier better, lower ECE better
df_rank['rank_roc']    = df_rank['roc_auc'].rank(ascending=False)
df_rank['rank_pr']     = df_rank['pr_auc'].rank(ascending=False)
df_rank['rank_brier']  = df_rank['brier_score'].rank(ascending=True)
df_rank['rank_ece']    = df_rank['ece'].rank(ascending=True)
df_rank['rank_sep']    = df_rank['separation'].rank(ascending=False)
df_rank['rank_ks']     = df_rank['ks_statistic'].rank(ascending=False)
df_rank['mean_rank']   = df_rank[['rank_roc','rank_pr','rank_brier',
                                   'rank_ece','rank_sep','rank_ks']].mean(axis=1)
df_rank = df_rank.sort_values('mean_rank')

print(f'\n  {"Checkpoint":<22} {"ROC-AUC":>8} {"PR-AUC":>8} '
      f'{"Brier":>8} {"ECE":>8} {"Sep":>8} {"KS":>8} {"MeanRank":>9}')
print('  ' + '-'*85)
for _, r in df_rank.iterrows():
    print(f'  {r["checkpoint"]:<22} {r["roc_auc"]:>8.4f} {r["pr_auc"]:>8.4f} '
          f'{r["brier_score"]:>8.6f} {r["ece"]:>8.6f} '
          f'{r["separation"]:>8.4f} {r["ks_statistic"]:>8.4f} '
          f'{r["mean_rank"]:>9.2f}')

best_overall = df_rank.iloc[0]['checkpoint']
print(f'\n  BEST_CHECKPOINT (mean rank) = {best_overall}')

# Radar chart
fig4, ax4 = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
metrics_radar = ['roc_auc', 'pr_auc', 'ks_statistic', 'separation']
labels_radar  = ['ROC-AUC', 'PR-AUC', 'KS-Stat', 'Separation']
# Brier/ECE: invert (lower=better → 1-val for radar)
metrics_inv   = []

N_ax = len(metrics_radar)
angles = np.linspace(0, 2*np.pi, N_ax, endpoint=False).tolist()
angles += angles[:1]

for name, df_p in preds.items():
    vals = [roc_results[name], pr_results[name],
            dist_results[name]['ks_statistic'],
            max(0, dist_results[name]['separation_mean'])]
    # Normalise to [0,1] across checkpoints for radar
    vals += vals[:1]
    ax4.plot(angles, vals, color=COLORS[name], lw=2, label=name)
    ax4.fill(angles, vals, color=COLORS[name], alpha=0.08)

ax4.set_xticks(angles[:-1])
ax4.set_xticklabels(labels_radar, fontsize=10)
ax4.set_title('O4 — Checkpoint Radar\n(LABEL_TYPE=PROXY)', pad=20)
ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
fig4.savefig(FIG_DIR / 'o4_checkpoint_radar.png', dpi=200, bbox_inches='tight')
plt.close(fig4)
print(f'  -> Saved: o4_checkpoint_radar.png')


# ─────────────────────────────────────────────────────────────────────────────
# Save all results to JSON
# ─────────────────────────────────────────────────────────────────────────────
results_all = {
    'timestamp_utc':   datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'label_type':      'PROXY',
    'label_rule':      LABEL_RULE,
    'gt_positive':     N_POS,
    'gt_negative':     N_NEG,
    'O1A_ROC_AUC':     roc_results,
    'O1B_PR_AUC':      pr_results,
    'O2_calibration':  {k: {'brier_score': v['brier_score'],
                             'ece': v['ece']} for k,v in cal_results.items()},
    'O3_distribution': dist_results,
    'O4_ranking': {
        r['checkpoint']: {
            'mean_rank':   round(r['mean_rank'], 2),
            'roc_auc':     r['roc_auc'],
            'pr_auc':      r['pr_auc'],
            'brier_score': r['brier_score'],
            'ece':         r['ece'],
        }
        for _, r in df_rank.iterrows()
    },
    'BEST_CHECKPOINT':                best_overall,
    'PIPELINE_READY':                 'YES',
    'THRESHOLD_FREE_EVALUATION_READY':'YES',
    'THRESHOLD_SELECTION_READY':      'NO',
}

out_json = DEBUG_DIR / 'o1_o4_results.json'
with open(out_json, 'w') as fp:
    json.dump(results_all, fp, indent=2)

df_rank_out = df_rank[['checkpoint','roc_auc','pr_auc','brier_score',
                        'ece','separation','ks_statistic','mean_rank']]
df_rank_out.to_csv(DEBUG_DIR / 'o4_checkpoint_ranking.csv', index=False)

# ─────────────────────────────────────────────────────────────────────────────
# REQUIRED FINAL OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('  REQUIRED FINAL OUTPUT — O1A/O1B/O2/O3/O4')
print('='*70)
print(f'  LABEL_TYPE = PROXY  ({LABEL_RULE})')
print(f'  GT_POSITIVE = {N_POS}  GT_NEGATIVE = {N_NEG}')
print()
print(f'  {"Checkpoint":<22} {"ROC-AUC":>8} {"PR-AUC":>8} '
      f'{"Brier":>10} {"ECE":>10} {"KS":>8} {"Sep":>8} {"Rank":>6}')
print('  ' + '-'*82)
for _, r in df_rank.iterrows():
    print(f'  {r["checkpoint"]:<22} {r["roc_auc"]:>8.4f} {r["pr_auc"]:>8.4f} '
          f'{r["brier_score"]:>10.6f} {r["ece"]:>10.6f} '
          f'{r["ks_statistic"]:>8.4f} {r["separation"]:>8.4f} '
          f'{r["mean_rank"]:>6.2f}')
print()
print(f'  BEST_CHECKPOINT                  = {best_overall}')
print(f'  PIPELINE_READY                   = YES')
print(f'  THRESHOLD_FREE_EVALUATION_READY  = YES')
print(f'  THRESHOLD_SELECTION_READY        = NO')
print()
print(f'  Figures -> {FIG_DIR}')
print(f'  JSON    -> {out_json}')
print('='*70)
