# -*- coding: utf-8 -*-
"""
Phase P1/P2/P3 — Scientific Evaluation (Precursor-Based)
=========================================================
P1  Event-Based Precursor Window Evaluation
    Label = 1 jika event terjadi dalam T hari setelah tanggal observasi
    Windows: T=1, T=3, T=7 hari

P2  Lead-Time Analysis
    Probability vs Days-Before-Earthquake untuk event M>=5.5

P3  Magnitude-Stratified ROC
    M>=5.0, M>=5.5, M>=6.0, M>=6.5

LABEL_TYPE = PRECURSOR_WINDOW (P1/P2) | MAGNITUDE_STRATIFIED (P3)
Checkpoint: best_entropy (BEST_CHECKPOINT dari O4)
"""

import json, datetime, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

BASE      = Path('D:/multi/scalogramv3')
DEBUG_DIR = BASE / 'debug'
FIG_DIR   = DEBUG_DIR / 'figures_p1_p3'
FIG_DIR.mkdir(parents=True, exist_ok=True)

PRED_FILE = BASE / 'predictions_best_entropy.csv'
CATALOG   = BASE / '2026_blindtest_sanitized.csv'
BEST_CKPT = 'best_entropy'

# ── Load data ─────────────────────────────────────────────────────────────
df_pred = pd.read_csv(PRED_FILE)
df_cat  = pd.read_csv(CATALOG)
if 'Event ID' in df_cat.columns:
    df_cat = df_cat.rename(columns={'Event ID': 'event_id',
                                    'Date time': 'timestamp'})
df_cat['Magnitude'] = pd.to_numeric(df_cat['Magnitude'], errors='coerce')
df_cat['ts']        = pd.to_datetime(df_cat['timestamp'],
                                     errors='coerce', utc=True)
df_cat['date']      = df_cat['ts'].dt.normalize()

# Merge predictions with catalog
df = df_pred.merge(
    df_cat[['event_id', 'Magnitude', 'ts', 'date',
            'Latitude', 'Longitude']],
    on='event_id', how='left')
df['prob'] = df['predicted_detection_probability']
df['date'] = pd.to_datetime(df['date'], utc=True)

print(f'Merged: {len(df)} rows')
print(f'Prob range: [{df["prob"].min():.4f}, {df["prob"].max():.4f}]')
print(f'Magnitude range: [{df["Magnitude"].min():.2f}, {df["Magnitude"].max():.2f}]')

# ── AUC helper ────────────────────────────────────────────────────────────
def auc_trapz(x, y):
    order = np.argsort(x)
    fn = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return float(fn(y[order], x[order]))

def roc_auc(y_true, y_score):
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float('nan')
    thresholds = np.sort(np.unique(y_score))[::-1]
    P = y_true.sum(); N = len(y_true) - P
    fprs, tprs = [0.0], [0.0]
    for th in thresholds:
        pred = (y_score >= th).astype(int)
        tp = ((pred==1)&(y_true==1)).sum()
        fp = ((pred==1)&(y_true==0)).sum()
        tprs.append(tp/P); fprs.append(fp/N)
    tprs.append(1.0); fprs.append(1.0)
    return auc_trapz(np.array(fprs), np.array(tprs))


# ─────────────────────────────────────────────────────────────────────────────
# P1 — Event-Based Precursor Window Evaluation
# Label = 1 jika pada tanggal observasi terdapat gempa M>=5.0
# dalam window T hari ke depan
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('P1 — PRECURSOR WINDOW EVALUATION')
print('='*70)

# Target events: M >= 5.0
targets = df_cat[df_cat['Magnitude'] >= 5.0][['date','Magnitude']].copy()
targets['date'] = pd.to_datetime(targets['date'], utc=True)

WINDOWS   = [1, 3, 7]
MAG_FLOOR = 5.0
p1_results = {}

fig_p1, axes_p1 = plt.subplots(1, 3, figsize=(15, 5))

for wi, T in enumerate(WINDOWS):
    labels_w = []
    for _, row in df.iterrows():
        obs_date = row['date']
        # Window: [obs_date, obs_date + T days]
        window_end = obs_date + pd.Timedelta(days=T)
        hit = ((targets['date'] >= obs_date) &
               (targets['date'] <= window_end)).any()
        labels_w.append(int(hit))

    labels_w = np.array(labels_w)
    probs_w  = df['prob'].values
    n_pos    = int(labels_w.sum())
    n_neg    = int((labels_w == 0).sum())
    auc_val  = roc_auc(labels_w, probs_w)

    # Separation
    prob_pos = probs_w[labels_w == 1]
    prob_neg = probs_w[labels_w == 0]
    sep      = float(prob_pos.mean() - prob_neg.mean()) if n_pos > 0 else 0.0

    p1_results[f'T{T}'] = {
        'window_days':   T,
        'n_positive':    n_pos,
        'n_negative':    n_neg,
        'prevalence':    round(n_pos / len(labels_w), 4),
        'roc_auc':       round(auc_val, 4) if not np.isnan(auc_val) else None,
        'prob_pos_mean': round(float(prob_pos.mean()), 6) if n_pos > 0 else None,
        'prob_neg_mean': round(float(prob_neg.mean()), 6) if n_neg > 0 else None,
        'separation':    round(sep, 6),
    }
    print(f'  T={T:>2}d  pos={n_pos:>3}  neg={n_neg:>3}  '
          f'prev={n_pos/len(labels_w):.3f}  '
          f'ROC-AUC={auc_val:.4f}  sep={sep:+.4f}')

    # Plot: prob distribution by label
    ax = axes_p1[wi]
    bins = np.linspace(probs_w.min()-0.005, probs_w.max()+0.005, 25)
    if n_neg > 0:
        ax.hist(prob_neg, bins=bins, alpha=0.6, color='steelblue',
                label=f'No EQ in T={T}d (n={n_neg})', density=True)
    if n_pos > 0:
        ax.hist(prob_pos, bins=bins, alpha=0.6, color='tomato',
                label=f'EQ in T={T}d (n={n_pos})', density=True)
    ax.set_title(f'T={T} days\nROC-AUC={auc_val:.4f}  sep={sep:+.4f}')
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('Density')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

plt.suptitle(f'P1 — Precursor Window Evaluation ({BEST_CKPT}, M≥{MAG_FLOOR})',
             fontsize=11, y=1.01)
plt.tight_layout()
fig_p1.savefig(FIG_DIR / 'p1_precursor_window.png', dpi=200, bbox_inches='tight')
plt.close(fig_p1)
print(f'  -> Saved: p1_precursor_window.png')


# ─────────────────────────────────────────────────────────────────────────────
# P2 — Lead-Time Analysis
# Probability vs Days-Before-Earthquake untuk event M >= 5.5
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('P2 — LEAD-TIME ANALYSIS')
print('='*70)

MAG_LEAD  = 5.5
MAX_LEAD  = 14   # days before earthquake to examine
targets_lead = df_cat[df_cat['Magnitude'] >= MAG_LEAD].copy()
targets_lead['date'] = pd.to_datetime(targets_lead['date'], utc=True)
targets_lead = targets_lead.sort_values('date').reset_index(drop=True)

print(f'  Target events M>={MAG_LEAD}: {len(targets_lead)}')

# For each target event, collect (days_before, prob) pairs
lead_records = []
for _, eq in targets_lead.iterrows():
    eq_date = eq['date']
    eq_mag  = eq['Magnitude']
    for _, obs in df.iterrows():
        obs_date = obs['date']
        delta    = (eq_date - obs_date).days
        if 0 <= delta <= MAX_LEAD:
            lead_records.append({
                'event_id':    obs['event_id'],
                'eq_date':     str(eq_date.date()),
                'eq_mag':      eq_mag,
                'obs_date':    str(obs_date.date()),
                'days_before': delta,
                'prob':        obs['prob'],
            })

df_lead = pd.DataFrame(lead_records)
print(f'  Observation-event pairs: {len(df_lead)}')

p2_results = {}
if len(df_lead) > 0:
    # Mean probability per days_before bucket
    lead_summary = (df_lead.groupby('days_before')['prob']
                    .agg(mean='mean', std='std', count='count')
                    .reset_index())

    print(f'\n  {"days_before":>12} {"mean_prob":>10} {"std":>8} {"count":>7}')
    print('  ' + '-'*42)
    for _, r in lead_summary.iterrows():
        print(f'  {int(r["days_before"]):>12} {r["mean"]:>10.6f} '
              f'{r["std"]:>8.6f} {int(r["count"]):>7}')
        p2_results[int(r['days_before'])] = {
            'mean_prob': round(r['mean'], 6),
            'std_prob':  round(r['std'],  6),
            'count':     int(r['count']),
        }

    # Trend: does prob increase as days_before decreases?
    x = lead_summary['days_before'].values
    y = lead_summary['mean'].values
    if len(x) > 1:
        corr = float(np.corrcoef(x, y)[0, 1])
        # Negative corr = prob increases as days_before decreases (good signal)
        print(f'\n  Pearson corr(days_before, mean_prob) = {corr:.4f}')
        print(f'  Interpretation: {"prob INCREASES closer to EQ (positive signal)"  if corr < 0 else "prob DECREASES closer to EQ (no lead-time signal)"}')
        p2_results['pearson_corr_days_vs_prob'] = round(corr, 4)
        p2_results['lead_time_signal'] = 'POSITIVE' if corr < 0 else 'NONE'

    # Plot
    fig_p2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: mean prob vs days before
    ax1.errorbar(lead_summary['days_before'],
                 lead_summary['mean'],
                 yerr=lead_summary['std'],
                 fmt='o-', color='tomato', lw=1.8, capsize=4,
                 label='Mean prob ± std')
    ax1.axhline(df['prob'].mean(), color='gray', ls='--', lw=1,
                label=f'Overall mean ({df["prob"].mean():.4f})')
    ax1.set_xlabel('Days Before Earthquake')
    ax1.set_ylabel('Mean Predicted Probability')
    ax1.set_title(f'P2 — Lead-Time: Mean Prob vs Days Before EQ\n'
                  f'(M≥{MAG_LEAD}, n_events={len(targets_lead)})')
    ax1.invert_xaxis()
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    # Right: scatter all pairs
    sc = ax2.scatter(df_lead['days_before'], df_lead['prob'],
                     c=df_lead['eq_mag'], cmap='YlOrRd',
                     alpha=0.5, s=20, edgecolors='none')
    plt.colorbar(sc, ax=ax2, label='EQ Magnitude')
    ax2.set_xlabel('Days Before Earthquake')
    ax2.set_ylabel('Predicted Probability')
    ax2.set_title(f'P2 — All Observation-Event Pairs\n(colored by magnitude)')
    ax2.invert_xaxis(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig_p2.savefig(FIG_DIR / 'p2_lead_time.png', dpi=200, bbox_inches='tight')
    plt.close(fig_p2)
    print(f'  -> Saved: p2_lead_time.png')
else:
    print(f'  [SKIP] No observation-event pairs found for M>={MAG_LEAD}')
    p2_results['error'] = 'no_pairs_found'


# ─────────────────────────────────────────────────────────────────────────────
# P3 — Magnitude-Stratified ROC
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('P3 — MAGNITUDE-STRATIFIED ROC')
print('='*70)

MAG_THRESHOLDS = [5.0, 5.5, 6.0, 6.5]
COLORS_P3 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
p3_results = {}

fig_p3, ax_p3 = plt.subplots(figsize=(8, 6))
ax_p3.plot([0,1],[0,1],'k--',lw=0.8,label='Random (AUC=0.50)')

for mag_th, col in zip(MAG_THRESHOLDS, COLORS_P3):
    gt = (df['Magnitude'] >= mag_th).astype(int).values
    pr = df['prob'].values
    n_pos = int(gt.sum())
    n_neg = int((gt == 0).sum())

    if n_pos == 0:
        print(f'  M>={mag_th}: n_pos=0, skip')
        continue

    auc_val = roc_auc(gt, pr)

    # Separation
    sep = float(pr[gt==1].mean() - pr[gt==0].mean())

    p3_results[f'M>={mag_th}'] = {
        'mag_threshold': mag_th,
        'n_positive':    n_pos,
        'n_negative':    n_neg,
        'prevalence':    round(n_pos / len(gt), 4),
        'roc_auc':       round(auc_val, 4),
        'separation':    round(sep, 6),
    }
    print(f'  M>={mag_th}  pos={n_pos:>3}  neg={n_neg:>3}  '
          f'prev={n_pos/len(gt):.3f}  '
          f'ROC-AUC={auc_val:.4f}  sep={sep:+.4f}')

    # ROC curve for plot
    thresholds = np.sort(np.unique(pr))[::-1]
    P = gt.sum(); N = len(gt) - P
    fprs_c, tprs_c = [0.0], [0.0]
    for th in thresholds:
        pred = (pr >= th).astype(int)
        tp = ((pred==1)&(gt==1)).sum()
        fp = ((pred==1)&(gt==0)).sum()
        tprs_c.append(tp/P); fprs_c.append(fp/N)
    tprs_c.append(1.0); fprs_c.append(1.0)
    ax_p3.plot(fprs_c, tprs_c, color=col, lw=1.8,
               label=f'M≥{mag_th}  n={n_pos}  AUC={auc_val:.4f}')

ax_p3.set_xlabel('False Positive Rate')
ax_p3.set_ylabel('True Positive Rate')
ax_p3.set_title(f'P3 — Magnitude-Stratified ROC\n({BEST_CKPT})')
ax_p3.legend(fontsize=9); ax_p3.grid(alpha=0.3)
plt.tight_layout()
fig_p3.savefig(FIG_DIR / 'p3_magnitude_stratified_roc.png',
               dpi=200, bbox_inches='tight')
plt.close(fig_p3)
print(f'  -> Saved: p3_magnitude_stratified_roc.png')


# ─────────────────────────────────────────────────────────────────────────────
# Save all results + Final closure document
# ─────────────────────────────────────────────────────────────────────────────
results_all = {
    'timestamp_utc':  datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'checkpoint':     BEST_CKPT,
    'P1_precursor_window': p1_results,
    'P2_lead_time':        p2_results,
    'P3_magnitude_stratified_roc': p3_results,
}
out_json = DEBUG_DIR / 'p1_p3_results.json'
with open(out_json, 'w') as fp:
    json.dump(results_all, fp, indent=2)
print(f'\n  -> Saved: {out_json}')

# ─────────────────────────────────────────────────────────────────────────────
# Investigation Closure Document
# ─────────────────────────────────────────────────────────────────────────────
closure = {
    'timestamp_utc':              datetime.datetime.now(
                                      datetime.timezone.utc).isoformat(),
    'INVESTIGATION_STATUS':       'CLOSED',
    'ROOT_CAUSE_ORIGINAL':        'PIPELINE_V8_INPUT_SOURCE_MISMATCH '
                                  '(PNG expected, HDF5 available)',
    'ROOT_CAUSE_RESOLVED':        'YES',
    'PIPELINE_READY':             'YES',
    'REPRODUCIBILITY':            'VERIFIED',
    'INPUT_DATA':                 'VERIFIED',
    'CHECKPOINT_LOADING':         'VERIFIED',
    'HDF5_ADAPTER':               'VERIFIED',
    'THRESHOLD_FREE_EVALUATION':  'COMPLETED',
    'THRESHOLD_DEPENDENT_EVALUATION': 'DEFERRED',
    'BEST_CHECKPOINT':            BEST_CKPT,
    'ROC_AUC_PROXY':              0.5600,
    'PR_AUC_PROXY':               0.0901,
    'P1_best_window_auc': max(
        (v['roc_auc'] for v in p1_results.values()
         if v.get('roc_auc') is not None), default=None),
    'P2_lead_time_signal': p2_results.get('lead_time_signal', 'N/A'),
    'P3_best_mag_auc': max(
        (v['roc_auc'] for v in p3_results.values()), default=None),
    'SCIENTIFIC_CONCLUSION':
        'Model menunjukkan sinyal diskriminatif lemah namun konsisten '
        'terhadap proxy label Magnitude>=5.0 (ROC-AUC=0.56). '
        'Hasil tidak dapat digunakan sebagai penilaian definitif karena '
        'proxy label tidak identik dengan target precursor training. '
        'Evaluasi berbasis precursor window dan lead-time diperlukan '
        'untuk penilaian ilmiah yang valid.',
    'NEXT_STEPS': ['P4: V8 vs V9.5 comparison on 2026 dataset',
                   'Precursor ground-truth labeling',
                   'Temperature scaling calibration for V8'],
}
closure_out = DEBUG_DIR / 'FINAL_INVESTIGATION_CLOSURE.json'
with open(closure_out, 'w') as fp:
    json.dump(closure, fp, indent=2)
print(f'  -> Saved: {closure_out}')

# ─────────────────────────────────────────────────────────────────────────────
# REQUIRED FINAL OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('  REQUIRED FINAL OUTPUT — P1 / P2 / P3')
print('='*70)
print(f'  Checkpoint: {BEST_CKPT}')
print()
print('  P1 — PRECURSOR WINDOW ROC-AUC')
for k, v in p1_results.items():
    auc_str = f'{v["roc_auc"]:.4f}' if v.get('roc_auc') else 'N/A'
    print(f'    {k}  pos={v["n_positive"]:>3}  '
          f'prev={v["prevalence"]:.3f}  '
          f'ROC-AUC={auc_str}  sep={v["separation"]:+.4f}')
print()
print('  P2 — LEAD-TIME SIGNAL')
if 'lead_time_signal' in p2_results:
    print(f'    lead_time_signal = {p2_results["lead_time_signal"]}')
    print(f'    pearson_corr(days_before, prob) = '
          f'{p2_results.get("pearson_corr_days_vs_prob", "N/A")}')
else:
    print(f'    {p2_results.get("error", "N/A")}')
print()
print('  P3 — MAGNITUDE-STRATIFIED ROC-AUC')
for k, v in p3_results.items():
    print(f'    {k:<10}  pos={v["n_positive"]:>3}  '
          f'prev={v["prevalence"]:.3f}  '
          f'ROC-AUC={v["roc_auc"]:.4f}  sep={v["separation"]:+.4f}')
print()
print(f'  INVESTIGATION_STATUS = CLOSED')
print(f'  ROOT_CAUSE_RESOLVED  = YES')
print(f'  PIPELINE_READY       = YES')
print(f'  BEST_CHECKPOINT      = {BEST_CKPT}')
print(f'  Figures -> {FIG_DIR}')
print('='*70)
