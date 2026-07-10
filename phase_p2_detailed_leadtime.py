# -*- coding: utf-8 -*-
"""
Phase P2 Detailed — Lead-Time Analysis (Event-Centered)
========================================================
Evaluasi temporal yang lebih rinci:

P2.1  Per-event probability trajectory (T-14 to T-0)
      Untuk setiap gempa target, plot probabilitas harian mendekati event.

P2.2  Aggregated lead-time curve dengan confidence interval
      Mean ± 95% CI per days_before bucket.

P2.3  Magnitude-stratified lead-time
      Pisahkan M>=5.0, M>=5.5, M>=6.0 — apakah sinyal lebih kuat
      untuk gempa lebih besar?

P2.4  Statistical test
      Wilcoxon signed-rank: prob(T=0..3) vs prob(T=11..14)
      H0: tidak ada perbedaan mendekati vs jauh dari gempa.

P2.5  Summary metrics
      mean_prob_near  (days_before 0-3)
      mean_prob_far   (days_before 11-14)
      delta           = near - far
      p_value         (Wilcoxon)
      effect_size     (rank-biserial r)
"""

import json, datetime, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

warnings.filterwarnings('ignore')

BASE      = Path('D:/multi/scalogramv3')
DEBUG_DIR = BASE / 'debug'
FIG_DIR   = DEBUG_DIR / 'figures_p2_detailed'
FIG_DIR.mkdir(parents=True, exist_ok=True)

PRED_FILE = BASE / 'predictions_best_entropy.csv'
CATALOG   = BASE / '2026_blindtest_sanitized.csv'
MAX_LEAD  = 14
MAG_TARGETS = [5.0, 5.5, 6.0]

# ── Load ──────────────────────────────────────────────────────────────────
df_pred = pd.read_csv(PRED_FILE)
df_cat  = pd.read_csv(CATALOG)
if 'Event ID' in df_cat.columns:
    df_cat = df_cat.rename(columns={'Event ID': 'event_id',
                                    'Date time': 'timestamp'})
df_cat['Magnitude'] = pd.to_numeric(df_cat['Magnitude'], errors='coerce')
df_cat['ts']   = pd.to_datetime(df_cat['timestamp'], errors='coerce', utc=True)
df_cat['date'] = df_cat['ts'].dt.normalize()

df = df_pred.merge(
    df_cat[['event_id','Magnitude','ts','date','Latitude','Longitude']],
    on='event_id', how='left')
df['prob'] = df['predicted_detection_probability']
df['date'] = pd.to_datetime(df['date'], utc=True)

# Daily mean probability (multiple events per day → aggregate)
daily_prob = (df.groupby('date')['prob']
              .mean().reset_index()
              .rename(columns={'prob': 'mean_prob'}))
daily_prob = daily_prob.sort_values('date').reset_index(drop=True)

print(f'Loaded: {len(df)} predictions, {len(daily_prob)} unique dates')
print(f'Prob range: [{df["prob"].min():.4f}, {df["prob"].max():.4f}]')

# ── Wilcoxon helper ───────────────────────────────────────────────────────
def wilcoxon_signed_rank(x, y):
    """Manual Wilcoxon signed-rank test (paired)."""
    diffs = np.array(x) - np.array(y)
    diffs = diffs[diffs != 0]
    if len(diffs) == 0:
        return 1.0, 0.0
    ranks = np.argsort(np.argsort(np.abs(diffs))) + 1
    W_plus  = ranks[diffs > 0].sum()
    W_minus = ranks[diffs < 0].sum()
    W = min(W_plus, W_minus)
    n = len(diffs)
    # Normal approximation
    mu    = n * (n + 1) / 4
    sigma = np.sqrt(n * (n + 1) * (2*n + 1) / 24)
    z     = (W - mu) / sigma if sigma > 0 else 0
    # Two-tailed p-value approximation
    p = 2 * (1 - 0.5 * (1 + np.sign(z) *
             (1 - np.exp(-0.717 * abs(z) - 0.416 * z**2))))
    p = float(np.clip(p, 0, 1))
    # Rank-biserial r
    r = 1 - (2 * W) / (n * (n + 1) / 2) if n > 0 else 0
    return p, float(r)

# ─────────────────────────────────────────────────────────────────────────────
# P2.1 + P2.2 + P2.4 — Per magnitude threshold
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('P2 DETAILED — LEAD-TIME ANALYSIS (EVENT-CENTERED)')
print('='*70)

results_all = {}
COLORS_MAG  = {5.0: '#1f77b4', 5.5: '#ff7f0e', 6.0: '#2ca02c'}

# ── Figure 1: Aggregated lead-time curves (one panel per mag threshold) ──
fig1, axes1 = plt.subplots(1, 3, figsize=(16, 5), sharey=False)

for mi, mag_th in enumerate(MAG_TARGETS):
    targets = df_cat[df_cat['Magnitude'] >= mag_th].copy()
    targets['date'] = pd.to_datetime(targets['date'], utc=True)
    n_events = len(targets)
    col = COLORS_MAG[mag_th]

    # Build lead-time records using daily_prob
    records = []
    for _, eq in targets.iterrows():
        eq_date = eq['date']
        for d in range(MAX_LEAD + 1):
            obs_date = eq_date - pd.Timedelta(days=d)
            row = daily_prob[daily_prob['date'] == obs_date]
            if len(row) > 0:
                records.append({
                    'eq_id':       eq['event_id'],
                    'eq_mag':      eq['Magnitude'],
                    'days_before': d,
                    'prob':        float(row['mean_prob'].iloc[0]),
                })

    df_lt = pd.DataFrame(records)
    if len(df_lt) == 0:
        print(f'  M>={mag_th}: no records, skip')
        continue

    # Aggregate per days_before
    agg = (df_lt.groupby('days_before')['prob']
           .agg(mean='mean', std='std', count='count',
                q25=lambda x: np.percentile(x, 25),
                q75=lambda x: np.percentile(x, 75))
           .reset_index())

    # P2.4 — Wilcoxon: near (0-3) vs far (11-14)
    near_probs = df_lt[df_lt['days_before'] <= 3]['prob'].values
    far_probs  = df_lt[df_lt['days_before'] >= 11]['prob'].values
    mean_near  = float(near_probs.mean()) if len(near_probs) > 0 else np.nan
    mean_far   = float(far_probs.mean())  if len(far_probs)  > 0 else np.nan
    delta      = mean_near - mean_far if not np.isnan(mean_near) else np.nan

    # Paired test: match by days_before bucket
    n_pairs = min(len(near_probs), len(far_probs))
    if n_pairs >= 4:
        p_val, r_rb = wilcoxon_signed_rank(
            near_probs[:n_pairs], far_probs[:n_pairs])
    else:
        p_val, r_rb = np.nan, np.nan

    # Pearson corr
    corr = float(np.corrcoef(df_lt['days_before'], df_lt['prob'])[0,1])

    results_all[f'M>={mag_th}'] = {
        'n_events':       n_events,
        'n_records':      len(df_lt),
        'mean_near_0_3':  round(mean_near, 6) if not np.isnan(mean_near) else None,
        'mean_far_11_14': round(mean_far,  6) if not np.isnan(mean_far)  else None,
        'delta_near_far': round(delta, 6)     if not np.isnan(delta)     else None,
        'pearson_corr':   round(corr, 4),
        'wilcoxon_p':     round(p_val, 4)     if not np.isnan(p_val)     else None,
        'effect_size_r':  round(r_rb, 4)      if not np.isnan(r_rb)      else None,
        'lead_time_signal': 'POSITIVE' if corr < -0.05 else
                            'WEAK'     if corr < 0     else 'NONE',
    }

    sig_str = ''
    if not np.isnan(p_val):
        sig_str = f'  p={p_val:.3f}{"*" if p_val<0.05 else ""}'
    print(f'  M>={mag_th}  n_events={n_events:>3}  '
          f'near={mean_near:.4f}  far={mean_far:.4f}  '
          f'delta={delta:+.4f}  r={corr:.4f}{sig_str}')

    # Plot aggregated curve
    ax = axes1[mi]
    xs = agg['days_before'].values
    ys = agg['mean'].values
    q25 = agg['q25'].values
    q75 = agg['q75'].values

    ax.plot(xs, ys, color=col, lw=2, marker='o', ms=4,
            label=f'Mean prob (n={n_events} events)')
    ax.fill_between(xs, q25, q75, alpha=0.2, color=col, label='IQR')
    ax.axhline(df['prob'].mean(), color='gray', ls='--', lw=1,
               label=f'Overall mean ({df["prob"].mean():.4f})')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Predicted Probability')
    ax.set_title(f'M≥{mag_th}  (n={n_events})\n'
                 f'r={corr:.4f}  delta={delta:+.4f}')
    ax.invert_xaxis()
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

plt.suptitle(f'P2 Detailed — Lead-Time Curves (best_entropy)',
             fontsize=11, y=1.01)
plt.tight_layout()
fig1.savefig(FIG_DIR / 'p2_leadtime_aggregated.png',
             dpi=200, bbox_inches='tight')
plt.close(fig1)
print(f'  -> Saved: p2_leadtime_aggregated.png')

# ─────────────────────────────────────────────────────────────────────────────
# P2.1 — Per-event trajectory for M >= 5.5 (individual lines)
# ─────────────────────────────────────────────────────────────────────────────
targets_55 = df_cat[df_cat['Magnitude'] >= 5.5].copy()
targets_55['date'] = pd.to_datetime(targets_55['date'], utc=True)
targets_55 = targets_55.sort_values('Magnitude', ascending=False).reset_index(drop=True)

fig2, ax2 = plt.subplots(figsize=(11, 6))
cmap  = cm.get_cmap('YlOrRd', len(targets_55))
lines_plotted = 0

for i, (_, eq) in enumerate(targets_55.iterrows()):
    eq_date = eq['date']
    eq_mag  = eq['Magnitude']
    traj = []
    for d in range(MAX_LEAD + 1):
        obs_date = eq_date - pd.Timedelta(days=d)
        row = daily_prob[daily_prob['date'] == obs_date]
        if len(row) > 0:
            traj.append((d, float(row['mean_prob'].iloc[0])))
    if len(traj) >= 3:
        traj_df = pd.DataFrame(traj, columns=['days_before','prob'])
        traj_df = traj_df.sort_values('days_before')
        ax2.plot(traj_df['days_before'], traj_df['prob'],
                 color=cmap(i), lw=1.2, alpha=0.75,
                 label=f'M{eq_mag:.1f} ({str(eq_date.date())})')
        lines_plotted += 1

ax2.axhline(df['prob'].mean(), color='black', ls='--', lw=1.2,
            label=f'Overall mean ({df["prob"].mean():.4f})')
ax2.set_xlabel('Days Before Earthquake')
ax2.set_ylabel('Predicted Probability')
ax2.set_title(f'P2.1 — Per-Event Probability Trajectory\n'
              f'M≥5.5 events (n={lines_plotted}), best_entropy')
ax2.invert_xaxis()
ax2.legend(fontsize=7, loc='upper left', ncol=2)
ax2.grid(alpha=0.3)
plt.tight_layout()
fig2.savefig(FIG_DIR / 'p2_per_event_trajectory.png',
             dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  -> Saved: p2_per_event_trajectory.png  ({lines_plotted} events)')

# ─────────────────────────────────────────────────────────────────────────────
# P2.3 — Magnitude-stratified delta (near vs far)
# ─────────────────────────────────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(8, 5))
mag_labels, deltas, colors_bar, p_vals = [], [], [], []

for k, v in results_all.items():
    if v.get('delta_near_far') is not None:
        mag_labels.append(k)
        deltas.append(v['delta_near_far'])
        colors_bar.append('#2ca02c' if v['delta_near_far'] > 0 else '#d62728')
        p_vals.append(v.get('wilcoxon_p'))

bars = ax3.bar(mag_labels, deltas, color=colors_bar, alpha=0.8, edgecolor='black')
ax3.axhline(0, color='black', lw=0.8)

for bar, pv in zip(bars, p_vals):
    if pv is not None:
        sig = '*' if pv < 0.05 else ('†' if pv < 0.10 else '')
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.0001,
                 f'p={pv:.3f}{sig}', ha='center', va='bottom', fontsize=9)

ax3.set_ylabel('Delta (mean_near − mean_far)')
ax3.set_title('P2.3 — Near vs Far Probability Delta\n'
              '(near=T0-3, far=T11-14)  * p<0.05  † p<0.10')
ax3.grid(axis='y', alpha=0.3)
plt.tight_layout()
fig3.savefig(FIG_DIR / 'p2_near_far_delta.png',
             dpi=200, bbox_inches='tight')
plt.close(fig3)
print(f'  -> Saved: p2_near_far_delta.png')

# ─────────────────────────────────────────────────────────────────────────────
# Save + Final Output
# ─────────────────────────────────────────────────────────────────────────────
out_json = DEBUG_DIR / 'p2_detailed_leadtime.json'
with open(out_json, 'w') as fp:
    json.dump({
        'timestamp_utc': datetime.datetime.now(
                             datetime.timezone.utc).isoformat(),
        'checkpoint':    'best_entropy',
        'max_lead_days': MAX_LEAD,
        'results':       results_all,
    }, fp, indent=2)
print(f'  -> Saved: {out_json}')

print('\n' + '='*70)
print('  REQUIRED FINAL OUTPUT — P2 DETAILED')
print('='*70)
print(f'  {"Stratum":<12} {"n_ev":>5} {"near(0-3)":>10} '
      f'{"far(11-14)":>11} {"delta":>8} {"r":>7} '
      f'{"p_wilcox":>10} {"signal":>10}')
print('  ' + '-'*75)
for k, v in results_all.items():
    near  = f'{v["mean_near_0_3"]:.4f}'  if v.get('mean_near_0_3')  else 'N/A'
    far   = f'{v["mean_far_11_14"]:.4f}' if v.get('mean_far_11_14') else 'N/A'
    delta = f'{v["delta_near_far"]:+.4f}' if v.get('delta_near_far') is not None else 'N/A'
    pv    = f'{v["wilcoxon_p"]:.3f}'     if v.get('wilcoxon_p')     else 'N/A'
    r     = f'{v["pearson_corr"]:+.4f}'
    sig   = v.get('lead_time_signal','N/A')
    print(f'  {k:<12} {v["n_events"]:>5} {near:>10} '
          f'{far:>11} {delta:>8} {r:>7} {pv:>10} {sig:>10}')

print()
print('  INTERPRETATION:')
for k, v in results_all.items():
    d = v.get('delta_near_far', 0) or 0
    r = v.get('pearson_corr', 0)
    p = v.get('wilcoxon_p')
    sig_note = ''
    if p is not None and p < 0.05:
        sig_note = ' [p<0.05]'
    elif p is not None and p < 0.10:
        sig_note = ' [p<0.10]'
    direction = 'prob HIGHER near EQ' if d > 0 else 'prob LOWER near EQ'
    print(f'    {k}: {direction}  delta={d:+.4f}  r={r:+.4f}{sig_note}')

print()
print(f'  Figures -> {FIG_DIR}')
print('='*70)
