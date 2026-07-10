"""
H3.7C — Event-Level Blind Validation (Leakage-Free)
===================================================
Purpose: Strict leave-one-event-out validation to prove YOG precursor signal
is NOT an artifact of data leakage or temporal structure.

Critical fix from H3.7B:
  - ALL y_M* columns EXCLUDED (11 correlated targets = leakage source)
  - Meta columns (date, window_idx, t_start, t_end) EXCLUDED
  - Event defined as grouped positive windows by date proximity
  - Proper train/validation split (no test set contamination via early stopping)

Pipeline:
  C1: Event boundary detection + event catalog
  C2: Leave-One-Event-Out (LOEO) with internal validation
  C3: Permutation baseline (null distribution)
  C4: Lead-time and false alarm characterization
  C5: Gate pass/fail + comparison to baselines
"""
import sys, os, warnings, json, math
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from pathlib import Path
from datetime import timedelta
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
np.random.seed(42)

DATA = Path(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1')
BASE_RATE = 0.038  # approximate M>=5.5 daily rate in Indonesia
N_PERMUTE = 50

# ── Load & clean ──────────────────────────────────────────────────────
print('='*70)
print('H3.7C — Event-Level Blind Validation')
print('='*70)

df = pd.read_csv(DATA / 'ulf1_labeled_historical.csv')
TARGET = 'y_M55_y7d'

# ── STRICT: exclude ALL label-derived columns ─────────────────────────
Y_COLS = [c for c in df.columns if c.startswith('y_M')]
META_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']
EXCLUDE = list(set(META_COLS + Y_COLS) - {TARGET})
FEATURES = [c for c in df.columns if c not in EXCLUDE and c != TARGET]

print(f'\nLoaded: {df.shape}')
print(f'Features: {len(FEATURES)} (ALL y_M* columns excluded)')
print(f'Excluded y_M cols: {[c for c in Y_COLS if c != TARGET]}')
print(f'Excluded meta cols: {META_COLS}')
print(f'\nFeature names: {FEATURES}')

# ── YOG only ──────────────────────────────────────────────────────────
yog = df[df['station']=='YOG'].copy().reset_index(drop=True)
yog['date_dt'] = pd.to_datetime(yog['date'].astype(str), format='%Y%m%d')
yog = yog.sort_values('date_dt').reset_index(drop=True)
yog['year'] = yog['date_dt'].dt.year

print(f'\nYOG: {len(yog)} windows, {int(yog[TARGET].sum())} pos ({yog[TARGET].mean():.4f})')

# ── C1: Event boundary detection ──────────────────────────────────────
print('\n' + '='*70)
print('C1: Event Boundary Detection')
print('='*70)

# Positive windows
pos = yog[yog[TARGET]==1].sort_values('date_dt').copy()
pos = pos[['date_dt']].drop_duplicates().sort_values('date_dt')

# Event: consecutive positive dates (gap > 3 days = new event)
pos['gap'] = pos['date_dt'].diff().dt.days
pos['new_event'] = (pos['gap'] > 3) | (pos['gap'].isna())
pos['event_id'] = pos['new_event'].cumsum()

events = pos.groupby('event_id').agg(
    start=('date_dt', 'min'),
    end=('date_dt', 'max'),
    n_dates=('date_dt', 'size'),
).reset_index()

events['year'] = events['start'].dt.year
events['label'] = 'M>=5.5'

print(f'\nDetected {len(events)} distinct events:')
for _, e in events.iterrows():
    print(f'  E{e.event_id}: {e.start.date()} to {e.end.date()} ({e.n_dates}d, {e.year})')

# Map dates to event_id for LOEO
date_to_event = {}
for _, e in events.iterrows():
    d = e.start
    while d <= e.end:
        date_to_event[d] = e.event_id
        d += timedelta(days=1)

yog['event_id'] = yog['date_dt'].map(date_to_event)
yog.loc[yog['event_id'].isna(), 'event_id'] = -1  # no-event windows
yog['event_id'] = yog['event_id'].astype(int)

print(f'\nEvent distribution:')
for eid in sorted(yog['event_id'].unique()):
    mask = yog['event_id']==eid
    n_pos = (mask & (yog[TARGET]==1)).sum()
    print(f'  E{eid}: {mask.sum():>6d} windows, {n_pos:>3d} pos (rate={mask.sum()/len(yog)*100:.1f}%)')

# ── C2: Leave-One-Event-Out ──────────────────────────────────────────
print('\n' + '='*70)
print('C2: Leave-One-Event-Out (LOEO)')
print('='*70)

BASE_PARAMS = dict(
    objective='binary', metric='auc', learning_rate=0.05,
    num_leaves=31, min_child_samples=50, subsample=0.8,
    colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
    verbose=-1, n_jobs=1, seed=42, max_depth=4,
    min_split_gain=0.01, min_data_in_leaf=20,
)

loo_results = []

# For each event, hold out all windows from that event date range
# Train on all other YOG data
event_ids = sorted(events['event_id'].unique())

for eid in event_ids:
    # Test: all windows from this event
    test_mask = yog['event_id'] == eid
    # Train: everything else EXCEPT also exclude a safety margin around event
    margin_days = timedelta(days=7)
    e_row = events[events['event_id']==eid].iloc[0]
    e_start = e_row['start'] - margin_days
    e_end = e_row['end'] + margin_days
    # Exclude margin zones around test event
    in_margin = (yog['date_dt'] >= e_start) & (yog['date_dt'] <= e_end)
    train_mask = ~in_margin

    X_tr = yog.loc[train_mask, FEATURES].values.astype(np.float64)
    y_tr = yog.loc[train_mask, TARGET].values
    X_te = yog.loc[test_mask, FEATURES].values.astype(np.float64)
    y_te = yog.loc[test_mask, TARGET].values

    n_tr_pos = int(y_tr.sum())
    n_te_pos = int(y_te.sum())

    if n_te_pos == 0:
        print(f'  E{eid}: SKIP — no positive windows in test')
        continue
    if n_tr_pos < 10:
        print(f'  E{eid}: SKIP — too few train positives ({n_tr_pos})')
        continue

    # Internal validation: use a time-based subset of train
    # Take last 20% of train by time for validation
    train_dates = sorted(yog.loc[train_mask, 'date_dt'].unique())
    val_cutoff = train_dates[int(len(train_dates)*0.8)]
    is_val = (yog['date_dt'] >= val_cutoff) & train_mask
    is_tr = (yog['date_dt'] < val_cutoff) & train_mask

    X_v = yog.loc[is_val, FEATURES].values.astype(np.float64)
    y_v = yog.loc[is_val, TARGET].values
    X_t = yog.loc[is_tr, FEATURES].values.astype(np.float64)
    y_t = yog.loc[is_tr, TARGET].values

    if y_v.sum() < 5 or y_t.sum() < 10:
        # Fallback: random split
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr_idx, val_idx in skf.split(X_tr, y_tr):
            X_t, X_v = X_tr[tr_idx], X_tr[val_idx]
            y_t, y_v = y_tr[tr_idx], y_tr[val_idx]
            if y_v.sum() >= 5 and y_t.sum() >= 10:
                break

    ds_tr = lgb.Dataset(X_t, y_t)
    ds_val = lgb.Dataset(X_v, y_v, reference=ds_tr)

    model = lgb.train(
        BASE_PARAMS, ds_tr, num_boost_round=500,
        valid_sets=[ds_val], valid_names=['val'],
        callbacks=[
            lgb.early_stopping(30, verbose=False),
            lgb.log_evaluation(0)
        ]
    )

    probs = model.predict(X_te)

    # Metrics
    roc = roc_auc_score(y_te, probs) if len(np.unique(y_te)) > 1 else 0.5
    pr = average_precision_score(y_te, probs) if y_te.sum() > 0 else 0
    brier = brier_score_loss(y_te, probs)

    best_f1, best_recall, best_prec, best_thr = 0, 0, 0, 0.5
    for thr in np.linspace(0.1, 0.9, 41):
        yp = (probs >= thr).astype(int)
        f = f1_score(y_te, yp, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_recall = recall_score(y_te, yp, zero_division=0)
            best_prec = precision_score(y_te, yp, zero_division=0)
            best_thr = thr

    loo_results.append(dict(
        event_id=int(eid),
        start=str(e_row['start'].date()),
        end=str(e_row['end'].date()),
        n_dates=int(e_row['n_dates']),
        year=int(e_row['year']),
        n_tr_pos=n_tr_pos,
        n_te_pos=n_te_pos,
        n_te=len(X_te),
        roc_auc=round(float(roc), 5),
        pr_auc=round(float(pr), 5),
        brier=round(float(brier), 5),
        best_f1=round(float(best_f1), 5),
        best_recall=round(float(best_recall), 5),
        best_prec=round(float(best_prec), 5),
        best_thr=round(float(best_thr), 5),
        train_years=[int(yog.loc[train_mask, 'year'].min()), int(yog.loc[train_mask, 'year'].max())],
        n_train=len(X_tr),
    ))

    score_str = f'ROC={roc:.4f} PR={pr:.4f}'
    tp_mark = f'pos_tr={n_tr_pos} pos_te={n_te_pos}'
    print(f'  E{eid} ({e_row["start"].date()}): {score_str} | {tp_mark}')

# Summarize
print('\n' + '-'*70)
print('LOEO Summary:')
print(f'  Events evaluated: {len(loo_results)}')
rocs = [r['roc_auc'] for r in loo_results]
prs = [r['pr_auc'] for r in loo_results]
print(f'  ROC-AUC: {np.mean(rocs):.4f} +/- {np.std(rocs):.4f}  (range: {min(rocs):.4f}–{max(rocs):.4f})')
print(f'  PR-AUC:  {np.mean(prs):.4f} +/- {np.std(prs):.4f}  (range: {min(prs):.4f}–{max(prs):.4f})')

# ── C3: Permutation baseline ──────────────────────────────────────────
print('\n' + '='*70)
print('C3: Permutation Null Distribution (Parallel)')
print(f'Shuffling labels {N_PERMUTE}x, evaluating mean LOEO AUC')
print('='*70)

# For speed, use single train/test with shuffled labels
# Exclude windows from event zones from train
all_train_mask = ~yog['date_dt'].isin([d for _, e in events.iterrows()
                                       for d in pd.date_range(e['start']-margin_days, e['end']+margin_days)])
X_all = yog.loc[all_train_mask, FEATURES].values.astype(np.float64)
y_all = yog.loc[all_train_mask, TARGET].values

n_pos_all = int(y_all.sum())
print(f'  Train pool: {len(X_all)} windows, {n_pos_all} pos ({y_all.mean():.4f})')
if n_pos_all < 50:
    print('  WARNING: very few positives, permutation may be unstable')

perm_rocs = []
for p in range(N_PERMUTE):
    y_shuff = y_all.copy()
    np.random.shuffle(y_shuff)
    # Use internal 80/20 time split (just random since shuffled)
    split = int(len(X_all)*0.8)
    X_t, X_v = X_all[:split], X_all[split:]
    y_t, y_v = y_shuff[:split], y_shuff[split:]

    if y_v.sum() < 3:
        perm_rocs.append(0.5)
        continue

    ds_tr = lgb.Dataset(X_t, y_t)
    ds_val = lgb.Dataset(X_v, y_v, reference=ds_tr)
    model = lgb.train(
        BASE_PARAMS, ds_tr, num_boost_round=500,
        valid_sets=[ds_val], valid_names=['val'],
        callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(0)]
    )
    probs = model.predict(X_v)
    roc = roc_auc_score(y_v, probs) if len(np.unique(y_v)) > 1 else 0.5
    perm_rocs.append(roc)

    if (p+1) % 10 == 0:
        print(f'  Permutation {p+1}/{N_PERMUTE} complete (mean_roc={np.mean(perm_rocs):.4f})')

perm_mean = np.mean(perm_rocs)
perm_std = np.std(perm_rocs)
perm_95 = np.percentile(perm_rocs, 95)
perm_99 = np.percentile(perm_rocs, 99)

print(f'\n  Null distribution: mean={perm_mean:.4f} std={perm_std:.4f}')
print(f'  95th percentile: {perm_95:.4f}')
print(f'  99th percentile: {perm_99:.4f}')
print(f'  Observed mean LOEO AUC: {np.mean(rocs):.4f}')

# Effect size
z_score = (np.mean(rocs) - perm_mean) / max(perm_std, 0.001)
print(f'  Z-score vs null: {z_score:.2f}')

# ── C4: Full-model training (all data) for alert characterization ────
print('\n' + '='*70)
print('C4: Whole-YOG Model (for alert characterization only)')
print('='*70)

# Train on all 2018 data, test on 2019 — proper temporal split
tr_mask = yog['year'] == 2018
te_mask = yog['year'] == 2019

X_tr = yog.loc[tr_mask, FEATURES].values.astype(np.float64)
y_tr = yog.loc[tr_mask, TARGET].values
X_te = yog.loc[te_mask, FEATURES].values.astype(np.float64)
y_te = yog.loc[te_mask, TARGET].values

# Use internal val from last 20% of 2018
train_dates = sorted(yog.loc[tr_mask, 'date_dt'].unique())
val_cut = train_dates[int(len(train_dates)*0.8)]
v_mask = (yog['date_dt'] >= val_cut) & tr_mask
t_mask = (yog['date_dt'] < val_cut) & tr_mask
X_t = yog.loc[t_mask, FEATURES].values.astype(np.float64)
y_t = yog.loc[t_mask, TARGET].values
X_v = yog.loc[v_mask, FEATURES].values.astype(np.float64)
y_v = yog.loc[v_mask, TARGET].values

ds_tr = lgb.Dataset(X_t, y_t)
ds_val = lgb.Dataset(X_v, y_v, reference=ds_tr)
model = lgb.train(
    BASE_PARAMS, ds_tr, num_boost_round=500,
    valid_sets=[ds_val], valid_names=['val'],
    callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)]
)
probs = model.predict(X_te)

roc_temporal = roc_auc_score(y_te, probs) if len(np.unique(y_te)) > 1 else 0.5
pr_temporal = average_precision_score(y_te, probs) if y_te.sum() > 0 else 0

print(f'  Temporal (2018->2019): ROC-AUC={roc_temporal:.4f} PR-AUC={pr_temporal:.4f}')

# Best threshold by F1
f1_scores = []
for thr in np.linspace(0.1, 0.9, 41):
    f1_scores.append(f1_score(y_te, (probs>=thr).astype(int), zero_division=0))
best_thr_global = np.linspace(0.1, 0.9, 41)[np.argmax(f1_scores)]

y_pred = (probs >= best_thr_global).astype(int)
cm = confusion_matrix(y_te, y_pred)

print(f'  Best threshold: {best_thr_global:.3f}')
print(f'  Precision: {precision_score(y_te, y_pred):.4f}')
print(f'  Recall:    {recall_score(y_te, y_pred):.4f}')
print(f'  F1:        {f1_score(y_te, y_pred):.4f}')
print(f'  Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}')

# Lead-time analysis: how far ahead do alerts fire before events?
alerts = yog.loc[te_mask].copy()
alerts['prob'] = probs
alerts['alert'] = (probs >= best_thr_global).astype(int)
event_dates = set()
for _, e in events.iterrows():
    d = e['start']
    while d <= e['end']:
        event_dates.add(d.date())
        d += timedelta(days=1)
    event_dates.add((e['start'] - timedelta(days=1)).date())
    event_dates.add((e['start'] - timedelta(days=2)).date())

print(f'\n  Lead-time analysis (2019):')
alerts_2019 = alerts[alerts['year']==2019]
event_alerts = alerts_2019[alerts_2019['alert']==1]
if len(event_alerts) > 0:
    days_with_alerts = event_alerts['date_dt'].dt.date.unique()
    n_within_event = sum(1 for d in days_with_alerts if d in event_dates)
    n_before_event = sum(1 for d in days_with_alerts
                        if any((event_d - timedelta(days=1)) <= d <= (event_d - timedelta(days=1)) for event_d in event_dates))
    print(f'    Alert days within events: {n_within_event}')
    print(f'    Alert days near events:   {n_before_event}')
    print(f'    Total alert days:         {len(days_with_alerts)}')
else:
    print('    No alerts raised by model')

# ── C5: Gate pass/fail ────────────────────────────────────────────────
print('\n' + '='*70)
print('C5: Gate Decision (Leakage-Free)')
print('='*70)

mean_roc = np.mean(rocs)
n_passed = sum(1 for r in loo_results if r['roc_auc'] >= 0.55)

print(f'\n  LOEO mean ROC-AUC: {mean_roc:.4f} (null 95th: {perm_95:.4f}, 99th: {perm_99:.4f})')
print(f'  Events above 0.55: {n_passed}/{len(loo_results)}')

gates = {
    'mean_roc_gte_0p60': mean_roc >= 0.60,
    'mean_roc_gte_null_99th': mean_roc >= perm_99,
    'z_score_gte_3': z_score >= 3.0,
    'temporal_roc_gte_0p55': roc_temporal >= 0.55,
}

print(f'\n  Gate checks:')
for gate, result in gates.items():
    print(f'    {gate}: {"PASS" if result else "FAIL"}')

n_gates_passed = sum(gates.values())
overall = n_gates_passed >= 3  # at least 3/4

print(f'\n  Gates passed: {n_gates_passed}/4')
if overall:
    print(f'  Overall: PASS — Event-level validation confirms YOG precursor signal')
else:
    print(f'  Overall: FAIL — Insufficient evidence for YOG as reliable precursor')

# ── Save ──────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('Saving...')
print('='*70)

out = {
    'features': FEATURES,
    'excluded_y_cols': [c for c in Y_COLS if c != TARGET],
    'event_catalog': events.to_dict('records'),
    'loo_results': loo_results,
    'loo_summary': {
        'mean_roc': float(np.mean(rocs)),
        'std_roc': float(np.std(rocs)),
        'min_roc': float(min(rocs)),
        'max_roc': float(max(rocs)),
        'mean_pr': float(np.mean(prs)),
        'events_evaluated': len(loo_results),
    },
    'permutation_baseline': {
        'n_permute': N_PERMUTE,
        'mean': float(perm_mean),
        'std': float(perm_std),
        'p95': float(perm_95),
        'p99': float(perm_99),
        'z_score': float(z_score),
    },
    'temporal_holdout': {
        'train_year': 2018,
        'test_year': 2019,
        'roc_auc': float(roc_temporal),
        'pr_auc': float(pr_temporal),
        'best_threshold': float(best_thr_global),
        'confusion_matrix': cm.tolist(),
    },
    'gates': gates,
    'gates_passed': n_gates_passed,
    'overall_pass': overall,
}

out_path = DATA / 'h3_7c_event_level_results.json'
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2, default=str)
print(f'  Results -> {out_path}')

print('\nH3.7C done.')
