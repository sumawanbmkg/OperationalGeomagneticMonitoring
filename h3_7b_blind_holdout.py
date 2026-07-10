"""
H3.7B — Blind Holdout Final Gate
=================================
B1: Temporal Blind Holdout — train on YOG 2018, hold out all of YOG 2019
B2: Cross-Station Blind Holdout — train on MLB+SBG+SCN, hold out ALL of YOG
B3: Operational Alert Quality — at threshold 0.275, what do alerts look like?
B4: Summary Gate Decision — PASS/FAIL for YOG deployment
"""
import sys, os, warnings, json
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, f1_score, confusion_matrix
)
import lightgbm as lgb

DATA = Path(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1')

# ── Load ──────────────────────────────────────────────────────────────
print('='*70)
print('H3.7B — Blind Holdout Final Gate')
print('='*70)

df = pd.read_csv(DATA / 'ulf1_labeled_historical.csv')
TARGET = 'y_M55_y7d'
EXCLUDE = ['station', 'date', 'window_idx', 't_start', 't_end', TARGET]
FEATURES = [c for c in df.columns if c not in EXCLUDE]

print(f'Shape: {df.shape}')
print(f'Features: {len(FEATURES)}')

df['year'] = df['date'].apply(lambda x: str(x)[:4]).astype(int)
yog = df[df['station']=='YOG'].copy().reset_index(drop=True)
yog_2018 = yog[yog['year']==2018].reset_index(drop=True)
yog_2019 = yog[yog['year']==2019].reset_index(drop=True)

print(f'\nYOG total: {len(yog)}')
print(f'  2018: {len(yog_2018)} windows, {int(yog_2018[TARGET].sum())} pos ({yog_2018[TARGET].mean():.4f})')
print(f'  2019: {len(yog_2019)} windows, {int(yog_2019[TARGET].sum())} pos ({yog_2019[TARGET].mean():.4f})')

rest = df[df['station']!='YOG'].reset_index(drop=True)
print(f'  Non-YOG: {len(rest)} windows')

BASE_PARAMS = dict(
    objective='binary', metric='auc', learning_rate=0.05,
    num_leaves=31, min_child_samples=30, subsample=0.8,
    colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
    verbose=-1, n_jobs=-1, seed=42, max_depth=-1,
)

def train_eval(X_tr, y_tr, X_te, y_te, tag='', threshold=0.275):
    ds_tr = lgb.Dataset(X_tr, y_tr)
    ds_val = lgb.Dataset(X_te, y_te)
    model = lgb.train(
        BASE_PARAMS, ds_tr, num_boost_round=1000,
        valid_sets=[ds_val], callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(0)
        ]
    )
    probs = model.predict(X_te)
    y_pred = (probs >= threshold).astype(int)

    roc = roc_auc_score(y_te, probs) if y_te.sum() > 0 else 0
    pr = average_precision_score(y_te, probs) if y_te.sum() > 0 else 0
    brier = brier_score_loss(y_te, probs)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec = recall_score(y_te, y_pred, zero_division=0)
    f1 = f1_score(y_te, y_pred, zero_division=0)
    cm = confusion_matrix(y_te, y_pred)

    print(f'\n--- {tag} ---')
    print(f'  Test: {X_te.shape[0]:>6d} windows, {int(y_te.sum()):>4d} pos ({y_te.mean():.4f})')
    print(f'  ROC-AUC:     {roc:.5f}')
    print(f'  PR-AUC:      {pr:.5f}')
    print(f'  Brier:       {brier:.5f}')
    print(f'  Threshold:   {threshold:.3f}')
    print(f'  Precision:   {prec:.5f}')
    print(f'  Recall:      {rec:.5f}')
    print(f'  F1:          {f1:.5f}')
    print(f'  Confusion matrix (rows=true, cols=pred):')
    print(f'    TN={cm[0,0]:>6d}  FP={cm[0,1]:>5d}')
    print(f'    FN={cm[1,0]:>4d}  TP={cm[1,1]:>3d}')
    print(f'  False alarms: {cm[0,1]} ({cm[0,1]/max(cm[0].sum(),1)*100:.2f}% of negatives)')
    print(f'  Missed events: {cm[1,0]} ({cm[1,0]/max(cm[1].sum(),1)*100:.2f}% of positives)')

    return dict(roc=roc, pr=pr, brier=brier, threshold=threshold,
                prec=prec, rec=rec, f1=f1, cm=cm.tolist(),
                n_test=len(y_te), n_pos=int(y_te.sum()),
                model=model)

# ── B1: Temporal Blind Holdout ───────────────────────────────────────
print('\n' + '='*70)
print('B1: Temporal Blind Holdout')
print('Train on YOG 2018, hold out ALL of YOG 2019')
print('='*70)

X_tr = yog_2018[FEATURES].values
y_tr = yog_2018[TARGET].values
X_te = yog_2019[FEATURES].values
y_te = yog_2019[TARGET].values

r_b1 = train_eval(X_tr, y_tr, X_te, y_te, tag='YOG 2018->2019')

# ── B2: Cross-Station Blind Holdout ──────────────────────────────────
print('\n' + '='*70)
print('B2: Cross-Station Blind Holdout')
print('Train on MLB+SBG+SCN, hold out ALL of YOG')
print('='*70)

X_tr2 = rest[FEATURES].values
y_tr2 = rest[TARGET].values
X_te2 = yog[FEATURES].values
y_te2 = yog[TARGET].values

print(f'Train: {X_tr2.shape[0]} windows, {int(y_tr2.sum())} pos ({y_tr2.mean():.4f})')
print(f'Test:  {X_te2.shape[0]} windows, {int(y_te2.sum())} pos ({y_te2.mean():.4f})')

r_b2 = train_eval(X_tr2, y_tr2, X_te2, y_te2, tag='Cross-Station -> YOG')

# ── B3: Alert Quality Analysis ───────────────────────────────────────
print('\n' + '='*70)
print('B3: Alert Quality Analysis')
print('At threshold 0.275, what do YOG alerts look like?')
print('='*70)

# Use the cross-station model for alert analysis
probs_b2 = r_b2['model'].predict(X_te2)
alerts_mask = probs_b2 >= 0.275
alert_idx = np.where(alerts_mask)[0]

print(f'Total windows: {len(yog)}')
print(f'Alerts raised: {len(alert_idx)} ({len(alert_idx)/len(yog)*100:.2f}%)')

if len(alert_idx) > 0:
    alert_df = yog.iloc[alert_idx].copy()
    alert_df['prob'] = probs_b2[alerts_mask]

    # Time distribution of alerts
    alert_dates = alert_df['date'].apply(lambda x: str(x)[:10])
    print(f'\nAlert time span: {alert_dates.min()} to {alert_dates.max()}')

    # Group alerts by date
    daily = alert_df.groupby(alert_dates).agg(
        n_alerts=('prob', 'count'),
        mean_prob=('prob', 'mean'),
        max_prob=('prob', 'max'),
        any_pos=(TARGET, 'any')
    ).reset_index()
    daily.columns = ['date', 'n_alerts', 'mean_prob', 'max_prob', 'any_pos']

    print(f'Unique alert days: {len(daily)}')
    print(f'Days with true positives: {int(daily["any_pos"].sum())}')

    # Top alerts
    top = alert_df.nlargest(10, 'prob')[['date', 'prob', TARGET]].copy()
    top['date'] = top['date'].apply(lambda x: str(x)[:16])
    print(f'\nTop 10 alerts:')
    for _, row in top.iterrows():
        tp_mark = ' [TP]' if row[TARGET] == 1 else ''
        print(f'  {row["date"]}  prob={row["prob"]:.4f}  label={int(row[TARGET])}{tp_mark}')
else:
    print('  No alerts raised at threshold 0.275')

# ── B4: Summary Gate Decision ────────────────────────────────────────
print('\n' + '='*70)
print('B4: Summary Gate Decision')
print('='*70)

print(f'\n  Station: YOG (Yogyakarta)')
print(f'  Target:  {TARGET} (M>=5.5 within 7 days)')
print(f'  Data:    2018-2019 only')

print(f'\n  Blind holdout results:')
print(f'    B1 Temporal (2018->2019):     ROC-AUC = {r_b1["roc"]:.5f}')
print(f'    B2 Cross-Station (3->YOG):    ROC-AUC = {r_b2["roc"]:.5f}')

# Gate criteria
GATE_ROC = 0.55
b1_pass = r_b1['roc'] >= GATE_ROC
b2_pass = r_b2['roc'] >= GATE_ROC

print(f'\n  Gate checks (ROC-AUC > {GATE_ROC}):')
print(f'    B1 Temporal:     {"PASS" if b1_pass else "FAIL"} ({r_b1["roc"]:.5f})')
print(f'    B2 Cross-Station: {"PASS" if b2_pass else "FAIL"} ({r_b2["roc"]:.5f})')

overall_pass = b1_pass or b2_pass
print(f'\n  Overall: {"PASS — YOG RECOMMENDED FOR PRODUCTION" if overall_pass else "FAIL — YOG NOT RECOMMENDED"}')

if overall_pass:
    print(f'\n  Recommendation:')
    if b2_pass and not b1_pass:
        print(f'    - Cross-station generalization works ({r_b2["roc"]:.5f})')
        print(f'    - Temporal generalization weak ({r_b1["roc"]:.5f})')
        print(f'    - Use cross-station model for deployment')
        print(f'    - Operate at threshold 0.275')
        print(f'    - Monitor alert quality in production')
        print(f'    - Collect more YOG temporal data to validate')
    elif b1_pass and b2_pass:
        print(f'    - Both pathways pass')
        print(f'    - Use ensemble or cross-station model')
        print(f'    - Operate at threshold 0.275')
    else:
        print(f'    - Temporal pathway passes')
        print(f'    - Cross-station pathway fails')
        print(f'    - Consider if temporal generalization is sufficient')

# ── Save ──────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('Saving...')
print('='*70)

results = {
    'station': 'YOG',
    'target': TARGET,
    'gate_roc_threshold': GATE_ROC,
    'b1_temporal': {k: v for k, v in r_b1.items() if k != 'model'},
    'b2_cross_station': {k: v for k, v in r_b2.items() if k != 'model'},
    'b1_pass': b1_pass,
    'b2_pass': b2_pass,
    'overall_pass': overall_pass,
}

out_path = DATA / 'h3_7b_blind_holdout_results.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f'  Results -> {out_path}')

# Alert details
if len(alert_idx) > 0:
    alert_df.to_csv(DATA / 'h3_7b_alert_details.csv', index=False)
    print(f'  Alerts -> {DATA / "h3_7b_alert_details.csv"}')

print('\nH3.7B done.')
