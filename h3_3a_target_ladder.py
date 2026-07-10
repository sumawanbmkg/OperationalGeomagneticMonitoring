"""H3.3A Target Ladder — Multi-Target Separability Benchmark
=========================================================
Single-feature ROC-AUC + Cohen's d across target variants.
Feature set frozen (H1R-V2), only target changes.
"""
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

TARGETS = ['y_M45_y3d', 'y_M50_y3d', 'y_M50_y7d', 'y_M55_y7d']
TARGET_LABELS = {
    'y_M45_y3d': 'M45_y3d',
    'y_M50_y3d': 'M50_y3d',
    'y_M50_y7d': 'M50_y7d',
    'y_M55_y7d': 'M55_y7d',
}

# === Load ===
df = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv')
META_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']
LABEL_COLS = [c for c in df.columns if c.startswith('y_')]
FEATURE_COLS = [c for c in df.columns if c not in META_COLS + LABEL_COLS]
print(f'Data: {df.shape}, Features: {len(FEATURE_COLS)}')
print(f'Targets to evaluate: {len(TARGETS)}')
print()

# === Event counts per target ===
# Count unique events: load effective catalog
ev = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv')
ev['datetime'] = pd.to_datetime(ev['datetime'])
print(f'Earthquake catalog (<=300km): {len(ev)} events')

for t in TARGETS:
    mag_thresh = float(t.split('_')[1].replace('M',''))  # 45/50/55
    lead_days = int(t.split('_y')[1].replace('d',''))    # 3/7
    cnt = len(ev[ev['Magnitude'] >= mag_thresh])
    n_pos = df[t].sum()
    base_rate = df[t].mean()
    print(f'  {TARGET_LABELS[t]}: {cnt} qualifying events, {int(n_pos)} positive windows, rate={base_rate:.4f}')

print()

# === Benchmark loop ===
results = []
for t in TARGETS:
    y = df[t].values
    print(f'{"="*60}')
    print(f'{TARGET_LABELS[t]} — Single-Feature ROC-AUC Ranking')
    print(f'{"="*60}')
    print(f'  Pos rate: {y.mean():.4f}  ({int(y.sum())} / {len(y)} windows)')
    
    target_rows = []
    for f in FEATURE_COLS:
        vals = df[f].values
        mask = ~np.isnan(vals)
        if mask.sum() < 100:
            continue
        yy = y[mask]
        vv = vals[mask]
        
        # ROC-AUC (best direction)
        try:
            auc_pos = roc_auc_score(yy, vv)
            auc_neg = roc_auc_score(yy, -vv)
            best_auc = max(auc_pos, auc_neg)
            direction = 'pos' if auc_pos >= auc_neg else 'neg'
        except:
            best_auc = 0.5
            direction = 'error'
        
        # Cohen's d
        pos_vals = vv[yy == 1]
        neg_vals = vv[yy == 0]
        if len(pos_vals) > 10 and len(neg_vals) > 10:
            mu_p, mu_n = pos_vals.mean(), neg_vals.mean()
            s_p, s_n = pos_vals.std(ddof=1), neg_vals.std(ddof=1)
            n_p, n_n = len(pos_vals), len(neg_vals)
            s_pooled = np.sqrt(((n_p-1)*s_p**2 + (n_n-1)*s_n**2) / (n_p + n_n - 2))
            cohens_d = (mu_p - mu_n) / s_pooled if s_pooled > 0 else 0.0
        else:
            cohens_d = 0.0
        
        # MW pval
        try:
            _, mw_pval = mannwhitneyu(pos_vals, neg_vals, alternative='two-sided')
        except:
            mw_pval = 1.0
        
        target_rows.append({
            'feature': f,
            'best_auc': best_auc,
            'direction': direction,
            'cohens_d': cohens_d,
            'mw_pval': mw_pval,
        })
    
    tdf = pd.DataFrame(target_rows).sort_values('best_auc', ascending=False)
    
    # Print top features
    print(f'  {"Feature":>20s}  {"AUC":>8s}  {"|d|":>8s}  {"Dir":>4s}')
    print(f'  {"-"*20}  {"-"*8}  {"-"*8}  {"-"*4}')
    for _, row in tdf.head(15).iterrows():
        print(f'  {row["feature"]:>20s}  {row["best_auc"]:8.4f}  {abs(row["cohens_d"]):8.4f}  {row["direction"]:>4s}')
    
    # Summary for this target
    best_auc = tdf['best_auc'].max()
    best_feat = tdf.iloc[0]['feature']
    n_auc_55 = (tdf['best_auc'] > 0.55).sum()
    n_auc_52 = (tdf['best_auc'] > 0.52).sum()
    max_d = tdf['cohens_d'].abs().max()
    n_d_01 = (tdf['cohens_d'].abs() > 0.1).sum()
    n_d_005 = (tdf['cohens_d'].abs() > 0.05).sum()
    
    print(f'\n  Best single-feature AUC: {best_auc:.4f} ({best_feat})')
    print(f'  Features with AUC > 0.55: {n_auc_55} / {len(tdf)}')
    print(f'  Features with AUC > 0.52: {n_auc_52} / {len(tdf)}')
    print(f'  Max |Cohen\'s d|: {max_d:.4f}')
    print(f'  Features with |d| > 0.1: {n_d_01} / {len(tdf)}')
    print(f'  Features with |d| > 0.05: {n_d_005} / {len(tdf)}')
    print()
    
    results.append({
        'target': TARGET_LABELS[t],
        'positive_rate': y.mean(),
        'n_positive': int(y.sum()),
        'n_windows': len(y),
        'best_auc': round(best_auc, 4),
        'best_feature': best_feat,
        'n_auc_gt_055': n_auc_55,
        'n_auc_gt_052': n_auc_52,
        'max_cohens_d': round(max_d, 4),
        'n_d_gt_01': n_d_01,
        'n_d_gt_005': n_d_005,
    })

# === Summary table ===
print('='*100)
print('H3.3A TARGET LADDER — SUMMARY')
print('='*100)
print(f'{"Target":<12s} {"PosRate":>8s} {"#Pos":>7s} {"#Win":>7s} {"BestAUC":>8s} {"AUC>0.55":>9s} {"AUC>0.52":>9s} {"Max|d|":>8s} {"|d|>0.1":>8s} {"|d|>0.05":>8s} {"BestFeat":>20s}')
print('-'*100)
for r in results:
    print(f'{r["target"]:<12s} {r["positive_rate"]:>8.4f} {r["n_positive"]:>7d} {r["n_windows"]:>7d} {r["best_auc"]:>8.4f} {r["n_auc_gt_055"]:>9d} {r["n_auc_gt_052"]:>9d} {r["max_cohens_d"]:>8.4f} {r["n_d_gt_01"]:>8d} {r["n_d_gt_005"]:>8d} {r["best_feature"]:>20s}')

print()
print('='*60)
print('GATE DECISION: Target kandidat produksi')
print(f'  Syarat:  Best single-feature AUC > 0.55')
print(f'           atau LightGBM AUC > 0.60 (nanti)')
print('='*60)

# Winning target
for r in results:
    if r['n_auc_gt_055'] > 0:
        print(f'  >>> {r["target"]}: {r["n_auc_gt_055"]} features with AUC > 0.55 -- KANDIDAT')
    else:
        print(f'      {r["target"]}: no feature AUC > 0.55')

print()
print('REKOMENDASI: Target pertama yang lolos gate -> lanjut ke H3.4 LightGBM baseline penuh')
