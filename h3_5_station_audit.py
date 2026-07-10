"""H3.5 Station-wise Audit — M55_y7d
====================================
For each station, compute single-feature ROC-AUC and LightGBM CV.
Goal: distinguish "no signal at all" vs "signal destroyed by station aggregation".
"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb

# === Load ===
df = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv')
META_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']
LABEL_COLS = [c for c in df.columns if c.startswith('y_')]
FEATURE_COLS = [c for c in df.columns if c not in META_COLS + LABEL_COLS]
TARGET = 'y_M55_y7d'

STATIONS = ['SCN', 'MLB', 'SBG', 'YOG']

print('='*70)
print('H3.5 STATION-WISE AUDIT — M55_y7d')
print('='*70)
print()

# === Station-level event counts ===
ev = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv')
ev['datetime'] = pd.to_datetime(ev['datetime'])
n_events_total = len(ev)
n_events_m55 = len(ev[ev['Magnitude'] >= 5.5])
print(f'Catalog (<=300km): {n_events_total} total, {n_events_m55} M>=5.5')
print()

all_results = []

for st in STATIONS:
    print('='*70)
    print(f'STATION: {st}')
    print('='*70)
    
    sdf = df[df['station'] == st].copy()
    y = sdf[TARGET].values
    n_pos = int(y.sum())
    n_total = len(y)
    pos_rate = y.mean()
    
    print(f'  Windows: {n_total}')
    print(f'  Positive: {n_pos}  (rate: {pos_rate:.5f})')
    
    # Count M>=5.5 events for this station's windows
    print(f'  100 closest events to station (if any):')
    
    # === 1. Single-feature ROC-AUC ===
    print(f'\n  --- Single-Feature ROC-AUC ---')
    sf_rows = []
    for f in FEATURE_COLS:
        vals = sdf[f].values
        mask = ~np.isnan(vals)
        if mask.sum() < 50:
            continue
        yy = y[mask]
        vv = vals[mask]
        try:
            auc_pos = roc_auc_score(yy, vv)
            auc_neg = roc_auc_score(yy, -vv)
            best = max(auc_pos, auc_neg)
        except:
            best = 0.5
        
        pos_vals = vv[yy == 1]
        neg_vals = vv[yy == 0]
        if len(pos_vals) > 5 and len(neg_vals) > 5:
            mu_p, mu_n = pos_vals.mean(), neg_vals.mean()
            s_p, s_n = pos_vals.std(ddof=1), neg_vals.std(ddof=1)
            n_p, n_n = len(pos_vals), len(neg_vals)
            sp = np.sqrt(((n_p-1)*s_p**2 + (n_n-1)*s_n**2) / (n_p + n_n - 2))
            d = (mu_p - mu_n) / sp if sp > 0 else 0.0
        else:
            d = 0.0
        
        sf_rows.append({'feature': f, 'best_auc': best, 'cohens_d': d})
    
    sf_df = pd.DataFrame(sf_rows).sort_values('best_auc', ascending=False)
    best_auc = sf_df['best_auc'].max()
    best_feat = sf_df.iloc[0]['feature']
    n_auc_55 = (sf_df['best_auc'] > 0.55).sum()
    n_auc_52 = (sf_df['best_auc'] > 0.52).sum()
    max_d = sf_df['cohens_d'].abs().max()
    
    print(f'  Best AUC: {best_auc:.4f}  ({best_feat})')
    for _, r in sf_df.head(5).iterrows():
        print(f'    {r["feature"]:>25s}  AUC={r["best_auc"]:.4f}  d={r["cohens_d"]:.4f}')
    print(f'  Features AUC>0.55: {n_auc_55}  AUC>0.52: {n_auc_52}')
    print(f'  Max |Cohen d|: {max_d:.4f}')
    
    # === 2. LightGBM with time-based CV ===
    print(f'\n  --- LightGBM (TimeSeriesSplit, 3 folds) ---')
    sdf_sorted = sdf.sort_values('t_start').reset_index(drop=True)
    X = sdf_sorted[FEATURE_COLS].values
    y_sorted = sdf_sorted[TARGET].values
    
    tscv = TimeSeriesSplit(n_splits=3)
    fold_aucs = []
    fold_prs = []
    
    for fold, (train_idx, valid_idx) in enumerate(tscv.split(X)):
        fold += 1
        X_tr, X_va = X[train_idx], X[valid_idx]
        y_tr, y_va = y_sorted[train_idx], y_sorted[valid_idx]
        
        if y_tr.sum() < 2 or y_va.sum() < 2:
            print(f'    Fold {fold}: SKIP (too few positives)')
            continue
        
        lgb_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_COLS)
        lgb_va = lgb.Dataset(X_va, label=y_va, reference=lgb_tr, feature_name=FEATURE_COLS)
        
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'learning_rate': 0.05,
            'num_leaves': 31,
            'seed': 42,
            'verbosity': -1,
        }
        
        model = lgb.train(
            params, lgb_tr,
            num_boost_round=500,
            valid_sets=[lgb_va],
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)],
        )
        preds = model.predict(X_va, num_iteration=model.best_iteration)
        auc = roc_auc_score(y_va, preds)
        fold_aucs.append(auc)
        print(f'    Fold {fold}: AUC={auc:.4f}  (best_iter={model.best_iteration})')
    
    if fold_aucs:
        mean_auc = np.mean(fold_aucs)
        print(f'  LightGBM mean AUC: {mean_auc:.4f}')
    else:
        mean_auc = np.nan
        print(f'  LightGBM: no valid folds')
    
    all_results.append({
        'station': st,
        'n_windows': n_total,
        'n_pos': n_pos,
        'pos_rate': pos_rate,
        'best_feature_auc': round(best_auc, 4),
        'best_feature': best_feat,
        'n_auc_gt_055': n_auc_55,
        'n_auc_gt_052': n_auc_52,
        'max_cohens_d': round(max_d, 4),
        'lgbm_mean_auc': round(mean_auc, 4) if not np.isnan(mean_auc) else 0.0,
    })
    print()

# === Summary table ===
print('='*70)
print('H3.5 SUMMARY')
print('='*70)
print(f'{"Station":>6s} {"#Win":>7s} {"#Pos":>6s} {"Rate":>8s} {"BestAUC":>8s} {"AUC>0.55":>9s} {"AUC>0.52":>9s} {"Max|d|":>8s} {"LGBM_AUC":>8s} {"BestFeat":>22s}')
print(f'{"-"*6} {"-"*7} {"-"*6} {"-"*8} {"-"*8} {"-"*9} {"-"*9} {"-"*8} {"-"*8} {"-"*22}')
for r in all_results:
    print(f'{r["station"]:>6s} {r["n_windows"]:>7d} {r["n_pos"]:>6d} {r["pos_rate"]:>8.5f} {r["best_feature_auc"]:>8.4f} {r["n_auc_gt_055"]:>9d} {r["n_auc_gt_052"]:>9d} {r["max_cohens_d"]:>8.4f} {r["lgbm_mean_auc"]:>8.4f} {r["best_feature"]:>22s}')

print()
print('INTERPRETATION:')
print('  If Best AUC > 0.55 for ANY station -> H1R-V2 has signal, problem is aggregation')
print('  If ALL stations Best AUC < 0.55 -> H1R-V2 truly lacks precursor information')
print('='*70)
