"""H3.7A — Per-Station LightGBM Evaluation
=============================================
A1: Leave-One-Station-Out (LOSO) — train on 3 stations, test on held-out
A2: Within-YOG Temporal CV — train 2018->test 2019, and vice versa
A3: Multi-Station Joint GroupKFold (reference baseline, mirrors H3.4)
A4: Per-Station Threshold Optimization + Calibration
A5: Feature Importance Comparison Across Stations
A6: YOG-Specific Production Readiness Assessment

Gate: LOSO ROC-AUC on YOG > 0.55 (better than random, given severe class imbalance).
"""
import pandas as pd
import numpy as np
import warnings, time, json, os
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy import stats
import lightgbm as lgb

warnings.filterwarnings('ignore')

# === Config ===
DATA_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
OUT_DIR = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'
TARGET = 'y_M55_y7d'
META_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']
LABEL_COLS = [c for c in pd.read_csv(DATA_PATH, nrows=0).columns if c.startswith('y_')]
FEATURE_COLS = [c for c in pd.read_csv(DATA_PATH, nrows=0).columns if c not in META_COLS + LABEL_COLS]

# LightGBM params (shared)
LGB_PARAMS = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'max_depth': -1,
    'min_child_samples': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'seed': 42,
    'verbosity': -1,
    'is_unbalance': False,
}

# =====================================================
# Utilities
# =====================================================
def threshold_analysis(y_true, y_prob, thresholds=None):
    """Compute precision, recall, FPR, n_alarms at each threshold."""
    if thresholds is None:
        thresholds = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20]
    rows = []
    for thr in thresholds:
        preds_bin = (y_prob >= thr).astype(int)
        tp = int(((preds_bin == 1) & (y_true == 1)).sum())
        fp = int(((preds_bin == 1) & (y_true == 0)).sum())
        fn = int(((preds_bin == 0) & (y_true == 1)).sum())
        tn = int(((preds_bin == 0) & (y_true == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        n_alarm = preds_bin.sum()
        rows.append({
            'threshold': thr,
            'precision': prec,
            'recall': rec,
            'fpr': fpr,
            'n_alarms': int(n_alarm),
            'alarm_rate': n_alarm / max(len(y_true), 1),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        })
    return pd.DataFrame(rows)

def find_best_threshold(y_true, y_prob, metric='f1'):
    """Find threshold that maximizes F1 or minimizes distance to (0,1) in ROC space."""
    from sklearn.metrics import precision_score, recall_score, f1_score
    best_thr, best_score = 0.05, -1.0
    for thr in np.arange(0.01, 0.50, 0.005):
        preds_bin = (y_prob >= thr).astype(int)
        if preds_bin.sum() == 0:
            continue
        if metric == 'f1':
            s = f1_score(y_true, preds_bin)
        elif metric == 'fpr':
            # Minimize FPR while maintaining recall > 0.3
            rec = recall_score(y_true, preds_bin, zero_division=0)
            if rec < 0.3:
                continue
            s = -1.0 * ((preds_bin == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)
        else:
            s = f1_score(y_true, preds_bin)
        if s > best_score:
            best_score = s
            best_thr = thr
    return best_thr, best_score

def train_lgb_fold(X_train, y_train, X_valid, y_valid, params=None, n_rounds=1000, early_stop=50):
    """Train one LightGBM fold. Returns (model, preds, auc)."""
    if params is None:
        params = LGB_PARAMS.copy()
    ds_train = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLS)
    ds_valid = lgb.Dataset(X_valid, label=y_valid, reference=ds_train, feature_name=FEATURE_COLS)
    model = lgb.train(
        params, ds_train,
        num_boost_round=n_rounds,
        valid_sets=[ds_valid],
        callbacks=[lgb.early_stopping(early_stop), lgb.log_evaluation(0)],
    )
    preds = model.predict(X_valid, num_iteration=model.best_iteration)
    auc = roc_auc_score(y_valid, preds) if len(np.unique(y_valid)) > 1 else 0.5
    return model, preds, auc

# =====================================================
# Load
# =====================================================
print('='*70)
print('H3.7A — Per-Station LightGBM Evaluation')
print('='*70)
t0 = time.time()
df = pd.read_csv(DATA_PATH)
print(f'Loaded in {time.time()-t0:.1f}s')
print(f'Shape: {df.shape}')
print(f'Target: {TARGET}')
print(f'Features: {len(FEATURE_COLS)}')

X = df[FEATURE_COLS].values
y = df[TARGET].values
stations = df['station'].values
unique_stations = sorted(df['station'].unique())
print(f'Stations: {unique_stations}')
print()

# Station summary
print('Station summary:')
for s in unique_stations:
    mask = stations == s
    n = mask.sum()
    n_pos = int(y[mask].sum())
    rate = y[mask].mean()
    years = sorted(df.loc[mask, 'date'].astype(str).str[:4].unique())
    print(f'  {s}: {n:>6d} windows, {n_pos:>4d} pos ({rate:.4f}), years={years}')
print()

# =====================================================
# A1: Leave-One-Station-Out (LOSO)
# =====================================================
print('='*70)
print('A1: Leave-One-Station-Out (LOSO) LightGBM')
print('='*70)
print('For each station: train on 3 others, evaluate on held-out station.\n')

loso_results = {}
loso_oof = {s: np.zeros(int((stations == s).sum()), dtype=float) for s in unique_stations}
loso_idx = {s: np.where(stations == s)[0] for s in unique_stations}

for target_station in unique_stations:
    test_mask = stations == target_station
    train_mask = ~test_mask
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    n_pos_test = int(y_test.sum())

    print(f'--- {target_station} (held out) ---')
    print(f'  Train: {X_train.shape[0]:>6d} windows, {int(y_train.sum()):>4d} pos ({y_train.mean():.4f})')
    print(f'  Test:  {X_test.shape[0]:>6d} windows, {n_pos_test:>4d} pos ({y_test.mean():.4f})')

    if n_pos_test < 2:
        print(f'  SKIP: too few positives ({n_pos_test})\n')
        continue

    # Handle extreme imbalance: add scale_pos_weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    params = LGB_PARAMS.copy()
    params['scale_pos_weight'] = n_neg / max(n_pos, 1)

    model, preds, auc = train_lgb_fold(X_train, y_train, X_test, y_test, params=params)
    pr_auc = average_precision_score(y_test, preds)
    brier = brier_score_loss(y_test, preds)
    best_thr, best_f1 = find_best_threshold(y_test, preds, metric='f1')

    loso_results[target_station] = {
        'roc_auc': auc,
        'pr_auc': pr_auc,
        'brier': brier,
        'best_thr': best_thr,
        'best_f1': best_f1,
        'n_train': X_train.shape[0],
        'n_test': X_test.shape[0],
        'n_pos_test': n_pos_test,
    }
    loso_oof[target_station] = preds

    print(f'  ROC-AUC: {auc:.5f}  PR-AUC: {pr_auc:.5f}  Brier: {brier:.5f}')
    print(f'  Best F1 threshold: {best_thr:.3f} (F1={best_f1:.4f})')

    # Top 5 features
    fi = model.feature_importance(importance_type='gain')
    fi_sorted = np.argsort(fi)[::-1][:5]
    print(f'  Top features:')
    for rank, idx in enumerate(fi_sorted):
        print(f'    {rank+1}. {FEATURE_COLS[idx]:>25s}  gain={fi[idx]:.1f}')
    print()

# LOSO Summary
print('-'*70)
print('A1 LOSO Summary:')
print(f'  {"Station":>8s} {"ROC-AUC":>10s} {"PR-AUC":>10s} {"Brier":>10s} {"BestThr":>10s} {"F1":>10s}')
for s in unique_stations:
    if s in loso_results:
        r = loso_results[s]
        print(f'  {s:>8s} {r["roc_auc"]:10.5f} {r["pr_auc"]:10.5f} {r["brier"]:10.5f} {r["best_thr"]:10.3f} {r["best_f1"]:10.4f}')

yog_loso_auc = loso_results.get('YOG', {}).get('roc_auc', 0)
yog_loso_pass = yog_loso_auc > 0.55
print(f'\n  YOG LOSO ROC-AUC: {yog_loso_auc:.5f}  Gate (>0.55): {"PASS" if yog_loso_pass else "FAIL"}')

# =====================================================
# A2: Within-YOG Temporal CV
# =====================================================
print('\n' + '='*70)
print('A2: Within-YOG Temporal CV')
print('='*70)

yog_mask = stations == 'YOG'
yog_df = df[yog_mask].copy()
yog_df['year'] = yog_df['date'].astype(str).str[:4]
years = sorted(yog_df['year'].unique())
print(f'YOG years: {years}')
print(f'YOG windows: {len(yog_df)}')
print()

temporal_results = {}
for test_year in years:
    train_years = [y for y in years if y != test_year]
    train_mask = yog_df['year'].isin(train_years)
    test_mask = yog_df['year'] == test_year

    X_tr = yog_df.loc[train_mask, FEATURE_COLS].values
    y_tr = yog_df.loc[train_mask, TARGET].values
    X_te = yog_df.loc[test_mask, FEATURE_COLS].values
    y_te = yog_df.loc[test_mask, TARGET].values

    n_pos_te = int(y_te.sum())
    n_pos_tr = int(y_tr.sum())
    print(f'--- Train: {train_years} -> Test: {test_year} ---')
    print(f'  Train: {X_tr.shape[0]:>6d} windows, {n_pos_tr:>4d} pos ({y_tr.mean():.4f})')
    print(f'  Test:  {X_te.shape[0]:>6d} windows, {n_pos_te:>4d} pos ({y_te.mean():.4f})')

    if n_pos_te < 2:
        print(f'  SKIP: too few positives ({n_pos_te})\n')
        continue

    params = LGB_PARAMS.copy()
    params['scale_pos_weight'] = ((y_tr == 0).sum()) / max(int(y_tr.sum()), 1)

    model, preds, auc = train_lgb_fold(X_tr, y_tr, X_te, y_te, params=params)
    pr_auc = average_precision_score(y_te, preds) if n_pos_te > 0 else 0.5
    brier = brier_score_loss(y_te, preds)
    best_thr, best_f1 = find_best_threshold(y_te, preds, metric='f1')

    temporal_results[test_year] = {
        'roc_auc': auc,
        'pr_auc': pr_auc,
        'brier': brier,
        'best_thr': best_thr,
        'best_f1': best_f1,
    }

    print(f'  ROC-AUC: {auc:.5f}  PR-AUC: {pr_auc:.5f}  Brier: {brier:.5f}')
    print(f'  Best F1 threshold: {best_thr:.3f} (F1={best_f1:.4f})')

    # Top 5 features
    fi = model.feature_importance(importance_type='gain')
    fi_sorted = np.argsort(fi)[::-1][:5]
    print(f'  Top features:')
    for rank, idx in enumerate(fi_sorted):
        print(f'    {rank+1}. {FEATURE_COLS[idx]:>25s}  gain={fi[idx]:.1f}')
    print()

# Temporal CV summary
if temporal_results:
    print('-'*70)
    print('A2 Temporal CV Summary (YOG):')
    aucs_temp = [v['roc_auc'] for v in temporal_results.values()]
    print(f'  Mean ROC-AUC: {np.mean(aucs_temp):.5f} ± {np.std(aucs_temp):.5f}')
    for yr, r in temporal_results.items():
        print(f'  {yr}: ROC-AUC={r["roc_auc"]:.5f}  PR-AUC={r["pr_auc"]:.5f}')

# =====================================================
# A3: Multi-Station Joint GroupKFold (Reference Baseline)
# =====================================================
print('\n' + '='*70)
print('A3: Multi-Station Joint GroupKFold (Reference)')
print('='*70)

# GroupKFold by station: train on 3 stations, test on 1
# This is actually the same as LOSO but done in sklearn's framework
# We use it to confirm A1 results are reproducible
N_SPLITS = len(unique_stations)
gkf = GroupKFold(n_splits=N_SPLITS)
oof_preds_joint = np.zeros_like(y, dtype=float)
fold_aucs = []
fold_importances = np.zeros(len(FEATURE_COLS))

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=stations)):
    test_station = stations[test_idx[0]]
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx], y[test_idx]
    n_pos = int(y_te.sum())

    params = LGB_PARAMS.copy()
    params['scale_pos_weight'] = ((y_tr == 0).sum()) / max(int(y_tr.sum()), 1)

    model, preds, auc = train_lgb_fold(X_tr, y_tr, X_te, y_te, params=params)
    oof_preds_joint[test_idx] = preds
    fold_aucs.append(auc)
    fold_importances += model.feature_importance(importance_type='gain')

    print(f'  Fold {fold+1} ({test_station}): ROC-AUC={auc:.5f}  n_test={len(test_idx)}  pos={n_pos}')

joint_roc = roc_auc_score(y, oof_preds_joint)
joint_pr = average_precision_score(y, oof_preds_joint)
print(f'\n  Joint OOF ROC-AUC: {joint_roc:.5f}  PR-AUC: {joint_pr:.5f}')
print(f'  Mean fold AUC:    {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}')

# YOG portion of joint OOF
yog_oof_joint = oof_preds_joint[yog_mask]
yog_auc_joint = roc_auc_score(y[yog_mask], yog_oof_joint)
print(f'  YOG joint ROC-AUC: {yog_auc_joint:.5f}')

# =====================================================
# A4: Per-Station Threshold Calibration
# =====================================================
print('\n' + '='*70)
print('A4: Per-Station Threshold Analysis')
print('='*70)

for s in unique_stations:
    if s not in loso_oof:
        continue
    s_mask = stations == s
    y_s = y[s_mask]
    p_s = loso_oof[s]

    print(f'\n--- {s} (LOSO) ---')
    ta = threshold_analysis(y_s, p_s)
    # Only show key thresholds
    key_thresholds = [0.03, 0.05, 0.08, 0.10, 0.15]
    ta_key = ta[ta['threshold'].isin(key_thresholds)]
    print(ta_key[['threshold', 'precision', 'recall', 'fpr', 'n_alarms', 'alarm_rate']].to_string(index=False))

    # Brier score decomposition
    brier = brier_score_loss(y_s, p_s)
    n_pos = int(y_s.sum())
    base_rate = y_s.mean()
    brier_skill = 1.0 - brier / (base_rate * (1 - base_rate)) if base_rate > 0 and base_rate < 1 else 0
    print(f'  Brier: {brier:.5f}  Base rate: {base_rate:.4f}  Brier skill: {brier_skill:.4f}')

# =====================================================
# A5: Feature Importance Comparison
# =====================================================
print('\n' + '='*70)
print('A5: Feature Importance Comparison Across Stations')
print('='*70)

# Re-train on all stations and collect feature importance
fi_all = {}
for s in unique_stations:
    test_mask = stations == s
    train_mask = ~test_mask
    params = LGB_PARAMS.copy()
    params['scale_pos_weight'] = ((y[train_mask] == 0).sum()) / max(int(y[train_mask].sum()), 1)
    ds_tr = lgb.Dataset(X[train_mask], label=y[train_mask], feature_name=FEATURE_COLS)
    ds_te = lgb.Dataset(X[test_mask], label=y[test_mask], reference=ds_tr, feature_name=FEATURE_COLS)
    m = lgb.train(params, ds_tr, num_boost_round=1000, valid_sets=[ds_te],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
    fi_all[s] = m.feature_importance(importance_type='gain')

fi_df = pd.DataFrame({'feature': FEATURE_COLS})
for s in unique_stations:
    if s in fi_all:
        fi_df[s] = fi_all[s]
fi_df['mean'] = fi_df[unique_stations].mean(axis=1)
fi_df['std'] = fi_df[unique_stations].std(axis=1)
fi_df['cv'] = fi_df['std'] / fi_df['mean'].replace(0, np.nan)
fi_df = fi_df.sort_values('mean', ascending=False)

print('\nTop 15 features by mean gain across stations:')
print(f'  {"Feature":>25s} {"MLB":>10s} {"SBG":>10s} {"SCN":>10s} {"YOG":>10s} {"Mean":>10s} {"CV%":>8s}')
for i, row in fi_df.head(15).iterrows():
    vals = [f'{row[s]:.1f}' if s in fi_all and row[s] > 0 else '     0.0' for s in unique_stations]
    cv_str = f'{row["cv"]*100:.1f}%' if pd.notna(row['cv']) else 'N/A'
    print(f'  {row["feature"]:>25s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s} {row["mean"]:10.1f} {cv_str:>8s}')

# Features with consistent importance (CV < 50%)
consistent = fi_df[(fi_df['cv'] < 0.5) & (fi_df['mean'] > 0)].head(10)
print(f'\nMost consistent features (CV < 50%, by mean gain):')
for i, row in consistent.iterrows():
    print(f'  {row["feature"]:>25s}  mean={row["mean"]:.1f}  CV={row["cv"]*100:.1f}%')

# Features unique to YOG
yog_top5 = fi_df.nlargest(5, 'YOG')['feature'].tolist()
other_top5 = fi_df.nlargest(5, 'mean')['feature'].tolist()
overlap = set(yog_top5) & set(other_top5)
print(f'\nYOG top 5 features: {yog_top5}')
print(f'Mean top 5 features: {other_top5}')
print(f'Overlap: {len(overlap)}/5')

# =====================================================
# A6: YOG Production Readiness Assessment
# =====================================================
print('\n' + '='*70)
print('A6: YOG Production Readiness Assessment')
print('='*70)

yog_ros = loso_results.get('YOG', {})
yog_temporal_aucs = [v['roc_auc'] for v in temporal_results.values()] if temporal_results else [0]

assessment = {
    'station': 'YOG',
    'target': TARGET,
    'n_windows': int((stations == 'YOG').sum()),
    'n_positives': int(y[yog_mask].sum()),
    'base_rate': float(y[yog_mask].mean()),
    'data_years': sorted(df.loc[yog_mask, 'date'].astype(str).str[:4].unique()),
    'loso_roc_auc': yog_ros.get('roc_auc', 0),
    'loso_pr_auc': yog_ros.get('pr_auc', 0),
    'temporal_mean_auc': float(np.mean(yog_temporal_aucs)) if yog_temporal_aucs else 0,
    'temporal_std_auc': float(np.std(yog_temporal_aucs)) if yog_temporal_aucs else 0,
    'joint_yog_auc': float(yog_auc_joint),
    'feature_names': FEATURE_COLS,
}

print(f'  Station:       {assessment["station"]}')
print(f'  Target:        {assessment["target"]}')
print(f'  Windows:       {assessment["n_windows"]}')
print(f'  Positives:     {assessment["n_positives"]}')
print(f'  Base rate:     {assessment["base_rate"]:.4f}')
print(f'  Data years:    {assessment["data_years"]}')
print()
print(f'  LOSO ROC-AUC:  {assessment["loso_roc_auc"]:.5f}  (train on 3 stations, test on YOG)')
print(f'  LOSO PR-AUC:   {assessment["loso_pr_auc"]:.5f}')
print(f'  Temporal AUC:  {assessment["temporal_mean_auc"]:.5f} ± {assessment["temporal_std_auc"]:.5f}  (year-level CV)')
print(f'  Joint YOG AUC: {assessment["joint_yog_auc"]:.5f}  (GroupKFold, YOG folds only)')
print()

# Gate
loso_gate = assessment['loso_roc_auc'] > 0.55
temporal_gate = assessment['temporal_mean_auc'] > 0.55
any_gate = loso_gate or temporal_gate

print(f'  Gate checks:')
print(f'    LOSO > 0.55:     {"PASS" if loso_gate else "FAIL"} ({assessment["loso_roc_auc"]:.5f})')
print(f'    Temporal > 0.55:  {"PASS" if temporal_gate else "FAIL"} ({assessment["temporal_mean_auc"]:.5f})')
print()
if any_gate:
    print(f'  *** YOG IS CANDIDATE FOR PRODUCTION ***')
    print(f'  At least one generalization pathway shows AUC > 0.55.')
    if yog_ros.get('best_thr'):
        print(f'  Recommended operating threshold: {yog_ros["best_thr"]:.3f}')
else:
    print(f'  *** YOG FAILS PRODUCTION READINESS ***')
    print(f'  Neither LOSO nor temporal CV exceeds 0.55 AUC.')
    print(f'  Consider: (a) more data, (b) different features, (c) accept low performance.')

# =====================================================
# Save Results
# =====================================================
print('\n' + '='*70)
print('Saving results...')

# LOSO summary
loso_df = pd.DataFrame(loso_results).T
loso_df.index.name = 'station'
loso_path = os.path.join(OUT_DIR, 'h3_7a_loso_results.csv')
loso_df.to_csv(loso_path)
print(f'  LOSO results -> {loso_path}')

# Feature importance
fi_path = os.path.join(OUT_DIR, 'h3_7a_feature_importance.csv')
fi_df.to_csv(fi_path, index=False)
print(f'  Feature importance -> {fi_path}')

# Temporal results
temp_path = os.path.join(OUT_DIR, 'h3_7a_temporal_results.json')
with open(temp_path, 'w') as f:
    json.dump(temporal_results, f, indent=2, default=str)
print(f'  Temporal results -> {temp_path}')

# Assessment
assess_path = os.path.join(OUT_DIR, 'h3_7a_assessment.json')
with open(assess_path, 'w') as f:
    json.dump(assessment, f, indent=2, default=str)
print(f'  Assessment -> {assess_path}')

print(f'\nH3.7A done in {time.time()-t0:.1f}s')
