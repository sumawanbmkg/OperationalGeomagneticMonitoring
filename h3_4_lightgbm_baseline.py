"""H3.4 LightGBM Baseline — M55_y7d Target
==========================================
Full LightGBM with GroupKFold (by station) to evaluate production viability.
Gate: OOF ROC-AUC > 0.60 -> candidate for production.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
import lightgbm as lgb

# === Load ===
df = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv')
META_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']
LABEL_COLS = [c for c in df.columns if c.startswith('y_')]
FEATURE_COLS = [c for c in df.columns if c not in META_COLS + LABEL_COLS]

TARGET = 'y_M55_y7d'
print(f'Data: {df.shape}')
print(f'Features: {len(FEATURE_COLS)}')
print(f'Target: {TARGET}')
print(f'Positive rate: {df[TARGET].mean():.4f}')
print(f'Positive windows: {int(df[TARGET].sum())} / {len(df)}')
print()

# Station breakdown
print('Station distribution:')
print(df.groupby('station')[TARGET].agg(['count', 'sum', 'mean']).to_string())
print()

X = df[FEATURE_COLS].values
y = df[TARGET].values
groups = df['station'].values

# === GroupKFold CV ===
n_groups = len(np.unique(groups))
N_SPLITS = min(5, n_groups)
gkf = GroupKFold(n_splits=N_SPLITS)

oof_preds = np.zeros_like(y, dtype=float)
oof_labels = np.zeros_like(y, dtype=float)
fold_importances = np.zeros(len(FEATURE_COLS))
fold_aucs = []

print('='*60)
print(f'H3.4 LightGBM Baseline — {TARGET}')
print('='*60)

for fold, (train_idx, valid_idx) in enumerate(gkf.split(X, y, groups)):
    print(f'\n--- Fold {fold+1}/{N_SPLITS} ---')
    print(f'  Train: {len(train_idx)} windows, Valid: {len(valid_idx)} windows')
    print(f'  Train pos rate: {y[train_idx].mean():.4f}, Valid pos rate: {y[valid_idx].mean():.4f}')
    
    X_train, X_valid = X[train_idx], X[valid_idx]
    y_train, y_valid = y[train_idx], y[valid_idx]
    
    lgb_train = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLS)
    lgb_valid = lgb.Dataset(X_valid, label=y_valid, reference=lgb_train, feature_name=FEATURE_COLS)
    
    params = {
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
    }
    
    model = lgb.train(
        params,
        lgb_train,
        num_boost_round=1000,
        valid_sets=[lgb_valid],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
    )
    
    preds = model.predict(X_valid, num_iteration=model.best_iteration)
    oof_preds[valid_idx] = preds
    oof_labels[valid_idx] = y_valid
    
    fold_auc = roc_auc_score(y_valid, preds)
    fold_aucs.append(fold_auc)
    print(f'  Fold AUC: {fold_auc:.5f}  (best_iter: {model.best_iteration})')
    
    fold_importances += model.feature_importance(importance_type='gain')

# === Overall OOF metrics ===
oof_roc = roc_auc_score(y, oof_preds)
oof_pr = average_precision_score(y, oof_preds)
mean_fold = np.mean(fold_aucs)
std_fold = np.std(fold_aucs)

print()
print('='*60)
print('H3.4 RESULTS')
print('='*60)
print(f'  OOF ROC-AUC:   {oof_roc:.5f}')
print(f'  OOF PR-AUC:    {oof_pr:.5f}')
print(f'  Mean fold AUC: {mean_fold:.5f} ± {std_fold:.5f}')
print(f'  Base rate:     {y.mean():.4f}')
print()

# Gate decision
GATE_ROC = 0.60
if oof_roc >= GATE_ROC:
    print(f'  >>> GATE PASSED: {oof_roc:.5f} >= {GATE_ROC} — M55_y7d is CANDIDATE for production')
else:
    print(f'  >>> GATE FAILED: {oof_roc:.5f} < {GATE_ROC} — M55_y7d does NOT meet threshold')
print()

# === Feature importance ranking ===
fold_importances /= N_SPLITS
fi_df = pd.DataFrame({
    'feature': FEATURE_COLS,
    'importance': fold_importances
}).sort_values('importance', ascending=False)

print('Top 15 features by importance:')
for i, row in fi_df.head(15).iterrows():
    print(f'  {row["feature"]:>25s}  {row["importance"]:12.1f}')

print()
print(f'Features with zero importance: {(fi_df["importance"] == 0).sum()} / {len(fi_df)}')

# === Threshold analysis ===
print()
print('Threshold analysis:')
for thr in [0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
    preds_binary = (oof_preds >= thr).astype(int)
    tp = ((preds_binary == 1) & (y == 1)).sum()
    fp = ((preds_binary == 1) & (y == 0)).sum()
    fn = ((preds_binary == 1) & (y == 0)).sum()
    tn = ((preds_binary == 0) & (y == 0)).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    n_alarm = preds_binary.sum()
    print(f'  thr={thr:.2f}: prec={prec:.3f} rec={rec:.3f} alarms={n_alarm} ({n_alarm/len(y)*100:.1f}%)')

# === Save OOF ===
oof_df = df[META_COLS + [TARGET]].copy()
oof_df['oof_pred'] = oof_preds
oof_df.to_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\h3_4_oof_predictions.csv', index=False)
print(f'\nSaved OOF predictions -> h3_4_oof_predictions.csv')
