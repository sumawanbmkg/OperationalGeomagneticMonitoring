"""H3.1 Baseline Model: LightGBM with GroupKFold(station, date) for M45_y1d"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# === Configuration ===
TARGET_COL = 'y_M45_y1d'  # change as needed
N_SPLITS = 5
RANDOM_STATE = 42

# === Load data ===
df = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv')
print(f'Loaded data: {df.shape}')

# === Separate features and target ===
# Exclude non-feature columns
non_feature_cols = ['station', 'date', 't_start', 't_end', 'window_start', 'window_end', 'date_str']
label_cols = [c for c in df.columns if c.startswith('y_')]
feature_cols = [c for c in df.columns if c not in non_feature_cols + label_cols]

X = df[feature_cols]
y = df[TARGET_COL]

# === Create groups for GroupKFold: station_date ===
groups = df['station'].astype(str) + '_' + df['date'].astype(str)
print(f'Number of unique groups: {groups.nunique()}')

# === GroupKFold ===
gkf = GroupKFold(n_splits=N_SPLITS)

# Metrics storage
metrics = {
    'roc_auc': [],
    'pr_auc': [],
    'recall': [],
    'precision': [],
    'f1': []
}

print(f'\nStarting {N_SPLITS}-fold GroupKFold (groups = station_date)...')
for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
    print(f'\nFold {fold+1}/{N_SPLITS}')
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # LightGBM Dataset
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # Parameters for binary classification
    params = {
        'objective': 'binary',
        'metric': ['binary_logloss', 'auc'],
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'seed': RANDOM_STATE
    }
    
    # Train
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
    )
    
    # Predict
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Compute metrics
    roc_auc = roc_auc_score(y_val, y_pred_proba)
    pr_auc = average_precision_score(y_val, y_pred_proba)
    recall = recall_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    
    # Store
    metrics['roc_auc'].append(roc_auc)
    metrics['pr_auc'].append(pr_auc)
    metrics['recall'].append(recall)
    metrics['precision'].append(precision)
    metrics['f1'].append(f1)
    
    print(f'  ROC-AUC: {roc_auc:.4f}')
    print(f'  PR-AUC:  {pr_auc:.4f}')
    print(f'  Recall:  {recall:.4f}')
    print(f'  Precision: {precision:.4f}')
    print(f'  F1:      {f1:.4f}')

# === Summary ===
print('\n' + '='*50)
print('H3.1 BASELINE RESULTS (LightGBM + GroupKFold)')
print('='*50)
print(f'Target: {TARGET_COL}')
print(f'Features: {len(feature_cols)}')
print(f'Samples: {len(X)}')
print(f'Positive rate: {y.mean():.4f}')
print('-'*50)
for metric_name, vals in metrics.items():
    mean_val = np.mean(vals)
    std_val = np.std(vals)
    print(f'{metric_name.upper():<8}: {mean_val:.4f} ± {std_val:.4f}')
print('='*50)
