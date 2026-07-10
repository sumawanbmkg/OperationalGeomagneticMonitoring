"""H3.2C SHAP Analysis on LightGBM model (single fold for speed)"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
from sklearn.model_selection import GroupKFold
import warnings
warnings.filterwarnings('ignore')

# === Configuration ===
TARGET_COL = 'y_M45_y1d'
N_SPLITS = 5
RANDOM_STATE = 42

# === Load data ===
df = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv')
non_feature_cols = ['station', 'date', 't_start', 't_end', 'window_start', 'window_end', 'date_str']
label_cols = [c for c in df.columns if c.startswith('y_')]
feature_cols = [c for c in df.columns if c not in non_feature_cols + label_cols]

X = df[feature_cols]
y = df[TARGET_COL]
groups = df['station'].astype(str) + '_' + df['date'].astype(str)

print(f'Data: {X.shape}, Features: {len(feature_cols)}, Positive rate: {y.mean():.4f}')

# Train a single model on 80% data (to avoid overfitting, we'll still do GroupKFold but take first fold)
gkf = GroupKFold(n_splits=N_SPLITS)
train_idx, val_idx = next(gkf.split(X, y, groups=groups))
X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

print(f'Training set: {X_train.shape}, Validation set: {X_val.shape}')

# LightGBM Dataset
train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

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

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,
    valid_sets=[val_data],
    callbacks=[lgb.early_stopping(stopping_rounds=30), lgb.log_evaluation(0)]
)

# SHAP explanation (use a subset for speed)
print('\nComputing SHAP values...')
explainer = shap.TreeExplainer(model)
# Use a sample of validation data (max 1000 rows) for SHAP
X_shap = X_val.sample(n=min(1000, len(X_val)), random_state=RANDOM_STATE)
shap_values = explainer.shap_values(X_shap)

# Feature importance based on SHAP values (mean absolute SHAP value)
shap_importance = pd.DataFrame({
    'feature': feature_cols,
    'mean_abs_shap': np.abs(shap_values).mean(axis=0)
}).sort_values('mean_abs_shap', ascending=False)

print('\nTop 20 features by mean |SHAP|:')
print(shap_importance.head(20).to_string(index=False))

# Also compute lightgbm built-in gain importance for comparison
gain_importance = pd.DataFrame({
    'feature': feature_cols,
    'gain': model.feature_importance(importance_type='gain')
}).sort_values('gain', ascending=False)
print('\nTop 20 features by LightGBM Gain:')
print(gain_importance.head(20).to_string(index=False))

# Plot summary if we want (but we are in terminal, so just print)
# shap.summary_plot(shap_values, X_shap, feature_names=feature_cols, show=False)
# plt.savefig('shap_summary.png', bbox_inches='tight')
# print('SHAP summary plot saved as shap_summary.png')

# Compute expected value and shap values distribution
print(f'\nExpected value (base rate): {explainer.expected_value:.4f}')
print(f'Mean prediction: {model.predict(X_val, num_iteration=model.best_iteration).mean():.4f}')
print(f'Actual positive rate: {y_val.mean():.4f}')

# Save results
shap_importance.to_csv('shap_importance_h3_2c.csv', index=False)
gain_importance.to_csv('lgbm_gain_importance_h3_2c.csv', index=False)
print('\nSaved SHAP and Gain importance to CSV.')
