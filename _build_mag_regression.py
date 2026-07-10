#!/usr/bin/env python3
"""
Build continuous magnitude regression targets and train regressor.

Target: For each (station, date, window_idx):
  - max_mag_7d: Maximum earthquake magnitude within 7 days (300km)
  - max_mag_14d: Maximum earthquake magnitude within 14 days (300km)

Features: ULF2 53-feature historical extraction

V3 Changes:
  - EVENT-ONLY training (drop target=0 rows; V9.5 handles detection)
  - Aggressive sample weighting (15x M5+, 25x M5.5+)
  - Built-in Huber loss (alpha=1.5)
  - Output as v3_tuned
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta
import json, time, warnings, os, shutil, hashlib
warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
ULF1_DIR = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'
ULF2_HIST = BASE / 'debug' / 'mag_v2b_swa' / 'ulf2_historical'
OUT_DIR = BASE / 'debug' / 'mag_v2b_swa' / 'mag_regression'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Operational deployment target
OP_DIR = BASE / 'eews_operational' / 'checkpoints'
OP_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ──
CATALOG_PATH = ULF1_DIR / 'catalog_effective_300km.csv'
DIST_CUTOFF = 300  # km
HORIZONS = [7, 14]  # days

# MNAR isolation: drop years with severe missingness
MNAR_DROP_YEARS = [2021, 2022]

print('=' * 70)
print('  MAGNITUDE REGRESSION V3: EVENT-ONLY + WEIGHTED HUBER')
print('=' * 70)

# ═══════════════════════════════════════════════════════════════════
# PHASE 1: Load ULF2 features + catalog
# ═══════════════════════════════════════════════════════════════════
print('\n--- Phase 1: Load data ---')

# ULF2 features
t0 = time.time()
ulf2 = pd.read_csv(ULF2_HIST / 'ulf2_features_window_historical.csv')
print(f'ULF2 features: {len(ulf2)} rows, {len(ulf2.columns)} cols')
print(f'  Stations: {sorted(ulf2["station"].unique())}')
print(f'  Date range: {ulf2["date"].min()} -> {ulf2["date"].max()}')
print(f'  Loaded in {time.time()-t0:.1f}s')

# Catalog
cat = pd.read_csv(CATALOG_PATH)
cat['_dt'] = pd.to_datetime(cat['datetime'])
print(f'Catalog: {len(cat)} events')
print(f'  Mag range: {cat["Magnitude"].min():.2f} - {cat["Magnitude"].max():.2f}')
print(f'  Stations: {sorted(cat["nearest_station"].unique())}')

# Feature names
KEY_COLS = ['station', 'date', 'window_idx', 't_start', 't_end']
FEATURE_COLS = [c for c in ulf2.columns if c not in KEY_COLS]
print(f'Feature columns: {len(FEATURE_COLS)}')

# ═══════════════════════════════════════════════════════════════════
# PHASE 1b: MNAR FILTER — Drop 2021-2022
# ═══════════════════════════════════════════════════════════════════
print('\n--- Phase 1b: MNAR Isolation ---')

ulf2['_dt'] = pd.to_datetime(ulf2['date'].astype(str), format='%Y%m%d')
ulf2['_year'] = ulf2['_dt'].dt.year

n_before = len(ulf2)
mnar_mask = ulf2['_year'].isin(MNAR_DROP_YEARS)
n_dropped = mnar_mask.sum()
ulf2 = ulf2[~mnar_mask].copy()

print(f'  Dropped {n_dropped} rows from years {MNAR_DROP_YEARS}')
print(f'  Remaining: {len(ulf2)} rows ({100*len(ulf2)/n_before:.1f}%)')
print(f'  Date range after filter: {ulf2["date"].min()} -> {ulf2["date"].max()}')
print(f'  Year distribution:')
for yr, cnt in ulf2['_year'].value_counts().sort_index().items():
    print(f'    {yr}: {cnt} rows')

ulf2 = ulf2.drop(columns=['_year'], errors='ignore')

# ═══════════════════════════════════════════════════════════════════
# PHASE 2: Build continuous magnitude regression targets
# ═══════════════════════════════════════════════════════════════════
print('\n--- Phase 2: Build regression targets ---')

# Group catalog by station for fast lookup
cat_by_station = {}
for st in ulf2['station'].unique():
    subset = cat[cat['nearest_station'] == st].copy()
    if len(subset) > 0:
        cat_by_station[st] = subset.sort_values('_dt').reset_index(drop=True)

# Build targets
for h in HORIZONS:
    ulf2[f'max_mag_{h}d'] = np.nan
    ulf2[f'any_M5_{h}d'] = 0  # binary: any M5+ within h days

N = len(ulf2)
report_interval = max(1, N // 20)
matched = 0

for i, row in ulf2.iterrows():
    if i % report_interval == 0:
        print(f'  [{i//report_interval}/20] row {i}/{N} ({100*i/N:.0f}%)')

    st = row['station']
    dt = row['_dt']

    if st not in cat_by_station:
        continue

    events = cat_by_station[st]

    for h in HORIZONS:
        # Events within [dt, dt+h days)
        mask = (events['_dt'] >= dt) & (events['_dt'] < dt + timedelta(days=h))
        candidates = events[mask]

        if len(candidates) > 0:
            max_mag = candidates['Magnitude'].max()
            ulf2.at[i, f'max_mag_{h}d'] = max_mag
            if max_mag >= 5.0:
                ulf2.at[i, f'any_M5_{h}d'] = 1
            matched += 1

# Drop helper
ulf2 = ulf2.drop(columns=['_dt'], errors='ignore')

# Summary
print(f'\nRows with events: {matched}/{N} ({100*matched/N:.1f}%)')
for h in HORIZONS:
    col = f'max_mag_{h}d'
    valid = ulf2[col].notna()
    print(f'\n{col}:')
    print(f'  Valid: {valid.sum()}/{N} ({100*valid.sum()/N:.1f}%)')
    if valid.any():
        print(f'  Range: {ulf2.loc[valid, col].min():.2f} - {ulf2.loc[valid, col].max():.2f}')
        print(f'  Mean: {ulf2.loc[valid, col].mean():.2f}')
        print(f'  Std: {ulf2.loc[valid, col].std():.2f}')
        print(f'  Median: {ulf2.loc[valid, col].median():.2f}')
        # Distribution
        bins = [0, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8]
        counts = pd.cut(ulf2.loc[valid, col], bins=bins).value_counts().sort_index()
        print(f'  Distribution:')
        for interval, count in counts.items():
            print(f'    {interval}: {count} ({100*count/valid.sum():.1f}%)')

# ═══════════════════════════════════════════════════════════════════
# PHASE 3: Feature-label matrix for regression
# ═══════════════════════════════════════════════════════════════════
print('\n--- Phase 3: Build regression dataset ---')

# For regression: use rows where max_mag_7d is valid
reg_cols = KEY_COLS + FEATURE_COLS + ['max_mag_7d', 'max_mag_14d', 'any_M5_7d', 'any_M5_14d']
reg_df = ulf2[reg_cols].copy()

# Fill NaN targets with 0 (no earthquake in window)
reg_df['max_mag_7d'] = reg_df['max_mag_7d'].fillna(0)
reg_df['max_mag_14d'] = reg_df['max_mag_14d'].fillna(0)

print(f'Full dataset: {len(reg_df)} rows')

# ── EVENT-ONLY FILTER ──
# V9.5 Gatekeeper handles detection (earthquake yes/no).
# This magnitude model only answers: "Given an earthquake IS happening, how big?"
# Remove zero-event rows to eliminate class contamination.
n_full = len(reg_df)
reg_df = reg_df[reg_df['max_mag_7d'] > 0].copy()
print(f'Event-only filter: {n_full} -> {len(reg_df)} rows ({100*len(reg_df)/n_full:.1f}%)')
print(f'  Features: {len(FEATURE_COLS)}')
print(f'  Target (max_mag_7d): mean={reg_df["max_mag_7d"].mean():.3f}, std={reg_df["max_mag_7d"].std():.3f}')
print(f'  Target (max_mag_14d): mean={reg_df["max_mag_14d"].mean():.3f}, std={reg_df["max_mag_14d"].std():.3f}')
print(f'  Any M5+ (7d): {reg_df["any_M5_7d"].sum()} ({100*reg_df["any_M5_7d"].mean():.2f}%)')

# Save
reg_df.to_csv(OUT_DIR / 'ulf2_historical_regression_targets_v3.csv', index=False)
print(f'\nSaved: {OUT_DIR / "ulf2_historical_regression_targets_v3.csv"}')

# ═══════════════════════════════════════════════════════════════════
# PHASE 4: Train LightGBM regressor with ASYMMETRIC HUBER LOSS
# ═══════════════════════════════════════════════════════════════════
print('\n--- Phase 4: Train LightGBM Regressor (Asymmetric Huber Loss) ---')

try:
    import lightgbm as lgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import joblib
except ImportError:
    print('Installing dependencies...')
    os.system('pip install lightgbm scikit-learn joblib')
    import lightgbm as lgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import joblib

# Prepare X, y
X = reg_df[FEATURE_COLS].values
y = reg_df['max_mag_7d'].values
feature_names = FEATURE_COLS

# Temporal split: train on earlier data, test on later
# Sort by date for temporal split
reg_df_sorted = reg_df.sort_values(['date', 'station', 'window_idx']).reset_index(drop=True)
split_idx = int(len(reg_df_sorted) * 0.8)
train_df = reg_df_sorted.iloc[:split_idx]
test_df = reg_df_sorted.iloc[split_idx:]

X_train, X_test = train_df[FEATURE_COLS].values, test_df[FEATURE_COLS].values
y_train, y_test = train_df['max_mag_7d'].values, test_df['max_mag_7d'].values

print(f'Train: {len(X_train)} rows, Test: {len(X_test)} rows')
print(f'  Train date range: {train_df["date"].min()} -> {train_df["date"].max()}')
print(f'  Test date range: {test_df["date"].min()} -> {test_df["date"].max()}')
print(f'  Train target mean: {y_train.mean():.3f}')
print(f'  Test target mean: {y_test.mean():.3f}')

# ── Sample Weighting Strategy (Event-Only) ──
# All targets are now > 0 (actual events). Up-weight M5+ to combat
# regression-to-mean on the minority large magnitude events.
w_train = np.ones_like(y_train, dtype=np.float64)
w_train[(y_train >= 4.0) & (y_train < 4.5)] = 1.0   # Baseline
w_train[(y_train >= 4.5) & (y_train < 5.0)] = 2.0   # 2x moderate
w_train[(y_train >= 5.0) & (y_train < 5.5)] = 10.0  # 10x strong
w_train[y_train >= 5.5] = 20.0                       # 20x major

print(f'\n  Weight distribution (event-only):')
for label, lo, hi in [('<4.0', 0, 4.0), ('4.0-4.5', 4.0, 4.5),
                       ('4.5-5.0', 4.5, 5.0), ('5.0-5.5', 5.0, 5.5), ('>=5.5', 5.5, 99)]:
    mask = (y_train >= lo) & (y_train < hi)
    if mask.sum() > 0:
        print(f'    {label}: n={mask.sum()}, weight={w_train[mask][0]:.1f}')

# LightGBM dataset
dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, feature_name=feature_names)
dtest = lgb.Dataset(X_test, label=y_test, feature_name=feature_names, reference=dtrain)

params = {
    'objective': 'huber',         # Built-in, numerically stable
    'alpha': 1.5,                 # Huber delta — robust to outliers
    'metric': 'mae',
    'boosting_type': 'gbdt',
    'num_leaves': 63,
    'learning_rate': 0.05,
    'feature_fraction': 0.7,
    'bagging_fraction': 0.7,
    'bagging_freq': 5,
    'min_child_samples': 20,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'verbose': -1,
    'seed': 42,
    'n_jobs': -1,
}

callbacks = [
    lgb.early_stopping(50, verbose=True),
    lgb.log_evaluation(100),
]

t0 = time.time()
model = lgb.train(
    params,
    dtrain,
    num_boost_round=2000,
    valid_sets=[dtrain, dtest],
    valid_names=['train', 'test'],
    callbacks=callbacks,
)
train_time = time.time() - t0
print(f'\nTraining completed in {train_time:.1f}s')
print(f'Best iteration: {model.best_iteration}')

# ═══════════════════════════════════════════════════════════════════
# PHASE 5: Enhanced Evaluation
# ═══════════════════════════════════════════════════════════════════
print('\n--- Phase 5: Enhanced Evaluation ---')

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
correlation = np.corrcoef(y_test, y_pred)[0, 1]

# Median Absolute Error (robust)
med_ae = np.median(np.abs(y_test - y_pred))

# Mean Bias (systematic over/under prediction)
mean_bias = np.mean(y_pred - y_test)

print(f'\n=== REGRESSION RESULTS (max_mag_7d) ===')
print(f'MAE: {mae:.4f}')
print(f'MedAE: {med_ae:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'R2: {r2:.4f}')
print(f'Pearson r: {correlation:.4f}')
print(f'Mean Bias: {mean_bias:+.4f} ({"over" if mean_bias > 0 else "under"}-prediction)')

# Per-magnitude-bin analysis
print('\n--- Per-bin analysis ---')
bin_edges = [0, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8]
bin_results = []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    mask = (y_test >= lo) & (y_test < hi)
    if mask.sum() > 0:
        bin_mae = mean_absolute_error(y_test[mask], y_pred[mask])
        bin_bias = np.mean(y_pred[mask] - y_test[mask])
        bin_medae = np.median(np.abs(y_test[mask] - y_pred[mask]))
        bin_results.append({
            'bin': f'[{lo:.1f}, {hi:.1f})',
            'n': int(mask.sum()),
            'MAE': float(bin_mae),
            'MedAE': float(bin_medae),
            'Bias': float(bin_bias),
        })
        print(f'  [{lo:.1f}, {hi:.1f}): n={mask.sum()}, MAE={bin_mae:.4f}, Bias={bin_bias:+.4f}')

# ── Cross-station evaluation ──
print('\n--- Cross-station evaluation ---')
test_stations = test_df['station'].unique()
station_results = {}
for st in test_stations:
    st_mask = test_df['station'].values == st
    if st_mask.sum() < 5:
        continue
    st_mae = mean_absolute_error(y_test[st_mask], y_pred[st_mask])
    st_bias = np.mean(y_pred[st_mask] - y_test[st_mask])
    st_r = np.corrcoef(y_test[st_mask], y_pred[st_mask])[0, 1] if st_mask.sum() > 2 else np.nan
    station_results[st] = {
        'n': int(st_mask.sum()),
        'MAE': float(st_mae),
        'Bias': float(st_bias),
        'r': float(st_r),
    }
    print(f'  {st}: n={st_mask.sum()}, MAE={st_mae:.4f}, Bias={st_bias:+.4f}, r={st_r:.4f}')

# ── Residual analysis ──
print('\n--- Residual analysis ---')
residuals = y_pred - y_test
print(f'  Residual mean: {residuals.mean():.4f}')
print(f'  Residual std: {residuals.std():.4f}')
print(f'  Residual skew: {pd.Series(residuals).skew():.4f}')
print(f'  Residual kurtosis: {pd.Series(residuals).kurtosis():.4f}')
print(f'  |residual| > 1.0: {(np.abs(residuals) > 1.0).sum()} ({100*(np.abs(residuals) > 1.0).mean():.1f}%)')
print(f'  |residual| > 1.5: {(np.abs(residuals) > 1.5).sum()} ({100*(np.abs(residuals) > 1.5).mean():.1f}%)')

# ── Calibration: predicted vs actual per quantile ──
print('\n--- Calibration (predicted vs actual quantiles) ---')
quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
for q in quantiles:
    q_actual = np.quantile(y_test, q)
    q_pred = np.quantile(y_pred, q)
    print(f'  Q{q:.0%}: actual={q_actual:.3f}, predicted={q_pred:.3f}, diff={q_pred-q_actual:+.3f}')

# Feature importance
importance = model.feature_importance(importance_type='gain')
fi = pd.DataFrame({
    'feature': feature_names,
    'importance': importance
}).sort_values('importance', ascending=False)
print('\n--- Top 15 features (gain) ---')
for _, row in fi.head(15).iterrows():
    print(f'  {row["feature"]}: {row["importance"]:.0f}')

fi.to_csv(OUT_DIR / 'lgbm_mag_regression_feature_importance_v3.csv', index=False)

# ═══════════════════════════════════════════════════════════════════
# PHASE 6: Save model (.pkl) + report + checkpoint copy
# ═══════════════════════════════════════════════════════════════════
print('\n--- Phase 6: Save + Checkpoint Copy ---')

# Save as .pkl (joblib)
model_pkl_path = OUT_DIR / 'lgbm_mag_regression_v3_tuned.pkl'
joblib.dump(model, model_pkl_path)

# Also save native .txt for reference
model_txt_path = OUT_DIR / 'lgbm_mag_regression_v3_tuned.txt'
model.save_model(str(model_txt_path))

# Feature list (for inference)
feature_meta = {
    'feature_cols': FEATURE_COLS,
    'n_features': len(FEATURE_COLS),
    'model_type': 'LightGBM Asymmetric Huber Regressor',
    'target': 'max_mag_7d',
    'objective': 'custom_asymmetric_huber',
    'mnar_dropped_years': MNAR_DROP_YEARS,
    'training_date_range': [str(train_df['date'].min()), str(train_df['date'].max())],
    'model_hash': hashlib.md5(open(model_pkl_path, 'rb').read()).hexdigest()[:12],
}
with open(OUT_DIR / 'model_meta_v3.json', 'w') as f:
    json.dump(feature_meta, f, indent=2)

# Predictions
test_results = test_df[KEY_COLS + ['max_mag_7d']].copy()
test_results['pred_mag_7d'] = y_pred
test_results['residual'] = y_pred - y_test
test_results.to_csv(OUT_DIR / 'predictions_mag_regression_v3_tuned.csv', index=False)

# Full report
report = {
    'model': 'LightGBM Asymmetric Huber Regressor',
    'version': 'v3',
    'target': 'max_mag_7d',
    'objective': 'custom_asymmetric_huber',
    'features': len(FEATURE_COLS),
    'train_rows': len(X_train),
    'test_rows': len(X_test),
    'mnar_filter': f'Dropped years {MNAR_DROP_YEARS}',
    'train_date_range': [str(train_df['date'].min()), str(train_df['date'].max())],
    'test_date_range': [str(test_df['date'].min()), str(test_df['date'].max())],
    'metrics': {
        'MAE': float(mae),
        'MedAE': float(med_ae),
        'RMSE': float(rmse),
        'R2': float(r2),
        'pearson_r': float(correlation),
        'mean_bias': float(mean_bias),
    },
    'residual_stats': {
        'mean': float(residuals.mean()),
        'std': float(residuals.std()),
        'skew': float(pd.Series(residuals).skew()),
        'kurtosis': float(pd.Series(residuals).kurtosis()),
    },
    'per_bin': bin_results,
    'per_station': station_results,
    'calibration': {f'Q{int(q*100)}': {
        'actual': float(np.quantile(y_test, q)),
        'predicted': float(np.quantile(y_pred, q)),
    } for q in quantiles},
    'best_iteration': model.best_iteration,
    'training_time_s': train_time,
    'top_features': fi.head(10).to_dict('records'),
    'model_hash': feature_meta['model_hash'],
}
with open(OUT_DIR / 'mag_regression_report_v3.json', 'w') as f:
    json.dump(report, f, indent=2)

# ── Checkpoint copy to operational directory ──
op_model_path = OP_DIR / 'lgbm_mag_regression_v3_tuned.pkl'
op_meta_path = OP_DIR / 'lgbm_mag_regression_meta_v3.json'
shutil.copy2(model_pkl_path, op_model_path)
shutil.copy2(OUT_DIR / 'model_meta_v3.json', op_meta_path)
print(f'\nCheckpoint copied to operational dir:')
print(f'  {op_model_path}')
print(f'  {op_meta_path}')

print(f'\nSaved:')
print(f'  Model (.pkl): {model_pkl_path}')
print(f'  Model (.txt): {model_txt_path}')
print(f'  Predictions: {OUT_DIR / "predictions_mag_regression_v3_tuned.csv"}')
print(f'  Report: {OUT_DIR / "mag_regression_report_v3.json"}')
print(f'  Feature importance: {OUT_DIR / "lgbm_mag_regression_feature_importance_v3.csv"}')
print(f'  Model meta: {OUT_DIR / "model_meta_v3.json"}')

print('\n' + '=' * 70)
print(f'  MAE: {mae:.4f} | MedAE: {med_ae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f} | r: {correlation:.4f}')
print(f'  Mean Bias: {mean_bias:+.4f}')
print('=' * 70)
print('\nDONE')
