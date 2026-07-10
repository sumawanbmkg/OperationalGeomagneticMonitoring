"""H3.2A Dataset Sanity Audit + H3.2B Single-Feature ROC Ranking"""
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, ks_2samp

# === Load ===
df = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv')
TARGET = 'y_M45_y1d'
LABEL_COLS = [c for c in df.columns if c.startswith('y_')]
META_COLS = ['station', 'date', 't_start', 't_end']
FEATURE_COLS = [c for c in df.columns if c not in META_COLS + LABEL_COLS]
df['year'] = df['date'].astype(str).str[:4].astype(int)

print(f'Data: {df.shape}, Features: {len(FEATURE_COLS)}, Target: {TARGET}')
print(f'Positive rate: {df[TARGET].mean():.4f}')
print()

# ============================================================
# H3.2A-1: Positive rate per station
# ============================================================
print('='*60)
print('H3.2A-1: Positive Rate per Station')
print('='*60)
stn_stats = df.groupby('station').agg(
    n_windows=(TARGET, 'count'),
    n_positive=(TARGET, 'sum')
).assign(rate=lambda x: x['n_positive'] / x['n_windows'])
print(stn_stats.to_string())
print()

# ============================================================
# H3.2A-2: Positive rate per year
# ============================================================
print('='*60)
print('H3.2A-2: Positive Rate per Year')
print('='*60)
year_stats = df.groupby('year').agg(
    n_windows=(TARGET, 'count'),
    n_positive=(TARGET, 'sum')
).assign(rate=lambda x: x['n_positive'] / x['n_windows'])
print(year_stats.to_string())
print()

# ============================================================
# H3.2A-3: Positive rate per station x year
# ============================================================
print('='*60)
print('H3.2A-3: Positive Rate per Station x Year')
print('='*60)
pivot = df.pivot_table(index='station', columns='year', values=TARGET, aggfunc=['count', 'sum', 'mean'])
print(pivot.to_string())
print()

# ============================================================
# H3.2A-4: Feature drift (pos vs neg)
# ============================================================
print('='*60)
print('H3.2A-4: Feature Drift (Positive vs Negative Windows)')
print('='*60)

# Key features to check
KEY_FEATURES = [f for f in FEATURE_COLS if any(k in f.lower() for k in [
    'hurst', 'dfa', 'sampen', 'lz', 'higuchi', 'dop', 'ellipticity', 'slope'
])]

pos_mask = df[TARGET] == 1
neg_mask = df[TARGET] == 0
n_pos = pos_mask.sum()
n_neg = neg_mask.sum()
print(f'Positive windows: {n_pos}, Negative windows: {n_neg}')
print()

print(f'{"Feature":<30} {"Cohen_d":>10} {"MW_U_pval":>12} {"KS_pval":>12} {"Effect":>10}')
print('-'*76)
drift_results = []
for f in KEY_FEATURES:
    pos_vals = df.loc[pos_mask, f].dropna()
    neg_vals = df.loc[neg_mask, f].dropna()
    
    # Cohen's d
    pooled_std = np.sqrt(((len(pos_vals)-1)*pos_vals.std()**2 + (len(neg_vals)-1)*neg_vals.std()**2) / (len(pos_vals)+len(neg_vals)-2))
    cohens_d = (pos_vals.mean() - neg_vals.mean()) / pooled_std if pooled_std > 0 else 0
    
    # Mann-Whitney U
    _, mw_p = mannwhitneyu(pos_vals, neg_vals, alternative='two-sided')
    
    # KS test
    _, ks_p = ks_2samp(pos_vals, neg_vals)
    
    # Effect size label
    abs_d = abs(cohens_d)
    if abs_d < 0.1:
        effect = 'negligible'
    elif abs_d < 0.2:
        effect = 'small'
    elif abs_d < 0.5:
        effect = 'medium'
    else:
        effect = 'LARGE'
    
    drift_results.append({'feature': f, 'cohens_d': cohens_d, 'mw_pval': mw_p, 'ks_pval': ks_p, 'effect': effect})
    print(f'{f:<30} {cohens_d:>10.4f} {mw_p:>12.2e} {ks_p:>12.2e} {effect:>10}')

# Also check ALL features
print()
print('--- ALL FEATURES ranked by |Cohen_d| ---')
all_drift = []
for f in FEATURE_COLS:
    pos_vals = df.loc[pos_mask, f].dropna()
    neg_vals = df.loc[neg_mask, f].dropna()
    pooled_std = np.sqrt(((len(pos_vals)-1)*pos_vals.std()**2 + (len(neg_vals)-1)*neg_vals.std()**2) / (len(pos_vals)+len(neg_vals)-2))
    cohens_d = (pos_vals.mean() - neg_vals.mean()) / pooled_std if pooled_std > 0 else 0
    _, mw_p = mannwhitneyu(pos_vals, neg_vals, alternative='two-sided')
    all_drift.append({'feature': f, 'cohens_d': cohens_d, 'abs_d': abs(cohens_d), 'mw_pval': mw_p})

drift_df = pd.DataFrame(all_drift).sort_values('abs_d', ascending=False)
print(drift_df[['feature', 'cohens_d', 'mw_pval']].head(15).to_string(index=False))
print()
print(f'Features with |d| > 0.1: {(drift_df["abs_d"] > 0.1).sum()} / {len(drift_df)}')
print(f'Features with |d| > 0.05: {(drift_df["abs_d"] > 0.05).sum()} / {len(drift_df)}')
print()

# ============================================================
# H3.2B: Single-Feature ROC Ranking
# ============================================================
print('='*60)
print('H3.2B: Single-Feature ROC-AUC Ranking')
print('='*60)

from sklearn.metrics import roc_auc_score

y = df[TARGET].values
results = []
for f in FEATURE_COLS:
    vals = df[f].values
    mask = ~np.isnan(vals)
    if mask.sum() < 100:
        continue
    try:
        auc_pos = roc_auc_score(y[mask], vals[mask])
        auc_neg = roc_auc_score(y[mask], -vals[mask])
        best_auc = max(auc_pos, auc_neg)
        direction = 'pos' if auc_pos >= auc_neg else 'neg'
    except:
        best_auc = 0.5
        direction = 'error'
    results.append({'feature': f, 'best_auc': best_auc, 'direction': direction})

roc_df = pd.DataFrame(results).sort_values('best_auc', ascending=False)
print()
print(roc_df.to_string(index=False))
print()
print(f'Best single-feature AUC: {roc_df["best_auc"].max():.4f} ({roc_df.iloc[0]["feature"]})')
print(f'Features with AUC > 0.55: {(roc_df["best_auc"] > 0.55).sum()} / {len(roc_df)}')
print(f'Features with AUC > 0.52: {(roc_df["best_auc"] > 0.52).sum()} / {len(roc_df)}')
print(f'Features with AUC > 0.50: {(roc_df["best_auc"] > 0.50).sum()} / {len(roc_df)}')
print()

# ============================================================
# Final Diagnosis
# ============================================================
print('='*60)
print('DIAGNOSIS')
print('='*60)
max_auc = roc_df['best_auc'].max()
n_sig = (drift_df['abs_d'] > 0.1).sum()
if max_auc > 0.55:
    print(f'FINDING: At least one feature has meaningful AUC ({max_auc:.3f})')
    print(f'  -> Model tuning/selection may improve over baseline')
elif n_sig > 0:
    print(f'FINDING: {n_sig} features have small but detectable effect (|d| > 0.1)')
    print(f'  -> Very weak signal, may need feature engineering')
else:
    print(f'FINDING: No feature has AUC > 0.55 or |d| > 0.1')
    print(f'  -> Dataset has essentially NO separability for M45_y1d')
    print(f'  -> LightGBM 0.508 is NOT a model failure — data limitation')
print('='*60)
