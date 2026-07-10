#!/usr/bin/env python3
"""
PHASE-C: Signal Revalidation on Complete Dataset (2018-2025)
=============================================================
Tests whether the 4 most consistent ULF features contain
recoverable earthquake precursor signal.

Features:
  sp_ratio_Pc3
  sp_ratio_Pc5
  sp_entropy
  pol_h_power_ratio

Lags (days before event): 3, 6, 7, 10, 14, 21, 30

Targets: y_M50_y7d, y_M50_y14d, y_M55_y7d, y_M55_y14d

Metrics per (feature, lag, target):
  - Cohen d (effect size) + Bootstrap 95% CI
  - AUC ROC + Bootstrap 95% CI
  - KS statistic + p-value
  - MWU p-value
  - Permutation p-value (Cohen d)

Output: SIGNAL_REVALIDATION_REPORT.md
"""
import pandas as pd, numpy as np, os, sys, warnings
from scipy import stats

BASE = r'D:\multi\scalogramv3'
RECV_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1_recovered')
HIST_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1')

# ── Config ──
FEATURES = ['sp_ratio_Pc3', 'sp_ratio_Pc5', 'sp_entropy', 'pol_h_power_ratio']
LAGS = [3, 6, 7, 10, 14, 21, 30]
TARGETS = ['y_M50_y7d', 'y_M50_y14d', 'y_M55_y7d', 'y_M55_y14d']

# Stricter decision gate (per user's V3 spec)
GATE_COHEN_D = 0.50
GATE_AUC = 0.60
GATE_LOWER_CI_AUC = 0.55
GATE_LOWER_CI_D = 0.20
GATE_PERM_P = 0.01
GATE_STABILITY = 0.50
MIN_EVENTS = 30

N_BOOTSTRAP = 2000
N_PERM = 2000
RNG_SEED = 42

rng = np.random.default_rng(RNG_SEED)


def _bootstrap_cohen_d(pos, neg, n_bootstrap=N_BOOTSTRAP):
    """Bootstrap 95% CI for Cohen d (resample within each group)."""
    n_pos, n_neg = len(pos), len(neg)
    d_scores = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        b_pos = rng.choice(pos, size=n_pos, replace=True)
        b_neg = rng.choice(neg, size=n_neg, replace=True)
        pooled = np.sqrt((b_pos.std(ddof=1)**2 + b_neg.std(ddof=1)**2) / 2)
        d_scores[i] = (b_pos.mean() - b_neg.mean()) / pooled if pooled > 0 else 0.0
    lo, hi = np.percentile(d_scores, [2.5, 97.5])
    return lo, hi


def _bootstrap_auc(pos, neg, n_bootstrap=N_BOOTSTRAP):
    """Bootstrap 95% CI for AUC via Mann-Whitney U (memory-safe)."""
    n_pos, n_neg = len(pos), len(neg)
    auc_scores = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        b_pos = rng.choice(pos, size=n_pos, replace=True)
        b_neg = rng.choice(neg, size=n_neg, replace=True)
        # AUC = U / (n1*n2), U = sum of ranks of positive group
        combined = np.concatenate([b_pos, b_neg])
        ranks = stats.rankdata(combined)
        u_stat = ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2
        auc_scores[i] = u_stat / (n_pos * n_neg) if n_pos * n_neg > 0 else np.nan
    valid = auc_scores[~np.isnan(auc_scores)]
    if len(valid) < 100:
        return np.nan, np.nan
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return lo, hi


def _permutation_test(pos, neg, n_perm=N_PERM):
    """Permutation p-value for Cohen d (two-sided)."""
    combined = np.concatenate([pos, neg])
    n_pos = len(pos)
    pooled_std = np.sqrt((pos.std(ddof=1)**2 + neg.std(ddof=1)**2) / 2)
    d_obs = (pos.mean() - neg.mean()) / pooled_std if pooled_std > 0 else 0.0
    n_extreme = 0
    for i in range(n_perm):
        rng.shuffle(combined)
        p = combined[:n_pos]
        q = combined[n_pos:]
        pooled = np.sqrt((p.std(ddof=1)**2 + q.std(ddof=1)**2) / 2)
        d_perm = (p.mean() - q.mean()) / pooled if pooled > 0 else 0.0
        if abs(d_perm) >= abs(d_obs):
            n_extreme += 1
    return (n_extreme + 1) / (n_perm + 1)


print('=' * 70)
print('  PHASE-C: SIGNAL REVALIDATION (2018-2025)')
print('  Bootstrap CI + Permutation Tests')
print('=' * 70)

# ── 1. Load complete labeled dataset ──
# Try C3 output (ulf1_labeled_extended.csv) first, then legacy names
C3_PATH = os.path.join(HIST_DIR, 'ulf1_labeled_extended.csv')
if os.path.exists(C3_PATH):
    DATA_PATH = C3_PATH
    OUT_DIR = HIST_DIR
else:
    for dir in [RECV_DIR, HIST_DIR]:
        path = os.path.join(dir, 'ulf1_complete_labeled.csv')
        if os.path.exists(path):
            DATA_PATH = path
            OUT_DIR = dir
            break
    else:
        print('[FATAL] No complete labeled dataset found. Run C3 first!')
        sys.exit(1)

df = pd.read_csv(DATA_PATH, low_memory=False)
print(f'\nData: {len(df)} rows, {len(df.columns)} cols')
print(f'Period: {df["date"].min()} -> {df["date"].max()}')

df['_dt'] = pd.to_datetime(df['date'].astype(str), format='%Y%m%d')

# ── 2. Build lagged features ──
print('\nBuilding lagged features...')
df = df.sort_values(['station', '_dt']).reset_index(drop=True)

lagged_cols = []
for feat in FEATURES:
    for lag in LAGS:
        col = f'{feat}_lag{lag}d'
        lagged_cols.append(col)
        # Shift within each station
        df[col] = df.groupby('station')[feat].shift(lag)

print(f'  {len(lagged_cols)} lagged feature columns created')

# Drop rows with NaN lags (early dates in each station)
df_lagged = df.dropna(subset=lagged_cols, thresh=1).copy()
print(f'  After dropping early NaN lags: {len(df_lagged)} rows')

# ── 3. Run tests per (feature_lag, target) ──
print('\nRunning signal tests...')
results = []
n_tests = len(lagged_cols) * len(TARGETS)
report_interval = max(1, n_tests // 20)

for i, lag_col in enumerate(lagged_cols):
    for j, target in enumerate(TARGETS):
        test_idx = i * len(TARGETS) + j
        if test_idx % report_interval == 0:
            print(f'  [{test_idx}/{n_tests}]')

        pos = df_lagged.loc[df_lagged[target] == 1, lag_col].dropna().values
        neg = df_lagged.loc[df_lagged[target] == 0, lag_col].dropna().values

        n_pos = len(pos)
        n_neg = len(neg)

        row = {
            'feature_lag': lag_col,
            'target': target,
            'n_pos': n_pos,
            'n_neg': n_neg,
            'cohen_d': np.nan,
            'cohen_d_ci_lo': np.nan,
            'cohen_d_ci_hi': np.nan,
            'auc': np.nan,
            'auc_ci_lo': np.nan,
            'auc_ci_hi': np.nan,
            'ks_stat': np.nan,
            'ks_p': np.nan,
            'mwu_p': np.nan,
            'perm_p': np.nan,
            'pos_mean': pos.mean() if n_pos > 0 else np.nan,
            'neg_mean': neg.mean(),
            'pos_std': pos.std(ddof=1) if n_pos > 0 else np.nan,
            'neg_std': neg.std(ddof=1),
            'stability_score': np.nan,
        }

        if n_pos >= MIN_EVENTS:
            # Cohen d
            pooled_std = np.sqrt((pos.std(ddof=1)**2 + neg.std(ddof=1)**2) / 2)
            row['cohen_d'] = (pos.mean() - neg.mean()) / pooled_std if pooled_std > 0 else 0.0

            # Bootstrap CI for Cohen d
            row['cohen_d_ci_lo'], row['cohen_d_ci_hi'] = _bootstrap_cohen_d(pos, neg)

            # AUC via Mann-Whitney U
            combined = np.concatenate([pos, neg])
            ranks = stats.rankdata(combined)
            u_stat = ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2
            row['auc'] = u_stat / (n_pos * n_neg) if n_pos * n_neg > 0 else np.nan

            # Bootstrap CI for AUC
            row['auc_ci_lo'], row['auc_ci_hi'] = _bootstrap_auc(pos, neg)

            # KS test
            row['ks_stat'], row['ks_p'] = stats.ks_2samp(pos, neg)

            # MWU
            _, row['mwu_p'] = stats.mannwhitneyu(pos, neg, alternative='two-sided')

            # Permutation test
            row['perm_p'] = _permutation_test(pos, neg)

            # Stability score
            if row['auc'] is not None and not np.isnan(row['auc']) and not np.isnan(row['perm_p']) and row['perm_p'] > 0:
                row['stability_score'] = (row['auc'] - 0.5) * abs(row['cohen_d']) * (-np.log10(row['perm_p']))

        results.append(row)

res_df = pd.DataFrame(results)
print(f'\nTests completed: {len(res_df)}')

# ── 4. Summarize ──
print('\n' + '-' * 50)
print('  BEST RESULTS PER FEATURE')
print('-' * 50)

report_lines = []
report_lines.append('# Signal Revalidation Report\n')
report_lines.append(f'Generated: {pd.Timestamp.now()}\n')
report_lines.append(f'Dataset: `{DATA_PATH}`\n')
report_lines.append(f'Features tested: {FEATURES}\n')
report_lines.append(f'Lags tested (days): {LAGS}\n')
report_lines.append(f'Targets: {TARGETS}\n')
report_lines.append(f'Bootstrap: {N_BOOTSTRAP} resamples, Permutation: {N_PERM} shuffles\n')
report_lines.append('Decision Gate:\n')
report_lines.append(f'- |Cohen d| >= {GATE_COHEN_D}\n')
report_lines.append(f'- lower_CI_d > {GATE_LOWER_CI_D}\n')
report_lines.append(f'- AUC >= {GATE_AUC}\n')
report_lines.append(f'- lower_CI_AUC > {GATE_LOWER_CI_AUC}\n')
report_lines.append(f'- Permutation p < {GATE_PERM_P}\n')
report_lines.append(f'- n_pos >= {MIN_EVENTS}\n')

# Overall pass/fail per feature
report_lines.append('## Overall Summary\n')
report_lines.append('| Feature | Best Lag | Target | Cohen d [95% CI] | AUC [95% CI] | Perm p | Stability | n_pos | PASS |')
report_lines.append('|---------|----------|--------|------------------|---------------|--------|-----------|-------|------|')

# Find best per feature
best_per_feat = []
for feat in FEATURES:
    feat_results = res_df[res_df['feature_lag'].str.startswith(feat)]
    valid = feat_results.dropna(subset=['cohen_d', 'auc', 'perm_p'])
    if len(valid) == 0:
        report_lines.append(f'| {feat} | - | - | - | - | - | - | NO_DATA |')
        continue

    # Sort by Cohen d descending
    best_idx = valid['cohen_d'].abs().idxmax()
    best = valid.loc[best_idx]
    lag = best['feature_lag']
    target = best['target']
    d = best['cohen_d']
    d_lo = best['cohen_d_ci_lo']
    d_hi = best['cohen_d_ci_hi']
    a = best['auc']
    a_lo = best['auc_ci_lo']
    a_hi = best['auc_ci_hi']
    pp = best['perm_p']
    ss = best['stability_score']
    n = int(best['n_pos'])

    gate_pass = (
        abs(d) >= GATE_COHEN_D and
        d_lo > GATE_LOWER_CI_D and
        a >= GATE_AUC and
        a_lo > GATE_LOWER_CI_AUC and
        pp < GATE_PERM_P and
        ss > GATE_STABILITY
    )
    status = 'PASS' if gate_pass else 'FAIL'

    d_str = f'{d:.3f} [{d_lo:.3f}, {d_hi:.3f}]'
    a_str = f'{a:.3f} [{a_lo:.3f}, {a_hi:.3f}]'
    report_lines.append(f'| {feat} | {lag} | {target} | {d_str} | {a_str} | {pp:.4f} | {ss:.3f} | {n} | {status} |')
    best_per_feat.append({'feature': feat, 'lag': lag, 'target': target, 'cohen_d': d, 'cohen_d_ci_lo': d_lo, 'cohen_d_ci_hi': d_hi, 'auc': a, 'auc_ci_lo': a_lo, 'auc_ci_hi': a_hi, 'perm_p': pp, 'stability_score': ss, 'n_pos': n, 'gate': status})

report_lines.append('')
report_lines.append('Gate criteria:')
report_lines.append(f'- |Cohen d| >= {GATE_COHEN_D}')
report_lines.append(f'- lower_CI_d > {GATE_LOWER_CI_D}')
report_lines.append(f'- AUC >= {GATE_AUC}')
report_lines.append(f'- lower_CI_AUC > {GATE_LOWER_CI_AUC}')
report_lines.append(f'- Permutation p < {GATE_PERM_P}')
report_lines.append(f'- Stability score > {GATE_STABILITY}')
report_lines.append(f'- n_pos >= {MIN_EVENTS}\n')

# Top-10 by Stability
report_lines.append('## Top-10 Feature-Lag-Target by Stability Score\n')
report_lines.append('| Rank | Feature_Lag | Target | Stability | Cohen d [95% CI] | AUC [95% CI] | Perm p | n_pos |')
report_lines.append('|------|-------------|--------|-----------|------------------|---------------|--------|-------|')
top10 = res_df.dropna(subset=['stability_score']).sort_values('stability_score', ascending=False).head(10)
for rank, (_, r) in enumerate(top10.iterrows(), 1):
    d_str = f'{r["cohen_d"]:.3f} [{r["cohen_d_ci_lo"]:.3f}, {r["cohen_d_ci_hi"]:.3f}]'
    a_str = f'{r["auc"]:.3f} [{r["auc_ci_lo"]:.3f}, {r["auc_ci_hi"]:.3f}]'
    report_lines.append(f'| {rank} | {r["feature_lag"]} | {r["target"]} | {r["stability_score"]:.3f} | {d_str} | {a_str} | {r["perm_p"]:.4f} | {int(r["n_pos"])} |')
report_lines.append('')

# Per-target summaries
report_lines.append('## Results by Target Magnitude\n')
for target in TARGETS:
    t_results = res_df[res_df['target'] == target].dropna(subset=['cohen_d'])
    n_pos_total = t_results['n_pos'].max() if len(t_results) > 0 else 0
    report_lines.append(f'\n### {target} (N_pos={n_pos_total})\n')
    report_lines.append('| Rank | Feature_Lag | Cohen d [95% CI] | AUC [95% CI] | Perm p | Stability | n_pos |')
    report_lines.append('|------|-------------|------------------|---------------|--------|-----------|-------|')

    best_t = t_results.sort_values('stability_score', ascending=False).head(10)
    for rank, (_, r) in enumerate(best_t.iterrows(), 1):
        d_str = f'{r["cohen_d"]:.3f} [{r["cohen_d_ci_lo"]:.3f}, {r["cohen_d_ci_hi"]:.3f}]'
        a_str = f'{r["auc"]:.3f} [{r["auc_ci_lo"]:.3f}, {r["auc_ci_hi"]:.3f}]'
        pp_str = f'{r["perm_p"]:.4f}' if not np.isnan(r['perm_p']) else 'NA'
        ss_str = f'{r["stability_score"]:.3f}' if not np.isnan(r['stability_score']) else 'NA'
        report_lines.append(f'| {rank} | {r["feature_lag"]} | {d_str} | {a_str} | {pp_str} | {ss_str} | {int(r["n_pos"])} |')

    report_lines.append('')

# Lag analysis
report_lines.append('## Signal by Lag\n')
report_lines.append('| Lag | Mean |d| | Mean AUC | N strong (d>=0.5) | N strong (AUC>=0.6) |')
report_lines.append('|-----|--------|----------|-------------------|---------------------|')
for lag in LAGS:
    lag_results = res_df[res_df['feature_lag'].str.contains(f'_lag{lag}d')].dropna(subset=['cohen_d'])
    mean_d = lag_results['cohen_d'].abs().mean() if len(lag_results) > 0 else 0
    mean_auc = lag_results['auc'].mean() if len(lag_results) > 0 else 0
    strong_d = (lag_results['cohen_d'].abs() >= GATE_COHEN_D).sum()
    strong_auc = (lag_results['auc'] >= GATE_AUC).sum()
    report_lines.append(f'| {lag}d | {mean_d:.3f} | {mean_auc:.3f} | {strong_d} | {strong_auc} |')

report_lines.append('')

# Decision Gate
n_gate_pass = sum(1 for b in best_per_feat if b['gate'] == 'PASS')
report_lines.append('## Decision Gate\n')
if n_gate_pass >= 2:
    report_lines.append('**RESULT: PASS** — Proceed to MAG-MAGNITUDE-V3\n')
    report_lines.append('> [!TIP]\n> Recoverable magnitude signal detected in >=2 features.\n')
else:
    report_lines.append('**RESULT: FAIL** — STOP magnitude modeling\n')
    report_lines.append('> [!WARNING]\n> No recoverable magnitude signal. Focus on anomaly monitoring only.\n')

report_lines.append('### Details\n')
for b in best_per_feat:
    d_str = f'{b["cohen_d"]:.3f} [{b["cohen_d_ci_lo"]:.3f}, {b["cohen_d_ci_hi"]:.3f}]'
    a_str = f'{b["auc"]:.3f} [{b["auc_ci_lo"]:.3f}, {b["auc_ci_hi"]:.3f}]'
    report_lines.append(f'- {b["feature"]}: d={d_str}, AUC={a_str}, perm_p={b["perm_p"]:.4f}, stability={b["stability_score"]:.3f}, n_pos={b["n_pos"]} → **{b["gate"]}**')

# ── 5. Write report ──
report_path = os.path.join(OUT_DIR, 'SIGNAL_REVALIDATION_REPORT.md')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))

print(f'\nReport: {report_path}')
print(f'  Gate passes: {n_gate_pass}/4 features')

# ── 6. Export results CSV ──
csv_path = os.path.join(OUT_DIR, 'signal_revalidation_results.csv')
res_df.to_csv(csv_path, index=False, encoding='utf-8')
print(f'  Results: {csv_path}')

print('\n  PHASE-C DONE')
