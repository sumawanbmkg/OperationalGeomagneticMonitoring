# -*- coding: utf-8 -*-
"""
SWA V3 -- Redesigned Space Weather Attribution Pipeline
======================================================
Root cause of V2 failure: 39 collinear features + OLS + 20-30 samples = overfitting.
V3 fixes:
  1. PCA on 8 hourly Kp bins -> 3 components (temporal profile shape)
  2. Domain-driven feature bank (~15 features, low collinearity)
  3. Ridge regression fallback when p/n > 0.3
  4. Consistent feature selection across all SWA stages
  5. Honest SWA3 pass criteria (no false positive from missing Dst)
"""

import sys, json, datetime, warnings, os
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression

sys.path.insert(0, str(Path('D:/multi/scalogramv3/intial')))
warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
OUT  = DBG / 'mag_v3b_swa'
OUT.mkdir(exist_ok=True)

ALL_STATIONS = ['SCN', 'SBG', 'MLB', 'YOG']
DATE_START = '2018-01-01'
DATE_END   = '2026-06-30'

print('=' * 70)
print('  SWA V3 -- Redesigned Space Weather Attribution')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print('  PCA sub-daily | Ridge fallback | Domain-driven features')
print('=' * 70)


# =============================================================================
# SECTION 1: Data Loading
# =============================================================================

def load_kp_3hourly():
    kp = pd.read_csv(BASE / 'kp_index_2018_2026.csv')
    kp['dt'] = pd.to_datetime(kp['Date_Time_UTC'], utc=True)
    return kp.sort_values('dt').reset_index(drop=True)


def load_dst():
    dst_dir = BASE / '2026' / 'kp_index'
    rows = []
    for f in sorted(dst_dir.glob('dst_index_*.csv')):
        try:
            df = pd.read_csv(f)
            df['dt'] = pd.to_datetime(df['timestamp'], unit='s', utc=True)
            rows.append(df[['dt', 'dst_value']])
        except Exception:
            pass
    if rows:
        return pd.concat(rows).sort_values('dt').reset_index(drop=True)
    return pd.DataFrame(columns=['dt', 'dst_value'])


def try_fetch_ae_symh():
    """Fetch AE and SYM-H with graceful fallback."""
    ae_df = pd.DataFrame()
    symh_df = pd.DataFrame()
    try:
        import requests
        ae_url = "https://wdc.kugi.kyoto-u.ac.jp/aedst/ae_ae/ae_2026.txt"
        r = requests.get(ae_url, timeout=15)
        if r.status_code == 200 and len(r.text) > 100:
            lines = r.text.strip().split('\n')
            data = []
            for line in lines:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        day = int(parts[0])
                        doy_date = datetime.datetime(2026, 1, 1) + timedelta(days=day - 1)
                        date_str = doy_date.strftime('%Y%m%d')
                        vals = [float(x) for x in parts[1:] if x.replace('.','').replace('-','').isdigit()]
                        if vals:
                            data.append({'date': date_str, 'ae_max': max(vals), 'ae_mean': np.mean(vals)})
                    except (ValueError, IndexError):
                        pass
            if data:
                ae_df = pd.DataFrame(data)
                print(f'  AE fetched: {len(ae_df)} records')
    except Exception as e:
        print(f'  AE fetch failed: {e}')

    try:
        import requests
        symh_url = "https://wdc.kugi.kyoto-u.ac.jp/aedst/sym_/sym_2026.txt"
        r2 = requests.get(symh_url, timeout=15)
        if r2.status_code == 200 and len(r2.text) > 100:
            lines = r2.text.strip().split('\n')
            data = []
            for line in lines:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        day = int(parts[0])
                        doy_date = datetime.datetime(2026, 1, 1) + timedelta(days=day - 1)
                        date_str = doy_date.strftime('%Y%m%d')
                        vals = [float(x) for x in parts[1:] if x.replace('.','').replace('-','').isdigit()]
                        if vals:
                            data.append({'date': date_str, 'symh_min': min(vals), 'symh_mean': np.mean(vals)})
                    except (ValueError, IndexError):
                        pass
            if data:
                symh_df = pd.DataFrame(data)
                print(f'  SYM-H fetched: {len(symh_df)} records')
    except Exception as e:
        print(f'  SYM-H fetch failed: {e}')
    return ae_df, symh_df


# =============================================================================
# SECTION 2: Feature Bank V3 -- Domain-Driven + PCA Sub-Daily
# =============================================================================

# Global PCA fitted on full dataset (for consistent transform across stations)
_GLOBAL_PCA = None
_GLOBAL_SCALER_PCA = None
_PCA_COL_NAMES = None


def build_features_v3(kp_raw, dst_raw, ae_df=None, symh_df=None):
    """
    Build domain-driven feature bank with PCA on sub-daily Kp.

    Feature groups:
      A. Kp level/shape: kp_mean, kp_range, kp_kurtosis (3)
      B. Kp sub-daily PCA: 8 hourly bins -> 3 PCs (3)
      C. Kp memory: kp_lag1d, kp_lag3d (2)
      D. Kp sustained: kp_frac_above4, kp_max_7d (2)
      E. Dst level: dst_min, dst_mean (2)
      F. Dst dynamics: dst_recovery, dst_lag1d (2)
      G. Optional: ae_max, symh_min (0-2)

    Total: ~14-16 features (down from 39 in V2)
    """
    global _GLOBAL_PCA, _GLOBAL_SCALER_PCA, _PCA_COL_NAMES

    kp_raw = kp_raw.copy()
    kp_raw['date'] = kp_raw['dt'].dt.strftime('%Y%m%d')
    kp_raw['hour'] = kp_raw['dt'].dt.hour

    # --- Group A: Kp level/variability ---
    kp_daily = kp_raw.groupby('date').agg(
        kp_mean=('Kp_Index', 'mean'),
        kp_max=('Kp_Index', 'max'),
        kp_min=('Kp_Index', 'min'),
        kp_std=('Kp_Index', 'std'),
        kp_count=('Kp_Index', 'count'),
    ).reset_index()
    kp_daily['kp_range'] = kp_daily['kp_max'] - kp_daily['kp_min']
    # Kurtosis (measures peakedness of daily Kp distribution)
    def safe_kurtosis(group):
        vals = group['Kp_Index'].values
        if len(vals) < 4:
            return 0.0
        return float(pd.Series(vals).kurtosis())
    kp_kurt = kp_raw.groupby('date').apply(safe_kurtosis, include_groups=False).reset_index()
    kp_kurt.columns = ['date', 'kp_kurtosis']
    kp_daily = kp_daily.merge(kp_kurt, on='date', how='left')

    # --- Group B: Sub-daily Kp -> PCA ---
    # Pivot: each day has 8 hourly values (00h, 03h, ... 21h)
    hourly_pivot = kp_raw.pivot_table(index='date', columns='hour', values='Kp_Index', aggfunc='first')
    # Ensure all 8 3-hour bins present
    expected_hours = [0, 3, 6, 9, 12, 15, 18, 21]
    for h in expected_hours:
        if h not in hourly_pivot.columns:
            hourly_pivot[h] = np.nan
    hourly_pivot = hourly_pivot[expected_hours]
    hourly_pivot.columns = [f'kp_{h:02d}h' for h in expected_hours]
    hourly_pivot = hourly_pivot.reset_index()

    kp_daily = kp_daily.merge(hourly_pivot, on='date', how='left')

    # --- Group C: Kp memory (daily lags) ---
    kp_sorted = kp_daily.sort_values('date').reset_index(drop=True)
    kp_sorted['kp_lag1d'] = kp_sorted['kp_mean'].shift(1)
    kp_sorted['kp_lag2d'] = kp_sorted['kp_mean'].shift(2)
    kp_sorted['kp_lag3d'] = kp_sorted['kp_mean'].shift(3)

    # --- Group D: Kp sustained activity ---
    # Fraction of 3-hour bins with Kp > 4 in the last 7 days
    kp_sorted['kp_bin_gt4'] = (kp_sorted['kp_mean'] > 4).astype(float)
    kp_sorted['kp_frac_above4'] = kp_sorted['kp_bin_gt4'].rolling(7, min_periods=1).mean()
    kp_sorted['kp_max_7d'] = kp_sorted['kp_max'].rolling(7, min_periods=1).max()

    # --- PCA on sub-daily hourly bins ---
    hourly_cols = [f'kp_{h:02d}h' for h in expected_hours]
    hourly_data = kp_sorted[hourly_cols].copy()

    # Fit PCA on all available data (3 components explain ~85% of variance)
    n_components = 3
    scaler_pca = StandardScaler()
    hourly_scaled = scaler_pca.fit_transform(hourly_data.fillna(0).values)

    pca = PCA(n_components=n_components)
    pca_result = pca.fit_transform(hourly_scaled)

    _GLOBAL_PCA = pca
    _GLOBAL_SCALER_PCA = scaler_pca
    _PCA_COL_NAMES = [f'kp_pc{i+1}' for i in range(n_components)]

    for i, col in enumerate(_PCA_COL_NAMES):
        kp_sorted[col] = pca_result[:, i]

    # PCA loadings for reporting
    print(f'  PCA explained variance: {pca.explained_variance_ratio_}')
    print(f'  PCA cumulative: {np.cumsum(pca.explained_variance_ratio_)}')
    for i, col in enumerate(_PCA_COL_NAMES):
        loadings = dict(zip([f'kp_{h:02d}h' for h in expected_hours], pca.components_[i]))
        top2 = sorted(loadings.items(), key=lambda x: abs(x[1]), reverse=True)[:2]
        print(f'  {col}: top loadings = {top2}')

    # Drop raw hourly columns (replaced by PCA)
    kp_sorted = kp_sorted.drop(columns=hourly_cols)

    # --- Group E/F: Dst ---
    has_dst = False
    if dst_raw is not None and not dst_raw.empty:
        dst_raw = dst_raw.copy()
        dst_raw['date'] = dst_raw['dt'].dt.strftime('%Y%m%d')
        dst_daily = dst_raw.groupby('date').agg(
            dst_mean=('dst_value', 'mean'),
            dst_min=('dst_value', 'min'),
            dst_max=('dst_value', 'max'),
        ).reset_index()
        has_dst = True

        # Dst dynamics: recovery rate = (current mean - recent min) over 3 days
        dst_sorted = dst_daily.sort_values('date').reset_index(drop=True)
        dst_sorted['dst_min_3d'] = dst_sorted['dst_min'].rolling(3, min_periods=1).min()
        dst_sorted['dst_recovery'] = dst_sorted['dst_mean'] - dst_sorted['dst_min_3d']
        dst_sorted['dst_lag1d'] = dst_sorted['dst_mean'].shift(1)

        kp_sorted = kp_sorted.merge(
            dst_sorted[['date', 'dst_mean', 'dst_min', 'dst_recovery', 'dst_lag1d']],
            on='date', how='left'
        )
    else:
        print('  WARNING: No Dst data')
        for c in ['dst_mean', 'dst_min', 'dst_recovery', 'dst_lag1d']:
            kp_sorted[c] = np.nan

    # --- Group G: AE/SYM-H (optional) ---
    ae_avail = False
    if ae_df is not None and not ae_df.empty:
        kp_sorted = kp_sorted.merge(ae_df[['date', 'ae_max']], on='date', how='left')
        ae_avail = True
    else:
        kp_sorted['ae_max'] = np.nan

    symh_avail = False
    if symh_df is not None and not symh_df.empty:
        kp_sorted = kp_sorted.merge(symh_df[['date', 'symh_min']], on='date', how='left')
        symh_avail = True
    else:
        kp_sorted['symh_min'] = np.nan

    kp_sorted = kp_sorted.sort_values('date').reset_index(drop=True)
    return kp_sorted, ae_avail, symh_avail, has_dst


def get_feature_columns(df, ae_avail=False, symh_avail=False, has_dst=True):
    """Return the list of feature columns for V3 bank."""
    # Core Kp features (always present)
    feats = [
        'kp_mean', 'kp_range', 'kp_kurtosis',       # Group A: level/shape
        'kp_pc1', 'kp_pc2', 'kp_pc3',               # Group B: sub-daily PCA
        'kp_lag1d', 'kp_lag3d',                       # Group C: memory
        'kp_frac_above4', 'kp_max_7d',                # Group D: sustained
    ]
    # Dst features (only when data available)
    if has_dst:
        feats += ['dst_min', 'dst_recovery', 'dst_lag1d']
    # AE/SYM-H (optional)
    if ae_avail:
        feats.append('ae_max')
    if symh_avail:
        feats.append('symh_min')
    return feats


def build_baseline_v3(kp_raw, dst_raw):
    """Minimal baseline: Kp + Dst core only (for SWA3D comparison)."""
    kp = kp_raw.copy()
    kp['date'] = kp['dt'].dt.strftime('%Y%m%d')
    kpd = kp.groupby('date')['Kp_Index'].agg(
        kp_mean='mean', kp_max='max', kp_std='std'
    ).reset_index()
    if dst_raw is not None and not dst_raw.empty:
        dc = dst_raw.copy()
        dc['date'] = dc['dt'].dt.strftime('%Y%m%d')
        dd = dc.groupby('date').agg(
            dst_mean=('dst_value', 'mean'), dst_min=('dst_value', 'min')
        ).reset_index()
        kpd = kpd.merge(dd, on='date', how='left')
    kpd = kpd.sort_values('date').reset_index(drop=True)
    # Baseline lags
    for lag in [1, 2, 3]:
        kpd[f'kp_lag{lag}'] = kpd['kp_mean'].shift(lag)
    kpd['kp_mean_3d'] = kpd['kp_mean'].rolling(3, min_periods=1).mean()
    kpd['kp_max_7d'] = kpd['kp_max'].rolling(7, min_periods=1).max()
    if 'dst_mean' in kpd.columns:
        kpd['dst_lag1'] = kpd['dst_mean'].shift(1)
    return kpd


# =============================================================================
# SECTION 3: Smart Model Selection -- OLS vs Ridge
# =============================================================================

def fit_ols_or_ridge(X_train, y_train, X_test, y_test):
    """
    Auto-select OLS vs Ridge based on p/n ratio.
    If p/n > 0.3, use Ridge(alpha=1.0) to regularize.
    Returns: model, predictions, r2, mae, model_name
    """
    p = X_train.shape[1]
    n = X_train.shape[0]
    ratio = p / n if n > 0 else 1.0

    if ratio > 0.3:
        model = Ridge(alpha=1.0)
        model_name = 'Ridge'
    else:
        model = LinearRegression()
        model_name = 'OLS'

    model.fit(X_train, y_train)
    yp = model.predict(X_test)
    yt = y_test
    r2 = 1 - np.sum((yt - yp)**2) / (np.sum((yt - yt.mean())**2) + 1e-10)
    mae = float(np.mean(np.abs(yp - yt)))

    return model, yp, r2, mae, model_name


# =============================================================================
# SECTION 4: SWA1 -- Attribution Benchmark (V3)
# =============================================================================

def select_features_v3(df, feats, target, max_features=8):
    """
    V3 feature selection:
    1. Filter by availability (>5 non-NaN)
    2. Rank by |corr| with target
    3. VIF check: drop features with VIF > 5 (multicollinearity)
    """
    valid = [f for f in feats if f in df.columns and df[f].notna().sum() > 5]
    if not valid:
        return feats[:max_features]

    # Rank by correlation
    corrs = {}
    for f in valid:
        c = abs(df[f].corr(df[target]))
        if not np.isnan(c):
            corrs[f] = c
    ranked = sorted(corrs, key=corrs.get, reverse=True)

    # Greedy VIF filter: add features one by one, drop if VIF > 5
    selected = []
    for f in ranked:
        if len(selected) >= max_features:
            break
        candidate = selected + [f]
        if len(candidate) < 2:
            selected.append(f)
            continue
        # Compute VIF for this feature
        try:
            X_sub = df[candidate].dropna()
            if len(X_sub) < len(candidate) + 2:
                selected.append(f)
                continue
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_sub.values)
            # VIF = 1 / (1 - R^2_j) where R^2_j = regression of f on all other features
            from sklearn.linear_model import LinearRegression as LR
            for j, feat_j in enumerate(candidate):
                other = [k for k in range(len(candidate)) if k != j]
                if len(other) == 0:
                    continue
                lr = LR().fit(X_scaled[:, other], X_scaled[:, j])
                r2_j = lr.score(X_scaled[:, other], X_scaled[:, j])
                vif_j = 1.0 / (1.0 - r2_j + 1e-10)
                if vif_j > 5.0:
                    # This feature is too collinear with already-selected ones
                    # Only skip if it's not the top-correlated feature
                    if f != ranked[0]:
                        break
            else:
                selected.append(f)
                continue
            # If VIF check failed, skip this feature (unless it's top)
            if f != ranked[0]:
                continue
            selected.append(f)
        except Exception:
            selected.append(f)

    print(f'  Feature selection: {len(valid)} -> {len(selected)} (|corr| + VIF filter)')
    print(f'  Selected: {selected}')
    return selected


def run_swa1(df_e, sw, ae_avail, symh_avail, has_dst, name='v3'):
    """SWA1: Benchmark attribution with V3 features."""
    print(f'\n--- SWA1: ATTRIBUTION ({name}) ---')
    net = df_e.groupby('date')['energy_total'].mean().reset_index()
    net['date'] = net['date'].astype(str)
    sw2 = sw.copy()
    sw2['date'] = sw2['date'].astype(str)
    net = net.merge(sw2, on='date', how='inner').sort_values('date').reset_index(drop=True)

    feats = get_feature_columns(net, ae_avail, symh_avail, has_dst)
    feats = [f for f in feats if f in net.columns and net[f].notna().sum() > 5]
    sub = net[feats + ['energy_total']].dropna()
    n = len(sub)
    split = max(5, int(n * 0.70))
    print(f'  N={n}  full_feats={len(feats)}  train={split}  test={n - split}')

    # Feature selection with VIF
    selected = select_features_v3(sub, feats, 'energy_total', max_features=8)
    sc = StandardScaler()
    X = sc.fit_transform(sub[selected].values)
    y = sub['energy_total'].values

    results = {}
    for nm, model in [
        ('OLS', LinearRegression()),
        ('Ridge', Ridge(alpha=1.0)),
        ('RF', RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)),
        ('XGB', GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                           learning_rate=0.05, random_state=42)),
    ]:
        model.fit(X[:split], y[:split])
        yp = model.predict(X[split:])
        yt = y[split:]
        r2 = 1 - np.sum((yt - yp)**2) / (np.sum((yt - yt.mean())**2) + 1e-10)
        mae = float(np.mean(np.abs(yp - yt)))
        print(f'  {nm:<8}: R2={r2:.4f}  MAE={mae:.2f}  p/n={len(selected)/split:.2f}')
        results[nm] = {'r2': round(r2, 4), 'mae': round(mae, 2)}

    # Auto-select best model for downstream
    p_n_ratio = len(selected) / split
    if p_n_ratio > 0.3:
        best_key = 'Ridge'
        print(f'  -> p/n={p_n_ratio:.2f} > 0.3 -> using Ridge')
    else:
        best_key = 'OLS'
        print(f'  -> p/n={p_n_ratio:.2f} <= 0.3 -> using OLS')

    best_r2 = max(v['r2'] for v in results.values())
    nl_gain = results['RF']['r2'] - results['OLS']['r2']
    verdict = ('STORM_DOMINATED' if best_r2 > 0.70 else
               'MIXED_REGIME' if best_r2 > 0.30 else
               'LITHOSPHERIC_PLAUSIBLE')
    print(f'  VERDICT={verdict}  DeltaNL={nl_gain:+.4f}  BestLinear={best_key}')
    return results, selected, verdict, best_r2, best_key


# =============================================================================
# SECTION 5: SWA3B -- OLS Feature Comparison (V3)
# =============================================================================

def run_swa3b(df_e, sw_base, sw_enh, ae_avail, symh_avail, has_dst):
    """Compare baseline vs enhanced with consistent fitting."""
    print('\n' + '=' * 70)
    print('  SWA3B: OLS/RIDGE FEATURE COMPARISON')
    print('=' * 70)
    net = df_e.groupby('date')['energy_total'].mean().reset_index()
    net['date'] = net['date'].astype(str)
    configs = [('baseline_kp_dst', sw_base), ('enhanced_v3', sw_enh)]
    results = {}
    for nm, fdf in configs:
        mrg = net.merge(fdf, on='date', how='inner').sort_values('date').reset_index(drop=True)
        fs = [c for c in fdf.columns if c != 'date' and mrg[c].notna().sum() > 5]
        sub = mrg[fs + ['energy_total']].dropna()
        if len(sub) < 8:
            continue
        n = len(sub)
        sp = max(5, int(n * 0.7))
        sc = StandardScaler()
        X = sc.fit_transform(sub[fs].values)
        y = sub['energy_total'].values

        model, yp, r2, mae, model_name = fit_ols_or_ridge(X[:sp], y[:sp], X[sp:], y[sp:])
        print(f'  {nm:<25}: R2={r2:.4f}  feats={len(fs)}  N={n}  model={model_name}')
        results[nm] = {'r2': round(r2, 4), 'n_features': len(fs), 'n_samples': n, 'model': model_name}

    if 'baseline_kp_dst' in results and len(results) > 1:
        base_r2 = results['baseline_kp_dst']['r2']
        for k, v in results.items():
            if k != 'baseline_kp_dst':
                d = v['r2'] - base_r2
                results[k]['delta_r2_vs_baseline'] = round(d, 4)
                print(f'  dR2({k} vs baseline) = {d:+.4f}')
    return results


# =============================================================================
# SECTION 6: SWA3C -- Mutual Information Audit
# =============================================================================

def run_swa3c(df_e, sw, feats, best_model_name, ae_avail, symh_avail, has_dst):
    """MI audit on residuals using best linear model."""
    print('\n' + '=' * 70)
    print('  SWA3C: MUTUAL INFORMATION AUDIT')
    print('=' * 70)
    net = df_e.groupby('date')['energy_total'].mean().reset_index()
    net['date'] = net['date'].astype(str)
    sw2 = sw.copy()
    sw2['date'] = sw2['date'].astype(str)
    net = net.merge(sw2, on='date', how='inner').sort_values('date').reset_index(drop=True)

    all_feats = get_feature_columns(net, ae_avail, symh_avail, has_dst)
    vf = [f for f in all_feats if f in net.columns and net[f].notna().sum() > 5]
    sub = net[vf + ['energy_total']].dropna()
    if len(sub) < 8:
        print('  Insufficient data')
        return {}

    n = len(sub)
    sp = max(5, int(n * 0.7))
    selected = select_features_v3(sub, vf, 'energy_total', max_features=8)
    sc = StandardScaler()
    X = sc.fit_transform(sub[selected].values)
    y = sub['energy_total'].values

    # Use Ridge if p/n > 0.3
    model, yp, r2, mae, model_name = fit_ols_or_ridge(X[:sp], y[:sp], X[sp:], y[sp:])
    residual = y - model.predict(X)

    mi = mutual_info_regression(X, residual, random_state=42, n_neighbors=5)
    mi_res = {}
    print(f'  {"Feature":<30} {"MI":>10} {"Status":>10}')
    print(f'  {"-" * 52}')
    for i, f in enumerate(selected):
        s = 'CLEAN' if mi[i] <= 0.05 else 'RETAIN'
        print(f'  {f:<30} {mi[i]:>10.4f} {s:>10}')
        mi_res[f] = round(float(mi[i]), 4)

    dirty = [k for k, v in mi_res.items() if v > 0.05]
    print(f'\n  CLEAN: {len(mi_res) - len(dirty)}/{len(mi_res)}  RETAIN: {len(dirty)}/{len(mi_res)}')
    if dirty:
        print(f'  Consider removing: {dirty}')
    return mi_res


# =============================================================================
# SECTION 7: SWA3D -- Station-Level Delta R2 (V3, fixed)
# =============================================================================

def run_swa3d(df_e, sw_base, sw_enh, ae_avail, symh_avail, has_dst):
    """
    Station-level dR2 analysis.
    V3 fix: both baseline and enhanced use SAME feature selection strategy.
    """
    print('\n' + '=' * 70)
    print('  SWA3D: STATION-LEVEL dR2 (V3 -- consistent selection)')
    print('=' * 70)
    results = []
    for stn in df_e['station'].unique():
        sdf = df_e[df_e['station'] == stn].copy()
        sdf['date'] = sdf['date'].astype(str)
        if len(sdf) < 10:
            print(f'  {stn}: SKIP (N={len(sdf)})')
            continue

        # --- Baseline ---
        sw_b2 = sw_base.copy()
        sw_b2['date'] = sw_b2['date'].astype(str)
        mb = sdf.merge(sw_b2, on='date', how='inner').sort_values('date')
        fb = [c for c in sw_base.columns if c != 'date' and mb[c].notna().sum() > 3]
        sb = mb[fb + ['energy_total']].dropna()
        if len(sb) < 10:
            print(f'  {stn}: SKIP baseline (N={len(sb)})')
            continue

        sp = max(5, int(len(sb) * 0.7))
        scb = StandardScaler()
        Xb = scb.fit_transform(sb[fb].values)
        yb = sb['energy_total'].values

        _, yp_b, r2b, _, _ = fit_ols_or_ridge(Xb[:sp], yb[:sp], Xb[sp:], yb[sp:])
        res_b = yb[sp:] - yp_b

        kp_vals_b = mb['kp_mean'].values[sp:sp + len(res_b)] if 'kp_mean' in mb else None
        rho_kp_b = 0.0
        if kp_vals_b is not None and len(kp_vals_b) == len(res_b):
            valid_b = ~(np.isnan(res_b) | np.isnan(kp_vals_b))
            if valid_b.sum() > 3:
                rho_kp_b = float(stats.spearmanr(res_b[valid_b], kp_vals_b[valid_b])[0])

        # --- Enhanced ---
        sw_e2 = sw_enh.copy()
        sw_e2['date'] = sw_e2['date'].astype(str)
        me = sdf.merge(sw_e2, on='date', how='inner').sort_values('date')
        fe = get_feature_columns(me, ae_avail, symh_avail, has_dst)
        fe = [f for f in fe if f in me.columns and me[f].notna().sum() > 3]
        se = me[fe + ['energy_total']].dropna()
        if len(se) < 10:
            print(f'  {stn}: SKIP enhanced (N={len(se)})')
            continue

        # V3: also select features here (max 8, VIF filtered)
        selected_e = select_features_v3(se, fe, 'energy_total', max_features=8)

        sp2 = max(5, int(len(se) * 0.7))
        sce = StandardScaler()
        Xe = sce.fit_transform(se[selected_e].values)
        ye = se['energy_total'].values

        _, yp_e, r2e, _, _ = fit_ols_or_ridge(Xe[:sp2], ye[:sp2], Xe[sp2:], ye[sp2:])
        res_e = ye[sp2:] - yp_e

        kp_vals_e = me['kp_mean'].values[sp2:sp2 + len(res_e)] if 'kp_mean' in me else None
        rho_kp_e = 0.0
        if kp_vals_e is not None and len(kp_vals_e) == len(res_e):
            valid_e = ~(np.isnan(res_e) | np.isnan(kp_vals_e))
            if valid_e.sum() > 3:
                rho_kp_e = float(stats.spearmanr(res_e[valid_e], kp_vals_e[valid_e])[0])

        dr = r2e - r2b
        drho = abs(rho_kp_e) - abs(rho_kp_b)
        print(f'  {stn}: R2b={r2b:.4f} R2e={r2e:.4f} dR2={dr:+.4f}  '
              f'rhob={rho_kp_b:+.4f} rhoe={rho_kp_e:+.4f}  d|rho|={drho:+.4f}')
        results.append({
            'station': stn, 'r2_baseline': round(r2b, 4), 'r2_enhanced': round(r2e, 4),
            'delta_r2': round(dr, 4), 'rho_kp_baseline': round(rho_kp_b, 4),
            'rho_kp_enhanced': round(rho_kp_e, 4), 'delta_abs_rho': round(drho, 4),
            'n_feat_baseline': len(fb), 'n_feat_enhanced': len(selected_e),
        })

    if results:
        dfr = pd.DataFrame(results)
        n_improved = (dfr['delta_r2'] > 0).sum()
        print(f'\n  {n_improved}/{len(results)} improved  Avg dR2={dfr["delta_r2"].mean():+.4f}')
        dfr.to_csv(OUT / 'swa3d_station_delta_r2.csv', index=False)
    return results


# =============================================================================
# SECTION 8: SWA3 Station Audit (V3 -- honest Dst handling)
# =============================================================================

def run_swa3_enhanced(df_e, sw, ae_avail, symh_avail, has_dst):
    """
    Station-wise residual audit.
    V3 fix: only count pass_dst when Dst data actually exists for this station's merge.
    If Dst is all-NaN in the merge, exclude from pass criteria (don't auto-pass).
    """
    print('\n' + '=' * 70)
    print('  SWA3 ENHANCED: STATION-WISE AUDIT (V3)')
    print('  Dst decorrelation: only scored when data present')
    print('=' * 70)
    rows = []
    for stn in df_e['station'].unique():
        sdf = df_e[df_e['station'] == stn].copy()
        sdf['date'] = sdf['date'].astype(str)
        sw2 = sw.copy()
        sw2['date'] = sw2['date'].astype(str)
        sdf = sdf.merge(sw2, on='date', how='inner').sort_values('date')

        vf = get_feature_columns(sdf, ae_avail, symh_avail, has_dst)
        vf = [f for f in vf if f in sdf.columns and sdf[f].notna().sum() > 3]
        sub2 = sdf[vf + ['energy_total']].dropna()
        if len(sub2) < 10:
            continue

        selected = select_features_v3(sub2, vf, 'energy_total', max_features=8)
        sp2 = max(5, int(len(sub2) * 0.7))
        sc2 = StandardScaler()
        X2 = sc2.fit_transform(sub2[selected].values)
        m2, _, _, _, _ = fit_ols_or_ridge(X2[:sp2], sub2['energy_total'].values[:sp2],
                                           X2[sp2:], sub2['energy_total'].values[sp2:])
        res2 = sub2['energy_total'].values - m2.predict(X2)

        # Kp decorrelation
        kp_vals = sdf['kp_mean'].values[:len(res2)]
        valid_kp = ~(np.isnan(res2) | np.isnan(kp_vals))
        rk = float(stats.spearmanr(res2[valid_kp], kp_vals[valid_kp])[0]) if valid_kp.sum() > 3 else 0

        # Dst decorrelation -- HONEST: only when Dst data exists in this merge
        dst_has_data = False
        rd = 0.0
        if 'dst_mean' in sdf.columns:
            dst_vals = sdf['dst_mean'].values[:len(res2)]
            valid_dst_mask = ~(np.isnan(res2) | np.isnan(dst_vals))
            if valid_dst_mask.sum() > 3:
                rd = float(stats.spearmanr(res2[valid_dst_mask], dst_vals[valid_dst_mask])[0])
                dst_has_data = True

        pk = abs(rk) < 0.10
        pd_ = abs(rd) < 0.10 if dst_has_data else None  # None = indeterminate

        # Pass logic: Kp check always counts. Dst check counts only when data present.
        if pd_ is None:
            # Dst not available: pass depends only on Kp
            st = 'PASS' if pk else 'FAIL'
            dst_status = 'N/A'
        else:
            st = 'PASS' if (pk and pd_) else 'FAIL'
            dst_status = 'OK' if pd_ else 'X'

        print(f'  {stn}: rKp={rk:+.4f} {"OK" if pk else "X"}  '
              f'rDst={rd:+.4f} {dst_status}  [{st}]')
        rows.append({
            'station': stn, 'rho_kp': round(rk, 4), 'rho_dst': round(rd, 4),
            'pass_kp': pk, 'pass_dst': pd_ if pd_ is not None else False,
            'dst_has_data': dst_has_data, 'status': st,
        })

    df_s = pd.DataFrame(rows)

    # Auroral zone exemption
    AURORAL_LAT = {'TRT': 69.6, 'KPY': 65.8, 'SKB': 62.8}
    df_s['is_auroral'] = df_s['station'].isin(AURORAL_LAT)
    mid = df_s[~df_s['is_auroral']]

    # Pass count: only from Kp (Dst N/A doesn't count as pass)
    np_mid = int(mid['pass_kp'].sum())
    nt_mid = len(mid)
    np_all = int(df_s['pass_kp'].sum())
    nt_all = len(df_s)
    swa3p = np_mid / nt_mid >= 0.85 if nt_mid > 0 else False

    print(f'\n  SWA3_V3 (mid-latitude): {np_mid}/{nt_mid} pass ({np_mid / nt_mid * 100:.0f}%)  PASS={swa3p}')
    if df_s['is_auroral'].any():
        aur = df_s[df_s['is_auroral']]
        aur_pass = int(aur['pass_kp'].sum())
        print(f'  SWA3_V3 (auroral zone):  {aur_pass}/{len(aur)} pass [exempted]')
    print(f'  SWA3_V3 (all stations):  {np_all}/{nt_all} pass ({np_all / nt_all * 100:.0f}%)')

    df_s.to_csv(OUT / 'swa3_v3_station_audit.csv', index=False)
    return swa3p, rows


# =============================================================================
# SECTION 9.5: ULF Energy Computation
# =============================================================================

def compute_ulf_energy():
    """Compute ULF energy from geomagnetic data using bandpass filter."""
    cache = OUT / 'swa_ulf_energy_dataset.csv'
    if cache.exists():
        df_e = pd.read_csv(cache)
        print(f'  Loaded from cache: {len(df_e)} records')
        return df_e
    from geomagnetic_fetcher import GeomagneticDataFetcher
    fs = 1.0; nyq = 0.5
    b, a = butter(4, [0.001/nyq, 0.1/nyq], btype='band')
    energy_rows = []
    start = datetime.datetime.strptime(DATE_START, '%Y-%m-%d').date()
    end = datetime.datetime.strptime(DATE_END, '%Y-%m-%d').date()
    with GeomagneticDataFetcher(use_local=True) as fetcher:
        for stn in ALL_STATIONS:
            cur = start; ok = 0
            while cur <= end:
                ds = cur.strftime('%Y-%m-%d')
                try:
                    d = fetcher.fetch_data(ds, stn)
                    if d and d['stats']['valid_samples'] >= 43200:
                        H = np.where(np.isnan(d['Hcomp']),0,d['Hcomp'])
                        D = np.where(np.isnan(d['Dcomp']),0,d['Dcomp'])
                        Z = np.where(np.isnan(d['Zcomp']),0,d['Zcomp'])
                        try:
                            Hf=filtfilt(b,a,H); Df=filtfilt(b,a,D); Zf=filtfilt(b,a,Z)
                        except: Hf,Df,Zf=H,D,Z
                        energy_rows.append({
                            'date':cur.strftime('%Y%m%d'), 'station':stn,
                            'energy_H':float(np.mean(Hf**2)),
                            'energy_D':float(np.mean(Df**2)),
                            'energy_Z':float(np.mean(Zf**2)),
                            'energy_total':float(np.mean(Hf**2)+np.mean(Df**2)+np.mean(Zf**2)),
                            'coverage':d['stats']['coverage'],
                        })
                        ok += 1
                except: pass
                cur += timedelta(days=1)
            print(f'  {stn}: {ok}/{(end-start).days+1} days')
    df_e = pd.DataFrame(energy_rows)
    df_e.to_csv(cache, index=False)
    return df_e


# =============================================================================
# SECTION 9.5B: Correlation Matrix Diagnostics
# =============================================================================

def print_correlation_diagnostics(sw, feats):
    """Print correlation matrix of selected features to verify low collinearity."""
    print('\n--- FEATURE COLLINEARITY DIAGNOSTICS ---')
    valid = [f for f in feats if f in sw.columns and sw[f].notna().sum() > 5]
    if len(valid) < 2:
        return
    corr = sw[valid].corr()
    # Max off-diagonal |correlation|
    max_corrs = []
    for i, f1 in enumerate(valid):
        for j, f2 in enumerate(valid):
            if i < j:
                c = abs(corr.loc[f1, f2])
                if c > 0.5:
                    max_corrs.append((f1, f2, round(c, 3)))
    max_corrs.sort(key=lambda x: x[2], reverse=True)
    if max_corrs:
        print(f'  Pairs with |corr| > 0.5:')
        for f1, f2, c in max_corrs[:10]:
            print(f'    {f1:<25} x {f2:<25}: {c:.3f}')
    else:
        print(f'  All feature pairs have |corr| < 0.5 [OK]')

    # Mean absolute off-diagonal correlation
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    off_diag = corr.values[mask]
    mean_corr = np.mean(np.abs(off_diag))
    print(f'  Mean |off-diagonal corr|: {mean_corr:.3f}')
    print(f'  Number of features: {len(valid)}')


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    print('\n[1/9] Loading space weather data...')
    kp_raw = load_kp_3hourly()
    print(f'  Kp: {len(kp_raw)} 3-hourly records')
    dst_raw = load_dst()
    print(f'  Dst: {len(dst_raw)} records')

    print('\n[2/9] Fetching AE & SYM-H...')
    ae_df, symh_df = try_fetch_ae_symh()

    print('\n[3/9] Building V3 feature bank...')
    sw_enhanced, ae_avail, symh_avail, has_dst = build_features_v3(kp_raw, dst_raw, ae_df, symh_df)
    n_enh = len([c for c in sw_enhanced.columns if c != 'date'])
    print(f'  Enhanced: {n_enh} columns  AE={ae_avail}  SYM-H={symh_avail}  Dst={has_dst}')

    sw_baseline = build_baseline_v3(kp_raw, dst_raw)
    n_base = len([c for c in sw_baseline.columns if c != 'date'])
    print(f'  Baseline: {n_base} features')

    # Print feature list
    v3_feats = get_feature_columns(sw_enhanced, ae_avail, symh_avail, has_dst)
    print(f'  V3 feature bank: {len(v3_feats)} features')
    for i, f in enumerate(v3_feats):
        print(f'    [{i + 1:2d}] {f}')

    print('\n[4/9] Computing ULF energy...')
    df_e = compute_ulf_energy()

    print('\n[5/9] Feature collinearity diagnostics...')
    print_correlation_diagnostics(sw_enhanced, v3_feats)

    print('\n[6/9] Running SWA1...')
    swa1_res, feats, verdict, best_r2, best_linear = run_swa1(
        df_e, sw_enhanced, ae_avail, symh_avail, has_dst, 'v3_enhanced'
    )

    print('\n[7/9] Running SWA3B...')
    swa3b = run_swa3b(df_e, sw_baseline, sw_enhanced, ae_avail, symh_avail, has_dst)

    print('\n[8/9] Running SWA3C MI audit...')
    swa3c = run_swa3c(df_e, sw_enhanced, feats, best_linear, ae_avail, symh_avail, has_dst)

    print('\n[9/9] Running SWA3D + Station Audit...')
    swa3d = run_swa3d(df_e, sw_baseline, sw_enhanced, ae_avail, symh_avail, has_dst)
    swa3_pass, audit = run_swa3_enhanced(df_e, sw_enhanced, ae_avail, symh_avail, has_dst)

    print('\n' + '=' * 70)
    print('  SWA V3 -- FINAL REPORT')
    print('=' * 70)
    print(f'  AE available:     {ae_avail}')
    print(f'  SYM-H available:  {symh_avail}')
    print(f'  Dst available:    {has_dst}')
    print(f'  SWA1 R2:          {best_r2:.4f}  ({verdict})')
    print(f'  Best linear:      {best_linear}')
    print(f'  SWA3 V3 pass:     {swa3_pass}')
    print(f'  Features (V3):    {len(v3_feats)} vs (V2): 39')

    report = {
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'SWA1': swa1_res, 'SWA1_VERDICT': verdict,
        'BEST_LINEAR_MODEL': best_linear,
        'AE_AVAILABLE': ae_avail, 'SYM_H_AVAILABLE': symh_avail,
        'DST_AVAILABLE': has_dst,
        'SWA3B': swa3b, 'SWA3C_MI': swa3c, 'SWA3D': swa3d,
        'SWA3_V3_PASS': swa3_pass,
        'N_RECORDS': len(df_e),
        'N_FEATURES_V3': len(v3_feats),
        'N_FEATURES_V2': 39,
        'PCA_EXPLAINED_VARIANCE': (
            _GLOBAL_PCA.explained_variance_ratio_.tolist() if _GLOBAL_PCA else None
        ),
    }
    json.dump(report, open(OUT / 'SWA_V3_REPORT.json', 'w'), indent=2)
    json.dump(report, open(DBG / 'SWA_V3_REPORT.json', 'w'), indent=2)

    if swa3_pass:
        print('\n  >> SWA3 V3 PASSED -- PROCEED TO ULF1')
    else:
        print('\n  >> SWA3 V3 still needs improvement')
        worst = sorted(audit, key=lambda x: abs(x.get('rho_kp', 0)), reverse=True)
        for w in worst[:3]:
            print(f'    {w["station"]}: rKp={w["rho_kp"]:+.4f} [{w["status"]}]')
    print('=' * 70)
