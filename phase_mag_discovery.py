# -*- coding: utf-8 -*-
"""
Phase MAG0–MAG10 — Magnitude Information Discovery Program
===========================================================
DO NOT RETRAIN. DO NOT MODIFY MODELS.
Only discover whether magnitude information exists in the
already validated geomagnetic precursor features.

Input: All existing outputs from P3, AZ8R, AZ17, BSE2, etc.
"""

import json, warnings, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
FIG  = DBG / 'figures_mag'
FIG.mkdir(exist_ok=True)

print('='*70)
print('  MAG0–MAG10 — MAGNITUDE INFORMATION DISCOVERY')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print('  DO NOT RETRAIN | DO NOT MODIFY MODELS')
print('='*70)

# =============================================================================
# MAG0: Dataset audit — build master feature matrix
# =============================================================================

def build_mag_dataset():
    print('\n' + '='*70)
    print('MAG0 — DATASET AUDIT')
    print('='*70)

    # --- Source 1: AZ8R consensus temporal data ---
    df_cons = pd.read_csv(DBG/'consensus_temporal_validation.csv')

    # Per-event aggregates (T-0..T-3 = near, T-11..T-14 = far)
    ev_rows = []
    for eid, grp in df_cons.groupby('event_id'):
        near = grp[grp['days_before'] <= 3]
        far  = grp[grp['days_before'] >= 11]
        if len(near) < 2 or len(far) < 2:
            continue

        R_near    = near['R'].mean()
        R_far     = far['R'].mean()
        delta_R   = R_near - R_far

        sp_near   = near['pairwise_spread'].mean()
        sp_far    = far['pairwise_spread'].mean()
        delta_sp  = sp_far - sp_near  # positive = spread decreases near EQ

        ce_near   = near['circular_error'].mean()
        cv_near   = near['circ_variance'].mean()
        cv_far    = far['circ_variance'].mean()
        delta_cv  = cv_far - cv_near  # positive = variance decreases near EQ

        # Per-event temporal rho (from AZ8Rc logic)
        if len(grp) >= 5:
            rho_R, _ = stats.spearmanr(grp['days_before'], -grp['R'])
        else:
            rho_R = np.nan

        mag   = float(grp['magnitude'].iloc[0])
        depth = float(grp['depth'].iloc[0])
        n_obs = len(grp)

        ev_rows.append({
            'event_id':     eid,
            'magnitude':    mag,
            'depth':        depth,
            'n_obs':        n_obs,
            # Consensus features
            'R_near':       round(R_near, 5),
            'R_far':        round(R_far, 5),
            'delta_R':      round(delta_R, 5),
            'rho_R':        round(rho_R, 4) if not np.isnan(rho_R) else None,
            # Spread features
            'spread_near':  round(sp_near, 3),
            'spread_far':   round(sp_far, 3),
            'delta_spread': round(delta_sp, 3),
            # Variability
            'ce_near':      round(ce_near, 2),
            'cv_near':      round(cv_near, 5),
            'cv_far':       round(cv_far, 5),
            'delta_cv':     round(delta_cv, 5),
            # Depth class
            'is_shallow':   int(depth < 50),
        })

    df = pd.DataFrame(ev_rows)

    # --- Source 2: AZ16 mechanism dataset ---
    df_az16 = pd.read_csv(DBG/'az16_mechanism_dataset.csv')
    # Per-event mean of prior alignment
    pa_mean = df_az16.groupby('event_id')['mean_prior_alignment'].mean().reset_index()
    pa_mean.columns = ['event_id','prior_alignment_mean']
    df = df.merge(pa_mean, on='event_id', how='left')

    # --- Source 3: catalog ---
    cat = pd.read_csv(BASE/'2026_blindtest_sanitized.csv')
    if 'Event ID' in cat.columns:
        cat = cat.rename(columns={'Event ID':'event_id','Date time':'timestamp'})
    lc = next(c for c in cat.columns if 'lat' in c.lower())
    lo = next(c for c in cat.columns if 'lon' in c.lower())
    cat_map = dict(zip(cat['event_id'],
                       zip(cat[lc].values, cat[lo].values)))
    df['latitude']  = df['event_id'].map(lambda e: cat_map.get(e,(None,None))[0])
    df['longitude'] = df['event_id'].map(lambda e: cat_map.get(e,(None,None))[1])

    # Audit
    df = df.dropna(subset=['magnitude','R_near','delta_R','delta_spread'])
    n_total = len(df)
    n_m5    = int((df['magnitude'] >= 5.0).sum())
    n_sh    = int((df['depth'] < 50).sum())

    print(f'\n  Total events:     {n_total}')
    print(f'  M>=5.0 events:    {n_m5}')
    print(f'  Shallow (<50km):  {n_sh}')
    print(f'  Magnitude range:  {df["magnitude"].min():.1f} – {df["magnitude"].max():.1f}')
    print(f'  Features:         {[c for c in df.columns if c not in ["event_id"]]}')

    nan_counts = df.isnull().sum()
    if nan_counts.any():
        print(f'\n  NaN counts:'); print(nan_counts[nan_counts>0])

    df.to_csv(DBG/'mag0_dataset_inventory.csv', index=False)
    print(f'\n  Saved: mag0_dataset_inventory.csv')
    print(f'  MAG0_DATA_READY = YES')
    return df

# =============================================================================
# MAG1–MAG3: Bivariate signal tests
# =============================================================================

def run_mag1_mag3(df):
    print('\n' + '='*70)
    print('MAG1–MAG3 — BIVARIATE SIGNAL TESTS')
    print('='*70)
    results = {}

    # MAG1: Consensus vs magnitude
    print('\n  MAG1: Consensus R vs Magnitude')
    rows1 = []
    for feat in ['R_near','R_far','delta_R','rho_R']:
        sub = df[['magnitude',feat]].dropna()
        if len(sub) < 10: continue
        sp,pp = stats.spearmanr(sub['magnitude'],sub[feat])
        pe,_  = stats.pearsonr(sub['magnitude'],sub[feat])
        sig = '**' if pp<0.01 else '*' if pp<0.05 else ''
        print(f'    {feat:<20} Sp={sp:+.4f}  Pe={pe:+.4f}  p={pp:.4f} {sig}')
        rows1.append({'feature':feat,'spearman_rho':round(sp,4),
                      'pearson_r':round(pe,4),'p':round(pp,4),
                      'significant':bool(pp<0.05)})
    pd.DataFrame(rows1).to_csv(DBG/'mag1_consensus_vs_magnitude.csv',index=False)
    results['mag1'] = rows1

    # MAG2: Spread reduction vs magnitude
    print('\n  MAG2: Spread Reduction vs Magnitude')
    rows2 = []
    for feat in ['delta_spread','spread_near','spread_far','delta_cv']:
        sub = df[['magnitude',feat]].dropna()
        if len(sub) < 10: continue
        sp,pp = stats.spearmanr(sub['magnitude'],sub[feat])
        sig = '**' if pp<0.01 else '*' if pp<0.05 else ''
        print(f'    {feat:<20} Sp={sp:+.4f}  p={pp:.4f} {sig}')
        rows2.append({'feature':feat,'spearman_rho':round(sp,4),'p':round(pp,4),
                      'significant':bool(pp<0.05)})
    pd.DataFrame(rows2).to_csv(DBG/'mag2_spread_reduction.csv',index=False)
    results['mag2'] = rows2

    # MAG3: Azimuth confidence vs magnitude (stratified)
    print('\n  MAG3: Azimuth Confidence by Magnitude Bin')
    rows3 = []
    mag_bins = [(0,4.5,'<4.5'),(4.5,5.0,'4.5-5.0'),
                (5.0,5.5,'5.0-5.5'),(5.5,6.0,'5.5-6.0'),(6.0,9.0,'6.0+')]
    for mlo,mhi,label in mag_bins:
        sub = df[(df['magnitude']>=mlo)&(df['magnitude']<mhi)]
        if len(sub) < 3: continue
        print(f'    {label:<10} n={len(sub):>4}  R_near={sub["R_near"].mean():.4f}  '
              f'delta_R={sub["delta_R"].mean():+.5f}  '
              f'spread_near={sub["spread_near"].mean():.2f}°')
        rows3.append({'mag_bin':label,'n':len(sub),
                      'mean_R_near':round(sub['R_near'].mean(),5),
                      'mean_delta_R':round(sub['delta_R'].mean(),6),
                      'mean_spread_near':round(sub['spread_near'].mean(),3)})
    pd.DataFrame(rows3).to_csv(DBG/'mag3_azimuth_confidence.csv',index=False)
    results['mag3'] = rows3

    # Quick signal check
    any_sig = any(r['significant'] for r in rows1+rows2)
    print(f'\n  MAG1-3 any significant: {any_sig}')
    return results


# =============================================================================
# MAG4+MAG7: Multi-feature magnitude regression (MOST IMPORTANT)
# =============================================================================

def run_mag4_mag7(df):
    print('\n' + '='*70)
    print('MAG4+MAG7 — MULTI-FEATURE MAGNITUDE REGRESSION')
    print('='*70)

    FEATS = ['R_near','R_far','delta_R','rho_R','spread_near','spread_far',
             'delta_spread','ce_near','cv_near','delta_cv',
             'prior_alignment_mean','depth','is_shallow']

    results = {}

    for label, mask in [('all', pd.Series([True]*len(df), index=df.index)),
                         ('shallow', df['depth'] < 50)]:
        sub = df[mask][FEATS + ['magnitude']].dropna()
        if len(sub) < 15:
            print(f'  {label.upper()}: insufficient data (n={len(sub)})')
            continue

        X = sub[FEATS].values
        y = sub['magnitude'].values
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        n = len(sub)

        print(f'\n  {label.upper()} (n={n}):')

        # Elastic Net
        en = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
        cv_en = cross_val_score(en, Xs, y, cv=min(5,n//3),
                                scoring='r2', error_score='raise')
        r2_en = float(np.mean(cv_en))

        # Random Forest
        rf = RandomForestRegressor(n_estimators=200, random_state=42)
        cv_rf = cross_val_score(rf, Xs, y, cv=min(5,n//3), scoring='r2')
        r2_rf = float(np.mean(cv_rf))
        rf.fit(Xs, y)
        ypred_rf = rf.predict(Xs)
        mae_rf = float(np.mean(np.abs(ypred_rf - y)))
        rmse_rf = float(np.sqrt(np.mean((ypred_rf - y)**2)))

        # Feature importances
        perm_imp = sorted(zip(FEATS, rf.feature_importances_),
                          key=lambda x: -x[1])

        print(f'    ElasticNet  CV-R² = {r2_en:.4f}')
        print(f'    RF          CV-R² = {r2_rf:.4f}')
        print(f'    RF train    MAE   = {mae_rf:.4f}  RMSE = {rmse_rf:.4f}')
        print(f'\n    Feature importance (RF):')
        for feat, imp in perm_imp[:5]:
            print(f'      {feat:<28} {imp:.4f}')

        # Decision
        best_r2 = max(r2_en, r2_rf)
        if best_r2 < 0.05:    verdict = 'NO_MAGNITUDE_SIGNAL'
        elif best_r2 < 0.20:  verdict = 'WEAK_SIGNAL'
        elif best_r2 < 0.40:  verdict = 'MODERATE_SIGNAL'
        else:                  verdict = 'STRONG_SIGNAL'

        print(f'\n    VERDICT ({label}): {verdict} (best R²={best_r2:.4f})')
        results[label] = {
            'n': n, 'r2_en': round(r2_en,4), 'r2_rf': round(r2_rf,4),
            'mae_rf': round(mae_rf,4), 'rmse_rf': round(rmse_rf,4),
            'best_r2': round(best_r2,4),
            'verdict': verdict,
            'top_feature': perm_imp[0][0] if perm_imp else 'N/A',
        }

        key = 'mag4' if label == 'all' else 'mag7'
        rows = [{'label':label,'model':'ElasticNet','cv_r2':round(r2_en,4)},
                {'label':label,'model':'RandomForest','cv_r2':round(r2_rf,4),
                 'mae':round(mae_rf,4),'rmse':round(rmse_rf,4)}]
        imp_rows = [{'label':label,'feature':f,'importance':round(v,4)}
                    for f,v in perm_imp]
        fname = f'{key}_regression_results.csv'
        fname_imp = f'mag9_feature_importance_{label}.csv'
        pd.DataFrame(rows+imp_rows).to_csv(DBG/fname, index=False)
        pd.DataFrame(imp_rows).to_csv(DBG/fname_imp, index=False)

    return results

# =============================================================================
# MAG5: Ordinal classification
# =============================================================================

def run_mag5(df):
    print('\n' + '='*70)
    print('MAG5 — ORDINAL MAGNITUDE CLASSIFICATION')
    print('='*70)

    FEATS = ['R_near','delta_R','rho_R','spread_near','delta_spread',
             'ce_near','delta_cv','prior_alignment_mean','depth','is_shallow']

    # Classes: 0=M<5, 1=5<=M<6, 2=M>=6
    sub = df[FEATS + ['magnitude']].dropna()
    y = pd.cut(sub['magnitude'],
               bins=[-np.inf, 5.0, 6.0, np.inf],
               labels=[0,1,2]).astype(int).values
    X = sub[FEATS].values
    sc = StandardScaler(); Xs = sc.fit_transform(X)

    counts = pd.Series(y).value_counts().sort_index()
    print(f'  Class distribution: {dict(counts)}')

    if counts.min() < 3:
        print('  [SKIP] Too few samples in minority class')
        return {'status':'SKIPPED'}

    cv = StratifiedKFold(n_splits=min(5,counts.min()), shuffle=True, random_state=42)

    rf_clf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                     random_state=42)
    ba_scores = cross_val_score(rf_clf, Xs, y, cv=cv, scoring='balanced_accuracy')
    f1_scores = cross_val_score(rf_clf, Xs, y, cv=cv, scoring='f1_macro')
    ba_mean = float(np.mean(ba_scores))
    f1_mean = float(np.mean(f1_scores))

    # Baseline (random)
    baseline_ba = 1.0 / len(counts)

    print(f'\n  RF Balanced Accuracy: {ba_mean:.4f}  (baseline={baseline_ba:.4f})')
    print(f'  RF Macro F1:          {f1_mean:.4f}')

    if ba_mean > baseline_ba + 0.10:
        verdict = 'CLASSIFICATION_SIGNAL_PRESENT'
    elif ba_mean > baseline_ba + 0.03:
        verdict = 'WEAK_CLASSIFICATION_SIGNAL'
    else:
        verdict = 'NO_CLASSIFICATION_SIGNAL'

    print(f'  MAG5_VERDICT: {verdict}')

    rows = [{'model':'RandomForest','balanced_accuracy':round(ba_mean,4),
             'f1_macro':round(f1_mean,4),'baseline_ba':round(baseline_ba,4),
             'verdict':verdict}]
    pd.DataFrame(rows).to_csv(DBG/'mag5_ordinal_results.csv', index=False)
    return {'ba':ba_mean,'f1':f1_mean,'verdict':verdict}


# =============================================================================
# MAG8: Consensus dynamics vs magnitude
# =============================================================================

def run_mag8(df):
    print('\n' + '='*70)
    print('MAG8 — CONSENSUS DYNAMICS vs MAGNITUDE')
    print('='*70)

    sub = df[['magnitude','rho_R','delta_R','depth']].dropna()
    print(f'  N events with rho_R: {len(sub)}')

    sp, pp = stats.spearmanr(sub['magnitude'], sub['rho_R'])
    pe, _  = stats.pearsonr(sub['magnitude'],  sub['rho_R'])
    print(f'  Magnitude vs rho_R: Sp={sp:+.4f}  Pe={pe:+.4f}  p={pp:.4f}')

    # Shallow only
    sh = sub[sub['depth'] < 50]
    if len(sh) >= 10:
        sp_sh, pp_sh = stats.spearmanr(sh['magnitude'], sh['rho_R'])
        print(f'  Shallow only:       Sp={sp_sh:+.4f}  p={pp_sh:.4f}  n={len(sh)}')
    else:
        sp_sh, pp_sh = np.nan, np.nan

    # Magnitude bins
    print(f'\n  Consensus trend by magnitude bin:')
    for mlo, mhi, label in [(0,5,'M<5'),(5,5.5,'M5-5.5'),
                              (5.5,6,'M5.5-6'),(6,9,'M6+')]:
        s = sub[(sub['magnitude']>=mlo)&(sub['magnitude']<mhi)]
        if len(s) < 3: continue
        pos = (s['rho_R']>0).sum()
        print(f'    {label:<10} n={len(s):>4}  '
              f'mean_rho={s["rho_R"].mean():+.4f}  '
              f'positive={pos}/{len(s)} ({pos/len(s)*100:.0f}%)')

    rows = [{'spearman_rho_all':round(sp,4),'p_all':round(pp,4),
             'spearman_rho_shallow':round(sp_sh,4) if not np.isnan(sp_sh) else None,
             'p_shallow':round(pp_sh,4) if not np.isnan(pp_sh) else None}]
    pd.DataFrame(rows).to_csv(DBG/'mag8_consensus_dynamics.csv', index=False)
    return {'sp':sp,'pp':pp,'verdict':'SIG' if pp<0.05 else 'NS'}


# =============================================================================
# MAG10: Final verdict + report
# =============================================================================

def run_mag10(mag4_res, mag5_res, mag8_res, mag1_res):
    print('\n' + '='*70)
    print('MAG10 — FINAL VERDICT')
    print('='*70)

    # Collect all r2 values
    all_r2 = [v['best_r2'] for v in mag4_res.values() if 'best_r2' in v]
    best_r2 = max(all_r2) if all_r2 else 0.0

    all_ba  = mag5_res.get('ba', 0.0)
    mag8_sig = mag8_res.get('verdict') == 'SIG'
    mag1_any = any(r.get('significant',False) for r in mag1_res)

    # Decision
    if best_r2 >= 0.20 or all_ba > 0.45:
        q1 = 'YES'; retraining = 'RECOMMENDED'
    elif best_r2 >= 0.05 or mag8_sig:
        q1 = 'WEAK'; retraining = 'POSSIBLY_USEFUL'
    else:
        q1 = 'NO';   retraining = 'NOT_RECOMMENDED'

    top_feat = mag4_res.get('all',{}).get('top_feature','N/A')
    top_feat_sh = mag4_res.get('shallow',{}).get('top_feature','N/A')

    print(f'\n  Q1 Magnitude information present:  {q1}')
    print(f'  Q2 Top feature (all):              {top_feat}')
    print(f'  Q2 Top feature (shallow):          {top_feat_sh}')
    print(f'  Q3 Retraining justified:           {retraining}')
    print(f'  Best CV R²:                        {best_r2:.4f}')
    print(f'  Best Balanced Accuracy:            {all_ba:.4f}')
    print(f'  MAG8 (consensus vs mag) sig:       {mag8_sig}')

    mag4_all_v = mag4_res.get('all',{}).get('verdict','N/A')
    mag4_sh_v  = mag4_res.get('shallow',{}).get('verdict','N/A')
    mag4_all_r = mag4_res.get('all',{}).get('r2_rf',0)
    mag4_sh_r  = mag4_res.get('shallow',{}).get('r2_rf',0)

    report = f"""# MAGNITUDE_INFORMATION_REPORT.md

**Date:** {datetime.datetime.now(datetime.timezone.utc).isoformat()[:10]}
**Status:** Core discovery — no retraining performed

## Final Verdict

```
Q1 MAGNITUDE_INFORMATION_PRESENT = {q1}
Q2 PRIMARY_INFORMATION_SOURCE    = {top_feat}
Q3 RETRAINING_JUSTIFIED          = {retraining}
Q4 BEST_CV_R2                    = {best_r2:.4f}
Q4 BEST_BALANCED_ACCURACY        = {all_ba:.4f}
```

## Phase Results Summary

| Phase | Result | Key Statistic |
|-------|--------|---------------|
| MAG1 | Consensus vs magnitude | {'Significant' if mag1_any else 'Not significant'} |
| MAG4 all events | Regression | R²={mag4_all_r:.4f} → {mag4_all_v} |
| MAG4 shallow | Regression | R²={mag4_sh_r:.4f} → {mag4_sh_v} |
| MAG5 | Classification | Balanced Acc={all_ba:.4f} |
| MAG8 | Consensus dynamics | {'Significant' if mag8_sig else 'Not significant'} |

## Scientific Interpretation

{"**Magnitude information is present** in the geomagnetic network features. Retraining the magnitude head is scientifically justified." if q1 == "YES" else
 "**Weak magnitude information** detected. Retraining may help but expected gains are modest." if q1 == "WEAK" else
 "**Magnitude information is not detectable** from the current feature set derived from geomagnetic consensus, spread, and azimuth metrics. Retraining the magnitude head is not recommended at this time. Focus should remain on Detection, Azimuth, Consensus Dynamics, and 2027 Replication."}

## Recommendation

```
MAGNITUDE_BRANCH_WORTH_CONTINUING = {"YES" if q1 in ("YES","WEAK") else "NO"}
FOCUS_FUTURE_WORK_ON = {"Magnitude retraining + feature engineering" if q1 == "YES" else
                        "Detection, Azimuth, Consensus, 2027 Replication"}
```
"""
    (DBG/'MAGNITUDE_INFORMATION_REPORT.md').write_text(report, encoding='utf-8')
    print(f'\n  Saved: MAGNITUDE_INFORMATION_REPORT.md')

    result = {'Q1':q1,'Q2_top':top_feat,'Q2_shallow':top_feat_sh,
              'Q3':retraining,'best_r2':round(best_r2,4),'best_ba':round(all_ba,4),
              'MAGNITUDE_BRANCH_WORTH_CONTINUING': q1 in ('YES','WEAK')}
    json.dump(result, open(DBG/'mag10_final_verdict.json','w'), indent=2)
    return result


# =============================================================================
# Main
# =============================================================================

def main():
    df = build_mag_dataset()
    mag1_res = run_mag1_mag3(df)
    mag4_res = run_mag4_mag7(df)
    mag5_res = run_mag5(df)
    mag8_res = run_mag8(df)
    verdict  = run_mag10(mag4_res, mag5_res, mag8_res,
                          mag1_res.get('mag1',[]))

    print('\n' + '='*70)
    print('  MAG0–MAG10 COMPLETE')
    print('='*70)
    print(f'\n  MAGNITUDE_INFORMATION_PRESENT = {verdict["Q1"]}')
    print(f'  PRIMARY_INFO_SOURCE           = {verdict["Q2_top"]}')
    print(f'  RETRAINING_JUSTIFIED          = {verdict["Q3"]}')
    print(f'  BEST_CV_R2                    = {verdict["best_r2"]:.4f}')
    print(f'  WORTH_CONTINUING              = {verdict["MAGNITUDE_BRANCH_WORTH_CONTINUING"]}')
    print('='*70)


if __name__ == '__main__':
    main()
