#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 RESIDUALIZER
==================
Compute per-station residuals from ULF energy and space weather features.

Inputs:
  - swa_ulf_energy_dataset.csv (per-station per-day ULF energy)
  - Space weather features via mag_swa_v2 functions

Outputs:
  - ulf1_station_residuals.csv  (full station-day residuals)
  - ulf1_residual_light.csv     (minimal for window loader)
  - ulf1_model_params.json      (per-station fit metadata)
"""

import sys, json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BASE = Path('D:/multi/scalogramv3')
sys.path.insert(0, str(BASE / 'intial'))
# Reuse SWA v2 feature builders (defined at module level — importable)
from mag_swa_v2 import load_kp_3hourly, load_dst, try_fetch_ae_symh, build_features_v2

OUT = BASE / 'debug' / 'mag_v2b_swa'
ULF1_OUT = OUT / 'ulf1'
ULF1_OUT.mkdir(parents=True, exist_ok=True)

AURORAL = {'TRT', 'KPY', 'SKB'}
MID_LAT = [s for s in ['SKB','TRT','SRG','KPY','GTO','ALR','SCN'] if s not in AURORAL]


def load_ulf_energy():
    f = OUT / 'swa_ulf_energy_dataset.csv'
    if not f.exists():
        raise FileNotFoundError(f'{f} missing — run mag_swa_v2.py first')
    df = pd.read_csv(f)
    df['date'] = df['date'].astype(str)
    print(f'  ULF energy: {len(df)} records, {df["station"].nunique()} stations')
    return df


def build_sw():
    kp = load_kp_3hourly()
    dst = load_dst()
    ae, symh = try_fetch_ae_symh()
    sw, ae_ok, symh_ok = build_features_v2(kp, dst, ae, symh)
    sw['date'] = sw['date'].astype(str)
    print(f'  SW features: {len([c for c in sw.columns if c!="date"])} dims, AE={ae_ok} SYM-H={symh_ok}')
    return sw


def per_station_fit(df_e, sw, station):
    """Fit OLS per station, return (results_df, meta_dict)."""
    sdf = df_e[df_e['station'] == station].copy()
    m = sdf.merge(sw, on='date', how='inner').sort_values('date')
    if len(m) < 10:
        return None, {'error': f'samples={len(m)} < 10'}

    feats = [c for c in sw.columns if c != 'date']
    feats = [c for c in feats if m[c].notna().sum() > len(m) * 0.5]
    # Cap features: need at least 3x samples per feature for stable OLS
    max_feats = max(3, len(m) // 3)
    if len(feats) > max_feats:
        feats = feats[:max_feats]
    if len(feats) < 3:
        return None, {'error': f'features={len(feats)} < 3'}

    X = m[feats].fillna(0).values
    y = m['energy_total'].values.astype(float)
    dates = m['date'].values

    # Temporal 70/30 split — anti look-ahead
    split = max(10, int(len(m) * 0.7))
    if split >= len(m):
        split = max(5, len(m) // 2)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LinearRegression().fit(Xs[:split], y[:split])
    y_pred = model.predict(Xs)
    residual = y - y_pred
    d_pct = np.where(y != 0, residual / y * 100, 0)

    # Leakage check: residual vs Kp
    rk = 0.0
    if 'kp_mean' in m.columns:
        kv = m['kp_mean'].values[:len(residual)]
        valid = ~(np.isnan(residual) | np.isnan(kv))
        if valid.sum() > 3:
            rk = float(f'{stats.spearmanr(residual[valid], kv[valid])[0]:.4f}')

    res_df = pd.DataFrame({
        'date': dates, 'station': station,
        'energy_total': y, 'energy_pred': y_pred,
        'residual': residual, 'residual_pct': d_pct,
    })
    return res_df, {'rho_kp': rk, 'n_train': split, 'n_total': len(m), 'r2': float(f'{model.score(Xs, y):.4f}')}


def main():
    print('='*70)
    print('  ULF1 RESIDUALIZER')
    print('='*70)

    df_e = load_ulf_energy()
    sw = build_sw()

    parts, meta = [], {}
    for s in sorted(df_e['station'].unique()):
        res, info = per_station_fit(df_e, sw, s)
        if res is not None:
            parts.append(res)
            meta[s] = info
            print(f'  {s}: {len(res)}d, rho_Kp={info["rho_kp"]}, R2={info["r2"]}')
        else:
            meta[s] = info
            print(f'  {s}: SKIP — {info["error"]}')

    df_r = pd.concat(parts, ignore_index=True)
    df_r.to_csv(ULF1_OUT / 'ulf1_station_residuals.csv', index=False)
    df_r[['date','station','energy_total','residual','residual_pct']].to_csv(
        ULF1_OUT / 'ulf1_residual_light.csv', index=False)
    json.dump(meta, open(ULF1_OUT / 'ulf1_model_params.json', 'w'), indent=2)

    print(f'\n  Total: {len(df_r)} station-day residual records')

    # Leakage audit — mid-lat residual vs Kp
    mid = df_r[df_r['station'].isin(MID_LAT)]
    if len(mid) > 10:
        kp = sw[['date','kp_mean']].drop_duplicates()
        ck = mid.merge(kp, on='date', how='left')
        valid = ~(ck['residual'].isna() | ck['kp_mean'].isna())
        rk_all, _ = stats.spearmanr(ck.loc[valid, 'residual'], ck.loc[valid, 'kp_mean'])
        print(f'  Mid-lat residual–Kp Spearman r = {rk_all:.4f}  [target: |r|<0.10]')
        print(f'  LEAKAGE: {"PASS" if abs(rk_all) < 0.10 else "WARN"}')

    print('\n  ULF1 RESIDUALIZER DONE')
    print('='*70)


if __name__ == '__main__':
    main()
