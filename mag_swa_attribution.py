# -*- coding: utf-8 -*-
"""
SWA1–SWA3 — Space Weather Attribution Audit (Raw Waveform)
===========================================================
SWA1: Benchmark attribution (OLS vs RF vs XGBoost)
SWA2: Residual stability audit (rho + Mutual Information)
SWA3: Station-wise residual audit

Input: Kp/Dst from local files + live raw H/D/Z from server
Uses PRO-ECV chronological split (NO random shuffle)
"""

import sys, json, datetime, warnings, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt
from datetime import timedelta
import h5py

sys.path.insert(0, str(Path('D:/multi/scalogramv3/intial')))

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
OUT  = DBG / 'mag_v2b_swa'
OUT.mkdir(exist_ok=True)

print('='*70)
print('  SWA1–SWA3 — SPACE WEATHER ATTRIBUTION AUDIT (RAW WAVEFORM)')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print('  CHRONOLOGICAL SPLIT ONLY | NO RANDOM SHUFFLE')
print('='*70)

STATIONS_AVAILABLE = [
    'GTO','ALR','CLP','SCN','MLB','SBG','YOG','LWK','SMG',
    'SKB','TRT','PLU','KPY','LPS','SRG','LUT','SMI','TNT'
]

# Stations to probe for SWA (select geographically diverse subset)
SWA_STATIONS = ['GTO','SKB','TRT','SRG','KPY','ALR','SCN']

# =============================================================================
# Data acquisition functions
# =============================================================================

def load_kp_dst():
    """Load Kp and Dst, build lag feature bank."""
    kp_raw = pd.read_csv(BASE/'kp_index_2018_2026.csv')
    kp_raw['dt']   = pd.to_datetime(kp_raw['Date_Time_UTC'], utc=True)
    kp_raw['date'] = kp_raw['dt'].dt.strftime('%Y%m%d')
    kp_d = kp_raw.groupby('date')['Kp_Index'].agg(
        kp_mean='mean', kp_max='max', kp_std='std').reset_index()

    dst_dir = BASE / '2026' / 'kp_index'
    dst_rows = []
    for f in sorted(dst_dir.glob('dst_index_*.csv')):
        try:
            df = pd.read_csv(f)
            df['dt']   = pd.to_datetime(df['timestamp'], unit='s', utc=True)
            df['date'] = df['dt'].dt.strftime('%Y%m%d')
            dst_rows.append(df.groupby('date')['dst_value'].agg(
                dst_mean='mean', dst_min='min', dst_std='std').reset_index())
        except Exception:
            continue

    dst_d = pd.concat(dst_rows).groupby('date').agg(
        dst_mean=('dst_mean','mean'), dst_min=('dst_min','min'),
        dst_std=('dst_std','mean')).reset_index() if dst_rows else pd.DataFrame()

    # Merge
    sw = kp_d.copy()
    if not dst_d.empty:
        sw = sw.merge(dst_d, on='date', how='left')
    sw = sw.sort_values('date').reset_index(drop=True)

    # Build lag feature bank
    for lag in [1, 2, 3, 5, 7]:
        sw[f'kp_lag{lag}'] = sw['kp_mean'].shift(lag)
    sw['kp_mean_3d']  = sw['kp_mean'].rolling(3, min_periods=1).mean()
    sw['kp_max_7d']   = sw['kp_max'].rolling(7, min_periods=1).max()
    sw['kp_std_7d']   = sw['kp_mean'].rolling(7, min_periods=1).std()
    sw['kp_trend_3d'] = sw['kp_mean'] - sw['kp_mean'].shift(3)

    if 'dst_mean' in sw.columns:
        for lag in [1, 2, 3]:
            sw[f'dst_lag{lag}'] = sw['dst_mean'].shift(lag)
        sw['dst_mean_3d'] = sw['dst_mean'].rolling(3, min_periods=1).mean()
        sw['dst_min_7d']  = sw['dst_min'].rolling(7, min_periods=1).min()

    # Storm phase classification
    if 'dst_mean' in sw.columns:
        dst = sw['dst_mean'].fillna(0)
        slope = dst.diff()
        sw['storm_phase'] = 0  # QUIET
        sw.loc[dst < -30, 'storm_phase'] = 1  # MAIN
        sw.loc[(dst < -10) & (dst >= -30), 'storm_phase'] = 2  # INITIAL
        sw.loc[(dst.shift(1) < -30) & (dst >= -30), 'storm_phase'] = 3  # RECOVERY

    print(f'  Space weather data: {len(sw)} days')
    print(f'  Lag features built: {[c for c in sw.columns if "lag" in c or "7d" in c or "3d" in c]}')
    return sw


def fetch_station_daily_energy(station_list, date_range_start, date_range_end,
                                band_hz=(0.001, 0.1)):
    """
    Fetch raw waveforms from server, compute ULF band energy per day.
    band_hz: (low, high) frequency band for Butterworth bandpass filter.
    Returns: DataFrame with date, station, energy columns.
    """
    from geomagnetic_fetcher import GeomagneticDataFetcher

    rows = []
    start = datetime.datetime.strptime(date_range_start, '%Y%m%d').date()
    end   = datetime.datetime.strptime(date_range_end,   '%Y%m%d').date()
    n_days = (end - start).days + 1

    # Butterworth bandpass at 1 Hz sampling
    fs = 1.0
    nyq = fs/2
    lo  = max(0.0005, band_hz[0]/nyq)
    hi  = min(0.999,  band_hz[1]/nyq)
    b, a = butter(4, [lo, hi], btype='band')

    print(f'  Fetching {len(station_list)} stations × {n_days} days...')

    with GeomagneticDataFetcher() as fetcher:
        for stn in station_list:
            cur = start
            stn_ok = 0
            while cur <= end:
                date_str = cur.strftime('%Y-%m-%d')
                try:
                    d = fetcher.fetch_data(date_str, stn)
                    if d and d['stats']['valid_samples'] >= 43200:  # ≥50% valid
                        H = d['Hcomp']; D = d['Dcomp']; Z = d['Zcomp']

                        # Replace NaN with interpolated
                        for arr in [H, D, Z]:
                            mask = np.isnan(arr)
                            if mask.any():
                                idx = np.where(~mask)[0]
                                if len(idx) > 2:
                                    arr[mask] = np.interp(np.where(mask)[0], idx, arr[idx])
                                else:
                                    arr[mask] = 0.0

                        # Bandpass filter
                        try:
                            Hf = filtfilt(b, a, H)
                            Df = filtfilt(b, a, D)
                            Zf = filtfilt(b, a, Z)
                        except Exception:
                            Hf, Df, Zf = H, D, Z

                        # Energy = sum of squared amplitudes
                        energy_H = float(np.mean(Hf**2))
                        energy_D = float(np.mean(Df**2))
                        energy_Z = float(np.mean(Zf**2))
                        energy_total = energy_H + energy_D + energy_Z

                        rows.append({
                            'date':     cur.strftime('%Y%m%d'),
                            'station':  stn,
                            'energy_H': round(energy_H, 4),
                            'energy_D': round(energy_D, 4),
                            'energy_Z': round(energy_Z, 4),
                            'energy_total': round(energy_total, 4),
                            'coverage': round(d['stats']['coverage'], 1),
                            'h_mean':   round(d['stats']['h_mean'],1) if d['stats']['h_mean'] else None,
                        })
                        stn_ok += 1
                except Exception:
                    pass
                cur += timedelta(days=1)
            print(f'    {stn}: {stn_ok}/{n_days} days fetched')

    df = pd.DataFrame(rows)
    print(f'  Total records: {len(df)}')
    return df

# =============================================================================
# SWA1: Benchmark attribution — OLS vs RF vs XGBoost
# CHRONOLOGICAL SPLIT: train first 70%, test last 30%
# =============================================================================

def run_swa1(df_energy, sw):
    print('\n' + '='*70)
    print('SWA1 — STORM ATTRIBUTION BENCHMARK (OLS / RF / XGBoost)')
    print('PRO-ECV: train=first 70%, test=last 30%, NO random split')
    print('='*70)

    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler

    # Merge energy with space weather
    df = df_energy.merge(sw, on='date', how='inner')
    df = df.sort_values('date').reset_index(drop=True)

    # Aggregate to network mean per day
    net = df.groupby('date')['energy_total'].mean().reset_index()
    net = net.merge(sw, on='date', how='inner').sort_values('date').reset_index(drop=True)

    SW_FEATS = [c for c in sw.columns if c != 'date' and net[c].notna().sum() > 10]
    target   = 'energy_total'

    sub = net[SW_FEATS + [target]].dropna()
    n   = len(sub)
    if n < 20:
        print(f'  Insufficient data (n={n}). Skipping SWA1.')
        return None

    # CHRONOLOGICAL split
    split = int(n * 0.70)
    X_tr, y_tr = sub[SW_FEATS].iloc[:split].values, sub[target].iloc[:split].values
    X_te, y_te = sub[SW_FEATS].iloc[split:].values,  sub[target].iloc[split:].values

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s  = sc.transform(X_te)

    results = {}
    for name, model in [
        ('OLS',        LinearRegression()),
        ('RF',         RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)),
        ('XGBoost',    GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                  learning_rate=0.05, subsample=0.8, random_state=42)),
    ]:
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_te_s)
        ss_res = np.sum((y_te - y_pred)**2)
        ss_tot = np.sum((y_te - y_te.mean())**2)
        r2   = 1 - ss_res/(ss_tot+1e-10)
        mae  = float(np.mean(np.abs(y_pred - y_te)))
        print(f'  {name:<12}: R²={r2:.4f}  MAE={mae:.4f}  (nonlinear={name != "OLS"})')
        results[name] = {'r2': round(r2,4), 'mae': round(mae,4)}

    # Interpretation
    ols_r2  = results['OLS']['r2']
    rf_r2   = results['RF']['r2']
    gain    = rf_r2 - ols_r2
    print(f'\n  Nonlinearity gain (RF-OLS): {gain:+.4f}')
    if gain > 0.10:
        print('  → Significant nonlinear component — XGBoost recommended for residualization')
        best_model = 'XGBoost'
    elif gain > 0.03:
        print('  → Moderate nonlinearity — RF acceptable')
        best_model = 'RF'
    else:
        print('  → Linear relationship dominates — OLS sufficient')
        best_model = 'OLS'

    best_r2 = max(v['r2'] for v in results.values())
    if best_r2 > 0.70:
        swa1_verdict = 'STORM_DOMINATED'
    elif best_r2 > 0.30:
        swa1_verdict = 'MIXED_REGIME'
    else:
        swa1_verdict = 'LITHOSPHERIC_CONTENT_PLAUSIBLE'

    print(f'  SWA1_VERDICT = {swa1_verdict}  (best R²={best_r2:.4f})')

    results['best_model']   = best_model
    results['best_r2']      = round(best_r2,4)
    results['swa1_verdict'] = swa1_verdict
    results['n_train']      = split
    results['n_test']       = n - split

    pd.DataFrame([{'model':k,**v} for k,v in results.items()
                  if isinstance(v,dict)]).to_csv(OUT/'swa1_benchmark.csv', index=False)
    return results


# =============================================================================
# SWA2: Residual stability — rho + Mutual Information
# =============================================================================

def run_swa2(df_energy, sw, best_model_name):
    print('\n' + '='*70)
    print('SWA2 — RESIDUAL STABILITY AUDIT (rho + MI)')
    print('='*70)

    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    df = df_energy.merge(sw, on='date', how='inner').sort_values('date').reset_index(drop=True)
    net = df.groupby('date')['energy_total'].mean().reset_index()
    net = net.merge(sw, on='date', how='inner').sort_values('date').reset_index(drop=True)

    SW_FEATS = [c for c in sw.columns if c != 'date' and net[c].notna().sum() > 10]
    sub = net[SW_FEATS + ['energy_total']].dropna()
    n = len(sub); split = int(n*0.70)

    sc = StandardScaler()
    Xs = sc.fit_transform(sub[SW_FEATS].values)

    model_map = {
        'OLS': LinearRegression(),
        'RF':  RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
        'XGBoost': GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                               learning_rate=0.05, random_state=42),
    }
    model = model_map.get(best_model_name, GradientBoostingRegressor(n_estimators=100,
                           max_depth=3, learning_rate=0.05, random_state=42))
    model.fit(Xs[:split], sub['energy_total'].values[:split])
    net['storm_pred'] = model.predict(Xs)
    net['residual']   = net['energy_total'] - net['storm_pred']

    # rho audit
    print(f'\n  Decorrelation audit:')
    print(f'  {"Index":<20} {"rho":>8} {"p":>8} {"PASS (<0.10)"}')
    print('  ' + '-'*48)
    audit_results = {}
    indices = {c:net[c] for c in ['kp_mean','dst_mean'] if c in net.columns}
    for idx_name, idx_vals in indices.items():
        valid = pd.concat([net['residual'], idx_vals], axis=1).dropna()
        rho, p = stats.spearmanr(valid.iloc[:,0], valid.iloc[:,1])
        passed = abs(rho) < 0.10
        sym = '✓' if passed else '✗'
        print(f'  {idx_name:<20} {rho:>+8.4f} {p:>8.4f} {sym}')
        audit_results[idx_name] = {'rho':round(float(rho),4),'p':round(float(p),4),'pass':bool(passed)}

    # Mutual information (binned)
    def mi_binned(x, y, bins=20):
        eps = 1e-10
        xb = pd.cut(x, bins=bins, labels=False)
        yb = pd.cut(y, bins=bins, labels=False)
        joint_hist = np.zeros((bins, bins))
        for xi, yi in zip(xb.values, yb.values):
            if pd.notna(xi) and pd.notna(yi):
                joint_hist[int(xi), int(yi)] += 1
        joint_hist += eps; joint_hist /= joint_hist.sum()
        px = joint_hist.sum(axis=1, keepdims=True)
        py = joint_hist.sum(axis=0, keepdims=True)
        mi = float(np.sum(joint_hist * np.log2(joint_hist / (px*py+eps))))
        return max(0.0, mi)

    print(f'\n  Mutual Information audit (target: MI < 0.05 bits):')
    mi_results = {}
    for idx_name, idx_vals in indices.items():
        valid = pd.concat([net['residual'], idx_vals], axis=1).dropna()
        mi = mi_binned(valid.iloc[:,0].values, valid.iloc[:,1].values)
        passed = mi < 0.05
        sym = '✓' if passed else '✗'
        print(f'  MI(residual, {idx_name}): {mi:.4f} bits  {sym}')
        mi_results[idx_name] = {'mi':round(mi,4),'pass':bool(passed)}

    all_rho_pass = all(v['pass'] for v in audit_results.values())
    all_mi_pass  = all(v['pass'] for v in mi_results.values())
    swa2_pass = all_rho_pass and all_mi_pass

    print(f'\n  SWA2_PASS = {swa2_pass}')
    if not swa2_pass:
        print('  WARNING: Residual still correlated with space weather')
        print('  Recommendation: Add AE, SYM-H indices to improve removal')

    net[['date','residual','storm_pred','energy_total']].to_csv(
        OUT/'swa2_residual_dataset.csv', index=False)

    result = {'swa2_pass': swa2_pass, 'rho_audit': audit_results,
              'mi_audit': mi_results, 'n_days': len(net)}
    json.dump(result, open(OUT/'swa2_results.json','w'), indent=2)
    return result, net


# =============================================================================
# SWA3: Station-wise residual audit
# PASS: 95% of stations |rho| < 0.10
# =============================================================================

def run_swa3(df_energy, sw, best_model_name):
    print('\n' + '='*70)
    print('SWA3 — STATION-WISE RESIDUAL AUDIT')
    print('PASS: 95% of stations |rho(residual, Kp)| < 0.10')
    print('='*70)

    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    SW_FEATS = [c for c in sw.columns if c != 'date' and not c.startswith('storm')]
    rows = []

    for stn in df_energy['station'].unique():
        stn_df = df_energy[df_energy['station']==stn].merge(sw,on='date',how='inner')
        stn_df = stn_df.sort_values('date').reset_index(drop=True)
        valid_feats = [f for f in SW_FEATS if f in stn_df.columns and stn_df[f].notna().sum() > 5]
        sub = stn_df[valid_feats + ['energy_total']].dropna()
        if len(sub) < 15: continue
        n = len(sub); split = int(n*0.70)

        sc = StandardScaler()
        Xs = sc.fit_transform(sub[valid_feats].values)
        m = LinearRegression().fit(Xs[:split], sub['energy_total'].values[:split])
        residual = sub['energy_total'].values - m.predict(Xs)

        rho_kp, p_kp = stats.spearmanr(residual,
            stn_df['kp_mean'].values[:len(residual)]) if 'kp_mean' in stn_df.columns else (0,1)
        rho_dst, _ = stats.spearmanr(residual,
            stn_df['dst_mean'].values[:len(residual)]) if 'dst_mean' in stn_df.columns else (0,1)

        pass_kp  = abs(rho_kp) < 0.10
        pass_dst = abs(rho_dst) < 0.10

        sym = '✓' if (pass_kp and pass_dst) else '✗'
        print(f'  {stn:<6}: rho_Kp={rho_kp:+.4f} {("✓" if pass_kp else "✗")}  '
              f'rho_Dst={rho_dst:+.4f} {("✓" if pass_dst else "✗")}  n={len(sub)}')
        rows.append({'station':stn,'rho_kp':round(float(rho_kp),4),
                     'rho_dst':round(float(rho_dst),4),
                     'pass_kp':bool(pass_kp),'pass_dst':bool(pass_dst),
                     'n_days':len(sub)})

    df_stn = pd.DataFrame(rows)
    n_pass = int(df_stn['pass_kp'].sum())
    frac   = n_pass / len(df_stn) if len(df_stn) > 0 else 0
    swa3_pass = frac >= 0.95
    print(f'\n  Stations passing Kp decorrelation: {n_pass}/{len(df_stn)} ({frac*100:.0f}%)')
    print(f'  SWA3_PASS = {swa3_pass}')

    df_stn.to_csv(OUT/'swa3_station_audit.csv', index=False)
    return {'swa3_pass': swa3_pass, 'pct_pass': round(frac,3), 'n_stations': len(df_stn)}


# =============================================================================
# Main
# =============================================================================

def main():
    sw = load_kp_dst()

    # Fetch raw waveforms for SWA stations over 2026
    print('\n  Fetching raw waveforms from server...')
    df_energy = fetch_station_daily_energy(
        SWA_STATIONS, '20260101', '20260501',
        band_hz=(0.001, 0.1))

    if len(df_energy) < 50:
        print(f'  [ABORT] Insufficient data ({len(df_energy)} records). Check server.')
        return

    df_energy.to_csv(OUT/'swa_ulf_energy_dataset.csv', index=False)

    # Run SWA phases
    swa1 = run_swa1(df_energy, sw)
    best = swa1.get('best_model','XGBoost') if swa1 else 'XGBoost'

    swa2, net_residual = run_swa2(df_energy, sw, best)
    swa3 = run_swa3(df_energy, sw, best)

    # Final verdict
    all_pass = (swa2.get('swa2_pass',False) and swa3.get('swa3_pass',False))
    print('\n' + '='*70)
    print('  SWA FINAL VERDICT')
    print('='*70)
    print(f'  SWA1: Best R²={swa1["best_r2"]:.4f}  {swa1["swa1_verdict"]}')
    print(f'  SWA2: Pass={swa2["swa2_pass"]}  (decorrelation + MI)')
    print(f'  SWA3: Pass={swa3["swa3_pass"]}  ({swa3["pct_pass"]*100:.0f}% stations)')
    print(f'\n  SWA_OVERALL_PASS = {all_pass}')
    if all_pass:
        print('  → PROCEED TO ULF1 MULTI-BAND DECOMPOSITION')
    else:
        print('  → ADD AE/SYM-H INDICES AND RETRY SWA2/SWA3')

    verdict = {'swa1':swa1,'swa2':swa2,'swa3':swa3,'SWA_PASS':all_pass,
               'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    json.dump(verdict, open(OUT/'SWA_FINAL_VERDICT.json','w'), indent=2)
    json.dump(verdict, open(DBG/'SWA_FINAL_VERDICT.json','w'), indent=2)
    print('='*70)


if __name__ == '__main__':
    main()
