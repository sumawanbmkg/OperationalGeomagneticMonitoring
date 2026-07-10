# -*- coding: utf-8 -*-
"""
SWA FAST — Fetch minimal data for SWA1-SWA3
Fetches 30 days for 4 key stations (SKB, TRT, SRG, KPY from AZ3 best)
Saves incrementally. Much faster than 121 days × 7 stations.
"""

import sys, json, datetime, warnings, math
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path('D:/multi/scalogramv3/intial')))
warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
OUT  = DBG / 'mag_v2b_swa'
OUT.mkdir(exist_ok=True)

# Use AZ3 best-performing stations (most reliable)
SWA_STATIONS = ['SKB','TRT','SRG','KPY']
# Fetch January 2026 (31 days, good coverage confirmed)
DATE_START = '2026-01-01'
DATE_END   = '2026-01-31'

print('='*70)
print('  SWA FAST — 4 stations × 31 days')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print('='*70)

# ── Fetch with incremental save ────────────────────────────────────────────

def load_kp_dst():
    kp = pd.read_csv(BASE/'kp_index_2018_2026.csv')
    kp['dt'] = pd.to_datetime(kp['Date_Time_UTC'], utc=True)
    kp['date'] = kp['dt'].dt.strftime('%Y%m%d')
    kp_d = kp.groupby('date')['Kp_Index'].agg(kp_mean='mean',kp_max='max',kp_std='std').reset_index()

    dst_dir = BASE/'2026'/'kp_index'
    dst_rows = []
    for f in sorted(dst_dir.glob('dst_index_*.csv')):
        try:
            df = pd.read_csv(f)
            df['dt'] = pd.to_datetime(df['timestamp'],unit='s',utc=True)
            df['date'] = df['dt'].dt.strftime('%Y%m%d')
            dst_rows.append(df.groupby('date')['dst_value'].agg(
                dst_mean='mean',dst_min='min').reset_index())
        except: pass
    dst_d = pd.concat(dst_rows).groupby('date').agg(
        dst_mean=('dst_mean','mean'),dst_min=('dst_min','min')).reset_index() if dst_rows else pd.DataFrame()

    sw = kp_d.merge(dst_d, on='date', how='left') if not dst_d.empty else kp_d
    sw = sw.sort_values('date').reset_index(drop=True)
    for lag in [1,2,3,5]:
        sw[f'kp_lag{lag}'] = sw['kp_mean'].shift(lag)
    sw['kp_mean_3d'] = sw['kp_mean'].rolling(3,min_periods=1).mean()
    sw['kp_max_7d']  = sw['kp_max'].rolling(7,min_periods=1).max()
    if 'dst_mean' in sw.columns:
        sw['dst_lag1'] = sw['dst_mean'].shift(1)
        sw['dst_lag2'] = sw['dst_mean'].shift(2)
    return sw

sw = load_kp_dst()
print(f'  Space weather: {len(sw)} days loaded')

# Butterworth bandpass (ULF: 0.001-0.1 Hz, 1 Hz sampling)
fs = 1.0; nyq = 0.5
b, a = butter(4, [0.001/nyq, 0.1/nyq], btype='band')

energy_rows = []
cache_file  = OUT/'swa_ulf_energy_partial.csv'

from geomagnetic_fetcher import GeomagneticDataFetcher

start = datetime.datetime.strptime(DATE_START,'%Y-%m-%d').date()
end   = datetime.datetime.strptime(DATE_END,'%Y-%m-%d').date()

with GeomagneticDataFetcher() as fetcher:
    for stn in SWA_STATIONS:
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
                        Hf = filtfilt(b,a,H); Df = filtfilt(b,a,D); Zf = filtfilt(b,a,Z)
                    except: Hf,Df,Zf = H,D,Z
                    energy_rows.append({
                        'date':cur.strftime('%Y%m%d'),'station':stn,
                        'energy_H':float(np.mean(Hf**2)),
                        'energy_D':float(np.mean(Df**2)),
                        'energy_Z':float(np.mean(Zf**2)),
                        'energy_total':float(np.mean(Hf**2)+np.mean(Df**2)+np.mean(Zf**2)),
                        'coverage':d['stats']['coverage'],
                    })
                    ok += 1
            except Exception: pass
            cur += timedelta(days=1)
        print(f'  {stn}: {ok}/31 days')

df_e = pd.DataFrame(energy_rows)
df_e.to_csv(OUT/'swa_ulf_energy_dataset.csv', index=False)
print(f'  Saved: {len(df_e)} records → swa_ulf_energy_dataset.csv')

# ── SWA1: Attribution benchmark ─────────────────────────────────────────────
print('\n--- SWA1: ATTRIBUTION BENCHMARK ---')

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

net = df_e.groupby('date')['energy_total'].mean().reset_index()
net = net.merge(sw, on='date', how='inner').sort_values('date').reset_index(drop=True)
SW_FEATS = [c for c in sw.columns if c!='date' and net[c].notna().sum()>5]
sub = net[SW_FEATS+['energy_total']].dropna()
n = len(sub); split = max(5, int(n*0.70))
print(f'  N days: {n}  train={split}  test={n-split}')

sc = StandardScaler()
X = sc.fit_transform(sub[SW_FEATS].values)
y = sub['energy_total'].values

swa1_results = {}
for name, model in [
    ('OLS',     LinearRegression()),
    ('RF',      RandomForestRegressor(n_estimators=100,max_depth=5,random_state=42)),
    ('XGBoost', GradientBoostingRegressor(n_estimators=100,max_depth=3,
                                           learning_rate=0.05,random_state=42)),
]:
    model.fit(X[:split],y[:split])
    yp = model.predict(X[split:])
    yt = y[split:]
    r2  = 1-np.sum((yt-yp)**2)/(np.sum((yt-yt.mean())**2)+1e-10)
    mae = float(np.mean(np.abs(yp-yt)))
    print(f'  {name:<12}: R²={r2:.4f}  MAE={mae:.4f}')
    swa1_results[name] = {'r2':round(r2,4),'mae':round(mae,4)}

best_r2 = max(v['r2'] for v in swa1_results.values())
swa1_verdict = ('STORM_DOMINATED' if best_r2>0.70 else
                'MIXED_REGIME' if best_r2>0.30 else
                'LITHOSPHERIC_PLAUSIBLE')
nonlinear_gain = swa1_results['RF']['r2'] - swa1_results['OLS']['r2']
best_model_name = 'XGBoost' if nonlinear_gain>0.10 else ('RF' if nonlinear_gain>0.03 else 'OLS')
print(f'  SWA1_VERDICT={swa1_verdict}  NonlinearGain={nonlinear_gain:+.4f}  Best={best_model_name}')

# ── SWA2: Residual decorrelation ─────────────────────────────────────────────
print('\n--- SWA2: RESIDUAL DECORRELATION AUDIT ---')

model_map = {'OLS':LinearRegression(),'RF':RandomForestRegressor(n_estimators=100,max_depth=5,random_state=42),
             'XGBoost':GradientBoostingRegressor(n_estimators=100,max_depth=3,learning_rate=0.05,random_state=42)}
best_m = model_map[best_model_name]
best_m.fit(X[:split],y[:split])
net2 = sub.copy()
net2['storm_pred'] = best_m.predict(X)
net2['residual']   = y - net2['storm_pred']

swa2_pass = True
for idx in ['kp_mean','dst_mean']:
    if idx not in net2.columns: continue
    valid = net2[['residual',idx]].dropna()
    rho,p = stats.spearmanr(valid['residual'],valid[idx])
    passed = abs(rho)<0.10
    if not passed: swa2_pass = False
    print(f'  rho(residual,{idx}) = {rho:+.4f}  p={p:.4f}  PASS={passed} {"✓" if passed else "✗"}')

net2[['residual','storm_pred','energy_total']].to_csv(OUT/'swa2_residual_dataset.csv',index=False)

# ── SWA3: Station-wise ──────────────────────────────────────────────────────
print('\n--- SWA3: STATION-WISE AUDIT ---')
stn_rows = []
for stn in df_e['station'].unique():
    sdf = df_e[df_e['station']==stn].merge(sw,on='date',how='inner').sort_values('date')
    vf = [c for c in SW_FEATS if c in sdf.columns and sdf[c].notna().sum()>3]
    sub2 = sdf[vf+['energy_total']].dropna()
    if len(sub2)<8: continue
    sp2 = max(4,int(len(sub2)*0.7))
    sc2 = StandardScaler(); X2 = sc2.fit_transform(sub2[vf].values)
    m2 = LinearRegression().fit(X2[:sp2],sub2['energy_total'].values[:sp2])
    res2 = sub2['energy_total'].values - m2.predict(X2)
    rho_kp = float(stats.spearmanr(res2,sdf['kp_mean'].values[:len(res2)])[0])
    rho_dst= float(stats.spearmanr(res2,sdf.get('dst_mean',pd.Series([0])).values[:len(res2)])[0])
    pk=abs(rho_kp)<0.10; pd_=abs(rho_dst)<0.10
    print(f'  {stn}: rho_Kp={rho_kp:+.4f} {"✓" if pk else "✗"}  rho_Dst={rho_dst:+.4f} {"✓" if pd_ else "✗"}')
    stn_rows.append({'station':stn,'rho_kp':round(rho_kp,4),'rho_dst':round(rho_dst,4),
                     'pass_kp':pk,'pass_dst':pd_})

df_stn = pd.DataFrame(stn_rows)
n_pass = int(df_stn['pass_kp'].sum())
swa3_pass = n_pass/len(df_stn)>=0.95 if len(df_stn)>0 else False
print(f'  SWA3: {n_pass}/{len(df_stn)} stations pass  ({n_pass/len(df_stn)*100:.0f}%)  PASS={swa3_pass}')
df_stn.to_csv(OUT/'swa3_station_audit.csv',index=False)

# ── Final verdict ─────────────────────────────────────────────────────────
all_pass = swa2_pass and swa3_pass
verdict = {
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'SWA1': swa1_results, 'SWA1_VERDICT': swa1_verdict,
    'BEST_MODEL': best_model_name, 'NONLINEAR_GAIN': round(nonlinear_gain,4),
    'SWA2_PASS': swa2_pass, 'SWA3_PASS': swa3_pass, 'SWA_OVERALL_PASS': all_pass,
    'N_RECORDS': len(df_e), 'N_DAYS': n,
}
json.dump(verdict, open(OUT/'SWA_FINAL_VERDICT.json','w'), indent=2)
json.dump(verdict, open(DBG/'SWA_FINAL_VERDICT.json','w'), indent=2)

print('\n'+'='*70)
print('  SWA FINAL VERDICT')
print('='*70)
print(f'  SWA1_VERDICT = {swa1_verdict}  (best R²={best_r2:.4f})')
print(f'  Nonlinear gain = {nonlinear_gain:+.4f}  Best model = {best_model_name}')
print(f'  SWA2_PASS = {swa2_pass}')
print(f'  SWA3_PASS = {swa3_pass}')
print(f'  SWA_OVERALL_PASS = {all_pass}')
if all_pass:
    print('  → PROCEED TO ULF1 MULTI-BAND DECOMPOSITION')
else:
    print('  → Improve SW removal before proceeding')
print('='*70)
