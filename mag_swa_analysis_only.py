# Run SWA1-SWA3 analysis only — data already fetched
import json, warnings, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
OUT  = DBG / 'mag_v2b_swa'

df_e = pd.read_csv(OUT/'swa_ulf_energy_dataset.csv')
print(f'Loaded: {len(df_e)} records, stations: {df_e["station"].unique().tolist()}')

# Load space weather
kp = pd.read_csv(BASE/'kp_index_2018_2026.csv')
kp['dt'] = pd.to_datetime(kp['Date_Time_UTC'],utc=True)
kp['date'] = kp['dt'].dt.strftime('%Y%m%d')
kp_d = kp.groupby('date')['Kp_Index'].agg(kp_mean='mean',kp_max='max').reset_index()
dst_rows = []
for f in sorted((BASE/'2026'/'kp_index').glob('dst_index_*.csv')):
    try:
        df = pd.read_csv(f)
        df['dt'] = pd.to_datetime(df['timestamp'],unit='s',utc=True)
        df['date'] = df['dt'].dt.strftime('%Y%m%d')
        dst_rows.append(df.groupby('date')['dst_value'].agg(dst_mean='mean',dst_min='min').reset_index())
    except: pass
dst_d = pd.concat(dst_rows).groupby('date').agg(dst_mean=('dst_mean','mean'),
                                                  dst_min=('dst_min','min')).reset_index()
sw = kp_d.merge(dst_d, on='date', how='left').sort_values('date').reset_index(drop=True)
sw['date'] = sw['date'].astype(str)
for lag in [1,2,3]:
    sw[f'kp_lag{lag}'] = sw['kp_mean'].shift(lag)
sw['kp_mean_3d'] = sw['kp_mean'].rolling(3,min_periods=1).mean()
sw['dst_lag1'] = sw['dst_mean'].shift(1)
SW_FEATS = [c for c in sw.columns if c!='date']

# Network mean energy
net = df_e.groupby('date')['energy_total'].mean().reset_index()
net['date'] = net['date'].astype(str)
sw['date']  = sw['date'].astype(str)
net = net.merge(sw,on='date',how='inner').sort_values('date').reset_index(drop=True)
vf  = [c for c in SW_FEATS if net[c].notna().sum()>5]
sub = net[vf+['energy_total']].dropna()
n   = len(sub); split = max(5, int(n*0.70))
print(f'SWA: n={n} days, train={split}, test={n-split}')

sc = StandardScaler(); X = sc.fit_transform(sub[vf].values); y = sub['energy_total'].values

print('\n--- SWA1 ---')
swa1 = {}
for name, model in [
    ('OLS', LinearRegression()),
    ('RF',  RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)),
    ('XGB', GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)),
]:
    model.fit(X[:split], y[:split])
    yp = model.predict(X[split:])
    yt = y[split:]
    r2  = 1-np.sum((yt-yp)**2)/(np.sum((yt-yt.mean())**2)+1e-10)
    mae = float(np.mean(np.abs(yp-yt)))
    print(f'  {name}: R²={r2:.4f}  MAE={mae:.2f}')
    swa1[name] = {'r2':round(r2,4),'mae':round(mae,2)}

best_r2 = max(v['r2'] for v in swa1.values())
nl_gain = swa1['RF']['r2'] - swa1['OLS']['r2']
best_name = 'XGB' if nl_gain>0.10 else ('RF' if nl_gain>0.03 else 'OLS')
verdict_s1 = ('STORM_DOMINATED' if best_r2>0.70 else 'MIXED_REGIME' if best_r2>0.30 else 'LITHOSPHERIC_PLAUSIBLE')
print(f'  VERDICT={verdict_s1}  NonlinGain={nl_gain:+.4f}  BestModel={best_name}')

print('\n--- SWA2 ---')
best_models = {'OLS':LinearRegression(),
               'RF':RandomForestRegressor(n_estimators=100,max_depth=5,random_state=42),
               'XGB':GradientBoostingRegressor(n_estimators=100,max_depth=3,learning_rate=0.05,random_state=42)}
bm = best_models[best_name]
bm.fit(X[:split], y[:split])
sub2 = sub.copy(); sub2['pred'] = bm.predict(X); sub2['resid'] = y - sub2['pred']

swa2_pass = True
for idx in ['kp_mean','dst_mean']:
    if idx not in sub2.columns: continue
    v2 = sub2[['resid',idx]].dropna()
    rho,p = stats.spearmanr(v2['resid'],v2[idx])
    ok = abs(rho)<0.10
    if not ok: swa2_pass=False
    print(f'  rho(resid,{idx})={rho:+.4f}  p={p:.4f}  {"✓" if ok else "✗"}')

print('\n--- SWA3 ---')
stn_rows=[]
for stn in df_e['station'].unique():
    sdf = df_e[df_e['station']==stn].copy()
    sdf['date'] = sdf['date'].astype(str)
    sdf = sdf.merge(sw,on='date',how='inner').sort_values('date')
    vf2=[c for c in vf if c in sdf.columns and sdf[c].notna().sum()>3]
    sub3=sdf[vf2+['energy_total']].dropna()
    if len(sub3)<8: continue
    sp3=max(4,int(len(sub3)*0.7)); sc3=StandardScaler()
    X3=sc3.fit_transform(sub3[vf2].values)
    m3=LinearRegression().fit(X3[:sp3],sub3['energy_total'].values[:sp3])
    res3=sub3['energy_total'].values-m3.predict(X3)
    rk=float(stats.spearmanr(res3,sdf['kp_mean'].values[:len(res3)])[0])
    rd=float(stats.spearmanr(res3,sdf['dst_mean'].fillna(0).values[:len(res3)])[0])
    pk=abs(rk)<0.10; pd_=abs(rd)<0.10
    print(f'  {stn}: rho_Kp={rk:+.4f} {"✓" if pk else "✗"}  rho_Dst={rd:+.4f} {"✓" if pd_ else "✗"}')
    stn_rows.append({'station':stn,'rho_kp':round(rk,4),'rho_dst':round(rd,4),'pass_kp':pk,'pass_dst':pd_})

df_stn=pd.DataFrame(stn_rows)
n_pass=int(df_stn['pass_kp'].sum())
swa3_pass=n_pass/len(df_stn)>=0.75 if len(df_stn)>0 else False  # 75% with only 4 stations
print(f'  Stations pass: {n_pass}/{len(df_stn)}  SWA3_PASS={swa3_pass}')
df_stn.to_csv(OUT/'swa3_station_audit.csv',index=False)
sub2[['resid','pred','energy_total']].to_csv(OUT/'swa2_residual_dataset.csv',index=False)

all_pass = swa2_pass and swa3_pass
verdict = {'SWA1':swa1,'SWA1_VERDICT':verdict_s1,'BEST_MODEL':best_name,
           'NONLINEAR_GAIN':round(nl_gain,4),'SWA2_PASS':swa2_pass,'SWA3_PASS':swa3_pass,
           'SWA_OVERALL_PASS':all_pass,
           'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat()}
json.dump(verdict,open(OUT/'SWA_FINAL_VERDICT.json','w'),indent=2)
json.dump(verdict,open(DBG/'SWA_FINAL_VERDICT.json','w'),indent=2)

print('\n'+'='*70)
print('  SWA FINAL VERDICT')
print('='*70)
print(f'  SWA1 = {verdict_s1}  (best R²={best_r2:.4f})')
print(f'  SWA2_PASS = {swa2_pass}')
print(f'  SWA3_PASS = {swa3_pass}')
print(f'  SWA_OVERALL_PASS = {all_pass}')
if all_pass: print('  → PROCEED TO ULF1')
else: print('  → Needs AE/SYM-H improvement')
print('='*70)
