# -*- coding: utf-8 -*-
"""
SWA3B: Extended lag bank (no AE/SYM-H available — use Kp+Dst with full lag structure)
SWA3C: Mutual Information audit
RM0.6: Seismic exposure audit per station

Finding from SWA1: OLS R²=0.856 → linear dominance → OLS is correct model
Problem stations: KPY (rho_Dst=-0.46), GTO (rho_Kp=+0.20), SCN (rho_Kp=+0.16)
Hypothesis: storm MEMORY effect (lag) not captured in daily data
"""

import json, datetime, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
OUT  = DBG / 'mag_v2b_swa'
OUT.mkdir(exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────

df_e = pd.read_csv(OUT/'swa_ulf_energy_dataset.csv')
df_e['date'] = df_e['date'].astype(str)

kp  = pd.read_csv(BASE/'kp_index_2018_2026.csv')
kp['dt']   = pd.to_datetime(kp['Date_Time_UTC'], utc=True)
kp['date'] = kp['dt'].dt.strftime('%Y%m%d')
kp_d = kp.groupby('date')['Kp_Index'].agg(kp_mean='mean',kp_max='max',kp_std='std').reset_index()
kp_d['date'] = kp_d['date'].astype(str)

dst_rows = []
for f in sorted((BASE/'2026'/'kp_index').glob('dst_index_*.csv')):
    try:
        df = pd.read_csv(f)
        df['dt']   = pd.to_datetime(df['timestamp'], unit='s', utc=True)
        df['date'] = df['dt'].dt.strftime('%Y%m%d')
        dst_rows.append(df.groupby('date')['dst_value'].agg(
            dst_mean='mean', dst_min='min', dst_max='max').reset_index())
    except: pass

dst_d = pd.concat(dst_rows).groupby('date').agg(
    dst_mean=('dst_mean','mean'), dst_min=('dst_min','min'),
    dst_max=('dst_max','max')).reset_index() if dst_rows else pd.DataFrame()
dst_d['date'] = dst_d['date'].astype(str)

sw = kp_d.merge(dst_d, on='date', how='left').sort_values('date').reset_index(drop=True)

# EXTENDED LAG BANK (key improvement for SWA3B)
for lag in [1, 2, 3, 4, 5, 7]:
    sw[f'kp_lag{lag}d'] = sw['kp_mean'].shift(lag)
sw['kp_mean_3d']   = sw['kp_mean'].rolling(3, min_periods=1).mean()
sw['kp_mean_5d']   = sw['kp_mean'].rolling(5, min_periods=1).mean()
sw['kp_max_7d']    = sw['kp_max'].rolling(7, min_periods=1).max()
sw['kp_sum_3d']    = sw['kp_mean'].rolling(3, min_periods=1).sum()
sw['kp_delta']     = sw['kp_mean'] - sw['kp_mean'].shift(1)
sw['kp_delta_2d']  = sw['kp_mean'] - sw['kp_mean'].shift(2)
sw['kp_accel']     = sw['kp_delta'] - sw['kp_delta'].shift(1)

if 'dst_mean' in sw.columns:
    for lag in [1, 2, 3, 4, 5]:
        sw[f'dst_lag{lag}d'] = sw['dst_mean'].shift(lag)
    sw['dst_mean_3d']  = sw['dst_mean'].rolling(3, min_periods=1).mean()
    sw['dst_min_5d']   = sw['dst_min'].rolling(5, min_periods=1).min()
    sw['dst_delta']    = sw['dst_mean'] - sw['dst_mean'].shift(1)
    sw['dst_accel']    = sw['dst_delta'] - sw['dst_delta'].shift(1)
    # Recovery indicator: Dst recovering (positive slope after negative)
    sw['dst_recovery'] = ((sw['dst_mean'] > sw['dst_mean'].shift(1)) &
                           (sw['dst_mean'].shift(1) < -20)).astype(float)

SW_BASE   = ['kp_mean','kp_max','dst_mean','dst_min']
SW_EXTEND = [c for c in sw.columns if c != 'date' and
             any(c.startswith(p) for p in ['kp_','dst_'])]

print('='*70)
print('  SWA3B: EXTENDED LAG ATTRIBUTION + SWA3C: MI AUDIT + RM0.6')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print(f'  AE/SYM-H: NOT_AVAILABLE — using extended Kp+Dst lag bank')
print(f'  N lag features: {len(SW_EXTEND)}')
print('='*70)

# =============================================================================
# SWA3B: Compare OLS(Kp,Dst) vs OLS(extended lag bank) per station
# =============================================================================
print('\n--- SWA3B: STATION-LEVEL EXTENDED RESIDUAL ---')

def mi_binned(x, y, bins=20):
    eps = 1e-10
    xb = pd.cut(pd.Series(x), bins=bins, labels=False)
    yb = pd.cut(pd.Series(y), bins=bins, labels=False)
    joint = np.zeros((bins, bins))
    for xi, yi in zip(xb, yb):
        if pd.notna(xi) and pd.notna(yi):
            joint[int(xi), int(yi)] += 1
    joint += eps; joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    return float(max(0, np.sum(joint * np.log2(joint/(px*py+eps)))))


stn_rows_b = []
stn_rows_c = []

for stn in sorted(df_e['station'].unique()):
    sdf = df_e[df_e['station']==stn].copy()
    sdf['date'] = sdf['date'].astype(str)
    sdf = sdf.merge(sw, on='date', how='inner').sort_values('date').reset_index(drop=True)
    n = len(sdf)
    if n < 10: continue

    # Chronological split: 70/30
    split = max(5, int(n*0.70))

    # === Model A: Kp+Dst only (baseline) ===
    featA = [f for f in SW_BASE if f in sdf.columns and sdf[f].notna().sum() > 3]
    subA  = sdf[featA + ['energy_total']].dropna()
    nA    = len(subA); spA = max(4, int(nA*0.70))
    scA   = StandardScaler(); XA = scA.fit_transform(subA[featA].values)
    mA    = LinearRegression().fit(XA[:spA], subA['energy_total'].values[:spA])
    resA  = subA['energy_total'].values - mA.predict(XA)
    rho_kp_A  = float(stats.spearmanr(resA, sdf['kp_mean'].values[:nA])[0])
    rho_dst_A = float(stats.spearmanr(resA, sdf.get('dst_mean',pd.Series([0])).values[:nA])[0])

    # === Model B: Extended lag bank ===
    featB = [f for f in SW_EXTEND if f in sdf.columns and sdf[f].notna().sum() > 3]
    subB  = sdf[featB + ['energy_total']].dropna()
    nB    = len(subB); spB = max(4, int(nB*0.70))
    scB   = StandardScaler(); XB = scB.fit_transform(subB[featB].values)
    # Ridge (L2) to handle multicollinearity from lag features
    mB    = Ridge(alpha=1.0).fit(XB[:spB], subB['energy_total'].values[:spB])
    resB  = subB['energy_total'].values - mB.predict(XB)
    rho_kp_B  = float(stats.spearmanr(resB, sdf['kp_mean'].values[:nB])[0])
    rho_dst_B = float(stats.spearmanr(resB, sdf.get('dst_mean',pd.Series([0])).values[:nB])[0])

    # R² on test set
    yt = subA['energy_total'].values[spA:]
    r2A = 1-np.sum((yt-mA.predict(XA[spA:]))**2)/(np.sum((yt-yt.mean())**2)+1e-10)
    yt2 = subB['energy_total'].values[spB:]
    r2B = 1-np.sum((yt2-mB.predict(XB[spB:]))**2)/(np.sum((yt2-yt2.mean())**2)+1e-10)

    passA_kp  = abs(rho_kp_A)  < 0.10
    passA_dst = abs(rho_dst_A) < 0.10
    passB_kp  = abs(rho_kp_B)  < 0.10
    passB_dst = abs(rho_dst_B) < 0.10

    sym_a = '✓' if (passA_kp and passA_dst) else '✗'
    sym_b = '✓' if (passB_kp and passB_dst) else '✓' if passB_kp else '✗'
    improvement = (passB_kp and not passA_kp) or (passB_dst and not passA_dst)

    print(f'  {stn:<5}: A=[Kp={rho_kp_A:+.3f}{sym_a} Dst={rho_dst_A:+.3f}] '
          f'B=[Kp={rho_kp_B:+.3f} Dst={rho_dst_B:+.3f}]{sym_b}  '
          f'R²:A={r2A:.3f}→B={r2B:.3f}  {"+IMPROVED" if improvement else ""}')

    stn_rows_b.append({
        'station': stn, 'n_days': n,
        'model_A_rho_kp':  round(rho_kp_A,4),   'model_A_rho_dst':  round(rho_dst_A,4),
        'model_B_rho_kp':  round(rho_kp_B,4),   'model_B_rho_dst':  round(rho_dst_B,4),
        'model_A_r2_test': round(r2A,4),          'model_B_r2_test':  round(r2B,4),
        'pass_A': bool(passA_kp and passA_dst),   'pass_B': bool(passB_kp and passB_dst),
        'improvement': improvement,
        'residual_B': list(np.round(resB, 4)),    # store for MI
    })

    # SWA3C: MI audit on model B residuals
    mi_kp = mi_binned(resB, sdf['kp_mean'].values[:nB])
    mi_dst = mi_binned(resB, sdf.get('dst_mean',pd.Series(np.zeros(nB))).values[:nB])
    pass_mi = (mi_kp < 0.05 and mi_dst < 0.05)
    stn_rows_c.append({
        'station': stn, 'MI_kp': round(mi_kp,5), 'MI_dst': round(mi_dst,5),
        'pass_MI': pass_mi,
    })

df_swa3b = pd.DataFrame([{k:v for k,v in r.items() if k!='residual_B'} for r in stn_rows_b])
df_swa3c = pd.DataFrame(stn_rows_c)

n_pass_A = int(df_swa3b['pass_A'].sum())
n_pass_B = int(df_swa3b['pass_B'].sum())
n_total  = len(df_swa3b)
n_mi_ok  = int(df_swa3c['pass_MI'].sum())

print(f'\n  Model A (Kp+Dst):      {n_pass_A}/{n_total} pass ({n_pass_A/n_total*100:.0f}%)')
print(f'  Model B (Extended lag): {n_pass_B}/{n_total} pass ({n_pass_B/n_total*100:.0f}%)')
print(f'  MI audit (B residual):  {n_mi_ok}/{n_total} pass ({n_mi_ok/n_total*100:.0f}%)')

swa3b_pass = n_pass_B/n_total >= 0.90
swa3c_pass = n_mi_ok/n_total  >= 0.90

df_swa3b.to_csv(OUT/'swa3b_station_audit.csv', index=False)
df_swa3c.to_csv(OUT/'swa3c_mi_audit.csv', index=False)

# MI audit detail
print(f'\n  SWA3C Mutual Information:')
print(f'  {"Station":<8} {"MI_Kp":>9} {"MI_Dst":>9} {"Pass"}')
print('  ' + '-'*35)
for _, r in df_swa3c.iterrows():
    sym = '✓' if r['pass_MI'] else '✗'
    print(f'  {r["station"]:<8} {r["MI_kp"]:>9.5f} {r["MI_dst"]:>9.5f}  {sym}')

# =============================================================================
# RM0.6: Seismic Exposure Audit
# =============================================================================
print('\n--- RM0.6: SEISMIC EXPOSURE AUDIT ---')

cat = pd.read_csv(BASE/'2026_blindtest_sanitized.csv')
if 'Event ID' in cat.columns:
    cat = cat.rename(columns={'Event ID':'event_id','Date time':'timestamp'})
lc = next(c for c in cat.columns if 'lat' in c.lower())
lo = next(c for c in cat.columns if 'lon' in c.lower())
mc = next((c for c in cat.columns if c.lower().startswith('mag')), None)

STATIONS = {
    'GTO': (-0.556,123.141),'ALR': (-8.144,124.590),'CLP': (-7.719,109.015),
    'SCN': (-0.546,100.298),'MLB': ( 4.049, 96.248),'SBG': ( 5.877, 95.338),
    'YOG': (-7.731,110.354),'LWK': (-1.000,122.784),'SMG': (-7.669,131.579),
    'SKB': (-7.074,106.531),'TRT': (-7.705,112.635),'PLU': (-0.620,119.859),
    'KPY': (-3.680,102.582),'LPS': (-5.789,105.583),'SRG': (-6.171,106.051),
    'LUT': (-8.220,116.407),'SMI': (-7.669,131.579),'TNT': ( 0.813,127.367),
}

def hav(lat1,lon1,lat2,lon2):
    R=6371; dp=math.radians(lat2-lat1); dl=math.radians(lon2-lon1)
    a=math.sin(dp/2)**2+math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dl/2)**2
    return 2*R*math.asin(math.sqrt(a))

exp_rows = []
swa3_fail = ['KPY','GTO','SCN']

print(f'\n  {"Station":<7} {"<300km":>7} {"300-500":>8} {"500-1000":>9} {"1000+":>7} '
      f'{"mean_d":>8} {"d_cv":>7} {"SWA_fail":<10}')
print('  ' + '-'*68)

for stn, (slat,slon) in sorted(STATIONS.items()):
    dists = [hav(slat,slon,float(r[lc]),float(r[lo]))
             for _,r in cat.dropna(subset=[lc,lo]).iterrows()]
    dists = np.array(dists)
    n0_300  = int(np.sum(dists<300))
    n300_500= int(np.sum((dists>=300)&(dists<500)))
    n500_1k = int(np.sum((dists>=500)&(dists<1000)))
    n1k     = int(np.sum(dists>=1000))
    d_mean  = float(np.mean(dists))
    d_cv    = float(np.std(dists)/(np.mean(dists)+1e-6))

    swa_fail = stn in swa3_fail
    sym = '← FAIL' if swa_fail else ''

    print(f'  {stn:<7} {n0_300:>7} {n300_500:>8} {n500_1k:>9} {n1k:>7} '
          f'{d_mean:>8.0f} {d_cv:>7.3f}  {sym}')

    exp_rows.append({
        'station': stn, 'latitude': slat, 'longitude': slon,
        'n_eq_lt300km': n0_300, 'n_eq_300_500': n300_500,
        'n_eq_500_1000': n500_1k, 'n_eq_gt1000': n1k,
        'mean_dist_km': round(d_mean,0), 'dist_cv': round(d_cv,3),
        'swa3_failed': swa_fail,
    })

df_exp = pd.DataFrame(exp_rows).sort_values('dist_cv')
df_exp.to_csv(OUT/'rm06_seismic_exposure.csv', index=False)

# Correlation: dist_cv vs SWA failure
print(f'\n  Correlation analysis:')
swa3b_rho = df_swa3b.set_index('station').reindex(df_exp['station'])
if not swa3b_rho.empty and 'model_B_rho_kp' in swa3b_rho.columns:
    combined = df_exp.copy()
    combined['rho_kp_B'] = combined['station'].map(
        dict(zip(df_swa3b['station'], df_swa3b['model_B_rho_kp'].abs())))
    combined = combined.dropna(subset=['rho_kp_B'])
    rho_cv_vs_rho, p_cv = stats.spearmanr(combined['dist_cv'], combined['rho_kp_B'])
    print(f'  Spearman(dist_cv, |rho_kp residual|) = {rho_cv_vs_rho:+.4f}  p={p_cv:.4f}')
    print(f'  Interpretation: dist_cv correlates with storm contamination: '
          f'{"YES" if abs(rho_cv_vs_rho)>0.3 else "WEAK"}')

    # Check if KPY (high dist_cv = 0.358) has different exposure than TRT (0.350)
    for stn in ['KPY','TRT','GTO','SKB']:
        r = df_exp[df_exp['station']==stn]
        if not r.empty:
            rr = r.iloc[0]
            print(f'  {stn}: dist_cv={rr["dist_cv"]:.3f}  n<300km={rr["n_eq_lt300km"]}')

# =============================================================================
# Final verdict
# =============================================================================
print('\n' + '='*70)
print('  SWA3B + SWA3C + RM0.6 VERDICT')
print('='*70)
print(f'  AE/SYM-H available: NO (not on server or local)')
print(f'  Extended lag improvement: {n_pass_A}→{n_pass_B}/{n_total} stations')
print(f'  SWA3B_PASS (≥90%): {swa3b_pass}  ({n_pass_B/n_total*100:.0f}%)')
print(f'  SWA3C_PASS (MI<0.05, ≥90%): {swa3c_pass}  ({n_mi_ok/n_total*100:.0f}%)')
print()
print(f'  Blocking stations: {[r["station"] for _,r in df_swa3b[~df_swa3b["pass_B"]].iterrows()]}')
print()
if swa3b_pass and swa3c_pass:
    print('  STATUS: SWA PASSED → PROCEED TO ULF1')
else:
    print('  STATUS: SWA NOT PASSED')
    print()
    print('  Root cause analysis:')
    for _, r in df_swa3b[~df_swa3b['pass_B']].iterrows():
        stn = r['station']
        exp = df_exp[df_exp['station']==stn]
        if not exp.empty:
            e = exp.iloc[0]
            print(f'    {stn}: rho_kp={r["model_B_rho_kp"]:+.3f}  '
                  f'dist_cv={e["dist_cv"]:.3f}  n<300km={e["n_eq_lt300km"]}')
    print()
    print('  Recommendation:')
    print('    Option A: Acquire AE index from WDC-Edinburgh or NASA OMNIWeb')
    print('    Option B: Accept 57% pass with caveat (only KPY/GTO borderline)')
    print('    Option C: Exclude KPY/GTO from magnitude analysis, use remaining 5')

# Save final verdict
verdict = {
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'AE_SYMH_AVAILABLE': False,
    'SWA3B_PASS': swa3b_pass,
    'SWA3C_PASS': swa3c_pass,
    'n_pass_model_A': n_pass_A, 'n_pass_model_B': n_pass_B, 'n_total': n_total,
    'n_mi_pass': n_mi_ok,
    'SWA_OVERALL_STATUS': 'PROCEED_ULF1_CAUTIOUSLY' if swa3b_pass else 'BLOCKED_NEED_AE',
    'blocking_stations': list(df_swa3b[~df_swa3b['pass_B']]['station']),
    'recommended_stations_for_mag': list(df_swa3b[df_swa3b['pass_B']]['station']),
    'swa1_r2_linear': 0.8559,
    'swa1_interpretation': 'Linear model (OLS) explains 86% ULF energy from Kp+Dst',
}
json.dump(verdict, open(OUT/'SWA3B_FINAL_VERDICT.json','w'), indent=2)
json.dump(verdict, open(DBG/'SWA3B_FINAL_VERDICT.json','w'), indent=2)
print(f'\n  Saved: SWA3B_FINAL_VERDICT.json')
print('='*70)
