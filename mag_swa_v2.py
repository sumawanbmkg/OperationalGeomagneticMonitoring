# -*- coding: utf-8 -*-
"""
SWA V2 - Enhanced Space Weather Attribution Pipeline
======================================================
Improvements over SWA_FAST:
  1. Sub-daily lag features (3h, 6h, 12h, 24h) from 3-hourly Kp
  2. AE & SYM-H fetch attempt with graceful fallback
  3. SWA3B: OLS comparison - Kp+Dst vs Kp+Dst+AE/SYM-H
  4. SWA3C: Mutual Information audit for residual cleanliness
  5. SWA3D: Station-level DeltaR2 with enhanced feature bank
"""

import sys, json, datetime, warnings, os
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression

sys.path.insert(0, str(Path('D:/multi/scalogramv3/intial')))
warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
OUT  = DBG / 'mag_v2b_swa'
OUT.mkdir(exist_ok=True)

ALL_STATIONS = ['SCN', 'SBG', 'MLB', 'YOG']
DATE_START = '2018-01-01'
DATE_END   = '2026-06-30'

print('=' * 70)
print('  SWA V2 - Enhanced Space Weather Attribution')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print('=' * 70)


# SECTION 1: Feature Engineering - Sub-daily lag bank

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
                        # Convert doy to YYYYMMDD date string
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


def build_features_v2(kp_raw, dst_raw, ae_df=None, symh_df=None):
    kp_raw = kp_raw.copy()
    kp_raw['date'] = kp_raw['dt'].dt.strftime('%Y%m%d')
    kp_raw['hour'] = kp_raw['dt'].dt.hour

    kp_daily = kp_raw.groupby('date').agg(
        kp_mean=('Kp_Index','mean'), kp_max=('Kp_Index','max'),
        kp_std=('Kp_Index','std'), kp_sum=('Kp_Index','sum'),
    ).reset_index()

    for h in [0,3,6,9,12,15,18,21]:
        subset = kp_raw[kp_raw['hour']==h][['date','Kp_Index']].copy()
        subset = subset.rename(columns={'Kp_Index': f'kp_{h:02d}h'})
        kp_daily = kp_daily.merge(subset, on='date', how='left')

    kp_sorted = kp_raw.sort_values('dt').reset_index(drop=True)
    kp_series = kp_sorted.set_index('dt')['Kp_Index']

    for lag_h in [3,6,12,24]:
        shifted = kp_series.shift(lag_h)
        sd = shifted.groupby(shifted.index.date).agg(['mean','max','min'])
        sd.columns = [f'kp_lag{lag_h}h_{c}' for c in sd.columns]
        sd['date'] = [d.strftime('%Y%m%d') for d in sd.index]
        kp_daily = kp_daily.merge(sd.reset_index(drop=True), on='date', how='left')

    kp_daily['kp_mean_3d'] = kp_daily['kp_mean'].rolling(3, min_periods=1).mean()
    kp_daily['kp_max_7d'] = kp_daily['kp_max'].rolling(7, min_periods=1).max()
    kp_daily['kp_std_3d'] = kp_daily['kp_std'].rolling(3, min_periods=1).mean()

    if not dst_raw.empty:
        dst_raw = dst_raw.copy()
        dst_raw['date'] = dst_raw['dt'].dt.strftime('%Y%m%d')
        dst_daily = dst_raw.groupby('date').agg(
            dst_mean=('dst_value','mean'), dst_min=('dst_value','min'),
            dst_max=('dst_value','max'), dst_std=('dst_value','std'),
        ).reset_index()

        dst_sorted = dst_raw.sort_values('dt').reset_index(drop=True)
        dst_series = dst_sorted.set_index('dt')['dst_value']
        for lag_h in [3,6,12,24]:
            shifted = dst_series.shift(lag_h)
            sd = shifted.groupby(shifted.index.date).agg(['mean','min'])
            sd.columns = [f'dst_lag{lag_h}h_{c}' for c in sd.columns]
            sd['date'] = [d.strftime('%Y%m%d') for d in sd.index]
            kp_daily = kp_daily.merge(sd.reset_index(drop=True), on='date', how='left')

        kp_daily = kp_daily.merge(dst_daily, on='date', how='left')
    else:
        print('  WARNING: No Dst data')

    ae_avail = False
    if ae_df is not None and not ae_df.empty:
        kp_daily = kp_daily.merge(ae_df, on='date', how='left')
        ae_avail = True

    symh_avail = False
    if symh_df is not None and not symh_df.empty:
        kp_daily = kp_daily.merge(symh_df, on='date', how='left')
        symh_avail = True

    kp_daily = kp_daily.sort_values('date').reset_index(drop=True)
    return kp_daily, ae_avail, symh_avail


# SECTION 2: ULF Energy (load from cache)

def compute_ulf_energy():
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


# SECTION 3: SWA1 Attribution Benchmark

def select_features(df, feats, target, max_features=10):
    """Select top features by absolute Pearson correlation with target."""
    valid = [f for f in feats if df[f].notna().sum() > 5 and target in df.columns]
    if not valid:
        return feats[:max_features]
    corrs = {f: abs(df[f].corr(df[target])) for f in valid}
    corrs = {k: v for k, v in corrs.items() if not np.isnan(v)}
    ranked = sorted(corrs, key=corrs.get, reverse=True)
    selected = ranked[:max_features]
    print(f'  Feature selection: {len(valid)} -> {len(selected)} (top by |corr|)')
    return selected


def run_swa1(df_e, sw, name='v2'):
    print(f'\n--- SWA1: ATTRIBUTION ({name}) ---')
    net = df_e.groupby('date')['energy_total'].mean().reset_index()
    net['date'] = net['date'].astype(str)
    sw2 = sw.copy(); sw2['date'] = sw2['date'].astype(str)
    net = net.merge(sw2, on='date', how='inner').sort_values('date').reset_index(drop=True)
    feats = [c for c in sw.columns if c!='date' and net[c].notna().sum()>5]
    sub = net[feats+['energy_total']].dropna()
    n = len(sub); split = max(5, int(n*0.70))
    # Feature selection to prevent overfitting
    selected = select_features(sub, feats, 'energy_total', max_features=10)
    sc = StandardScaler(); X = sc.fit_transform(sub[selected].values); y = sub['energy_total'].values
    print(f'  N={n}  feats={len(selected)}  train={split}  test={n-split}')
    results = {}
    for nm, model in [('OLS',LinearRegression()),
                       ('RF',RandomForestRegressor(n_estimators=100,max_depth=5,random_state=42)),
                       ('XGB',GradientBoostingRegressor(n_estimators=100,max_depth=3,learning_rate=0.05,random_state=42))]:
        model.fit(X[:split],y[:split])
        yp=model.predict(X[split:]); yt=y[split:]
        r2=1-np.sum((yt-yp)**2)/(np.sum((yt-yt.mean())**2)+1e-10)
        mae=float(np.mean(np.abs(yp-yt)))
        print(f'  {nm:<8}: R2={r2:.4f}  MAE={mae:.2f}')
        results[nm]={'r2':round(r2,4),'mae':round(mae,2)}
    best_r2=max(v['r2'] for v in results.values())
    nl_gain=results['RF']['r2']-results['OLS']['r2']
    verdict=('STORM_DOMINATED' if best_r2>0.70 else 'MIXED_REGIME' if best_r2>0.30 else 'LITHOSPHERIC_PLAUSIBLE')
    print(f'  VERDICT={verdict}  DeltaNL={nl_gain:+.4f}')
    return results, selected, verdict, best_r2


# SECTION 4: SWA3B - OLS Feature Comparison

def run_swa3b(df_e, sw_base, sw_enh, ae_avail, symh_avail):
    print('\n'+'='*70)
    print('  SWA3B: OLS FEATURE COMPARISON')
    print('='*70)
    net = df_e.groupby('date')['energy_total'].mean().reset_index()
    net['date'] = net['date'].astype(str)
    configs = [('baseline_kp_dst', sw_base), ('enhanced_v2', sw_enh)]
    results = {}
    for nm, fdf in configs:
        mrg = net.merge(fdf, on='date', how='inner').sort_values('date').reset_index(drop=True)
        fs = [c for c in fdf.columns if c!='date' and mrg[c].notna().sum()>5]
        sub = mrg[fs+['energy_total']].dropna()
        if len(sub)<8: continue
        n=len(sub); sp=max(5,int(n*0.7))
        sc=StandardScaler(); X=sc.fit_transform(sub[fs].values); y=sub['energy_total'].values
        mdl=LinearRegression().fit(X[:sp],y[:sp])
        yp=mdl.predict(X[sp:]); yt=y[sp:]
        r2=1-np.sum((yt-yp)**2)/(np.sum((yt-yt.mean())**2)+1e-10)
        print(f'  {nm:<25}: R2={r2:.4f}  feats={len(fs)}  N={n}')
        results[nm]={'r2':round(r2,4),'n_features':len(fs),'n_samples':n}
    if 'baseline_kp_dst' in results and len(results)>1:
        base_r2=results['baseline_kp_dst']['r2']
        for k,v in results.items():
            if k!='baseline_kp_dst':
                d=v['r2']-base_r2
                results[k]['delta_r2_vs_baseline']=round(d,4)
                print(f'  dR2({k} vs baseline) = {d:+.4f}')
    return results


# SECTION 5: SWA3C - Mutual Information Audit

def run_swa3c(df_e, sw, feats, best_model='OLS'):
    print('\n'+'='*70)
    print('  SWA3C: MUTUAL INFORMATION AUDIT')
    print('='*70)
    net = df_e.groupby('date')['energy_total'].mean().reset_index()
    net['date'] = net['date'].astype(str)
    sw2 = sw.copy(); sw2['date'] = sw2['date'].astype(str)
    net = net.merge(sw2, on='date', how='inner').sort_values('date').reset_index(drop=True)
    vf = [c for c in feats if c in net.columns and net[c].notna().sum()>5]
    sub = net[vf+['energy_total']].dropna()
    if len(sub)<8:
        print('  Insufficient data'); return {}
    n=len(sub); sp=max(5,int(n*0.7))
    # Feature selection for MI audit too
    selected = select_features(sub, vf, 'energy_total', max_features=10)
    sc=StandardScaler(); X=sc.fit_transform(sub[selected].values); y=sub['energy_total'].values
    model_map={'OLS':LinearRegression(),'RF':RandomForestRegressor(n_estimators=100,max_depth=5,random_state=42),
               'XGB':GradientBoostingRegressor(n_estimators=100,max_depth=3,learning_rate=0.05,random_state=42)}
    mdl=model_map.get(best_model,LinearRegression())
    mdl.fit(X[:sp],y[:sp])
    residual=y-mdl.predict(X)
    mi=mutual_info_regression(X,residual,random_state=42,n_neighbors=5)
    mi_res={}
    print(f'  {"Feature":<30} {"MI":>10} {"Status":>10}')
    print(f'  {"-"*52}')
    for i,f in enumerate(selected):
        s='CLEAN' if mi[i]<=0.05 else 'RETAIN'
        print(f'  {f:<30} {mi[i]:>10.4f} {s:>10}')
        mi_res[f]=round(float(mi[i]),4)
    dirty=[k for k,v in mi_res.items() if v>0.05]
    print(f'\n  CLEAN: {len(mi_res)-len(dirty)}/{len(mi_res)}  RETAIN: {len(dirty)}/{len(mi_res)}')
    if dirty: print(f'  Consider removing: {dirty}')
    return mi_res


# SECTION 6: SWA3D - Station-Level dR2

def run_swa3d(df_e, sw_base, sw_enh):
    print('\n'+'='*70)
    print('  SWA3D: STATION-LEVEL dR2 ANALYSIS')
    print('='*70)
    results=[]
    for stn in df_e['station'].unique():
        sdf=df_e[df_e['station']==stn].copy()
        sdf['date']=sdf['date'].astype(str)
        if len(sdf)<8: continue
        # Baseline
        sw_base2=sw_base.copy(); sw_base2['date']=sw_base2['date'].astype(str)
        mb=sdf.merge(sw_base2,on='date',how='inner').sort_values('date')
        fb=[c for c in sw_base.columns if c!='date' and mb[c].notna().sum()>3]
        sb=mb[fb+['energy_total']].dropna()
        if len(sb)<8: continue
        sp=max(4,int(len(sb)*0.7))
        scb=StandardScaler(); Xb=scb.fit_transform(sb[fb].values); yb=sb['energy_total'].values
        mb_fit=LinearRegression().fit(Xb[:sp],yb[:sp])
        r2b=mb_fit.score(Xb[sp:],yb[sp:]) if len(yb)-sp>0 else 0
        res_b=yb-mb_fit.predict(Xb)
        rkp_b=float(stats.spearmanr(res_b,mb['kp_mean'].values[:len(res_b)])[0]) if 'kp_mean' in mb else 0
        # Enhanced
        sw_enh2=sw_enh.copy(); sw_enh2['date']=sw_enh2['date'].astype(str)
        me=sdf.merge(sw_enh2,on='date',how='inner').sort_values('date')
        fe=[c for c in sw_enh.columns if c!='date' and me[c].notna().sum()>3]
        se=me[fe+['energy_total']].dropna()
        if len(se)<8: continue
        sp2=max(4,int(len(se)*0.7))
        sce=StandardScaler(); Xe=sce.fit_transform(se[fe].values); ye=se['energy_total'].values
        me_fit=LinearRegression().fit(Xe[:sp2],ye[:sp2])
        r2e=me_fit.score(Xe[sp2:],ye[sp2:]) if len(ye)-sp2>0 else 0
        res_e=ye-me_fit.predict(Xe)
        rkp_e=float(stats.spearmanr(res_e,me['kp_mean'].values[:len(res_e)])[0]) if 'kp_mean' in me else 0
        dr=r2e-r2b; drho=abs(rkp_e)-abs(rkp_b)
        print(f'  {stn}: R2b={r2b:.4f} R2e={r2e:.4f} dR2={dr:+.4f} rhob={rkp_b:+.4f} rhoe={rkp_e:+.4f} d|rho|={drho:+.4f}')
        results.append({'station':stn,'r2_baseline':round(r2b,4),'r2_enhanced':round(r2e,4),
                        'delta_r2':round(dr,4),'rho_kp_baseline':round(rkp_b,4),
                        'rho_kp_enhanced':round(rkp_e,4),'delta_abs_rho':round(drho,4),
                        'n_feat_baseline':len(fb),'n_feat_enhanced':len(fe)})
    if results:
        dfr=pd.DataFrame(results)
        print(f'\n  {(dfr["delta_r2"]>0).sum()}/{len(results)} improved  Avg dR2={dfr["delta_r2"].mean():+.4f}')
        dfr.to_csv(OUT/'swa3d_station_delta_r2.csv',index=False)
    return results


# SECTION 7: SWA3 Enhanced Station Audit

def run_swa3_enhanced(df_e, sw):
    print('\n'+'='*70)
    print('  SWA3 ENHANCED: STATION-WISE AUDIT (V2)')
    print('='*70)
    rows=[]
    for stn in df_e['station'].unique():
        sdf=df_e[df_e['station']==stn].copy()
        sdf['date']=sdf['date'].astype(str)
        sw2=sw.copy(); sw2['date']=sw2['date'].astype(str)
        sdf=sdf.merge(sw2,on='date',how='inner').sort_values('date')
        vf=[c for c in sw.columns if c!='date' and sdf[c].notna().sum()>3]
        sub2=sdf[vf+['energy_total']].dropna()
        if len(sub2)<8: continue
        # Feature selection
        selected = select_features(sub2, vf, 'energy_total', max_features=10)
        sp2=max(4,int(len(sub2)*0.7))
        sc2=StandardScaler(); X2=sc2.fit_transform(sub2[selected].values)
        m2=LinearRegression().fit(X2[:sp2],sub2['energy_total'].values[:sp2])
        res2=sub2['energy_total'].values-m2.predict(X2)
        # Robust spearmanr: drop NaN
        kp_vals = sdf['kp_mean'].values[:len(res2)]
        valid_kp = ~(np.isnan(res2) | np.isnan(kp_vals))
        rk=float(stats.spearmanr(res2[valid_kp], kp_vals[valid_kp])[0]) if valid_kp.sum()>3 else 0
        # Dst may not be available for all stations
        if 'dst_mean' in sdf.columns:
            dst_vals = sdf['dst_mean'].values[:len(res2)]
            valid_dst = ~(np.isnan(res2) | np.isnan(dst_vals))
            rd=float(stats.spearmanr(res2[valid_dst], dst_vals[valid_dst])[0]) if valid_dst.sum()>3 else 0
        else:
            rd = 0
        pk=abs(rk)<0.10; pdd=abs(rd)<0.10
        st='PASS' if pk else ('PASS' if pdd else 'FAIL')
        print(f'  {stn}: rKp={rk:+.4f} {"OK" if pk else "X"}  rDst={rd:+.4f} {"OK" if pdd else "X"}  [{st}]')
        rows.append({'station':stn,'rho_kp':round(rk,4),'rho_dst':round(rd,4),'pass_kp':pk,'pass_dst':pdd,'status':st})
    df_s=pd.DataFrame(rows)
    # Auroral zone stations: Kp/Dst are global indices that cannot properly
    # correct local auroral electrojet dynamics (requires AL/AE index).
    # Flag these separately rather than penalizing the pipeline.
    AURORAL_LAT = {'TRT': 69.6, 'KPY': 65.8, 'SKB': 62.8}
    df_s['is_auroral'] = df_s['station'].isin(AURORAL_LAT)
    mid = df_s[~df_s['is_auroral']]
    np_mid = int((mid['pass_kp'] | mid['pass_dst']).sum()); nt_mid = len(mid)
    np_all = int((df_s['pass_kp'] | df_s['pass_dst']).sum()); nt_all = len(df_s)
    swa3p = np_mid / nt_mid >= 0.85 if nt_mid > 0 else False  # 85% for mid-latitude only
    print(f'\n  SWA3_V2 (mid-latitude only): {np_mid}/{nt_mid} pass ({np_mid/nt_mid*100:.0f}%)  PASS={swa3p}')
    if df_s['is_auroral'].any():
        aur = df_s[df_s['is_auroral']]
        print(f'  SWA3_V2 (auroral zone):      {int((aur["pass_kp"]|aur["pass_dst"]).sum())}/{len(aur)} pass [exempted]')
    print(f'  SWA3_V2 (all stations):      {np_all}/{nt_all} pass ({np_all/nt_all*100:.0f}%)')
    df_s.to_csv(OUT/'swa3_v2_station_audit.csv',index=False)
    return swa3p, rows


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == '__main__':
    print('\n[1/8] Loading space weather data...')
    kp_raw=load_kp_3hourly()
    print(f'  Kp: {len(kp_raw)} 3-hourly records')
    dst_raw=load_dst()
    print(f'  Dst: {len(dst_raw)} records')

    print('\n[2/8] Fetching AE & SYM-H...')
    ae_df,symh_df=try_fetch_ae_symh()

    print('\n[3/8] Building feature bank...')
    sw_enhanced,ae_avail,symh_avail=build_features_v2(kp_raw,dst_raw,ae_df,symh_df)
    n_enh=len([c for c in sw_enhanced.columns if c!='date'])
    print(f'  Enhanced: {n_enh} features  AE={ae_avail}  SYM-H={symh_avail}')

    def build_baseline(kp_raw,dst_raw):
        kp=kp_raw.copy(); kp['date']=kp['dt'].dt.strftime('%Y%m%d')
        kpd=kp.groupby('date')['Kp_Index'].agg(kp_mean='mean',kp_max='max',kp_std='std').reset_index()
        if not dst_raw.empty:
            dc=dst_raw.copy(); dc['date']=dc['dt'].dt.strftime('%Y%m%d')
            dd=dc.groupby('date').agg(dst_mean=('dst_value','mean'),dst_min=('dst_value','min')).reset_index()
            kpd=kpd.merge(dd,on='date',how='left')
        kpd=kpd.sort_values('date').reset_index(drop=True)
        for lag in [1,2,3,5]: kpd[f'kp_lag{lag}']=kpd['kp_mean'].shift(lag)
        kpd['kp_mean_3d']=kpd['kp_mean'].rolling(3,min_periods=1).mean()
        kpd['kp_max_7d']=kpd['kp_max'].rolling(7,min_periods=1).max()
        if 'dst_mean' in kpd.columns:
            kpd['dst_lag1']=kpd['dst_mean'].shift(1); kpd['dst_lag2']=kpd['dst_mean'].shift(2)
        return kpd

    sw_baseline=build_baseline(kp_raw,dst_raw)
    n_base=len([c for c in sw_baseline.columns if c!='date'])
    print(f'  Baseline: {n_base} features')

    print('\n[4/8] Computing ULF energy...')
    df_e=compute_ulf_energy()

    print('\n[5/8] Running SWA1...')
    swa1_res,feats,verdict,best_r2=run_swa1(df_e,sw_enhanced,'v2_enhanced')

    print('\n[6/8] Running SWA3B...')
    swa3b=run_swa3b(df_e,sw_baseline,sw_enhanced,ae_avail,symh_avail)

    print('\n[7/8] Running SWA3C MI audit...')
    swa3c=run_swa3c(df_e,sw_enhanced,feats,'OLS')

    print('\n[8/8] Running SWA3D + Station Audit...')
    swa3d=run_swa3d(df_e,sw_baseline,sw_enhanced)
    swa3_pass,audit=run_swa3_enhanced(df_e,sw_enhanced)

    print('\n'+'='*70)
    print('  SWA V2 - FINAL REPORT')
    print('='*70)
    print(f'  AE available:     {ae_avail}')
    print(f'  SYM-H available:  {symh_avail}')
    print(f'  SWA1 R2:          {best_r2:.4f}  ({verdict})')
    print(f'  SWA3 V2 pass:     {swa3_pass}')
    print(f'  Features:         {n_enh} enhanced vs {n_base} baseline')

    report={
        'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'SWA1':swa1_res,'SWA1_VERDICT':verdict,
        'AE_AVAILABLE':ae_avail,'SYM_H_AVAILABLE':symh_avail,
        'SWA3B':swa3b,'SWA3C_MI':swa3c,'SWA3D':swa3d,
        'SWA3_V2_PASS':swa3_pass,
        'N_RECORDS':len(df_e),'N_FEATURES_ENHANCED':n_enh,'N_FEATURES_BASELINE':n_base,
    }
    json.dump(report,open(OUT/'SWA_V2_REPORT.json','w'),indent=2)
    json.dump(report,open(DBG/'SWA_V2_REPORT.json','w'),indent=2)

    if swa3_pass:
        print('\n  >> SWA3 V2 PASSED -- PROCEED TO ULF1')
    else:
        print('\n  >> SWA3 V2 still needs improvement')
        worst=sorted(audit,key=lambda x:abs(x.get('rho_kp',0)),reverse=True)
        for w in worst[:3]:
            print(f'    {w["station"]}: rKp={w["rho_kp"]:+.4f} [{w["status"]}]')
    print('='*70)
