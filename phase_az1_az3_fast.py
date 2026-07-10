# -*- coding: utf-8 -*-
"""
Phase AZ1–AZ3 — Core Azimuth Validation (FAST VERSION)
========================================================
Menggunakan 1 stasiun per event (stasiun pertama yang tersedia)
untuk efisiensi. Protokol identik, hanya sampling strategy berbeda.
"""

import sys, json, math, re, hashlib, importlib.util, warnings, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import h5py

warnings.filterwarnings('ignore')
np.random.seed(42)
torch.manual_seed(42)

BASE    = Path('D:/multi/scalogramv3')
DEBUG   = BASE / 'debug'
DEBUG.mkdir(parents=True, exist_ok=True)

V95_PATH = BASE / 'Bayesian' / 'V9_5_Bayesian_Model.py'
V95_CKPT = BASE / 'Bayesian' / 'v9_5_best.pth'
PRIORS   = BASE / 'Bayesian' / 'priors'
CATALOG  = BASE / '2026_blindtest_sanitized.csv'
H5_DIR   = BASE / '2026' / 'scalogram'

STATION_COORDINATES = {
    'ALR':(-8.14,124.59),'AMB':(-3.68,128.18),'CLP':(-1.01,103.62),
    'GTO':(-0.20,100.31),'KPY':(-3.68,102.58),'LPS':(-6.79,111.49),
    'LUT':(-2.54,140.65),'LWA':(-6.32,106.75),'LWK':(-1.95,130.25),
    'MLB':(-1.48,127.48),'PLU':(-6.89,110.42),'ROT':(-8.13,123.55),
    'SBG':(-4.14,114.33),'SCN':(-6.12,106.58),'SKB':(-1.24,116.87),
    'SMI':(-6.31,106.74),'SRG':(-6.80,111.52),'SRO':(-0.86,131.26),
    'TNT':(-6.17,106.63),'TRD':(-6.89,107.61),'TRT':(-2.95,104.65),
    'YOG':(-7.78,110.36),
}
STATION_MAP = {
    'ALR':1,'AMB':2,'CLP':3,'GTO':4,'KPY':5,'LPS':6,'LUT':7,'LWA':8,
    'LWK':9,'MLB':10,'PLU':11,'ROT':12,'SBG':13,'SCN':14,'SKB':15,
    'SMI':16,'SRG':17,'SRO':18,'TNT':19,'TRD':20,'TRT':21,'YOG':22
}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''): h.update(chunk)
    return h.hexdigest()

def geodesic_bearing(lat1,lon1,lat2,lon2):
    phi1,phi2 = math.radians(lat1),math.radians(lat2)
    dl = math.radians(lon2-lon1)
    y  = math.sin(dl)*math.cos(phi2)
    x  = math.cos(phi1)*math.sin(phi2)-math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y,x))+360)%360

def circular_error(p,t):
    e = abs(p-t)%360
    return min(e,360-e)

def circ_mae(ps,ts):   return float(np.mean([circular_error(p,t) for p,t in zip(ps,ts)]))
def circ_rmse(ps,ts):  return float(np.sqrt(np.mean([circular_error(p,t)**2 for p,t in zip(ps,ts)])))
def acc_within(ps,ts,th): return float(np.mean([circular_error(p,t)<=th for p,t in zip(ps,ts)]))
def mad_circ(a,b):     return float(np.mean([circular_error(x,y) for x,y in zip(a,b)]))

def kl_circ(p_list,q_list,bins=36):
    edges = np.linspace(0,360,bins+1)
    ph,_ = np.histogram(p_list,bins=edges,density=True)
    qh,_ = np.histogram(q_list,bins=edges,density=True)
    eps=1e-10; ph+=eps; qh+=eps
    ph/=ph.sum(); qh/=qh.sum()
    return float(np.sum(ph*np.log(ph/qh)))

def load_v95():
    sys.path.insert(0,str(V95_PATH.parent))
    sys.path.insert(0,str(BASE/'ScalogramV3_V8_Repository'/'model'))
    sys.path.insert(0,str(BASE))
    spec = importlib.util.spec_from_file_location('V9_5_Bayesian_Model',str(V95_PATH))
    mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.MultiTaskScalogramV9_5_Bayesian, mod.azimuth_deg_from_sincos

def build_h5_index():
    pat = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
    idx = {}
    for f in sorted(H5_DIR.glob('*.h5')):
        m = pat.match(f.name)
        if m:
            stn,date = m.group(1),m.group(2)
            idx.setdefault(date,[]).append((stn,f))
    return idx

def load_catalog():
    df = pd.read_csv(CATALOG)
    if 'Event ID' in df.columns:
        df = df.rename(columns={'Event ID':'event_id','Date time':'timestamp'})
    df['timestamp'] = pd.to_datetime(df['timestamp'],errors='coerce',utc=True)
    df['date_str']  = df['timestamp'].dt.strftime('%Y%m%d')
    lc = next(c for c in df.columns if 'lat' in c.lower())
    lo = next(c for c in df.columns if 'lon' in c.lower())
    return df.rename(columns={lc:'event_lat',lo:'event_lon'})

def run_inference(model, azimuth_fn, df, h5_idx,
                  prior_mode='original', station_mode='original'):
    """
    1 station per event (first available with valid tensor).
    Cycles through all 22 stations across events for coverage.
    """
    rng  = np.random.default_rng(42)
    rows = []
    skipped = 0

    # Pre-sort station list for determinism
    station_order = sorted(STATION_COORDINATES.keys())

    with torch.no_grad():
        for idx_row, row in df.iterrows():
            date_str  = row['date_str']
            event_id  = row['event_id']
            event_lat = float(row['event_lat'])
            event_lon = float(row['event_lon'])

            if date_str not in h5_idx:
                skipped += 1
                continue

            # Pick one station per event (rotate through station list)
            available = {s: p for s,p in h5_idx[date_str] if s in STATION_COORDINATES}
            if not available:
                skipped += 1
                continue

            # Deterministic station selection: cycle by event index
            stn_name = station_order[idx_row % len(station_order)]
            if stn_name not in available:
                stn_name = next(iter(available))  # fallback to first available

            h5_path  = available[stn_name]
            stn_lat, stn_lon = STATION_COORDINATES[stn_name]
            true_bearing = geodesic_bearing(stn_lat, stn_lon, event_lat, event_lon)

            try:
                with h5py.File(str(h5_path),'r') as hf:
                    t = np.array(hf['daily'][stn_name]['tensors'][0], dtype=np.float32)
                    c = np.array(hf['daily'][stn_name]['cosmic_features'][0], dtype=np.float32)
                if t.std() <= 0:
                    skipped += 1; continue

                x_img    = torch.from_numpy(t).float().unsqueeze(0)
                x_cosmic = torch.tensor([[c[0]/9.0, float(np.tanh(c[1]/50.0))]])

                # Prior
                if prior_mode == 'original':
                    pp = PRIORS/f'prior_{stn_name}.pt'
                    prior = torch.load(str(pp)).unsqueeze(0) if pp.exists() \
                            else torch.ones(1,360)/360.0
                elif prior_mode == 'zero':
                    prior = torch.zeros(1,360)
                elif prior_mode == 'random':
                    a = rng.exponential(1.0,360).astype(np.float32)
                    a /= a.sum()
                    prior = torch.from_numpy(a).unsqueeze(0)

                # Station ID
                base_id = STATION_MAP.get(stn_name,0)
                if station_mode == 'original':
                    stn_id = base_id
                elif station_mode == 'zero':
                    stn_id = 0
                elif station_mode == 'permuted':
                    stn_id = ((base_id+11)%22)+1

                stn_t = torch.tensor([stn_id], dtype=torch.long)
                _,_,azm_sc,_ = model(x_img, x_cosmic, prior, stn_t)
                pred = float(azimuth_fn(azm_sc).item())
                cerr = circular_error(pred, true_bearing)

                rows.append({'event_id':event_id,'station':stn_name,
                             'true_bearing':round(true_bearing,2),
                             'predicted_bearing':round(pred,2),
                             'circular_error':round(cerr,2)})
            except Exception:
                skipped += 1
                continue

            if len(rows) % 100 == 0 and len(rows) > 0:
                print(f'    {len(rows)} events processed...', end='\r')

    print(f'    Done: {len(rows)} processed, {skipped} skipped          ')
    return rows

# =============================================================================
# AZ1
# =============================================================================
def run_az1(model, azimuth_fn, df, h5_idx, ckpt_sha):
    print('\n'+'='*70)
    print('AZ1 — CIRCULAR ERROR ANALYSIS')
    print('='*70)
    rows = run_inference(model, azimuth_fn, df, h5_idx)
    df_az = pd.DataFrame(rows)

    # Forensic
    nan_c = int(df_az.isnull().sum().sum())
    inf_c = int(np.isinf(df_az.select_dtypes(include=np.number).values).sum())
    dup_c = int(df_az.duplicated(subset=['event_id','station']).sum())
    print(f'  NaN:{nan_c}  Inf:{inf_c}  Dup:{dup_c}')
    assert nan_c==0 and inf_c==0, 'Forensic check failed'

    ps,ts = df_az['predicted_bearing'].values, df_az['true_bearing'].values
    mce   = circ_mae(ps,ts)
    mdce  = float(np.median([circular_error(p,t) for p,t in zip(ps,ts)]))
    crmse = circ_rmse(ps,ts)
    a15,a30,a45,a90 = acc_within(ps,ts,15),acc_within(ps,ts,30),acc_within(ps,ts,45),acc_within(ps,ts,90)

    if mce>90:   strength='VERY_WEAK'
    elif mce>45: strength='WEAK'
    elif mce>30: strength='MODERATE'
    else:        strength='STRONG'

    print(f'  MCE={mce:.2f}°  MdCE={mdce:.2f}°  CRMSE={crmse:.2f}°')
    print(f'  Acc±15°={a15*100:.1f}%  ±30°={a30*100:.1f}%  ±45°={a45*100:.1f}%  ±90°={a90*100:.1f}%')
    print(f'  AZ1_STRENGTH = {strength}')

    df_az.to_csv(DEBUG/'azimuth_circular_error.csv', index=False)

    md = f"""# AZ1 — Circular Error Analysis Summary
**Date:** {datetime.datetime.now(datetime.timezone.utc).isoformat()}
**Checkpoint SHA256:** {ckpt_sha[:32]}...
**N pairs:** {len(rows)}

| Metric | Value |
|--------|-------|
| MCE | {mce:.2f}° |
| MdCE | {mdce:.2f}° |
| CRMSE | {crmse:.2f}° |
| Acc ±15° | {a15*100:.1f}% |
| Acc ±30° | {a30*100:.1f}% |
| Acc ±45° | {a45*100:.1f}% |
| Acc ±90° | {a90*100:.1f}% |
| **AZ1_STRENGTH** | **{strength}** |

Forensic: NaN={nan_c}, Inf={inf_c}, Dup={dup_c}
"""
    (DEBUG/'AZ1_SUMMARY.md').write_text(md)
    r = {'phase':'AZ1','MCE':mce,'MdCE':mdce,'CRMSE':crmse,
         'ACC_15':a15,'ACC_30':a30,'ACC_45':a45,'ACC_90':a90,
         'AZ1_STRENGTH':strength,'n_pairs':len(rows),
         'nan_count':nan_c,'inf_count':inf_c,'dup_count':dup_c,
         'checkpoint_sha256':ckpt_sha}
    json.dump(r, open(DEBUG/'az1_results.json','w'), indent=2)
    return r

# =============================================================================
# AZ2
# =============================================================================
def run_az2(model, azimuth_fn, df, h5_idx, ckpt_sha):
    print('\n'+'='*70)
    print('AZ2 — PRIOR ABLATION ANALYSIS')
    print('='*70)
    res = {}
    for cond, pm in [('original','original'),('zero','zero'),('random','random')]:
        print(f'  Condition: {cond}')
        rows = run_inference(model, azimuth_fn, df, h5_idx, prior_mode=pm)
        ps = [r['predicted_bearing'] for r in rows]
        ts = [r['true_bearing'] for r in rows]
        res[cond] = {'preds':ps,'trues':ts,'mce':circ_mae(ps,ts),'crmse':circ_rmse(ps,ts)}
        print(f'    MCE={res[cond]["mce"]:.2f}°  CRMSE={res[cond]["crmse"]:.2f}°')

    base = res['original']
    def eff(m): return abs(m-base['mce'])/(base['mce']+1e-10)*100
    ze,re = eff(res['zero']['mce']), eff(res['random']['mce'])
    pe = max(ze,re)
    mad_z = mad_circ(base['preds'],res['zero']['preds'])
    mad_r = mad_circ(base['preds'],res['random']['preds'])
    kl_z  = kl_circ(base['preds'],res['zero']['preds'])
    kl_r  = kl_circ(base['preds'],res['random']['preds'])

    if pe<1:    imp='PRIOR_UNUSED'
    elif pe<5:  imp='PRIOR_WEAK'
    elif pe<15: imp='PRIOR_MODERATE'
    else:       imp='PRIOR_STRONG'

    print(f'\n  Effect vs zero={ze:.2f}%  vs random={re:.2f}%  max={pe:.2f}%')
    print(f'  MAD vs zero={mad_z:.2f}°  vs random={mad_r:.2f}°')
    print(f'  KL vs zero={kl_z:.4f}  vs random={kl_r:.4f}')
    print(f'  PRIOR_IMPORTANCE = {imp}')

    rows_out=[]
    for cond in ['original','zero','random']:
        for p,t in zip(res[cond]['preds'],res[cond]['trues']):
            rows_out.append({'condition':cond,'predicted_bearing':round(p,2),
                             'true_bearing':round(t,2),'circular_error':round(circular_error(p,t),2)})
    pd.DataFrame(rows_out).to_csv(DEBUG/'prior_ablation_report.csv',index=False)

    r = {'phase':'AZ2','original_mce':base['mce'],'zero_mce':res['zero']['mce'],
         'random_mce':res['random']['mce'],'zero_effect_pct':ze,'random_effect_pct':re,
         'prior_effect_pct':pe,'mad_vs_zero':mad_z,'mad_vs_random':mad_r,
         'kl_vs_zero':kl_z,'kl_vs_random':kl_r,'PRIOR_IMPORTANCE':imp,
         'PRIOR_CONTRIBUTES':pe>=5,'checkpoint_sha256':ckpt_sha}
    json.dump(r, open(DEBUG/'az2_results.json','w'), indent=2)
    return r

# =============================================================================
# AZ3
# =============================================================================
def run_az3(model, azimuth_fn, df, h5_idx, ckpt_sha):
    print('\n'+'='*70)
    print('AZ3 — STATION ID ABLATION ANALYSIS')
    print('='*70)
    res = {}
    for cond, sm in [('original','original'),('zero','zero'),('permuted','permuted')]:
        print(f'  Condition: {cond}')
        rows = run_inference(model, azimuth_fn, df, h5_idx, station_mode=sm)
        ps = [r['predicted_bearing'] for r in rows]
        ts = [r['true_bearing'] for r in rows]
        res[cond] = {'preds':ps,'trues':ts,'rows':rows,
                     'mce':circ_mae(ps,ts),'crmse':circ_rmse(ps,ts)}
        print(f'    MCE={res[cond]["mce"]:.2f}°  CRMSE={res[cond]["crmse"]:.2f}°')

    base = res['original']
    def eff(m): return abs(m-base['mce'])/(base['mce']+1e-10)*100
    ze,pe_val = eff(res['zero']['mce']), eff(res['permuted']['mce'])
    se = max(ze,pe_val)
    mad_z = mad_circ(base['preds'],res['zero']['preds'])
    mad_p = mad_circ(base['preds'],res['permuted']['preds'])
    kl_z  = kl_circ(base['preds'],res['zero']['preds'])
    kl_p  = kl_circ(base['preds'],res['permuted']['preds'])

    if se<1:    imp='STATION_ID_UNUSED'
    elif se<5:  imp='STATION_ID_WEAK'
    elif se<15: imp='STATION_ID_MODERATE'
    else:       imp='STATION_ID_STRONG'

    print(f'\n  Effect vs zero={ze:.2f}%  vs permuted={pe_val:.2f}%  max={se:.2f}%')
    print(f'  MAD vs zero={mad_z:.2f}°  vs permuted={mad_p:.2f}°')
    print(f'  KL vs zero={kl_z:.4f}  vs permuted={kl_p:.4f}')
    print(f'  STATION_ID_IMPORTANCE = {imp}')

    # Per-station stats
    print('\n  Per-station sensitivity:')
    stn_stats = {}
    for stn in sorted(STATION_COORDINATES):
        sr = [r for r in base['rows'] if r['station']==stn]
        if sr:
            pp = [r['predicted_bearing'] for r in sr]
            stn_stats[stn] = {'n':len(pp),'mean_prediction':round(float(np.mean(pp)),2),
                               'std_prediction':round(float(np.std(pp)),2),
                               'mean_error':round(float(np.mean([r['circular_error'] for r in sr])),2)}
            print(f'    {stn}: n={stn_stats[stn]["n"]} mean={stn_stats[stn]["mean_prediction"]:.1f}° '
                  f'std={stn_stats[stn]["std_prediction"]:.1f}° MCE={stn_stats[stn]["mean_error"]:.1f}°')

    rows_out=[]
    for cond in ['original','zero','permuted']:
        for p,t in zip(res[cond]['preds'],res[cond]['trues']):
            rows_out.append({'condition':cond,'predicted_bearing':round(p,2),
                             'true_bearing':round(t,2),'circular_error':round(circular_error(p,t),2)})
    pd.DataFrame(rows_out).to_csv(DEBUG/'stationid_ablation_report.csv',index=False)

    r = {'phase':'AZ3','original_mce':base['mce'],'zero_mce':res['zero']['mce'],
         'permuted_mce':res['permuted']['mce'],'zero_effect_pct':ze,'permuted_effect_pct':pe_val,
         'station_id_effect_pct':se,'mad_vs_zero':mad_z,'mad_vs_permuted':mad_p,
         'kl_vs_zero':kl_z,'kl_vs_permuted':kl_p,'STATION_ID_IMPORTANCE':imp,
         'STATION_ID_CONTRIBUTES':se>=5,'per_station_stats':stn_stats,'checkpoint_sha256':ckpt_sha}
    json.dump(r, open(DEBUG/'az3_results.json','w'), indent=2)
    return r

# =============================================================================
# Main
# =============================================================================
def main():
    print('='*70)
    print('  PHASE AZ1–AZ3 — CORE AZIMUTH VALIDATION (FAST)')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)

    ckpt_sha = sha256_file(V95_CKPT)
    cat_sha  = sha256_file(CATALOG)
    print(f'  Checkpoint SHA256: {ckpt_sha[:32]}...')
    print(f'  Catalog SHA256:    {cat_sha[:32]}...')

    ModelClass, azimuth_fn = load_v95()
    model = ModelClass(num_stations=23)
    ckpt  = torch.load(str(V95_CKPT), map_location='cpu')
    sd    = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f'  Model loaded: {model.__class__.__name__}')

    df     = load_catalog()
    h5_idx = build_h5_index()
    print(f'  Events: {len(df)}, HDF5 dates: {len(h5_idx)}')

    az1 = run_az1(model, azimuth_fn, df, h5_idx, ckpt_sha)
    az2 = run_az2(model, azimuth_fn, df, h5_idx, ckpt_sha)
    az3 = run_az3(model, azimuth_fn, df, h5_idx, ckpt_sha)

    # Final verdict
    mce            = az1['MCE']
    prior_effect   = az2['prior_effect_pct']
    station_effect = az3['station_id_effect_pct']
    azimuth_valid  = mce < 90
    prior_contrib  = prior_effect >= 5
    station_contrib= station_effect >= 5
    adds_info      = (mce < 45) or prior_contrib or station_contrib

    verdict = {
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'checkpoint_sha256': ckpt_sha, 'catalog_sha256': cat_sha,
        'AZ1_MCE': round(mce,2), 'AZ1_CRMSE': round(az1['CRMSE'],2),
        'AZ1_ACC_30': round(az1['ACC_30'],4), 'AZ1_ACC_45': round(az1['ACC_45'],4),
        'AZ1_ACC_90': round(az1['ACC_90'],4), 'AZ1_STRENGTH': az1['AZ1_STRENGTH'],
        'PRIOR_EFFECT': round(prior_effect,2), 'PRIOR_IMPORTANCE': az2['PRIOR_IMPORTANCE'],
        'STATION_ID_EFFECT': round(station_effect,2), 'STATION_ID_IMPORTANCE': az3['STATION_ID_IMPORTANCE'],
        'AZIMUTH_HEAD_VALID': azimuth_valid,
        'PRIOR_CONTRIBUTES': prior_contrib,
        'STATION_ID_CONTRIBUTES': station_contrib,
        'V95_AZIMUTH_ADDS_INFORMATION': adds_info,
    }
    json.dump(verdict, open(DEBUG/'az1_az3_final_verdict.json','w'), indent=2)

    # ── Required Final Output ──────────────────────────────────────────────
    print('\n'+'='*70)
    print('  REQUIRED FINAL OUTPUT')
    print('='*70)
    print(f"{'Metric':<35} Value")
    print('-'*55)
    print(f"{'AZ1_MCE':<35} {mce:.2f}°")
    print(f"{'AZ1_CRMSE':<35} {az1['CRMSE']:.2f}°")
    print(f"{'AZ1_ACC_30':<35} {az1['ACC_30']*100:.1f}%")
    print(f"{'AZ1_ACC_45':<35} {az1['ACC_45']*100:.1f}%")
    print(f"{'AZ1_ACC_90':<35} {az1['ACC_90']*100:.1f}%")
    print(f"{'PRIOR_EFFECT':<35} {prior_effect:.2f}%")
    print(f"{'PRIOR_IMPORTANCE':<35} {az2['PRIOR_IMPORTANCE']}")
    print(f"{'STATION_ID_EFFECT':<35} {station_effect:.2f}%")
    print(f"{'STATION_ID_IMPORTANCE':<35} {az3['STATION_ID_IMPORTANCE']}")
    print('-'*55)
    print(f"{'AZIMUTH_HEAD_VALID':<35} {'YES' if azimuth_valid else 'NO'}")
    print(f"{'PRIOR_CONTRIBUTES':<35} {'YES' if prior_contrib else 'NO'}")
    print(f"{'STATION_ID_CONTRIBUTES':<35} {'YES' if station_contrib else 'NO'}")
    print(f"{'V95_AZIMUTH_ADDS_INFORMATION':<35} {'YES' if adds_info else 'NO'}")
    print('='*70)

    if adds_info:
        print('\n  → Proceed to AZ4 (Information Gain) and AZ5 (Spatial Consistency)')
    else:
        print('\n  → V95_AZIMUTH_ADDS_INFORMATION = NO')
        if not (mce < 45):
            print(f'    MCE={mce:.2f}° (need <45°)')
        if not prior_contrib:
            print(f'    PRIOR_EFFECT={prior_effect:.2f}% (need ≥5%)')
        if not station_contrib:
            print(f'    STATION_ID_EFFECT={station_effect:.2f}% (need ≥5%)')
    print('='*70)

if __name__ == '__main__':
    main()
