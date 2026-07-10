# -*- coding: utf-8 -*-
"""
Phase AZ1–AZ3 — Core Azimuth Validation
=========================================
AZ1: Circular Error Analysis
AZ2: Prior Ablation Analysis
AZ3: Station ID Ablation Analysis

FROZEN PROTOCOL — DO NOT MODIFY
Checkpoint: Bayesian/v9_5_best.pth
Dataset:    2026_blindtest_sanitized.csv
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

# =============================================================================
# Utility Functions
# =============================================================================

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def geodesic_bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y  = math.sin(dl) * math.cos(phi2)
    x  = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def circular_error(pred_deg, true_deg):
    """Minimum angular distance [0, 180]."""
    err = abs(pred_deg - true_deg) % 360
    return min(err, 360 - err)

def circular_mae(preds, trues):
    return float(np.mean([circular_error(p, t) for p, t in zip(preds, trues)]))

def circular_rmse(preds, trues):
    errs = [circular_error(p, t) for p, t in zip(preds, trues)]
    return float(np.sqrt(np.mean(np.array(errs)**2)))

def accuracy_within(preds, trues, threshold):
    errs = [circular_error(p, t) for p, t in zip(preds, trues)]
    return float(np.mean(np.array(errs) <= threshold))

def kl_divergence_circular(p_deg_list, q_deg_list, bins=36):
    """KL divergence between two sets of predicted angles (binned)."""
    edges = np.linspace(0, 360, bins+1)
    p_hist, _ = np.histogram(p_deg_list, bins=edges, density=True)
    q_hist, _ = np.histogram(q_deg_list, bins=edges, density=True)
    eps = 1e-10
    p_hist = p_hist + eps
    q_hist = q_hist + eps
    p_hist /= p_hist.sum()
    q_hist /= q_hist.sum()
    return float(np.sum(p_hist * np.log(p_hist / q_hist)))

def mean_abs_diff_circular(preds_a, preds_b):
    """Mean absolute circular difference between two prediction sets."""
    return float(np.mean([circular_error(a, b) for a, b in zip(preds_a, preds_b)]))

def load_v95():
    sys.path.insert(0, str(V95_PATH.parent))
    sys.path.insert(0, str(BASE / 'ScalogramV3_V8_Repository' / 'model'))
    sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location('V9_5_Bayesian_Model', str(V95_PATH))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MultiTaskScalogramV9_5_Bayesian, mod.azimuth_deg_from_sincos

def load_model_and_checkpoint():
    ModelClass, azimuth_fn = load_v95()
    model = ModelClass(num_stations=23)
    ckpt  = torch.load(str(V95_CKPT), map_location='cpu')
    sd    = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    ckpt_sha = sha256_file(V95_CKPT)
    return model, azimuth_fn, ckpt_sha

def build_h5_index():
    pattern = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
    idx = {}
    for f in sorted(H5_DIR.glob('*.h5')):
        m = pattern.match(f.name)
        if m:
            stn, date = m.group(1), m.group(2)
            idx.setdefault(date, []).append((stn, f))
    return idx

def load_catalog():
    df = pd.read_csv(CATALOG)
    if 'Event ID' in df.columns:
        df = df.rename(columns={'Event ID':'event_id','Date time':'timestamp'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df['date_str']  = df['timestamp'].dt.strftime('%Y%m%d')
    lat_col = next(c for c in df.columns if 'lat' in c.lower())
    lon_col = next(c for c in df.columns if 'lon' in c.lower())
    df = df.rename(columns={lat_col:'event_lat', lon_col:'event_lon'})
    return df

# =============================================================================
# Core Inference Engine
# =============================================================================

def run_inference_batch(model, azimuth_fn, df, h5_idx,
                        prior_mode='original',   # 'original'|'zero'|'random'
                        station_mode='original'  # 'original'|'zero'|'permuted'
                        ):
    """
    Run full inference on all events.
    prior_mode:   controls prior_vec input
    station_mode: controls station_id input
    Returns list of dicts with event_id, station, true_bearing, pred_bearing.
    """
    rows = []
    skipped = 0
    rng = np.random.default_rng(42)

    with torch.no_grad():
        for _, row in df.iterrows():
            date_str  = row['date_str']
            event_id  = row['event_id']
            event_lat = float(row['event_lat'])
            event_lon = float(row['event_lon'])

            if date_str not in h5_idx:
                skipped += 1
                continue

            for stn_name, h5_path in h5_idx[date_str]:
                if stn_name not in STATION_COORDINATES:
                    continue
                stn_lat, stn_lon = STATION_COORDINATES[stn_name]
                true_bearing = geodesic_bearing(stn_lat, stn_lon, event_lat, event_lon)

                try:
                    with h5py.File(str(h5_path), 'r') as hf:
                        t = np.array(hf['daily'][stn_name]['tensors'][0], dtype=np.float32)
                        c = np.array(hf['daily'][stn_name]['cosmic_features'][0], dtype=np.float32)
                    if t.std() <= 0:
                        continue

                    x_img    = torch.from_numpy(t).float().unsqueeze(0)
                    x_cosmic = torch.tensor([[c[0]/9.0, float(np.tanh(c[1]/50.0))]])

                    # Prior mode
                    if prior_mode == 'original':
                        pp = PRIORS / f'prior_{stn_name}.pt'
                        prior = torch.load(str(pp)).unsqueeze(0) if pp.exists() \
                                else torch.ones(1, 360)/360.0
                    elif prior_mode == 'zero':
                        prior = torch.zeros(1, 360)
                    elif prior_mode == 'random':
                        alpha = rng.exponential(1.0, 360).astype(np.float32)
                        alpha /= alpha.sum()
                        prior = torch.from_numpy(alpha).unsqueeze(0)

                    # Station ID mode
                    base_id = STATION_MAP.get(stn_name, 0)
                    if station_mode == 'original':
                        stn_id = base_id
                    elif station_mode == 'zero':
                        stn_id = 0
                    elif station_mode == 'permuted':
                        # Assign a different station ID (rotate by 11)
                        stn_id = ((base_id + 11) % 22) + 1

                    stn_tensor = torch.tensor([stn_id], dtype=torch.long)
                    _, _, azm_sincos, _ = model(x_img, x_cosmic, prior, stn_tensor)
                    pred_bearing = float(azimuth_fn(azm_sincos).item())
                    circ_err     = circular_error(pred_bearing, true_bearing)

                    rows.append({
                        'event_id':       event_id,
                        'station':        stn_name,
                        'true_bearing':   round(true_bearing, 2),
                        'predicted_bearing': round(pred_bearing, 2),
                        'circular_error': round(circ_err, 2),
                    })
                except Exception:
                    continue

    return rows, skipped

# =============================================================================
# AZ1 — Circular Error Analysis
# =============================================================================

def run_az1(model, azimuth_fn, df, h5_idx, ckpt_sha):
    print('\n' + '='*70)
    print('AZ1 — CIRCULAR ERROR ANALYSIS')
    print('='*70)

    rows, skipped = run_inference_batch(model, azimuth_fn, df, h5_idx,
                                        prior_mode='original', station_mode='original')
    print(f'  Pairs processed: {len(rows)}, skipped events: {skipped}')

    if not rows:
        print('  [ERROR] No data produced')
        return {}

    df_az = pd.DataFrame(rows)

    # Forensic validation
    nan_count = df_az.isnull().sum().sum()
    inf_count = np.isinf(df_az.select_dtypes(include=np.number).values).sum()
    dup_count = df_az.duplicated(subset=['event_id','station']).sum()
    print(f'  NaN count: {nan_count}')
    print(f'  Inf count: {inf_count}')
    print(f'  Duplicate pairs: {dup_count}')
    assert nan_count == 0, 'NaN detected in AZ1 output'
    assert inf_count == 0, 'Inf detected in AZ1 output'

    preds = df_az['predicted_bearing'].values
    trues = df_az['true_bearing'].values

    mce   = circular_mae(preds, trues)
    mdce  = float(np.median([circular_error(p,t) for p,t in zip(preds,trues)]))
    crmse = circular_rmse(preds, trues)
    acc15 = accuracy_within(preds, trues, 15)
    acc30 = accuracy_within(preds, trues, 30)
    acc45 = accuracy_within(preds, trues, 45)
    acc90 = accuracy_within(preds, trues, 90)

    # Decision rule
    if mce > 90:   strength = 'VERY_WEAK'
    elif mce > 45: strength = 'WEAK'
    elif mce > 30: strength = 'MODERATE'
    else:          strength = 'STRONG'

    print(f'\n  Mean Circular Error (MCE):    {mce:.2f}°')
    print(f'  Median Circular Error (MdCE): {mdce:.2f}°')
    print(f'  Circular RMSE (CRMSE):        {crmse:.2f}°')
    print(f'  Accuracy ±15°:  {acc15:.3f} ({acc15*100:.1f}%)')
    print(f'  Accuracy ±30°:  {acc30:.3f} ({acc30*100:.1f}%)')
    print(f'  Accuracy ±45°:  {acc45:.3f} ({acc45*100:.1f}%)')
    print(f'  Accuracy ±90°:  {acc90:.3f} ({acc90*100:.1f}%)')
    print(f'  AZ1 Strength:   {strength}')

    # Save CSV
    out_csv = DEBUG / 'azimuth_circular_error.csv'
    df_az.to_csv(out_csv, index=False)
    print(f'\n  Saved: {out_csv}')

    # Save summary
    summary = {
        'phase': 'AZ1', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'checkpoint_sha256': ckpt_sha, 'n_pairs': len(rows), 'n_skipped': skipped,
        'nan_count': int(nan_count), 'inf_count': int(inf_count), 'dup_count': int(dup_count),
        'MCE': mce, 'MdCE': mdce, 'CRMSE': crmse,
        'ACC_15': acc15, 'ACC_30': acc30, 'ACC_45': acc45, 'ACC_90': acc90,
        'AZ1_STRENGTH': strength,
    }
    with open(DEBUG / 'az1_results.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Write AZ1_SUMMARY.md
    md = f"""# AZ1 — Circular Error Analysis Summary

**Date:** {datetime.datetime.now(datetime.timezone.utc).isoformat()}
**Checkpoint:** v9_5_best.pth (SHA256: {ckpt_sha[:16]}...)
**Dataset:** 2026_blindtest_sanitized.csv
**Pairs evaluated:** {len(rows)}

## Results

| Metric | Value |
|--------|-------|
| Mean Circular Error (MCE) | {mce:.2f}° |
| Median Circular Error (MdCE) | {mdce:.2f}° |
| Circular RMSE (CRMSE) | {crmse:.2f}° |
| Accuracy ±15° | {acc15*100:.1f}% |
| Accuracy ±30° | {acc30*100:.1f}% |
| Accuracy ±45° | {acc45*100:.1f}% |
| Accuracy ±90° | {acc90*100:.1f}% |

## Verdict

**AZ1_STRENGTH = {strength}**

## Decision Rule

| MCE Range | Verdict |
|-----------|---------|
| > 90° | VERY_WEAK |
| 45°–90° | WEAK |
| 30°–45° | MODERATE |
| < 30° | STRONG |

## Forensic Validation

- NaN count: {nan_count}
- Inf count: {inf_count}
- Duplicate pairs: {dup_count}
"""
    with open(DEBUG / 'AZ1_SUMMARY.md', 'w') as f:
        f.write(md)
    print(f'  Saved: {DEBUG}/AZ1_SUMMARY.md')

    return summary

# =============================================================================
# AZ2 — Prior Ablation Analysis
# =============================================================================

def run_az2(model, azimuth_fn, df, h5_idx, ckpt_sha):
    print('\n' + '='*70)
    print('AZ2 — PRIOR ABLATION ANALYSIS')
    print('='*70)

    conditions = {
        'original': {'prior_mode': 'original', 'station_mode': 'original'},
        'zero':     {'prior_mode': 'zero',     'station_mode': 'original'},
        'random':   {'prior_mode': 'random',   'station_mode': 'original'},
    }

    results = {}
    for cond_name, kwargs in conditions.items():
        print(f'\n  Running condition: {cond_name}...')
        rows, _ = run_inference_batch(model, azimuth_fn, df, h5_idx, **kwargs)
        preds = [r['predicted_bearing'] for r in rows]
        trues = [r['true_bearing'] for r in rows]
        results[cond_name] = {
            'preds': preds, 'trues': trues,
            'mce':   circular_mae(preds, trues),
            'crmse': circular_rmse(preds, trues),
            'n':     len(rows),
        }
        print(f'    n={len(rows)}, MCE={results[cond_name]["mce"]:.2f}°, CRMSE={results[cond_name]["crmse"]:.2f}°')

    base = results['original']

    # Effect calculations
    def effect_pct(metric_changed, metric_base):
        return abs(metric_changed - metric_base) / (metric_base + 1e-10) * 100

    zero_mce_effect   = effect_pct(results['zero']['mce'],   base['mce'])
    random_mce_effect = effect_pct(results['random']['mce'], base['mce'])
    prior_effect      = max(zero_mce_effect, random_mce_effect)

    # MAD and KL
    mad_zero   = mean_abs_diff_circular(base['preds'], results['zero']['preds'])
    mad_random = mean_abs_diff_circular(base['preds'], results['random']['preds'])
    kl_zero    = kl_divergence_circular(base['preds'], results['zero']['preds'])
    kl_random  = kl_divergence_circular(base['preds'], results['random']['preds'])

    # Decision rule
    if prior_effect < 1:    importance = 'PRIOR_UNUSED'
    elif prior_effect < 5:  importance = 'PRIOR_WEAK'
    elif prior_effect < 15: importance = 'PRIOR_MODERATE'
    else:                   importance = 'PRIOR_STRONG'

    print(f'\n  Prior Effect (MCE change vs zero):   {zero_mce_effect:.2f}%')
    print(f'  Prior Effect (MCE change vs random): {random_mce_effect:.2f}%')
    print(f'  Prior Effect (max):                  {prior_effect:.2f}%')
    print(f'  MAD (original vs zero):              {mad_zero:.2f}°')
    print(f'  MAD (original vs random):            {mad_random:.2f}°')
    print(f'  KL (original vs zero):               {kl_zero:.4f}')
    print(f'  KL (original vs random):             {kl_random:.4f}')
    print(f'  PRIOR_IMPORTANCE: {importance}')

    # Build report CSV
    report_rows = []
    for cond_name in ['original', 'zero', 'random']:
        r = results[cond_name]
        for pred, true in zip(r['preds'], r['trues']):
            report_rows.append({'condition': cond_name, 'predicted_bearing': round(pred,2),
                                 'true_bearing': round(true,2),
                                 'circular_error': round(circular_error(pred,true),2)})
    df_report = pd.DataFrame(report_rows)
    out_csv = DEBUG / 'prior_ablation_report.csv'
    df_report.to_csv(out_csv, index=False)
    print(f'\n  Saved: {out_csv}')

    summary = {
        'phase': 'AZ2', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'checkpoint_sha256': ckpt_sha,
        'original_mce': base['mce'], 'original_crmse': base['crmse'],
        'zero_mce': results['zero']['mce'], 'zero_crmse': results['zero']['crmse'],
        'random_mce': results['random']['mce'], 'random_crmse': results['random']['crmse'],
        'zero_mce_effect_pct': zero_mce_effect, 'random_mce_effect_pct': random_mce_effect,
        'prior_effect_pct': prior_effect,
        'mad_vs_zero': mad_zero, 'mad_vs_random': mad_random,
        'kl_vs_zero': kl_zero, 'kl_vs_random': kl_random,
        'PRIOR_IMPORTANCE': importance,
        'PRIOR_CONTRIBUTES': prior_effect >= 5,
    }
    with open(DEBUG / 'az2_results.json', 'w') as f:
        json.dump(summary, f, indent=2)

    return summary

# =============================================================================
# AZ3 — Station ID Ablation Analysis
# =============================================================================

def run_az3(model, azimuth_fn, df, h5_idx, ckpt_sha):
    print('\n' + '='*70)
    print('AZ3 — STATION ID ABLATION ANALYSIS')
    print('='*70)

    conditions = {
        'original': {'prior_mode': 'original', 'station_mode': 'original'},
        'zero':     {'prior_mode': 'original', 'station_mode': 'zero'},
        'permuted': {'prior_mode': 'original', 'station_mode': 'permuted'},
    }

    results = {}
    for cond_name, kwargs in conditions.items():
        print(f'\n  Running condition: {cond_name}...')
        rows, _ = run_inference_batch(model, azimuth_fn, df, h5_idx, **kwargs)
        preds = [r['predicted_bearing'] for r in rows]
        trues = [r['true_bearing'] for r in rows]
        results[cond_name] = {
            'preds': preds, 'trues': trues, 'rows': rows,
            'mce':   circular_mae(preds, trues),
            'crmse': circular_rmse(preds, trues),
            'n':     len(rows),
        }
        print(f'    n={len(rows)}, MCE={results[cond_name]["mce"]:.2f}°, CRMSE={results[cond_name]["crmse"]:.2f}°')

    base = results['original']

    def effect_pct(metric_changed, metric_base):
        return abs(metric_changed - metric_base) / (metric_base + 1e-10) * 100

    zero_effect     = effect_pct(results['zero']['mce'],     base['mce'])
    permuted_effect = effect_pct(results['permuted']['mce'], base['mce'])
    station_effect  = max(zero_effect, permuted_effect)

    mad_zero     = mean_abs_diff_circular(base['preds'], results['zero']['preds'])
    mad_permuted = mean_abs_diff_circular(base['preds'], results['permuted']['preds'])
    kl_zero      = kl_divergence_circular(base['preds'], results['zero']['preds'])
    kl_permuted  = kl_divergence_circular(base['preds'], results['permuted']['preds'])

    if station_effect < 1:    importance = 'STATION_ID_UNUSED'
    elif station_effect < 5:  importance = 'STATION_ID_WEAK'
    elif station_effect < 15: importance = 'STATION_ID_MODERATE'
    else:                     importance = 'STATION_ID_STRONG'

    print(f'\n  Station Effect (MCE change vs zero):     {zero_effect:.2f}%')
    print(f'  Station Effect (MCE change vs permuted): {permuted_effect:.2f}%')
    print(f'  Station Effect (max):                    {station_effect:.2f}%')
    print(f'  MAD (original vs zero):                  {mad_zero:.2f}°')
    print(f'  MAD (original vs permuted):              {mad_permuted:.2f}°')
    print(f'  KL (original vs zero):                   {kl_zero:.4f}')
    print(f'  KL (original vs permuted):               {kl_permuted:.4f}')
    print(f'  STATION_ID_IMPORTANCE: {importance}')

    # Per-station embedding sensitivity
    print('\n  Per-station sensitivity:')
    station_stats = {}
    for stn in STATION_COORDINATES:
        stn_rows = [r for r in base['rows'] if r['station'] == stn]
        if stn_rows:
            stn_preds = [r['predicted_bearing'] for r in stn_rows]
            station_stats[stn] = {
                'n': len(stn_preds),
                'mean_prediction': round(float(np.mean(stn_preds)), 2),
                'std_prediction':  round(float(np.std(stn_preds)), 2),
                'mean_error':      round(float(np.mean([r['circular_error'] for r in stn_rows])), 2),
            }
            print(f'    {stn}: n={station_stats[stn]["n"]} mean={station_stats[stn]["mean_prediction"]:.1f}° std={station_stats[stn]["std_prediction"]:.1f}° MCE={station_stats[stn]["mean_error"]:.1f}°')

    # Build report CSV
    report_rows = []
    for cond_name in ['original', 'zero', 'permuted']:
        r = results[cond_name]
        for pred, true in zip(r['preds'], r['trues']):
            report_rows.append({'condition': cond_name, 'predicted_bearing': round(pred,2),
                                 'true_bearing': round(true,2),
                                 'circular_error': round(circular_error(pred,true),2)})
    df_report = pd.DataFrame(report_rows)
    out_csv = DEBUG / 'stationid_ablation_report.csv'
    df_report.to_csv(out_csv, index=False)
    print(f'\n  Saved: {out_csv}')

    summary = {
        'phase': 'AZ3', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'checkpoint_sha256': ckpt_sha,
        'original_mce': base['mce'], 'original_crmse': base['crmse'],
        'zero_mce': results['zero']['mce'], 'zero_crmse': results['zero']['crmse'],
        'permuted_mce': results['permuted']['mce'], 'permuted_crmse': results['permuted']['crmse'],
        'zero_effect_pct': zero_effect, 'permuted_effect_pct': permuted_effect,
        'station_id_effect_pct': station_effect,
        'mad_vs_zero': mad_zero, 'mad_vs_permuted': mad_permuted,
        'kl_vs_zero': kl_zero, 'kl_vs_permuted': kl_permuted,
        'STATION_ID_IMPORTANCE': importance,
        'STATION_ID_CONTRIBUTES': station_effect >= 5,
        'per_station_stats': station_stats,
    }
    with open(DEBUG / 'az3_results.json', 'w') as f:
        json.dump(summary, f, indent=2)

    return summary

# =============================================================================
# Final Verdict + Main
# =============================================================================

def compute_final_verdict(az1, az2, az3):
    mce              = az1['MCE']
    prior_effect     = az2['prior_effect_pct']
    station_effect   = az3['station_id_effect_pct']

    azimuth_valid    = mce < 90          # not completely random
    prior_contrib    = prior_effect >= 5
    station_contrib  = station_effect >= 5
    adds_info        = (mce < 45) or prior_contrib or station_contrib

    return {
        'AZIMUTH_HEAD_VALID':          azimuth_valid,
        'PRIOR_CONTRIBUTES':           prior_contrib,
        'STATION_ID_CONTRIBUTES':      station_contrib,
        'V95_AZIMUTH_ADDS_INFORMATION': adds_info,
        'AZ1_MCE':                     round(mce, 2),
        'AZ1_CRMSE':                   round(az1['CRMSE'], 2),
        'AZ1_ACC_30':                  round(az1['ACC_30'], 4),
        'AZ1_ACC_45':                  round(az1['ACC_45'], 4),
        'AZ1_ACC_90':                  round(az1['ACC_90'], 4),
        'AZ1_STRENGTH':                az1['AZ1_STRENGTH'],
        'PRIOR_EFFECT_PCT':            round(prior_effect, 2),
        'PRIOR_IMPORTANCE':            az2['PRIOR_IMPORTANCE'],
        'STATION_ID_EFFECT_PCT':       round(station_effect, 2),
        'STATION_ID_IMPORTANCE':       az3['STATION_ID_IMPORTANCE'],
    }


def main():
    print('='*70)
    print('  PHASE AZ1–AZ3 — CORE AZIMUTH VALIDATION')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)

    # Verify checkpoint exists
    if not V95_CKPT.is_file():
        print(f'[FATAL] Checkpoint not found: {V95_CKPT}')
        return

    ckpt_sha = sha256_file(V95_CKPT)
    cat_sha  = sha256_file(CATALOG)
    print(f'  Checkpoint SHA256: {ckpt_sha[:32]}...')
    print(f'  Catalog SHA256:    {cat_sha[:32]}...')

    # Load model once
    print('\n  Loading V9.5 model...')
    model, azimuth_fn, _ = load_model_and_checkpoint()
    print(f'  Model: {model.__class__.__name__}')

    # Load data once
    df    = load_catalog()
    h5_idx = build_h5_index()
    print(f'  Events: {len(df)}, HDF5 dates: {len(h5_idx)}')

    # Run phases
    az1 = run_az1(model, azimuth_fn, df, h5_idx, ckpt_sha)
    az2 = run_az2(model, azimuth_fn, df, h5_idx, ckpt_sha)
    az3 = run_az3(model, azimuth_fn, df, h5_idx, ckpt_sha)

    # Final verdict
    verdict = compute_final_verdict(az1, az2, az3)

    out_json = DEBUG / 'az1_az3_final_verdict.json'
    with open(out_json, 'w') as f:
        json.dump({
            'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'checkpoint_sha256': ckpt_sha,
            'catalog_sha256': cat_sha,
            'verdict': verdict,
            'az1': az1, 'az2': az2, 'az3': az3,
        }, f, indent=2)
    print(f'\n  Saved: {out_json}')

    # ── Required Final Output ──────────────────────────────────────────────
    print('\n' + '='*70)
    print('  REQUIRED FINAL OUTPUT')
    print('='*70)
    print(f"{'Metric':<35} {'Value'}")
    print('-'*55)
    print(f"{'AZ1_MCE':<35} {verdict['AZ1_MCE']:.2f}°")
    print(f"{'AZ1_CRMSE':<35} {verdict['AZ1_CRMSE']:.2f}°")
    print(f"{'AZ1_ACC_30':<35} {verdict['AZ1_ACC_30']*100:.1f}%")
    print(f"{'AZ1_ACC_45':<35} {verdict['AZ1_ACC_45']*100:.1f}%")
    print(f"{'AZ1_ACC_90':<35} {verdict['AZ1_ACC_90']*100:.1f}%")
    print(f"{'PRIOR_EFFECT':<35} {verdict['PRIOR_EFFECT_PCT']:.2f}%")
    print(f"{'PRIOR_IMPORTANCE':<35} {verdict['PRIOR_IMPORTANCE']}")
    print(f"{'STATION_ID_EFFECT':<35} {verdict['STATION_ID_EFFECT_PCT']:.2f}%")
    print(f"{'STATION_ID_IMPORTANCE':<35} {verdict['STATION_ID_IMPORTANCE']}")
    print('-'*55)
    print(f"{'AZIMUTH_HEAD_VALID':<35} {'YES' if verdict['AZIMUTH_HEAD_VALID'] else 'NO'}")
    print(f"{'PRIOR_CONTRIBUTES':<35} {'YES' if verdict['PRIOR_CONTRIBUTES'] else 'NO'}")
    print(f"{'STATION_ID_CONTRIBUTES':<35} {'YES' if verdict['STATION_ID_CONTRIBUTES'] else 'NO'}")
    print(f"{'V95_AZIMUTH_ADDS_INFORMATION':<35} {'YES' if verdict['V95_AZIMUTH_ADDS_INFORMATION'] else 'NO'}")
    print('='*70)

    if verdict['V95_AZIMUTH_ADDS_INFORMATION']:
        print('\n  → Proceed to AZ4 (Information Gain) and AZ5 (Spatial Consistency)')
    else:
        print('\n  → V95_AZIMUTH_ADDS_INFORMATION = NO')
        print('    Blockers:')
        if not (az1['MCE'] < 45):
            print(f'      MCE = {az1["MCE"]:.2f}° (need < 45°)')
        if not verdict['PRIOR_CONTRIBUTES']:
            print(f'      PRIOR_EFFECT = {verdict["PRIOR_EFFECT_PCT"]:.2f}% (need ≥ 5%)')
        if not verdict['STATION_ID_CONTRIBUTES']:
            print(f'      STATION_ID_EFFECT = {verdict["STATION_ID_EFFECT_PCT"]:.2f}% (need ≥ 5%)')
    print('='*70)


if __name__ == '__main__':
    main()
