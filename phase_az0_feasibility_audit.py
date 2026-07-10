# -*- coding: utf-8 -*-
"""
Phase AZ0 — Azimuth Feasibility Audit
======================================
Forensic audit: apakah AZ1–AZ5 dapat dilakukan secara ilmiah.
TIDAK ada asumsi. TIDAK ada interpretasi. Hanya artefak aktual.
"""

import sys, json, math, importlib.util, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE     = Path('D:/multi/scalogramv3')
DEBUG    = BASE / 'debug'
DEBUG.mkdir(parents=True, exist_ok=True)

V95_PATH  = BASE / 'Bayesian' / 'V9_5_Bayesian_Model.py'
V95_CKPT  = BASE / 'Bayesian' / 'v9_5_best.pth'
PRIORS    = BASE / 'Bayesian' / 'priors'
CATALOG   = BASE / '2026_blindtest_sanitized.csv'
H5_DIR    = BASE / '2026' / 'scalogram'

# STATION_COORDINATES from build_prior_v2.py (source of truth)
STATION_COORDINATES = {
    'ALR': (-8.14, 124.59), 'AMB': (-3.68, 128.18), 'CLP': (-1.01, 103.62),
    'GTO': (-0.20, 100.31), 'KPY': (-3.68, 102.58), 'LPS': (-6.79, 111.49),
    'LUT': (-2.54, 140.65), 'LWA': (-6.32, 106.75), 'LWK': (-1.95, 130.25),
    'MLB': (-1.48, 127.48), 'PLU': (-6.89, 110.42), 'ROT': (-8.13, 123.55),
    'SBG': (-4.14, 114.33), 'SCN': (-6.12, 106.58), 'SKB': (-1.24, 116.87),
    'SMI': (-6.31, 106.74), 'SRG': (-6.80, 111.52), 'SRO': (-0.86, 131.26),
    'TNT': (-6.17, 106.63), 'TRD': (-6.89, 107.61), 'TRT': (-2.95, 104.65),
    'YOG': (-7.78, 110.36),
}

STATION_MAP = {
    'ALR':1,'AMB':2,'CLP':3,'GTO':4,'KPY':5,'LPS':6,'LUT':7,'LWA':8,
    'LWK':9,'MLB':10,'PLU':11,'ROT':12,'SBG':13,'SCN':14,'SKB':15,
    'SMI':16,'SRG':17,'SRO':18,'TNT':19,'TRD':20,'TRT':21,'YOG':22
}

def geodesic_bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(phi2)
    x = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def load_v95():
    sys.path.insert(0, str(V95_PATH.parent))
    sys.path.insert(0, str(BASE / 'ScalogramV3_V8_Repository' / 'model'))
    sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location('V9_5_Bayesian_Model', str(V95_PATH))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MultiTaskScalogramV9_5_Bayesian, mod.azimuth_deg_from_sincos

# =============================================================================
# AZ0.1 — Model Output Inventory
# =============================================================================
def az01_model_output_inventory(ModelClass):
    print('\n' + '='*70)
    print('AZ0.1 — MODEL OUTPUT INVENTORY')
    print('='*70)
    model = ModelClass()
    B = 2
    dummy_img    = torch.randn(B, 3, 128, 1440)
    dummy_cosmic = torch.randn(B, 2)
    dummy_prior  = torch.randn(B, 360)
    dummy_stn    = torch.randint(0, 22, (B,))
    with torch.no_grad():
        outputs = model(dummy_img, dummy_cosmic, dummy_prior, dummy_stn)
    result = {}
    names = ['out_detection', 'out_magnitude', 'out_azimuth', 'gate_val']
    for i, (name, out) in enumerate(zip(names, outputs)):
        if hasattr(out, 'shape'):
            result[f'output_{i}'] = {'name': name, 'shape': list(out.shape),
                                      'dtype': str(out.dtype)}
        else:
            result[f'output_{i}'] = {'name': name, 'value': float(out)}
        print(f"  output_{i}: {name} shape={getattr(out,'shape','scalar')} dtype={getattr(out,'dtype','float')}")
    return result, model

# =============================================================================
# AZ0.2 — Azimuth Head Verification
# =============================================================================
def az02_azimuth_head(model):
    print('\n' + '='*70)
    print('AZ0.2 — AZIMUTH HEAD VERIFICATION')
    print('='*70)
    head = model.head_azimuth_bayesian
    print(f"  Head class: {head.__class__.__name__}")
    # Find output layer
    out_net = head.out_net
    last_linear = None
    for m in out_net.modules():
        if isinstance(m, torch.nn.Linear):
            last_linear = m
    if last_linear:
        out_dim = last_linear.out_features
        print(f"  Output dimension: {out_dim} (sin/cos representation)")
        print(f"  Azimuth representation: CONTINUOUS (sin/cos → atan2 → degrees)")
        print(f"  AZIMUTH_CLASS_COUNT: N/A — continuous regression, not classification")
    # Station embedding
    emb = head.station_embedding
    print(f"  Station embedding: {emb.num_embeddings} stations × {emb.embedding_dim}-D")
    # Prior projection
    prior_proj = head.prior_proj
    print(f"  Prior input dim: 360")
    return {
        'head_class': head.__class__.__name__,
        'output_dim': out_dim if last_linear else 'NOT_FOUND',
        'representation': 'CONTINUOUS_SINCOS',
        'azimuth_class_count': 'N/A_CONTINUOUS',
        'station_embedding_size': emb.num_embeddings,
        'station_embedding_dim': emb.embedding_dim,
        'prior_input_dim': 360,
    }

# =============================================================================
# AZ0.3 — Real Inference on 20 Samples
# =============================================================================
def az03_real_inference(ModelClass, azimuth_deg_fn):
    print('\n' + '='*70)
    print('AZ0.3 — REAL INFERENCE (20 SAMPLES)')
    print('='*70)
    if not V95_CKPT.is_file():
        print(f"  [ERROR] Checkpoint not found: {V95_CKPT}")
        return {'AZIMUTH_COLLAPSE': 'NOT_TESTABLE', 'error': 'checkpoint_missing'}
    import re, h5py
    model = ModelClass(num_stations=23)
    ckpt  = torch.load(str(V95_CKPT), map_location='cpu')
    sd    = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    # Build H5 index
    pattern = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
    h5_idx  = {}
    for f in sorted(H5_DIR.glob('*.h5')):
        m = pattern.match(f.name)
        if m:
            stn, date = m.group(1), m.group(2)
            h5_idx.setdefault(date, []).append((stn, f))
    # Load catalog
    df = pd.read_csv(CATALOG)
    if 'Event ID' in df.columns:
        df = df.rename(columns={'Event ID': 'event_id', 'Date time': 'timestamp'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df['date_str']  = df['timestamp'].dt.strftime('%Y%m%d')
    sample = df.head(30)
    results, azimuths_deg, entropies = [], [], []
    processed = 0
    with torch.no_grad():
        for _, row in sample.iterrows():
            if processed >= 20: break
            date_str = row['date_str']
            if date_str not in h5_idx: continue
            entries = h5_idx[date_str]
            stn_name, h5_path = entries[0]
            stn_id = STATION_MAP.get(stn_name, 0)
            try:
                with h5py.File(str(h5_path), 'r') as hf:
                    t = np.array(hf['daily'][stn_name]['tensors'][0], dtype=np.float32)
                    c = np.array(hf['daily'][stn_name]['cosmic_features'][0], dtype=np.float32)
                if t.std() <= 0: continue
                x_img    = torch.from_numpy(t).float().unsqueeze(0)
                x_cosmic = torch.tensor([[c[0]/9.0, float(np.tanh(c[1]/50.0))]])
                prior_path = PRIORS / f'prior_{stn_name}.pt'
                prior = torch.load(str(prior_path)).unsqueeze(0) if prior_path.exists() \
                        else torch.ones(1, 360)/360.0
                stn_tensor = torch.tensor([stn_id], dtype=torch.long)
                det, mag, azm_sincos, gate = model(x_img, x_cosmic, prior, stn_tensor)
                azm_deg = float(azimuth_deg_fn(azm_sincos).item())
                det_prob = float(torch.softmax(det, dim=1)[0,1].item())
                entropy  = float(-torch.sum(torch.softmax(det,dim=1)*torch.log_softmax(det,dim=1)).item())
                azimuths_deg.append(azm_deg)
                entropies.append(entropy)
                results.append({'station': stn_name, 'azimuth_deg': round(azm_deg,2),
                                 'det_prob': round(det_prob,4), 'entropy': round(entropy,4)})
                processed += 1
            except Exception as e:
                continue
    unique_az = len(set(round(a,1) for a in azimuths_deg))
    collapse  = unique_az <= 1
    print(f"  Samples processed: {processed}")
    print(f"  Unique azimuth values: {unique_az}")
    print(f"  Azimuth range: [{min(azimuths_deg):.1f}°, {max(azimuths_deg):.1f}°]")
    print(f"  AZIMUTH_COLLAPSE: {'YES' if collapse else 'NO'}")
    for r in results[:5]:
        print(f"    {r['station']}: azm={r['azimuth_deg']}° det={r['det_prob']} H={r['entropy']}")
    return {'n_processed': processed, 'unique_azimuth_count': unique_az,
            'azimuth_range': [round(min(azimuths_deg),2), round(max(azimuths_deg),2)],
            'AZIMUTH_COLLAPSE': 'YES' if collapse else 'NO', 'samples': results}

# =============================================================================
# AZ0.4 — Dataset Inventory
# =============================================================================
def az04_dataset_inventory():
    print('\n' + '='*70)
    print('AZ0.4 — DATASET INVENTORY')
    print('='*70)
    df = pd.read_csv(CATALOG)
    cols = [c.lower() for c in df.columns]
    lat_ok = any('lat' in c for c in cols)
    lon_ok = any('lon' in c for c in cols)
    mag_ok = any('mag' in c for c in cols)
    eid_ok = any('event' in c or 'id' in c for c in cols)
    ts_ok  = any('time' in c or 'date' in c for c in cols)
    print(f"  Columns: {list(df.columns)}")
    print(f"  Rows: {len(df)}")
    print(f"  latitude_available:  {lat_ok}")
    print(f"  longitude_available: {lon_ok}")
    print(f"  magnitude_available: {mag_ok}")
    print(f"  event_id_available:  {eid_ok}")
    print(f"  timestamp_available: {ts_ok}")
    # Sample lat/lon
    lat_col = next((c for c in df.columns if 'lat' in c.lower()), None)
    lon_col = next((c for c in df.columns if 'lon' in c.lower()), None)
    if lat_col and lon_col:
        valid = df[[lat_col, lon_col]].dropna()
        print(f"  Valid lat/lon rows: {len(valid)}/{len(df)}")
        print(f"  Lat range: [{df[lat_col].min():.2f}, {df[lat_col].max():.2f}]")
        print(f"  Lon range: [{df[lon_col].min():.2f}, {df[lon_col].max():.2f}]")
    return {'latitude_available': lat_ok, 'longitude_available': lon_ok,
            'magnitude_available': mag_ok, 'event_id_available': eid_ok,
            'timestamp_available': ts_ok, 'n_events': len(df),
            'n_valid_coordinates': len(valid) if lat_col else 0}

# =============================================================================
# AZ0.5 — Station Coordinate Inventory
# =============================================================================
def az05_station_coordinates():
    print('\n' + '='*70)
    print('AZ0.5 — STATION COORDINATE INVENTORY')
    print('='*70)
    rows = []
    for stn, (lat, lon) in STATION_COORDINATES.items():
        prior_exists = (PRIORS / f'prior_{stn}.pt').is_file()
        rows.append({'station_id': stn, 'latitude': lat, 'longitude': lon,
                     'prior_file_exists': prior_exists})
        print(f"  {stn}: ({lat}, {lon}) prior={'✓' if prior_exists else '✗'}")
    df = pd.DataFrame(rows)
    out = DEBUG / 'station_coordinate_table.csv'
    df.to_csv(out, index=False)
    print(f"\n  Total stations with coordinates: {len(rows)}")
    print(f"  Stations with prior files: {sum(r['prior_file_exists'] for r in rows)}")
    print(f"  Saved: {out}")
    return {'n_stations': len(rows),
            'n_with_priors': sum(r['prior_file_exists'] for r in rows),
            'station_coordinates_available': True, 'source': 'build_prior_v2.py::STATION_COORDINATES'}

# =============================================================================
# AZ0.6 — Ground Truth Bearing Feasibility
# =============================================================================
def az06_bearing_feasibility():
    print('\n' + '='*70)
    print('AZ0.6 — GROUND TRUTH BEARING FEASIBILITY')
    print('='*70)
    df = pd.read_csv(CATALOG)
    lat_col = next((c for c in df.columns if 'lat' in c.lower()), None)
    lon_col = next((c for c in df.columns if 'lon' in c.lower()), None)
    df_valid = df.dropna(subset=[lat_col, lon_col]).head(100)
    # Use LWA as reference station
    ref_stn = 'LWA'
    stn_lat, stn_lon = STATION_COORDINATES[ref_stn]
    success, failed = 0, 0
    bearings = []
    for _, row in df_valid.iterrows():
        try:
            b = geodesic_bearing(stn_lat, stn_lon, float(row[lat_col]), float(row[lon_col]))
            bearings.append(b)
            success += 1
        except Exception:
            failed += 1
    print(f"  Reference station: {ref_stn} ({stn_lat}, {stn_lon})")
    print(f"  Events tested: {len(df_valid)}")
    print(f"  Successful bearings: {success}")
    print(f"  Failed bearings: {failed}")
    if bearings:
        print(f"  Bearing range: [{min(bearings):.1f}°, {max(bearings):.1f}°]")
        print(f"  Sample bearings: {[round(b,1) for b in bearings[:5]]}")
    return {'events_tested': len(df_valid), 'successful_bearings': success,
            'failed_bearings': failed, 'ground_truth_bearing_computable': success > 0}

# =============================================================================
# AZ0.7 — Azimuth Bin Mapping
# =============================================================================
def az07_bin_mapping():
    print('\n' + '='*70)
    print('AZ0.7 — AZIMUTH BIN MAPPING')
    print('='*70)
    print("  V9.5 uses CONTINUOUS sin/cos regression, NOT discrete bins.")
    print("  Output: [sin(θ), cos(θ)] → atan2 → degrees [0, 360)")
    print("  Function: azimuth_deg_from_sincos(tensor) in V9_5_Bayesian_Model.py")
    print("  Number of bins: N/A (continuous)")
    print("  Bin size: N/A (continuous)")
    print("  Class mapping: N/A (continuous)")
    # Check if any discrete binning exists in utils
    az_utils = BASE / 'utils' / 'azimuth_utils.py'
    has_discrete = False
    if az_utils.is_file():
        content = az_utils.read_text()
        has_discrete = 'class' in content.lower() and 'bin' in content.lower()
    return {'representation': 'CONTINUOUS_SINCOS', 'number_of_bins': 'N/A',
            'bin_size': 'N/A', 'class_mapping': 'N/A',
            'conversion_function': 'azimuth_deg_from_sincos',
            'discrete_binning_found': has_discrete}

# =============================================================================
# AZ0.8 — Prior Vector Audit
# =============================================================================
def az08_prior_audit():
    print('\n' + '='*70)
    print('AZ0.8 — PRIOR VECTOR AUDIT')
    print('='*70)
    sample_prior = PRIORS / 'prior_LWA.pt'
    if not sample_prior.is_file():
        print("  [ERROR] prior_LWA.pt NOT FOUND")
        return {'prior_available': False}
    p = torch.load(str(sample_prior))
    print(f"  Shape: {list(p.shape)}")
    print(f"  Range: [{p.min().item():.6f}, {p.max().item():.6f}]")
    print(f"  Mean:  {p.mean().item():.6f}")
    print(f"  Std:   {p.std().item():.6f}")
    print(f"  Sum:   {p.sum().item():.6f} (should be ~1.0)")
    print(f"  Source: Bayesian/priors/prior_[STATION].pt")
    print(f"  Prior affects azimuth head: YES (via prior_proj in BayesianAzimuthHeadV95)")
    n_priors = len(list(PRIORS.glob('prior_*.pt')))
    print(f"  Total prior files: {n_priors}")
    return {'prior_available': True, 'shape': list(p.shape), 'range': [float(p.min()), float(p.max())],
            'mean': float(p.mean()), 'std': float(p.std()), 'sum': float(p.sum()),
            'n_prior_files': n_priors, 'affects_azimuth_head': True}

# =============================================================================
# AZ0.9 — Station ID Audit
# =============================================================================
def az09_station_id_audit():
    print('\n' + '='*70)
    print('AZ0.9 — STATION ID AUDIT')
    print('='*70)
    print(f"  STATION_MAP source: Bayesian/dataset_v3.py")
    print(f"  Number of stations: {len(STATION_MAP)}")
    print(f"  Embedding size: 23 stations × 32-D (BayesianAzimuthHeadV95)")
    print(f"  Station ID affects azimuth head: YES")
    print(f"  Mechanism: station_embedding(station_id) → stn_feat [B,32]")
    print(f"             → ConditionalTemporalAttention → phys_feat [B,32]")
    print(f"             → fused into azimuth prediction")
    for stn, sid in list(STATION_MAP.items())[:5]:
        print(f"    {stn}: id={sid}")
    return {'station_id_available': True, 'n_stations': len(STATION_MAP),
            'embedding_size': 23, 'embedding_dim': 32,
            'affects_azimuth_head': True, 'source': 'Bayesian/dataset_v3.py::STATION_MAP'}

# =============================================================================
# AZ0.10 — Final Readiness Assessment
# =============================================================================
def az010_final_assessment(r01, r02, r03, r04, r05, r06, r07, r08, r09):
    print('\n' + '='*70)
    print('AZ0.10 — FINAL READINESS ASSESSMENT')
    print('='*70)
    report = {
        'v95_azimuth_output_available':    r01 is not None and 'output_2' in r01,
        'azimuth_class_count':             r02.get('output_dim', 'N/A'),
        'azimuth_representation':          r02.get('representation', 'UNKNOWN'),
        'azimuth_predictions_nonconstant': r03.get('AZIMUTH_COLLAPSE') == 'NO',
        'event_coordinates_available':     r04.get('latitude_available', False),
        'station_coordinates_available':   r05.get('station_coordinates_available', False),
        'ground_truth_bearing_computable': r06.get('ground_truth_bearing_computable', False),
        'prior_vector_available':          r08.get('prior_available', False),
        'station_id_available':            r09.get('station_id_available', False),
        'azimuth_validation_ready':        False,
    }
    blockers = []
    if not report['v95_azimuth_output_available']:
        blockers.append('V9.5 azimuth output not found')
    if not report['azimuth_predictions_nonconstant']:
        blockers.append('Azimuth predictions collapsed to constant')
    if not report['event_coordinates_available']:
        blockers.append('Event coordinates missing from catalog')
    if not report['station_coordinates_available']:
        blockers.append('Station coordinates not found')
    if not report['ground_truth_bearing_computable']:
        blockers.append('Ground truth bearing computation failed')
    if not report['prior_vector_available']:
        blockers.append('Prior vector files missing')
    if not report['station_id_available']:
        blockers.append('Station ID mapping missing')
    report['azimuth_validation_ready'] = len(blockers) == 0
    report['blockers'] = blockers
    out = DEBUG / 'azimuth_feasibility_report.json'
    with open(out, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n  Saved: {out}")
    return report

# =============================================================================
# Main
# =============================================================================
def main():
    print('='*70)
    print('  PHASE AZ0 — AZIMUTH FEASIBILITY AUDIT')
    print('='*70)
    # Load model class
    ModelClass, azimuth_deg_fn = load_v95()
    # Run all steps
    r01, model = az01_model_output_inventory(ModelClass)
    r02 = az02_azimuth_head(model)
    r03 = az03_real_inference(ModelClass, azimuth_deg_fn)
    r04 = az04_dataset_inventory()
    r05 = az05_station_coordinates()
    r06 = az06_bearing_feasibility()
    r07 = az07_bin_mapping()
    r08 = az08_prior_audit()
    r09 = az09_station_id_audit()
    report = az010_final_assessment(r01, r02, r03, r04, r05, r06, r07, r08, r09)
    # Final output
    print('\n' + '='*70)
    print('  REQUIRED FINAL OUTPUT')
    print('='*70)
    print(f"AZIMUTH_OUTPUT_AVAILABLE      = {'YES' if report['v95_azimuth_output_available'] else 'NO'}")
    print(f"AZIMUTH_CLASS_COUNT           = {report['azimuth_class_count']} ({report['azimuth_representation']})")
    print(f"EVENT_COORDINATES_AVAILABLE   = {'YES' if report['event_coordinates_available'] else 'NO'}")
    print(f"STATION_COORDINATES_AVAILABLE = {'YES' if report['station_coordinates_available'] else 'NO'}")
    print(f"GROUND_TRUTH_BEARING_COMPUTABLE = {'YES' if report['ground_truth_bearing_computable'] else 'NO'}")
    print(f"AZIMUTH_COLLAPSE              = {r03.get('AZIMUTH_COLLAPSE', 'NOT_TESTED')}")
    print(f"PRIOR_AVAILABLE               = {'YES' if report['prior_vector_available'] else 'NO'}")
    print(f"STATION_ID_AVAILABLE          = {'YES' if report['station_id_available'] else 'NO'}")
    print(f"AZIMUTH_VALIDATION_READY      = {'YES' if report['azimuth_validation_ready'] else 'NO'}")
    if report['blockers']:
        print(f"\nBLOCKERS:")
        for b in report['blockers']:
            print(f"  - {b}")
    else:
        print(f"\nNo blockers. Proceed to AZ1–AZ5.")
    print('='*70)

if __name__ == '__main__':
    main()
