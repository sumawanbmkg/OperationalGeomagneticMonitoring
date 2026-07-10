# Run AZ3 only — import from fast module
import sys, json, datetime, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch

warnings.filterwarnings('ignore')
np.random.seed(42); torch.manual_seed(42)

# Import helpers from fast module
spec = importlib.util.spec_from_file_location(
    'az_fast', Path('D:/multi/scalogramv3/phase_az1_az3_fast.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

DEBUG = Path('D:/multi/scalogramv3/debug')
ckpt_sha = m.sha256_file(m.V95_CKPT)
ModelClass, azimuth_fn = m.load_v95()
model = ModelClass(num_stations=23)
ckpt  = torch.load(str(m.V95_CKPT), map_location='cpu')
model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=True)
model.eval()
df     = m.load_catalog()
h5_idx = m.build_h5_index()

az3 = m.run_az3(model, azimuth_fn, df, h5_idx, ckpt_sha)

# Also produce final verdict combining all three
az1 = json.load(open(DEBUG/'az1_results.json'))
az2 = json.load(open(DEBUG/'az2_results.json'))

mce            = az1['MCE']
prior_effect   = az2['prior_effect_pct']
station_effect = az3['station_id_effect_pct']
adds_info      = (mce < 45) or (prior_effect >= 5) or (station_effect >= 5)

verdict = {
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'checkpoint_sha256': ckpt_sha,
    'AZ1_MCE': round(mce,2), 'AZ1_CRMSE': round(az1['CRMSE'],2),
    'AZ1_ACC_30': round(az1['ACC_30'],4), 'AZ1_ACC_45': round(az1['ACC_45'],4),
    'AZ1_ACC_90': round(az1['ACC_90'],4), 'AZ1_STRENGTH': az1['AZ1_STRENGTH'],
    'PRIOR_EFFECT': round(prior_effect,2), 'PRIOR_IMPORTANCE': az2['PRIOR_IMPORTANCE'],
    'STATION_ID_EFFECT': round(station_effect,2),
    'STATION_ID_IMPORTANCE': az3['STATION_ID_IMPORTANCE'],
    'AZIMUTH_HEAD_VALID': mce < 90,
    'PRIOR_CONTRIBUTES': prior_effect >= 5,
    'STATION_ID_CONTRIBUTES': station_effect >= 5,
    'V95_AZIMUTH_ADDS_INFORMATION': adds_info,
}
json.dump(verdict, open(DEBUG/'az1_az3_final_verdict.json','w'), indent=2)

print('\n'+'='*70)
print('  REQUIRED FINAL OUTPUT')
print('='*70)
print(f"{'Metric':<35} Value")
print('-'*55)
for k,v in [
    ('AZ1_MCE', f"{mce:.2f}°"),
    ('AZ1_CRMSE', f"{az1['CRMSE']:.2f}°"),
    ('AZ1_ACC_30', f"{az1['ACC_30']*100:.1f}%"),
    ('AZ1_ACC_45', f"{az1['ACC_45']*100:.1f}%"),
    ('AZ1_ACC_90', f"{az1['ACC_90']*100:.1f}%"),
    ('PRIOR_EFFECT', f"{prior_effect:.2f}%"),
    ('PRIOR_IMPORTANCE', az2['PRIOR_IMPORTANCE']),
    ('STATION_ID_EFFECT', f"{station_effect:.2f}%"),
    ('STATION_ID_IMPORTANCE', az3['STATION_ID_IMPORTANCE']),
]:
    print(f"{k:<35} {v}")
print('-'*55)
for k,v in [
    ('AZIMUTH_HEAD_VALID', 'YES' if mce<90 else 'NO'),
    ('PRIOR_CONTRIBUTES', 'YES' if prior_effect>=5 else 'NO'),
    ('STATION_ID_CONTRIBUTES', 'YES' if station_effect>=5 else 'NO'),
    ('V95_AZIMUTH_ADDS_INFORMATION', 'YES' if adds_info else 'NO'),
]:
    print(f"{k:<35} {v}")
print('='*70)
