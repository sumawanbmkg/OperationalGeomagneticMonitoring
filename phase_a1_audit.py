# -*- coding: utf-8 -*-
"""Phase A1 — HDF5 Structure Audit (20 files)"""
import h5py, numpy as np, json
from pathlib import Path

h5_dir = Path('D:/multi/scalogramv3/2026/scalogram')
files  = sorted(h5_dir.glob('*.h5'))[:20]

results = []
for f in files:
    try:
        with h5py.File(str(f), 'r') as hf:
            keys_top = list(hf.keys())
            datasets = {}
            def collect(name, obj):
                if hasattr(obj, 'shape'):
                    datasets[name] = {'shape': list(obj.shape), 'dtype': str(obj.dtype)}
            hf.visititems(collect)

            stn = list(hf['daily'].keys())[0]
            t   = np.array(hf['daily'][stn]['tensors'][0], dtype=np.float32)
            cosmic      = np.array(hf['daily'][stn]['cosmic_features'][0])
            label_event = int(hf['daily'][stn]['label_event'][0])
            label_azm   = float(hf['daily'][stn]['label_azm'][0])

            results.append({
                'file':           f.name,
                'station':        stn,
                'top_keys':       keys_top,
                'datasets':       datasets,
                'tensor_shape':   list(t.shape),
                'tensor_dtype':   str(t.dtype),
                'tensor_min':     float(np.nanmin(t)),
                'tensor_max':     float(np.nanmax(t)),
                'tensor_mean':    float(np.nanmean(t)),
                'tensor_std':     float(np.nanstd(t)),
                'tensor_nonzero': int((t != 0).sum()),
                'tensor_total':   int(t.size),
                'cosmic_features': cosmic.tolist(),
                'label_event':    label_event,
                'label_azm':      label_azm,
            })
    except Exception as e:
        results.append({'file': f.name, 'error': str(e)})

out = Path('D:/multi/scalogramv3/debug/hdf5_structure_audit.json')
with open(out, 'w') as fp:
    json.dump(results, fp, indent=2)

print(f'Audited {len(results)} files -> {out}')
for r in results:
    if 'error' not in r:
        print(f"  {r['file']}: shape={r['tensor_shape']} "
              f"mean={r['tensor_mean']:.4f} std={r['tensor_std']:.4f} "
              f"nonzero={r['tensor_nonzero']}/{r['tensor_total']} "
              f"label={r['label_event']}")
    else:
        print(f"  {r['file']}: ERROR={r['error']}")
