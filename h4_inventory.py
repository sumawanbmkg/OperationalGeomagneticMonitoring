"""H4.0A: Raw Data Inventory across all scalogram HDF5 files."""
import h5py
import numpy as np
from pathlib import Path
from collections import defaultdict

base = Path(r'd:\multi\scalogramv3\2026\scalogram')
files = sorted(base.glob('scalogram_*.h5'))
print(f"Total HDF5 files: {len(files)}\n")

# Inventory per station
station_stats = defaultdict(lambda: {
    'files': 0, 'dates': [], 'total_samples': 0,
    'event_count': 0, 'nonzero_count': 0,
    'tensor_shapes': set(), 'cosmic_range': [float('inf'), float('-inf')],
    'label_mags': [], 'label_azms': []
})

total_cosmic_vals = []
for fp in files:
    try:
        with h5py.File(str(fp), 'r') as f:
            daily_grp = f.get('daily')
            if daily_grp is None:
                print(f"WARN: no daily group in {fp.name}")
                continue
            for stn in daily_grp.keys():
                stn_grp = daily_grp[stn]
                tensors = stn_grp['tensors']
                labels_e = stn_grp['label_event'][:]
                labels_m = stn_grp['label_mag'][:]
                labels_a = stn_grp['label_azm'][:]
                cosmic = stn_grp['cosmic_features'][:]

                s = station_stats[stn]
                s['files'] += 1
                s['total_samples'] += tensors.shape[0]
                s['event_count'] += int(labels_e.sum())
                s['tensor_shapes'].add(str(tensors.shape))
                s['label_mags'].extend(labels_m.tolist())
                s['label_azms'].extend(labels_a.tolist())

                # Non-zero check
                sample = tensors[0]
                if np.abs(sample).max() > 0:
                    s['nonzero_count'] += 1

                # Cosmic range
                if cosmic.size > 0:
                    kp_vals = cosmic[:, 0]
                    dst_vals = cosmic[:, 1]
                    total_cosmic_vals.append(('kp', kp_vals.min(), kp_vals.max()))
                    total_cosmic_vals.append(('dst', dst_vals.min(), dst_vals.max()))

                # Date from filename
                parts = fp.stem.split('_')
                if len(parts) >= 3:
                    s['dates'].append(parts[-1])
    except Exception as e:
        print(f"ERROR: {fp.name}: {e}")

# Print report
header = f"{'Station':<8} {'Files':>6} {'Samples':>8} {'Events':>7} {'NonZero':>8} {'TensorShape':<20} {'DateRange':<25}"
print(header)
print("-" * len(header))
for stn, s in sorted(station_stats.items()):
    dates = sorted(s['dates'])
    dr = f"{dates[0]} -> {dates[-1]}" if dates else "N/A"
    shapes = ", ".join(s['tensor_shapes'])
    print(f"{stn:<8} {s['files']:>6} {s['total_samples']:>8} {s['event_count']:>7} {s['nonzero_count']:>8} {shapes:<20} {dr:<25}")

print(f"\n=== SUMMARY ===")
print(f"Total stations: {len(station_stats)}")
print(f"Total files: {sum(s['files'] for s in station_stats.values())}")
print(f"Total samples: {sum(s['total_samples'] for s in station_stats.values())}")
print(f"Total events (M>=5.5): {sum(s['event_count'] for s in station_stats.values())}")

# Cosmic range
kp_all = [v for t, v, _ in total_cosmic_vals if t == 'kp']
dst_all = [v for t, _, v in total_cosmic_vals if t == 'dst']
print(f"\nKp range: {min(kp_all):.1f} -> {max(kp_all):.1f}")
print(f"Dst range: {min(dst_all):.1f} -> {max(dst_all):.1f}")

# Magnitude distribution for events
all_mags = []
for s in station_stats.values():
    all_mags.extend([m for m in s['label_mags'] if m > 0])
if all_mags:
    print(f"\nEvent magnitude distribution: {min(all_mags):.1f} -> {max(all_mags):.1f} (n={len(all_mags)})")

# Sampling rate check: 1440 points = ?
print(f"\nTensor last dim = 1440 => at 1Hz = 24 min, at 1/6Hz = 2.4 hours")
print(f"Assuming 1 sample/second: 1440 sec = 24 minutes")
print(f"Assuming 1 sample/6 sec: 1440*6 sec = 144 min = 2.4 hours")
