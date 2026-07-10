"""Inspect compiled HDF5 and check tensor statistics."""
import h5py
import numpy as np

# Check the main compiled training file
fp = r'd:\multi\scalogramv3\scalogram_v3_cosmic_final.h5'
print("=== SCALOGRAM_V3_COSMIC_FINAL.H5 ===")
with h5py.File(fp, 'r') as f:
    keys = list(f.keys())
    print(f"Top-level groups: {keys}")
    for k in keys:
        grp = f[k]
        samples = grp.attrs.get('samples', '?')
        seismic = grp.attrs.get('seismic', '?')
        print(f"\n  {k}: samples={samples}, seismic={seismic}")
        dsets = list(grp.keys())
        print(f"    datasets: {dsets}")
        for d in dsets:
            ds = grp[d]
            if hasattr(ds, 'shape'):
                print(f"      {d}: shape={ds.shape}, dtype={ds.dtype}")
            else:
                print(f"      {d}: (group)")

# Now check a small sample from train
if 'train' in f or True:
    print("\n=== SAMPLE CHECK (train) ===")
    with h5py.File(fp, 'r') as f:
        if 'train' in f:
            grp = f['train']
            # Check first sample
            tensors = grp['tensors']
            cosmic = grp['cosmic_features']
            labels_e = grp['label_event']
            labels_m = grp['label_mag']
            labels_a = grp['label_azm']
            
            N = tensors.shape[0]
            print(f"Train samples: {N}")
            
            # Show first few labels
            events = labels_e[:min(20, N)]
            mags = labels_m[:min(20, N)]
            azms = labels_a[:min(20, N)]
            cos = cosmic[:min(20, N)]
            
            print(f"\nFirst 20 samples:")
            print(f"{'idx':>4} {'event':>6} {'mag':>6} {'azm':>6} {'Kp':>6} {'Dst':>8}")
            print("-" * 42)
            for i in range(min(20, N)):
                print(f"{i:>4} {int(events[i]):>6} {mags[i]:>6.1f} {azms[i]:>6.1f} {cos[i,0]:>6.1f} {cos[i,1]:>8.1f}")
            
            # Count events
            event_count = int(labels_e[:].sum())
            print(f"\nEvent count in train: {event_count} / {N} ({100*event_count/N:.1f}%)")
            
            # Check tensor stats for first sample
            t0 = tensors[0]
            print(f"\nFirst tensor stats:")
            print(f"  shape: {t0.shape}")
            print(f"  min: {t0.min():.4f}, max: {t0.max():.4f}")
            print(f"  mean: {t0.mean():.4f}, std: {t0.std():.4f}")
            print(f"  non-zero: {np.count_nonzero(t0)} / {t0.size} ({100*np.count_nonzero(t0)/t0.size:.1f}%)")
            
            # Check Dst values
            dst_vals = cosmic[:, 1]
            unique_dst = np.unique(dst_vals)
            print(f"\nDst unique values: {unique_dst[:20]}")
            print(f"Dst range: {dst_vals.min():.1f} to {dst_vals.max():.1f}")
        else:
            print("No 'train' group found!")
