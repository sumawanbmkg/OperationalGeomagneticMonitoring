import h5py
import numpy as np
import os

h5_path = r"d:\multi\scalogramv3\scalogram_v3_augmented.h5"
print(f"File: {h5_path}")
print(f"Size: {os.path.getsize(h5_path) / 1e9:.2f} GB\n")

with h5py.File(h5_path, 'r') as f:
    for grp_name in ['train', 'val']:
        grp = f[grp_name]
        labels = grp['label_event'][:]
        cosmic = grp['cosmic_features'][:]
        
        n_total   = len(labels)
        n_seismic = int((labels == 1).sum())
        n_normal  = int((labels == 0).sum())
        n_storm   = int((cosmic[:, 0] >= 5.0).sum())  # Kp >= 5
        
        print(f"=== GROUP: {grp_name} ===")
        print(f"  Total Samples : {n_total}")
        print(f"  Seismik (1)   : {n_seismic} ({n_seismic/n_total*100:.1f}%)")
        print(f"  Normal  (0)   : {n_normal}  ({n_normal/n_total*100:.1f}%)")
        print(f"  Storm (Kp>=5) : {n_storm}   ({n_storm/n_total*100:.2f}%)")
        
        # Kp/Dst stats
        kp_vals  = cosmic[:, 0]
        dst_vals = cosmic[:, 1]
        print(f"  Kp  → min={kp_vals.min():.1f}, max={kp_vals.max():.1f}, mean={kp_vals.mean():.3f}")
        print(f"  Dst → min={dst_vals.min():.1f}, max={dst_vals.max():.1f}, mean={dst_vals.mean():.3f}")
        
        # Tensor shapes
        print(f"  Tensor shape  : {grp['tensors'].shape}")
        print()
