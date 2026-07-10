"""H4.0A continued: Deep audit of compiled HDF5 data quality."""
import h5py
import numpy as np

fp = r'd:\multi\scalogramv3\scalogram_v3_cosmic_final.h5'

with h5py.File(fp, 'r') as f:
    for split in ['train', 'val']:
        grp = f[split]
        N = grp['tensors'].shape[0]
        labels_e = grp['label_event'][:]
        labels_m = grp['label_mag'][:]
        labels_a = grp['label_azm'][:]
        cosmic = grp['cosmic_features'][:]
        
        event_count = int(labels_e.sum())
        
        print(f"\n{'='*60}")
        print(f"  {split.upper()} SET")
        print(f"{'='*60}")
        print(f"  Samples:        {N}")
        print(f"  Events:         {event_count} ({100*event_count/N:.1f}%)")
        print(f"  Non-events:     {N - event_count} ({100*(N-event_count)/N:.1f}%)")
        
        # Dst analysis
        dst_vals = cosmic[:, 1]
        kp_vals = cosmic[:, 0]
        unique_dst = np.unique(dst_vals)
        print(f"\n  Dst unique values: {unique_dst}")
        print(f"  Dst range: [{dst_vals.min():.1f}, {dst_vals.max():.1f}]")
        
        # Kp analysis
        print(f"  Kp range: [{kp_vals.min():.1f}, {kp_vals.max():.1f}]")
        print(f"  Kp mean:  {kp_vals.mean():.2f} +/- {kp_vals.std():.2f}")
        
        # Event magnitudes
        event_mags = labels_m[labels_e == 1]
        if len(event_mags) > 0:
            print(f"\n  Event mag range: [{event_mags.min():.2f}, {event_mags.max():.2f}]")
            print(f"  Event mag mean:  {event_mags.mean():.2f}")
            
        # Azimuth distribution for events
        event_azms = labels_a[labels_e == 1]
        if len(event_azms) > 0:
            print(f"  Event azm range: [{event_azms.min():.1f}, {event_azms.max():.1f}]")
        
        # Check tensor statistics (sample first 100 to avoid memory issues)
        n_check = min(100, N)
        print(f"\n  Tensor stats (first {n_check} samples):")
        all_maxs = []
        all_mins = []
        all_stds = []
        for i in range(n_check):
            t = grp['tensors'][i]
            all_maxs.append(float(np.max(t)))
            all_mins.append(float(np.min(t)))
            all_stds.append(float(np.std(t)))
        
        all_maxs = np.array(all_maxs)
        all_mins = np.array(all_mins)
        all_stds = np.array(all_stds)
        
        print(f"    max per sample: [{all_maxs.min():.4f}, {all_maxs.max():.4f}]")
        print(f"    min per sample: [{all_mins.min():.4f}, {all_mins.max():.4f}]")
        print(f"    std per sample: [{all_stds.min():.4f}, {all_stds.max():.4f}]")
        print(f"    inf count in maxs: {np.sum(np.isinf(all_maxs))}")
        print(f"    nan count in maxs: {np.sum(np.isnan(all_maxs))}")
        
        # Check a specific event sample vs non-event
        event_idx = np.where(labels_e == 1)[0][:5]
        non_event_idx = np.where(labels_e == 0)[0][:5]
        
        print(f"\n  Sample comparison:")
        print(f"  {'type':<12} {'idx':>4} {'tensor_max':>10} {'tensor_std':>10} {'Kp':>6} {'Dst':>8}")
        for idx in event_idx[:3]:
            t = grp['tensors'][idx]
            print(f"  {'EVENT':<12} {idx:>4} {np.max(t):>10.4f} {np.std(t):>10.4f} {kp_vals[idx]:>6.1f} {dst_vals[idx]:>8.1f}")
        for idx in non_event_idx[:3]:
            t = grp['tensors'][idx]
            print(f"  {'NON-EVENT':<12} {idx:>4} {np.max(t):>10.4f} {np.std(t):>10.4f} {kp_vals[idx]:>6.1f} {dst_vals[idx]:>8.1f}")
        
        # Station distribution from meta
        if 'meta' in grp:
            metas = grp['meta'][:min(100, N)]
            stations = set()
            for m in metas:
                parts = m.split('_')
                if len(parts) >= 2:
                    stations.add(parts[1])
            print(f"\n  Station distribution (from meta, first 100): {sorted(stations)}")
