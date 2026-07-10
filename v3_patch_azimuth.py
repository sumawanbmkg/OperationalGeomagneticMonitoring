import h5py
import pandas as pd
import numpy as np
from pathlib import Path
import re
import sys

# Configuration
H5_PATH = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
V2_BASE = Path(r"d:\multi\scalogramv2\processed_tensors_v2")

# Metadata sources for Azimuth retrieval
META_SOURCES = [
    r"d:\multi\dataset_smote_train\augmented_train_metadata.csv",
    r"d:\multi\dataset_consolidation\metadata\split_train.csv",
    r"d:\multi\dataset_consolidation\metadata\split_val.csv"
]

def load_azimuth_map():
    """Builds a lookup map keyed by {STATION}_{YYYYMMDD}."""
    azimuth_map = {}
    print("Loading metadata sources...")
    for src in META_SOURCES:
        p = Path(src)
        if not p.exists():
            print(f"  [!] Source not found: {src}")
            continue
            
        try:
            df = pd.read_csv(src)
            # Look for granular azimuth in 'target_azimuth' or 'azimuth'
            azm_col = 'target_azimuth' if 'target_azimuth' in df.columns else 'azimuth'
            if azm_col not in df.columns:
                print(f"  [!] Missing azimuth column in {src}. Skipping.")
                continue
                
            for _, row in df.iterrows():
                stn = str(row['station']).strip().upper()
                raw_date = str(row['date']).strip().split(' ')[0]
                date_code = raw_date.replace('-', '')
                
                try:
                    azm = float(row[azm_col])
                except ValueError:
                    continue # Skip if 'Normal' or other strings
                
                key = f"{stn}_{date_code}"
                
                # Prioritize non-zero azimuths
                if azm != 0.0 or key not in azimuth_map:
                    azimuth_map[key] = azm
            print(f"  [+] Loaded {len(df)} rows from {p.name}")
        except Exception as e:
            print(f"  [!] Error reading {src}: {e}")
            
    return azimuth_map

def patch_split(f, split_name, anom_path, norm_path, azm_lookup):
    """Replicates V3_Compile_HDF5 indexing and patches label_azm."""
    if split_name not in f:
        print(f"Split '{split_name}' not found in HDF5. Skipping.")
        return 0

    print(f"\nScanning directories for split: {split_name}")
    # Replication of deterministic order: anomali first, then normal
    records = []
    for folder, lbl in [(anom_path, 1), (norm_path, 0)]:
        if not folder.exists():
            print(f"  [!] Folder missing: {folder}")
            continue
        files = sorted(list(folder.glob('*.npy')))
        for fpath in files:
            records.append((fpath, lbl))
    
    h5_azm = f[split_name]['label_azm']
    h5_lbl = f[split_name]['label_event']
    h5_size = h5_azm.shape[0]
    
    if len(records) != h5_size:
        print(f"  [WARNING] HDF5 size ({h5_size}) does not match enumerated files ({len(records)}).")
        print(f"  Check if STORM_REINFORCE samples or other injections were added.")
        # We will still attempt to patch what we can based on index parity
    
    match_count = 0
    missing_count = 0
    patched_count = 0
    
    # Pre-load labels to avoid constant disk thrashing if possible
    labels = h5_lbl[:]
    
    print(f"Patching {split_name} dataset...")
    for i in range(min(len(records), h5_size)):
        fpath, expected_lbl = records[i]
        
        # Only patch anomalies (label_event == 1)
        if labels[i] == 1:
            fname = fpath.name
            # Extract STATION and DATE from event_STATION_YYYYMMDD.npy
            m = re.search(r'event_([A-Z0-9]+)_(\d{8})', fname)
            if m:
                stn = m.group(1).upper()
                date_code = m.group(2)
                key = f"{stn}_{date_code}"
                
                if key in azm_lookup:
                    new_azm = float(azm_lookup[key])
                    h5_azm[i] = new_azm
                    patched_count += 1
                else:
                    missing_count += 1
            else:
                missing_count += 1
                
    print(f"Done patching {split_name}. Patched: {patched_count}, Unmapped Anomalies: {missing_count}")
    
    # Verification Stats
    all_azm = h5_azm[:]
    anom_indices = np.where(labels == 1)[0]
    if len(anom_indices) > 0:
        actual_azms = all_azm[anom_indices]
        print(f"Verified {split_name} Anomaly Statistics:")
        print(f"  Min Azm: {actual_azms.min():.2f}")
        print(f"  Max Azm: {actual_azms.max():.2f}")
        print(f"  Std Azm: {actual_azms.std():.2f}")
        
    return patched_count

def main():
    if not Path(H5_PATH).exists():
        print(f"Critical Error: HDF5 file not found at {H5_PATH}")
        sys.exit(1)
        
    azm_lookup = load_azimuth_map()
    print(f"Total unique azimuth keys: {len(azm_lookup)}")
    
    try:
        with h5py.File(H5_PATH, 'r+') as f:
            t_count = patch_split(f, 'train', V2_BASE/'train'/'anomali', V2_BASE/'train'/'normal', azm_lookup)
            v_count = patch_split(f, 'val', V2_BASE/'val'/'anomali', V2_BASE/'val'/'normal', azm_lookup)
            
            if t_count + v_count > 0:
                print("\n[SUCCESS] Dataset azimuth reconstruction complete.")
            else:
                print("\n[FAILED] No azimuths were patched. Check metadata keys and filename patterns.")
    except Exception as e:
        print(f"An error occurred during patching: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
