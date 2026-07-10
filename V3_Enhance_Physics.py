import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import h5py
from tqdm import tqdm

# Setup paths
MULTI_DIR = Path(r"d:\multi")
sys.path.append(str(MULTI_DIR))
sys.path.append(str(MULTI_DIR / 'intial'))
sys.path.append(str(MULTI_DIR / 'scalogramv2'))

from intial.geomagnetic_fetcher import GeomagneticDataFetcher
from scalogramv2.V2_Generate_Raw_Tensors import V2TensorGenerator

def create_resizable_copy(src_h5, dst_h5):
    print(f">>> Creating resizable copy: {os.path.basename(src_h5)} -> {os.path.basename(dst_h5)}")
    with h5py.File(src_h5, 'r') as src, h5py.File(dst_h5, 'w') as dst:
        for group_name in ['train', 'val']:
            src_grp = src[group_name]
            dst_grp = dst.create_group(group_name)
            
            num_samples = src_grp['tensors'].shape[0]
            
            # Create resizable datasets
            dst_grp.create_dataset('tensors', data=src_grp['tensors'][:], 
                                  maxshape=(None, 3, 128, 1440), chunks=(1, 3, 128, 1440),
                                  compression="gzip", compression_opts=2)
            dst_grp.create_dataset('cosmic_features', data=src_grp['cosmic_features'][:], maxshape=(None, 2))
            dst_grp.create_dataset('label_event', data=src_grp['label_event'][:], maxshape=(None,))
            dst_grp.create_dataset('label_mag', data=src_grp['label_mag'][:], maxshape=(None,))
            dst_grp.create_dataset('label_azm', data=src_grp['label_azm'][:], maxshape=(None,))
    print("Done copying.")

def inject_storms(output_h5_path, storm_dates, station_codes):
    print(f"--- 🌪️ V3 GEOMAGNETIC REINFORCEMENT STARTED ---")
    generator = V2TensorGenerator()
    fetcher = GeomagneticDataFetcher()
    
    # Load Cosmic Data
    cosmic_features_path = r"d:\multi\scalogramv3\cosmic_features_v3.csv"
    cosmic_df = pd.read_csv(cosmic_features_path)
    cosmic_df['Date_Time_UTC'] = pd.to_datetime(cosmic_df['Date_Time_UTC'])
    cosmic_df['Date_Only'] = cosmic_df['Date_Time_UTC'].dt.strftime('%Y%m%d')
    daily_cosmic = cosmic_df.groupby('Date_Only').agg({'Kp_Index': 'max', 'Dst_Index': 'min'}).to_dict('index')
    
    fetcher.connect()
    
    injected_count = 0
    with h5py.File(output_h5_path, 'a') as hf:
        grp = hf['train']
        dset_x = grp['tensors']
        dset_cosmic = grp['cosmic_features']
        dset_event = grp['label_event']
        dset_mag = grp['label_mag']
        dset_azm = grp['label_azm']

        for date_str in storm_dates:
            dt = datetime.strptime(date_str, "%Y%m%d")
            cos_vals = daily_cosmic.get(date_str, {'Kp_Index': 0.0, 'Dst_Index': 0.0})
            
            for stn in station_codes:
                print(f"  Fetching Storm: {stn} {date_str} (Kp={cos_vals['Kp_Index']})...")
                try:
                    raw_data = fetcher.fetch_data(dt, stn)
                    if raw_data:
                        tensor = generator.process_day(raw_data)
                        if tensor is not None:
                            # Normalize
                            normed = np.zeros_like(tensor)
                            for c in range(3):
                                normed[c] = (tensor[c] - np.mean(tensor[c])) / (np.std(tensor[c]) + 1e-8)
                            
                            idx = dset_x.shape[0]
                            dset_x.resize((idx + 1, 3, 128, 1440))
                            dset_cosmic.resize((idx + 1, 2))
                            dset_event.resize((idx + 1,))
                            dset_mag.resize((idx + 1,))
                            dset_azm.resize((idx + 1,))
                            
                            dset_x[idx] = normed.astype(np.float16)
                            dset_cosmic[idx] = [cos_vals['Kp_Index'], cos_vals['Dst_Index']]
                            dset_event[idx] = 0 # Storms are NOT earthquakes
                            dset_mag[idx] = 0
                            dset_azm[idx] = 0.0
                            
                            injected_count += 1
                            print(f"  ✅ SUCCESS: Storm data injected at index {idx}")
                        else:
                            print(f"  ⚠ SKIP: CWT failed for {stn}")
                except Exception as e:
                    print(f"  ❌ ERROR: {e}")

    fetcher.disconnect()
    print(f"--- 🏁 REINFORCEMENT COMPLETE! Added {injected_count} storm samples. ---")

if __name__ == "__main__":
    SRC_H5 = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
    DST_H5 = r"d:\multi\scalogramv3\scalogram_v3_augmented.h5"
    
    # 1. Prepare resizable file
    if not os.path.exists(DST_H5):
        create_resizable_copy(SRC_H5, DST_H5)
    
    # 2. Run Injection for Top 2024 Storms
    STORM_DATES = ["20240511", "20240510", "20241010", "20240324", "20230423"]
    STATIONS = ["ALR", "GTO", "TGY", "CLP"]
    
    inject_storms(DST_H5, STORM_DATES, STATIONS)
