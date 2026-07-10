import pandas as pd
import os
from datetime import datetime

def process_cosmic_data(kp_path, dst_path, output_dir):
    print("="*60)
    print("SCALOGRAM_V3: COSMIC FEATURE PROCESSOR (KP + DST)")
    print("="*60)
    
    # 1. Load Kp Data (3-hourly)
    print(f"Reading Kp-Index: {kp_path}")
    df_kp = pd.read_csv(kp_path)
    df_kp['Date_Time_UTC'] = pd.to_datetime(df_kp['Date_Time_UTC'])
    
    # 2. Load and Parse Dst Data (Hourly)
    print(f"Reading Dst-Index: {dst_path}")
    dst_lines = []
    with open(dst_path, 'r') as f:
        for line in f:
            # Skip headers and metadata - data lines start with a digit (year)
            if len(line) > 10 and line[0].isdigit():
                parts = line.split()
                if len(parts) >= 4:
                    date_str = parts[0]
                    time_str = parts[1]
                    dst_val = parts[3]
                    dst_lines.append({
                        'Date_Time_UTC': pd.to_datetime(f"{date_str} {time_str}").tz_localize('UTC'),
                        'Dst_Index': float(dst_val)
                    })
    
    df_dst = pd.DataFrame(dst_lines)
    print(f"Parsed {len(df_dst)} Dst records.")
    
    # 3. Merge Datasets
    # We will use 'outer' join to keep all data, then forward-fill or interpolate
    # actually a 'merge_asof' is better since Kp is 3-hourly and Dst is hourly
    df_kp = df_kp.sort_values('Date_Time_UTC')
    df_dst = df_dst.sort_values('Date_Time_UTC')
    
    print("Merging Kp and Dst indices using temporal alignment...")
    # Align Dst to Kp timestamps
    df_merged = pd.merge_asof(df_dst, df_kp[['Date_Time_UTC', 'Kp_Index']], 
                              on='Date_Time_UTC', direction='backward')
    
    # Final cleanup
    df_merged = df_merged[['Date_Time_UTC', 'Kp_Index', 'Dst_Index']]
    
    output_path = os.path.join(output_dir, "cosmic_features_v3.csv")
    df_merged.to_csv(output_path, index=False)
    
    print(f"\n[SUCCESS] Unified cosmic features saved to: {output_path}")
    print(df_merged.head(10))
    print(f"Total merged records: {len(df_merged)}")
    return output_path

if __name__ == "__main__":
    WORKSPACE_DIR = r"d:\multi\scalogramv3"
    KP_PATH = os.path.join(WORKSPACE_DIR, "kp_index_2018_2026.csv")
    DST_PATH = r"d:\multi\intial\dst.txt"
    
    if os.path.exists(KP_PATH) and os.path.exists(DST_PATH):
        process_cosmic_data(KP_PATH, DST_PATH, WORKSPACE_DIR)
    else:
        if not os.path.exists(KP_PATH): print(f"Error: {KP_PATH} not found.")
        if not os.path.exists(DST_PATH): print(f"Error: {DST_PATH} not found.")
