
import pandas as pd
import re
from pathlib import Path
from datetime import datetime

CATALOG_CSV = r"d:\multi\earthquake_catalog_2018_2025_merged_robust.csv"
V2_BASE     = r"d:\multi\scalogramv2\processed_tensors_v2"

def diagnostic():
    df = pd.read_csv(CATALOG_CSV)
    df['dt'] = pd.to_datetime(df['datetime'], format='mixed', utc=True)
    print(f"Catalog Range: {df['dt'].min()} to {df['dt'].max()}")
    print(f"Total EQ in Catalog: {len(df)}")
    
    # Check folder dates
    anomali_folders = [Path(V2_BASE)/'train'/'anomali', Path(V2_BASE)/'val'/'anomali']
    rex_date = re.compile(r'(\d{8})')
    
    found_dates = []
    for fld in anomali_folders:
        if fld.exists():
            files = list(fld.glob('*.npy'))
            for f in files[:100]:
                m = rex_date.search(f.name)
                if m: found_dates.append(m.group(1))
    
    if found_dates:
        dmin, dmax = min(found_dates), max(found_dates)
        print(f"V2 Anomali Date Range: {dmin} to {dmax}")
        
        # Test matching for one date
        test_dstr = found_dates[0]
        obs_date = datetime.strptime(test_dstr, '%Y%m%d')
        obs_dt_utc = pd.Timestamp(obs_date).tz_localize('UTC')
        
        mask = (df['dt'] >= (obs_dt_utc + pd.Timedelta(days=3))) & \
               (df['dt'] <= (obs_dt_utc + pd.Timedelta(days=11)))
        matches = df[mask]
        print(f"Test match for {test_dstr}: {len(matches)} matches found.")
        if not matches.empty:
            print(f"Top Magnitude: {matches['Magnitude'].max()}")

if __name__ == "__main__":
    diagnostic()
