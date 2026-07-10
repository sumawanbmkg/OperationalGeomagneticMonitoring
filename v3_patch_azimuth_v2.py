
import h5py
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import math

def calculate_initial_bearing(lat1, lon1, lat2, lon2):
    """
    Calculates the bearing between two points.
    """
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    d_lon = lon2 - lon1
    y = math.sin(d_lon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - \
        math.sin(lat1) * math.cos(lat2) * math.cos(d_lon)
    bearing = math.atan2(y, x)
    bearing = math.degrees(bearing)
    return (bearing + 360) % 360

# Paths
HDF5_PATH = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
CATALOG_PATH = r"d:\multi\earthquake_catalog_2018_2025_merged_robust.csv"
STATION_PATH = r"d:\multi\dataset_fix\station_coordinates.csv"

def patch_azimuth():
    # 1. Load Station Coordinates
    sdf = pd.read_csv(STATION_PATH, sep=';')
    # Cleanup names and coords
    sdf['Kode Stasiun'] = sdf['Kode Stasiun'].str.strip()
    # Some coords might have non-breaking spaces or weird chars
    sdf['Latitude'] = sdf['Latitude'].astype(str).str.replace('\xa0', '').str.replace(',', '.').astype(float)
    sdf['Longitude'] = sdf['Longitude'].astype(str).str.replace('\xa0', '').str.replace(',', '.').astype(float)
    stations = sdf.set_index('Kode Stasiun')[['Latitude', 'Longitude']].to_dict('index')
    
    print(f"Loaded {len(stations)} stations.")

    # 2. Load Earthquake Catalog
    eq_catalog = pd.read_csv(CATALOG_PATH)
    
    # Handle mixed columns from merge
    # Preferred columns: datetime, Latitude, Longitude, Magnitude
    if 'Date time' in eq_catalog.columns:
        eq_catalog['datetime'] = eq_catalog['datetime'].fillna(eq_catalog['Date time'])
    
    eq_catalog['dt'] = pd.to_datetime(eq_catalog['datetime'], format='mixed', utc=True)
    eq_catalog = eq_catalog.dropna(subset=['dt', 'Latitude', 'Longitude', 'Magnitude'])
    eq_catalog = eq_catalog[eq_catalog['Magnitude'] >= 4.5]
    
    print(f"Loaded {len(eq_catalog)} earthquakes (M>=4.5).")

    # 3. Patch HDF5
    with h5py.File(HDF5_PATH, 'r+') as f:
        for split in ['train', 'val']:
            if split not in f:
                continue
            
            grp = f[split]
            labels_cls = grp['label_cls'][:]
            labels_azm = grp['label_azm'][:]
            metas = grp['meta'][:]
            
            patch_count = 0
            fail_count = 0
            
            for i in range(len(labels_cls)):
                # ONLY patch anomalies
                if labels_cls[i] == 1:
                    meta_str = metas[i].decode('utf-8')
                    # Format: event_STN_YYYYMMDD.npy or similar
                    parts = meta_str.split('_')
                    if len(parts) < 3:
                        fail_count += 1
                        continue
                    
                    stn = parts[1]
                    dstr = parts[2].split('.')[0] # Remove .npy
                    
                    try:
                        obs_date = datetime.strptime(dstr, '%Y%m%d')
                    except:
                        fail_count += 1
                        continue
                    
                    if stn not in stations:
                        fail_count += 1
                        continue
                    
                    stn_lat = stations[stn]['Latitude']
                    stn_lon = stations[stn]['Longitude']
                    
                    # Find matching quakes (3-10 days window)
                    start_win = obs_date + timedelta(days=3)
                    end_win = obs_date + timedelta(days=11) # Exclusive or inclusive? 3-10 days implies eq is 3-10 days LATER
                    
                    # Convert obs_date to timezone-aware if catalog is
                    obs_dt_utc = pd.Timestamp(obs_date).tz_localize('UTC')
                    mask = (eq_catalog['dt'] >= (obs_dt_utc + pd.Timedelta(days=3))) & \
                           (eq_catalog['dt'] <= (obs_dt_utc + pd.Timedelta(days=11)))
                    
                    matches = eq_catalog[mask]
                    
                    if not matches.empty:
                        # Pick the one with max Magnitude
                        best_eq = matches.sort_values('Magnitude', ascending=False).iloc[0]
                        
                        bearing = calculate_initial_bearing(stn_lat, stn_lon, best_eq['Latitude'], best_eq['Longitude'])
                        labels_azm[i] = bearing
                        patch_count += 1
                    else:
                        fail_count += 1

            # Save back
            grp['label_azm'][:] = labels_azm
            print(f"[{split}] Patched {patch_count} samples. Failed/Unmapped: {fail_count}")

if __name__ == "__main__":
    patch_azimuth()
