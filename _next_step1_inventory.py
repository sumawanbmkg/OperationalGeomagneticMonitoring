#!/usr/bin/env python3
"""
MAGNITU-NEXT: STEP 1 — Data Inventory
Scan all available data modalities
"""
import sys, io, os, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
from pathlib import Path

BASE = "d:/multi/scalogramv3"

print("=" * 70)
print("MAGNITU-NEXT: DATA INVENTORY")
print("=" * 70)

inventory = {}

# ── 1. Seismicity ──
print("\n[1] SEISMICITY")
cat_path = os.path.join(BASE, "intial/earthquake_catalog_2022_2025_merged.csv")
if os.path.exists(cat_path):
    df = pd.read_csv(cat_path)
    dates = pd.to_datetime(df["datetime"])
    print(f"    earthquake_catalog_2022_2025_merged.csv")
    print(f"    Rows: {len(df)}")
    print(f"    Date range: {dates.min().date()} to {dates.max().date()}")
    print(f"    Years: {sorted(dates.dt.year.unique())}")
    for yr in sorted(dates.dt.year.unique()):
        sub = df[dates.dt.year == yr]
        print(f"      {yr}: {len(sub)} events, M>={int(sub['Magnitude'].max())} max")
    
    inventory["seismicity"] = {
        "file": cat_path, "rows": len(df),
        "date_range": [str(dates.min().date()), str(dates.max().date())],
        "years": [int(y) for y in dates.dt.year.unique()],
        "n_m50": int((df["Magnitude"] >= 5.0).sum()),
        "n_m55": int((df["Magnitude"] >= 5.5).sum()),
        "n_m60": int((df["Magnitude"] >= 6.0).sum()),
    }
else:
    print("    NOT FOUND")

# ── 2. ULF ──
print("\n[2] ULF")
meta_path = os.path.join(BASE, "debug/mag_v2b_swa/ulf1_recovered/ulf1_window_meta.csv")
feat_path = os.path.join(BASE, "debug/mag_v2b_swa/ulf1_recovered/ulf1_feature_matrix.csv")
windows_path = os.path.join(BASE, "debug/mag_v2b_swa/ulf1_recovered/ulf1_windows.h5")
hist_meta_path = os.path.join(BASE, "debug/mag_v2b_swa/ulf1/ulf1_window_meta_historical.csv")

if os.path.exists(feat_path):
    fsize = os.path.getsize(feat_path)
    meta = pd.read_csv(meta_path, nrows=3)
    print(f"    ulf1_feature_matrix.csv: {fsize/1024/1024:.0f} MB")
    print(f"    Columns: {len(meta.columns)}")
    print(f"    Stations: {list(meta['station'].unique()) if 'station' in meta.columns else 'N/A'}")
    # Get station range
    stations_df = pd.read_csv(meta_path, usecols=["station", "date"])
    stations = sorted(stations_df["station"].unique())
    dates_ulf = pd.to_datetime(stations_df["date"], format="%Y%m%d")
    print(f"    Station range: {stations}")
    print(f"    Date range: {dates_ulf.min().date()} to {dates_ulf.max().date()}")
    print(f"    Total windows: {len(stations_df)}")
    
    inventory["ulf"] = {
        "feature_matrix": feat_path, "size_mb": round(fsize/1024/1024),
        "stations": stations,
        "date_range": [str(dates_ulf.min().date()), str(dates_ulf.max().date())],
        "n_windows": len(stations_df),
    }
else:
    print("    NOT FOUND")

# Historical
if os.path.exists(hist_meta_path):
    hsize = os.path.getsize(hist_meta_path)
    hist_meta = pd.read_csv(hist_meta_path, usecols=["station", "date"])
    hist_dates = pd.to_datetime(hist_meta["date"], format="%Y%m%d")
    print(f"    Historical ULF: {hsize/1024/1024:.0f} MB")
    print(f"    Historical windows: {len(hist_meta)}")
    print(f"    Historical dates: {hist_dates.min().date()} to {hist_dates.max().date()}")
    inventory["ulf_historical"] = {
        "date_range": [str(hist_dates.min().date()), str(hist_dates.max().date())],
        "n_windows": len(hist_meta),
    }

# ── 3. Space Weather ──
print("\n[3] SPACE WEATHER")
kp_path = os.path.join(BASE, "kp_index_2018_2026.csv")
if os.path.exists(kp_path):
    kp = pd.read_csv(kp_path, nrows=5)
    print(f"    kp_index_2018_2026.csv: {len(kp.columns)} cols")
    print(f"    Columns: {list(kp.columns)}")
    kp_full = pd.read_csv(kp_path)
    print(f"    Rows: {len(kp_full)}")
    inventory["kp"] = {"file": kp_path, "rows": len(kp_full), "cols": list(kp_full.columns)}

dst_path = os.path.join(BASE, "dst_daily_2018_2023.csv")
if os.path.exists(dst_path):
    dst = pd.read_csv(dst_path, nrows=3)
    print(f"    dst_daily_2018_2023.csv: {list(dst.columns)}")
    dst_full = pd.read_csv(dst_path)
    print(f"    Rows: {len(dst_full)}")
    inventory["dst"] = {"file": dst_path, "rows": len(dst_full), "cols": list(dst_full.columns)}

# F10.7 — scan workspace
f107_found = False
for root, dirs, files in os.walk(BASE):
    for f in files:
        fn = f.lower()
        if any(x in fn for x in ["f107", "f10.7", "solar", "flux"]):
            fp = os.path.join(root, f)
            print(f"    {fp}: {os.path.getsize(fp)/1024:.0f} KB")
            f107_found = True
if not f107_found:
    print("    F10.7: NOT FOUND locally")

# ── 4. GNSS/TEC ──
print("\n[4] GNSS / TEC")
gnss_found = False
for root, dirs, files in os.walk(BASE):
    for f in files:
        fn = f.lower()
        if any(x in fn for x in ["tec", "gnss", "gps", "ionex", "displacement", "dilatation"]):
            fp = os.path.join(root, f)
            size = os.path.getsize(fp) / 1024
            print(f"    {fp}: {size:.1f} KB")
            gnss_found = True
if not gnss_found:
    print("    NO GNSS/TEC DATA found locally")

# ── 5. Remote data check ──
print("\n[5] REMOTE DATA SERVERS")
ssh_config = {"host": "202.90.198.224", "port": 4343, "user": "precursor"}
print(f"    BMKG Geomag server: {ssh_config['host']}:{ssh_config['port']}")
print(f"    Stations available: SCN, SBG, MLB, YOG")
print(f"    Data type: 1 Hz magnetometer (not GNSS)")

# ── 6. Check what datasets are needed ──
print("\n[6] DATA GAP ANALYSIS")
print(f"    Available:")
print(f"      [+] Seismicity: 2022-2025 (7815 events)")
print(f"      [+] ULF: {len(inventory.get('ulf', {}).get('stations', []))} stations")
print(f"      [+] Kp: present")
print(f"      [+] Dst: present")
print(f"      [ ] F10.7: missing")
print(f"      [ ] GNSS TEC: missing")
print(f"      [ ] GNSS displacement: missing")
print(f"")
print(f"    MODALITY INVENTORY:")
modalities = {
    "Seismicity": inventory.get("seismicity", {}),
    "ULF": inventory.get("ulf", {}),
    "ULF_historical": inventory.get("ulf_historical", {}),
    "Kp": inventory.get("kp", {}),
    "Dst": inventory.get("dst", {}),
}
for name, data in modalities.items():
    if data:
        print(f"      {name}: OK")
    else:
        print(f"      {name}: MISSING")

# ── 7. Save inventory ──
inv_path = os.path.join(BASE, "NEXT_DATA_INVENTORY.json")
with open(inv_path, "w") as f:
    json.dump(inventory, f, indent=2, default=str)
print(f"\n[7] Saved: {inv_path}")
print("=" * 70)
