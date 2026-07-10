"""
H3A — Paired Event Audit (STRICT)

For each earthquake event in the catalog, determine:
  1. Is there ≥1 effective station within 300 km?
  2. Does that station have ULF data for the T-14 → T0 window?

An event is PAIRED only if BOTH conditions hold.

This answers: How many catalog events are actually usable for MAG-E training?
"""
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta

# ============================================================
# CONFIG
# ============================================================
RADIUS_KM = 300
T_LAG_DAYS = 14  # lookback window

CATALOG_PATH = r"D:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv"
STATION_PATH = r"D:\multi\intial\lokasi_stasiun.csv"
H1_META_PATH = r"D:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_window_meta_historical.csv"
OUTPUT_DIR = r"D:\multi\scalogramv3"

EFFECTIVE_STATIONS = ["SCN", "MLB", "YOG", "SBG"]

# ============================================================
# HAVERSINE
# ============================================================
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

# ============================================================
# LOAD
# ============================================================
print("=" * 60)
print("H3A - PAIRED EVENT AUDIT (STRICT)")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

# 1. Station locations
stn_df = pd.read_csv(STATION_PATH, sep=";", encoding="utf-8-sig")
stn_df.columns = ["code", "lat", "lon"]
stn_df = stn_df.dropna(subset=["code"])
for col in ["code", "lat", "lon"]:
    stn_df[col] = stn_df[col].astype(str).str.replace("\xa0", "", regex=False).str.strip()
stn_df = stn_df[stn_df["code"] != ""]
stn_df["lat"] = pd.to_numeric(stn_df["lat"], errors="coerce")
stn_df["lon"] = pd.to_numeric(stn_df["lon"], errors="coerce")
stn_df = stn_df.dropna(subset=["lat", "lon"])
print(f"Stations loaded: {len(stn_df)}")

# 2. Catalog
cat_df = pd.read_csv(CATALOG_PATH)
cat_df["event_dt"] = pd.to_datetime(cat_df["datetime"])
cat_df["event_date"] = cat_df["event_dt"].dt.date
cat_df["year"] = cat_df["event_dt"].dt.year
print(f"Catalog loaded: {len(cat_df)} events")

# 3. H1 window metadata
h1_df = pd.read_csv(H1_META_PATH)
# date is YYYYMMDD integer — convert to proper date
h1_df["date_str"] = h1_df["date"].astype(str)
h1_df["date_dt"] = pd.to_datetime(h1_df["date_str"], format="%Y%m%d", errors="coerce")
print(f"H1 windows loaded: {len(h1_df)}")
print(f"  Unique dates: {h1_df['date_dt'].dt.date.nunique()}")
print(f"  Unique stations: {sorted(h1_df['station'].unique())}")

# ============================================================
# BUILD STATION AVAILABILITY SET
# ============================================================
# For each effective station, get set of dates with data
station_dates = {}
for stn in EFFECTIVE_STATIONS:
    stn_data = h1_df[h1_df["station"] == stn]
    dates = set(stn_data["date_dt"].dt.date.dropna())
    station_dates[stn] = dates
    print(f"  {stn}: {len(dates)} unique dates")

# ============================================================
# STATION COORDINATES
# ============================================================
stn_coords = {}
for stn in EFFECTIVE_STATIONS:
    row = stn_df[stn_df["code"] == stn]
    if len(row) > 0:
        stn_coords[stn] = (row["lat"].values[0], row["lon"].values[0])
print(f"\nStation coordinates: {stn_coords}")

# ============================================================
# PAIRING LOGIC
# ============================================================
print("\n--- Pairing events to ULF coverage ---")

paired_results = []

for idx, evt in cat_df.iterrows():
    evt_lat = evt["Latitude"]
    evt_lon = evt["Longitude"]
    evt_date = evt["event_date"]
    evt_mag = evt["Magnitude"]
    evt_year = evt["year"]
    
    # Find effective stations within radius
    nearby_stations = []
    for stn in EFFECTIVE_STATIONS:
        if stn not in stn_coords:
            continue
        slat, slon = stn_coords[stn]
        dist = haversine_km(evt_lat, evt_lon, slat, slon)
        if dist <= RADIUS_KM:
            nearby_stations.append((stn, dist))
    
    # For each nearby station, check T-14 → T0 coverage
    paired_stations = []
    for stn, dist in nearby_stations:
        avail_dates = station_dates[stn]
        # Check T-14 to T0 (inclusive)
        required_dates = set()
        for d_offset in range(0, T_LAG_DAYS + 1):
            req_date = evt_date - timedelta(days=d_offset)
            required_dates.add(req_date)
        
        available_count = sum(1 for d in required_dates if d in avail_dates)
        coverage_pct = available_count / len(required_dates) * 100
        
        if available_count > 0:  # at least some coverage
            paired_stations.append({
                "station": stn,
                "distance_km": round(dist, 1),
                "coverage_days": available_count,
                "required_days": len(required_dates),
                "coverage_pct": round(coverage_pct, 1)
            })
    
    is_paired = len(paired_stations) > 0
    best_coverage = max([s["coverage_pct"] for s in paired_stations], default=0)
    
    paired_results.append({
        "event_idx": idx,
        "event_date": str(evt_date),
        "magnitude": evt_mag,
        "year": evt_year,
        "latitude": evt_lat,
        "longitude": evt_lon,
        "is_paired": is_paired,
        "n_nearby_stations": len(nearby_stations),
        "n_paired_stations": len(paired_stations),
        "paired_stations": paired_stations,
        "best_coverage_pct": best_coverage
    })

results_df = pd.DataFrame(paired_results)
print(f"\nProcessed {len(results_df)} events")

# ============================================================
# SUMMARY TABLE (as user requested)
# ============================================================
print("\n" + "=" * 60)
print("H3A RESULTS — PAIRED EVENT AUDIT")
print("=" * 60)

# Base counts
catalog_total = len(results_df)
paired_total = results_df["is_paired"].sum()
print(f"\nAll events:   Catalog={catalog_total}, Paired={paired_total} ({paired_total/catalog_total*100:.1f}%)")

# By magnitude threshold
print(f"\n{'Threshold':<10} {'Catalog':>8} {'Paired':>8} {'Pair Rate':>10}")
print("-" * 40)

summary_by_mag = {}
for mag_thresh in [4.5, 5.0, 5.5]:
    mask_cat = results_df["magnitude"] >= mag_thresh
    n_cat = mask_cat.sum()
    n_paired = results_df.loc[mask_cat, "is_paired"].sum()
    rate = n_paired / n_cat * 100 if n_cat > 0 else 0
    print(f"M>={mag_thresh:<5.1f} {n_cat:>8} {n_paired:>8} {rate:>9.1f}%")
    summary_by_mag[f"M>={mag_thresh}"] = {
        "catalog": int(n_cat),
        "paired": int(n_paired),
        "pair_rate_pct": round(rate, 1)
    }

# By year
print(f"\n{'Year':<8} {'Catalog':>8} {'Paired':>8} {'Pair Rate':>10}")
print("-" * 40)

summary_by_year = {}
for yr in sorted(results_df["year"].unique()):
    mask_yr = results_df["year"] == yr
    n_cat = mask_yr.sum()
    n_paired = results_df.loc[mask_yr, "is_paired"].sum()
    rate = n_paired / n_cat * 100 if n_cat > 0 else 0
    print(f"{yr} {n_cat:>8} {n_paired:>8} {rate:>9.1f}%")
    summary_by_year[str(yr)] = {
        "catalog": int(n_cat),
        "paired": int(n_paired),
        "pair_rate_pct": round(rate, 1)
    }

# By magnitude AND year (cross-tab)
print(f"\n{'Year':<8} {'M>=4.5':>10} {'M>=5.0':>10} {'M>=5.5':>10}")
print("-" * 42)
cross_tab = {}
for yr in sorted(results_df["year"].unique()):
    row_data = {}
    mask_yr = results_df["year"] == yr
    for mag_thresh in [4.5, 5.0, 5.5]:
        mask_both = mask_yr & (results_df["magnitude"] >= mag_thresh)
        n_paired = results_df.loc[mask_both, "is_paired"].sum()
        n_cat = mask_both.sum()
        row_data[f"M>={mag_thresh}"] = {"paired": int(n_paired), "catalog": int(n_cat)}
    cross_tab[yr] = row_data
    print(f"{yr} {row_data['M>=4.5']['paired']:>4}/{row_data['M>=4.5']['catalog']:<5} "
          f"{row_data['M>=5.0']['paired']:>4}/{row_data['M>=5.0']['catalog']:<5} "
          f"{row_data['M>=5.5']['paired']:>4}/{row_data['M>=5.5']['catalog']:<5}")

# Coverage quality distribution
print(f"\n--- Coverage Quality Distribution (paired events) ---")
paired_only = results_df[results_df["is_paired"]]
if len(paired_only) > 0:
    print(f"  Mean best coverage: {paired_only['best_coverage_pct'].mean():.1f}%")
    print(f"  Median best coverage: {paired_only['best_coverage_pct'].median():.1f}%")
    print(f"  Min best coverage: {paired_only['best_coverage_pct'].min():.1f}%")
    print(f"  Max best coverage: {paired_only['best_coverage_pct'].max():.1f}%")
    
    # Coverage buckets
    for bucket_min, bucket_max, label in [
        (0, 25, "0-25%"),
        (25, 50, "25-50%"),
        (50, 75, "50-75%"),
        (75, 100, "75-100%"),
        (100, 100.1, "100%")
    ]:
        n = ((paired_only["best_coverage_pct"] >= bucket_min) & 
             (paired_only["best_coverage_pct"] < bucket_max)).sum()
        print(f"    {label}: {n} events")

# ============================================================
# SAVE
# ============================================================
output = {
    "audit_name": "H3A Paired Event Audit",
    "timestamp": datetime.now().isoformat(),
    "config": {
        "radius_km": RADIUS_KM,
        "t_lag_days": T_LAG_DAYS,
        "effective_stations": EFFECTIVE_STATIONS,
        "pairing_criterion": ">=1 station within radius AND >=1 day of ULF data in T-14..T0"
    },
    "summary_by_magnitude": summary_by_mag,
    "summary_by_year": summary_by_year,
    "cross_tab_by_year_mag": {str(k): v for k, v in cross_tab.items()},
    "total_events": int(catalog_total),
    "total_paired": int(paired_total),
    "overall_pair_rate_pct": round(paired_total / catalog_total * 100, 1)
}

# Save JSON
outpath_json = f"{OUTPUT_DIR}/h3a_paired_event_audit.json"
with open(outpath_json, "w") as f:
    json.dump(output, f, indent=2)

# Save per-event detail
outpath_csv = f"{OUTPUT_DIR}/h3a_paired_event_detail.csv"
detail_df = results_df.drop(columns=["paired_stations"])
detail_df.to_csv(outpath_csv, index=False)

print(f"\nSaved: {outpath_json}")
print(f"Saved: {outpath_csv}")

print("\n" + "=" * 60)
print("H3A COMPLETE")
print("=" * 60)
