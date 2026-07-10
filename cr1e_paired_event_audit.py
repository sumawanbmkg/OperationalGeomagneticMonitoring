"""
CR1E-1 — Paired Event Audit for Recovered 2024-2025 Data

For each earthquake event in 2024-2025 catalog, determine:
  1. Is there >=1 recovered station within 300 km?
  2. Does that station have ULF data (via recovered .npz) for T-14..T0 window?

An event is PAIRED only if BOTH conditions hold.

This answers: How many 2024-2025 catalog events are usable for MAG-E training
given the recovered ULF archive?
"""
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta

# ============================================================
# CONFIG
# ============================================================
RADIUS_KM = 300
T_LAG_DAYS = 14

CATALOG_PATH = r"D:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv"
STATION_PATH = r"D:\multi\intial\lokasi_stasiun.csv"
RECOVERED_DIRS = [
    r"D:\multi\scalogramv3\recovered\2024_full",
    r"D:\multi\scalogramv3\recovered\2025_full",
]
OUTPUT_DIR = r"D:\multi\scalogramv3"

# All stations appearing in recovered data
RECOVERED_STATIONS = ["SCN", "MLB", "YOG", "SBG", "ALR", "CLP", "GTO", "KPY", "LUT", "LWA"]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


# ============================================================
# 1. BUILD STATION AVAILABILITY FROM RECOVERED .NPZ FILES
# ============================================================
print("=" * 60)
print("CR1E-1 - PAIRED EVENT AUDIT (2024-2025 RECOVERED)")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

station_dates = {stn: set() for stn in RECOVERED_STATIONS}

for d in RECOVERED_DIRS:
    if not os.path.isdir(d):
        print(f"  WARNING: Directory not found: {d}")
        continue
    for fname in os.listdir(d):
        if not fname.endswith(".npz"):
            continue
        # Format: STATION_YYYYMMDD.npz
        parts = fname.replace(".npz", "").split("_")
        if len(parts) != 2:
            continue
        stn, date_str = parts
        if stn not in station_dates:
            continue
        try:
            dt = datetime.strptime(date_str, "%Y%m%d").date()
            station_dates[stn].add(dt)
        except ValueError:
            continue

print(f"\nRecovered station coverage:")
total_files = 0
for stn in RECOVERED_STATIONS:
    n = len(station_dates[stn])
    total_files += n
    print(f"  {stn}: {n} unique dates")
print(f"Total files scanned: {total_files}")

# ============================================================
# 2. LOAD STATION COORDINATES
# ============================================================
stn_df = pd.read_csv(STATION_PATH, sep=";", encoding="utf-8-sig")
stn_df.columns = ["code", "lat", "lon"]
stn_df = stn_df.dropna(subset=["code"])
for col in ["code", "lat", "lon"]:
    stn_df[col] = stn_df[col].astype(str).str.replace("\xa0", "", regex=False).str.strip()
stn_df = stn_df[stn_df["code"] != ""]
stn_df["lat"] = pd.to_numeric(stn_df["lat"], errors="coerce")
stn_df["lon"] = pd.to_numeric(stn_df["lon"], errors="coerce")
stn_df = stn_df.dropna(subset=["lat", "lon"])

stn_coords = {}
for stn in RECOVERED_STATIONS:
    row = stn_df[stn_df["code"] == stn]
    if len(row) > 0:
        stn_coords[stn] = (row["lat"].values[0], row["lon"].values[0])

print(f"\nStation coordinates resolved: {len(stn_coords)}/{len(RECOVERED_STATIONS)}")

# ============================================================
# 3. LOAD CATALOG & FILTER 2024-2025
# ============================================================
cat_df = pd.read_csv(CATALOG_PATH)
cat_df["event_dt"] = pd.to_datetime(cat_df["datetime"])
cat_df["event_date"] = cat_df["event_dt"].dt.date
cat_df["year"] = cat_df["event_dt"].dt.year

cat_2425 = cat_df[(cat_df["year"] >= 2024) & (cat_df["year"] <= 2025)].copy()
print(f"\nCatalog: {len(cat_df)} total, {len(cat_2425)} events in 2024-2025")

# ============================================================
# 4. PAIRING LOGIC
# ============================================================
print("\n--- Pairing events to recovered ULF coverage ---")

paired_results = []

for idx, evt in cat_2425.iterrows():
    evt_lat = evt["Latitude"]
    evt_lon = evt["Longitude"]
    evt_date = evt["event_date"]
    evt_mag = evt["Magnitude"]
    evt_year = evt["year"]

    # Find recovered stations within radius
    nearby_stations = []
    for stn in RECOVERED_STATIONS:
        if stn not in stn_coords:
            continue
        slat, slon = stn_coords[stn]
        dist = haversine_km(evt_lat, evt_lon, slat, slon)
        if dist <= RADIUS_KM:
            nearby_stations.append((stn, dist))

    # Check T-14 -> T0 coverage for each nearby station
    paired_stations = []
    for stn, dist in nearby_stations:
        avail_dates = station_dates[stn]
        required_dates = set()
        for d_offset in range(0, T_LAG_DAYS + 1):
            req_date = evt_date - timedelta(days=d_offset)
            required_dates.add(req_date)

        available_count = sum(1 for d in required_dates if d in avail_dates)
        coverage_pct = available_count / len(required_dates) * 100

        if available_count > 0:
            paired_stations.append({
                "station": stn,
                "distance_km": round(dist, 1),
                "coverage_days": available_count,
                "required_days": len(required_dates),
                "coverage_pct": round(coverage_pct, 1),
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
        "best_coverage_pct": best_coverage,
    })

results_df = pd.DataFrame(paired_results)
print(f"Processed {len(results_df)} events")

# ============================================================
# 5. SUMMARY TABLES
# ============================================================
print("\n" + "=" * 60)
print("CR1E-1 RESULTS - PAIRED EVENT AUDIT (2024-2025 RECOVERED)")
print("=" * 60)

# Base counts
catalog_total = len(results_df)
paired_total = results_df["is_paired"].sum()
print(f"\nAll events:   Catalog={catalog_total}, Paired={paired_total} ({paired_total/catalog_total*100:.1f}%)")

# By magnitude threshold
print(f"\n{'Threshold':<10} {'Catalog':>8} {'Paired':>8} {'Pair Rate':>10}")
print("-" * 40)

summary_by_mag = {}
for mag_thresh in [4.5, 5.0, 5.5, 6.0]:
    mask_cat = results_df["magnitude"] >= mag_thresh
    n_cat = mask_cat.sum()
    n_paired = results_df.loc[mask_cat, "is_paired"].sum()
    rate = n_paired / n_cat * 100 if n_cat > 0 else 0
    print(f"M>={mag_thresh:<5.1f} {n_cat:>8} {n_paired:>8} {rate:>9.1f}%")
    summary_by_mag[f"M>={mag_thresh}"] = {
        "catalog": int(n_cat),
        "paired": int(n_paired),
        "pair_rate_pct": round(rate, 1),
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
        "pair_rate_pct": round(rate, 1),
    }

# By magnitude AND year (cross-tab)
print(f"\n{'Year':<8} {'M>=4.5':>10} {'M>=5.0':>10} {'M>=5.5':>10} {'M>=6.0':>10}")
print("-" * 52)
cross_tab = {}
for yr in sorted(results_df["year"].unique()):
    row_data = {}
    mask_yr = results_df["year"] == yr
    for mag_thresh in [4.5, 5.0, 5.5, 6.0]:
        mask_both = mask_yr & (results_df["magnitude"] >= mag_thresh)
        n_paired = results_df.loc[mask_both, "is_paired"].sum()
        n_cat = mask_both.sum()
        row_data[f"M>={mag_thresh}"] = {"paired": int(n_paired), "catalog": int(n_cat)}
    cross_tab[yr] = row_data
    print(f"{yr} {row_data['M>=4.5']['paired']:>4}/{row_data['M>=4.5']['catalog']:<5} "
          f"{row_data['M>=5.0']['paired']:>4}/{row_data['M>=5.0']['catalog']:<5} "
          f"{row_data['M>=5.5']['paired']:>4}/{row_data['M>=5.5']['catalog']:<5} "
          f"{row_data['M>=6.0']['paired']:>4}/{row_data['M>=6.0']['catalog']:<5}")

# Coverage quality distribution
print(f"\n--- Coverage Quality Distribution (paired events) ---")
paired_only = results_df[results_df["is_paired"]]
if len(paired_only) > 0:
    print(f"  Mean best coverage:   {paired_only['best_coverage_pct'].mean():.1f}%")
    print(f"  Median best coverage: {paired_only['best_coverage_pct'].median():.1f}%")
    print(f"  Min best coverage:    {paired_only['best_coverage_pct'].min():.1f}%")
    print(f"  Max best coverage:    {paired_only['best_coverage_pct'].max():.1f}%")

    for bucket_min, bucket_max, label in [
        (0, 25, "0-25%"),
        (25, 50, "25-50%"),
        (50, 75, "50-75%"),
        (75, 100, "75-100%"),
        (100, 100.1, "100%"),
    ]:
        n = ((paired_only["best_coverage_pct"] >= bucket_min) &
             (paired_only["best_coverage_pct"] < bucket_max)).sum()
        print(f"    {label}: {n} events")

# By station prevalence (among paired events, which stations contributed most)
print(f"\n--- Station Contribution (how many paired events each station covers) ---")
stn_event_counts = {stn: 0 for stn in RECOVERED_STATIONS}
for _, row in paired_only.iterrows():
    stations_used = set(s["station"] for s in row["paired_stations"])
    for s in stations_used:
        if s in stn_event_counts:
            stn_event_counts[s] += 1

for stn, cnt in sorted(stn_event_counts.items(), key=lambda x: -x[1]):
    print(f"  {stn}: {cnt} events ({cnt/len(paired_only)*100:.1f}% of paired)")

# ============================================================
# 6. SAVE
# ============================================================
output = {
    "audit_name": "CR1E-1 Paired Event Audit",
    "timestamp": datetime.now().isoformat(),
    "config": {
        "radius_km": RADIUS_KM,
        "t_lag_days": T_LAG_DAYS,
        "recovered_stations": RECOVERED_STATIONS,
        "recovered_directories": RECOVERED_DIRS,
        "pairing_criterion": ">=1 station within radius AND >=1 day of recovered ULF data in T-14..T0",
    },
    "summary_by_magnitude": summary_by_mag,
    "summary_by_year": summary_by_year,
    "cross_tab_by_year_mag": {str(k): v for k, v in cross_tab.items()},
    "total_events": int(catalog_total),
    "total_paired": int(paired_total),
    "overall_pair_rate_pct": round(paired_total / catalog_total * 100, 1),
    "station_coverage_dates": {stn: len(station_dates[stn]) for stn in RECOVERED_STATIONS},
    "station_event_counts": stn_event_counts,
}

outpath_json = f"{OUTPUT_DIR}/cr1e1_paired_event_audit.json"
with open(outpath_json, "w") as f:
    json.dump(output, f, indent=2)

outpath_csv = f"{OUTPUT_DIR}/cr1e1_paired_event_detail.csv"
detail_df = results_df.drop(columns=["paired_stations"])
detail_df.to_csv(outpath_csv, index=False)

print(f"\nSaved: {outpath_json}")
print(f"Saved: {outpath_csv}")

print("\n" + "=" * 60)
print("CR1E-1 COMPLETE")
print("=" * 60)
