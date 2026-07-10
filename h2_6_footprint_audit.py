"""
H2.6 — GEOMAGNETIC FOOTPRINT AUDIT
====================================
Check how many earthquake events fall within sensing range
of the effective geomagnetic station network (SCN, MLB, YOG, SBG).

Key question:
  N(M>=4.5) = 6,513 events
  But how many are within ~300 km of any effective station?
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime

# ============================================================
# 1. CONFIG
# ============================================================
RADIUS_KM = 300  # conservative ULF detection radius
RADIUS_STRICT = 200  # stricter bound
RADIUS_LOOSE = 500   # optimistic bound

CATALOG_PATH = r"D:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv"
STATION_PATH = r"D:\multi\intial\lokasi_stasiun.csv"
OUTPUT_DIR = r"D:\multi\scalogramv3\debug\mag_v2b_swa\ulf2_historical"

# Effective stations from H1 (>99% of windows)
EFFECTIVE_STATIONS = ["SCN", "MLB", "YOG", "SBG"]
ALL_STATIONS = ["SBG", "SCN", "KPY", "LWA", "LPS", "SRG", "SKB", "CLP", "YOG",
                "TRT", "LUT", "ALR", "SMI", "SRO", "TNT", "TND", "GTO", "LWK",
                "PLU", "TRD", "JYP", "AMB", "GSI", "MLB"]


# ============================================================
# 2. HAVERSINE DISTANCE
# ============================================================
def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine distance in km between two lat/lon points."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


# ============================================================
# 3. LOAD DATA
# ============================================================
print("=" * 60)
print("H2.6 — GEOMAGNETIC FOOTPRINT AUDIT")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

# Stations — strip \xa0 (non-breaking space) before numeric conversion
stn_df = pd.read_csv(STATION_PATH, sep=";", encoding="utf-8-sig")
stn_df.columns = ["code", "lat", "lon"]
stn_df = stn_df.dropna(subset=["code"])
# Strip all whitespace including \xa0 from string columns
for col in ["code", "lat", "lon"]:
    stn_df[col] = stn_df[col].astype(str).str.replace("\xa0", "", regex=False).str.strip()
stn_df = stn_df[stn_df["code"] != ""]
stn_df["lat"] = pd.to_numeric(stn_df["lat"], errors="coerce")
stn_df["lon"] = pd.to_numeric(stn_df["lon"], errors="coerce")
stn_df = stn_df.dropna(subset=["lat", "lon"])
print(f"\nStations loaded: {len(stn_df)}")

# Catalog
cat_df = pd.read_csv(CATALOG_PATH)
print(f"Catalog loaded: {len(cat_df)} events")
print(f"  Columns: {cat_df.columns.tolist()}")
print(f"  Year range: {cat_df['datetime'].str[:4].min()} – {cat_df['datetime'].str[:4].max()}")
print(f"  Mag range: {cat_df['Magnitude'].min():.1f} – {cat_df['Magnitude'].max():.1f}")


# ============================================================
# 4. COMPUTE DISTANCES
# ============================================================
print("\nComputing epicenter distances to stations...")

# For each station, compute distance to every event
results = {}
for _, stn in stn_df.iterrows():
    code = stn["code"]
    dists = haversine_km(cat_df["Latitude"].values, cat_df["Longitude"].values,
                          stn["lat"], stn["lon"])
    results[code] = dists

# Minimum distance across selected stations
for label, stns, radius in [
    ("effective_4", EFFECTIVE_STATIONS, RADIUS_KM),
    ("effective_4_200km", EFFECTIVE_STATIONS, RADIUS_STRICT),
    ("effective_4_500km", EFFECTIVE_STATIONS, RADIUS_LOOSE),
    ("all_stations", ALL_STATIONS, RADIUS_KM),
]:
    min_dist = np.min([results[s] for s in stns if s in results], axis=0)
    within = min_dist <= radius
    n_within = within.sum()
    pct = n_within / len(cat_df) * 100

    print(f"\n--- {label} (<= {radius} km) ---")
    print(f"  Events within range: {n_within} / {len(cat_df)} ({pct:.1f}%)")

    # Breakdown by magnitude thresholds
    for mag_thresh, mag_label in [(4.5, "M>=4.5"), (5.0, "M>=5.0"), (5.5, "M>=5.5"), (6.0, "M>=6.0")]:
        mask = (cat_df["Magnitude"] >= mag_thresh) & within
        n_mag = mask.sum()
        n_total_mag = (cat_df["Magnitude"] >= mag_thresh).sum()
        if n_total_mag > 0:
            print(f"    {mag_label}: {n_mag} / {n_total_mag} ({n_mag/n_total_mag*100:.1f}%)")

    # Breakdown by year
    cat_df["year"] = cat_df["datetime"].str[:4].astype(int)
    print(f"\n  By year:")
    for yr in sorted(cat_df["year"].unique()):
        mask = (cat_df["year"] == yr) & within
        n_yr = mask.sum()
        n_yr_total = (cat_df["year"] == yr).sum()
        print(f"    {yr}: {n_yr} / {n_yr_total} ({n_yr/n_yr_total*100:.1f}%)")


# ============================================================
# 5. CLOSEST STATION ANALYSIS (effective_4, 300km)
# ============================================================
print("\n\n--- Closest Station Per Event (effective 4, <=300km) ---")
min_dist_eff = np.min([results[s] for s in EFFECTIVE_STATIONS], axis=0)
within_eff = min_dist_eff <= RADIUS_KM

def closest_station(dists_dict, stns, lat, lon):
    min_d = float('inf')
    min_s = None
    for s in stns:
        d = haversine_km(lat, lon, stn_df.loc[stn_df["code"]==s, "lat"].values[0],
                         stn_df.loc[stn_df["code"]==s, "lon"].values[0])
        if d < min_d:
            min_d = d
            min_s = s
    return min_s, min_d

closest_counts = {s: 0 for s in EFFECTIVE_STATIONS}
for i in range(len(cat_df)):
    if within_eff[i]:
        s, d = closest_station(results, EFFECTIVE_STATIONS, cat_df.iloc[i]["Latitude"], cat_df.iloc[i]["Longitude"])
        closest_counts[s] = closest_counts.get(s, 0) + 1

for s in EFFECTIVE_STATIONS:
    print(f"  {s}: {closest_counts.get(s, 0)} events closest ({closest_counts.get(s, 0)/within_eff.sum()*100:.1f}%)")


# ============================================================
# 6. SAVE RESULTS
# ============================================================
summary = {
    "audit_name": "H2.6 Geomagnetic Footprint Audit",
    "timestamp": datetime.now().isoformat(),
    "config": {
        "catalog": CATALOG_PATH,
        "stations": STATION_PATH,
        "radius_km": {"standard": RADIUS_KM, "strict": RADIUS_STRICT, "loose": RADIUS_LOOSE},
        "effective_stations": EFFECTIVE_STATIONS,
    },
    "total_events_in_catalog": len(cat_df),
    "results": {}
}

for label, stns, radius in [
    ("effective_4", EFFECTIVE_STATIONS, RADIUS_KM),
    ("effective_4_200km", EFFECTIVE_STATIONS, RADIUS_STRICT),
    ("effective_4_500km", EFFECTIVE_STATIONS, RADIUS_LOOSE),
    ("all_stations", ALL_STATIONS, RADIUS_KM),
]:
    min_dist = np.min([results[s] for s in stns if s in results], axis=0)
    within = min_dist <= radius
    n_within = within.sum()

    r = {
        "stations": stns,
        "radius_km": radius,
        "events_within": int(n_within),
        "percent": round(float(n_within / len(cat_df) * 100), 1),
        "by_magnitude": {}
    }
    for mag_thresh, mag_label in [(4.5, "M≥4.5"), (5.0, "M≥5.0"), (5.5, "M≥5.5")]:
        mask = (cat_df["Magnitude"] >= mag_thresh) & within
        n_total_mag = (cat_df["Magnitude"] >= mag_thresh).sum()
        r["by_magnitude"][mag_label] = {
            "n_within": int(mask.sum()),
            "n_total": int(n_total_mag),
            "percent": round(float(mask.sum() / n_total_mag * 100) if n_total_mag > 0 else 0, 1)
        }
    summary["results"][label] = r

# Nearest station breakdown
summary["nearest_station_breakdown"] = {
    s: int(closest_counts.get(s, 0)) for s in EFFECTIVE_STATIONS
}

outpath = f"{OUTPUT_DIR}/h2_6_footprint_audit.json"
with open(outpath, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\n\nResults saved to: {outpath}")

print("\n" + "=" * 60)
print("H2.6 COMPLETE")

# Final verdict
eff4_300 = summary["results"]["effective_4"]
m45 = eff4_300["by_magnitude"]["M≥4.5"]
m50 = eff4_300["by_magnitude"]["M≥5.0"]
m55 = eff4_300["by_magnitude"]["M≥5.5"]
print(f"\n  FINAL VERDICT (effective 4 stations, 300km):")
print(f"    M≥4.5: {m45['n_within']} / {m45['n_total']} ({m45['percent']}%)")
print(f"    M≥5.0: {m50['n_within']} / {m50['n_total']} ({m50['percent']}%)")
print(f"    M≥5.5: {m55['n_within']} / {m55['n_total']} ({m55['percent']}%)")
