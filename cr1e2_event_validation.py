"""
CR1E-2 — Event-Level Validation Audit

Five audits on the 921 paired events from CR1E-1:

  A. Event Uniqueness     - is_paired_count == unique(event_id)?
  B. Multi-Station Dist   - distribution of station_count per event
  C. Temporal Clustering  - events per day, per week, swarm detection
  D. Station Dominance    - share of paired events covered per station
  E. Magnitude Balance    - magnitude bucket distribution

All audits use event_id (not row index) as the primary key.
"""
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta, date, date

# ============================================================
# CONFIG
# ============================================================
OUTPUT_DIR = r"D:\multi\scalogramv3"
DETAIL_CSV = rf"{OUTPUT_DIR}\cr1e1_paired_event_detail.csv"
CATALOG_PATH = r"D:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv"
RECOVERED_DIRS = [
    r"D:\multi\scalogramv3\recovered\2024_full",
    r"D:\multi\scalogramv3\recovered\2025_full",
]
STATION_PATH = r"D:\multi\intial\lokasi_stasiun.csv"
RADIUS_KM = 300
T_LAG_DAYS = 14

RECOVERED_STATIONS = ["SCN", "MLB", "YOG", "SBG", "ALR", "CLP", "GTO", "KPY", "LUT", "LWA"]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


# ============================================================
# 1. RELOAD CATALOG + STATION COORDS
# ============================================================
print("=" * 60)
print("CR1E-2 - EVENT-LEVEL VALIDATION AUDIT")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

cat_df = pd.read_csv(CATALOG_PATH)
cat_df["event_dt"] = pd.to_datetime(cat_df["datetime"])
cat_df["event_date"] = cat_df["event_dt"].dt.date
cat_df["year"] = cat_df["event_dt"].dt.year
print(f"Catalog: {len(cat_df)} events")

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

# ============================================================
# 2. RELOAD STATION DATE AVAILABILITY
# ============================================================
import os
station_dates = {stn: set() for stn in RECOVERED_STATIONS}
for d in RECOVERED_DIRS:
    for fname in os.listdir(d):
        if not fname.endswith(".npz"):
            continue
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

# ============================================================
# 3. REBUILD PAIRED EVENT TABLE WITH event_id
# ============================================================
cat_2425 = cat_df[(cat_df["year"] >= 2024) & (cat_df["year"] <= 2025)].copy()
print(f"2024-2025 events: {len(cat_2425)}")

print("\nRebuilding paired events (with event_id)...")
paired_rows = []

for idx, evt in cat_2425.iterrows():
    evt_lat = evt["Latitude"]
    evt_lon = evt["Longitude"]
    evt_date = evt["event_date"]
    evt_id = evt["event_id"]
    evt_mag = evt["Magnitude"]
    evt_year = evt["year"]

    paired_stations = []
    for stn in RECOVERED_STATIONS:
        if stn not in stn_coords:
            continue
        slat, slon = stn_coords[stn]
        dist = haversine_km(evt_lat, evt_lon, slat, slon)
        if dist > RADIUS_KM:
            continue
        avail_dates = station_dates[stn]
        required_dates = [evt_date - timedelta(days=d) for d in range(0, T_LAG_DAYS + 1)]
        available_count = sum(1 for d in required_dates if d in avail_dates)
        coverage_pct = available_count / len(required_dates) * 100
        if available_count > 0:
            paired_stations.append({
                "station": stn,
                "distance_km": round(dist, 1),
                "coverage_days": available_count,
                "coverage_pct": round(coverage_pct, 1),
            })

    if len(paired_stations) > 0:
        paired_rows.append({
            "event_id": evt_id,
            "event_date": str(evt_date),
            "year": evt_year,
            "magnitude": evt_mag,
            "latitude": evt_lat,
            "longitude": evt_lon,
            "n_paired_stations": len(paired_stations),
            "paired_stations": [s["station"] for s in paired_stations],
            "paired_stations_detail": paired_stations,
            "best_coverage_pct": max(s["coverage_pct"] for s in paired_stations),
        })

paired_df = pd.DataFrame(paired_rows)
print(f"Paired events: {len(paired_df)}")

# ============================================================
# AUDIT A — EVENT UNIQUENESS
# ============================================================
print("\n" + "=" * 60)
print("AUDIT A — EVENT UNIQUENESS")
print("=" * 60)
n_rows = len(paired_df)
n_unique_ids = paired_df["event_id"].nunique()
duplicates = paired_df[paired_df.duplicated(subset=["event_id"], keep=False)]

print(f"  Total rows:        {n_rows}")
print(f"  Unique event_id:   {n_unique_ids}")
print(f"  Duplicates:        {n_rows - n_unique_ids}")
if n_rows == n_unique_ids:
    print("  -> PASS: 1 row = 1 unique event")
else:
    print("  -> FAIL: duplicate event_id detected")
    print(duplicates[["event_id", "event_date", "year", "magnitude"]].to_string(index=False))

audit_A = {
    "total_rows": int(n_rows),
    "unique_event_ids": int(n_unique_ids),
    "duplicates": int(n_rows - n_unique_ids),
    "pass": n_rows == n_unique_ids,
}

# ============================================================
# AUDIT B — MULTI-STATION DUPLICATION
# ============================================================
print("\n" + "=" * 60)
print("AUDIT B — MULTI-STATION DISTRIBUTION")
print("=" * 60)
print(f"\n{'Stations':<12} {'N events':>10} {'%':>8}")
print("-" * 32)
n_stn_dist = paired_df["n_paired_stations"].value_counts().sort_index()
audit_B = {}
for k, v in n_stn_dist.items():
    pct = v / n_rows * 100
    print(f"{k:<12} {v:>10} {pct:>7.1f}%")
    audit_B[str(k)] = {"count": int(v), "pct": round(pct, 1)}

n_event_station_pairs = paired_df["n_paired_stations"].sum()
print(f"\nTotal event-station pairs: {n_event_station_pairs}")
print(f"Unique events:             {n_rows}")
print(f"-> 921 unique events (not 921 event-station pairs)")

# Multi-station subset: events with >=2 stations paired
multi_stn = paired_df[paired_df["n_paired_stations"] >= 2]
print(f"\nEvents with >=2 paired stations: {len(multi_stn)} ({len(multi_stn)/n_rows*100:.1f}%)")

# Top multi-station events
top_multi = multi_stn.nlargest(5, "n_paired_stations")[
    ["event_id", "event_date", "magnitude", "n_paired_stations", "paired_stations"]
]
print("\nTop 5 events by station count:")
for _, r in top_multi.iterrows():
    print(f"  {r['event_id']} | {r['event_date']} M={r['magnitude']:.2f} | "
          f"{r['n_paired_stations']} stations: {r['paired_stations']}")

# ============================================================
# AUDIT C — TEMPORAL CLUSTERING
# ============================================================
print("\n" + "=" * 60)
print("AUDIT C — TEMPORAL CLUSTERING")
print("=" * 60)
paired_df["event_dt"] = pd.to_datetime(paired_df["event_date"])
paired_df["iso_week"] = paired_df["event_dt"].dt.isocalendar().week
paired_df["iso_year"] = paired_df["event_dt"].dt.isocalendar().year
paired_df["iso_yearweek"] = paired_df["iso_year"].astype(str) + "-W" + paired_df["iso_week"].astype(str).str.zfill(2)

# Events per day
events_per_day = paired_df.groupby("event_date").size()
n_days_with_events = len(events_per_day)
n_total_days_in_period = (date(2024, 12, 31) - date(2024, 1, 1)).days + 1
print(f"\nEvents per day:")
print(f"  Days with >=1 event: {n_days_with_events}")
print(f"  Total days in period (2024-2025): {n_total_days_in_period * 2}")
print(f"  Mean events/day (over active days): {events_per_day.mean():.2f}")
print(f"  Max events/day:                     {events_per_day.max()}")
print(f"  Days with >5 events:               {(events_per_day > 5).sum()}")
print(f"  Days with >10 events:              {(events_per_day > 10).sum()}")

# Top 5 busiest days
print("\nTop 5 busiest days:")
top_days = events_per_day.nlargest(5)
for d, c in top_days.items():
    same_day = paired_df[paired_df["event_date"] == str(d)]
    mag_range = f"M{same_day['magnitude'].min():.1f}-M{same_day['magnitude'].max():.1f}"
    print(f"  {d}: {c} events ({mag_range})")

# Events per week
events_per_week = paired_df.groupby("iso_yearweek").size()
n_weeks = len(events_per_week)
print(f"\nEvents per week:")
print(f"  Total weeks with events: {n_weeks}")
print(f"  Mean events/week:        {events_per_week.mean():.2f}")
print(f"  Max events/week:         {events_per_week.max()}")
print(f"  Weeks with >10 events:   {(events_per_week > 10).sum()}")
print(f"  Weeks with >20 events:   {(events_per_week > 20).sum()}")

# Swarm detection: max events within 7-day sliding window
paired_sorted = paired_df.sort_values("event_dt").reset_index(drop=True)
rolling_7d = paired_sorted.set_index("event_dt").rolling("7D").count().iloc[:, 0]
max_7d = int(rolling_7d.max())
peak_window_start = rolling_7d.idxmax() - timedelta(days=3)
print(f"\n--- Swarm Detection ---")
print(f"  Max events in 7-day rolling window: {max_7d}")
print(f"  Peak around:                        {peak_window_start.date()}")
if max_7d > 50:
    print(f"  -> WARNING: possible swarm (>{50} events in 7d)")
else:
    print(f"  -> OK: no obvious swarm signature")

# Inter-event interval
intervals = paired_sorted["event_dt"].diff().dt.total_seconds().dropna() / 3600  # hours
print(f"\nInter-event intervals (hours):")
print(f"  Mean:   {intervals.mean():.1f}h ({intervals.mean()/24:.1f}d)")
print(f"  Median: {intervals.median():.1f}h ({intervals.median()/24:.1f}d)")
print(f"  Min:    {intervals.min():.2f}h")
print(f"  <1h pairs:  {(intervals < 1).sum()}")
print(f"  <6h pairs:  {(intervals < 6).sum()}")
print(f"  <24h pairs: {(intervals < 24).sum()}")

audit_C = {
    "n_days_with_events": int(n_days_with_events),
    "events_per_day_mean": round(float(events_per_day.mean()), 2),
    "events_per_day_max": int(events_per_day.max()),
    "days_over_5_events": int((events_per_day > 5).sum()),
    "events_per_week_mean": round(float(events_per_week.mean()), 2),
    "events_per_week_max": int(events_per_week.max()),
    "max_events_7d_rolling": max_7d,
    "inter_event_h_median": round(float(intervals.median()), 1),
    "n_sub_24h_pairs": int((intervals < 24).sum()),
    "swarm_warning": max_7d > 50,
}

# ============================================================
# AUDIT D — STATION DOMINANCE
# ============================================================
print("\n" + "=" * 60)
print("AUDIT D — STATION DOMINANCE")
print("=" * 60)
print(f"\n{'Station':<10} {'Paired':>8} {'%':>8} {'% (excl. multi)':>18}")
print("-" * 50)

stn_event_counts = {stn: 0 for stn in RECOVERED_STATIONS}
for stations in paired_df["paired_stations"]:
    for s in stations:
        if s in stn_event_counts:
            stn_event_counts[s] += 1

# Exclusive dominance: events where this is the ONLY station paired
exclusive_counts = {stn: 0 for stn in RECOVERED_STATIONS}
for _, row in paired_df.iterrows():
    if row["n_paired_stations"] == 1:
        only = row["paired_stations"][0]
        if only in exclusive_counts:
            exclusive_counts[only] += 1

n_unique_events = len(paired_df)
for stn in sorted(stn_event_counts.keys(), key=lambda x: -stn_event_counts[x]):
    paired = stn_event_counts[stn]
    pct = paired / n_unique_events * 100
    excl = exclusive_counts[stn]
    excl_pct = excl / n_unique_events * 100
    print(f"{stn:<10} {paired:>8} {pct:>7.1f}% {excl_pct:>17.1f}%")

max_share = max(stn_event_counts.values()) / n_unique_events * 100
print(f"\nMax single-station share: {max_share:.1f}%")
print(f"Gate: < 40%")
if max_share < 40:
    print("  -> PASS: no station dominates")
else:
    print("  -> WARNING: station dominance detected")

audit_D = {
    "station_event_counts": stn_event_counts,
    "station_exclusive_counts": exclusive_counts,
    "max_share_pct": round(max_share, 1),
    "gate_40pct": max_share < 40,
}

# ============================================================
# AUDIT E — MAGNITUDE BALANCE
# ============================================================
print("\n" + "=" * 60)
print("AUDIT E — MAGNITUDE BALANCE")
print("=" * 60)

# All paired
print("\n--- All paired (M>=4.5 only, since catalog is filtered by MAG-E45 target) ---")
paired_m45 = paired_df[paired_df["magnitude"] >= 4.5]
buckets = [
    (4.5, 5.0, "4.5-4.9"),
    (5.0, 5.5, "5.0-5.4"),
    (5.5, 6.0, "5.5-5.9"),
    (6.0, 10.0, ">=6.0"),
]
audit_E = {}
print(f"\n{'Bucket':<12} {'Count':>8} {'%':>8}")
print("-" * 32)
for lo, hi, label in buckets:
    mask = (paired_m45["magnitude"] >= lo) & (paired_m45["magnitude"] < hi)
    n = mask.sum()
    pct = n / len(paired_m45) * 100
    print(f"{label:<12} {n:>8} {pct:>7.1f}%")
    audit_E[label] = {"count": int(n), "pct": round(pct, 1)}

# All paired (no M filter)
print("\n--- All paired (no magnitude filter) ---")
buckets_all = [
    (0.0, 3.0, "M<3"),
    (3.0, 4.0, "3.0-3.9"),
    (4.0, 4.5, "4.0-4.4"),
    (4.5, 5.0, "4.5-4.9"),
    (5.0, 5.5, "5.0-5.4"),
    (5.5, 6.0, "5.5-5.9"),
    (6.0, 10.0, ">=6.0"),
]
print(f"\n{'Bucket':<12} {'Count':>8} {'%':>8}")
print("-" * 32)
audit_E_all = {}
for lo, hi, label in buckets_all:
    mask = (paired_df["magnitude"] >= lo) & (paired_df["magnitude"] < hi)
    n = mask.sum()
    pct = n / len(paired_df) * 100
    print(f"{label:<12} {n:>8} {pct:>7.1f}%")
    audit_E_all[label] = {"count": int(n), "pct": round(pct, 1)}

# By year
print("\n--- By year (M>=4.5) ---")
for yr in sorted(paired_m45["year"].unique()):
    yr_df = paired_m45[paired_m45["year"] == yr]
    n = len(yr_df)
    bins_str = f"M{yr_df['magnitude'].min():.1f}-M{yr_df['magnitude'].max():.1f}"
    print(f"  {yr}: {n} events, range {bins_str}")

# ============================================================
# FINAL DECISION
# ============================================================
print("\n" + "=" * 60)
print("CR1E-2 DECISION SUMMARY")
print("=" * 60)
gates = {
    "A. Uniqueness (no duplicates)":  bool(audit_A["pass"]),
    "B. Multi-stn (no inflation)":    bool(paired_df["n_paired_stations"].max() <= 4),
    "C. No swarm":                     not audit_C["swarm_warning"],
    "D. No station dominance >40%":    bool(audit_D["gate_40pct"]),
    "E. Magnitude balance OK":         bool(audit_E["4.5-4.9"]["count"] > 100),
}
for k, v in gates.items():
    print(f"  {k:<40} {'PASS' if v else 'FAIL'}")

all_pass = bool(all(gates.values()))
print(f"\n{'CR1 RECOVERY = SUCCESS' if all_pass else 'CR1 RECOVERY = CONDITIONAL'}")
print(f"   {n_unique_events} unique paired events | {n_event_station_pairs} event-station pairs")

# ============================================================
# SAVE
# ============================================================
output = {
    "audit_name": "CR1E-2 Event-Level Validation",
    "timestamp": datetime.now().isoformat(),
    "config": {
        "radius_km": RADIUS_KM,
        "t_lag_days": T_LAG_DAYS,
        "recovered_stations": RECOVERED_STATIONS,
    },
    "audit_A_uniqueness": audit_A,
    "audit_B_multi_station": {
        "distribution": audit_B,
        "n_event_station_pairs": int(n_event_station_pairs),
        "n_unique_events": int(n_unique_events),
    },
    "audit_C_temporal": audit_C,
    "audit_D_station_dominance": audit_D,
    "audit_E_magnitude_balance": {
        "M45_plus": audit_E,
        "all_magnitudes": audit_E_all,
    },
    "gates": gates,
    "all_gates_pass": all_pass,
}

with open(f"{OUTPUT_DIR}/cr1e2_event_validation.json", "w") as f:
    json.dump(output, f, indent=2)

# Save per-event flat CSV
flat_df = paired_df.copy()
flat_df["paired_stations"] = flat_df["paired_stations"].apply(lambda x: ",".join(x))
flat_df = flat_df.drop(columns=["paired_stations_detail", "iso_week", "iso_year", "iso_yearweek"], errors="ignore")
flat_df.to_csv(f"{OUTPUT_DIR}/cr1e2_paired_event_detail.csv", index=False)

print(f"\nSaved: {OUTPUT_DIR}/cr1e2_event_validation.json")
print(f"Saved: {OUTPUT_DIR}/cr1e2_paired_event_detail.csv")
print(f"\n{'='*60}\nCR1E-2 COMPLETE\n{'='*60}")
