"""
H3B — Event Temporal Stability Audit

After H3A identified paired events, H3B examines:
1. Temporal clustering (are events spread or clumped?)
2. Coverage quality per paired event (T-14 full vs partial)
3. Station contribution per event
4. Minimum viable training set assessment
"""
import pandas as pd
import numpy as np
import json
from datetime import datetime
from collections import Counter

DETAIL_PATH = r"D:\multi\scalogramv3\h3a_paired_event_detail.csv"
OUTPUT_DIR = r"D:\multi\scalogramv3"

print("=" * 60)
print("H3B - TEMPORAL STABILITY & COVERAGE QUALITY AUDIT")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

df = pd.read_csv(DETAIL_PATH)
paired = df[df["is_paired"] == True].copy()
print(f"Paired events: {len(paired)}")

# ============================================================
# 1. TEMPORAL DISTRIBUTION
# ============================================================
print("\n--- 1. Temporal Distribution ---")

# Monthly distribution
paired["event_dt"] = pd.to_datetime(paired["event_date"])
paired["month"] = paired["event_dt"].dt.to_period("M")
monthly = paired.groupby("month").agg(
    count=("event_idx", "count"),
    mean_mag=("magnitude", "mean"),
    min_mag=("magnitude", "min"),
    max_mag=("magnitude", "max")
).reset_index()

print(f"\nMonthly paired event counts:")
for _, row in monthly.iterrows():
    bar = "#" * min(row["count"], 50)
    print(f"  {row['month']}: {row['count']:>3} {bar}")

# Gap analysis
print(f"\n--- Gap Analysis ---")
paired_sorted = paired.sort_values("event_dt").reset_index(drop=True)
gaps = []
for i in range(1, len(paired_sorted)):
    gap_days = (paired_sorted.loc[i, "event_dt"] - paired_sorted.loc[i-1, "event_dt"]).days
    gaps.append(gap_days)

if gaps:
    gaps_arr = np.array(gaps)
    print(f"  Mean gap between paired events: {gaps_arr.mean():.1f} days")
    print(f"  Median gap: {np.median(gaps_arr):.1f} days")
    print(f"  Max gap: {gaps_arr.max()} days")
    print(f"  Min gap: {gaps_arr.min()} days")
    print(f"  Gaps > 30 days: {(gaps_arr > 30).sum()}")
    print(f"  Gaps > 90 days: {(gaps_arr > 90).sum()}")

# ============================================================
# 2. COVERAGE QUALITY BREAKDOWN
# ============================================================
print("\n--- 2. Coverage Quality (best station) ---")

# best_coverage_pct is from H3A detail
for mag in [4.5, 5.0, 5.5]:
    sub = paired[paired["magnitude"] >= mag]
    if len(sub) == 0:
        print(f"\n  M>={mag}: NO PAIRED EVENTS")
        continue
    print(f"\n  M>={mag}: {len(sub)} paired events")
    print(f"    Mean coverage: {sub['best_coverage_pct'].mean():.1f}%")
    print(f"    Full coverage (100%): {(sub['best_coverage_pct'] == 100).sum()}")
    print(f"    High coverage (>=75%): {(sub['best_coverage_pct'] >= 75).sum()}")
    print(f"    Partial coverage (<75%): {(sub['best_coverage_pct'] < 75).sum()}")

# ============================================================
# 3. STATION CONTRIBUTION
# ============================================================
print("\n--- 3. Station Contribution (how many events each station pairs) ---")
# From H3A, count which stations appear as paired_stations
# We need the full detail for this
full_detail = pd.read_json(r"D:\multi\scalogramv3\h3a_paired_event_detail.json", lines=False) if False else None

# Use the paired_stations info from the original JSON
# Actually let's re-read from H3A output
import os
h3a_json = r"D:\multi\scalogramv3\h3a_paired_event_audit.json"
if os.path.exists(h3a_json):
    with open(h3a_json) as f:
        h3a_data = json.load(f)

# We can infer station contribution from detail csv
# n_paired_stations > 0 means it's paired
# But we don't have station names in detail csv (dropped in save)
# Let's count by year and nearby station count
print("  Events by number of paired stations:")
for n in sorted(paired["n_paired_stations"].unique()):
    count = (paired["n_paired_stations"] == n).sum()
    print(f"    {n} station(s): {count} events")

# ============================================================
# 4. MINIMUM VIABLE TRAINING SET ASSESSMENT
# ============================================================
print("\n--- 4. Training Set Viability ---")

# Statistical power estimate
# For exceedance probability, need minimum ~50 positive events per class
print("  Minimum events for stable probability estimate: ~50")
print("  Minimum for train/test split (80/20): ~63")
print()

for mag_thresh in [4.5, 5.0, 5.5]:
    sub = paired[paired["magnitude"] >= mag_thresh]
    n = len(sub)
    n_full_cov = (sub["best_coverage_pct"] == 100).sum() if n > 0 else 0
    
    if mag_thresh == 4.5:
        target_label = "MAG-E45"
    elif mag_thresh == 5.0:
        target_label = "MAG-E50"
    else:
        target_label = "MAG-E55"
    
    print(f"  {target_label} (M>={mag_thresh}):")
    print(f"    Paired events: {n}")
    print(f"    Full coverage: {n_full_cov}")
    if n >= 50:
        print(f"    VIABLE for training (meets minimum)")
    elif n >= 30:
        print(f"    MARGINAL (below recommended minimum)")
    elif n > 0:
        print(f"    INSUFFICIENT for standalone training")
    else:
        print(f"    DEAD — no usable events")
    print()

# ============================================================
# 5. YEAR-ONLY PAIRED EVENTS (single-station)
# ============================================================
print("\n--- 5. Effective Training Windows ---")
print("  Years with data: 2018, 2019 (primary)")
print("  2020: minimal (20 events, 10 M>=4.5)")
print("  2021-2025: ZERO paired events")
print()

train_2018_2019 = paired[(paired["year"] == 2018) | (paired["year"] == 2019)]
print(f"  Training set (2018+2019 only): {len(train_2018_2019)} events")
for mag in [4.5, 5.0, 5.5]:
    n = (train_2018_2019["magnitude"] >= mag).sum()
    print(f"    M>={mag}: {n}")

# ============================================================
# SAVE
# ============================================================
output = {
    "audit_name": "H3B Temporal Stability & Coverage Quality Audit",
    "timestamp": datetime.now().isoformat(),
    "paired_events_total": int(len(paired)),
    "coverage_quality": {
        "mean_pct": round(float(paired["best_coverage_pct"].mean()), 1),
        "median_pct": round(float(paired["best_coverage_pct"].median()), 1),
        "full_coverage_100pct": int((paired["best_coverage_pct"] == 100).sum()),
    },
    "training_viability": {
        "MAG-E45": {
            "paired": int((paired["magnitude"] >= 4.5).sum()),
            "verdict": "MARGINAL" if (paired["magnitude"] >= 4.5).sum() < 50 else "VIABLE"
        },
        "MAG-E50": {
            "paired": int((paired["magnitude"] >= 5.0).sum()),
            "verdict": "INSUFFICIENT" if (paired["magnitude"] >= 5.0).sum() < 30 else "MARGINAL" if (paired["magnitude"] >= 5.0).sum() < 50 else "VIABLE"
        },
        "MAG-E55": {
            "paired": int((paired["magnitude"] >= 5.5).sum()),
            "verdict": "DEAD"
        }
    },
    "effective_training_years": [2018, 2019, "minimal_2020"],
    "temporal_gap_warning": "2021-2025 have ZERO paired events"
}

outpath = f"{OUTPUT_DIR}/h3b_temporal_stability_audit.json"
with open(outpath, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nSaved: {outpath}")

print("\n" + "=" * 60)
print("H3B COMPLETE")
print("=" * 60)
