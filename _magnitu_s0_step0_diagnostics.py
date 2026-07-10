#!/usr/bin/env python3
"""
MAGNITU-S0: STEP 0 -- Catalog Quality Audit
Mc, completeness, data sources, gaps, anomalies
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
import os, json
from pathlib import Path

BASE = "d:/multi/scalogramv3/intial"
OUT = "d:/multi/scalogramv3"

print("=" * 60)
print("MAGNITU-S0 STEP 0: CATALOG QUALITY AUDIT")
print("=" * 60)

# -- Load full catalog --
df = pd.read_csv(os.path.join(BASE, "earthquake_catalog_2018_2025_merged.csv"))
dates = pd.to_datetime(df["datetime"])
df["year"] = dates.dt.year
df["month"] = dates.dt.to_period("M")
n = len(df)

print(f"\n[0A] Total events: {n}")
print(f"[0A] Date range: {dates.min()} to {dates.max()}")

# -- 1. Gap analysis --
years_present = sorted(df["year"].unique())
print(f"\n[1] Years present: {years_present}")
expected = set(range(2018, 2026))
missing_years = expected - set(years_present)
if missing_years:
    print(f"    ** WARNING MISSING YEARS: {missing_years}")
else:
    print("    All years 2018-2025 present")

monthly = df.groupby("month").size()
print(f"\n[1a] Monthly event count range: {monthly.min()} - {monthly.max()}")
low_months = monthly[monthly < 50]
if len(low_months) > 0:
    print(f"    ** WARNING Months with <50 events:")
    for m, c in low_months.items():
        print(f"      {m}: {c}")

# -- 2. Data source consistency --
id_prefix = df["event_id"].astype(str).str[:3]
source_2018_2021 = id_prefix[df["year"] <= 2021]
source_2023_2025 = id_prefix[df["year"] >= 2023]
print(f"\n[2] Event ID prefix analysis:")
print(f"    2018-2021 prefixes: {source_2018_2021.value_counts().head(10).to_dict()}")
print(f"    2023-2025 prefixes: {source_2023_2025.value_counts().head(10).to_dict()}")

# -- 3. Mc per year --
def maxc_mc(mags, bin_width=0.1):
    bins = np.arange(0, max(mags) + bin_width, bin_width)
    counts, edges = np.histogram(mags, bins=bins)
    peak_idx = np.argmax(counts)
    mc = edges[peak_idx]
    return mc, edges, counts

print(f"\n[3] Magnitude of Completeness (Mc) by year:")
per_year = {}
for yr in sorted(df["year"].unique()):
    sub = df[df["year"] == yr]
    mags = sub["Magnitude"].values
    mc_maxc, _, _ = maxc_mc(mags, bin_width=0.1)
    print(f"    {yr}: N={len(sub):5d}  Mc_MAXC~{mc_maxc:.2f}  M_min={mags.min():.2f}  M_max={mags.max():.2f}")
    per_year[str(yr)] = {
        "count": int(len(sub)),
        "min_mag": float(mags.min()),
        "max_mag": float(mags.max()),
        "mean_mag": float(mags.mean()),
        "mc_maxc_est": float(mc_maxc),
        "n_below_4": int((mags < 4.0).sum()),
    }

# -- 4. 2023 October surge --
oct23 = df[(dates >= "2023-10-01") & (dates < "2023-11-01")]
print(f"\n[4] 2023-October surge analysis:")
print(f"    Events: {len(oct23)} ({len(oct23)/n*100:.1f}% of total)")
print(f"    Mag range: {oct23['Magnitude'].min():.2f} - {oct23['Magnitude'].max():.2f}")
print(f"    M<4.0: {(oct23['Magnitude'] < 4.0).sum()} | M>=5.0: {(oct23['Magnitude'] >= 5.0).sum()} | M>=6.0: {(oct23['Magnitude'] >= 6.0).sum()}")
oct23_ids = oct23["event_id"].astype(str).str[:3]
print(f"    ID prefixes: {oct23_ids.value_counts().head(5).to_dict()}")

# Check robust version
try:
    df2 = pd.read_csv(os.path.join(BASE, "earthquake_catalog_2018_2025_merged_robust.csv"))
    print(f"\n[4a] Robust version: {len(df2)} events, cols: {list(df2.columns)}")
    d2_dates = pd.to_datetime(df2["datetime"])
    print(f"    Date range: {d2_dates.min()} to {d2_dates.max()}")
    print(f"    Years: {sorted(d2_dates.dt.year.unique())}")
except Exception as e:
    print(f"\n[4a] Robust version error: {e}")

# -- 5. Search for 2022 data --
print("\n[5] Searching for 2022 data in workspace:")
for root, dirs, files in os.walk("d:/multi/scalogramv3"):
    for f in files:
        if "2022" in f.lower() and f.endswith(".csv"):
            fpath = os.path.join(root, f)
            print(f"    {fpath} ({os.path.getsize(fpath)} bytes)")

# -- 6. EQ Repository files --
print("\n[6] EQ Repository files (potential 2022 source):")
for fname in ["EQ Repository  september Requested Data.csv",
              "EQ Repository oktober Requested Data.csv",
              "EQ Repository november  Requested Data.csv",
              "EQ Repository desember Requested Data.csv"]:
    fpath = os.path.join(BASE, fname)
    if os.path.exists(fpath):
        rep = pd.read_csv(fpath)
        print(f"    {fname}: {len(rep)} rows, cols: {list(rep.columns)}")
        if "datetime" in rep.columns:
            rep_dates = pd.to_datetime(rep["datetime"], errors="coerce")
            rep_dates = rep_dates.dropna()
            if len(rep_dates) > 0:
                print(f"      Date range: {rep_dates.min()} to {rep_dates.max()}")

# -- 7. Summary --
print(f"\n[7] CATALOG QUALITY SCORE:")
score = 100
issues = []

if 2022 not in years_present:
    score -= 25
    issues.append("2022 missing entirely (-25)")

if len(per_year) < 7:
    score -= 15
    issues.append(f"Only {len(per_year)} years with data, expected 7 (2018-2025) (-15)")

if per_year.get("2023", {}).get("n_below_4", 0) > 0:
    pct_below = per_year["2023"]["n_below_4"] / max(per_year["2023"]["count"], 1) * 100
    if pct_below > 10:
        score -= 15
        issues.append(f"2023 has {pct_below:.0f}% events below M4.0 (-15)")

# Mag drift check
mag_means = [v["mean_mag"] for v in per_year.values()]
if max(mag_means) - min(mag_means) > 0.2:
    score -= 10
    issues.append(f"Mean mag drift {max(mag_means)-min(mag_means):.2f} across years (-10)")

# Source heterogeneity
if n_sources := id_prefix.nunique() > 2:
    score -= 10
    issues.append(f"Multiple data sources ({n_sources}) (-10)")

print(f"    Score: {score}/100")
for iss in issues:
    print(f"    - {iss}")

if score >= 80:
    print("    -> PASS: Catalog quality adequate for S0")
elif score >= 60:
    print("    -> CONDITIONAL: Fix issues before proceeding")
else:
    print("    -> FAIL: Cannot proceed with current catalog")

audit = {
    "total_events": n,
    "date_range": [str(dates.min()), str(dates.max())],
    "missing_years": list(missing_years) if missing_years else [],
    "per_year": per_year,
    "oct23_surge": {
        "events": int(len(oct23)),
        "pct_of_total": round(len(oct23)/n*100, 2),
        "mag_range": [float(oct23["Magnitude"].min()), float(oct23["Magnitude"].max())],
    },
    "quality_score": score,
    "issues": issues,
    "verdict": "PASS" if score >= 80 else "CONDITIONAL" if score >= 60 else "FAIL",
}

with open(os.path.join(OUT, "magnitu_s0_step0_audit.json"), "w") as f:
    json.dump(audit, f, indent=2, default=str)
print(f"\n    Audit saved to magnitu_s0_step0_audit.json")
print("=" * 60)
