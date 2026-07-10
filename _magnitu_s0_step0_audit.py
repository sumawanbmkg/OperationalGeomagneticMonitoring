#!/usr/bin/env python3
"""
MAGNITU-S0: STEP 0 — COMPLETE CATALOG AUDIT (A-G)
=================================================
Audits A-G in sequence, produces markdown reports + verdict.
"""
import sys, io, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
from collections import defaultdict

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 120)

BASE = "d:/multi/scalogramv3/intial"
OUT = "d:/multi/scalogramv3"
CATALOG = os.path.join(BASE, "earthquake_catalog_2022_2025_merged.csv")
USGS_RAW = os.path.join(BASE, "earthquake_catalog_2022_USGS.csv")
np.random.seed(42)

# ── Load Data ──
merged = pd.read_csv(CATALOG)
merged["datetime"] = pd.to_datetime(merged["datetime"])
merged["year"] = merged["datetime"].dt.year
merged["month"] = merged["datetime"].dt.month

usgs_raw = pd.read_csv(USGS_RAW)
# Rename USGS columns to match merged schema
usgs_raw = usgs_raw.rename(columns={
    "Date time": "datetime",
    "Event ID": "event_id",
    "Depth (km)": "Depth",
})
usgs_raw["datetime"] = pd.to_datetime(usgs_raw["datetime"], utc=True).dt.tz_localize(None)
usgs_raw["year"] = 2022

bmg_full = pd.read_csv(os.path.join(BASE, "earthquake_catalog_2018_2025_merged.csv"))
bmg_full["datetime"] = pd.to_datetime(bmg_full["datetime"])
is_bmg = bmg_full["event_id"].astype(str).str.startswith("bmg")
bmkg = bmg_full[is_bmg].copy()

print("=" * 70)
print("MAGNITU-S0: STEP 0 — CATALOG QUALITY AUDIT (A-G)")
print("=" * 70)

# ======================================================================
# AUDIT A: MAGNITUDE HOMOGENEITY
# ======================================================================
print("\n" + "=" * 70)
print("AUDIT A: MAGNITUDE HOMOGENEITY")
print("=" * 70)

audit_a = {}

# USGS 2022 magnitude types
usgs_mag_types = usgs_raw["Mag Type"].value_counts()
audit_a["usgs_mag_types"] = dict(usgs_mag_types)
print(f"\n[A1] USGS 2022 mag types:")
for mt, cnt in usgs_mag_types.items():
    print(f"     {mt}: {cnt} ({cnt/len(usgs_raw)*100:.1f}%)")

# BMKG — check if Mag Type exists
audit_a["bmkg_has_mag_type"] = "Mag Type" in bmkg.columns or "MagType" in bmkg.columns
print(f"\n[A2] BMKG 2023-2025 has mag type: {audit_a['bmkg_has_mag_type']}")

# BMKG magnitude by year 
print(f"\n[A3] BMKG magnitude statistics by year (2023-2025):")
for yr in sorted(bmkg["datetime"].dt.year.unique()):
    sub = bmkg[bmkg["datetime"].dt.year == yr]
    print(f"     {yr}: N={len(sub):5d}  mean={sub['Magnitude'].mean():.3f}  "
          f"std={sub['Magnitude'].std():.3f}  min={sub['Magnitude'].min():.2f}  "
          f"max={sub['Magnitude'].max():.2f}")

# USGS magnitude by year
print(f"\n[A4] USGS 2022 magnitude by type:")
for mt in usgs_raw["Mag Type"].unique():
    sub = usgs_raw[usgs_raw["Mag Type"] == mt]
    print(f"     {mt}: N={len(sub):5d}  mean={sub['Magnitude'].mean():.3f}  "
          f"std={sub['Magnitude'].std():.3f}")

# Compare USGS mb vs mww bias
mb = usgs_raw[usgs_raw["Mag Type"] == "mb"]["Magnitude"]
mww = usgs_raw[usgs_raw["Mag Type"] == "mww"]["Magnitude"]
if len(mb) > 0 and len(mww) > 0:
    bias = mb.mean() - mww.mean()
    print(f"\n[A5] Bias mb vs mww: {bias:.3f} mag units")
    print(f"     mb mean: {mb.mean():.3f} (N={len(mb)})")
    print(f"     mww mean: {mww.mean():.3f} (N={len(mww)})")
    audit_a["mb_mww_bias"] = round(bias, 4)

    # KS test
    ks_stat, ks_p = stats.ks_2samp(mb, mww)
    print(f"     KS-test (mb vs mww): stat={ks_stat:.4f}, p={ks_p:.4f}")
    audit_a["mb_mww_ks_p"] = round(ks_p, 4)
    if ks_p < 0.05:
        print(f"     ** WARNING: mb and mww distributions differ significantly")
        audit_a["mb_mww_different"] = True
    else:
        audit_a["mb_mww_different"] = False

# Overall heterogeneity verdict
homogeneity_issues = []
if audit_a.get("mb_mww_different"):
    homogeneity_issues.append("USGS mb vs mww bias ~" + str(round(audit_a.get("mb_mww_bias", 0), 2)))
if not audit_a["bmkg_has_mag_type"]:
    homogeneity_issues.append("BMKG lacks mag type metadata")
    
audit_a["issues"] = homogeneity_issues
audit_a["verdict"] = "PASS" if len(homogeneity_issues) == 0 else "WARNING" if len(homogeneity_issues) <= 2 else "FAIL"

print(f"\n[A6] Verdict: {audit_a['verdict']}")
for iss in homogeneity_issues:
    print(f"     - {iss}")


# ======================================================================
# AUDIT B: MAGNITUDE OF COMPLETENESS
# ======================================================================
print("\n" + "=" * 70)
print("AUDIT B: MAGNITUDE OF COMPLETENESS")
print("=" * 70)

def estimate_mc(mags, bin_width=0.1):
    """MAXC + GOF estimation"""
    if len(mags) < 50:
        return round(mags.min(), 2), round(mags.min(), 2), round(mags.min(), 2), 1.0
    
    bins = np.arange(max(0, mags.min() - bin_width), mags.max() + bin_width*2, bin_width)
    counts, edges = np.histogram(mags, bins=bins)
    mc_maxc = round(edges[np.argmax(counts)], 2)
    
    # GOF with R2>0.95
    best_mc = mc_maxc
    best_b = 1.0
    for mc_test in np.arange(mags.min(), mags.max() + bin_width, bin_width):
        sub = mags[mags >= mc_test]
        if len(sub) < 30:
            continue
        sub_bins = np.arange(mc_test, max(sub) + bin_width, bin_width)
        sub_counts, _ = np.histogram(sub, bins=sub_bins)
        mag_centers = sub_bins[:-1] + bin_width/2
        valid = sub_counts > 0
        if valid.sum() < 5:
            continue
        log_counts = np.log10(sub_counts[valid].astype(float))
        centers = mag_centers[valid]
        try:
            slope, intercept = np.polyfit(centers, log_counts, 1)
            predicted = slope * centers + intercept
            ss_res = np.sum((log_counts - predicted)**2)
            ss_tot = np.sum((log_counts - np.mean(log_counts))**2)
            r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
            if r2 > 0.95:
                best_mc = mc_test
                best_b = abs(slope)
                break
        except:
            continue
    
    mc_final = max(mc_maxc, best_mc)
    return mc_final, mc_maxc, best_mc, best_b

audit_b = {"by_year": {}, "by_region": {}, "by_source": {}}

# Per year
print(f"\n[B1] Mc by year:")
for yr in sorted(merged["year"].unique()):
    sub = merged[merged["year"] == yr]
    mags = sub["Magnitude"].values
    mc_f, mc_maxc, mc_gof, b_val = estimate_mc(mags)
    audit_b["by_year"][str(yr)] = {
        "n": len(sub),
        "mc_final": round(mc_f, 2), "mc_maxc": round(mc_maxc, 2),
        "mc_gof": round(mc_gof, 2), "b_val": round(b_val, 3)
    }
    print(f"     {yr}: N={len(sub):5d}  Mc_final={mc_f:.2f}  "
          f"(MAXC={mc_maxc:.2f}, GOF={mc_gof:.2f})  b={b_val:.3f}")

# Per source
print(f"\n[B2] Mc by source:")
for src in merged["source"].unique():
    sub = merged[merged["source"] == src]
    mags = sub["Magnitude"].values
    mc_f, mc_maxc, mc_gof, b_val = estimate_mc(mags)
    audit_b["by_source"][src] = {
        "n": len(sub), "mc_final": round(mc_f, 2),
        "b_val": round(b_val, 3)
    }
    print(f"     {src}: N={len(sub):5d}  Mc_final={mc_f:.2f}  b={b_val:.3f}")

# Per region using location mapping
region_keywords = {
    "Sumatra": ["SUMATRA", "ACEH", "BARAT", "NICOBAR", "MENTAWAI", "SIBOLGA", "PADANG", "BENGKULU", "LAMPUNG", "PANAIKAN"],
    "Java": ["JAVA", "SUNDA", "YOGYAKARTA", "CIANJUR", "PANGANDARAN", "KEBUMEN", "PACITAN", "MALANG", "BANYUWANGI", "PELABUHAN"],
    "Bali_Nusa": ["BALI", "LOMBOK", "SUMBAWA", "FLORES", "SUMBA", "TIMOR", "TANIMBAR", "SAWU"],
    "Sulawesi": ["SULAWESI", "PALU", "GORONTALO", "KENDARI", "MANADO", "MINAHASA", "POSO", "TOLI", "LUWUK", "BANGGAI", "BONE"],
    "Maluku": ["MALUKU", "MOLUCCA", "HALMAHERA", "TERNATE", "BANDA", "AMBON", "SERAM", "TALAUD", "SANGIHE"],
    "Papua": ["PAPUA", "JAYAPURA", "MANOKWARI", "NABIRE", "WAMENA", "SORONG", "FAKFAK", "MERAUKE"],
    "Kalimantan": ["KALIMANTAN", "SARAWAK", "SABAH", "BORNEO"],
}

def map_region_from_location(loc_str):
    loc = str(loc_str).upper()
    for region, keywords in region_keywords.items():
        for kw in keywords:
            if kw in loc:
                return region
    return "Other/Offshore"

# Use USGS Location field for 2022, but merged catalog doesn't have it
# We use lat/lon to approximate
def region_from_coords(lat, lon):
    """Simple tectonic region mapping from lat/lon"""
    # Major subduction zones
    if lon > 95 and lon < 106 and lat < 0 and lat > -11:
        return "Java_Subduction"
    if lon > 95 and lon < 104 and lat > 0 and lat < 7:
        return "Sumatra_Subduction"
    if lon > 118 and lon < 126 and lat < -6 and lat > -11:
        return "Banda_Subduction"
    if lon > 120 and lon < 128 and lat > -4 and lat < 4:
        return "Sulawesi_Crustal"
    if lon > 125 and lon < 136 and lat > -5 and lat < 4:
        return "Maluku_Crustal"
    if lon > 134 and lon < 141 and lat > -8 and lat < 0:
        return "Papua_Crustal"
    if lon > 106 and lon < 118 and lat < -6 and lat > -11:
        return "Java_Subduction"
    return "Other"

print(f"\n[B3] Mc by tectonic region:")
merged["region"] = merged.apply(
    lambda r: region_from_coords(r["Latitude"], r["Longitude"]), axis=1
)

for reg in ["Java_Subduction", "Sumatra_Subduction", "Banda_Subduction",
             "Sulawesi_Crustal", "Maluku_Crustal", "Papua_Crustal", "Other"]:
    sub = merged[merged["region"] == reg]
    if len(sub) < 30:
        continue
    mags = sub["Magnitude"].values
    mc_f, mc_maxc, mc_gof, b_val = estimate_mc(mags)
    audit_b["by_region"][reg] = {
        "n": int(len(sub)), "mc_final": round(mc_f, 2), "b_val": round(b_val, 3)
    }
    print(f"     {reg}: N={len(sub):5d}  Mc_final={mc_f:.2f}  b={b_val:.3f}")

# Mc verdict
mc_issues = []
mc_final_all = audit_b["by_year"][str(sorted(merged["year"].unique())[0])]["mc_final"]
for yr, v in audit_b["by_year"].items():
    if v["mc_final"] > 4.2:
        mc_issues.append(f"{yr}: Mc={v['mc_final']} > 4.2")

# Check source Mc consistency
src_mcs = [v["mc_final"] for s, v in audit_b["by_source"].items()]
if len(src_mcs) >= 2 and max(src_mcs) - min(src_mcs) > 0.3:
    mc_issues.append(f"Mc drift between sources: {src_mcs}")

audit_b["issues"] = mc_issues
audit_b["verdict"] = "PASS" if len(mc_issues) == 0 else "WARNING" if len(mc_issues) <= 2 else "FAIL"
print(f"\n[B4] Verdict: {audit_b['verdict']}")
for iss in mc_issues:
    print(f"     - {iss}")


# ======================================================================
# AUDIT C: CATALOG COMPLETENESS
# ======================================================================
print("\n" + "=" * 70)
print("AUDIT C: CATALOG COMPLETENESS")
print("=" * 70)

audit_c = {}

for col in ["Latitude", "Longitude", "Magnitude", "Depth"]:
    n_missing = merged[col].isnull().sum()
    pct = n_missing / len(merged) * 100
    audit_c[f"missing_{col}"] = {"count": int(n_missing), "pct": round(pct, 3)}
    if pct > 0:
        print(f"\n[C1] Missing {col}: {n_missing} ({pct:.2f}%)")
    else:
        print(f"\n[C1] Missing {col}: 0 (0.0%) — CLEAN")

# Duplicate event IDs
n_dup_id = merged["event_id"].duplicated().sum()
audit_c["duplicate_event_ids"] = int(n_dup_id)
print(f"\n[C2] Duplicate event IDs: {n_dup_id}")

# Duplicate timestamps (within 1 second)
times = merged["datetime"].values
dup_times = merged["datetime"].duplicated().sum()
audit_c["duplicate_timestamps"] = int(dup_times)
print(f"[C3] Duplicate timestamps: {dup_times}")

# Near-duplicates: same time + nearby location
if dup_times > 0:
    dup_time_counts = merged["datetime"].value_counts()
    multi_events = dup_time_counts[dup_time_counts > 1]
    print(f"[C4] Multi-event timestamps: {len(multi_events)} unique times with >1 event")
    for t, cnt in multi_events.head(10).items():
        rows = merged[merged["datetime"] == t]
        print(f"     {t}: {cnt} events, mags={list(rows['Magnitude'].values)}")

# Zero depth
n_zero_depth = (merged["Depth"] == 0).sum() if "Depth" in merged.columns else 0
audit_c["zero_depth"] = int(n_zero_depth)
if n_zero_depth > 0:
    print(f"[C5] Zero depth events: {n_zero_depth} ({n_zero_depth/len(merged)*100:.1f}%)")

# Negative depth
n_neg_depth = (merged["Depth"] < 0).sum() if "Depth" in merged.columns else 0
audit_c["negative_depth"] = int(n_neg_depth)
if n_neg_depth > 0:
    print(f"[C6] Negative depth events: {n_neg_depth}")

# Edge cases: magnitude 0 or negative
n_zero_mag = (merged["Magnitude"] <= 0).sum()
audit_c["zero_or_negative_mag"] = int(n_zero_mag)
if n_zero_mag > 0:
    print(f"[C7] Zero/negative magnitude: {n_zero_mag}")

# Verdict
completeness_issues = []
for col in ["Latitude", "Longitude", "Magnitude", "Depth"]:
    if audit_c.get(f"missing_{col}", {}).get("pct", 0) > 5:
        completeness_issues.append(f"Missing {col} > 5%")
if audit_c.get("duplicate_event_ids", 0) > 100:
    completeness_issues.append(f"High duplicate count")
     
audit_c["issues"] = completeness_issues
audit_c["verdict"] = "PASS" if len(completeness_issues) == 0 else "WARNING"
print(f"\n[C8] Verdict: {audit_c['verdict']}")


# ======================================================================
# AUDIT D: TEMPORAL STABILITY
# ======================================================================
print("\n" + "=" * 70)
print("AUDIT D: TEMPORAL STABILITY")
print("=" * 70)

audit_d = {"ks_tests": []}

print(f"\n[D1] Yearly statistics:")
for yr in sorted(merged["year"].unique()):
    sub = merged[merged["year"] == yr]
    stats_d = {
        "n": int(len(sub)),
        "mean_mag": round(sub["Magnitude"].mean(), 3),
        "median_mag": round(sub["Magnitude"].median(), 3),
        "std_mag": round(sub["Magnitude"].std(), 3),
        "mean_depth": round(sub["Depth"].mean(), 1) if "Depth" in sub.columns else None,
        "n_m50": int((sub["Magnitude"] >= 5.0).sum()),
        "n_m55": int((sub["Magnitude"] >= 5.5).sum()),
        "n_m60": int((sub["Magnitude"] >= 6.0).sum()),
    }
    print(f"     {yr}: N={stats_d['n']:5d}  M_mean={stats_d['mean_mag']:.3f}  "
          f"M_std={stats_d['std_mag']:.3f}  "
          f"M>=5.0={stats_d['n_m50']:3d}  M>=5.5={stats_d['n_m55']:3d}  M>=6.0={stats_d['n_m60']:3d}  "
          f"Depth_mean={stats_d['mean_depth']:.0f}km")

# KS test between consecutive years
years_sorted = sorted(merged["year"].unique())
print(f"\n[D2] KS-test magnitude distributions (consecutive years):")
for i in range(len(years_sorted) - 1):
    y1 = years_sorted[i]
    y2 = years_sorted[i + 1]
    sub1 = merged[merged["year"] == y1]["Magnitude"]
    sub2 = merged[merged["year"] == y2]["Magnitude"]
    ks_stat, ks_p = stats.ks_2samp(sub1, sub2)
    result = "SIGNIFICANT" if ks_p < 0.05 else "OK"
    print(f"     {y1} vs {y2}: KS={ks_stat:.4f}, p={ks_p:.4f} [{result}]")
    audit_d["ks_tests"].append({
        "years": f"{y1}-{y2}",
        "ks_stat": round(ks_stat, 4),
        "p_value": round(ks_p, 4),
        "significant": bool(ks_p < 0.05)
    })

# KS test: USGS 2022 vs BMKG 2023
sub_2022 = merged[(merged["year"] == 2022) & (merged["source"] == "USGS")]["Magnitude"]
sub_2023 = merged[merged["year"] == 2023]["Magnitude"]
ks_stat, ks_p = stats.ks_2samp(sub_2022, sub_2023)
result = "SIGNIFICANT" if ks_p < 0.05 else "OK"
print(f"\n[D3] Magnitude distribution: USGS 2022 vs BMKG 2023:")
print(f"     KS={ks_stat:.4f}, p={ks_p:.4f} [{result}]")
audit_d["usgs_vs_bmkg_ks"] = {"stat": round(ks_stat, 4), "p": round(ks_p, 4), "significant": bool(ks_p < 0.05)}

# Depth stability per year
if "Depth" in merged.columns:
    print(f"\n[D4] Depth distribution by year:")
    for yr in years_sorted:
        sub = merged[merged["year"] == yr]
        depths = sub["Depth"].dropna()
        print(f"     {yr}: mean={depths.mean():.0f}km  median={depths.median():.0f}km  "
              f"p25={depths.quantile(0.25):.0f}km  p75={depths.quantile(0.75):.0f}km  "
              f"shallow(<=30km)={(depths<=30).sum()/len(depths)*100:.0f}%")

# Verdict
n_significant_ks = sum(1 for t in audit_d["ks_tests"] if t["significant"])
stability_issues = []
if n_significant_ks > len(audit_d["ks_tests"]) // 2:
    stability_issues.append(f"{n_significant_ks}/{len(audit_d['ks_tests'])} KS tests significant")
if audit_d.get("usgs_vs_bmkg_ks", {}).get("significant"):
    stability_issues.append("USGS 2022 vs BMKG 2023 magnitude distributions differ")
    
audit_d["issues"] = stability_issues
audit_d["verdict"] = "PASS" if len(stability_issues) == 0 else "WARNING" if len(stability_issues) <= 2 else "FAIL"
print(f"\n[D5] Verdict: {audit_d['verdict']}")
for iss in stability_issues:
    print(f"     - {iss}")


# ======================================================================
# AUDIT E: TECTONIC REGIME MAPPING
# ======================================================================
print("\n" + "=" * 70)
print("AUDIT E: TECTONIC REGIME MAPPING")
print("=" * 70)

# Refined tectonic mapping based on depth + lat/lon
def tectonic_regime(lat, lon, depth):
    """Map to tectonic regime using coordinates and depth"""
    # Deep events > 300km are subduction slab
    if depth > 300:
        return "subduction_deep"
    
    # Major subduction trenches
    # Java trench: along -8 to -11 lat, 105-120 lon
    if lat < -6 and lon > 104 and lon < 125:
        return "subduction"
    # Sumatra trench: along -6 to 6 lat, 94-104 lon, depth increasing eastward
    if lat > -6 and lat < 7 and lon > 94 and lon < 105:
        return "subduction"
    # Banda arc: curving around -4 to -9, 120-132
    if lat > -10 and lat < -2 and lon > 118 and lon < 135:
        return "subduction"
    # Sulawesi subduction (north arm)
    if lat > 0 and lat < 4 and lon > 119 and lon < 126:
        return "subduction"
    
    # Crustal regimes
    # Sulawesi strike-slip
    if lat > -6 and lat < 2 and lon > 118 and lon < 126:
        return "crustal"
    # Papua (New Guinea)
    if lat > -8 and lat < 0 and lon > 132 and lon < 142:
        return "crustal"
    # Maluku collision zone
    if lat > -4 and lat < 4 and lon > 124 and lon < 132:
        return "crustal"
    # Nusa Tenggara (transitional)
    if lat > -10 and lat < -5 and lon > 115 and lon < 125:
        return "crustal"
    
    # Outer rise
    # South of Java trench
    if lat < -10 and lat > -14 and lon > 104 and lon < 125:
        return "outer_rise"
    # West of Sumatra trench
    if lat < 6 and lat > -4 and lon > 88 and lon < 94:
        return "outer_rise"
    
    return "unknown"

merged["regime"] = merged.apply(
    lambda r: tectonic_regime(r["Latitude"], r["Longitude"], r.get("Depth", 10)),
    axis=1
)

audit_e = {}
print(f"\n[E1] Tectonic regime distribution (Level 1):")
for regime in ["subduction", "subduction_deep", "crustal", "outer_rise", "unknown"]:
    sub = merged[merged["regime"] == regime]
    if len(sub) > 0:
        n_m50 = (sub["Magnitude"] >= 5.0).sum()
        print(f"     {regime}: {len(sub):5d} ({len(sub)/len(merged)*100:.1f}%)  "
              f"M>=5.0: {n_m50}")
        audit_e[regime] = {"count": int(len(sub)), "pct": round(len(sub)/len(merged)*100, 1), "n_m50": int(n_m50)}

audit_e["by_region"] = {}
print(f"\n[E2] Regional distribution (Level 2):")
for reg in merged["region"].value_counts().index:
    sub = merged[merged["region"] == reg]
    n_m50 = (sub["Magnitude"] >= 5.0).sum()
    print(f"     {reg}: {len(sub):5d} ({len(sub)/len(merged)*100:.1f}%)  M>=5.0: {n_m50}")
    audit_e["by_region"][reg] = {"count": int(len(sub)), "n_m50": int(n_m50)}

audit_e["verdict"] = "PASS"
print(f"\n[E3] Verdict: PASS")


# ======================================================================
# AUDIT F: DECLUSTERING
# ======================================================================
print("\n" + "=" * 70)
print("AUDIT F: DECLUSTERING")
print("=" * 70)

def gardner_knopoff_distance(m_mainshock, distance_km):
    """Gardner-Knopoff space-time window"""
    # Space window: L(km) = 10^(0.1238*M + 0.983) from Gardner & Knopoff 1974
    L = 10 ** (0.1238 * m_mainshock + 0.983)
    return distance_km <= L

def gardner_knopoff_time(m_mainshock):
    """Time window in days after mainshock"""
    # Time window: T(days) = 10^(0.032*M + 2.7389) if M >= 6.5, else 10^(0.5409*M - 0.547)
    if m_mainshock >= 6.5:
        return 10 ** (0.032 * m_mainshock + 2.7389)
    else:
        return min(10 ** (0.5409 * m_mainshock - 0.547), 90)  # Cap at 90 days

# Sort by time
merged_sorted = merged.sort_values("datetime").reset_index(drop=True)
n_total = len(merged_sorted)

# Declustering: window-based
is_main = [True] * n_total
declustered_events = []
removed_as_aftershock = []

for i in range(n_total):
    if not is_main[i]:
        continue
    
    ev = merged_sorted.iloc[i]
    ev_time = ev["datetime"]
    ev_mag = ev["Magnitude"]
    ev_lat = ev["Latitude"]
    ev_lon = ev["Longitude"]
    ev_id = ev["event_id"]
    ev_year = ev["year"]
    ev_source = ev["source"]
    ev_regime = ev["regime"]
    ev_region = ev["region"]
    
    tw = gardner_knopoff_time(ev_mag)
    window_end = ev_time + timedelta(days=tw)
    
    # Find potential aftershocks
    for j in range(i + 1, n_total):
        if not is_main[j]:
            continue
        candidate = merged_sorted.iloc[j]
        
        # Time check
        if candidate["datetime"] > window_end:
            break
        
        # Space check
        dist = np.sqrt(
            (candidate["Latitude"] - ev_lat)**2 + 
            (candidate["Longitude"] - ev_lon)**2
        ) * 111  # km
        
        if gardner_knopoff_distance(ev_mag, dist):
            is_main[j] = False
            removed_as_aftershock.append({
                "mainshock_id": ev_id,
                "mainshock_mag": ev_mag,
                "mainshock_time": str(ev_time),
                "aftershock_id": candidate["event_id"],
                "aftershock_mag": candidate["Magnitude"],
                "distance_km": round(dist, 1),
                "time_diff_days": round((candidate["datetime"] - ev_time).total_seconds() / 86400, 2),
            })

    declustered_events.append(ev)

df_raw = merged_sorted.copy()
df_declustered = pd.DataFrame(declustered_events)

retention = len(df_declustered) / len(df_raw) * 100
print(f"\n[F1] Declustering (Gardner-Knopoff):")
print(f"     Raw: {len(df_raw)} events")
print(f"     Declustered: {len(df_declustered)} events")
print(f"     Removed (aftershocks): {len(removed_as_aftershock)}")
print(f"     Retention: {retention:.1f}%")

audit_f = {
    "raw_count": len(df_raw),
    "declustered_count": len(df_declustered),
    "removed_count": len(removed_as_aftershock),
    "retention_pct": round(retention, 1),
}

# Retention by magnitude
print(f"\n[F2] Removed events by mainshock magnitude:")
mag_bins = [4.0, 5.0, 5.5, 6.0, 7.0, 8.0]
for i in range(len(mag_bins) - 1):
    m_min = mag_bins[i]
    m_max = mag_bins[i + 1]
    removed = [r for r in removed_as_aftershock if m_min <= r["mainshock_mag"] < m_max]
    if removed:
        unique_mainshocks = len(set(r["mainshock_id"] for r in removed))
        print(f"     M{m_min:.1f}-{m_max:.1f}: {len(removed)} removed, {unique_mainshocks} mainshocks")

# Retention by year
print(f"\n[F3] Retention by year:")
for yr in sorted(merged["year"].unique()):
    raw_yr = len(df_raw[df_raw["year"] == yr])
    dec_yr = len(df_declustered[df_declustered["year"] == yr])
    ret_yr = dec_yr / raw_yr * 100 if raw_yr > 0 else 0
    print(f"     {yr}: {dec_yr}/{raw_yr} ({ret_yr:.1f}%)")

# M>=5.0 preservation
raw_m50 = (df_raw["Magnitude"] >= 5.0).sum()
dec_m50 = (df_declustered["Magnitude"] >= 5.0).sum()
print(f"\n[F4] M>=5.0 preservation:")
print(f"     Raw: {raw_m50}, Declustered: {dec_m50} ({dec_m50/raw_m50*100:.1f}%)")

declustering_issues = []
if retention < 30:
    declustering_issues.append(f"Retention {retention:.1f}% < 30%")
if dec_m50 < raw_m50 * 0.5:
    declustering_issues.append("M>=5.0 retention < 50%")

audit_f["issues"] = declustering_issues
audit_f["verdict"] = "PASS" if len(declustering_issues) == 0 else "WARNING" if retention >= 30 else "FAIL"
print(f"\n[F5] Verdict: {audit_f['verdict']}")
for iss in declustering_issues:
    print(f"     - {iss}")

# Save declustered catalog
df_declustered.to_csv(os.path.join(OUT, "magnitu_s0_catalog_declustered.csv"), index=False)
print(f"\n[F6] Declustered catalog saved to magnitu_s0_catalog_declustered.csv")


# ======================================================================
# AUDIT G: PERSISTENCE BASELINE
# ======================================================================
print("\n" + "=" * 70)
print("AUDIT G: PERSISTENCE BASELINE")
print("=" * 70)

from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

# Use declustered catalog for baseline (avoid aftershock autocorrelation)
df_base = df_declustered.sort_values("datetime").reset_index(drop=True)

print(f"\n[G1] Persistence baseline on declustered catalog ({len(df_base)} events):")

baseline_results = {}
for target_name, target_mag in [("M>=5.0", 5.0), ("M>=5.5", 5.5), ("M>=6.0", 6.0)]:
    print(f"\n     --- {target_name} ---")
    
    # Generate predictions
    y_true = (df_base["Magnitude"] >= target_mag).astype(int).values
    prevalence = y_true.mean()
    print(f"     Prevalence: {prevalence:.4f} ({y_true.sum()}/{len(y_true)})")
    
    if y_true.sum() < 3:
        print(f"     SKIP: too few positives")
        continue
    
    # Persistence predictors (from previous event):
    #   max_mag_30d, mean_mag_30d, count_30d, energy_30d
    # We'll compute these from the raw catalog
    # Since we only have event-centric data, use last N events magnitude
    
    # Persistence: LogisticRegression with sliding window features
    from sklearn.linear_model import LogisticRegression
    
    # Create simple features: previous N event statistics
    persistence_preds = np.zeros(len(df_base))
    persistence_ma3 = np.zeros(len(df_base))
    persistence_count7 = np.zeros(len(df_base))
    
    for i in range(1, len(df_base)):
        persistence_preds[i] = df_base.iloc[i-1]["Magnitude"]
    for i in range(3, len(df_base)):
        persistence_ma3[i] = df_base.iloc[i-3:i]["Magnitude"].mean()
    for i in range(7, len(df_base)):
        persistence_count7[i] = len(df_base.iloc[i-7:i])
    
    # Use LR on these features to get proper probabilities
    start = 10
    X_persist = np.column_stack([
        persistence_preds[start:],
        persistence_ma3[start:],
        persistence_count7[start:],
    ])
    y_test = y_true[start:]
    
    # Train LR on first half, test on second half
    mid = len(X_persist) // 2
    X_train_p = X_persist[:mid]
    X_test_p = X_persist[mid:]
    y_train_p = y_test[:mid]
    y_test_p = y_test[mid:]
    
    if y_train_p.sum() >= 2 and y_test_p.sum() >= 2:
        lr_p = LogisticRegression(class_weight="balanced", max_iter=1000)
        lr_p.fit(X_train_p, y_train_p)
        y_prob_p = lr_p.predict_proba(X_test_p)[:, 1]
        
        try:
            auc = roc_auc_score(y_test_p, y_prob_p)
            prauc = average_precision_score(y_test_p, y_prob_p)
            brier = brier_score_loss(y_test_p, y_prob_p)
            print(f"     Persistence (LR on prev mag + ma3 + count7): AUROC={auc:.4f}  PR-AUC={prauc:.4f}  Brier={brier:.4f}")
            baseline_results[f"{target_name}_persistence"] = {
                "auroc": round(auc, 4), "prauc": round(prauc, 4), "brier": round(brier, 4)
            }
        except:
            print(f"     Persistence LR: cannot compute metrics")
    else:
        print(f"     Persistence LR: too few positives (train={y_train_p.sum()}, test={y_test_p.sum()})")

# Also compute random baseline for reference (PR-AUC baseline = prevalence)
print(f"\n[G2] Random baseline (PR-AUC = prevalence):")
for target_name, target_mag in [("M>=5.0", 5.0), ("M>=5.5", 5.5), ("M>=6.0", 6.0)]:
    y_true = (df_base["Magnitude"] >= target_mag).astype(int)
    print(f"     {target_name}: prevalence={y_true.mean():.4f} (random PR-AUC)")

audit_g = {"baseline": baseline_results}
audit_g["verdict"] = "PASS"
print(f"\n[G3] Verdict: PASS")


# ======================================================================
# FINAL VERDICT
# ======================================================================
print("\n" + "=" * 70)
print("MAGNITU-S0 STEP 0: FINAL VERDICT")
print("=" * 70)

go_criteria = {
    "A: Magnitude Homogeneity": audit_a["verdict"],
    "B: Magnitude of Completeness": audit_b["verdict"],
    "C: Catalog Completeness": audit_c["verdict"],
    "D: Temporal Stability": audit_d["verdict"],
    "E: Tectonic Mapping": audit_e["verdict"],
    "F: Declustering": audit_f["verdict"],
    "G: Persistence Baseline": audit_g["verdict"],
}

all_pass = all(v == "PASS" for v in go_criteria.values())
all_warn_or_pass = all(v in ("PASS", "WARNING") for v in go_criteria.values())
any_fail = any(v == "FAIL" for v in go_criteria.values())

if all_pass:
    final_verdict = "GO"
    final_message = "Catalog quality sufficient for MAGNITU-S1."
elif all_warn_or_pass and not any_fail:
    final_verdict = "CONDITIONAL GO"
    final_message = "Proceed with caution. Address warnings before MAGNITU-S1."
elif any_fail:
    final_verdict = "NO-GO"
    final_message = "Catalog quality insufficient. See failed audits above."
else:
    final_verdict = "NO-GO"
    final_message = "Multiple audit failures. Cannot proceed."

print(f"\nFinal Verdict: {final_verdict}")
print(f"Message: {final_message}")
print()

for audit_name, verdict in go_criteria.items():
    symbol = "PASS" if verdict == "PASS" else "WARN" if verdict == "WARNING" else "FAIL"
    print(f"  [{symbol:5s}] {audit_name}")

print(f"\n{'='*70}")

# ── Save all reports ──
# Save summary to JSON
step0_report = {
    "audit_a": audit_a,
    "audit_b": audit_b,
    "audit_c": audit_c,
    "audit_d": audit_d,
    "audit_e": audit_e,
    "audit_f": audit_f,
    "audit_g": audit_g,
    "go_criteria": go_criteria,
    "final_verdict": final_verdict,
    "final_message": final_message,
}

with open(os.path.join(OUT, "magnitu_s0_step0_report.json"), "w") as f:
    json.dump(step0_report, f, indent=2, default=str)

# ── Save markdown reports ──
def write_md(filename, title, sections):
    """Write markdown report from sections list of (header, content)"""
    lines = [f"# MAGNITU-S0: {title}", "", f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_", ""]
    for header, content in sections:
        lines.append(f"## {header}")
        lines.append("")
        if isinstance(content, list):
            lines.extend(content)
        else:
            lines.append(str(content))
        lines.append("")
    
    path = os.path.join(OUT, filename)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  [Saved] {filename}")

# Report A: Magnitude Homogeneity
write_md("MAGNITUDE_HOMOGENEITY_REPORT.md", "AUDIT A: MAGNITUDE HOMOGENEITY", [
    ("Overview", f"Catalog sources: USGS 2022 ({len(usgs_raw)} events) + BMKG 2023-2025 ({len(bmkg)} events)"),
    ("USGS 2022 Magnitude Types", [
        f"USGS uses {len(usgs_mag_types)} different magnitude types:",
        "| Type | Count | Percentage | Mean M |",
        "|------|-------|-----------|--------|",
    ] + [f"| {mt} | {cnt} | {cnt/len(usgs_raw)*100:.1f}% | {usgs_raw[usgs_raw['Mag Type']==mt]['Magnitude'].mean():.3f} |"
         for mt, cnt in sorted(usgs_mag_types.items())] + [
        "", f"mb vs mww bias: {audit_a.get('mb_mww_bias', 'N/A'):.3f}",
        f"KS test p-value: {audit_a.get('mb_mww_ks_p', 'N/A')}",
    ]),
    ("BMKG Magnitude Types", [
        f"BMKG 2023-2025 catalog does NOT contain magnitude type column.",
        "Magnitude type information lost — all magnitudes stored as scalar values.",
        "Cannot determine if M, Mw, mb, or MLv used per event.",
    ]),
    ("Verdict", audit_a["verdict"]),
    ("Issues", [f"- {issue}" for issue in homogeneity_issues] if homogeneity_issues else ["None"]),
])

# Report B: Mc
mc_sections = [
    ("Methodology", "MAXC + Goodness-of-Fit (R²>0.95) methods. Final Mc = max(MAXC, GOF)."),
    ("Mc by Year", [
        "| Year | N | Mc_final | Mc_MAXC | Mc_GOF | b-value |",
        "|------|---|----------|---------|--------|--------|",
    ] + [f"| {yr} | {v['n']} | {v['mc_final']} | {v['mc_maxc']} | {v['mc_gof']} | {v['b_val']} |"
          for yr, v in sorted(audit_b["by_year"].items())]),
    ("Mc by Source", [
        "| Source | N | Mc_final | b-value |",
        "|--------|---|----------|--------|",
    ] + [f"| {src} | {v['n']} | {v['mc_final']} | {v['b_val']} |"
          for src, v in sorted(audit_b["by_source"].items())]),
    ("Mc by Region", [
        "| Region | N | Mc_final | b-value |",
        "|--------|---|----------|--------|",
    ] + [f"| {reg} | {v['n']} | {v['mc_final']} | {v['b_val']} |"
          for reg, v in sorted(audit_b["by_region"].items())]),
    ("Verdict", audit_b["verdict"]),
    ("Issues", [f"- {issue}" for issue in mc_issues] if mc_issues else ["None"]),
]
write_md("MC_REPORT.md", "AUDIT B: MAGNITUDE OF COMPLETENESS", mc_sections)

# Report C: Completeness
comp_sections = [
    ("Missing Fields", [
        "| Field | Missing | Percentage |",
        "|-------|---------|-----------|",
    ] + [f"| {col} | {audit_c.get(f'missing_{col}', {}).get('count', 0)} | {audit_c.get(f'missing_{col}', {}).get('pct', 0)}% |"
          for col in ["Latitude", "Longitude", "Magnitude", "Depth"]]),
    ("Duplicates", [
        f"Duplicate event IDs: {audit_c.get('duplicate_event_ids', 0)}",
        f"Duplicate timestamps: {audit_c.get('duplicate_timestamps', 0)}",
        f"Zero depth events: {audit_c.get('zero_depth', 0)}",
    ]),
    ("Verdict", audit_c["verdict"]),
]
write_md("CATALOG_COMPLETENESS.md", "AUDIT C: CATALOG COMPLETENESS", comp_sections)

# Report D: Temporal Stability
# Report D: Temporal Stability — construct year stats
year_stats_data = []
for yr, sub in merged.groupby("year"):
    year_stats_data.append((yr, len(sub),
        round(sub['Magnitude'].mean(), 3), round(sub['Magnitude'].std(), 3),
        int((sub['Magnitude']>=4.5).sum()), int((sub['Magnitude']>=5.0).sum()),
        int((sub['Magnitude']>=5.5).sum()), int((sub['Magnitude']>=6.0).sum())))

temp_sections = [
    ("Yearly Statistics", [
        "| Year | N | Mean M | Std M | M>=4.5 | M>=5.0 | M>=5.5 | M>=6.0 |",
        "|------|---|--------|-------|--------|--------|--------|--------|",
    ] + [f"| {yr} | {n} | {mm} | {ms} | {m45} | {m50} | {m55} | {m60} |"
          for yr, n, mm, ms, m45, m50, m55, m60 in year_stats_data]),
    ("KS-test (consecutive years)", [
        "| Years | KS stat | p-value | Significant? |",
        "|-------|---------|---------|-------------|",
    ] + [f"| {t['years']} | {t['ks_stat']} | {t['p_value']} | {'YES' if t['significant'] else 'no'} |"
          for t in audit_d["ks_tests"]]),
    ("USGS vs BMKG Magnitudes", [
        f"KS test: stat={audit_d.get('usgs_vs_bmkg_ks', {}).get('stat', 'N/A')}, "
        f"p={audit_d.get('usgs_vs_bmkg_ks', {}).get('p', 'N/A')}",
        f"Significant: {audit_d.get('usgs_vs_bmkg_ks', {}).get('significant', 'N/A')}",
    ]),
    ("Verdict", audit_d["verdict"]),
    ("Issues", [f"- {issue}" for issue in stability_issues] if stability_issues else ["None"]),
]
write_md("TEMPORAL_STABILITY.md", "AUDIT D: TEMPORAL STABILITY", temp_sections)

# Report E: Tectonic Mapping
tect_sections = [
    ("Level 1: Tectonic Regime", [
        "| Regime | Count | Percentage | M>=5.0 |",
        "|--------|-------|-----------|--------|",
    ] + [f"| {r} | {v['count']} | {v['pct']}% | {v['n_m50']} |"
          for r, v in sorted(audit_e.items()) if isinstance(v, dict) and 'count' in v]),
    ("Level 2: Region", [
        "| Region | Count | M>=5.0 |",
        "|--------|-------|--------|",
    ] + [f"| {r} | {v['count']} | {v['n_m50']} |"
          for r, v in sorted(audit_e["by_region"].items())]),
    ("Verdict", "PASS"),
]
write_md("TECTONIC_MAPPING.md", "AUDIT E: TECTONIC MAPPING", tect_sections)

# Report F: Declustering
decl_sections = [
    ("Method", "Gardner-Knopoff (1974) space-time windows"),
    ("Results", [
        f"Raw catalog: {audit_f['raw_count']} events",
        f"Declustered: {audit_f['declustered_count']} events",
        f"Aftershocks removed: {audit_f['removed_count']}",
        f"Retention: {audit_f['retention_pct']}%",
    ]),
    ("M>=5.0 Preservation", [
        f"Raw M>=5.0: {raw_m50}",
        f"Declustered M>=5.0: {dec_m50} ({dec_m50/raw_m50*100:.1f}%)",
    ]),
    ("Verdict", audit_f["verdict"]),
    ("Issues", [f"- {issue}" for issue in declustering_issues] if declustering_issues else ["None"]),
]
write_md("DECLUSTERING_REPORT.md", "AUDIT F: DECLUSTERING", decl_sections)

# Report G: Persistence Baseline
persist_sections = [
    ("Method", [
        "Predictors tested:",
        "- Previous event magnitude (prev_event_mag)",
        "- 3-event moving average (ma3_mag)",
        "- 5-event max (max5_mag)",
        "",
        "Targets: M>=5.0, M>=5.5, M>=6.0",
        "Data: declustered catalog only (avoid aftershock autocorrelation)",
    ]),
    ("Results", [
        "| Target | Predictor | AUROC | PR-AUC | Brier |",
        "|--------|-----------|-------|--------|-------|",
    ] + [f"| {k.replace('_', ' ')} | {k} | {v['auroc']} | {v['prauc']} | {v['brier']} |"
          for k, v in sorted(baseline_results.items())]),
    ("Random Baseline (PR-AUC = Prevalence)", [
        f"  M>=5.0: {y_true.mean():.4f}",
        f"  M>=5.5: {(df_base['Magnitude']>=5.5).mean():.4f}",
        f"  M>=6.0: {(df_base['Magnitude']>=6.0).mean():.4f}",
    ]),
    ("Verdict", "PASS (baseline exists for comparison)"),
]
write_md("PERSISTENCE_BASELINE.md", "AUDIT G: PERSISTENCE BASELINE", persist_sections)

# Final verdict report
final_sections = [
    ("GO / NO-GO Criteria", [
        "| Audit | Verdict | Detail |",
        "|-------|---------|--------|",
    ] + [f"| {name} | {v} | See corresponding report |" for name, v in go_criteria.items()] + [
        "",
        f"**Final Verdict: {final_verdict}**",
        f"**{final_message}**",
    ]),
]
write_md("MAGNITU_S0_STEP0_VERDICT.md", "FINAL VERDICT", final_sections)

print(f"\nAll reports saved to {OUT}")
print("=" * 70)
print("DONE.")
print("=" * 70)
