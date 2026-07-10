"""
H2C — Raw Data Provenance Audit
Trace H1 window output back to raw .gz files in mdata2.
Verify:
1. Which stations have raw data in mdata2
2. Year range of raw data per station
3. Gap analysis (missing years in raw data)
4. Cross-check with H1 output
"""
import os
import re
import gzip
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict

MDATA2 = r"D:\multi\missing\mdata2"
H1_WINDOWS = r"D:\multi\scalogramv3\debug\mag_v2b_swa\ulf1_historical"
OUT_JSON = r"D:\multi\scalogramv3\raw_data_provenance.json"
OUT_REPORT = r"D:\multi\scalogramv3\H2C_RAW_DATA_PROVENANCE_REPORT.md"

print("=" * 70)
print("H2C — RAW DATA PROVENANCE AUDIT")
print("=" * 70)

# Step 1: Scan all station directories in mdata2
print("\n[1/4] Scanning mdata2 for raw .gz files...")
station_raw = {}

for entry in os.listdir(MDATA2):
    station_dir = os.path.join(MDATA2, entry)
    if not os.path.isdir(station_dir):
        continue
    
    gz_files = []
    for f in os.listdir(station_dir):
        if f.lower().endswith('.gz'):
            gz_files.append(f)
    
    if not gz_files:
        continue
    
    # Parse date range from filenames
    # Pattern: SYYMMDD.STN.gz
    dates = []
    for f in sorted(gz_files):
        match = re.match(r'S(\d{6})\.', f)
        if match:
            yymmdd = match.group(1)
            try:
                # Extract year and month
                yy = int(yymmdd[:2])
                mm = int(yymmdd[2:4])
                dd = int(yymmdd[4:6])
                year = 2000 + yy if yy < 50 else 1900 + yy
                date = datetime(year, mm, dd)
                dates.append({
                    "file": f,
                    "date": date,
                    "year": year,
                    "size": os.path.getsize(os.path.join(station_dir, f))
                })
            except:
                pass
    
    if dates:
        years = sorted(set(d["year"] for d in dates))
        min_date = min(d["date"] for d in dates)
        max_date = max(d["date"] for d in dates)
        total_size = sum(d["size"] for d in dates)
        
        station_raw[entry] = {
            "file_count": len(gz_files),
            "years": years,
            "min_date": min_date.isoformat(),
            "max_date": max_date.isoformat(),
            "total_size_mb": round(total_size / (1024*1024), 1),
            "year_file_counts": {y: sum(1 for d in dates if d["year"] == y) for y in years}
        }
        print(f"  {entry}: {len(gz_files)} files, years={years}, {total_size/(1024*1024):.1f} MB")

print(f"\nTotal stations with raw data: {len(station_raw)}")

# Step 2: Check H1 window file inventory
print("\n[2/4] Checking H1 output...")
h1_stations = {}
if os.path.isdir(H1_WINDOWS):
    for f in os.listdir(H1_WINDOWS):
        if f.lower().endswith('.parquet') or f.lower().endswith('.csv'):
            # Parse station from filename
            parts = f.split('_')
            for part in parts:
                if part.upper() in [s.upper() for s in station_raw.keys()]:
                    station = part.upper()
                    if station not in h1_stations:
                        h1_stations[station] = []
                    h1_stations[station].append(f)
                    break
    print(f"H1 stations with output: {list(h1_stations.keys())}")
    print(f"  File counts: {', '.join(f'{s}={len(fs)}' for s, fs in h1_stations.items())}")

# Step 3: Gap analysis
print("\n[3/4] Gap analysis...")
expected_years = list(range(2018, 2026))

gaps = {}
for station, info in station_raw.items():
    missing = [y for y in expected_years if y not in info["years"]]
    gaps[station] = {
        "present_years": info["years"],
        "missing_years": missing,
        "coverage_pct": round(100 * len(info["years"]) / len(expected_years), 1)
    }
    if missing:
        print(f"  {station}: MISSING {missing}")
    else:
        print(f"  {station}: FULL coverage")

# Step 4: Cross-reference raw vs H1
print("\n[4/4] Cross-referencing raw vs H1...")
raw_stations = set(station_raw.keys())
h1_output_stations = set(h1_stations.keys())
missing_from_h1 = raw_stations - h1_output_stations
extra_in_h1 = h1_output_stations - raw_stations

print(f"Stations in raw but not H1: {missing_from_h1}")
print(f"Stations in H1 but not raw: {extra_in_h1}")

# Output
output = {
    "raw_stations": station_raw,
    "h1_stations": {s: len(fs) for s, fs in h1_stations.items()},
    "gap_analysis": gaps,
    "raw_but_no_h1": list(missing_from_h1),
    "h1_but_no_raw": list(extra_in_h1),
    "effective_stations_with_continuous_data": [],
}

# Identify effective stations (>= 1 year continuous data)
for station, gap_info in gaps.items():
    if gap_info["coverage_pct"] >= 25:  # At least 25% year coverage
        output["effective_stations_with_continuous_data"].append({
            "station": station,
            "years": gap_info["present_years"],
            "coverage_pct": gap_info["coverage_pct"]
        })

with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\nSaved: {OUT_JSON}")

# Report
with open(OUT_REPORT, "w") as f:
    f.write("# H2C — Raw Data Provenance Report\n\n")
    f.write(f"**Source**: `{MDATA2}`\n\n")
    f.write(f"**Total stations scanned**: {len(station_raw)}\n\n")
    
    f.write("## Station Raw Data Inventory\n\n")
    f.write("| Station | Files | Years | Size (MB) | Year Range |\n")
    f.write("|--------:|------:|------:|----------:|:-----------|\n")
    for stn, info in sorted(station_raw.items()):
        years_str = ", ".join(str(y) for y in info["years"])
        f.write(f"| {stn} | {info['file_count']} | {len(info['years'])} | {info['total_size_mb']} | {info['min_date'][:4]}-{info['max_date'][:4]} |\n")
    
    f.write("\n## Gap Analysis\n\n")
    f.write("| Station | Present | Missing | Coverage |\n")
    f.write("|--------:|--------:|--------:|---------:|\n")
    for stn, gap_info in sorted(gaps.items()):
        present = ", ".join(str(y) for y in gap_info["present_years"])
        missing = ", ".join(str(y) for y in gap_info["missing_years"]) if gap_info["missing_years"] else "none"
        f.write(f"| {stn} | {present} | {missing} | {gap_info['coverage_pct']}% |\n")
    
    f.write("\n## H1 vs Raw Cross-Reference\n\n")
    f.write(f"- Raw stations: {len(raw_stations)}\n")
    f.write(f"- H1 output stations: {len(h1_output_stations)}\n")
    f.write(f"- In raw but not H1: {missing_from_h1 or 'none'}\n")
    f.write(f"- In H1 but not raw: {extra_in_h1 or 'none'}\n\n")
    
    f.write("## Effective Stations (>= 25% year coverage)\n\n")
    for es in output["effective_stations_with_continuous_data"]:
        f.write(f"- **{es['station']}**: {es['coverage_pct']}% ({len(es['years'])} years)\n")
    
    f.write("\n## Verdict\n\n")
    eff_stations = output["effective_stations_with_continuous_data"]
    if len(eff_stations) >= 4:
        f.write(f"**ACCEPTABLE** — {len(eff_stations)} effective stations found.\n\n")
    else:
        f.write(f"**CAUTION** — Only {len(eff_stations)} effective stations with sufficient raw data coverage.\n\n")
    
    f.write("### Key Findings\n\n")
    f.write(f"1. Raw archive has {len(station_raw)} stations total\n")
    f.write(f"2. Only {len(eff_stations)} have >= 25% year coverage\n")
    f.write(f"3. 2021-2022 gap: Check which stations are missing those years\n")

print(f"Saved: {OUT_REPORT}")
print("\n=== H2C COMPLETE ===")
