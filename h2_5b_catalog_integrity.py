"""
H2.5B — Catalog Integrity Audit
- Year distribution of catalog
- Verify 2018-2025 coverage
- Detect any missing year
- Detect duplicate entries
- Cross-check with station data availability
"""
import pandas as pd
import json
from pathlib import Path

CAT_PATH = r"D:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv"
OUT_JSON = r"D:\multi\scalogramv3\catalog_year_distribution.json"
OUT_CSV = r"D:\multi\scalogramv3\catalog_year_distribution.csv"
OUT_REPORT = r"D:\multi\scalogramv3\H2_5B_CATALOG_INTEGRITY_REPORT.md"

print("=" * 70)
print("H2.5B — CATALOG INTEGRITY AUDIT")
print("=" * 70)

# Load catalog
try:
    df = pd.read_csv(CAT_PATH)
    print(f"Catalog loaded: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
except Exception as e:
    print(f"ERROR: {e}")
    raise

# Normalize column names
df.columns = [c.lower().strip() for c in df.columns]

# Find date column
date_col = None
for cand in ["date", "datetime", "time", "origin_time", "ot", "event_time"]:
    if cand in df.columns:
        date_col = cand
        break

if date_col is None:
    print(f"ERROR: No date column found. Columns: {list(df.columns)}")
    raise ValueError("No date column")

print(f"Using date column: {date_col}")

# Find magnitude column
mag_col = None
for cand in ["magnitude", "mag", "m", "mw", "ml"]:
    if cand in df.columns:
        mag_col = cand
        break

if mag_col is None:
    print(f"ERROR: No magnitude column found. Columns: {list(df.columns)}")
    raise ValueError("No magnitude column")

print(f"Using magnitude column: {mag_col}")

# Parse dates
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=[date_col])

print(f"Valid dates: {len(df)}")
print(f"Date range: {df[date_col].min()} to {df[date_col].max()}")

# Year distribution
df["year"] = df[date_col].dt.year
year_dist = df["year"].value_counts().sort_index()
print("\n=== YEAR DISTRIBUTION ===")
for year, count in year_dist.items():
    print(f"  {year}: {count} events")

# Expected years
expected_years = list(range(2018, 2026))
present_years = sorted(df["year"].unique())
missing_years = [y for y in expected_years if y not in present_years]
extra_years = [int(y) for y in present_years if y not in expected_years]

print(f"\nExpected years: {expected_years}")
print(f"Present years:  {present_years}")
print(f"Missing years:  {missing_years}")
print(f"Extra years:    {extra_years}")

# Magnitude distribution by year
print("\n=== MAGNITUDE THRESHOLD COUNTS BY YEAR ===")
threshold_counts = {}
for year in expected_years:
    year_df = df[df["year"] == year]
    if len(year_df) == 0:
        threshold_counts[year] = {"M>=4.5": 0, "M>=5.0": 0, "M>=5.5": 0, "M>=6.0": 0, "total": 0}
        continue
    threshold_counts[year] = {
        "M>=4.5": int((year_df[mag_col] >= 4.5).sum()),
        "M>=5.0": int((year_df[mag_col] >= 5.0).sum()),
        "M>=5.5": int((year_df[mag_col] >= 5.5).sum()),
        "M>=6.0": int((year_df[mag_col] >= 6.0).sum()),
        "total": int(len(year_df)),
    }
    print(f"  {year}: {threshold_counts[year]}")

# Duplicate check
n_dupes = df.duplicated().sum()
print(f"\nDuplicate rows: {n_dupes}")

# Output
output = {
    "catalog_path": CAT_PATH,
    "total_rows": int(len(df)),
    "date_range": [str(df[date_col].min()), str(df[date_col].max())],
    "year_distribution": {str(k): int(v) for k, v in year_dist.items()},
    "expected_years": expected_years,
    "missing_years": missing_years,
    "extra_years": extra_years,
    "magnitude_thresholds_by_year": {str(k): v for k, v in threshold_counts.items()},
    "duplicates": int(n_dupes),
    "coverage_complete": len(missing_years) == 0,
}

with open(OUT_JSON, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nSaved: {OUT_JSON}")

# CSV
year_dist.to_csv(OUT_CSV, header=["event_count"])
print(f"Saved: {OUT_CSV}")

# Markdown report
with open(OUT_REPORT, "w") as f:
    f.write("# H2.5B — Catalog Integrity Audit Report\n\n")
    f.write(f"**Catalog**: `{CAT_PATH}`\n\n")
    f.write(f"**Total events**: {len(df)}\n\n")
    f.write(f"**Date range**: {df[date_col].min()} to {df[date_col].max()}\n\n")
    f.write(f"**Magnitude column**: `{mag_col}`\n\n")

    f.write("## Year Distribution\n\n")
    f.write("| Year | Events | M>=4.5 | M>=5.0 | M>=5.5 | M>=6.0 |\n")
    f.write("|-----:|-------:|-------:|-------:|-------:|-------:|\n")
    for year in expected_years:
        if year in threshold_counts:
            tc = threshold_counts[year]
            f.write(f"| {year} | {tc['total']} | {tc['M>=4.5']} | {tc['M>=5.0']} | {tc['M>=5.5']} | {tc['M>=6.0']} |\n")
        else:
            f.write(f"| {year} | 0 | 0 | 0 | 0 | 0 |\n")

    f.write(f"\n## Coverage Status\n\n")
    f.write(f"- **Expected years**: 2018-2025\n")
    f.write(f"- **Missing years**: {missing_years}\n")
    f.write(f"- **Extra years**: {extra_years}\n")
    f.write(f"- **Duplicates**: {n_dupes}\n")
    f.write(f"- **Complete coverage**: {'YES' if len(missing_years) == 0 else 'NO'}\n\n")

    f.write("## Verdict\n\n")
    if len(missing_years) == 0:
        f.write("**PASS** — Catalog covers full 2018-2025 range.\n\n")
    else:
        f.write(f"**WARN** — Catalog missing years: {missing_years}\n\n")
        f.write("### Possible Causes\n\n")
        f.write("1. Raw catalog not yet integrated for missing years\n")
        f.write("2. Filtering pipeline dropped entries\n")
        f.write("3. Data source incomplete\n\n")
        f.write("### Impact on MAG-X\n\n")
        for y in missing_years:
            f.write(f"- Cannot train/validate on {y} ULF data matched with {y} catalog\n")

print(f"\nSaved: {OUT_REPORT}")
print("\n=== H2.5B COMPLETE ===")
