#!/usr/bin/env python3
"""Scalogram–CSV Consistency Audit

This script performs the audit described in the user request:
1. Extract dates from `Blind_Test_Evaluation/dataset/2026.csv` → `csv_dates.csv`
2. Extract dates from scalogram H5 files `d:/multi/scalogramv3/2026/*.h5` → `h5_dates.csv`
3. Compare the two sets and identify missing/orphan dates and duplicates.
4. Generate a markdown report `scalogram_consistency_report.md`.
"""

import csv
import sys
import pathlib
import re
from collections import Counter

# Paths (relative to repository root)
BASE_DIR = pathlib.Path.cwd()
CSV_PATH = BASE_DIR / "Blind_Test_Evaluation" / "dataset" / "2026.csv"
H5_DIR = BASE_DIR / "2026" / "scalogram"
OUTPUT_CSV_DATES = BASE_DIR / "csv_dates.csv"
OUTPUT_H5_DATES = BASE_DIR / "h5_dates.csv"
REPORT_PATH = BASE_DIR / "scalogram_consistency_report.md"

# -------------------------------------------------------------------
# Helper to detect the timestamp column in the CSV (handles variations)
def detect_timestamp_column(header):
    candidates = {"date time", "datetime", "timestamp", "date_time", "date"}
    for col in header:
        norm = col.strip().lower().replace(" ", "").replace("_", "")
        if norm in {c.replace(" ", "").replace("_", "") for c in candidates}:
            return col
    return None

# Step 1: Extract dates from CSV
print("[STEP 1] Extracting dates from CSV...")
if not CSV_PATH.is_file():
    sys.exit(f"ERROR: CSV file not found at {CSV_PATH}")

csv_dates = []
# Read file, skipping comment lines and empty lines
with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
    filtered = [line for line in f if not line.lstrip().startswith('#') and line.strip()]
    if not filtered:
        sys.exit("ERROR: CSV file appears empty after removing comments")
    reader = csv.DictReader(filtered)
    if not reader.fieldnames:
        sys.exit("ERROR: CSV header could not be parsed after removing comments")
    ts_col = detect_timestamp_column(reader.fieldnames)
    if not ts_col:
        sys.exit(f"ERROR: Timestamp column not found. Header columns: {reader.fieldnames}")
    for row in reader:
        ts = row.get(ts_col, "").strip()
        if ts:
            # Assume ISO‑8601 or YYYY‑MM‑DD format – keep only date part
            date_part = ts.split("T")[0]
            csv_dates.append(date_part)

# Write csv_dates.csv (one date per line)
OUTPUT_CSV_DATES.write_text("\n".join(csv_dates), encoding="utf-8")
print(f"[STEP 1] Extracted {len(csv_dates)} dates, written to {OUTPUT_CSV_DATES}")

# Step 2: Extract dates from H5 filenames
print("[STEP 2] Extracting dates from H5 filenames...")
if not H5_DIR.is_dir():
    sys.exit(f"ERROR: H5 directory not found at {H5_DIR}")

h5_files = list(H5_DIR.glob("scalogram_*.h5"))
h5_dates = []
pattern = re.compile(r"scalogram_.*_(\d{8})\.h5", re.IGNORECASE)
for fp in h5_files:
    m = pattern.search(fp.name)
    if m:
        ymd = m.group(1)
        # Convert YYYYMMDD → YYYY‑MM‑DD for easier comparison with CSV dates
        date_formatted = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        h5_dates.append(date_formatted)
    else:
        # If the filename does not match the expected pattern, ignore but log
        print(f"[WARN] Unexpected H5 filename pattern: {fp.name}")

# Write h5_dates.csv
OUTPUT_H5_DATES.write_text("\n".join(h5_dates), encoding="utf-8")
print(f"[STEP 2] Extracted {len(h5_dates)} dates from {len(h5_files)} files, written to {OUTPUT_H5_DATES}")

# Step 3: Set comparisons and duplicate detection
print("[STEP 3] Comparing date sets...")
set_csv = set(csv_dates)
set_h5 = set(h5_dates)

missing_scalograms = sorted(set_csv - set_h5)  # dates present in CSV but no H5
orphan_scalograms = sorted(set_h5 - set_csv)   # H5 files with no matching CSV date

# Duplicates
dup_csv = [date for date, cnt in Counter(csv_dates).items() if cnt > 1]
dup_h5 = [date for date, cnt in Counter(h5_dates).items() if cnt > 1]

# Step 4: Generate markdown report
print("[STEP 4] Generating report...")
report_lines = [
    "# Scalogram‑CSV Consistency Report",
    "",
    f"**TOTAL_CSV_DATES:** {len(csv_dates)}",
    f"**TOTAL_H5_FILES:** {len(h5_files)}",
    f"**MISSING_SCALOGRAMS:** {len(missing_scalograms)}",
    f"**ORPHAN_SCALOGRAMS:** {len(orphan_scalograms)}",
    f"**DATE_RANGE_CSV:** {min(csv_dates) if csv_dates else 'N/A'} → {max(csv_dates) if csv_dates else 'N/A'}",
    f"**DATE_RANGE_H5:** {min(h5_dates) if h5_dates else 'N/A'} → {max(h5_dates) if h5_dates else 'N/A'}",
    "",
    "## Details",
    "",
    "### Missing scalograms (in CSV but not in H5)",
    "" if not missing_scalograms else "\n".join(f"- {d}" for d in missing_scalograms),
    "",
    "### Orphan scalograms (in H5 but not in CSV)",
    "" if not orphan_scalograms else "\n".join(f"- {d}" for d in orphan_scalograms),
    "",
    "### Duplicate dates in CSV",
    "" if not dup_csv else "\n".join(f"- {d}" for d in dup_csv),
    "",
    "### Duplicate dates in H5 filenames",
    "" if not dup_h5 else "\n".join(f"- {d}" for d in dup_h5),
    "",
]

# Consistency status evaluation
# Consistency status evaluation
# Compute pass criteria in a clear, step‑by‑step way
time_range_match = False
if csv_dates and h5_dates:
    time_range_match = (min(csv_dates) == min(h5_dates)) and (max(csv_dates) == max(h5_dates))
pass_criteria = (
    len(missing_scalograms) == 0 and
    len(orphan_scalograms) == 0 and
    time_range_match
)
status = "PASS" if pass_criteria else "FAIL"
report_lines.append(f"**CONSISTENCY_STATUS:** {status}")

REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
print(f"[DONE] Report written to {REPORT_PATH}")

# Exit with non‑zero code if consistency fails (useful for CI)
if status != "PASS":
    sys.exit(1)
else:
    sys.exit(0)
