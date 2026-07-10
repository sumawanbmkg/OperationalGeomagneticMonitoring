#!/usr/bin/env python3
"""Chronology audit for Blind_Test_Evaluation dataset.
Generates a CSV of violations and a markdown summary report.
"""

import csv
import datetime
import json
import sys
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parents[1] / "Blind_Test_Evaluation" / "dataset" / "2026.csv"
OUTPUT_DIR = Path.cwd() / "Blind_Test_2026"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_OUT = OUTPUT_DIR / "chronology_audit.csv"
MD_OUT = OUTPUT_DIR / "chronology_report.md"

# Detect timestamp column
VALID_NAMES = {"date time", "datetime", "timestamp", "timestamp"}

def detect_timestamp_column(header):
    for name in header:
        norm = name.strip().lower().replace('_', ' ')
        if 'date time' in norm or norm == 'datetime' or norm == 'timestamp':
            return name
    return None

violations = []
row_count = 0
prev_ts = None
prev_row_num = None
prev_row_raw = None

with DATASET_PATH.open('r', encoding='utf-8-sig', newline='') as f:
    # Read file and filter comment lines
    filtered = [line for line in f if line.strip() and not line.lstrip().startswith('#')]
    csv_data = "".join(filtered)
    import io
    reader = csv.DictReader(io.StringIO(csv_data))
    if not reader.fieldnames:
        sys.exit("ERROR: No header after filtering")
    # Detect timestamp column
    ts_col = None
    for name in reader.fieldnames:
        norm = name.strip().lower().replace(' ', '').replace('_', '')
        if norm in {'datetime', 'date', 'timestamp'}:
            ts_col = name
            break
    if not ts_col:
        sys.exit("ERROR: Timestamp column not found after detection")
    for i, row in enumerate(reader, start=2):  # CSV line numbers (including header)
        row_count += 1
        raw_ts = row.get(ts_col, "").strip()
        # Parse timestamp
        try:
            ts = datetime.datetime.fromisoformat(raw_ts.replace('Z', '+00:00'))
        except Exception as e:
            violations.append({
                "previous_row": prev_row_num,
                "current_row": i,
                "previous_timestamp": prev_ts.isoformat() if prev_ts else "",
                "current_timestamp": raw_ts,
                "delta_seconds": "",
                "violation_type": "INVALID_TIMESTAMP"
            })
            prev_ts = None
            prev_row_num = None
            prev_row_raw = None
            continue
        if prev_ts is not None:
            if ts < prev_ts:
                vtype = "OUT_OF_ORDER"
            elif ts == prev_ts:
                vtype = "DUPLICATE_TIMESTAMP"
            else:
                vtype = None
            if vtype:
                delta = (ts - prev_ts).total_seconds()
                violations.append({
                    "previous_row": prev_row_num,
                    "current_row": i,
                    "previous_timestamp": prev_ts.isoformat(),
                    "current_timestamp": ts.isoformat(),
                    "delta_seconds": delta,
                    "violation_type": vtype
                })
        prev_ts = ts
        prev_row_num = i
        prev_row_raw = row

# Write CSV
with CSV_OUT.open('w', newline='', encoding='utf-8') as f:
    fieldnames = ["previous_row", "current_row", "previous_timestamp", "current_timestamp", "delta_seconds", "violation_type"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for v in violations:
        writer.writerow(v)

# Summary report
total_viol = len(violations)
dup = sum(1 for v in violations if v["violation_type"] == "DUPLICATE_TIMESTAMP")
out = sum(1 for v in violations if v["violation_type"] == "OUT_OF_ORDER")
first = violations[0] if violations else None
last = violations[-1] if violations else None
pct = (total_viol / row_count * 100) if row_count else 0

with MD_OUT.open('w', encoding='utf-8') as f:
    f.write("# Chronology Audit Report\n\n")
    f.write(f"**TOTAL_ROWS:** {row_count}\n")
    f.write(f"**TOTAL_VIOLATIONS:** {total_viol}\n")
    f.write(f"**TOTAL_DUPLICATES:** {dup}\n")
    f.write(f"**TOTAL_OUT_OF_ORDER:** {out}\n")
    if first:
        f.write(f"**FIRST_VIOLATION:** row {first['previous_row']} -> {first['current_row']}, type {first['violation_type']}\n")
    if last:
        f.write(f"**LAST_VIOLATION:** row {last['previous_row']} -> {last['current_row']}, type {last['violation_type']}\n")
    f.write(f"**PERCENT_AFFECTED:** {pct:.2f}%\n")
    f.write("\n---\n\n")
    f.write("**RECOMMENDED_ACTION:** Review violations and consider creating a cleaned dataset (e.g., 2026_clean.csv).\n")
    f.write("**READY_FOR_DATASET_FIX:** YES\n")

print("Chronology audit completed. CSV:", CSV_OUT)
print("Report:", MD_OUT)
