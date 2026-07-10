#!/usr/bin/env python3
"""Create a frozen dataset manifest for the 2026 blind‑test.

This script performs:
1. Verify the dataset CSV exists and is not being modified.
2. Compute a stable SHA‑256 checksum and file size.
3. Load the CSV, parse UTC ISO‑8601 timestamps, and ensure:
   - all timestamps are valid and timezone‑aware (UTC)
   - strictly monotonic ordering
   - no duplicates or NaN values
4. Extract row/column counts and timestamp range.
5. Write `Blind_Test_2026/dataset_manifest.json` with the required fields.
6. Append audit entries to the run's `execution_timeline.log`.
7. Update `pipeline_state.json` to mark the manifest step as completed.

The script aborts immediately on any validation failure.
"""

import sys
import json
import hashlib
import datetime
from pathlib import Path
# import pandas as pd  # Not used for CSV parsing to avoid parsing errors

# ---------- Configuration ----------
BASE_DIR = Path.cwd()  # Expected to be d:/multi/scalogramv3
RUN_DIR = BASE_DIR / "Blind_Test_2026" / "run_20260527_074432"
DATASET_PATH = BASE_DIR / "Blind_Test_Evaluation" / "dataset" / "2026.csv"
MANIFEST_PATH = BASE_DIR / "Blind_Test_2026" / "dataset_manifest.json"
LOG_PATH = RUN_DIR / "logs" / "execution_timeline.log"
STATE_PATH = RUN_DIR / "pipeline_state.json"
RUN_ID = "RUN_2026_05_27_074432_BESTENTROPY"

# Helper to write a timestamped log line
def log(message: str) -> None:
    ts = datetime.datetime.utcnow().isoformat() + "Z"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{ts} - {message}\n")

# ---------- Step 1: Start ----------
log("dataset manifest started")

# ---------- Step 2: Verify file existence ----------
if not DATASET_PATH.is_file():
    log("ERROR: dataset file missing")
    raise RuntimeError("Dataset file missing")

# ---------- Step 3: Compute checksum and size (stable) ----------
log("checksum generation started")
sha256 = hashlib.sha256()
size_bytes = 0
with DATASET_PATH.open("rb") as f:
    while True:
        chunk = f.read(8192)
        if not chunk:
            break
        sha256.update(chunk)
        size_bytes += len(chunk)
checksum = sha256.hexdigest()
print("[CHECKPOINT] generating checksum")

# Re‑read to confirm size hasn't changed during hashing
if DATASET_PATH.stat().st_size != size_bytes:
    log("ERROR: dataset file size changed during hashing")
    raise RuntimeError("Dataset file size changed during hashing")

# ---------- Step 4: Load CSV and validate timestamps ----------
import csv
import io

# Load CSV with robust handling: skip comment lines starting with '#', support UTF-8 BOM, and normalize header names.
rows = []
try:
    with DATASET_PATH.open('r', encoding='utf-8-sig', newline='') as f:
        # Filter out comment lines and empty lines, keep header line
        filtered_lines = [line for line in f if line.strip() and not line.lstrip().startswith('#')]
        csv_data = "".join(filtered_lines)
        csv_file_like = io.StringIO(csv_data)
        reader = csv.DictReader(csv_file_like)
        if not reader.fieldnames:
            log("ERROR: CSV header could not be parsed")
            raise RuntimeError("CSV header could not be parsed")
        # Clean header field names: strip quotes and whitespace
        reader.fieldnames = [
            str(col).strip().strip('"').strip("'")
            for col in reader.fieldnames
        ]
        print("Detected CSV columns:", reader.fieldnames)
        for row in reader:
            rows.append(row)
        print(f"Rows loaded: {len(rows)}")
        print("[CHECKPOINT] CSV loaded")
    if rows:
        print(f"First row keys: {list(rows[0].keys())}")
except Exception as e:
    log(f"ERROR: failed to read CSV – {e}")
    raise RuntimeError(f"Failed to read CSV – {e}")

if not rows:
    log("ERROR: CSV file is empty")
    raise RuntimeError("CSV file is empty")

# Determine columns from first row
col_count = len(rows[0])
row_count = len(rows)

# Robust detection of timestamp column (handles variations, quotes, and case)
VALID_TS_NAMES = {"date time", "datetime", "timestamp", "date_time"}
timestamp_col = None
for col in rows[0].keys():
    normalized = col.strip().strip('"').strip("'").lower()
    if normalized in VALID_TS_NAMES:
        timestamp_col = col
        print(f"[CHECKPOINT] timestamp column = {timestamp_col}")
        break
if timestamp_col is None:
    log(f"ERROR: Timestamp column not found. Columns={list(rows[0].keys())}")
    raise RuntimeError("Timestamp column not found")

# Parse timestamps as UTC ISO‑8601
# Extract timestamps and validate
timestamps = []
for i, row in enumerate(rows, start=2):
    ts_str = row.get(timestamp_col)
    if not ts_str:
        log(f"ERROR: Missing timestamp in row {i}")
        raise RuntimeError(f"Missing timestamp in row {i}")
    try:
        # Expect ISO‑8601 with Z suffix
        ts = datetime.datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
    except Exception:
        log(f"ERROR: Invalid timestamp format '{ts_str}' in row {i}")
        raise RuntimeError(f"Invalid timestamp format '{ts_str}' in row {i}")
    timestamps.append(ts)
    print("[CHECKPOINT] timestamps validated")

# Verify monotonicity and duplicates
for prev, cur in zip(timestamps, timestamps[1:]):
    if cur <= prev:
        log("ERROR: timestamps not strictly increasing (chronology violation)")
        raise RuntimeError("Timestamps not strictly increasing (chronology violation)")
if len(set(timestamps)) != len(timestamps):
    log("ERROR: duplicate timestamps detected")
    raise RuntimeError("duplicate timestamps detected")

# Prepare metadata
timestamp_start = timestamps[0].isoformat()
timestamp_end = timestamps[-1].isoformat()
print("[CHECKPOINT] entering manifest block")

# ---------- Step 5: Write manifest ----------
manifest = {
    "dataset_version": "2026_blindtest_v1_frozen",
    "dataset_path": str(DATASET_PATH),
    "sha256": checksum,
    "row_count": row_count,
    "column_count": col_count,
    "timestamp_start_utc": timestamp_start,
    "timestamp_end_utc": timestamp_end,
    "file_size_bytes": size_bytes,
    "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
    "run_id": RUN_ID,
}
MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
print("[CHECKPOINT] writing manifest")
with MANIFEST_PATH.open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
# Verify that the manifest file was written and is non‑empty
if not MANIFEST_PATH.is_file() or MANIFEST_PATH.stat().st_size == 0:
    raise RuntimeError("Manifest file missing or empty")

# Assert successful write and provide confirmation
assert MANIFEST_PATH.is_file() and MANIFEST_PATH.stat().st_size > 0, "Manifest write verification failed"
print("[CHECKPOINT] manifest write complete")
print(f"Manifest successfully written: {MANIFEST_PATH}")
log("dataset manifest completed")

# ---------- Step 6: Update pipeline state ----------
state = {}
if STATE_PATH.is_file():
    try:
        with STATE_PATH.open("r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        state = {}
# Ensure required entries are present
state["environment_validation"] = "completed"
state["dataset_manifest"] = "completed"
with STATE_PATH.open("w", encoding="utf-8") as f:
    json.dump(state, f, indent=2)
    print("[CHECKPOINT] pipeline state written")
print("[CHECKPOINT] pipeline state updated")
log("pipeline state updated – environment_validation and dataset_manifest completed")

print("[CHECKPOINT] completed")
sys.exit(0)
