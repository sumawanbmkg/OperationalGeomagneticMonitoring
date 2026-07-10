import os, sys, hashlib, pandas as pd, json
from datetime import datetime, timezone

# Paths
CSV_PATH = r'D:/multi/scalogramv3/2026.csv'
MISSING_INVENTORY = r'D:/multi/scalogramv3/Blind_Test_2026/missing_scalogram_inventory.csv'
VERIF_MD = r'D:/multi/scalogramv3/source_dataset_verification.md'

# Verify source CSV
if not os.path.isfile(CSV_PATH):
    print('ERROR: source CSV not found')
    sys.exit(1)

# Compute SHA256 of raw file
hasher = hashlib.sha256()
with open(CSV_PATH, 'rb') as f:
    for chunk in iter(lambda: f.read(8192), b''):
        hasher.update(chunk)
sha256 = hasher.hexdigest()

# Load CSV (skip first two rows as original script does)
try:
    df = pd.read_csv(CSV_PATH, skiprows=2, quotechar='"', on_bad_lines='skip')
except Exception as e:
    print(f'ERROR reading CSV: {e}')
    sys.exit(1)

if df.empty:
    print('ERROR: source CSV is empty')
    sys.exit(1)

row_count = len(df)
col_count = len(df.columns)

# Parse dates from 'Date time' column (if present)
if 'Date time' not in df.columns:
    print('ERROR: Date time column missing')
    sys.exit(1)

df['parsed_date'] = pd.to_datetime(df['Date time'].str.split('T').str[0], errors='coerce')
if df['parsed_date'].isnull().all():
    print('ERROR: could not parse any dates')
    sys.exit(1)

timestamp_start = df['parsed_date'].min().date().isoformat()
timestamp_end = df['parsed_date'].max().date().isoformat()

# Read missing scalogram inventory (list of dates)
missing_dates = []
if os.path.isfile(MISSING_INVENTORY):
    with open(MISSING_INVENTORY, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                missing_dates.append(line)
else:
    print('ERROR: missing_scalogram_inventory.csv not found')
    sys.exit(1)

# Compute PRE_REMOVAL_MATCH_COUNT
pre_match = df['parsed_date'].dt.strftime('%Y-%m-%d').isin(missing_dates).sum()

# Create RUN_ID based on UTC now
now_utc = datetime.now(timezone.utc)
run_id = now_utc.strftime('RUN_%Y_%m_%d_%H%M%S_RECONCILIATION')
run_dir = os.path.join(os.path.dirname(CSV_PATH), 'Blind_Test_2026', run_id)
os.makedirs(run_dir, exist_ok=True)

# Write verification markdown
with open(VERIF_MD, 'w') as out:
    out.write('# Source Dataset Verification\n\n')
    out.write(f'SOURCE_DATASET_PATH: {CSV_PATH}\n')
    out.write(f'SOURCE_DATASET_SHA256: {sha256}\n')
    out.write(f'SOURCE_ROW_COUNT: {row_count}\n')
    out.write(f'SOURCE_COLUMN_COUNT: {col_count}\n')
    out.write(f'SOURCE_TIMESTAMP_START: {timestamp_start}\n')
    out.write(f'SOURCE_TIMESTAMP_END: {timestamp_end}\n')
    out.write('DATASET_EXISTS: TRUE\n')
    out.write('DATASET_READABLE: TRUE\n')
    out.write('STATUS: VERIFIED\n')
    out.write(f'PRE_REMOVAL_MATCH_COUNT: {pre_match}\n')
    out.write(f'RUN_ID: {run_id}\n')
    out.write(f'RUN_DIR: {run_dir}\n')

# Save run information for later phases
info_path = os.path.join(run_dir, 'run_info.json')
with open(info_path, 'w') as jf:
    json.dump({
        'run_id': run_id,
        'run_dir': run_dir,
        'pre_removal_match_count': int(pre_match),
        'source_sha256': sha256,
        'source_row_count': int(row_count),
        'source_column_count': int(col_count),
        'timestamp_start': timestamp_start,
        'timestamp_end': timestamp_end,
        'missing_dates': missing_dates
    }, jf)

print('PHASE1_COMPLETE')
