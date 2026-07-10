import os, sys, json, pandas as pd, hashlib, datetime

# Load run info generated in Phase 1
run_info_path = None
# Search for the latest run_info.json under Blind_Test_2026
base_dir = r'D:/multi/scalogramv3/Blind_Test_2026'
if not os.path.isdir(base_dir):
    print('ERROR: Blind_Test_2026 directory missing')
    sys.exit(1)
run_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
run_dirs.sort(reverse=True)  # newest first
for d in run_dirs:
    candidate = os.path.join(base_dir, d, 'run_info.json')
    if os.path.isfile(candidate):
        run_info_path = candidate
        break
if not run_info_path:
    print('ERROR: run_info.json not found')
    sys.exit(1)
with open(run_info_path) as f:
    info = json.load(f)
run_dir = info['run_dir']
run_id = info['run_id']
missing_dates = set(info['missing_dates'])
source_csv = r'D:/multi/scalogramv3/2026.csv'
# Load source CSV (skip first two rows as before)
try:
    df = pd.read_csv(source_csv, skiprows=2, quotechar='"', on_bad_lines='skip')
except Exception as e:
    print(f'ERROR reading source CSV: {e}')
    sys.exit(1)
# Ensure date parsing
if 'Date time' not in df.columns:
    print('ERROR: Date time column missing')
    sys.exit(1)
df['parsed_date'] = pd.to_datetime(df['Date time'].str.split('T').str[0], errors='coerce')
# Build removal inventory – rows where parsed_date matches any missing date
removal_mask = df['parsed_date'].dt.strftime('%Y-%m-%d').isin(missing_dates)
removal_df = df[removal_mask].copy()
# Prepare removal_inventory.csv with required columns
def build_reason(row):
    return 'Missing scalogram'  # static reason per spec
removal_inventory = pd.DataFrame({
    'event_id': removal_df['Event ID'],
    'timestamp': removal_df['Date time'],
    'date': removal_df['parsed_date'].dt.strftime('%Y-%m-%d'),
    'reason': removal_df.apply(build_reason, axis=1),
    'root_cause_class': 'CLASS A REAL DATA GAP'
})
removal_inventory_path = os.path.join(run_dir, 'removal_inventory.csv')
removal_inventory.to_csv(removal_inventory_path, index=False)
# Compute counts
removed_row_count = len(removal_inventory)
removed_event_ids = removal_inventory['event_id'].tolist()
# Create clean dataset by dropping the rows
clean_df = df[~removal_mask].copy()
clean_csv_path = os.path.join(run_dir, '2026_blindtest_clean.csv')
clean_df.to_csv(clean_csv_path, index=False)
# Post-removal match count – should be zero
post_match = clean_df['parsed_date'].dt.strftime('%Y-%m-%d').isin(missing_dates).sum()
# Verify controls – stop if conditions fail
if post_match != 0:
    print(f'ERROR: POST_REMOVAL_MATCH_COUNT != 0 (found {post_match})')
    sys.exit(1)
if removed_row_count != len(removed_event_ids):
    print('ERROR: REMOVED_EVENT_ID_COUNT does not match REMOVED_ROW_COUNT')
    sys.exit(1)
# Write dataset reconciliation report
report_path = os.path.join(run_dir, 'dataset_reconciliation_report.md')
with open(report_path, 'w') as out:
    out.write('# Dataset Reconciliation Report\n\n')
    out.write(f'RUN_ID: {run_id}\n')
    out.write(f'CREATED_UTC: {datetime.datetime.utcnow().isoformat()}Z\n')
    out.write(f'SOURCE_DATASET: {source_csv}\n')
    out.write(f'CLEAN_DATASET: {clean_csv_path}\n')
    out.write(f'ORIGINAL_ROW_COUNT: {info["source_row_count"]}\n')
    out.write(f'REMOVED_ROW_COUNT: {removed_row_count}\n')
    out.write(f'FINAL_ROW_COUNT: {len(clean_df)}\n')
    out.write(f'REMOVED_EVENT_IDS: {", ".join(map(str, removed_event_ids))}\n')
    out.write(f'REMOVED_DATES: {", ".join(sorted(missing_dates))}\n')
    out.write(f'ROOT_CAUSE_CLASS: CLASS A REAL DATA GAP\n')
    out.write(f'SOURCE_SHA256: {info["source_sha256"]}\n')
    # compute SHA256 for clean CSV
    hasher = hashlib.sha256()
    with open(clean_csv_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hasher.update(chunk)
    clean_sha = hasher.hexdigest()
    out.write(f'CLEAN_SHA256: {clean_sha}\n')
    out.write('REMOVAL_REASON: Missing scalogram confirmed through repository audit.\n')

# Save summary JSON for later phases
summary = {
    'run_id': run_id,
    'run_dir': run_dir,
    'pre_removal_match_count': int(info['pre_removal_match_count']),
    'post_removal_match_count': int(post_match),
    'removed_row_count': int(removed_row_count),
    'removed_event_ids': removed_event_ids,
    'clean_sha256': clean_sha,
    'clean_row_count': len(clean_df),
    'clean_column_count': len(clean_df.columns),
    'missing_dates': list(missing_dates)
}
summary_path = os.path.join(run_dir, 'phase2_summary.json')
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)
print('PHASE2_COMPLETE')
