# -*- coding: utf-8 -*-
"""
Phase A2 — Mapping audit: event_id (2026_blindtest_sanitized.csv)
vs HDF5 files (2026/scalogram/scalogram_{STN}_{DATE}.h5)

Tujuan: memahami bagaimana event_id dipetakan ke file HDF5.
"""
import re, json
import pandas as pd
from pathlib import Path

BASE    = Path('D:/multi/scalogramv3')
H5_DIR  = BASE / '2026' / 'scalogram'
DATASET = BASE / '2026_blindtest_sanitized.csv'

# ── Load dataset ──────────────────────────────────────────────────────────
df = pd.read_csv(DATASET)
if 'Event ID' in df.columns:
    df = df.rename(columns={'Event ID': 'event_id', 'Date time': 'timestamp'})
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
df['date_str']  = df['timestamp'].dt.strftime('%Y%m%d')

print(f"Dataset: {len(df)} events")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df[['event_id','timestamp','date_str']].head())

# ── Inventory HDF5 files ──────────────────────────────────────────────────
pattern = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
h5_index = {}   # date_str -> list of (station, path)
for f in sorted(H5_DIR.glob('*.h5')):
    m = pattern.match(f.name)
    if m:
        stn, date = m.group(1), m.group(2)
        h5_index.setdefault(date, []).append((stn, f))

print(f"\nHDF5 files: {sum(len(v) for v in h5_index.values())} total")
print(f"Unique dates in HDF5: {len(h5_index)}")
print(f"Unique dates in dataset: {df['date_str'].nunique()}")

# ── Match events to HDF5 ──────────────────────────────────────────────────
matched   = 0
unmatched = []
multi_stn = []

for _, row in df.iterrows():
    d = row['date_str']
    if d in h5_index:
        matched += 1
        if len(h5_index[d]) > 1:
            multi_stn.append({'event_id': row['event_id'],
                               'date': d,
                               'stations': [s for s,_ in h5_index[d]]})
    else:
        unmatched.append({'event_id': row['event_id'], 'date': d})

print(f"\nMatched events (date found in HDF5): {matched}/{len(df)}")
print(f"Unmatched events (date NOT in HDF5): {len(unmatched)}")
print(f"Events with multiple stations:       {len(multi_stn)}")

if unmatched:
    print(f"\nFirst 5 unmatched:")
    for u in unmatched[:5]:
        print(f"  {u['event_id']} -> date={u['date']}")

if multi_stn:
    print(f"\nFirst 3 multi-station examples:")
    for m in multi_stn[:3]:
        print(f"  {m['event_id']} date={m['date']} stations={m['stations']}")

# ── Check if dataset has station column ──────────────────────────────────
print(f"\nAll dataset columns: {list(df.columns)}")
station_cols = [c for c in df.columns if 'station' in c.lower() or 'stn' in c.lower()]
print(f"Station-related columns: {station_cols}")

# ── Sample: what stations are available for first 5 event dates ──────────
print(f"\nStation availability for first 5 events:")
for _, row in df.head(5).iterrows():
    d = row['date_str']
    stns = [s for s,_ in h5_index.get(d, [])]
    print(f"  {row['event_id']} ({d}): {stns}")

# ── Save mapping report ───────────────────────────────────────────────────
report = {
    'total_events':    len(df),
    'matched_events':  matched,
    'unmatched_events': len(unmatched),
    'multi_station_events': len(multi_stn),
    'total_h5_files':  sum(len(v) for v in h5_index.values()),
    'unique_h5_dates': len(h5_index),
    'unmatched_sample': unmatched[:10],
    'multi_station_sample': multi_stn[:5],
}
out = BASE / 'debug' / 'hdf5_mapping_report.json'
with open(out, 'w') as fp:
    json.dump(report, fp, indent=2)
print(f"\n-> Saved: {out}")
