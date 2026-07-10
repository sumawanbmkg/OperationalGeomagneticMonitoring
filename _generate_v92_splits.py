import h5py
import csv
import os
from pathlib import Path
import re

h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic_final.h5"
output_dir = Path(r"d:\multi\scalogramv3\metadata v9.2")
output_dir.mkdir(parents=True, exist_ok=True)

headers = ["idx", "filename", "station", "date", "label_event", "label_mag", "label_azm", "kp", "dst"]

def parse_meta(meta_bytes):
    fname = meta_bytes.decode('utf-8') if isinstance(meta_bytes, bytes) else meta_bytes
    # event_STN_YYYYMMDD.npy
    parts = fname.replace('.npy', '').split('_')
    station = parts[1] if len(parts) >= 2 else "UNK"
    date_raw = parts[2] if len(parts) >= 3 else ""
    date = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:]}" if len(date_raw) == 8 else date_raw
    return fname, station, date

with h5py.File(h5_path, 'r') as hf:
    for split in ['train', 'val', 'test']:
        out_path = output_dir / f"split_{split}.csv"
        
        if split not in hf:
            # Write header-only empty file for missing splits
            with open(out_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
            print(f"[{split.upper()}] Group not found in HDF5. Created empty header-only CSV: {out_path}")
            continue
        
        grp = hf[split]
        meta = grp['meta'][:]
        labels_event = grp['label_event'][:]
        labels_mag = grp['label_mag'][:]
        labels_azm = grp['label_azm'][:]
        cosmic = grp['cosmic_features'][:]
        
        rows = []
        for i in range(len(meta)):
            fname, station, date = parse_meta(meta[i])
            rows.append([
                i, fname, station, date,
                int(labels_event[i]),
                float(labels_mag[i]),
                float(labels_azm[i]),
                float(cosmic[i][0]),
                float(cosmic[i][1])
            ])
        
        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        
        print(f"[{split.upper()}] Written {len(rows)} rows to {out_path}")

print("\nDone. All split CSV files generated in:", output_dir)
