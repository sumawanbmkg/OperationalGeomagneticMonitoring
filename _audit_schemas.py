"""Audit historical + recovered + catalog schemas for pipeline scripts."""
import pandas as pd, json, os

BASE = r'D:\multi\scalogramv3'
HIST_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1')
RECV_DIR = os.path.join(BASE, 'debug', 'mag_v2b_swa', 'ulf1_recovered')

# ── Historical labeled CSV ──
hist_path = os.path.join(HIST_DIR, 'ulf1_labeled_historical.csv')
h = pd.read_csv(hist_path, nrows=3)
print("=== HISTORICAL LABELED CSV ===")
print(f"Shape (full): N/A, cols={len(h.columns)}")
print(f"Columns: {list(h.columns)}")
print(f"Dtypes:\n{h.dtypes}")
date_min = h['date'].min() if 'date' in h.columns else '?'
date_max = h['date'].max() if 'date' in h.columns else '?'
print(f"Date sample: {date_min} -> {date_max}")
print()

# ── Recovered window meta (index cols only) ──
recover_meta = os.path.join(RECV_DIR, 'ulf1_window_meta.csv')
rm = pd.read_csv(recover_meta, nrows=3)
print("=== RECOVERED META (index cols) ===")
print(f"Columns: {list(rm.columns)}")
print(f"Dtypes:\n{rm.dtypes}")
print()

# ── Catalog ──
cat_path = os.path.join(HIST_DIR, 'catalog_effective_300km.csv')
c = pd.read_csv(cat_path, nrows=3)
print("=== CATALOG ===")
print(f"Columns: {list(c.columns)}")
print(f"Dtypes:\n{c.dtypes}")
print(f"N rows (full): unknown")

# Full catalog stats
c_full = pd.read_csv(cat_path)
print(f"\n=== CATALOG FULL ===")
print(f"Total events: {len(c_full)}")
print(f"Date range: {c_full['datetime'].min() if 'datetime' in c_full.columns else '?'} -> {c_full['datetime'].max() if 'datetime' in c_full.columns else '?'}")
# mag column
mag_cols = [col for col in c_full.columns if 'mag' in col.lower() or 'magnitude' in col.lower()]
print(f"Magnitude columns: {mag_cols}")
if mag_cols:
    for mc in mag_cols:
        print(f"  {mc}: min={c_full[mc].min()}, max={c_full[mc].max()}, unique={c_full[mc].nunique()}")
print(f"Station column: {[col for col in c_full.columns if 'station' in col.lower() or 'sta' in col.lower()]}")
