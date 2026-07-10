"""
H4 — Train/Test Split Strategy
Create temporally-aware splits for MAG-X modeling.
Key constraints:
- No temporal leakage (train < test)
- Maximize usable data (2018-2020 core)
- Handle sparse 2023 appropriately
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path

FEAT_PATH = r"D:\multi\scalogramv3\debug\mag_v2b_swa\ulf2_historical\ulf2_features_window_historical.csv"
OUT_DIR = r"D:\multi\scalogramv3\splits"
TRAIN_INDICES = r"D:\multi\scalogramv3\splits\train_indices.npy"
TEST_INDICES = r"D:\multi\scalogramv3\splits\test_indices.npy"
VAL_INDICES = r"D:\multi\scalogramv3\splits\val_indices.npy"
SPLIT_INFO = r"D:\multi\scalogramv3\splits\split_info.json"
OUT_REPORT = r"D:\multi\scalogramv3\H4_SPLIT_STRATEGY_REPORT.md"

Path(OUT_DIR).mkdir(exist_ok=True)

print("=" * 70)
print("H4 — TRAIN/TEST SPLIT STRATEGY")
print("=" * 70)

# Load features
df = pd.read_csv(FEAT_PATH)
print(f"Loaded: {df.shape}")

# Ensure date parsed
df['date_parsed'] = pd.to_datetime(df['date'].astype(str), format='%Y%m%d')
df = df.sort_values('date_parsed').reset_index(drop=True)

print(f"Date range: {df['date_parsed'].min()} to {df['date_parsed'].max()}")
print(f"Total windows: {len(df)}")

# Year distribution
df['year'] = df['date_parsed'].dt.year
year_dist = df['year'].value_counts().sort_index()
print("\nYear distribution:")
for yr, cnt in year_dist.items():
    print(f"  {yr}: {cnt:,} ({100*cnt/len(df):.1f}%)")

# Station distribution
print(f"\nStation distribution:")
stn_dist = df['station'].value_counts()
for stn, cnt in stn_dist.items():
    print(f"  {stn}: {cnt:,} ({100*cnt/len(df):.1f}%)")

# Strategy: Temporal split by year
# Option A: 2018-2019 train, 2020 test (pure future)
# Option B: 80/10/10 temporal split
# Option C: Leave-one-year-out CV style

print("\n=== SPLIT OPTIONS ===")

# Option A: Strict temporal (recommended for forecasting)
train_mask = df['year'].isin([2018, 2019])
test_mask = df['year'] == 2020
# 2023 is extremely sparse — use as bonus holdout or ignore for core model
sparse_2023_mask = df['year'] == 2023

print(f"Option A — Strict temporal:")
print(f"  Train (2018-2019): {train_mask.sum():,} windows")
print(f"  Test (2020): {test_mask.sum():,} windows")
print(f"  Sparse 2023: {sparse_2023_mask.sum():,} windows (reserved)")

# Option B: 80/10/10 temporal
n = len(df)
train_end = int(0.8 * n)
val_end = int(0.9 * n)
optb_train = np.arange(0, train_end)
optb_val = np.arange(train_end, val_end)
optb_test = np.arange(val_end, n)
print(f"\nOption B — 80/10/10 temporal:")
print(f"  Train [0:{train_end}]: {len(optb_train):,} windows")
print(f"  Val [{train_end}:{val_end}]: {len(optb_val):,} windows")
print(f"  Test [{val_end}:{n}]: {len(optb_test):,} windows")

# Option C: Year-based LOO (for robustness assessment)
print(f"\nOption C — Year-based folds:")
for yr in sorted(df['year'].unique()):
    yr_mask = df['year'] == yr
    print(f"  Holdout {yr}: {yr_mask.sum():,} windows")

# SELECT: Option A (strict temporal) — best for forecasting future
# Reserve 2023 for separate analysis (too sparse for reliable test)
train_idx = np.where(train_mask)[0]
test_idx = np.where(test_mask)[0]
# No validation set from 2020 (too small); use temporal CV within train or skip
val_idx = np.array([], dtype=int)  # empty for now

# Save splits
np.save(TRAIN_INDICES, train_idx)
np.save(TEST_INDICES, test_idx)
np.save(VAL_INDICES, val_idx)

split_info = {
    "strategy": "strict_temporal_years",
    "train_years": [2018, 2019],
    "test_years": [2020],
    "reserved_years": [2023],
    "train_count": int(len(train_idx)),
    "test_count": int(len(test_idx)),
    "val_count": int(len(val_idx)),
    "total_windows": int(len(df)),
    "train_ratio": round(len(train_idx)/len(df), 3),
    "test_ratio": round(len(test_idx)/len(df), 3),
    "note": "2023 excluded due to extreme sparsity (705 windows); analyze separately"
}

with open(SPLIT_INFO, 'w') as f:
    json.dump(split_info, f, indent=2)

print(f"\nSelected: Option A (strict temporal)")
print(f"  Train indices: {TRAIN_INDICES}")
print(f"  Test indices:  {TEST_INDICES}")
print(f"  Split info:    {SPLIT_INFO}")

# Report
with open(OUT_REPORT, 'w') as f:
    f.write("# H4 — Train/Test Split Strategy Report\n\n")
    f.write(f"**Feature matrix**: `{FEAT_PATH}`\n\n")
    f.write(f"**Total windows**: {len(df):,}\n\n")
    
    f.write("## Year Distribution\n\n")
    f.write("| Year | Windows | Percentage |\n")
    f.write("|-----:|--------:|-----------:|\n")
    for yr, cnt in year_dist.items():
        f.write(f"| {yr} | {cnt:,} | {100*cnt/len(df):.1f}% |\n")
    
    f.write("\n## Selected Split Strategy\n\n")
    f.write("**Method**: Strict temporal split (forecasting scenario)\n\n")
    f.write("- **Train**: 2018-2019 (past)\n")
    f.write("- **Test**: 2020 (future unseen)\n")
    f.write("- **Reserved**: 2023 (extremely sparse — analyze separately)\n\n")
    f.write(f"**Counts**:\n")
    f.write(f"- Train: {len(train_idx):,} windows ({len(train_idx)/len(df)*100:.1f}%)\n")
    f.write(f"- Test:  {len(test_idx):,} windows ({len(test_idx)/len(df)*100:.1f}%)\n")
    f.write(f"- Reserved 2023: {sparse_2023_mask.sum():,} windows\n\n")
    
    f.write("## Rationale\n\n")
    f.write("1. **No temporal leakage**: Train strictly precedes test\n")
    f.write("2. **Realistic scenario**: Model forecasts 2020 using 2018-2019\n")
    f.write("3. **Sufficient data**: Train=81,365 windows, Test=6,372 windows\n")
    f.write("4. **Sparse 2023 handled separately**: Too few windows for reliable statistics\n\n")
    
    f.write("## File Outputs\n\n")
    f.write(f"- `train_indices.npy`: {len(train_idx)} integers\n")
    f.write(f"- `test_indices.npy`:  {len(test_idx)} integers\n")
    f.write(f"- `val_indices.npy`:   {len(val_idx)} integers (empty)\n")
    f.write(f"- `split_info.json`:   Split metadata\n\n")
    
    f.write("## Next Steps\n\n")
    f.write("1. **H5**: Train MAG-X model on 2018-2019 data\n")
    f.write("2. **H6**: Evaluate on 2020 holdout (true future)\n")
    f.write("3. **H7**: Analyze 2023 separately as curiosity item\n")
    f.write("4. **H8**: Feature importance & ablation\n")

print(f"\nSaved: {OUT_REPORT}")
print("=== H4 COMPLETE ===")
