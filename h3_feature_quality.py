"""
H3 — Feature Quality Audit
Check H2 output: NaN rates, distribution, station coverage, feature families.
"""
import pandas as pd
import json
import numpy as np

FEAT_PATH = r"D:\multi\scalogramv3\debug\mag_v2b_swa\ulf2_historical\ulf2_features_window_historical.csv"
META_PATH = r"D:\multi\scalogramv3\debug\mag_v2b_swa\ulf2_historical\ulf2_feature_metadata_historical.json"
OUT_REPORT = r"D:\multi\scalogramv3\H3_FEATURE_QUALITY_REPORT.md"

print("=" * 70)
print("H3 — FEATURE QUALITY AUDIT")
print("=" * 70)

# Load features
df = pd.read_csv(FEAT_PATH)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Load metadata
with open(META_PATH) as f:
    meta = json.load(f)

# NaN analysis
print("\n=== NaN ANALYSIS ===")
nan_counts = df.isna().sum()
nan_pct = (nan_counts / len(df) * 100)
total_nans = df.isna().sum().sum()
total_cells = df.shape[0] * df.shape[1]
print(f"Total NaN: {total_nans} / {total_cells} ({100*total_nans/total_cells:.2f}%)")

# Per-column NaN
print("\nNaN per column:")
for col in df.columns:
    n = nan_counts[col]
    if n > 0:
        print(f"  {col}: {n} ({nan_pct[col]:.2f}%)")

# Feature families
feature_cols = [c for c in df.columns if c not in ['station', 'date', 'window_idx']]
print(f"\nFeature columns: {len(feature_cols)}")

# Station distribution
if 'station' in df.columns:
    print("\n=== STATION DISTRIBUTION ===")
    stn_counts = df['station'].value_counts()
    for stn, cnt in stn_counts.items():
        print(f"  {stn}: {cnt} windows")

# Date distribution
if 'date' in df.columns:
    df['date_parsed'] = pd.to_datetime(df['date'].astype(str), format='%Y%m%d', errors='coerce')
    valid_dates = df['date_parsed'].notna().sum()
    print(f"\n=== DATE DISTRIBUTION ===")
    print(f"Valid parsed dates: {valid_dates} / {len(df)}")
    if valid_dates > 0:
        df['year'] = df['date_parsed'].dt.year
        yr_dist = df['year'].value_counts().sort_index()
        for yr, cnt in yr_dist.items():
            print(f"  {yr}: {cnt}")

# Statistical summary of features
print("\n=== FEATURE STATISTICS ===")
feat_stats = df[feature_cols].describe().T
feat_stats['nan_count'] = nan_counts[feature_cols]
feat_stats['nan_pct'] = nan_pct[feature_cols]

# Check for constant features (zero variance)
zero_var = []
for col in feature_cols:
    if df[col].std() == 0:
        zero_var.append(col)
print(f"Zero-variance features: {zero_var}")

# Check for highly correlated features (>0.95)
print("\nCorrelation check (top pairs > 0.95)...")
corr = df[feature_cols].corr()
high_corr = []
for i in range(len(feature_cols)):
    for j in range(i+1, len(feature_cols)):
        if abs(corr.iloc[i, j]) > 0.95:
            high_corr.append((feature_cols[i], feature_cols[j], corr.iloc[i, j]))
if high_corr:
    for f1, f2, r in high_corr[:10]:
        print(f"  {f1} <-> {f2}: r={r:.4f}")
else:
    print("  None found")

# Report
with open(OUT_REPORT, 'w') as f:
    f.write("# H3 — Feature Quality Audit Report\n\n")
    f.write(f"**Feature matrix**: `{FEAT_PATH}`\n\n")
    f.write(f"**Shape**: {df.shape[0]} windows × {df.shape[1]} columns\n\n")
    f.write(f"**Feature count**: {len(feature_cols)}\n\n")
    
    f.write("## NaN Summary\n\n")
    f.write(f"- **Total NaN**: {total_nans:,} / {total_cells:,} ({100*total_nans/total_cells:.2f}%)\n\n")
    f.write("| Column | NaN Count | NaN % |\n")
    f.write("|--------|----------:|------:|\n")
    for col in feature_cols:
        n = int(nan_counts[col])
        p = nan_pct[col]
        if n > 0:
            f.write(f"| {col} | {n:,} | {p:.2f}% |\n")
    
    f.write(f"\n## Station Distribution\n\n")
    f.write("| Station | Windows |\n")
    f.write("|--------:|--------:|\n")
    if 'station' in df.columns:
        for stn, cnt in stn_counts.items():
            f.write(f"| {stn} | {cnt:,} |\n")
    
    f.write(f"\n## Year Distribution\n\n")
    if 'year' in df.columns:
        f.write("| Year | Windows |\n")
        f.write("|-----:|--------:|\n")
        for yr, cnt in yr_dist.items():
            f.write(f"| {yr} | {cnt:,} |\n")
    
    f.write(f"\n## Zero-Variance Features\n\n")
    if zero_var:
        for zv in zero_var:
            f.write(f"- {zv}\n")
    else:
        f.write("- None\n")
    
    f.write(f"\n## High-Correlation Pairs (>0.95)\n\n")
    if high_corr:
        f.write("| Feature 1 | Feature 2 | r |\n")
        f.write("|-----------|-----------|----:|\n")
        for f1, f2, r in high_corr:
            f.write(f"| {f1} | {f2} | {r:.4f} |\n")
    else:
        f.write("- None found\n")
    
    f.write(f"\n## Verdict\n\n")
    if 100*total_nans/total_cells > 50:
        f.write("**FAIL** — Too many NaN values (>50%)\n")
    elif len(zero_var) > len(feature_cols) * 0.1:
        f.write("**WARN** — Many zero-variance features\n")
    else:
        f.write("**PASS** — Feature matrix quality acceptable\n")

print(f"\nSaved: {OUT_REPORT}")
print("=== H3 COMPLETE ===")
