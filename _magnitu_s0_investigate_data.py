#!/usr/bin/env python3
"""
Investigate EQ Repository files for 2022 data and catalog reconstruction
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import os

BASE = "d:/multi/scalogramv3/intial"

print("=== EQ REPOSITORY FILES ANALYSIS ===\n")

for fname in ["EQ Repository  september Requested Data.csv",
              "EQ Repository oktober Requested Data.csv",
              "EQ Repository november  Requested Data.csv",
              "EQ Repository desember Requested Data.csv"]:
    fpath = os.path.join(BASE, fname)
    df = pd.read_csv(fpath)
    dates = pd.to_datetime(df["Date time"])
    yrs = dates.dt.year.value_counts().sort_index()
    print(f"{fname}: {len(df)} events")
    print(f"  Years: {dict(yrs)}")
    print(f"  Mag range: {df['Magnitude'].min():.2f} - {df['Magnitude'].max():.2f}")
    print(f"  Mag types: {df['Mag Type'].value_counts().to_dict()}")

print("\n=== MERGE SCRIPT (C2) ===")
with open("d:/multi/scalogramv3/C2_merge_historical_recovered.py") as f:
    content = f.read()
    print(content[:2500])

print("\n=== C3 REBUILD LABELS (first 1000 chars) ===")
with open("d:/multi/scalogramv3/C3_rebuild_labels.py") as f:
    content = f.read()
    print(content[:1000])
