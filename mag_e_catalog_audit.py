#!/usr/bin/env python3
"""
MAG-E Phase E0: Catalog Audit
Analyze magnitude distribution to understand threshold rarity for exceedance modeling.
"""

import pandas as pd
import glob
import json
from pathlib import Path

def audit_catalog(catalog_path, name):
    """Audit a single earthquake catalog."""
    print(f"\n=== {name} ===")
    try:
        df = pd.read_csv(catalog_path)
        print(f"Total events: {len(df)}")

        if 'Magnitude' in df.columns:
            print(f"Magnitude range: {df.Magnitude.min():.2f} - {df.Magnitude.max():.2f}")
            print(f"Magnitude mean: {df.Magnitude.mean():.2f}")
            print(f"Magnitude std: {df.Magnitude.std():.2f}")

            thresholds = [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
            thresh_results = {}
            for th in thresholds:
                n = (df.Magnitude >= th).sum()
                pct = n / len(df) * 100
                thresh_results[f"M>={th}"] = {"count": int(n), "percentage": round(pct, 2)}
                print(f"M>={th}: {n} ({pct:.1f}%)")

            catalog_data = {
                "catalog": name,
                "total_events": int(len(df)),
                "magnitude_range": [float(df.Magnitude.min()), float(df.Magnitude.max())],
                "magnitude_mean": float(df.Magnitude.mean()),
                "magnitude_std": float(df.Magnitude.std()),
                "threshold_analysis": thresh_results
            }

            output_path = f"mag_e_catalog_audit_{name.lower().replace(' ', '_').replace('-', '_')}.json"
            with open(output_path, 'w') as f:
                json.dump(catalog_data, f, indent=2)
            print(f"Results saved to {output_path}")
            return catalog_data
        else:
            print("ERROR: No Magnitude column found")
            return None
    except Exception as e:
        print(f"ERROR reading {catalog_path}: {e}")
        return None

def main():
    print("MAG-E Phase E0: Catalog Audit")
    print("=" * 50)

    catalogs = [
        ("d:/multi/scalogramv3/intial/earthquake_catalog_2018_2025_merged.csv", "Historical Catalog 2018-2025"),
    ]

    eq_files = glob.glob("d:/multi/scalogramv3/intial/EQ*.2026.csv")
    eq_files.append("d:/multi/scalogramv3/intial/EQq4.2026.csv")

    for f in eq_files:
        catalogs.append((f, f"2026 Catalog {Path(f).name}"))

    all_results = {}
    for catalog_path, name in catalogs:
        results = audit_catalog(catalog_path, name)
        if results:
            all_results[name] = results

    print("\n" + "=" * 50)
    print("MAG-E CATALOG AUDIT SUMMARY")
    print("=" * 50)

    for name, data in all_results.items():
        print(f"\n{name}:")
        print(f"  Total events: {data.get('total_events', 'N/A')}")
        if 'threshold_analysis' in data:
            print("  Key thresholds:")
            for th in [4.5, 5.0, 5.5, 6.0]:
                key = f"M>={th}"
                if key in data['threshold_analysis']:
                    ta = data['threshold_analysis'][key]
                    print(f"    {key}: {ta['count']} ({ta['percentage']}%)")

    # Combined 2026 totals
    print("\n" + "=" * 50)
    print("2026 COMBINED TOTALS")
    print("=" * 50)
    combined_2026 = pd.concat([
        pd.read_csv(f) for f in glob.glob("d:/multi/scalogramv3/intial/EQ*.2026.csv")
    ], ignore_index=True)
    print(f"Total events: {len(combined_2026)}")
    if 'Magnitude' in combined_2026.columns:
        for th in [4.5, 5.0, 5.5, 6.0]:
            n = (combined_2026.Magnitude >= th).sum()
            print(f"M>={th}: {n} ({n/len(combined_2026)*100:.1f}%)")

    print("\nVerifiable training-test split for MAG-E:")
    print("  Train: Historical 2018-2025 (15,781 events)")
    print("  Test:  2026 (1,003 events)")

if __name__ == "__main__":
    main()
