#!/usr/bin/env python3
"""
GATE C - MODELING READINESS AUDIT (MAG-X Pipeline)
====================================================
Purpose: Determine if Gate-B-passed events are sufficient for stable MAG-E45 training.

Input: gate_b_alignment_detail.csv (from Gate B)
Output: gate_c_readiness_audit.json, gate_c_readiness_report.md

PASS criteria for MAG-E45:
    Train >= 150
    Validation >= 30
    Test >= 30

FAIL criteria:
    Test < 20
    Validation < 20
"""

import os
import json
import pandas as pd
from datetime import datetime

# ========================= CONFIG =========================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
GATE_B_CSV = os.path.join(PROJECT_ROOT, "gate_b_alignment_detail.csv")
OUT_JSON = os.path.join(PROJECT_ROOT, "gate_c_readiness_audit.json")
OUT_MD = os.path.join(PROJECT_ROOT, "gate_c_readiness_report.md")

# Pass criteria for MAG-E45
PASS_TRAIN_MIN = 150
PASS_VAL_MIN = 30
PASS_TEST_MIN = 30
FAIL_MIN = 20


def main():
    print("=" * 70)
    print("GATE C - MODELING READINESS AUDIT")
    print("=" * 70)

    # ---- Step 1: Load Gate B data ----
    print("\n[1/5] Loading Gate B alignment detail...")
    df = pd.read_csv(GATE_B_CSV)
    print(f"  Total events: {len(df)}")

    # Filter only Gate B passed events
    passed = df[df["is_gate_b_pass"] == True].copy()
    failed = df[df["is_gate_b_pass"] == False].copy()
    print(f"  Gate B passed: {len(passed)}")
    print(f"  Gate B failed: {len(failed)}")

    # ---- Step 2: Year distribution of passed events ----
    print("\n[2/5] Year distribution of Gate-B-passed events...")
    year_dist = passed.groupby("year").agg(
        total=("event_idx", "count"),
        mean_mag=("magnitude", "mean"),
        min_mag=("magnitude", "min"),
        max_mag=("magnitude", "max"),
    ).reset_index()

    print(f"  {'Year':>6}  {'Count':>6}  {'Mean Mag':>9}  {'Min':>5}  {'Max':>5}")
    print(f"  {'-'*6}  {'-'*6}  {'-'*9}  {'-'*5}  {'-'*5}")
    for _, row in year_dist.iterrows():
        print(f"  {int(row['year']):>6}  {int(row['total']):>6}  {row['mean_mag']:>9.2f}  {row['min_mag']:>5.1f}  {row['max_mag']:>5.1f}")

    # ---- Step 3: Chronological split ----
    print("\n[3/5] Performing chronological split...")
    passed_sorted = passed.sort_values("event_date").reset_index(drop=True)
    n_total = len(passed_sorted)

    # Strategy: chronological split by date
    # - Train: earliest events
    # - Validation: middle events
    # - Test: latest events
    #
    # Split ratios: 70% train, 15% val, 15% test (standard)
    # But we must ensure minimum sizes and temporal separation

    # Get unique dates for temporal boundary analysis
    unique_dates = sorted(passed_sorted["event_date"].unique())
    n_dates = len(unique_dates)
    print(f"  Unique event dates: {n_dates}")
    print(f"  Date range: {unique_dates[0]} to {unique_dates[-1]}")

    # Find natural split points
    # Year-based split is most defensible
    years = sorted(passed_sorted["year"].unique())
    print(f"  Years present: {[int(y) for y in years]}")

    # Chronological split by year boundary
    # Use all of 2018 as train, 2019 as validation, 2020 as test
    # (since we only have 3 years of data)
    train = passed_sorted[passed_sorted["year"] == 2018]
    val = passed_sorted[passed_sorted["year"] == 2019]
    test = passed_sorted[passed_sorted["year"] == 2020]

    n_train = len(train)
    n_val = len(val)
    n_test = len(test)

    print(f"\n  Chronological split (by year):")
    print(f"    Train (2018):       {n_train:>4} events")
    print(f"    Validation (2019):  {n_val:>4} events")
    print(f"    Test (2020):        {n_test:>4} events")

    # Also compute an alternative split with all years combined
    # to check if there's enough for even a non-temporal evaluation
    print(f"\n  Alternative split (70/15/15 shuffled for reference):")
    from sklearn.model_selection import train_test_split
    X_dummy = range(n_total)
    X_train_alt, X_temp = train_test_split(X_dummy, test_size=0.3, random_state=42)
    X_val_alt, X_test_alt = train_test_split(X_temp, test_size=0.5, random_state=42)
    print(f"    Train (shuffled):   {len(X_train_alt):>4} events")
    print(f"    Val (shuffled):     {len(X_val_alt):>4} events")
    print(f"    Test (shuffled):    {len(X_test_alt):>4} events")

    # ---- Step 4: Gate C evaluation ----
    print("\n[4/5] Evaluating Gate C criteria...")

    # Temporal split evaluation
    temporal_pass = (n_train >= PASS_TRAIN_MIN and n_val >= PASS_VAL_MIN and n_test >= PASS_TEST_MIN)
    temporal_fail = (n_test < FAIL_MIN or n_val < FAIL_MIN)

    # Shuffled split evaluation
    shuffled_pass = (len(X_train_alt) >= PASS_TRAIN_MIN and len(X_val_alt) >= PASS_VAL_MIN and len(X_test_alt) >= PASS_TEST_MIN)

    print(f"\n  Temporal split:")
    print(f"    Train >= {PASS_TRAIN_MIN}: {n_train >= PASS_TRAIN_MIN} ({n_train})")
    print(f"    Val   >= {PASS_VAL_MIN}:  {n_val >= PASS_VAL_MIN} ({n_val})")
    print(f"    Test  >= {PASS_TEST_MIN}:  {n_test >= PASS_TEST_MIN} ({n_test})")
    print(f"    FAIL condition (Test<{FAIL_MIN} or Val<{FAIL_MIN}): {temporal_fail}")
    print(f"    RESULT: {'PASS' if temporal_pass else 'FAIL' if temporal_fail else 'CONDITIONAL'}")

    print(f"\n  Shuffled split:")
    print(f"    Train >= {PASS_TRAIN_MIN}: {len(X_train_alt) >= PASS_TRAIN_MIN}")
    print(f"    Val   >= {PASS_VAL_MIN}:  {len(X_val_alt) >= PASS_VAL_MIN}")
    print(f"    Test  >= {PASS_TEST_MIN}:  {len(X_test_alt) >= PASS_TEST_MIN}")
    print(f"    RESULT: {'PASS' if shuffled_pass else 'FAIL'}")

    # ---- Step 5: Generate outputs ----
    print("\n[5/5] Generating outputs...")

    # Magnitude breakdown within each split
    mag_thresholds = [4.5, 5.0, 5.5]

    def mag_breakdown(subset, label):
        results = {}
        for threshold in mag_thresholds:
            count = len(subset[subset["magnitude"] >= threshold])
            results[f"M>={threshold}"] = count
        results["total"] = len(subset)
        return results

    train_mag = mag_breakdown(train, "train")
    val_mag = mag_breakdown(val, "val")
    test_mag = mag_breakdown(test, "test")

    # Station distribution in splits
    def station_dist(subset):
        if len(subset) == 0:
            return {}
        stations = {}
        for sl in subset["nearby_stations_list"]:
            for s in str(sl).split(","):
                s = s.strip()
                stations[s] = stations.get(s, 0) + 1
        return dict(sorted(stations.items(), key=lambda x: -x[1]))

    train_stations = station_dist(train)
    val_stations = station_dist(val)
    test_stations = station_dist(test)

    # Compile JSON
    gate_c_result = "PASS" if temporal_pass else "FAIL" if temporal_fail else "CONDITIONAL"

    output = {
        "timestamp": datetime.now().isoformat(),
        "gate_c_result": gate_c_result,
        "input": {
            "total_events": len(df),
            "gate_b_passed": len(passed),
            "gate_b_failed": len(failed),
        },
        "year_distribution": {
            str(int(row["year"])): {
                "passed": int(row["total"]),
                "mean_magnitude": round(float(row["mean_mag"]), 2),
                "min_magnitude": round(float(row["min_mag"]), 2),
                "max_magnitude": round(float(row["max_mag"]), 2),
            }
            for _, row in year_dist.iterrows()
        },
        "temporal_split": {
            "train": {
                "year": 2018,
                "count": n_train,
                "magnitude_breakdown": train_mag,
                "stations": train_stations,
            },
            "validation": {
                "year": 2019,
                "count": n_val,
                "magnitude_breakdown": val_mag,
                "stations": val_stations,
            },
            "test": {
                "year": 2020,
                "count": n_test,
                "magnitude_breakdown": test_mag,
                "stations": test_stations,
            },
        },
        "shuffled_split_reference": {
            "train": len(X_train_alt),
            "validation": len(X_val_alt),
            "test": len(X_test_alt),
        },
        "gate_c_criteria": {
            "PASS": f"Train >= {PASS_TRAIN_MIN}, Val >= {PASS_VAL_MIN}, Test >= {PASS_TEST_MIN}",
            "FAIL": f"Test < {FAIL_MIN} or Val < {FAIL_MIN}",
            "temporal_split_result": gate_c_result,
            "temporal_split_pass": temporal_pass,
            "temporal_split_fail": temporal_fail,
            "shuffled_split_pass": shuffled_pass,
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  [OK] JSON audit: {OUT_JSON}")

    # Compile Markdown
    with open(OUT_MD, "w") as f:
        f.write("# GATE C - MODELING READINESS AUDIT REPORT\n\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("---\n## SUMMARY\n\n")
        f.write(f"- **Gate C Result**: `{gate_c_result}`\n")
        f.write(f"- **Input events (Gate B passed)**: {len(passed)}\n")
        f.write(f"- **MAG-E45 Target**: Train>={PASS_TRAIN_MIN}, Val>={PASS_VAL_MIN}, Test>={PASS_TEST_MIN}\n")

        f.write("\n---\n## YEAR DISTRIBUTION\n\n")
        f.write("| Year | Passed | Mean Mag | Min | Max |\n")
        f.write("|------|--------|----------|-----|-----|\n")
        for _, row in year_dist.iterrows():
            f.write(f"| {int(row['year'])} | {int(row['total'])} | {row['mean_mag']:.2f} | {row['min_mag']:.1f} | {row['max_mag']:.1f} |\n")

        f.write("\n---\n## TEMPORAL SPLIT (Chronological by Year)\n\n")
        f.write("| Split | Year | Events | M>=4.5 | M>=5.0 | M>=5.5 |\n")
        f.write("|-------|------|--------|--------|--------|--------|\n")
        for split_name, split_data, year_label in [
            ("Train", train_mag, 2018),
            ("Validation", val_mag, 2019),
            ("Test", test_mag, 2020),
        ]:
            f.write(f"| {split_name} | {year_label} | {split_data['total']} | {split_data['M>=4.5']} | {split_data['M>=5.0']} | {split_data['M>=5.5']} |\n")

        f.write(f"\n**Total**: {n_total} events\n")

        f.write("\n### Station Distribution per Split\n\n")
        for split_name, st_dict in [("Train (2018)", train_stations), ("Validation (2019)", val_stations), ("Test (2020)", test_stations)]:
            f.write(f"**{split_name}**:\n")
            for st, cnt in st_dict.items():
                f.write(f"- {st}: {cnt}\n")
            f.write("\n")

        f.write("---\n## SHUFFLED SPLIT REFERENCE (Non-temporal)\n\n")
        f.write("For reference only - NOT used for evaluation:\n\n")
        f.write("| Split | Events |\n")
        f.write("|-------|--------|\n")
        f.write(f"| Train (70%) | {len(X_train_alt)} |\n")
        f.write(f"| Validation (15%) | {len(X_val_alt)} |\n")
        f.write(f"| Test (15%) | {len(X_test_alt)} |\n")

        f.write("\n---\n## GATE C EVALUATION\n\n")
        f.write(f"### Temporal Split\n\n")
        f.write(f"| Criterion | Threshold | Actual | Status |\n")
        f.write(f"|-----------|-----------|--------|--------|\n")
        f.write(f"| Train | >= {PASS_TRAIN_MIN} | {n_train} | {'PASS' if n_train >= PASS_TRAIN_MIN else 'FAIL'} |\n")
        f.write(f"| Validation | >= {PASS_VAL_MIN} | {n_val} | {'PASS' if n_val >= PASS_VAL_MIN else 'FAIL'} |\n")
        f.write(f"| Test | >= {PASS_TEST_MIN} | {n_test} | {'PASS' if n_test >= PASS_TEST_MIN else 'FAIL'} |\n")
        f.write(f"| Test < {FAIL_MIN} (FAIL) | - | {n_test} | {'FAIL TRIGGERED' if n_test < FAIL_MIN else 'OK'} |\n")
        f.write(f"| Val < {FAIL_MIN} (FAIL) | - | {n_val} | {'FAIL TRIGGERED' if n_val < FAIL_MIN else 'OK'} |\n")

        f.write(f"\n**Result**: `{gate_c_result}`\n")

        f.write("\n---\n## CRITICAL OBSERVATIONS\n\n")
        f.write("### Temporal Representativeness\n\n")
        f.write("- **ALL passed events** come from 2018-2020\n")
        f.write("- **2021-2022**: No geomagnetic coverage (data gap)\n")
        f.write("- **2023**: 0 passed events (100% Gate B failure)\n")
        f.write("- **2024-2025**: Not in historical catalog\n")

        f.write("\n### Implications for Modeling\n\n")
        if gate_c_result == "PASS":
            f.write("Gate C PASS for MAG-E45. However:\n")
            f.write("- Test set (2020) has only {} events - AUC confidence intervals will be wide\n".format(n_test))
            f.write("- Model tested on year closest to but not representative of operational period\n")
            f.write("- No events available for external validation on unseen years\n")
        elif gate_c_result == "CONDITIONAL":
            f.write("Gate C CONDITIONAL. Consider:\n")
            f.write("- Expanding coverage to include more years\n")
            f.write("- Lowering event count requirements with wider confidence intervals\n")
            f.write("- Using shuffled split instead of temporal (weaker but more events)\n")
        else:
            f.write("Gate C FAIL. Do NOT proceed to MAG-E45 training.\n")
            f.write("Required actions:\n")
            f.write("- Expand geomagnetic station coverage\n")
            f.write("- Add more historical years\n")
            f.write("- Or increase radius threshold for station-event pairing\n")

        f.write("\n---\n## DECISION\n\n")
        if gate_c_result == "PASS":
            f.write("Proceed to **H4 Event Aggregation** and then **MAG-E45**.\n")
            f.write("Recommendation: Use temporal split. Report AUC with bootstrap CI.\n")
        elif gate_c_result == "CONDITIONAL":
            f.write("Proceed with caution. Consider:\n")
            f.write("1. Shuffle split with stratification as alternative\n")
            f.write("2. Report AUC with bootstrap CI (wider intervals expected)\n")
            f.write("3. Run permutation test to validate above chance\n")
        else:
            f.write("**DO NOT PROCEED** to MAG-E45.\n")
            f.write("First resolve data coverage gaps.\n")

    print(f"  [OK] Markdown report: {OUT_MD}")

    print("\n" + "=" * 70)
    print(f"GATE C COMPLETE: {gate_c_result}")
    print(f"Train: {n_train}  Val: {n_val}  Test: {n_test}")
    print("=" * 70)


if __name__ == "__main__":
    main()
