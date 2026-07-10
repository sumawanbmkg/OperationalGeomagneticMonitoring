"""
CR1C-1.2: Event-ID Level Audit
Resolves the 133% Gate B PASS anomaly by tracing event_idx
through H3A Pairing -> Gate B pipeline.

Root cause candidates:
  A) Unit mismatch: Paired counts M>=4.5 only, Gate B counts all magnitudes
  B) Event duplication: same event_idx counted multiple times
"""
import pandas as pd
import json

# --- Load data ---
paired_detail = pd.read_csv(r"D:\multi\scalogramv3\h3a_paired_event_detail.csv")
gate_b_detail = pd.read_csv(r"D:\multi\scalogramv3\gate_b_alignment_detail.csv")

# --- Audit JSONs ---
with open(r"D:\multi\scalogramv3\h3a_paired_event_audit.json") as f:
    h3a = json.load(f)
with open(r"D:\multi\scalogramv3\gate_b_alignment_audit.json") as f:
    gateb = json.load(f)

print("=" * 70)
print("CR1C-1.2: Event-ID Level Audit")
print("=" * 70)

# ============================================================
# 1. BASIC COUNTS
# ============================================================
print("\n--- 1. Basic Counts ---")

paired_all = paired_detail[paired_detail["is_paired"] == True]
paired_m45 = paired_all[paired_all["magnitude"] >= 4.5]

n_paired_all = len(paired_all)
n_paired_m45 = len(paired_m45)

n_gateb_input = len(gate_b_detail)
n_gateb_pass = int(gate_b_detail["is_gate_b_pass"].sum())
n_gateb_m45_input = int(len(gate_b_detail[gate_b_detail["magnitude"] >= 4.5]))
n_gateb_m45_pass = int(gate_b_detail[
    (gate_b_detail["is_gate_b_pass"] == True) & (gate_b_detail["magnitude"] >= 4.5)
].shape[0])

print(f"  Paired (all mags):          {n_paired_all}")
print(f"  Paired (M>=4.5):            {n_paired_m45}")
print(f"  Gate B input (all mags):    {n_gateb_input}")
print(f"  Gate B input (M>=4.5):      {n_gateb_m45_input}")
print(f"  Gate B PASS (all mags):     {n_gateb_pass}")
print(f"  Gate B PASS (M>=4.5):       {n_gateb_m45_pass}")

print(f"\n  GateB PASS / Paired(M>=4.5):  {n_gateb_pass}/{n_paired_m45} = {n_gateb_pass/n_paired_m45*100:.1f}%")
print(f"  GateB PASS(M>=4.5) / Paired(M>=4.5):  {n_gateb_m45_pass}/{n_paired_m45} = {n_gateb_m45_pass/n_paired_m45*100:.1f}%")
print(f"  GateB PASS / Paired(all):    {n_gateb_pass}/{n_paired_all} = {n_gateb_pass/n_paired_all*100:.1f}%")

# ============================================================
# 2. MAGNITUDE DISTRIBUTION
# ============================================================
print("\n--- 2. Magnitude Distribution of Gate B Events ---")

for label, df in [("Gate B Input (all)", gate_b_detail),
                   ("Gate B PASS", gate_b_detail[gate_b_detail["is_gate_b_pass"] == True])]:
    print(f"\n  {label}:")
    for threshold in [4.0, 4.3, 4.5, 4.7, 5.0, 5.5]:
        n = int(len(df[df["magnitude"] >= threshold]))
        print(f"    M>={threshold:<4}: {n}")

# ============================================================
# 3. EVENT_ID OVERLAP
# ============================================================
print("\n--- 3. Event-ID Overlap Between Paired and Gate B ---")

paired_event_ids = set(paired_all["event_idx"])
gateb_event_ids = set(gate_b_detail["event_idx"])

in_both = paired_event_ids & gateb_event_ids
only_paired = paired_event_ids - gateb_event_ids
only_gateb = gateb_event_ids - paired_event_ids

print(f"  Paired event_ids:           {len(paired_event_ids)}")
print(f"  Gate B event_ids:           {len(gateb_event_ids)}")
print(f"  In both:                    {len(in_both)}")
print(f"  Only in paired:             {len(only_paired)}")
print(f"  Only in Gate B:             {len(only_gateb)}")

if only_gateb:
    print(f"\n  *** {len(only_gateb)} events in Gate B but NOT in paired! ***")
    suspicious = gate_b_detail[gate_b_detail["event_idx"].isin(only_gateb)]
    print(suspicious[["event_idx", "event_date", "magnitude", "is_gate_b_pass"]].to_string())

# ============================================================
# 4. EVENT DUPLICATION CHECK
# ============================================================
print("\n--- 4. Event Duplication Check ---")

gb_idx_counts = gate_b_detail["event_idx"].value_counts()
dup_idxs = gb_idx_counts[gb_idx_counts > 1]
print(f"  Duplicated event_idx in Gate B: {len(dup_idxs)}")
if len(dup_idxs) > 0:
    print(f"  Duplicated rows: {int(dup_idxs.sum() - len(dup_idxs))} extra")
    for idx, cnt in dup_idxs.head(10).items():
        rows = gate_b_detail[gate_b_detail["event_idx"] == idx]
        print(f"    event_idx={idx}: appears {cnt}x, mags={list(rows['magnitude'].values)}, pass={list(rows['is_gate_b_pass'].values)}")

paired_idx_counts = paired_all["event_idx"].value_counts()
paired_dup = paired_idx_counts[paired_idx_counts > 1]
print(f"  Duplicated event_idx in Paired: {len(paired_dup)}")
if len(paired_dup) > 0:
    print(f"  Duplicated rows: {int(paired_dup.sum() - len(paired_dup))} extra")

# ============================================================
# 5. GATE B PASS BY MAGNITUDE BUCKETS
# ============================================================
print("\n--- 5. Gate B PASS Rate by Magnitude Bucket ---")

buckets = [(4.0, 4.4), (4.5, 4.9), (5.0, 5.4), (5.5, 6.0), (6.0, 9.0)]
for lo, hi in buckets:
    sub = gate_b_detail[(gate_b_detail["magnitude"] >= lo) & (gate_b_detail["magnitude"] < hi)]
    if len(sub) > 0:
        passed = int(sub["is_gate_b_pass"].sum())
        print(f"  M[{lo}-{hi}):  {passed}/{len(sub)} = {passed/len(sub)*100:.1f}%")

# ============================================================
# 6. YEARLY BREAKDOWN
# ============================================================
print("\n--- 6. Yearly Comparison (Gate B PASS / Paired M>=4.5) ---")

paired_m45_by_year = paired_m45.groupby("year").size()
gateb_pass_all = gate_b_detail[gate_b_detail["is_gate_b_pass"] == True]
gateb_pass_by_year = gateb_pass_all.groupby("year").size()
gateb_m45_pass_by_year = gateb_pass_all[gateb_pass_all["magnitude"] >= 4.5].groupby("year").size()

print(f"  {'Year':<6} {'PairedM45':<12} {'GB_PASS':<10} {'GB/M45':<10} {'GB_PASS(M45)':<14} {'GB_M45/M45':<10}")
for year in sorted(set(list(paired_m45_by_year.index) + list(gateb_pass_by_year.index))):
    p = int(paired_m45_by_year.get(year, 0))
    g = int(gateb_pass_by_year.get(year, 0))
    gm = int(gateb_m45_pass_by_year.get(year, 0))
    r = f"{g/p*100:.1f}%" if p > 0 else "N/A"
    rm = f"{gm/p*100:.1f}%" if p > 0 else "N/A"
    print(f"  {year:<6} {p:<12} {g:<10} {r:<10} {gm:<14} {rm:<10}")

# ============================================================
# 7. CONCLUSION
# ============================================================
print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)

if n_gateb_pass <= n_paired_m45:
    print("  [PASS] Gate B PASS <= Paired (M>=4.5): No anomaly")
else:
    print(f"  [FAIL] Gate B PASS ({n_gateb_pass}) > Paired M>=4.5 ({n_paired_m45})")

if n_gateb_m45_pass <= n_paired_m45:
    print("  [PASS] Gate B PASS (M>=4.5) <= Paired (M>=4.5): No anomaly when magnitude-matched")
else:
    print(f"  [FAIL] Gate B PASS (M>=4.5) ({n_gateb_m45_pass}) > Paired M>=4.5 ({n_paired_m45})")

if len(only_gateb) > 0:
    print(f"  [FAIL] {len(only_gateb)} event_ids in Gate B but not in Paired: DATA INTEGRITY ISSUE")
if len(dup_idxs) > 0:
    print(f"  [FAIL] {len(dup_idxs)} event_ids duplicated in Gate B: DUPLICATION ISSUE")
if n_gateb_pass <= n_paired_all:
    print("  [PASS] Gate B PASS <= Paired (all magnitudes): No anomaly when all magnitudes considered")

# Determine root cause
print("\n  ROOT CAUSE DIAGNOSIS:")
if n_gateb_pass > n_paired_m45 and n_gateb_pass <= n_paired_all:
    print("  >> Scenario A (UNIT MISMATCH)")
    print(f"     Gate B PASS counts all magnitudes: {n_gateb_pass}")
    print(f"     Pairing denominator used M>=4.5:   {n_paired_m45}")
    print(f"     When both use same basis (M>=4.5):  {n_gateb_m45_pass} <= {n_paired_m45}")
elif n_gateb_pass > n_paired_all:
    print("  >> Scenario B (EVENT DUPLICATION) or DATA INTEGRITY ISSUE")
else:
    print("  >> Anomaly fully resolved")

print(f"\n  CORRECTED GATE B PASS RATES:")
print(f"    Original (wrong):  {n_gateb_pass}/{n_paired_m45} = {n_gateb_pass/n_paired_m45*100:.1f}%  [unit mismatch]")
print(f"    Corrected (same):  {n_gateb_pass}/{n_paired_all} = {n_gateb_pass/n_paired_all*100:.1f}%  [all mags / all mags]")
print(f"    Strict (M>=4.5):   {n_gateb_m45_pass}/{n_paired_m45} = {n_gateb_m45_pass/n_paired_m45*100:.1f}%  [M>=4.5 only]")
