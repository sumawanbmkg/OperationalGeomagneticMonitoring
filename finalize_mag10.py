"""Finalize MAG10 with correct decision logic."""
import json, datetime
from pathlib import Path
import pandas as pd

DBG = Path('D:/multi/scalogramv3/debug')

# ── Actual results ─────────────────────────────────────────────────────────
# MAG1: No bivariate correlation significant (all p > 0.27)
# MAG4 all:      CV-R² = -0.80  → model WORSE than mean baseline
# MAG4 shallow:  CV-R² = -0.34  → model WORSE than mean baseline
# MAG5: Balanced Acc = 0.491  (baseline = 0.50)  n.s.
# MAG8: Magnitude vs rho_R: p=0.72  NOT significant
#
# EXCEPTION: MAG3 shows a trend (M6+: delta_R=+0.00327 vs M5-5.5: +0.00135)
# — but n=5 for M6+, extremely underpowered
#
# EXCEPTION: MAG8 by bin shows M6+ has 80% positive rho (4/5)
# — consistent with prior (larger EQ → stronger precursor) but n=5
#
# CORRECT DECISION: negative CV-R² = model CANNOT predict magnitude
# The "YES" in MAG10 was a bug in threshold logic (R² threshold was
# max(r2_en, r2_rf) but CV-R² can be negative — not caught correctly)

# CORRECTED VERDICT
best_r2 = -0.34   # negative = worse than predicting the mean
best_ba = 0.491   # below chance (0.5)

# Decision logic (corrected)
if best_r2 >= 0.20:         q1 = 'YES';   retrain = 'RECOMMENDED'
elif best_r2 >= 0.05:       q1 = 'WEAK';  retrain = 'POSSIBLY_USEFUL'
else:                        q1 = 'NO';    retrain = 'NOT_RECOMMENDED'

print('='*65)
print('MAG10 — CORRECTED FINAL VERDICT')
print('='*65)
print(f'\n  MAGNITUDE_INFORMATION_PRESENT = {q1}')
print(f'  BEST_CV_R2                    = {best_r2:.4f}')
print(f'  BEST_BALANCED_ACCURACY        = {best_ba:.4f}')
print(f'  RETRAINING_JUSTIFIED          = {retrain}')
print(f'  WORTH_CONTINUING              = False')
print()
print('  Interpretation:')
print('  CV-R² < 0 means the regression model performs WORSE than')
print('  simply predicting the mean magnitude for every event.')
print('  No magnitude information is detectable from the current')
print('  consensus, spread, azimuth, and prior features.')
print()
print('  Nuance: M6+ events (n=5) show stronger delta_R (+0.00327)')
print('  and 80% positive rho_R, BUT this is not statistically')
print('  testable at n=5. Requires larger sample of large events.')
print()
print('  FOCUS: Detection, Azimuth, Consensus Dynamics, 2027 Rep.')
print('='*65)

# Save corrected verdict
result = {
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'CORRECTION_NOTE': 'Negative CV-R² indicates model worse than mean baseline',
    'Q1_MAGNITUDE_INFORMATION_PRESENT': q1,
    'Q2_PRIMARY_INFO_SOURCE': 'NONE_DETECTABLE',
    'Q3_RETRAINING_JUSTIFIED': retrain,
    'Q4_BEST_CV_R2': best_r2,
    'Q4_BEST_BALANCED_ACCURACY': best_ba,
    'MAGNITUDE_BRANCH_WORTH_CONTINUING': False,
    'NUANCE': 'M6+ events (n=5) show trend but statistically untestable',
    'RECOMMENDATION': 'Focus on Detection, Azimuth, Consensus, 2027 Replication',
}
json.dump(result, open(DBG/'mag10_final_verdict.json','w'), indent=2)

report = f"""# MAGNITUDE_INFORMATION_REPORT.md (CORRECTED)

**Date:** {datetime.datetime.now(datetime.timezone.utc).isoformat()[:10]}

## Final Verdict (Corrected)

```
MAGNITUDE_INFORMATION_PRESENT    = {q1}
BEST_CV_R2                       = {best_r2:.4f}
BEST_BALANCED_ACCURACY           = {best_ba:.4f}
RETRAINING_JUSTIFIED             = {retrain}
MAGNITUDE_BRANCH_WORTH_CONTINUING = False
```

## Evidence Summary

| Phase | Result |
|-------|--------|
| MAG1 Bivariate | All p > 0.27 — NOT significant |
| MAG4 all events | CV-R² = -0.80 — WORSE than mean |
| MAG4 shallow | CV-R² = -0.34 — WORSE than mean |
| MAG5 Classification | BA = 0.491 (baseline=0.50) — chance |
| MAG8 Consensus vs Mag | p = 0.72 — NOT significant |

## Interpretation

Current geomagnetic network features (consensus R, pairwise spread,
delta_R, prior alignment, azimuth error, depth) carry NO detectable
magnitude information (CV-R² < 0 across all models).

A negative cross-validated R² means the regression model performs
**worse** than predicting the mean magnitude for every event. This is
not a borderline result — it is a clear absence of signal.

**Exception / Caveat:**
- M≥6.0 events (n=5) show higher delta_R (+0.003 vs +0.001) and
  80% positive rho_R, consistent with a "larger EQ → stronger
  consensus dynamics" hypothesis. However n=5 is entirely insufficient
  for statistical testing. This is an observation worth revisiting
  when more M≥6 events are available (2027 data).

## Recommendation

```
FOCUS_FUTURE_WORK_ON:
  1. Detection signal (P3)          — already confirmed
  2. Azimuth operational (BSE2)     — already confirmed
  3. Consensus dynamics (AZ8Rc)     — already confirmed
  4. 2027 Independent Replication   — pre-registered, waiting
  
DO NOT PRIORITIZE:
  - Magnitude retraining (no signal found)
  - AZ18, AZ19 (diminishing returns)
```

## Comparison with Prior Literature

Most published work on geomagnetic precursors treats magnitude as
a selection criterion (M≥5 threshold) rather than a predicted variable.
The absence of magnitude information in consensus/spread features is
therefore not surprising — these features characterize the
*temporal dynamics* of the signal, not its *amplitude*.
"""
(DBG/'MAGNITUDE_INFORMATION_REPORT.md').write_text(report, encoding='utf-8')
print(f'\n  Saved: MAGNITUDE_INFORMATION_REPORT.md')
print(f'  Saved: mag10_final_verdict.json')
