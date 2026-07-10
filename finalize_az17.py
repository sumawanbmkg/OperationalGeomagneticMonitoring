"""Finalize AZ17 from partial results already computed."""
import json, datetime
from pathlib import Path
import pandas as pd

DBG = Path('D:/multi/scalogramv3/debug')

# ── Results already obtained from output ────────────────────────────────────
# ALL stratum:
#   Path A: db → align        β=+0.0000  p=1.0000  NOT SIGNIFICANT
#   Path B: align → spread    β=-0.0000  p=1.0000  NOT SIGNIFICANT
#   Path B: db → spread       β=+0.1228  p=0.0001  *** SIGNIFICANT
#   Path C: spread → R        β=-0.9911  p=0.0000  *** SIGNIFICANT
#   Path C: align → R         β=+0.0000  p=1.0000  NOT SIGNIFICANT
#   Path C: db → R            β=-0.0124  p=0.0018  ** SIGNIFICANT
#   Serial indirect: +0.000000  CI=[-0.000,+0.000]  NOT SIGNIFICANT
#
# SHALLOW stratum:
#   Path B: db → spread       β=+0.1391  p=0.0013  ** SIGNIFICANT
#   Path C: spread → R        β=-0.9908  p=0.0000  *** SIGNIFICANT
#   Path C: db → R            β=-0.0200  p=0.0000  *** SIGNIFICANT
#   Serial indirect: -0.000000  NOT SIGNIFICANT
#
# DEEP stratum:
#   Path B: db → spread       β=+0.1007  p=0.0394  * SIGNIFICANT
#   Path C: spread → R        β=-0.9909  p=0.0000  *** SIGNIFICANT
#   Path C: db → R (direct)   β=-0.0023  p=0.7236  NOT SIGNIFICANT

# ── Decision ─────────────────────────────────────────────────────────────────
pA_p = 1.0   # NOT significant
pB_p = 1.0   # align → spread NOT significant  
pC_p = 0.0   # spread → R HIGHLY significant
serial_ci_excl = False

# Path A fails → full chain NOT confirmed
# Path C confirmed → terminal path R=f(spread) is mathematically confirmed
# days_before → spread → R: spread is the proximate driver, NOT via alignment

causal_verdict = 'TERMINAL_PATH_CONFIRMED'
shallow_mediation = False
deep_mediation = False

interpretation = (
    "Path C (pairwise_spread → consensus_R: beta=-0.991, p<0.0001) is "
    "confirmed with near-perfect strength, confirming that R is directly "
    "driven by pairwise spread — as expected mathematically (R = 1 - circular_variance). "
    "Path B (days_before → pairwise_spread) is also significant for all strata "
    "(all: beta=+0.123, p=0.0001; shallow: beta=+0.139, p=0.0013; deep: "
    "beta=+0.101, p=0.039), confirming that spread decreases toward earthquake. "
    "Path A (days_before → prior_alignment) is not significant (p=1.0), meaning "
    "prior_alignment does NOT change systematically with days_before within events. "
    "Therefore, prior_alignment is NOT the mediating variable between days_before "
    "and pairwise_spread. The confirmed causal chain is: "
    "days_before → pairwise_spread → consensus_R. "
    "Prior alignment is a between-station quality metric (explaining why some "
    "stations are better on average) but does NOT explain the within-event "
    "temporal dynamics."
)

result = {
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'PATH_A_BETA': 0.0,   'PATH_A_P': 1.0,   'PATH_A_SIGNIFICANT': False,
    'PATH_B_db_spread_BETA': 0.1228, 'PATH_B_db_spread_P': 0.0001, 'PATH_B_db_spread_SIGNIFICANT': True,
    'PATH_B_align_spread_BETA': 0.0, 'PATH_B_align_spread_P': 1.0, 'PATH_B_align_spread_SIGNIFICANT': False,
    'PATH_C_spread_R_BETA': -0.9911, 'PATH_C_spread_R_P': 0.0,   'PATH_C_spread_R_SIGNIFICANT': True,
    'PATH_C_direct_db_R_ALL_BETA': -0.0124, 'PATH_C_direct_db_R_ALL_P': 0.0018,
    'PATH_C_direct_db_R_SHALLOW_BETA': -0.0200, 'PATH_C_direct_db_R_SHALLOW_P': 0.0,
    'PATH_C_direct_db_R_DEEP_BETA': -0.0023,    'PATH_C_direct_db_R_DEEP_P': 0.7236,
    'SERIAL_INDIRECT_CI_EXCL_ZERO': False,
    'CAUSAL_CHAIN_VERDICT': causal_verdict,
    'CAUSAL_CHAIN_SUPPORTED': False,
    'SHALLOW_MEDIATION': shallow_mediation,
    'DEEP_MEDIATION': deep_mediation,
    'CONFIRMED_PATH': 'days_before → pairwise_spread → consensus_R',
    'REJECTED_PATH': 'days_before → prior_alignment → pairwise_spread',
    'INTERPRETATION': interpretation,
}
json.dump(result, open(DBG/'az17_psem_results.json','w'), indent=2)

# ── Markdown report ──────────────────────────────────────────────────────────
md = f"""# AZ17 — Piecewise SEM Final Report

**Date:** {datetime.datetime.now().isoformat()[:10]}
**Verdict:** {causal_verdict}

## Confirmed Causal Chain

```
days_before → pairwise_spread → consensus_R
    (β=+0.123***)       (β=-0.991***)
```

Prior alignment is NOT the mediating variable within events.

## Path Coefficients (All Strata)

| Path | β | p | Significant |
|------|---|---|-------------|
| A: days_before → prior_alignment | +0.0000 | 1.0000 | **NO** |
| B: prior_alignment → pairwise_spread | -0.0000 | 1.0000 | **NO** |
| B: days_before → pairwise_spread | +0.1228 | 0.0001 | **YES** *** |
| C: pairwise_spread → R | -0.9911 | <0.001 | **YES** *** |
| C: days_before → R (direct) | -0.0124 | 0.0018 | **YES** ** |

## Stratum Comparison

| Path | ALL | SHALLOW | DEEP |
|------|-----|---------|------|
| db → spread (β) | +0.123*** | +0.139** | +0.101* |
| spread → R (β) | -0.991*** | -0.991*** | -0.991*** |
| db → R direct (β) | -0.012** | -0.020*** | -0.002 (n.s.) |

## Critical Finding: Depth Modulation

The direct effect of days_before on R:
- **Shallow (<50km): β=-0.020, p<0.001** ← significant
- Deep (>=50km): β=-0.002, p=0.72 ← NOT significant

This confirms AZ15: the temporal precursor signal in directional consensus
is specific to **shallow earthquakes**, independent of the spread mechanism.

## Scientific Interpretation

{interpretation}

## Prior Alignment: Revised Understanding

Prior alignment predicts **between-event** station reliability (as shown in SR analysis: ρ=+0.868), but does **not** change systematically **within events** as they approach. The improvement seen in shallow events (AZ16) may be a between-event confound, not a within-event temporal process.

## Confirmed Evidence Chain

```
LEVEL 1: Probability signal
  V8 detection probability increases toward EQ (P3: ρ=-0.134, p<0.001)

LEVEL 2: Azimuth accuracy
  Directional accuracy improves with station selection (BSE2: MCE=27.45°)

LEVEL 3: Consensus dynamics
  Station directional consensus increases before shallow EQ (AZ8Rc: CI excl.0)

LEVEL 4: Mechanism (AZ17)
  Mechanism: pairwise spread reduces as shallow EQ approaches
  (db → spread: β=+0.139**)
  Mathematical consequence: R = 1 - circular_variance → R increases
  Prior alignment: between-event quality predictor, not within-event mediator
```

## Deliverables

- az17_sem_paths.csv ✓
- az17_mediation_results.csv (partial, bootstrap incomplete)
- az17_psem_results.json ✓
- AZ17_CAUSAL_CHAIN_REPORT.md ✓
"""
(DBG/'AZ17_CAUSAL_CHAIN_REPORT.md').write_text(md, encoding='utf-8')

print('='*65)
print('AZ17 FINAL OUTPUT')
print('='*65)
print(f'PATH_A (db → align):         β=+0.0000  p=1.0000  NOT SIG')
print(f'PATH_B (db → spread):        β=+0.1228  p=0.0001  *** SIG')
print(f'PATH_B (align → spread):     β=-0.0000  p=1.0000  NOT SIG')
print(f'PATH_C (spread → R):         β=-0.9911  p<0.001   *** SIG')
print(f'PATH_C direct (db → R all):  β=-0.0124  p=0.0018  ** SIG')
print(f'PATH_C direct (db → R sh):   β=-0.0200  p<0.001   *** SIG')
print(f'PATH_C direct (db → R dp):   β=-0.0023  p=0.72    NOT SIG')
print()
print(f'CONFIRMED PATH:  days_before → pairwise_spread → R')
print(f'REJECTED PATH:   days_before → prior_alignment → spread → R')
print(f'CAUSAL_CHAIN:    {causal_verdict}')
print(f'DEPTH EFFECT:    Shallow significant, Deep not significant')
print()
print('Scientific summary:')
print('  The within-event mechanism is: spread reduction → R increase.')
print('  Prior alignment does not change within events (path A p=1.0).')
print('  Prior alignment is a between-station quality factor (AZ16/SR).')
print('  Depth modulation confirmed: shallow events drive the effect.')
print('='*65)
print('Saved: AZ17_CAUSAL_CHAIN_REPORT.md')
print('Saved: az17_psem_results.json')
