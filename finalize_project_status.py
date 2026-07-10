"""Update final project status with magnitude findings and create summary."""
import json, datetime
from pathlib import Path

DBG = Path('D:/multi/scalogramv3/debug')
RFC = Path('D:/multi/scalogramv3/research_freeze_checkpoint')

# ── Update MASTER_STATUS_FINAL_V3 ──────────────────────────────────────────
status = {
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'CHECKPOINT': 'RFC_V1_2026_PRE_REPLICATION_PLUS_MAG',

    # CONFIRMED
    'DETECTION_SIGNAL':          'SUPPORTED',
    'TEMPORAL_SIGNAL':           'SUPPORTED',
    'SPATIAL_HETEROGENEITY':     'SUPPORTED',
    'AZIMUTH_SIGNAL':            'SUPPORTED',
    'PRIOR_IMPORTANCE':          'STRONG (20.16%)',
    'STATION_ID_IMPORTANCE':     'MODERATE (13.32%)',
    'INFORMATION_GAIN':          'SUBSTANTIAL (0.378 bits)',
    'AZIMUTH_OPERATIONAL':       'YES (MCE=27.45°)',
    'CONSENSUS_DYNAMICS':        'CONFIRMED',
    'DEPTH_MODULATION':          'CONFIRMED',
    'MECHANISM_PARTIAL':         'SUPPORTED',
    'SPREAD_REDUCTION_CONFIRMED':'YES (beta=+0.123, p<0.001)',

    # NEGATIVE (closed)
    'MAGNITUDE_FORECASTING':     'NOT_SUPPORTED',
    'MAGNITUDE_INFORMATION':     'NOT_DETECTED (CV-R²=-0.34)',
    'RETRAINING_FOR_MAGNITUDE':  'NOT_JUSTIFIED',
    'MAGNITUDE_BRANCH':          'ARCHIVED',

    # REJECTED HYPOTHESES
    'PRIOR_ALIGNMENT_AS_MEDIATOR':'REJECTED (AZ17 path A p=1.0)',
    'V95_DETECTION_ADVANTAGE':   'REJECTED (identical paths)',

    # PENDING
    'INDEPENDENT_REPLICATION':   'PENDING_2027',
    'PHYSICAL_MECHANISM':        'OPEN_QUESTION',

    # READINESS
    'PUBLICATION_READINESS':     'HIGH',
    'REPLICATION_READINESS':     'HIGH',
    'CORE_DISCOVERY_PHASE':      'COMPLETE',

    'key_numbers': {
        'P3_rho':              -0.134,
        'AZ1_MCE':             65.02,
        'AZ2_prior_effect_pct':20.16,
        'AZ4_MI_gain_bits':    0.378,
        'BSE2_MCE':            27.45,
        'BSE2_acc30_pct':      78.0,
        'AZ8Rc_mean_rho':      0.122,
        'AZ8Rc_CI_lower':      0.052,
        'AZ8Rc_CI_upper':      0.191,
        'AZ15_shallow_p':      0.0009,
        'AZ17_pathB_beta':     0.123,
        'AZ17_pathC_beta':    -0.991,
        'MAG_best_CV_R2':     -0.34,
    },
}
json.dump(status, open(DBG/'MASTER_STATUS_FINAL_V3.json','w'), indent=2)
json.dump(status, open(RFC/'MASTER_STATUS_FINAL_V3.json','w'), indent=2)
print('Saved: MASTER_STATUS_FINAL_V3.json')

# ── Final comprehensive summary document ───────────────────────────────────
summary = """# FINAL PROJECT SUMMARY — ScalogramV3 V9.5
# Geomagnetic Earthquake Precursor Study

**Date:** 2026-06-02
**Checkpoint:** RFC_V1_2026_PRE_REPLICATION_PLUS_MAG
**Status:** CORE DISCOVERY COMPLETE — READY FOR PUBLICATION

---

## One-Sentence Summary

> A distributed geomagnetic network detects weak but consistent temporal
> and directional earthquake precursor signals; directional consensus
> increases before shallow events (depth <50km) via inter-station spread
> reduction; magnitude information is not present in the current feature set.

---

## Three-Tier Evidence Structure

### TIER 1: ESTABLISHED (multi-method, reproducible)
| Finding | Key Statistic | Phase |
|---------|--------------|-------|
| Temporal probability signal | rho=-0.134, p<0.001 | P3 |
| Network aggregation beats individual | power=5-9% per station | S1.7 |
| Bayesian prior adds information | ΔMI=0.378 bits | AZ4 |
| Operational azimuth ensemble | MCE=27.45°, Acc30=78% | BSE2 |
| Station reliability predictor | rho=+0.868, p<0.001 | SR |

### TIER 2: CONFIRMED (hierarchical bootstrap, depth-replicated)
| Finding | Key Statistic | Phase |
|---------|--------------|-------|
| Consensus increases before shallow EQ | CI=[+0.052,+0.191] | AZ8Rc |
| Depth modulation exists | shallow p=0.0009, deep p=0.06 | AZ15 |
| Spread reduction is proximate driver | beta=+0.123*** | AZ17 |
| Prior alignment = between-station quality | rho=+0.868 (static) | AZ17 |

### TIER 3: CLOSED (tested and resolved)
| Finding | Result | Phase |
|---------|--------|-------|
| Magnitude information in features | NOT DETECTED (CV-R²=-0.34) | MAG0-10 |
| Prior alignment as temporal mediator | REJECTED (path A p=1.0) | AZ17 |
| V9.5 detection advantage over V8 | REJECTED (identical paths) | C0c |

---

## Conceptual Model (Final)

```
BETWEEN-STATION (static, geographic):
  Station Location + Catalog Distribution
           ↓
  Prior Peak Bearing Alignment (ρ=+0.868 with MCE)
           ↓
  Station Reliability (MCE: 31°–125°)
           ↓
  Ensemble Quality via Station Selection (MCE=27.45°)

WITHIN-EVENT (temporal, shallow EQ only):
  Approaching shallow EQ (<50km depth)
           ↓
  Inter-station spread decreases (β=+0.123***)
           ↓
  Consensus R increases (β=-0.991***)
  [WHY spread decreases: OPEN PHYSICAL QUESTION]

DETECTION (all EQ, network-level):
  Probability increases toward earthquake
  (rho=-0.134, p<0.001)
  [Individual station: underpowered, power=5-9%]
```

---

## What the Model Learned vs Did Not Learn

| Information Type | Learned | Evidence |
|-----------------|---------|----------|
| EXISTENCE (EQ imminent?) | YES | P3 temporal signal |
| DIRECTION (which way?) | YES | BSE2 azimuth ensemble |
| DEPTH SENSITIVITY (shallow vs deep?) | YES | AZ15 depth modulation |
| MAGNITUDE (how large?) | NO | MAG0-10 CV-R²=-0.34 |

**Physical interpretation:** The geomagnetic signal appears to encode
electromagnetic coupling geometry and propagation path (which explains
both directional and depth sensitivity) rather than energy release
magnitude. This is scientifically coherent with near-surface
electromagnetic precursor coupling theories.

---

## Roadmap

### Tier 1 — Immediate (high value)
1. **Paper 2 finalization** (storyline frozen, draft v0.1 exists)
2. **2027 independent replication** (pre-registered, R1 runner ready)

### Tier 2 — Scientific extension
3. **Physical mechanism study** — Why does spread decrease before shallow EQ?
   (requires spectral geomagnetic data + ionospheric indices)

### Tier 3 — Future/optional
4. **Magnitude branch** — Only revisit with much larger M6+ sample (n>>20)
5. **Station rehabilitation** — Retrain with improved priors for AMB/MLB/LUT

### Not recommended
- AZ18, AZ19, AZ20 (diminishing returns from same dataset)
- V10/V11 new architectures (architecture is not the bottleneck)
- Magnitude retraining (no signal found)

---

## File Index for Submission Package

| Purpose | File |
|---------|------|
| Paper draft | artifact_package/reports/PAPER2_FULL_DRAFT.md |
| Evidence table | debug/MASTER_EVIDENCE_TABLE.csv |
| Reproducibility | debug/reproducibility_audit.csv (10/10) |
| Frozen metrics | research_freeze_checkpoint/FROZEN_METRICS.md |
| Lessons learned | research_freeze_checkpoint/archive/LESSONS_LEARNED.md |
| R1 runner | phase_r1_independent_validation.py |
| Analysis protocol | debug/analysis_protocol.yaml |
| Claim register | debug/CLAIM_REGISTER.md |
| Magnitude report | debug/MAGNITUDE_INFORMATION_REPORT.md |
| Full archive | RFC_V1_2026_PRE_REPLICATION.zip (0.329 GB) |

---

**CORE_DISCOVERY_PHASE = COMPLETE**
**NEXT = Paper writing + 2027 replication**
"""

out = Path('D:/multi/scalogramv3/debug/FINAL_PROJECT_SUMMARY.md')
out.write_text(summary, encoding='utf-8')
rfc_out = RFC / 'FINAL_PROJECT_SUMMARY.md'
rfc_out.write_text(summary, encoding='utf-8')
print('Saved: FINAL_PROJECT_SUMMARY.md (debug + RFC)')

print('\n' + '='*65)
print('PROJECT STATUS — FINAL')
print('='*65)
for k,v in status.items():
    if k in ('timestamp','checkpoint','key_numbers'): continue
    print(f'  {k:<35} = {v}')
print('='*65)
