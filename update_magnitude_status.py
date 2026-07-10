"""
Update magnitude branch status from ARCHIVED to SUSPENDED_PENDING_BETTER_DATA
Epistemically correct: NOT_DETECTED ≠ DOES_NOT_EXIST
"""
import json, datetime
from pathlib import Path

DBG = Path('D:/multi/scalogramv3/debug')
RFC = Path('D:/multi/scalogramv3/research_freeze_checkpoint')

# ── Corrected magnitude status ─────────────────────────────────────────────
MAG_STATUS = {
    'MAGNITUDE_SIGNAL_STATUS':            'UNRESOLVED',
    'MAGNITUDE_INFORMATION_DETECTED':     'NOT_DETECTED',
    'MAGNITUDE_INFORMATION_ABSENT':       'NOT_PROVEN',

    'reason_unresolved': (
        'Two independent tests (MAG0-10 feature-based, MAG11R residual-based) '
        'failed to detect magnitude information. However, both tests are limited '
        'by: (1) scalogram variance ≠ physical ULF energy, (2) n(M6+)=5 '
        'insufficient for reliable ML evaluation, (3) missing raw magnetometer '
        'waveforms for proper ULF band-filtering. The correct interpretation is '
        'NOT_DETECTED in current representation, not DOES_NOT_EXIST.'
    ),

    'what_was_actually_tested': (
        'MAG0-10: Can consensus/spread/azimuth/prior features predict Mw? → NO\n'
        'MAG11R:  Can variance(scalogram_tensor) - storm_model predict Mw? → NO\n'
        'NOT tested: Can band-limited ULF physical energy (0.001-0.1 Hz) '
        'predict Mw after Kp/Dst/AE/SYM-H residualization?'
    ),

    'swa_r2_interpretation': (
        'SWA CV-R² = -1.68 does NOT prove geomagnetic energy is unpredictable. '
        'It proves that variance(scalogram_tensor) is a poor proxy for ULF energy. '
        'The space weather model failed on the proxy, not on physical ULF fields.'
    ),

    'branch_status':             'SUSPENDED',
    'suspend_reason':            'INSUFFICIENT_DATA_AND_WRONG_FEATURE_TYPE',
    'reopen_conditions': [
        'Access to raw magnetometer waveforms (not scalogram variance)',
        'Proper ULF band-pass filtering (0.001-0.01, 0.01-0.05, 0.05-0.1 Hz)',
        'Full space weather suite: Kp + Dst + AE + SYM-H + F10.7',
        'Multi-year M6+ catalog: target n(M6+) >= 50',
        'PRO-ECV with adequate statistical power',
    ],
    'reopen_priority':           'LOW (after 2027 replication and Paper 2)',

    'paper2_treatment': (
        'Exclude from main claims. Include as negative result with correct framing: '
        '"No magnitude-related information was detectable in the current feature '
        'representation (scalogram-derived consensus/spread metrics). This finding '
        'reflects limitations of the proxy representation and sample size rather '
        'than definitively establishing the absence of electromagnetic-magnitude '
        'relationships."'
    ),
}

# ── Update master status ───────────────────────────────────────────────────
for path in [DBG/'MASTER_STATUS_FINAL_V3.json', RFC/'MASTER_STATUS_FINAL_V3.json']:
    try:
        status = json.load(open(path))
        # Replace ARCHIVED/NOT_SUPPORTED with SUSPENDED/UNRESOLVED
        status['MAGNITUDE_BRANCH']        = 'SUSPENDED_PENDING_BETTER_DATA'
        status['MAGNITUDE_FORECASTING']   = 'NOT_DETECTED_UNRESOLVED'
        status['MAGNITUDE_INFORMATION']   = 'NOT_DETECTED (proxy limitation + n=5 M6+)'
        status['MAGNITUDE_EPISTEMICS']    = 'NOT_DETECTED ≠ DOES_NOT_EXIST'
        status['MAGNITUDE_DETAIL']        = MAG_STATUS
        status['timestamp']               = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        json.dump(status, open(path,'w'), indent=2)
        print(f'Updated: {path.name}')
    except Exception as e:
        print(f'Could not update {path.name}: {e}')

# ── Write dedicated magnitude report ──────────────────────────────────────
report = f"""# MAGNITUDE_BRANCH_FINAL_STATUS.md

**Date:** {datetime.datetime.now(datetime.timezone.utc).isoformat()[:10]}

## Epistemically Correct Status

```
MAGNITUDE_SIGNAL_STATUS         = UNRESOLVED
MAGNITUDE_INFORMATION_DETECTED  = NOT_DETECTED
MAGNITUDE_INFORMATION_ABSENT    = NOT_PROVEN
BRANCH_STATUS                   = SUSPENDED_PENDING_BETTER_DATA
```

## Critical Distinction

> **NOT_DETECTED ≠ DOES_NOT_EXIST**

What was proven: No magnitude signal detectable in current
feature representations under current experimental conditions.

What was NOT proven: Absence of any electromagnetic-magnitude
relationship in nature.

## What Was Actually Tested

| Test | Feature | Result |
|------|---------|--------|
| MAG0-10 | Consensus/spread/azimuth features | CV-R²=-0.34 |
| MAG11R | variance(scalogram_tensor) - storm_model | CV-R²=-0.13 |
| NOT TESTED | Physical ULF energy (band-filtered raw magnetometer) | Unknown |

## Why Current Tests Were Inconclusive

### Problem 1: Wrong Physical Proxy
`variance(scalogram_tensor)` ≠ ULF electromagnetic energy

What the literature tests (Hayakawa, Molchanov, Schekotov):
```
E_ULF = ∫|B(f)|² df   over 0.001-0.1 Hz bands
```
What we computed:
```
E_proxy = variance(CWT_coefficients)
```
These are mathematically different quantities.

### Problem 2: Severely Underpowered for M6+
n(M6+) = 5 events. Even a perfect model would have
confidence intervals spanning the entire ROC space.
Minimum required: n(M6+) ≥ 30 for meaningful evaluation.

### Problem 3: SWA Negative Result is Evidence of Proxy Failure
SWA CV-R² = -1.68 means the storm model cannot predict
scalogram variance — expected if the proxy is physically weak.
This is evidence against the proxy, not against ULF-magnitude coupling.

## Conditions to Reopen Investigation

1. Raw magnetometer waveforms (1-second or higher sampling)
2. ULF band-pass filtering: 0.001-0.01 Hz, 0.01-0.05 Hz, 0.05-0.1 Hz
3. Full space weather residualization: Kp + Dst + AE + SYM-H + F10.7
4. Multi-year catalog with n(M6+) ≥ 50
5. PRO-ECV with ≥10 test folds

## Treatment in Paper 2

Include as negative result with correct framing:

> "No magnitude-related information was detectable in the consensus,
> spread, and scalogram-derived features examined in this study
> (PRO-ECV R² = −0.13; M6+ AUC = 0.33). This finding reflects
> limitations of the current feature representation (scalogram
> variance as ULF energy proxy) and insufficient sample size for
> large-magnitude events (n = 5 for M≥6), rather than definitively
> establishing the absence of electromagnetic-magnitude relationships."

## Current Hierarchy of Evidence

```
DETECTION_SIGNAL    (P3)         ████████████ STRONG
AZIMUTH_ACCURACY    (BSE2)       ████████████ STRONG
CONSENSUS_DYNAMICS  (AZ8Rc)      ████████████ STRONG
DEPTH_MODULATION    (AZ15)       ████████████ STRONG
SPREAD_MECHANISM    (AZ17)       ████████       MODERATE
MAGNITUDE_SIGNAL    (MAG0-11R)   ░░░░░░░░       UNRESOLVED
```

Magnitude is not a failed branch. It is an untested branch
in the correct physical sense.
"""

(DBG/'MAGNITUDE_BRANCH_FINAL_STATUS.md').write_text(report, encoding='utf-8')
(RFC/'MAGNITUDE_BRANCH_FINAL_STATUS.md').write_text(report, encoding='utf-8')
print('Saved: MAGNITUDE_BRANCH_FINAL_STATUS.md')

# ── Update CLAIM_REGISTER: add magnitude negative result ──────────────────
print('\nClaim register update: adding correct magnitude claim...')
claim_path = DBG/'CLAIM_REGISTER.md'
if claim_path.exists():
    content = claim_path.read_text(encoding='utf-8')
    if 'NOT_DETECTED' not in content:
        addendum = """

---

## Magnitude Branch Addendum (Added 2026-06-02)

### NOT_PROVEN_ABSENT (correct status)

| Claim | Status | Reason |
|-------|--------|--------|
| Magnitude info absent in geomagnetic data | NOT_PROVEN | Wrong proxy + n=5 M6+ |
| Magnitude info detectable in current features | NOT_DETECTED | MAG0-10 CV-R²=-0.34, MAG11R CV-R²=-0.13 |

**Epistemically correct statement:**
> "No magnitude signal was detectable in the scalogram-derived feature
> representations tested. This does not prove the absence of any
> electromagnetic-magnitude relationship."
"""
        claim_path.write_text(content + addendum, encoding='utf-8')
        print('  Updated: CLAIM_REGISTER.md')

print('\n' + '='*65)
print('MAGNITUDE STATUS — UPDATED')
print('='*65)
print('  OLD: ARCHIVED / NOT_SUPPORTED')
print('  NEW: SUSPENDED_PENDING_BETTER_DATA / UNRESOLVED')
print()
print('  NOT_DETECTED ≠ DOES_NOT_EXIST')
print()
print('  Bottlenecks identified:')
print('    1. scalogram variance ≠ physical ULF energy')
print('    2. n(M6+) = 5 (severely underpowered)')
print('    3. Missing raw magnetometer + full SW suite')
print()
print('  Paper 2 treatment:')
print('    Include as negative result with correct framing')
print('    Do NOT claim magnitude information is absent')
print('='*65)
