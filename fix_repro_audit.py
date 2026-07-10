"""Fix reproducibility audit — correct source files."""
import json, datetime, pandas as pd
from pathlib import Path
DBG = Path('D:/multi/scalogramv3/debug')

checks = []
def verify(name, actual, expected, tolerance=None):
    try:
        v = float(actual)
        e = float(expected)
        passed = abs(v - e) <= (tolerance or 1e-6)
    except Exception:
        passed = str(actual) == str(expected)
    checks.append({'metric': name, 'expected': expected, 'actual': actual,
                   'pass': passed})
    sym = '✓' if passed else '✗'
    print(f'  {sym} {name:<48} expected={expected}  actual={actual}')

# P3 rho — from MASTER_RESEARCH_STATUS
d = json.load(open(DBG/'MASTER_RESEARCH_STATUS.json'))
verify('P3 Spearman rho', d['key_results']['spearman_rho'], -0.134, 0.01)

# AZ1 MCE
d = json.load(open(DBG/'az1_results.json'))
verify('AZ1 MCE (full network)', d['MCE'], 65.02, 0.1)

# AZ2 prior effect
d = json.load(open(DBG/'az2_results.json'))
verify('AZ2 Prior effect %', d['prior_effect_pct'], 20.16, 0.5)

# AZ4 information gain
d = json.load(open(DBG/'az4_results.json'))
verify('AZ4 Information gain (bits)', d['information_gain_vs_zero'], 0.378, 0.01)

# BSE2 MCE
d = json.load(open(DBG/'bse2_results.json'))
verify('BSE2 MCE (Top-4 rank)', d['best_mce'], 27.45, 0.1)

# AZ8Rb binomial p — from az8_validation_complete
d = json.load(open(DBG/'az8_validation_complete.json'))
verify('AZ8Rb binomial p', d['AZ8Rb']['binomial_p'], 0.0124, 0.005)

# AZ8Rc hierarchical bootstrap CI lower
verify('AZ8Rc boot CI lower', d['AZ8Rc']['ci95'][0], 0.052, 0.01)

# AZ17 Path B beta (db→spread)
d = json.load(open(DBG/'az17_psem_results.json'))
verify('AZ17 Path B β (db→spread)', d['PATH_B_db_spread_BETA'], 0.1228, 0.01)

# AZ17 Path C beta (spread→R)
verify('AZ17 Path C β (spread→R)', d['PATH_C_spread_R_BETA'], -0.9911, 0.01)

# AZ15 shallow t-test p
d2 = json.load(open(DBG/'az14_az15_results.json'))
verify('AZ15 shallow t-test p', d2['AZ15']['shallow_ttest_p'], 0.0009, 0.001)

n_pass = sum(1 for c in checks if c['pass'])
print(f'\n  Reproducibility: {n_pass}/{len(checks)} checks passed')

pd.DataFrame(checks).to_csv(DBG/'reproducibility_audit.csv', index=False)
print('  Saved: reproducibility_audit.csv')

# Update master status
status = json.load(open(DBG/'MASTER_STATUS_FINAL_V3.json'))
status['REPRODUCIBILITY'] = f'{n_pass}/{len(checks)}'
status['REPRODUCIBILITY_DETAILS'] = [
    f'{"PASS" if c["pass"] else "FAIL"}: {c["metric"]}' for c in checks]
json.dump(status, open(DBG/'MASTER_STATUS_FINAL_V3.json','w'), indent=2)
print('  Saved: MASTER_STATUS_FINAL_V3.json')
