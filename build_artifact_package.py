# -*- coding: utf-8 -*-
"""
Build Reproducibility Artifact Package
=======================================
Bundles all key files, computes SHA256 manifests,
and generates supplementary material index.
"""

import json, hashlib, datetime, shutil
from pathlib import Path

BASE  = Path('D:/multi/scalogramv3')
DBG   = BASE / 'debug'
PKG   = BASE / 'artifact_package'

# Sub-directories
for d in ['models','manifests','analysis','figures','tables','reports','scripts']:
    (PKG / d).mkdir(parents=True, exist_ok=True)

def sha256(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''): h.update(chunk)
    return h.hexdigest()

def copy_with_manifest(src, dst, label):
    src = Path(src); dst = Path(dst)
    if src.exists():
        shutil.copy2(src, dst)
        return {'label':label,'source':str(src),'dest':str(dst),
                'sha256':sha256(src),'size_kb':round(src.stat().st_size/1024,2)}
    return {'label':label,'source':str(src),'status':'NOT_FOUND'}

manifest = []

# Models
manifest.append(copy_with_manifest(
    BASE/'Bayesian'/'v9_5_best.pth', PKG/'models'/'v9_5_best.pth', 'V9.5 champion checkpoint'))
manifest.append(copy_with_manifest(
    BASE/'checkpoints'/'best_entropy.pth', PKG/'models'/'best_entropy_v8.pth', 'V8 best_entropy checkpoint'))

# Analysis results
for fname, label in [
    ('az1_results.json',           'AZ1: Circular error analysis'),
    ('az2_results.json',           'AZ2: Prior ablation'),
    ('az3_results.json',           'AZ3: Station-ID ablation'),
    ('az4_results.json',           'AZ4: Information gain'),
    ('az5_results.json',           'AZ5: Spatial consistency'),
    ('az8_validation_complete.json','AZ8Rb+Rc: Consensus validation'),
    ('az14_az15_results.json',     'AZ14+AZ15: Mechanism+Depth'),
    ('az17_psem_results.json',     'AZ17: Piecewise SEM'),
    ('bse2_results.json',          'BSE2: Operational ensemble'),
    ('sr_bse_results.json',        'SR: Station reliability'),
    ('s17_power_analysis_verdict.json', 'S1.7: Power analysis'),
    ('MASTER_EVIDENCE_TABLE.csv',  'Master evidence table'),
    ('reproducibility_audit.csv',  'Reproducibility audit (10/10)'),
    ('MASTER_STATUS_FINAL_V3.json','Final project status'),
    ('analysis_protocol.yaml',     'R0 frozen analysis protocol'),
    ('R1_2027_PREREGISTRATION.md', 'R1 pre-registration'),
]:
    manifest.append(copy_with_manifest(DBG/fname, PKG/'analysis'/fname, label))

# Key CSVs (tables)
for fname, label in [
    ('azimuth_circular_error.csv',       'AZ1: Per-event circular errors'),
    ('station_ranking_full.csv',         'S1: Station temporal ranking'),
    ('optimal_station_ensemble.csv',     'BSE2: All 60 configurations'),
    ('consensus_temporal_validation.csv','AZ8R: Real inference consensus'),
    ('az17_sem_paths.csv',               'AZ17: SEM path coefficients'),
    ('az17_shallow_vs_deep.csv',         'AZ17: Depth stratification'),
]:
    manifest.append(copy_with_manifest(DBG/fname, PKG/'tables'/fname, label))

# Reports
for fname, label in [
    ('AZ_COMPLETE_REPORT.md',         'AZ1-AZ5 full report'),
    ('AZ8_CONSENSUS_VALIDATION_FINAL.md', 'AZ8Rb+Rc+AZ13 consensus'),
    ('AZ17_CAUSAL_CHAIN_REPORT.md',   'AZ17 causal chain'),
    ('SR_BSE_REPORT.md',              'Station reliability+BSE'),
    ('BSE2_REPORT.md',                'BSE2 operational ensemble'),
    ('PAPER2_STORYLINE_FROZEN.md',    'Paper 2 storyline (frozen)'),
    ('S1_COMPLETE_REPORT.md',         'S1 station heterogeneity'),
    ('CLAIM_REGISTER.md',             'Claim register'),
]:
    manifest.append(copy_with_manifest(DBG/fname, PKG/'reports'/fname, label))

# Key figures
fig_dirs = [
    DBG/'figures_az8r',
    DBG/'figures_az14_az15',
    DBG/'figures_az17',
    DBG/'figures_s1',
    DBG/'figures_bse2',
]
for fig_dir in fig_dirs:
    if fig_dir.exists():
        for f in fig_dir.glob('*.png'):
            manifest.append(copy_with_manifest(
                f, PKG/'figures'/f.name, f'Figure: {f.stem}'))

# Scripts
for fname, label in [
    ('phase_az8r_real_consensus.py',   'AZ8R: Real consensus inference'),
    ('phase_az8b_az8c_az13.py',        'AZ8Rb+Rc+AZ13 validation'),
    ('phase_az14_az15.py',             'AZ14+AZ15 mechanism+depth'),
    ('phase_az17_psem.py',             'AZ17 piecewise SEM'),
    ('phase_bse2_optimal_ensemble.py', 'BSE2 ensemble optimization'),
    ('phase_r1_independent_validation.py', 'R1 2027 runner (frozen)'),
    ('phase_r0_replication_freeze.py', 'R0 freeze package'),
]:
    manifest.append(copy_with_manifest(BASE/fname, PKG/'scripts'/fname, label))

# Save manifest
manifest_clean = [m for m in manifest if isinstance(m, dict)]
with open(PKG/'PACKAGE_MANIFEST.json','w') as f:
    json.dump({'created': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'n_files': len(manifest_clean),
               'files': manifest_clean}, f, indent=2)

n_found  = sum(1 for m in manifest_clean if 'sha256' in m)
n_miss   = sum(1 for m in manifest_clean if 'status' in m)

print(f'Package built: {n_found} files copied, {n_miss} missing')
print(f'Saved to: {PKG}')
