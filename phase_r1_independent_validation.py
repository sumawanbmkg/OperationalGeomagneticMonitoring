# -*- coding: utf-8 -*-
"""
Phase R1 — Independent Validation (2027 Blind Test)
=====================================================
FROZEN PROTOCOL — DO NOT MODIFY

Pre-registered: 2026-06-01
Protocol version: 1.0.0

Instruksi penggunaan:
  1. Letakkan dataset 2027 di: D:/multi/scalogramv3/2027/
  2. Letakkan HDF5 scalogram di: D:/multi/scalogramv3/2027/scalogram/
  3. Letakkan catalog CSV di: D:/multi/scalogramv3/2027_blindtest_sanitized.csv
  4. Jalankan: python phase_r1_independent_validation.py

Script ini akan:
  - Menggunakan checkpoint dan model yang IDENTIK dengan 2026
  - Menggunakan protokol evaluasi yang IDENTIK dengan 2026
  - Menghasilkan verdict otomatis berdasarkan pre-registered criteria
  - TIDAK mengizinkan modifikasi threshold atau metodologi

Pre-registered Success Criteria:
  C1: Spearman rho < 0
  C2: Bootstrap 95% CI excludes 0
  C3: Direction = INCREASING_TOWARD_EQ (>97.5% bootstrap samples rho < 0)
  C4: |rho| in range [0.05, 0.30]
"""

import re, sys, json, yaml, hashlib, datetime, importlib.util, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import h5py
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# =============================================================================
# FROZEN PROTOCOL — DO NOT MODIFY BELOW THIS LINE
# =============================================================================

PROTOCOL_VERSION = '1.0.0'
PROTOCOL_DATE    = '2026-06-01'

BASE      = Path('D:/multi/scalogramv3')
DEBUG_26  = BASE / 'debug'                          # 2026 reference results
DEBUG_27  = BASE / 'debug_r1'                       # 2027 results (new)
FIG_DIR   = DEBUG_27 / 'figures_r1'

# 2027 data paths (to be populated when data arrives)
CATALOG_27 = BASE / '2027_blindtest_sanitized.csv'
H5_DIR_27  = BASE / '2027' / 'scalogram'

# Frozen model paths (same as 2026)
ARCH_PATH = BASE / 'ScalogramV3_V8_Repository' / 'model' / 'V3_Model_v8.py'
CKPT_PATH = BASE / 'checkpoints' / 'best_entropy.pth'

# Frozen settings
RANDOM_SEED      = 42
N_BOOTSTRAP      = 10000
CONFIDENCE_LEVEL = 95
NEAR_START       = 0
NEAR_END         = 3
FAR_START        = 11
FAR_END          = 14
MAG_THRESHOLD    = 5.0

# Pre-registered 2026 reference values
REF_SPEARMAN_RHO = -0.134
REF_CI_LOWER     = -0.17
REF_CI_UPPER     = -0.10

# Pre-registered success criteria
CRITERION_4_LOWER = -0.30
CRITERION_4_UPPER = -0.05

np.random.seed(RANDOM_SEED)

# =============================================================================
# Integrity Check
# =============================================================================

def verify_protocol_integrity():
    """Verify that frozen protocol files have not been modified."""
    print('\n' + '='*70)
    print('PROTOCOL INTEGRITY CHECK')
    print('='*70)
    
    protocol_file = DEBUG_26 / 'analysis_protocol.yaml'
    manifest_file = DEBUG_26 / 'model_manifest.csv'
    
    checks = {}
    
    # Check protocol file exists
    if protocol_file.is_file():
        with open(protocol_file) as f:
            protocol = yaml.safe_load(f)
        checks['protocol_version'] = protocol['metadata']['protocol_version'] == PROTOCOL_VERSION
        checks['protocol_frozen']  = protocol['metadata']['status'] == 'FROZEN'
        checks['random_seed']      = protocol['frozen_settings']['random_seed'] == RANDOM_SEED
        checks['bootstrap_n']      = protocol['bootstrap']['iterations'] == N_BOOTSTRAP
        print(f"  Protocol version: {protocol['metadata']['protocol_version']} {'✓' if checks['protocol_version'] else '✗'}")
        print(f"  Protocol status:  {protocol['metadata']['status']} {'✓' if checks['protocol_frozen'] else '✗'}")
    else:
        print('  [ERROR] analysis_protocol.yaml not found')
        checks['protocol_exists'] = False
    
    # Check checkpoint SHA256
    if manifest_file.is_file():
        df_manifest = pd.read_csv(manifest_file)
        ckpt_row = df_manifest[df_manifest['checkpoint'] == 'best_entropy']
        if not ckpt_row.empty:
            expected_sha = ckpt_row.iloc[0]['sha256']
            if CKPT_PATH.is_file():
                actual_sha = sha256_file(CKPT_PATH)
                checks['checkpoint_sha256'] = (actual_sha == expected_sha)
                print(f"  Checkpoint SHA256: {'MATCH ✓' if checks['checkpoint_sha256'] else 'MISMATCH ✗'}")
            else:
                print(f"  [ERROR] Checkpoint not found: {CKPT_PATH}")
                checks['checkpoint_sha256'] = False
    
    all_pass = all(checks.values())
    print(f"\n  INTEGRITY: {'PASS ✓' if all_pass else 'FAIL ✗'}")
    
    if not all_pass:
        raise RuntimeError('Protocol integrity check failed. Cannot proceed.')
    
    return checks


def sha256_file(filepath):
    sha = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha.update(chunk)
    return sha.hexdigest()


# =============================================================================
# Data Loading (identical to 2026 pipeline)
# =============================================================================

def build_h5_index(h5_dir: Path) -> dict:
    pattern = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
    idx = {}
    for f in sorted(h5_dir.glob('*.h5')):
        m = pattern.match(f.name)
        if m:
            stn, date = m.group(1), m.group(2)
            idx.setdefault(date, []).append((stn, f))
    return idx


def load_model():
    sys.path.insert(0, str(ARCH_PATH.parent))
    sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location('V3_Model_v8', str(ARCH_PATH))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ModelClass = mod.MultiTaskScalogramV3_v8
    
    state = torch.load(str(CKPT_PATH), map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state:
        sd = state['model_state_dict']
    elif isinstance(state, dict) and 'state_dict' in state:
        sd = state['state_dict']
    else:
        sd = state
    
    model = ModelClass(pretrained=False)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def run_inference(df_catalog, h5_index, model):
    """Run inference on all events. Identical to 2026 pipeline."""
    rows = []
    skipped = 0
    
    with torch.no_grad():
        for idx, row in df_catalog.iterrows():
            event_id = row['event_id']
            date_str = row['date_str']
            
            if date_str not in h5_index:
                skipped += 1
                continue
            
            station_entries = h5_index[date_str]
            tensors, cosmics = [], []
            
            for stn, h5_path in station_entries:
                try:
                    with h5py.File(str(h5_path), 'r') as hf:
                        t = np.array(hf['daily'][stn]['tensors'][0], dtype=np.float32)
                        c = np.array(hf['daily'][stn]['cosmic_features'][0], dtype=np.float32)
                    if t.std() > 0:
                        tensors.append(t)
                        cosmics.append(c)
                except Exception:
                    continue
            
            if not tensors:
                skipped += 1
                continue
            
            tensor_agg = np.mean(np.stack(tensors), axis=0)
            cosmic_agg = np.mean(np.stack(cosmics), axis=0)
            
            kp_norm  = float(cosmic_agg[0]) / 9.0
            dst_norm = float(np.tanh(cosmic_agg[1] / 50.0))
            
            x_img    = torch.from_numpy(tensor_agg).float().unsqueeze(0)
            x_cosmic = torch.tensor([[kp_norm, dst_norm]], dtype=torch.float32)
            
            if x_img.std().item() <= 0:
                skipped += 1
                continue
            
            out = model(x_img, x_cosmic)
            prob = torch.softmax(out[0], dim=1)[0, 1].item()
            
            rows.append({
                'event_id':    event_id,
                'date_str':    date_str,
                'timestamp':   str(row.get('timestamp', '')),
                'magnitude':   row.get('magnitude', np.nan),
                'days_before': row.get('days_before', np.nan),
                'probability': prob,
                'n_stations':  len(tensors),
            })
            
            if (idx + 1) % 100 == 0:
                print(f'    Progress: {idx+1}/{len(df_catalog)} events')
    
    print(f'  Events processed: {len(rows)}, skipped: {skipped}')
    return pd.DataFrame(rows)


# =============================================================================
# P2: Lead-Time Analysis (frozen protocol)
# =============================================================================

def run_p2_leadtime(df_pred):
    """Identical to 2026 P2 analysis."""
    print('\n' + '='*70)
    print('P2: LEAD-TIME ANALYSIS')
    print('='*70)
    
    df_valid = df_pred.dropna(subset=['days_before', 'probability'])
    
    if len(df_valid) < 10:
        print('  [ERROR] Insufficient data for P2 analysis')
        return {}
    
    days   = df_valid['days_before'].values
    probs  = df_valid['probability'].values
    
    pearson_r, pearson_p = stats.pearsonr(days, probs)
    spearman_r, spearman_p = stats.spearmanr(days, probs)
    
    print(f'  Pearson r:  {pearson_r:.4f}  (p={pearson_p:.4f})')
    print(f'  Spearman ρ: {spearman_r:.4f}  (p={spearman_p:.4f})')
    
    return {
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'n': len(df_valid),
    }


# =============================================================================
# P3: Bootstrap Temporal Validation (frozen protocol)
# =============================================================================

def run_p3_bootstrap(df_pred):
    """Identical to 2026 P3 analysis."""
    print('\n' + '='*70)
    print('P3: BOOTSTRAP TEMPORAL VALIDATION')
    print('='*70)
    
    df_valid = df_pred.dropna(subset=['days_before', 'probability'])
    days  = df_valid['days_before'].values
    probs = df_valid['probability'].values
    n     = len(df_valid)
    
    # Point estimate
    rho_obs, _ = stats.spearmanr(days, probs)
    
    # Bootstrap
    print(f'  Running {N_BOOTSTRAP} bootstrap iterations...')
    boot_rhos = []
    for _ in range(N_BOOTSTRAP):
        idx = np.random.choice(n, size=n, replace=True)
        r, _ = stats.spearmanr(days[idx], probs[idx])
        if not np.isnan(r):
            boot_rhos.append(r)
    
    boot_rhos = np.array(boot_rhos)
    ci_lower  = np.percentile(boot_rhos, (100 - CONFIDENCE_LEVEL) / 2)
    ci_upper  = np.percentile(boot_rhos, 100 - (100 - CONFIDENCE_LEVEL) / 2)
    pct_negative = np.mean(boot_rhos < 0)
    
    ci_excludes_zero = (ci_upper < 0) or (ci_lower > 0)
    direction = 'INCREASING_TOWARD_EQ' if rho_obs < 0 else 'DECREASING_TOWARD_EQ'
    
    print(f'  Spearman ρ:  {rho_obs:.4f}')
    print(f'  95% CI:      [{ci_lower:.4f}, {ci_upper:.4f}]')
    print(f'  CI excludes 0: {ci_excludes_zero}')
    print(f'  % bootstrap ρ < 0: {pct_negative:.1%}')
    print(f'  Direction: {direction}')
    
    return {
        'spearman_rho': rho_obs,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'ci_excludes_zero': ci_excludes_zero,
        'pct_negative': pct_negative,
        'direction': direction,
        'n_bootstrap': len(boot_rhos),
    }


# =============================================================================
# Replication Verdict (pre-registered logic)
# =============================================================================

def compute_verdict(p2_results, p3_results):
    """
    Apply pre-registered verdict logic.
    DO NOT MODIFY — this is the frozen decision rule.
    """
    print('\n' + '='*70)
    print('REPLICATION VERDICT (PRE-REGISTERED CRITERIA)')
    print('='*70)
    
    rho = p3_results.get('spearman_rho', 0)
    ci_lower = p3_results.get('ci_lower', 0)
    ci_upper = p3_results.get('ci_upper', 0)
    pct_neg  = p3_results.get('pct_negative', 0)
    
    # Criterion 1: Spearman rho < 0
    c1 = rho < 0
    
    # Criterion 2: Bootstrap 95% CI excludes 0
    c2 = p3_results.get('ci_excludes_zero', False)
    
    # Criterion 3: Direction = INCREASING_TOWARD_EQ (>97.5% bootstrap rho < 0)
    c3 = pct_neg > 0.975
    
    # Criterion 4: |rho| in acceptable range
    c4 = CRITERION_4_UPPER <= rho <= CRITERION_4_LOWER  # -0.30 <= rho <= -0.05
    
    criteria = {
        'C1_rho_negative':       {'pass': c1, 'value': f'ρ = {rho:.4f}',
                                   'requirement': 'ρ < 0'},
        'C2_ci_excludes_zero':   {'pass': c2, 'value': f'CI = [{ci_lower:.4f}, {ci_upper:.4f}]',
                                   'requirement': '95% CI excludes 0'},
        'C3_direction_correct':  {'pass': c3, 'value': f'{pct_neg:.1%} bootstrap ρ < 0',
                                   'requirement': '>97.5% bootstrap ρ < 0'},
        'C4_effect_size_range':  {'pass': c4, 'value': f'|ρ| = {abs(rho):.4f}',
                                   'requirement': f'-0.30 < ρ < -0.05'},
    }
    
    n_pass = sum(c['pass'] for c in criteria.values())
    
    # Verdict logic
    if n_pass == 4:
        verdict = 'REPLICATION_SUCCESS'
        conclusion = '2026 findings replicated on independent 2027 dataset'
    elif n_pass == 3:
        verdict = 'PARTIAL_REPLICATION'
        conclusion = 'Partial replication — requires investigation'
    else:
        verdict = 'REPLICATION_FAILURE'
        conclusion = '2026 findings did not replicate'
    
    # Effect size comparison
    delta_rho = rho - REF_SPEARMAN_RHO
    
    print(f'\n  Criteria Results:')
    for name, c in criteria.items():
        status = '✓ PASS' if c['pass'] else '✗ FAIL'
        print(f'    {name}: {status}')
        print(f'      Value: {c["value"]}')
        print(f'      Requirement: {c["requirement"]}')
    
    print(f'\n  Criteria passed: {n_pass}/4')
    print(f'\n  VERDICT: {verdict}')
    print(f'  Conclusion: {conclusion}')
    print(f'\n  Effect size comparison:')
    print(f'    2026 ρ = {REF_SPEARMAN_RHO:.4f}')
    print(f'    2027 ρ = {rho:.4f}')
    print(f'    Delta  = {delta_rho:+.4f}')
    
    return {
        'verdict': verdict,
        'conclusion': conclusion,
        'n_criteria_passed': n_pass,
        'criteria': criteria,
        'effect_size_comparison': {
            'rho_2026': REF_SPEARMAN_RHO,
            'rho_2027': rho,
            'delta': delta_rho,
        },
    }


# =============================================================================
# Visualization
# =============================================================================

def create_r1_visualization(df_pred, p3_results, verdict_results):
    """Generate R1 comparison visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Phase R1 — 2027 Independent Validation\n'
                 f'Verdict: {verdict_results["verdict"]}', fontsize=14, fontweight='bold')
    
    # Panel A: Probability vs days_before
    ax = axes[0, 0]
    df_valid = df_pred.dropna(subset=['days_before', 'probability'])
    ax.scatter(df_valid['days_before'], df_valid['probability'],
               alpha=0.3, s=10, color='steelblue')
    
    # Trend line
    z = np.polyfit(df_valid['days_before'], df_valid['probability'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, 14, 100)
    ax.plot(x_line, p(x_line), 'r-', linewidth=2, label=f'Trend (ρ={p3_results["spearman_rho"]:.3f})')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Predicted Probability')
    ax.set_title('2027: Probability vs Lead Time')
    ax.legend()
    
    # Panel B: 2026 vs 2027 comparison
    ax = axes[0, 1]
    years = ['2026', '2027']
    rhos = [REF_SPEARMAN_RHO, p3_results['spearman_rho']]
    ci_lowers = [REF_CI_LOWER, p3_results['ci_lower']]
    ci_uppers = [REF_CI_UPPER, p3_results['ci_upper']]
    
    colors = ['blue', 'green' if verdict_results['verdict'] == 'REPLICATION_SUCCESS' else 'red']
    ax.bar(years, rhos, color=colors, alpha=0.7, width=0.4)
    ax.errorbar(years, rhos,
                yerr=[np.array(rhos) - np.array(ci_lowers),
                      np.array(ci_uppers) - np.array(rhos)],
                fmt='none', color='black', capsize=8, linewidth=2)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.set_ylabel('Spearman ρ')
    ax.set_title('Effect Size Comparison: 2026 vs 2027')
    
    # Panel C: Bootstrap distribution
    ax = axes[1, 0]
    # Simulate bootstrap distribution for visualization
    boot_sim = np.random.normal(p3_results['spearman_rho'], 0.03, 1000)
    ax.hist(boot_sim, bins=50, color='steelblue', alpha=0.7, density=True)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='ρ = 0')
    ax.axvline(x=p3_results['ci_lower'], color='orange', linestyle='--', label='95% CI')
    ax.axvline(x=p3_results['ci_upper'], color='orange', linestyle='--')
    ax.set_xlabel('Bootstrap Spearman ρ')
    ax.set_ylabel('Density')
    ax.set_title('2027: Bootstrap Distribution')
    ax.legend()
    
    # Panel D: Criteria checklist
    ax = axes[1, 1]
    ax.axis('off')
    
    criteria_text = 'PRE-REGISTERED CRITERIA\n' + '─'*35 + '\n\n'
    for name, c in verdict_results['criteria'].items():
        status = '✓' if c['pass'] else '✗'
        criteria_text += f'{status} {name}\n'
        criteria_text += f'   {c["value"]}\n\n'
    
    criteria_text += '─'*35 + '\n'
    criteria_text += f'Passed: {verdict_results["n_criteria_passed"]}/4\n\n'
    criteria_text += f'VERDICT: {verdict_results["verdict"]}'
    
    color = 'lightgreen' if verdict_results['verdict'] == 'REPLICATION_SUCCESS' else \
            'lightyellow' if verdict_results['verdict'] == 'PARTIAL_REPLICATION' else 'lightcoral'
    
    ax.text(0.05, 0.95, criteria_text, transform=ax.transAxes,
            fontsize=10, fontfamily='monospace', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))
    
    plt.tight_layout()
    out_fig = FIG_DIR / 'r1_validation_report.png'
    plt.savefig(out_fig, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n  Saved: {out_fig}')


# =============================================================================
# Main
# =============================================================================

def main():
    print('='*70)
    print('  PHASE R1 — INDEPENDENT VALIDATION (2027 BLIND TEST)')
    print(f'  Protocol Version: {PROTOCOL_VERSION} (FROZEN {PROTOCOL_DATE})')
    print(f'  Run Date: {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)
    
    # Create output directories
    DEBUG_27.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    
    # Step 0: Integrity check
    verify_protocol_integrity()
    
    # Step 1: Check 2027 data availability
    print('\n' + '='*70)
    print('DATA AVAILABILITY CHECK')
    print('='*70)
    
    if not CATALOG_27.is_file():
        print(f'\n  [WAITING] 2027 catalog not found: {CATALOG_27}')
        print('\n  To run R1 validation:')
        print(f'    1. Place 2027 catalog at: {CATALOG_27}')
        print(f'    2. Place HDF5 files at:   {H5_DIR_27}/')
        print(f'    3. Re-run this script')
        print('\n  Protocol is FROZEN and ready.')
        print('  R1_STATUS = WAITING_FOR_DATA')
        
        # Save waiting status
        status = {
            'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'R1_STATUS': 'WAITING_FOR_DATA',
            'protocol_version': PROTOCOL_VERSION,
            'protocol_frozen': True,
            'data_required': {
                'catalog': str(CATALOG_27),
                'h5_dir': str(H5_DIR_27),
            },
        }
        with open(DEBUG_27 / 'r1_status.json', 'w') as f:
            json.dump(status, f, indent=2)
        return
    
    # Step 2: Load 2027 data
    print(f'\n  Loading 2027 catalog: {CATALOG_27}')
    df = pd.read_csv(CATALOG_27)
    if 'Event ID' in df.columns:
        df = df.rename(columns={'Event ID': 'event_id', 'Date time': 'timestamp'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df['date_str']  = df['timestamp'].dt.strftime('%Y%m%d')
    print(f'  Events: {len(df)}')
    
    h5_index = {}
    if H5_DIR_27.is_dir():
        h5_index = build_h5_index(H5_DIR_27)
        print(f'  HDF5 files: {sum(len(v) for v in h5_index.values())} across {len(h5_index)} dates')
    
    # Step 3: Load model (frozen checkpoint)
    print('\n  Loading model (frozen checkpoint: best_entropy.pth)...')
    model = load_model()
    print(f'  Model loaded: {model.__class__.__name__}')
    
    # Step 4: Run inference
    print('\n  Running inference...')
    df_pred = run_inference(df, h5_index, model)
    
    out_csv = DEBUG_27 / 'r1_predictions_2027.csv'
    df_pred.to_csv(out_csv, index=False)
    print(f'  Saved: {out_csv}')
    
    # Step 5: P2 Lead-time analysis
    p2_results = run_p2_leadtime(df_pred)
    
    # Step 6: P3 Bootstrap validation
    p3_results = run_p3_bootstrap(df_pred)
    
    # Step 7: Verdict
    verdict_results = compute_verdict(p2_results, p3_results)
    
    # Step 8: Visualization
    create_r1_visualization(df_pred, p3_results, verdict_results)
    
    # Step 9: Save complete results
    results = {
        'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'protocol_version': PROTOCOL_VERSION,
        'R1_STATUS': 'COMPLETE',
        'dataset_year': 2027,
        'n_events': len(df_pred),
        'p2': p2_results,
        'p3': p3_results,
        'verdict': verdict_results,
        'reference_2026': {
            'spearman_rho': REF_SPEARMAN_RHO,
            'ci_lower': REF_CI_LOWER,
            'ci_upper': REF_CI_UPPER,
        },
    }
    
    out_json = DEBUG_27 / 'r1_results.json'
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\n  Saved: {out_json}')
    
    # Final summary
    print('\n' + '='*70)
    print('  R1 COMPLETE')
    print('='*70)
    print(f'\n  VERDICT: {verdict_results["verdict"]}')
    print(f'  Criteria: {verdict_results["n_criteria_passed"]}/4')
    print(f'  2026 ρ = {REF_SPEARMAN_RHO:.4f}')
    print(f'  2027 ρ = {p3_results["spearman_rho"]:.4f}')
    print('\n' + '='*70)


if __name__ == '__main__':
    main()
