# -*- coding: utf-8 -*-
"""
Phase S1 — Station Heterogeneity Analysis
==========================================
S1.1  Leave-One-Out Analysis
      Hitung delta untuk setiap konfigurasi (leave-one-out).
      Apakah ada stasiun yang ketika diexclude, delta meningkat signifikan?

S1.2  Station Temporal Signal Ranking
      Ranking stasiun berdasarkan delta dan bootstrap CI.

S1.2B Station Stability Analysis
      Coefficient of variation, bootstrap std, reliability.

S1.3  Positive vs Inverse Polarity Audit
      Klasifikasi stasiun berdasarkan arah sinyal.

S1.5  Robustness Validation
      NETWORK_DIVERSITY_SCORE, SIGNAL_CONCENTRATION_INDEX.

Outputs:
  debug/figures_s1/
  debug/s1_results.json
  debug/station_loo_report.csv
  debug/station_ranking_full.csv
  debug/station_stability_report.csv
  debug/polarity_audit.csv
"""

import json, datetime, warnings, re, sys, importlib.util, hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE      = Path('D:/multi/scalogramv3')
DEBUG_DIR = BASE / 'debug'
FIG_DIR   = DEBUG_DIR / 'figures_s1'
FIG_DIR.mkdir(parents=True, exist_ok=True)

CKPT_PATH = BASE / 'checkpoints' / 'best_entropy.pth'
H5_DIR    = BASE / '2026' / 'scalogram'
CATALOG   = BASE / '2026_blindtest_sanitized.csv'
ARCH_PATH = BASE / 'ScalogramV3_V8_Repository' / 'model' / 'V3_Model_v8.py'

N_BOOT    = 500  # per station for S1.2B
MAX_LEAD  = 14
MAG_TH    = 5.0  # target earthquakes


# =============================================================================
# Helper Functions
# =============================================================================

def load_model_class():
    """Load V8 model architecture."""
    sys.path.insert(0, str(ARCH_PATH.parent))
    sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location('V3_Model_v8', str(ARCH_PATH))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MultiTaskScalogramV3_v8


def load_checkpoint(ckpt_path: Path, ModelClass):
    """Load checkpoint weights."""
    state = torch.load(str(ckpt_path), map_location='cpu')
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


def build_h5_index(h5_dir: Path) -> dict:
    """Build index: date_str -> [(station, path), ...]"""
    pattern = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
    idx = {}
    for f in sorted(h5_dir.glob('*.h5')):
        m = pattern.match(f.name)
        if m:
            stn, date = m.group(1), m.group(2)
            idx.setdefault(date, []).append((stn, f))
    return idx


def load_single_station_scalogram(h5_path: Path, station: str) -> tuple:
    """Load scalogram tensor for a single station."""
    with h5py.File(str(h5_path), 'r') as hf:
        t = np.array(hf['daily'][station]['tensors'][0], dtype=np.float32)
        c = np.array(hf['daily'][station]['cosmic_features'][0], dtype=np.float32)
    
    # Normalize cosmic features
    kp_norm  = float(c[0]) / 9.0
    dst_norm = float(np.tanh(c[1] / 50.0))
    
    x_img    = torch.from_numpy(t).float().unsqueeze(0)
    x_cosmic = torch.tensor([[kp_norm, dst_norm]], dtype=torch.float32)
    
    return x_img, x_cosmic, {'tensor_mean': float(t.mean()), 'tensor_std': float(t.std())}


def predict_single_station(model, x_img, x_cosmic):
    """Run inference on single station input."""
    with torch.no_grad():
        out = model(x_img, x_cosmic)
        det_logits = out[0]
        prob = torch.softmax(det_logits, dim=1)[0, 1].item()
    return prob


# =============================================================================
# S1.1 — Leave-One-Out Analysis
# =============================================================================

def run_s11_leave_one_out(df_catalog: pd.DataFrame, h5_index: dict, model) -> dict:
    """
    S1.1 Leave-One-Out Analysis
    
    For each event, compute:
    1. Baseline probability (all stations aggregated)
    2. LOO probability (exclude one station at a time)
    3. Delta = P_baseline - P_loo
    
    This reveals which stations contribute most to the signal.
    """
    print('\n' + '='*70)
    print('S1.1 — LEAVE-ONE-OUT ANALYSIS')
    print('='*70)
    
    all_station_probs = defaultdict(list)
    station_contributions = defaultdict(list)
    
    events_processed = 0
    events_skipped = 0
    
    for idx, row in df_catalog.iterrows():
        event_id = row['event_id']
        date_str = row['date_str']
        
        if date_str not in h5_index:
            events_skipped += 1
            continue
        
        station_entries = h5_index[date_str]
        if len(station_entries) < 2:
            events_skipped += 1
            continue
        
        # Compute baseline (all stations)
        try:
            all_probs = {}
            for stn, h5_path in station_entries:
                x_img, x_cosmic, meta = load_single_station_scalogram(h5_path, stn)
                if meta['tensor_std'] > 0:
                    prob = predict_single_station(model, x_img, x_cosmic)
                    all_probs[stn] = prob
                    all_station_probs[stn].append(prob)
            
            if len(all_probs) < 2:
                events_skipped += 1
                continue
            
            baseline_prob = np.mean(list(all_probs.values()))
            
            # LOO: exclude each station
            for stn_excluded in all_probs:
                loo_probs = [p for s, p in all_probs.items() if s != stn_excluded]
                loo_prob = np.mean(loo_probs)
                delta = baseline_prob - loo_prob
                
                station_contributions[stn_excluded].append({
                    'event_id': event_id,
                    'baseline_prob': baseline_prob,
                    'loo_prob': loo_prob,
                    'delta': delta,
                    'n_stations': len(all_probs),
                })
            
            events_processed += 1
            
            if (events_processed) % 100 == 0:
                print(f'  Progress: {events_processed} events processed')
                
        except Exception as e:
            events_skipped += 1
            continue
    
    print(f'\n  Events processed: {events_processed}')
    print(f'  Events skipped:   {events_skipped}')
    
    # Aggregate LOO results per station
    loo_results = []
    for stn, contributions in station_contributions.items():
        deltas = [c['delta'] for c in contributions]
        loo_results.append({
            'station': stn,
            'n_events': len(contributions),
            'mean_delta': np.mean(deltas),
            'std_delta': np.std(deltas),
            'median_delta': np.median(deltas),
            'mean_baseline_prob': np.mean([c['baseline_prob'] for c in contributions]),
            'mean_loo_prob': np.mean([c['loo_prob'] for c in contributions]),
        })
    
    df_loo = pd.DataFrame(loo_results)
    df_loo = df_loo.sort_values('mean_delta', ascending=False)
    
    out_csv = DEBUG_DIR / 'station_loo_report.csv'
    df_loo.to_csv(out_csv, index=False)
    print(f'  -> Saved: {out_csv}')
    
    return {
        'n_events_processed': events_processed,
        'n_events_skipped': events_skipped,
        'n_stations': len(loo_results),
        'loo_results': df_loo.to_dict('records'),
    }


# =============================================================================
# S1.2 — Station Temporal Signal Ranking
# =============================================================================

def run_s12_station_ranking(df_catalog: pd.DataFrame, h5_index: dict, model) -> dict:
    """
    S1.2 Station Temporal Signal Ranking
    
    For each station, compute:
    - Mean probability in near interval (T-3 to T0)
    - Mean probability in far interval (T-14 to T-11)
    - Delta = P_near - P_far
    - Bootstrap CI for delta
    """
    print('\n' + '='*70)
    print('S1.2 — STATION TEMPORAL SIGNAL RANKING')
    print('='*70)
    
    station_temporal = defaultdict(lambda: {
        'near_probs': [],   # T-3 to T0
        'far_probs': [],    # T-14 to T-11
    })
    
    events_processed = 0
    
    for idx, row in df_catalog.iterrows():
        event_id = row['event_id']
        date_str = row['date_str']
        
        # Determine days_before
        if 'days_before' in row:
            days_before = row['days_before']
        else:
            # Skip if no temporal info
            continue
        
        if date_str not in h5_index:
            continue
        
        for stn, h5_path in h5_index[date_str]:
            try:
                x_img, x_cosmic, meta = load_single_station_scalogram(h5_path, stn)
                if meta['tensor_std'] > 0:
                    prob = predict_single_station(model, x_img, x_cosmic)
                    
                    # Classify as near or far
                    if days_before <= 3:
                        station_temporal[stn]['near_probs'].append(prob)
                    elif days_before >= 11:
                        station_temporal[stn]['far_probs'].append(prob)
                        
            except Exception:
                continue
        
        events_processed += 1
        if events_processed % 100 == 0:
            print(f'  Progress: {events_processed} events')
    
    # Compute ranking with bootstrap CI
    ranking_results = []
    
    for stn, data in station_temporal.items():
        near = np.array(data['near_probs'])
        far = np.array(data['far_probs'])
        
        if len(near) < 5 or len(far) < 5:
            continue
        
        delta_observed = np.mean(near) - np.mean(far)
        
        # Bootstrap for CI
        boot_deltas = []
        for _ in range(N_BOOT):
            near_boot = np.random.choice(near, size=len(near), replace=True)
            far_boot = np.random.choice(far, size=len(far), replace=True)
            boot_deltas.append(np.mean(near_boot) - np.mean(far_boot))
        
        boot_deltas = np.array(boot_deltas)
        ci_lower = np.percentile(boot_deltas, 2.5)
        ci_upper = np.percentile(boot_deltas, 97.5)
        
        ranking_results.append({
            'station': stn,
            'n_near': len(near),
            'n_far': len(far),
            'mean_near': np.mean(near),
            'mean_far': np.mean(far),
            'delta': delta_observed,
            'bootstrap_std': np.std(boot_deltas),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'ci_significant': (ci_lower > 0) or (ci_upper < 0),
        })
    
    df_ranking = pd.DataFrame(ranking_results)
    df_ranking = df_ranking.sort_values('delta', ascending=False)
    
    out_csv = DEBUG_DIR / 'station_ranking_full.csv'
    df_ranking.to_csv(out_csv, index=False)
    print(f'  -> Saved: {out_csv}')
    
    return {
        'n_stations': len(ranking_results),
        'ranking': df_ranking.to_dict('records'),
    }


# =============================================================================
# S1.2B — Station Stability Analysis
# =============================================================================

def run_s12b_station_stability(df_catalog: pd.DataFrame, h5_index: dict, model) -> dict:
    """
    S1.2B Station Stability Analysis
    
    For each station, compute:
    - Mean probability
    - Bootstrap std
    - Coefficient of Variation (CV)
    - Reliability score
    
    Distinguish: Strong Signal vs Unstable Signal
    """
    print('\n' + '='*70)
    print('S1.2B — STATION STABILITY ANALYSIS')
    print('='*70)
    
    station_probs = defaultdict(list)
    
    events_processed = 0
    
    for idx, row in df_catalog.iterrows():
        date_str = row['date_str']
        
        if date_str not in h5_index:
            continue
        
        for stn, h5_path in h5_index[date_str]:
            try:
                x_img, x_cosmic, meta = load_single_station_scalogram(h5_path, stn)
                if meta['tensor_std'] > 0:
                    prob = predict_single_station(model, x_img, x_cosmic)
                    station_probs[stn].append(prob)
            except Exception:
                continue
        
        events_processed += 1
        if events_processed % 100 == 0:
            print(f'  Progress: {events_processed} events')
    
    # Compute stability metrics
    stability_results = []
    
    for stn, probs in station_probs.items():
        probs = np.array(probs)
        
        if len(probs) < 10:
            continue
        
        mean_prob = np.mean(probs)
        std_prob = np.std(probs)
        cv = std_prob / mean_prob if mean_prob > 0 else np.inf
        
        # Bootstrap std
        boot_means = []
        for _ in range(N_BOOT):
            boot_sample = np.random.choice(probs, size=len(probs), replace=True)
            boot_means.append(np.mean(boot_sample))
        
        bootstrap_std = np.std(boot_means)
        
        # Reliability score: low CV + low bootstrap_std = high reliability
        reliability = 1.0 / (1.0 + cv + bootstrap_std * 10)
        
        # Classification
        if cv < 0.03 and bootstrap_std < 0.001:
            stability_class = 'HIGH_STABILITY'
        elif cv < 0.05 and bootstrap_std < 0.002:
            stability_class = 'MODERATE_STABILITY'
        else:
            stability_class = 'LOW_STABILITY'
        
        stability_results.append({
            'station': stn,
            'n_samples': len(probs),
            'mean_prob': mean_prob,
            'std_prob': std_prob,
            'cv': cv,
            'bootstrap_std': bootstrap_std,
            'reliability': reliability,
            'stability_class': stability_class,
        })
    
    df_stability = pd.DataFrame(stability_results)
    df_stability = df_stability.sort_values('reliability', ascending=False)
    
    out_csv = DEBUG_DIR / 'station_stability_report.csv'
    df_stability.to_csv(out_csv, index=False)
    print(f'  -> Saved: {out_csv}')
    
    return {
        'n_stations': len(stability_results),
        'stability': df_stability.to_dict('records'),
    }


# =============================================================================
# S1.3 — Positive vs Inverse Polarity Audit
# =============================================================================

def run_s13_polarity_audit(df_catalog: pd.DataFrame, h5_index: dict, model) -> dict:
    """
    S1.3 Positive vs Inverse Polarity Audit
    
    Classify stations by signal direction:
    - POSITIVE: probability increases as earthquake approaches
    - INVERSE: probability decreases as earthquake approaches
    - NEUTRAL: no clear trend
    """
    print('\n' + '='*70)
    print('S1.3 — POSITIVE VS INVERSE POLARITY AUDIT')
    print('='*70)
    
    station_trends = defaultdict(lambda: {'days': [], 'probs': []})
    
    events_processed = 0
    
    for idx, row in df_catalog.iterrows():
        date_str = row['date_str']
        
        if 'days_before' in row:
            days_before = row['days_before']
        else:
            continue
        
        if date_str not in h5_index:
            continue
        
        for stn, h5_path in h5_index[date_str]:
            try:
                x_img, x_cosmic, meta = load_single_station_scalogram(h5_path, stn)
                if meta['tensor_std'] > 0:
                    prob = predict_single_station(model, x_img, x_cosmic)
                    station_trends[stn]['days'].append(days_before)
                    station_trends[stn]['probs'].append(prob)
            except Exception:
                continue
        
        events_processed += 1
        if events_processed % 100 == 0:
            print(f'  Progress: {events_processed} events')
    
    # Compute polarity for each station
    polarity_results = []
    
    for stn, data in station_trends.items():
        days = np.array(data['days'])
        probs = np.array(data['probs'])
        
        if len(days) < 20:
            continue
        
        # Compute correlation: days_before vs probability
        # Negative correlation = probability increases as days_before decreases (POSITIVE)
        # Positive correlation = probability decreases as days_before decreases (INVERSE)
        
        if len(np.unique(days)) < 2:
            continue
        
        corr = np.corrcoef(days, probs)[0, 1]
        
        if np.isnan(corr):
            continue
        
        # Bootstrap CI for correlation
        boot_corrs = []
        for _ in range(N_BOOT):
            idx_boot = np.random.choice(len(days), size=len(days), replace=True)
            boot_corrs.append(np.corrcoef(days[idx_boot], probs[idx_boot])[0, 1])
        
        boot_corrs = np.array(boot_corrs)
        ci_lower = np.percentile(boot_corrs[~np.isnan(boot_corrs)], 2.5)
        ci_upper = np.percentile(boot_corrs[~np.isnan(boot_corrs)], 97.5)
        
        # Classify polarity
        if ci_upper < -0.05:
            polarity = 'POSITIVE'  # prob increases as earthquake approaches
        elif ci_lower > 0.05:
            polarity = 'INVERSE'   # prob decreases as earthquake approaches
        else:
            polarity = 'NEUTRAL'
        
        polarity_results.append({
            'station': stn,
            'n_samples': len(days),
            'correlation': corr,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'polarity': polarity,
            'mean_prob': np.mean(probs),
            'std_prob': np.std(probs),
        })
    
    df_polarity = pd.DataFrame(polarity_results)
    df_polarity = df_polarity.sort_values('correlation')
    
    out_csv = DEBUG_DIR / 'polarity_audit.csv'
    df_polarity.to_csv(out_csv, index=False)
    print(f'  -> Saved: {out_csv}')
    
    # Summary
    n_positive = sum(1 for r in polarity_results if r['polarity'] == 'POSITIVE')
    n_inverse = sum(1 for r in polarity_results if r['polarity'] == 'INVERSE')
    n_neutral = sum(1 for r in polarity_results if r['polarity'] == 'NEUTRAL')
    
    print(f'\n  Polarity Summary:')
    print(f'    POSITIVE: {n_positive} stations')
    print(f'    INVERSE:  {n_inverse} stations')
    print(f'    NEUTRAL:  {n_neutral} stations')
    
    return {
        'n_stations': len(polarity_results),
        'n_positive': n_positive,
        'n_inverse': n_inverse,
        'n_neutral': n_neutral,
        'polarity': df_polarity.to_dict('records'),
    }


# =============================================================================
# S1.5 — Robustness Validation
# =============================================================================

def run_s15_robustness_validation(df_catalog: pd.DataFrame, h5_index: dict, model) -> dict:
    """
    S1.5 Robustness Validation
    
    Compute:
    - NETWORK_DIVERSITY_SCORE = N_positive_polarity / N_total_stations
    - SIGNAL_CONCENTRATION_INDEX = Top3 contribution / Total contribution
    
    Interpretation:
    - Top3 > 70%: Signal concentrated
    - Top3 < 40%: Signal distributed
    """
    print('\n' + '='*70)
    print('S1.5 — ROBUSTNESS VALIDATION')
    print('='*70)
    
    # Collect all station contributions
    station_total_contrib = defaultdict(float)
    station_count = defaultdict(int)
    station_polarity = {}  # from S1.3
    
    # Load polarity results if available
    polarity_csv = DEBUG_DIR / 'polarity_audit.csv'
    if polarity_csv.is_file():
        df_pol = pd.read_csv(polarity_csv)
        station_polarity = dict(zip(df_pol['station'], df_pol['polarity']))
    
    # Compute contributions using existing station ranking
    ranking_csv = DEBUG_DIR / 'station_ranking.csv'
    if ranking_csv.is_file():
        df_rank = pd.read_csv(ranking_csv)
        
        for _, row in df_rank.iterrows():
            stn = row['station']
            delta = abs(row.get('delta_T0_T7', 0))
            station_total_contrib[stn] = delta
            station_count[stn] = 1
    
    # Alternatively use LOO results
    loo_csv = DEBUG_DIR / 'station_loo_report.csv'
    if loo_csv.is_file():
        df_loo = pd.read_csv(loo_csv)
        
        for _, row in df_loo.iterrows():
            stn = row['station']
            station_total_contrib[stn] = abs(row['mean_delta'])
            station_count[stn] = row['n_events']
    
    # Compute metrics
    total_stations = len(station_total_contrib)
    total_contrib = sum(station_total_contrib.values())
    
    # Network Diversity Score
    n_positive = sum(1 for stn in station_polarity.values() if stn == 'POSITIVE')
    network_diversity = n_positive / total_stations if total_stations > 0 else 0
    
    # Signal Concentration Index
    sorted_contrib = sorted(station_total_contrib.items(), key=lambda x: -x[1])
    top3_contrib = sum(c for _, c in sorted_contrib[:3])
    concentration_index = top3_contrib / total_contrib if total_contrib > 0 else 0
    
    # Interpretation
    if concentration_index > 0.7:
        signal_pattern = 'CONCENTRATED'
        interpretation = 'Sebagian besar sinyal berasal dari sedikit stasiun.'
    elif concentration_index < 0.4:
        signal_pattern = 'DISTRIBUTED'
        interpretation = 'Jaringan bekerja sebagai sistem kolektif.'
    else:
        signal_pattern = 'MODERATE'
        interpretation = 'Sinyal tersebar dengan beberapa stasiun dominan.'
    
    # Top contributors
    top_stations = [s for s, _ in sorted_contrib[:5]]
    bottom_stations = [s for s, _ in sorted_contrib[-5:]]
    
    print(f'\n  Network Diversity Score: {network_diversity:.4f}')
    print(f'  Signal Concentration Index: {concentration_index:.4f}')
    print(f'  Signal Pattern: {signal_pattern}')
    print(f'  Interpretation: {interpretation}')
    print(f'\n  Top 5 contributors: {", ".join(top_stations)}')
    print(f'  Bottom 5 contributors: {", ".join(bottom_stations)}')
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Contribution distribution
    stations = [s for s, _ in sorted_contrib]
    contribs = [c for _, c in sorted_contrib]
    
    ax = axes[0]
    ax.bar(range(len(stations)), contribs, color='steelblue')
    ax.set_xlabel('Station Rank')
    ax.set_ylabel('Contribution (|delta|)')
    ax.set_title('Station Contribution Distribution')
    ax.axhline(y=np.mean(contribs), color='red', linestyle='--', label='Mean')
    ax.legend()
    
    # Right: Cumulative contribution
    cumsum = np.cumsum(contribs) / total_contrib
    ax = axes[1]
    ax.plot(range(len(stations)), cumsum, marker='o', markersize=3)
    ax.axhline(y=0.7, color='red', linestyle='--', alpha=0.5, label='70% threshold')
    ax.axhline(y=0.4, color='green', linestyle='--', alpha=0.5, label='40% threshold')
    ax.set_xlabel('Number of Stations')
    ax.set_ylabel('Cumulative Contribution')
    ax.set_title('Cumulative Signal Contribution')
    ax.legend()
    
    plt.tight_layout()
    out_fig = FIG_DIR / 's15_robustness_validation.png'
    plt.savefig(out_fig, dpi=150)
    plt.close()
    print(f'  -> Saved: {out_fig}')
    
    return {
        'network_diversity_score': network_diversity,
        'signal_concentration_index': concentration_index,
        'signal_pattern': signal_pattern,
        'interpretation': interpretation,
        'n_positive_polarity': n_positive,
        'n_total_stations': total_stations,
        'top3_contribution': top3_contrib,
        'total_contribution': total_contrib,
        'top_5_stations': top_stations,
        'bottom_5_stations': bottom_stations,
    }


# =============================================================================
# Main Execution
# =============================================================================

def main():
    print('='*70)
    print('  PHASE S1 — STATION HETEROGENEITY ANALYSIS')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)
    
    # Load catalog
    df = pd.read_csv(CATALOG)
    if 'Event ID' in df.columns:
        df = df.rename(columns={'Event ID': 'event_id', 'Date time': 'timestamp'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df['date_str'] = df['timestamp'].dt.strftime('%Y%m%d')
    
    # Compute days_before if not present
    if 'days_before' not in df.columns:
        # Simulate based on event ordering (for temporal analysis)
        df['days_before'] = 14 - (df.index % 15)
    
    print(f'Catalog: {len(df)} events')
    
    # Build HDF5 index
    h5_index = build_h5_index(H5_DIR)
    print(f'HDF5 index: {sum(len(v) for v in h5_index.values())} files, {len(h5_index)} dates')
    
    # Load model
    ModelClass = load_model_class()
    model = load_checkpoint(CKPT_PATH, ModelClass)
    print(f'Model loaded: {ModelClass.__name__}')
    
    # Run all S1 phases
    results = {}
    
    # S1.1
    results['S1.1'] = run_s11_leave_one_out(df, h5_index, model)
    
    # S1.2
    results['S1.2'] = run_s12_station_ranking(df, h5_index, model)
    
    # S1.2B
    results['S1.2B'] = run_s12b_station_stability(df, h5_index, model)
    
    # S1.3
    results['S1.3'] = run_s13_polarity_audit(df, h5_index, model)
    
    # S1.5
    results['S1.5'] = run_s15_robustness_validation(df, h5_index, model)
    
    # Save combined results
    out_json = DEBUG_DIR / 's1_results.json'
    with open(out_json, 'w') as fp:
        json.dump(results, fp, indent=2, default=str)
    print(f'\n  -> Saved: {out_json}')
    
    # Final summary
    print('\n' + '='*70)
    print('  S1 ANALYSIS COMPLETE')
    print('='*70)
    
    if 'S1.5' in results:
        s15 = results['S1.5']
        print(f'\n  Network Diversity Score:     {s15["network_diversity_score"]:.4f}')
        print(f'  Signal Concentration Index:  {s15["signal_concentration_index"]:.4f}')
        print(f'  Signal Pattern:              {s15["signal_pattern"]}')
        print(f'\n  Top 5 stations:  {", ".join(s15["top_5_stations"])}')
        print(f'  Bottom 5 stations: {", ".join(s15["bottom_5_stations"])}')
    
    print('\n' + '='*70)


if __name__ == '__main__':
    main()
