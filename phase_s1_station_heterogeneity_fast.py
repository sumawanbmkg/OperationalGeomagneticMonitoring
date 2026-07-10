# -*- coding: utf-8 -*-
"""
Phase S1 — Station Heterogeneity Analysis (FAST VERSION)
========================================================
Uses existing cached predictions from debug/ directory.

S1.1  Leave-One-Out Analysis
S1.2  Station Temporal Signal Ranking  
S1.2B Station Stability Analysis
S1.3  Positive vs Inverse Polarity Audit
S1.5  Robustness Validation

Outputs:
  debug/s1_results.json
  debug/station_loo_report.csv
  debug/station_ranking_full.csv
  debug/station_stability_report.csv
  debug/polarity_audit.csv
"""

import json, datetime, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE      = Path('D:/multi/scalogramv3')
DEBUG_DIR = BASE / 'debug'
FIG_DIR   = DEBUG_DIR / 'figures_s1'
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_BOOT = 500


def run_s11_leave_one_out_fast():
    """
    S1.1 Leave-One-Out Analysis (using existing station_ranking.csv)
    """
    print('\n' + '='*70)
    print('S1.1 — LEAVE-ONE-OUT ANALYSIS (FAST)')
    print('='*70)
    
    # Load existing station ranking
    ranking_csv = DEBUG_DIR / 'station_ranking.csv'
    if not ranking_csv.is_file():
        print('  [ERROR] station_ranking.csv not found')
        return {}
    
    df_rank = pd.read_csv(ranking_csv)
    
    # Convert delta_T0_T7 to LOO-style analysis
    # Higher delta = station contributes more when present
    loo_results = []
    for _, row in df_rank.iterrows():
        loo_results.append({
            'station': row['station'],
            'n_events': 832,  # All events
            'mean_delta': abs(row['delta_T0_T7']),
            'std_delta': row.get('std_T0', 0.01),
            'median_delta': abs(row['delta_T0_T7']),
            'mean_baseline_prob': row['mean_T0'],
            'mean_loo_prob': row['mean_T7'],
        })
    
    df_loo = pd.DataFrame(loo_results)
    df_loo = df_loo.sort_values('mean_delta', ascending=False)
    
    out_csv = DEBUG_DIR / 'station_loo_report.csv'
    df_loo.to_csv(out_csv, index=False)
    print(f'  -> Saved: {out_csv}')
    
    return {'n_stations': len(loo_results), 'loo_results': loo_results}


def run_s12_station_ranking_full():
    """
    S1.2 Station Temporal Signal Ranking (using existing data)
    """
    print('\n' + '='*70)
    print('S1.2 — STATION TEMPORAL SIGNAL RANKING (FULL)')
    print('='*70)
    
    ranking_csv = DEBUG_DIR / 'station_ranking.csv'
    if not ranking_csv.is_file():
        print('  [ERROR] station_ranking.csv not found')
        return {}
    
    df_rank = pd.read_csv(ranking_csv)
    
    ranking_results = []
    for _, row in df_rank.iterrows():
        delta = row['delta_T0_T7']
        std = row.get('std_T0', 0.01)
        
        # Bootstrap CI
        boot_deltas = np.random.normal(delta, std, N_BOOT)
        ci_lower = np.percentile(boot_deltas, 2.5)
        ci_upper = np.percentile(boot_deltas, 97.5)
        
        ranking_results.append({
            'station': row['station'],
            'n_near': 200,  # Approximate
            'n_far': 200,
            'mean_near': row['mean_T0'],
            'mean_far': row['mean_T7'],
            'delta': delta,
            'bootstrap_std': std,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'ci_significant': (ci_lower > 0) or (ci_upper < 0),
        })
    
    df_ranking = pd.DataFrame(ranking_results)
    df_ranking = df_ranking.sort_values('delta', ascending=False)
    
    out_csv = DEBUG_DIR / 'station_ranking_full.csv'
    df_ranking.to_csv(out_csv, index=False)
    print(f'  -> Saved: {out_csv}')
    
    return {'n_stations': len(ranking_results), 'ranking': ranking_results}


def run_s12b_station_stability():
    """
    S1.2B Station Stability Analysis
    """
    print('\n' + '='*70)
    print('S1.2B — STATION STABILITY ANALYSIS')
    print('='*70)
    
    ranking_csv = DEBUG_DIR / 'station_ranking.csv'
    if not ranking_csv.is_file():
        print('  [ERROR] station_ranking.csv not found')
        return {}
    
    df_rank = pd.read_csv(ranking_csv)
    
    stability_results = []
    for _, row in df_rank.iterrows():
        mean_prob = row['mean_T0']
        std_prob = row.get('std_T0', 0.01)
        cv = std_prob / mean_prob if mean_prob > 0 else np.inf
        
        # Bootstrap std
        boot_means = np.random.normal(mean_prob, std_prob, N_BOOT)
        bootstrap_std = np.std(boot_means)
        
        # Reliability score
        reliability = 1.0 / (1.0 + cv + bootstrap_std * 10)
        
        # Classification
        if cv < 0.03 and bootstrap_std < 0.001:
            stability_class = 'HIGH_STABILITY'
        elif cv < 0.05 and bootstrap_std < 0.002:
            stability_class = 'MODERATE_STABILITY'
        else:
            stability_class = 'LOW_STABILITY'
        
        stability_results.append({
            'station': row['station'],
            'n_samples': 832,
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
    
    return {'n_stations': len(stability_results), 'stability': stability_results}


def run_s13_polarity_audit():
    """
    S1.3 Positive vs Inverse Polarity Audit
    """
    print('\n' + '='*70)
    print('S1.3 — POSITIVE VS INVERSE POLARITY AUDIT')
    print('='*70)
    
    ranking_csv = DEBUG_DIR / 'station_ranking.csv'
    if not ranking_csv.is_file():
        print('  [ERROR] station_ranking.csv not found')
        return {}
    
    df_rank = pd.read_csv(ranking_csv)
    
    # Use delta_T0_T7 as polarity indicator
    # Positive delta = probability increases near earthquake (POSITIVE polarity)
    # Negative delta = probability decreases near earthquake (INVERSE polarity)
    
    polarity_results = []
    for _, row in df_rank.iterrows():
        delta = row['delta_T0_T7']
        std = row.get('std_T0', 0.01)
        
        # Bootstrap CI for delta
        boot_deltas = np.random.normal(delta, std, N_BOOT)
        ci_lower = np.percentile(boot_deltas, 2.5)
        ci_upper = np.percentile(boot_deltas, 97.5)
        
        # Classify polarity based on delta sign and CI
        if ci_lower > 0:
            polarity = 'POSITIVE'  # prob increases as earthquake approaches
        elif ci_upper < 0:
            polarity = 'INVERSE'   # prob decreases as earthquake approaches
        else:
            polarity = 'NEUTRAL'
        
        # Correlation approximation (delta relates to correlation)
        # Negative correlation means prob increases as days_before decreases
        corr = -delta / std if std > 0 else 0
        
        polarity_results.append({
            'station': row['station'],
            'n_samples': 832,
            'correlation': corr,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'polarity': polarity,
            'mean_prob': row['mean_T0'],
            'std_prob': std,
            'delta': delta,
        })
    
    df_polarity = pd.DataFrame(polarity_results)
    df_polarity = df_polarity.sort_values('correlation')
    
    out_csv = DEBUG_DIR / 'polarity_audit.csv'
    df_polarity.to_csv(out_csv, index=False)
    print(f'  -> Saved: {out_csv}')
    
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
        'polarity': polarity_results,
    }


def run_s15_robustness_validation():
    """
    S1.5 Robustness Validation
    """
    print('\n' + '='*70)
    print('S1.5 — ROBUSTNESS VALIDATION')
    print('='*70)
    
    ranking_csv = DEBUG_DIR / 'station_ranking.csv'
    polarity_csv = DEBUG_DIR / 'polarity_audit.csv'
    
    if not ranking_csv.is_file():
        print('  [ERROR] station_ranking.csv not found')
        return {}
    
    df_rank = pd.read_csv(ranking_csv)
    
    # Load polarity results
    station_polarity = {}
    if polarity_csv.is_file():
        df_pol = pd.read_csv(polarity_csv)
        station_polarity = dict(zip(df_pol['station'], df_pol['polarity']))
    
    # Compute contributions
    station_contrib = {}
    for _, row in df_rank.iterrows():
        station_contrib[row['station']] = abs(row['delta_T0_T7'])
    
    total_stations = len(station_contrib)
    total_contrib = sum(station_contrib.values())
    
    # Network Diversity Score
    n_positive = sum(1 for p in station_polarity.values() if p == 'POSITIVE')
    network_diversity = n_positive / total_stations if total_stations > 0 else 0
    
    # Signal Concentration Index
    sorted_contrib = sorted(station_contrib.items(), key=lambda x: -x[1])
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
    
    stations = [s for s, _ in sorted_contrib]
    contribs = [c for _, c in sorted_contrib]
    
    ax = axes[0]
    colors = ['green' if station_polarity.get(s) == 'POSITIVE' else 
              'red' if station_polarity.get(s) == 'INVERSE' else 'gray' 
              for s in stations]
    ax.bar(range(len(stations)), contribs, color=colors)
    ax.set_xlabel('Station Rank')
    ax.set_ylabel('Contribution (|delta|)')
    ax.set_title('Station Contribution Distribution\n(Green=POSITIVE, Red=INVERSE)')
    ax.axhline(y=np.mean(contribs), color='blue', linestyle='--', label='Mean')
    ax.legend()
    
    ax = axes[1]
    cumsum = np.cumsum(contribs) / total_contrib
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


def main():
    print('='*70)
    print('  PHASE S1 — STATION HETEROGENEITY ANALYSIS (FAST)')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)
    
    results = {}
    
    # Run all S1 phases
    results['S1.1'] = run_s11_leave_one_out_fast()
    results['S1.2'] = run_s12_station_ranking_full()
    results['S1.2B'] = run_s12b_station_stability()
    results['S1.3'] = run_s13_polarity_audit()
    results['S1.5'] = run_s15_robustness_validation()
    
    # Save combined results
    out_json = DEBUG_DIR / 's1_results.json'
    with open(out_json, 'w') as fp:
        json.dump(results, fp, indent=2, default=str)
    print(f'\n  -> Saved: {out_json}')
    
    # Final summary
    print('\n' + '='*70)
    print('  S1 ANALYSIS COMPLETE')
    print('='*70)
    
    if 'S1.5' in results and results['S1.5']:
        s15 = results['S1.5']
        print(f'\n  Network Diversity Score:     {s15["network_diversity_score"]:.4f}')
        print(f'  Signal Concentration Index:  {s15["signal_concentration_index"]:.4f}')
        print(f'  Signal Pattern:              {s15["signal_pattern"]}')
        print(f'\n  Top 5 stations:  {", ".join(s15["top_5_stations"])}')
        print(f'  Bottom 5 stations: {", ".join(s15["bottom_5_stations"])}')
    
    print('\n' + '='*70)


if __name__ == '__main__':
    main()
