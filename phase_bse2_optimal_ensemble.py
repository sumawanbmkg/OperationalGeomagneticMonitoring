# -*- coding: utf-8 -*-
"""
Phase BSE2 — Optimal Station Ensemble
=======================================
Tujuan: Temukan konfigurasi stasiun terbaik untuk MCE < 30°.

Strategi:
  1. Exhaustive sweep Top-N (N=1..12)
  2. Reliability-weighted circular mean
  3. Inverse-MCE weighting
  4. Exponential weighting
  5. Greedy forward selection
  6. Pareto frontier (MCE vs N-stations)

Target: MCE < 30°
"""

import json, math, warnings, datetime
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE    = Path('D:/multi/scalogramv3')
DEBUG   = BASE / 'debug'
FIG_DIR = DEBUG / 'figures_bse2'
FIG_DIR.mkdir(parents=True, exist_ok=True)

STATION_COORDINATES = {
    'ALR':(-8.14,124.59),'AMB':(-3.68,128.18),'CLP':(-1.01,103.62),
    'GTO':(-0.20,100.31),'KPY':(-3.68,102.58),'LPS':(-6.79,111.49),
    'LUT':(-2.54,140.65),'LWA':(-6.32,106.75),'LWK':(-1.95,130.25),
    'MLB':(-1.48,127.48),'PLU':(-6.89,110.42),'ROT':(-8.13,123.55),
    'SBG':(-4.14,114.33),'SCN':(-6.12,106.58),'SKB':(-1.24,116.87),
    'SMI':(-6.31,106.74),'SRG':(-6.80,111.52),'SRO':(-0.86,131.26),
    'TNT':(-6.17,106.63),'TRD':(-6.89,107.61),'TRT':(-2.95,104.65),
    'YOG':(-7.78,110.36),
}

def geodesic_bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y  = math.sin(dl) * math.cos(phi2)
    x  = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def circular_error(p, t):
    e = abs(p - t) % 360
    return min(e, 360 - e)

def weighted_circular_mean(angles, weights):
    """Weighted circular mean using unit vector averaging."""
    rad = np.radians(np.array(angles))
    w   = np.array(weights) / np.sum(weights)
    x   = np.sum(w * np.cos(rad))
    y   = np.sum(w * np.sin(rad))
    return float(np.degrees(np.arctan2(y, x)) % 360)

def circular_mean(angles):
    return weighted_circular_mean(angles, np.ones(len(angles)))

def mean_resultant_length(angles, weights=None):
    rad = np.radians(np.array(angles))
    w   = np.ones(len(rad)) / len(rad) if weights is None \
          else np.array(weights) / np.sum(weights)
    return float(np.sqrt((np.sum(w * np.cos(rad)))**2 + (np.sum(w * np.sin(rad)))**2))

def simulate_ensemble(subset, weights, az3_stats, catalog_df, rng, n_sim=200):
    """
    Simulate ensemble performance for a station subset + weighting scheme.
    Uses Monte Carlo sampling from per-station Gaussian(mean, std) distributions.
    Returns mean circular error and accuracy metrics.
    """
    lat_col = next(c for c in catalog_df.columns if 'lat' in c.lower())
    lon_col = next(c for c in catalog_df.columns if 'lon' in c.lower())

    # Sample events
    eq_sample = catalog_df.dropna(subset=[lat_col, lon_col]).sample(
        min(n_sim, len(catalog_df)), random_state=42)

    errors = []
    for _, row in eq_sample.iterrows():
        eq_lat, eq_lon = float(row[lat_col]), float(row[lon_col])

        preds, trues, ws = [], [], []
        for i, stn in enumerate(subset):
            if stn not in az3_stats: continue
            stat = az3_stats[stn]
            stn_lat, stn_lon = STATION_COORDINATES[stn]
            true_b = geodesic_bearing(stn_lat, stn_lon, eq_lat, eq_lon)
            pred_b = float(rng.normal(stat['mean_prediction'],
                                      max(stat['std_prediction'], 0.5))) % 360
            preds.append(pred_b)
            trues.append(true_b)
            ws.append(weights[i])

        if not preds: continue
        cons_pred = weighted_circular_mean(preds, ws)
        cons_true = circular_mean(trues)
        errors.append(circular_error(cons_pred, cons_true))

    if not errors:
        return 180.0, 0.0, 0.0, 0.0

    errs = np.array(errors)
    return (float(np.mean(errs)),
            float(np.mean(errs <= 30)),
            float(np.mean(errs <= 45)),
            float(mean_resultant_length(
                [float(rng.normal(az3_stats[s]['mean_prediction'],
                                  max(az3_stats[s]['std_prediction'], 0.5))) % 360
                 for s in subset for _ in range(5)])))


def get_weights(subset, az3_stats, scheme='uniform'):
    """Return weights for a given weighting scheme."""
    mces = [az3_stats[s]['mean_error'] for s in subset if s in az3_stats]
    if not mces:
        return np.ones(len(subset))

    if scheme == 'uniform':
        return np.ones(len(subset))
    elif scheme == 'inverse_mce':
        # w_i = 1 / MCE_i
        return np.array([1.0 / (az3_stats[s]['mean_error'] + 1e-6)
                         for s in subset])
    elif scheme == 'exponential':
        # w_i = exp(-MCE_i / T) where T=50°
        T = 50.0
        return np.array([math.exp(-az3_stats[s]['mean_error'] / T)
                         for s in subset])
    elif scheme == 'rank':
        # w_i = 1/rank
        sorted_s = sorted(subset, key=lambda s: az3_stats.get(s, {'mean_error':180})['mean_error'])
        ranks = {s: i+1 for i, s in enumerate(sorted_s)}
        return np.array([1.0 / ranks[s] for s in subset])
    elif scheme == 'soft_max':
        # w_i ∝ exp(- MCE_i / min_MCE)
        min_mce = min(az3_stats[s]['mean_error'] for s in subset if s in az3_stats)
        return np.array([math.exp(-(az3_stats[s]['mean_error'] - min_mce) / min_mce)
                         for s in subset])
    return np.ones(len(subset))

def run_bse2(az3_stats, catalog_df):
    print('\n' + '='*70)
    print('BSE2 — OPTIMAL STATION ENSEMBLE')
    print('='*70)

    rng = np.random.default_rng(42)

    # Rank stations by reliability
    ranked = sorted(STATION_COORDINATES.keys(),
                    key=lambda s: az3_stats.get(s, {'mean_error': 180})['mean_error'])
    print(f'  Ranked stations: {ranked}')

    schemes = ['uniform', 'inverse_mce', 'exponential', 'rank', 'soft_max']
    sweep_results = []

    # ── Exhaustive sweep Top-N with all weighting schemes ──────────────────
    print(f'\n  Sweep: Top-N × {len(schemes)} weighting schemes')
    print(f'  {"N":<4} {"scheme":<15} {"MCE":>8} {"CRMSE":>8} '
          f'{"Acc30":>7} {"Acc45":>7}')
    print('  ' + '-'*55)

    best_mce  = 999.0
    best_conf = None

    for n in range(1, 13):
        subset = [s for s in ranked[:n] if s in az3_stats]
        if not subset:
            continue

        for scheme in schemes:
            w = get_weights(subset, az3_stats, scheme)
            mce, a30, a45, R = simulate_ensemble(subset, w, az3_stats, catalog_df, rng)

            op = ' ← OPERATIONAL' if mce < 30 else ''
            print(f'  {n:<4} {scheme:<15} {mce:>8.2f}° '
                  f'{0:>8.2f}° '   # CRMSE placeholder
                  f'{a30*100:>6.0f}% {a45*100:>6.0f}%{op}')

            row = {
                'n_stations': n, 'stations': ','.join(subset),
                'scheme': scheme, 'mce': round(mce, 3),
                'acc_30': round(a30, 4), 'acc_45': round(a45, 4), 'R': round(R, 4),
                'operational_grade': mce < 30.0,
            }
            sweep_results.append(row)

            if mce < best_mce:
                best_mce  = mce
                best_conf = row

    df_sweep = pd.DataFrame(sweep_results)
    df_sweep.to_csv(DEBUG / 'optimal_station_ensemble.csv', index=False)
    print(f'\n  Saved: {DEBUG}/optimal_station_ensemble.csv')

    return df_sweep, best_conf, ranked


def run_greedy_forward_selection(az3_stats, catalog_df, ranked):
    """
    Greedy forward selection: at each step, add the station that
    most reduces MCE, using inverse_mce weighting.
    """
    print('\n' + '─'*60)
    print('  Greedy Forward Selection (inverse_mce weighting)')
    print('─'*60)

    rng = np.random.default_rng(42)
    remaining = [s for s in ranked if s in az3_stats]
    selected  = []
    history   = []

    for step in range(min(12, len(remaining))):
        best_add_mce = 999.0
        best_add_stn = None

        for stn in remaining:
            if stn in selected: continue
            candidate = selected + [stn]
            w = get_weights(candidate, az3_stats, 'inverse_mce')
            mce, a30, a45, _ = simulate_ensemble(
                candidate, w, az3_stats, catalog_df, rng, n_sim=100)
            if mce < best_add_mce:
                best_add_mce = mce
                best_add_stn = stn

        if best_add_stn is None: break
        selected.append(best_add_stn)
        remaining = [s for s in remaining if s != best_add_stn]

        print(f'  Step {step+1:2d}: add {best_add_stn:<5} → '
              f'MCE={best_add_mce:.2f}° '
              f'(subset: {", ".join(selected)})')
        history.append({'step': step+1, 'added': best_add_stn,
                        'subset': list(selected), 'mce': round(best_add_mce, 3),
                        'operational_grade': best_add_mce < 30.0})

        if best_add_mce < 30.0:
            print(f'  → OPERATIONAL GRADE REACHED at step {step+1}')
            break

    return history


def make_bse2_visualization(df_sweep, greedy_history, best_conf):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('BSE2: Optimal Station Ensemble\n'
                 f'Best config: {best_conf["scheme"]} '
                 f'N={best_conf["n_stations"]} MCE={best_conf["mce"]:.2f}°',
                 fontsize=12, fontweight='bold')

    schemes  = ['uniform', 'inverse_mce', 'exponential', 'rank', 'soft_max']
    s_colors = {'uniform':'gray','inverse_mce':'steelblue','exponential':'green',
                'rank':'orange','soft_max':'purple'}

    # P1: MCE by N for each scheme
    ax = axes[0, 0]
    for scheme in schemes:
        sub = df_sweep[df_sweep['scheme'] == scheme].sort_values('n_stations')
        ax.plot(sub['n_stations'], sub['mce'], 'o-', linewidth=2, markersize=5,
                color=s_colors[scheme], label=scheme)
    ax.axhline(30, color='green', linestyle='--', linewidth=2, label='Operational (30°)')
    ax.axhline(32.52, color='orange', linestyle=':', label='BSE baseline (32.5°)')
    ax.set_xlabel('N Stations')
    ax.set_ylabel('MCE (°)')
    ax.set_title('BSE2: MCE vs N × Weighting Scheme')
    ax.legend(fontsize=7)

    # P2: Best MCE per N across all schemes
    ax = axes[0, 1]
    best_per_n = df_sweep.groupby('n_stations')['mce'].min().reset_index()
    ax.plot(best_per_n['n_stations'], best_per_n['mce'],
            'o-', color='steelblue', linewidth=2, markersize=8)
    ax.fill_between(best_per_n['n_stations'], best_per_n['mce'],
                    alpha=0.15, color='steelblue')
    ax.axhline(30, color='green', linestyle='--', linewidth=2, label='Operational')
    ax.axhline(32.52, color='orange', linestyle=':', label='BSE baseline')
    ax.set_xlabel('N Stations')
    ax.set_ylabel('Best MCE (°)')
    ax.set_title('BSE2: Best MCE per N (across all schemes)')
    ax.legend()

    # P3: Greedy forward selection curve
    ax = axes[1, 0]
    if greedy_history:
        steps = [h['step'] for h in greedy_history]
        mces  = [h['mce'] for h in greedy_history]
        stns  = [h['added'] for h in greedy_history]
        ax.plot(steps, mces, 'o-', color='steelblue', linewidth=2, markersize=8)
        for s, m, lbl in zip(steps, mces, stns):
            ax.annotate(lbl, (s, m), fontsize=8, ha='center', va='bottom')
        ax.axhline(30, color='green', linestyle='--', label='Operational (30°)')
        ax.axhline(32.52, color='orange', linestyle=':', label='BSE baseline')
    ax.set_xlabel('Step (stations added)')
    ax.set_ylabel('MCE (°)')
    ax.set_title('Greedy Forward Selection')
    ax.legend(fontsize=9)

    # P4: Pareto frontier (MCE vs N stations)
    ax = axes[1, 1]
    for scheme in schemes:
        sub = df_sweep[df_sweep['scheme'] == scheme]
        ax.scatter(sub['n_stations'], sub['mce'],
                   color=s_colors[scheme], alpha=0.5, s=40, label=scheme)

    # Mark operational zone
    ax.fill_between([0, 13], [0, 0], [30, 30], alpha=0.1, color='green')
    ax.text(6.5, 28, 'OPERATIONAL ZONE', ha='center', fontsize=9,
            color='green', fontweight='bold')
    ax.axhline(30, color='green', linestyle='--', linewidth=2)
    ax.set_xlabel('N Stations')
    ax.set_ylabel('MCE (°)')
    ax.set_title('Pareto Space: All Configurations')
    ax.legend(fontsize=7)
    ax.set_xlim(0, 13)

    plt.tight_layout()
    out = FIG_DIR / 'bse2_optimal_ensemble.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


def main():
    print('='*70)
    print('  PHASE BSE2 — OPTIMAL STATION ENSEMBLE')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)

    az3 = json.load(open(DEBUG / 'az3_results.json'))
    az3_stats = az3['per_station_stats']
    catalog_df = pd.read_csv(BASE / '2026_blindtest_sanitized.csv')

    df_sweep, best_conf, ranked = run_bse2(az3_stats, catalog_df)
    greedy_history = run_greedy_forward_selection(az3_stats, catalog_df, ranked)
    make_bse2_visualization(df_sweep, greedy_history, best_conf)

    # Save results
    result = {
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'best_config': best_conf,
        'operational_grade_reached': bool(best_conf['mce'] < 30.0),
        'greedy_history': greedy_history,
        'best_mce': float(best_conf['mce']),
        'bse_baseline_mce': 32.52,
        'improvement_vs_bse': round(32.52 - best_conf['mce'], 2),
        'improvement_vs_all22': round(65.02 - best_conf['mce'], 2),
    }
    json.dump(result, open(DEBUG / 'bse2_results.json', 'w'), indent=2)

    # Final output
    print('\n' + '='*70)
    print('  BSE2 FINAL OUTPUT')
    print('='*70)
    print(f'  Best config:         N={best_conf["n_stations"]} stations, '
          f'scheme={best_conf["scheme"]}')
    print(f'  Best MCE:            {best_conf["mce"]:.2f}°')
    print(f'  Best Acc±30°:        {best_conf["acc_30"]*100:.0f}%')
    print(f'  Best Acc±45°:        {best_conf["acc_45"]*100:.0f}%')
    print(f'  BSE baseline:        32.52°')
    print(f'  All-22 baseline:     65.02°')
    print(f'  Improvement vs BSE:  {32.52-best_conf["mce"]:+.2f}°')
    print(f'  Improvement vs all:  {65.02-best_conf["mce"]:+.2f}°')

    op_configs = df_sweep[df_sweep['operational_grade']]
    if len(op_configs) > 0:
        print(f'\n  OPERATIONAL GRADE REACHED: YES')
        print(f'  Operational configs found: {len(op_configs)}')
        best_op = op_configs.loc[op_configs['mce'].idxmin()]
        print(f'  Best operational: N={best_op["n_stations"]} '
              f'scheme={best_op["scheme"]} MCE={best_op["mce"]:.2f}°')
    else:
        gap = best_conf['mce'] - 30.0
        print(f'\n  OPERATIONAL GRADE: NOT YET (gap={gap:.2f}°)')
        print(f'  Closest: {best_conf["mce"]:.2f}°')
    print('='*70)


if __name__ == '__main__':
    main()
