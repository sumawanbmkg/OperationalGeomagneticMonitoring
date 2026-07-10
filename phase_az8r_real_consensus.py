# -*- coding: utf-8 -*-
"""
Phase AZ8R — Real Consensus Temporal Validation
=================================================
Scientific question:
  Does station directional consensus (R) ACTUALLY strengthen
  before earthquakes using REAL V9.5 HDF5 inference?

Method:
  - 66 M5+ events, 2026 blind test
  - For each event, run real inference at T-0 to T-14 days
  - (T-k = k days before the earthquake)
  - Compute per-day consensus R from TOP4 stations
  - Test: Spearman/Pearson/Kendall rho(days_before, -R) > 0
  - Bootstrap + Permutation validation

FROZEN CHECKPOINT: v9_5_best.pth
NO RETRAINING. NO THRESHOLD CHANGES.
"""

import sys, re, json, math, hashlib, importlib.util, warnings, datetime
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
np.random.seed(42)
torch.manual_seed(42)

BASE     = Path('D:/multi/scalogramv3')
DEBUG    = BASE / 'debug'
FIG_DIR  = DEBUG / 'figures_az8r'
FIG_DIR.mkdir(parents=True, exist_ok=True)

V95_PATH = BASE / 'Bayesian' / 'V9_5_Bayesian_Model.py'
V95_CKPT = BASE / 'Bayesian' / 'v9_5_best.pth'
PRIORS   = BASE / 'Bayesian' / 'priors'
CATALOG  = BASE / '2026_blindtest_sanitized.csv'
H5_DIR   = BASE / '2026' / 'scalogram'

TOP4 = ['SKB', 'TRT', 'SRG', 'KPY']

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
STATION_MAP = {
    'ALR':1,'AMB':2,'CLP':3,'GTO':4,'KPY':5,'LPS':6,'LUT':7,'LWA':8,
    'LWK':9,'MLB':10,'PLU':11,'ROT':12,'SBG':13,'SCN':14,'SKB':15,
    'SMI':16,'SRG':17,'SRO':18,'TNT':19,'TRD':20,'TRT':21,'YOG':22
}

# =============================================================================
# Utilities
# =============================================================================

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''): h.update(chunk)
    return h.hexdigest()

def geo_bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y  = math.sin(dl) * math.cos(phi2)
    x  = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def circ_err(p, t):
    e = abs(p - t) % 360
    return min(e, 360 - e)

def mean_R(angles):
    """Mean resultant length — circular concentration measure."""
    rad = np.radians(np.array(angles, dtype=float))
    return float(np.sqrt(np.mean(np.cos(rad))**2 + np.mean(np.sin(rad))**2))

def circ_mean(angles):
    rad = np.radians(np.array(angles, dtype=float))
    return float(np.degrees(np.arctan2(
        np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360)

def weighted_circ_mean(angles, weights):
    rad = np.radians(np.array(angles, dtype=float))
    w   = np.array(weights, dtype=float) / np.sum(weights)
    return float(np.degrees(np.arctan2(
        np.sum(w * np.sin(rad)), np.sum(w * np.cos(rad)))) % 360)

def build_h5_index(h5_dir: Path) -> dict:
    pat = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
    idx = {}
    for f in sorted(h5_dir.glob('*.h5')):
        m = pat.match(f.name)
        if m:
            stn, date = m.group(1), m.group(2)
            idx.setdefault(date, {})[stn] = f
    return idx

def load_v95():
    sys.path.insert(0, str(V95_PATH.parent))
    sys.path.insert(0, str(BASE / 'ScalogramV3_V8_Repository' / 'model'))
    sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location('V9_5_Bayesian_Model', str(V95_PATH))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MultiTaskScalogramV9_5_Bayesian, mod.azimuth_deg_from_sincos

def load_model():
    ModelClass, azimuth_fn = load_v95()
    model = ModelClass(num_stations=23)
    ckpt  = torch.load(str(V95_CKPT), map_location='cpu')
    sd    = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, azimuth_fn

def infer_one_station(model, azimuth_fn, h5_path, stn_name):
    """Run V9.5 inference for one station-day. Returns azimuth_deg."""
    with h5py.File(str(h5_path), 'r') as hf:
        t = np.array(hf['daily'][stn_name]['tensors'][0], dtype=np.float32)
        c = np.array(hf['daily'][stn_name]['cosmic_features'][0], dtype=np.float32)

    if t.std() <= 0:
        return None

    x_img    = torch.from_numpy(t).float().unsqueeze(0)
    x_cosmic = torch.tensor([[c[0]/9.0, float(np.tanh(c[1]/50.0))]])

    pp = PRIORS / f'prior_{stn_name}.pt'
    prior = torch.load(str(pp)).unsqueeze(0) if pp.exists() \
            else torch.ones(1, 360) / 360.0

    stn_id = torch.tensor([STATION_MAP.get(stn_name, 0)], dtype=torch.long)

    with torch.no_grad():
        _, _, azm_sincos, _ = model(x_img, x_cosmic, prior, stn_id)
        azm_deg = float(azimuth_fn(azm_sincos).item())

    return azm_deg

# =============================================================================
# Core: Build per-event temporal consensus window
# =============================================================================

def build_temporal_consensus(model, azimuth_fn, m5_events, h5_index, max_lead=14):
    """
    For each M5+ event, compute daily consensus R from TOP4 stations
    over T-0 to T-max_lead days window.

    Strategy:
    - H5 data is indexed by calendar date.
    - For event on date D, T-k = date D-k days earlier.
    - Run inference on each day if H5 data available for TOP4 stations.
    """
    from datetime import timedelta

    rows = []
    n_events_processed = 0
    n_events_no_window = 0

    print(f'  Processing {len(m5_events)} M5+ events...')

    for event_idx, (_, eq_row) in enumerate(m5_events.iterrows()):
        eq_date_str = eq_row['date_str']
        eq_id       = eq_row['event_id']
        eq_lat      = float(eq_row['event_lat'])
        eq_lon      = float(eq_row['event_lon'])
        eq_mag      = float(eq_row['magnitude'])
        eq_depth    = float(eq_row.get('depth', 10.0))

        # Parse EQ date
        try:
            eq_date = datetime.datetime.strptime(eq_date_str, '%Y%m%d').date()
        except:
            continue

        # Ground-truth bearings from TOP4
        true_bearings = {}
        for s in TOP4:
            if s in STATION_COORDINATES:
                slat, slon = STATION_COORDINATES[s]
                true_bearings[s] = geo_bearing(slat, slon, eq_lat, eq_lon)

        # Collect days with valid data
        days_with_data = 0

        for days_before in range(0, max_lead + 1):
            day_date = eq_date - datetime.timedelta(days=days_before)
            day_str  = day_date.strftime('%Y%m%d')

            if day_str not in h5_index:
                continue

            # Get bearings from all available TOP4 stations on this day
            day_bearings = {}
            day_h5s = h5_index[day_str]  # dict: stn -> path

            for s in TOP4:
                if s not in day_h5s:
                    continue
                try:
                    azm = infer_one_station(model, azimuth_fn, day_h5s[s], s)
                    if azm is not None:
                        day_bearings[s] = azm
                except Exception:
                    continue

            if len(day_bearings) < 2:
                continue

            # Compute consensus metrics
            pred_list = list(day_bearings.values())
            R         = mean_R(pred_list)
            circ_var  = 1.0 - R

            # Consensus prediction = rank-weighted circular mean
            weights   = [1/(i+1) for i, s in enumerate(TOP4) if s in day_bearings]
            pred_cons = weighted_circ_mean(pred_list, weights)

            # True consensus bearing
            true_cons = circ_mean([true_bearings[s] for s in day_bearings])

            # Circular error of consensus
            ce = circ_err(pred_cons, true_cons)

            # Pairwise agreement (inter-station spread)
            pairwise_errs = []
            stns = list(day_bearings.keys())
            for i in range(len(stns)):
                for j in range(i+1, len(stns)):
                    pairwise_errs.append(circ_err(
                        day_bearings[stns[i]], day_bearings[stns[j]]))
            mean_pairwise = float(np.mean(pairwise_errs)) if pairwise_errs else 180.0

            rows.append({
                'event_id':      eq_id,
                'eq_date':       eq_date_str,
                'days_before':   days_before,
                'obs_date':      day_str,
                'n_stations':    len(day_bearings),
                'stations':      ','.join(sorted(day_bearings.keys())),
                'pred_bearing':  round(pred_cons, 2),
                'true_bearing':  round(true_cons, 2),
                'circular_error': round(ce, 2),
                'R':             round(R, 4),
                'circ_variance': round(circ_var, 4),
                'pairwise_spread': round(mean_pairwise, 2),
                'magnitude':     round(eq_mag, 2),
                'depth':         round(eq_depth, 1),
            })
            days_with_data += 1

        if days_with_data > 0:
            n_events_processed += 1
        else:
            n_events_no_window += 1

        if (event_idx + 1) % 10 == 0:
            print(f'    {event_idx+1}/{len(m5_events)} events done, '
                  f'{len(rows)} observations', end='\r')

    print(f'\n  Events with data: {n_events_processed}, without: {n_events_no_window}')
    print(f'  Total observations: {len(rows)}')
    return pd.DataFrame(rows)

# =============================================================================
# Statistical Tests
# =============================================================================

def run_statistical_tests(df_temporal, n_boot=5000, n_perm=5000):
    """
    Test: does R increase (days_before decreases → R increases)?
    Multiple statistical approaches for robustness.
    """
    # Aggregate by days_before
    agg = df_temporal.groupby('days_before').agg(
        mean_R         = ('R', 'mean'),
        median_R       = ('R', 'median'),
        std_R          = ('R', 'std'),
        mean_ce        = ('circular_error', 'mean'),
        mean_spread    = ('pairwise_spread', 'mean'),
        n              = ('R', 'count'),
    ).reset_index().sort_values('days_before')

    # Test 1: Spearman (days_before vs -R)
    sp_rho, sp_p = stats.spearmanr(agg['days_before'], -agg['mean_R'])

    # Test 2: Pearson (on aggregated)
    pe_r, pe_p = stats.pearsonr(agg['days_before'], -agg['mean_R'])

    # Test 3: Kendall
    ke_tau, ke_p = stats.kendalltau(agg['days_before'], -agg['mean_R'])

    # Test 4: Bootstrap CI on Spearman rho (event-level)
    rng = np.random.default_rng(42)
    days_arr = df_temporal['days_before'].values
    R_arr    = df_temporal['R'].values
    n        = len(days_arr)

    boot_rhos = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        r, _ = stats.spearmanr(days_arr[idx], -R_arr[idx])
        if not np.isnan(r):
            boot_rhos.append(r)
    boot_rhos = np.array(boot_rhos)
    ci_lower  = np.percentile(boot_rhos, 2.5)
    ci_upper  = np.percentile(boot_rhos, 97.5)

    # Test 5: Permutation test
    obs_rho, _ = stats.spearmanr(days_arr, -R_arr)
    perm_rhos  = []
    for _ in range(n_perm):
        perm_rhos.append(stats.spearmanr(rng.permutation(days_arr), -R_arr)[0])
    perm_rhos = np.array(perm_rhos)
    perm_p    = float(np.mean(perm_rhos >= obs_rho))

    # Event-level rho (controlling for event)
    event_rhos = []
    for eid, grp in df_temporal.groupby('event_id'):
        if len(grp) >= 5:
            r, _ = stats.spearmanr(grp['days_before'], -grp['R'])
            if not np.isnan(r):
                event_rhos.append(r)
    mean_event_rho = float(np.mean(event_rhos)) if event_rhos else 0.0
    t_stat, t_p    = stats.ttest_1samp(event_rhos, 0.0) if event_rhos else (0, 1)

    return {
        'agg': agg,
        'spearman_rho':  float(sp_rho), 'spearman_p': float(sp_p),
        'pearson_r':     float(pe_r),   'pearson_p':  float(pe_p),
        'kendall_tau':   float(ke_tau), 'kendall_p':  float(ke_p),
        'bootstrap_ci_lower': float(ci_lower), 'bootstrap_ci_upper': float(ci_upper),
        'ci_excludes_zero': bool(ci_lower > 0),
        'permutation_p': perm_p,
        'event_level_mean_rho': mean_event_rho,
        'event_level_t_p': float(t_p),
        'n_events_in_event_test': len(event_rhos),
        'obs_rho': float(obs_rho),
    }


# =============================================================================
# Visualization
# =============================================================================

def make_az8r_visualization(df_temporal, agg, results):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    sp = results['spearman_rho']
    p  = results['spearman_p']
    ci_lo, ci_hi = results['bootstrap_ci_lower'], results['bootstrap_ci_upper']
    fig.suptitle(
        f'AZ8R: Real Consensus Temporal Validation\n'
        f'Spearman rho={sp:.4f}  p={p:.4f}  '
        f'Boot CI=[{ci_lo:.3f},{ci_hi:.3f}]  '
        f'CI excl. 0: {results["ci_excludes_zero"]}',
        fontsize=11, fontweight='bold')

    # P1: R vs days_before (aggregated)
    ax = axes[0, 0]
    x = agg['days_before'].values[::-1]
    y = agg['mean_R'].values[::-1]
    e = agg['std_R'].values[::-1]
    ax.plot(x, y, 'o-', color='steelblue', linewidth=2, markersize=6)
    ax.fill_between(x, y-e, y+e, alpha=0.2, color='steelblue')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Resultant Length R')
    ax.set_title('Consensus R over Lead Time\n(higher = more concentrated)')
    ax.invert_xaxis()

    # P2: Circular error vs days_before
    ax = axes[0, 1]
    x2 = agg['days_before'].values[::-1]
    ax.plot(x2, agg['mean_ce'].values[::-1], 's-', color='tomato',
            linewidth=2, markersize=6)
    ax.axhline(30, color='green', linestyle='--', label='Operational (30°)')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Circular Error (°)')
    ax.set_title('Directional Accuracy over Lead Time')
    ax.legend(fontsize=9)
    ax.invert_xaxis()

    # P3: Pairwise spread vs days_before
    ax = axes[0, 2]
    ax.plot(x2, agg['mean_spread'].values[::-1], '^-', color='purple',
            linewidth=2, markersize=6)
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Mean Pairwise Station Spread (°)')
    ax.set_title('Inter-Station Spread over Lead Time')
    ax.invert_xaxis()

    # P4: Per-event R trajectory (spaghetti plot)
    ax = axes[1, 0]
    for eid, grp in list(df_temporal.groupby('event_id'))[:20]:
        grp_s = grp.sort_values('days_before', ascending=False)
        ax.plot(grp_s['days_before'], grp_s['R'],
                alpha=0.3, linewidth=1, color='steelblue')
    ax.plot(agg['days_before'], agg['mean_R'], 'k-', linewidth=3, label='Mean R')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('R')
    ax.set_title('Per-Event R Trajectories (20 events)')
    ax.legend(); ax.invert_xaxis()

    # P5: Bootstrap distribution
    rng = np.random.default_rng(42)
    days_arr = df_temporal['days_before'].values
    R_arr    = df_temporal['R'].values
    n        = len(days_arr)
    boot = [stats.spearmanr(
                days_arr[rng.choice(n, n, replace=True)],
                -R_arr[rng.choice(n, n, replace=True)])[0]
            for _ in range(2000)]
    boot = [b for b in boot if not np.isnan(b)]
    ax = axes[1, 1]
    ax.hist(boot, bins=40, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='rho=0')
    ax.axvline(results['obs_rho'], color='green', linestyle='-',
               linewidth=2, label=f'Observed rho={results["obs_rho"]:.3f}')
    ax.axvline(results['bootstrap_ci_lower'], color='orange',
               linestyle=':', label='95% CI')
    ax.axvline(results['bootstrap_ci_upper'], color='orange', linestyle=':')
    ax.set_xlabel('Bootstrap Spearman rho')
    ax.set_ylabel('Count')
    ax.set_title('Bootstrap Distribution of rho')
    ax.legend(fontsize=8)

    # P6: Statistics summary text
    ax = axes[1, 2]
    ax.axis('off')
    summary = (
        f"AZ8R: REAL CONSENSUS VALIDATION\n"
        f"{'='*40}\n\n"
        f"Data:\n"
        f"  M5+ events: {df_temporal['event_id'].nunique()}\n"
        f"  Observations: {len(df_temporal)}\n"
        f"  Stations: {', '.join(sorted(df_temporal['stations'].str.split(',').explode().unique()))}\n\n"
        f"Tests (H0: R does not increase near EQ):\n\n"
        f"  Spearman rho = {results['spearman_rho']:.4f}\n"
        f"  p (asymptotic) = {results['spearman_p']:.4f}\n"
        f"  Permutation p = {results['permutation_p']:.4f}\n"
        f"  Bootstrap 95% CI = [{ci_lo:.4f}, {ci_hi:.4f}]\n"
        f"  CI excludes 0: {results['ci_excludes_zero']}\n\n"
        f"  Pearson r = {results['pearson_r']:.4f}\n"
        f"  Kendall tau = {results['kendall_tau']:.4f}\n\n"
        f"  Event-level mean rho = {results['event_level_mean_rho']:.4f}\n"
        f"  Event-level t-test p = {results['event_level_t_p']:.4f}\n"
    )
    color = ('lightgreen' if results['ci_excludes_zero'] else
             'lightyellow' if results['spearman_rho'] > 0.2 else 'lightcoral')
    ax.text(0.03, 0.97, summary, transform=ax.transAxes,
            fontsize=9, fontfamily='monospace', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))

    plt.tight_layout()
    out = FIG_DIR / 'az8r_consensus_validation.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


# =============================================================================
# Main
# =============================================================================

def main():
    print('='*70)
    print('  AZ8R — REAL CONSENSUS TEMPORAL VALIDATION')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print(f'  Checkpoint: {V95_CKPT.name}')
    print(f'  TOP4 stations: {TOP4}')
    print('='*70)

    ckpt_sha = sha256_file(V95_CKPT)
    print(f'  SHA256: {ckpt_sha[:32]}...')

    # Load model
    print('\n  Loading V9.5 model...')
    model, azimuth_fn = load_model()
    print(f'  Model: {model.__class__.__name__}')

    # Load catalog
    catalog = pd.read_csv(CATALOG)
    if 'Event ID' in catalog.columns:
        catalog = catalog.rename(columns={'Event ID':'event_id','Date time':'timestamp'})
    catalog['timestamp'] = pd.to_datetime(catalog['timestamp'],errors='coerce',utc=True)
    catalog['date_str']  = catalog['timestamp'].dt.strftime('%Y%m%d')
    lc = next(c for c in catalog.columns if 'lat' in c.lower())
    lo = next(c for c in catalog.columns if 'lon' in c.lower())
    mc = next((c for c in catalog.columns if c.lower().startswith('mag')), None)
    dc = next((c for c in catalog.columns if 'depth' in c.lower()), None)
    catalog = catalog.rename(columns={lc:'event_lat', lo:'event_lon'})
    if mc: catalog = catalog.rename(columns={mc:'magnitude'})
    if dc: catalog = catalog.rename(columns={dc:'depth'})

    m5_events = catalog[catalog['magnitude'] >= 5.0].copy()
    print(f'\n  M5+ events: {len(m5_events)}')

    # Build H5 index
    h5_index = build_h5_index(H5_DIR)
    print(f'  H5 dates available: {len(h5_index)}'
          f'  ({sorted(h5_index.keys())[0]}–{sorted(h5_index.keys())[-1]})')

    # Run real inference
    print('\n  Running temporal consensus inference...')
    df_temporal = build_temporal_consensus(model, azimuth_fn, m5_events, h5_index)

    if len(df_temporal) == 0:
        print('[ERROR] No temporal data collected.')
        return

    # Save raw data
    df_temporal.to_csv(DEBUG / 'consensus_temporal_validation.csv', index=False)
    print(f'  Saved: consensus_temporal_validation.csv ({len(df_temporal)} rows)')

    # Statistical tests
    print('\n  Running statistical tests...')
    results = run_statistical_tests(df_temporal)
    agg = results.pop('agg')
    agg.to_csv(DEBUG / 'az8r_aggregated.csv', index=False)

    # Print aggregated results
    print(f'\n  Lead-time consensus table:')
    print(f'  {"days_before":>12} {"mean_R":>8} {"std_R":>7} '
          f'{"mean_CE":>8} {"n":>5}')
    print('  ' + '-'*48)
    for _, r in agg.sort_values('days_before', ascending=False).iterrows():
        print(f'  {int(r["days_before"]):>12} {r["mean_R"]:>8.5f} '
              f'{r["std_R"]:>7.5f} {r["mean_ce"]:>8.1f}° {int(r["n"]):>5}')

    print(f'\n  Statistical tests:')
    print(f'    Spearman rho  = {results["spearman_rho"]:+.4f}  p={results["spearman_p"]:.4f}')
    print(f'    Pearson r     = {results["pearson_r"]:+.4f}  p={results["pearson_p"]:.4f}')
    print(f'    Kendall tau   = {results["kendall_tau"]:+.4f}  p={results["kendall_p"]:.4f}')
    print(f'    Permutation p = {results["permutation_p"]:.4f}')
    print(f'    Bootstrap CI  = [{results["bootstrap_ci_lower"]:.4f},'
          f'{results["bootstrap_ci_upper"]:.4f}]')
    print(f'    CI excl. 0    = {results["ci_excludes_zero"]}')
    print(f'    Event rho avg = {results["event_level_mean_rho"]:+.4f}'
          f'  t-test p={results["event_level_t_p"]:.4f}')

    # Verdict
    rho = results['spearman_rho']
    perm_p = results['permutation_p']
    ci_ex  = results['ci_excludes_zero']

    if ci_ex and perm_p < 0.05:
        verdict = 'CONSENSUS_STRENGTHENS_CONFIRMED'
        tier = 'PAPER_GRADE'
    elif rho > 0.3 and perm_p < 0.10:
        verdict = 'CONSENSUS_STRENGTHENS_PROBABLE'
        tier = 'EXPLORATORY'
    elif rho > 0:
        verdict = 'WEAK_POSITIVE_TREND'
        tier = 'INCONCLUSIVE'
    else:
        verdict = 'NO_CONSENSUS_DYNAMICS'
        tier = 'NEGATIVE'

    print(f'\n  AZ8R_VERDICT = {verdict}')
    print(f'  AZ8R_TIER    = {tier}')

    # Save bootstrap and permutation
    rng = np.random.default_rng(42)
    days_arr = df_temporal['days_before'].values
    R_arr    = df_temporal['R'].values
    n        = len(days_arr)
    boot_rhos = [stats.spearmanr(
        days_arr[rng.choice(n, n, replace=True)],
        -R_arr[rng.choice(n, n, replace=True)])[0]
        for _ in range(5000)]
    pd.DataFrame({'bootstrap_rho': boot_rhos}).to_csv(
        DEBUG / 'consensus_bootstrap.csv', index=False)

    perm_rhos = [stats.spearmanr(rng.permutation(days_arr), -R_arr)[0]
                 for _ in range(5000)]
    pd.DataFrame({'permutation_rho': perm_rhos}).to_csv(
        DEBUG / 'consensus_permutation.csv', index=False)

    # Visualization
    make_az8r_visualization(df_temporal, agg, results)

    # Full report
    final = {
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'checkpoint_sha256': ckpt_sha,
        'n_events': int(df_temporal['event_id'].nunique()),
        'n_observations': len(df_temporal),
        'stations': TOP4,
        'statistics': results,
        'verdict': verdict,
        'tier': tier,
    }
    json.dump(final, open(DEBUG/'az8r_results.json','w'), indent=2)

    report = f"""# AZ8R — Real Consensus Temporal Validation Report

**Date:** {datetime.datetime.now(datetime.timezone.utc).isoformat()[:10]}
**Checkpoint:** {V95_CKPT.name} (SHA256: {ckpt_sha[:32]}...)
**Stations:** {', '.join(TOP4)}
**Events:** {int(df_temporal['event_id'].nunique())} M5+ events
**Observations:** {len(df_temporal)} station-day records

## Verdict

```
AZ8R_VERDICT = {verdict}
AZ8R_TIER    = {tier}
```

## Statistical Results

| Test | Statistic | p-value |
|------|-----------|---------|
| Spearman rho | {results["spearman_rho"]:+.4f} | {results["spearman_p"]:.4f} |
| Pearson r | {results["pearson_r"]:+.4f} | {results["pearson_p"]:.4f} |
| Kendall tau | {results["kendall_tau"]:+.4f} | {results["kendall_p"]:.4f} |
| Permutation test | — | {results["permutation_p"]:.4f} |
| Bootstrap 95% CI | [{results["bootstrap_ci_lower"]:.4f}, {results["bootstrap_ci_upper"]:.4f}] | CI excl. 0: {results["ci_excludes_zero"]} |
| Event-level mean rho | {results["event_level_mean_rho"]:+.4f} | t-test p={results["event_level_t_p"]:.4f} |

## Interpretation

{"**CONFIRMED:** Network directional consensus strengthens before M5+ earthquakes (real HDF5 inference)." if tier == "PAPER_GRADE" else "**INCONCLUSIVE:** Trend observed but not statistically confirmed."}

This {'supports' if rho > 0 else 'does not support'} the hypothesis that geomagnetic
network self-organization precedes seismic events.

## Scientific Claim Status

- Spatio-temporal consensus precursor: {"SUPPORTED" if tier in ["PAPER_GRADE","EXPLORATORY"] else "NOT SUPPORTED"}
- Bootstrap validated: {"YES" if results["ci_excludes_zero"] else "NO"}
- Permutation validated: {"YES" if perm_p < 0.05 else "NO"}
"""
    (DEBUG / 'AZ8R_FINAL_REPORT.md').write_text(report, encoding='utf-8')
    print(f'  Saved: AZ8R_FINAL_REPORT.md')
    print('='*70)


if __name__ == '__main__':
    main()
