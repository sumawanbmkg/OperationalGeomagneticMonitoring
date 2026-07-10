"""H3.6D — Negative Control Suite
=================================
D-1: Random Date Control (100 iterations)
D-2: Time-Shift Control (+90, +180, +365 days)
D-3: Year-Stratified Control (same-year baseline vs precursor)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# === Config ===
DATA_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
CATALOG_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv'
OUT_DIR = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'

N_PERM = 1000
N_RANDOM = 100
SHIFT_DAYS = [90, 180, 365]

STATIONS = ['SCN', 'MLB', 'YOG']  # skip SBG (no priority features)
CANDIDATES = {
    'MLB': ['cx_higuchi', 'dyn_hurst'],
    'YOG': ['cx_higuchi'],
    'SCN': ['sp_power_Pc4', 'sp_power_Pc5'],
}

def compute_d(pre_vals, bl_vals):
    """Welch's d"""
    n1, n2 = len(pre_vals), len(bl_vals)
    if n1 < 3 or n2 < 3:
        return 0.0
    se = np.sqrt(pre_vals.var(ddof=1)/n1 + bl_vals.var(ddof=1)/n2)
    return (pre_vals.mean() - bl_vals.mean()) / se if se > 1e-12 else 0.0

# === Load data ===
df = pd.read_csv(DATA_PATH)
df['date_str'] = df['date'].astype(str)
df['t_start_dt'] = pd.to_datetime(df['date_str'], format='%Y%m%d') + pd.to_timedelta(df['t_start'], unit='s')
df['midpoint'] = df['t_start_dt'] + pd.Timedelta(minutes=30)
df['year'] = df['t_start_dt'].dt.year

ev = pd.read_csv(CATALOG_PATH)
ev['datetime'] = pd.to_datetime(ev['datetime'])
ev_big = ev[ev['Magnitude'] >= 5.5].copy().sort_values('datetime').reset_index(drop=True)
ev_big['year'] = ev_big['datetime'].dt.year

# Data time range
t_min = df['t_start_dt'].min()
t_max = df['t_start_dt'].max()
print(f'Data range: {t_min} to {t_max}')
print(f'M>=5.5 events: {len(ev_big)}')
print(f'Event years: {sorted(ev_big["year"].unique())}')

# Get valid random date window (exclude +/-30 days around real events)
event_dates = ev_big['datetime'].values
for i in range(365 * 3):  # precompute
    pass  # will do in loop

def assign_nearest_event(windows_df, event_list, delta_min=-14, delta_max=2):
    """Nearest-event assignment. Returns DataFrame with columns: window_idx, event_idx, delta_days, feature values."""
    records = []
    ev_array = event_list['datetime'].values.astype('datetime64[ns]').astype(np.int64) // 10**9
    for widx, wrow in windows_df.iterrows():
        t_mid_sec = int(wrow['midpoint'].timestamp())
        deltas = (t_mid_sec - ev_array) / 86400.0
        in_range = (deltas >= delta_min) & (deltas <= delta_max)
        if in_range.any():
            dists = np.abs(deltas)
            dists[~in_range] = np.inf
            best = np.argmin(dists)
            records.append({'window_idx': widx, 'event_idx': best, 'delta_days': deltas[best]})
    return records

def h36b_pipeline(sdf, features, event_list):
    """Run H3.6B pipeline on a station's data, return per-feature d_obs and stats."""
    results = []
    records = assign_nearest_event(sdf, event_list)
    if len(records) < 20:
        return results

    wedf = pd.DataFrame(records)
    for feat in features:
        pre_w = wedf.loc[(wedf['delta_days'] >= -7) & (wedf['delta_days'] < 0), feat].values if feat in wedf.columns else np.array([])
        bl_w = wedf.loc[(wedf['delta_days'] >= -14) & (wedf['delta_days'] < -7), feat].values if feat in wedf.columns else np.array([])
        if feat not in wedf.columns:
            # need to copy feature values
            pass
        if len(pre_w) < 3 or len(bl_w) < 3:
            results.append({'feature': feat, 'd_obs': 0, 'n_pre': len(pre_w), 'n_bl': len(bl_w), 'n_events': wedf['event_idx'].nunique()})
            continue
        d_obs = compute_d(pre_w, bl_w)
        results.append({'feature': feat, 'd_obs': d_obs, 'n_pre': len(pre_w), 'n_bl': len(bl_w), 'n_events': wedf['event_idx'].nunique()})
    return results

# Copy feature values into wedf
def assign_nearest_with_features(windows_df, event_list, features, delta_min=-14, delta_max=2):
    records = []
    ev_array = event_list['datetime'].values.astype('datetime64[ns]').astype(np.int64) // 10**9
    for widx, wrow in windows_df.iterrows():
        t_mid_sec = int(wrow['midpoint'].timestamp())
        deltas = (t_mid_sec - ev_array) / 86400.0
        in_range = (deltas >= delta_min) & (deltas <= delta_max)
        if in_range.any():
            dists = np.abs(deltas)
            dists[~in_range] = np.inf
            best = np.argmin(dists)
            rec = {'window_idx': widx, 'event_idx': best, 'delta_days': deltas[best]}
            for feat in features:
                rec[feat] = wrow[feat]
            records.append(rec)
    return records

def pipeline_full(sdf, features, event_list):
    """Full H3.6B pipeline. Returns list of dicts with feature, d_obs, n_pre, n_bl, n_events."""
    results = []
    records = assign_nearest_with_features(sdf, event_list, features)
    if len(records) < 20:
        return results

    wedf = pd.DataFrame(records)
    for feat in features:
        if feat not in wedf.columns:
            continue
        pre_w = wedf.loc[(wedf['delta_days'] >= -7) & (wedf['delta_days'] < 0), feat].values
        bl_w = wedf.loc[(wedf['delta_days'] >= -14) & (wedf['delta_days'] < -7), feat].values
        if len(pre_w) < 3 or len(bl_w) < 3:
            results.append({'feature': feat, 'd_obs': 0.0, 'n_pre': len(pre_w), 'n_bl': len(bl_w), 'n_events': wedf['event_idx'].nunique()})
            continue
        d_obs = compute_d(pre_w, bl_w)
        results.append({'feature': feat, 'd_obs': d_obs, 'n_pre': len(pre_w), 'n_bl': len(bl_w), 'n_events': wedf['event_idx'].nunique()})
    return results

# ======================================================================
# REFERENCE: Real event d_obs
# ======================================================================
print('\n' + '='*70)
print('REFERENCE — Real event d_obs (from H3.6B)')
print('='*70)

real_d = {}
for station in STATIONS:
    sdf = df[df['station'] == station].copy()
    features = CANDIDATES.get(station, [])
    if not features:
        continue
    res = pipeline_full(sdf, features, ev_big)
    for r in res:
        key = (station, r['feature'])
        real_d[key] = r['d_obs']
        print(f'  {station} {r["feature"]:>15s}: d={r["d_obs"]:.4f}  n_pre={r["n_pre"]}  n_bl={r["n_bl"]}  events={r["n_events"]}')

# ======================================================================
# D-1: Random Date Control (100 iterations)
# ======================================================================
print('\n' + '='*70)
print('H3.6D-1 — Random Date Control')
print('='*70)

random_d_results = {k: [] for k in real_d.keys()}

for it in range(N_RANDOM):
    # Generate random pseudo-events (same count as real)
    # Exclude +/-30 days from real events
    date_range_days = (t_max - t_min).total_seconds() / 86400.0
    for attempt in range(1000):
        random_days = np.random.uniform(0, date_range_days, size=len(ev_big))
        random_dates = t_min + pd.to_timedelta(random_days, unit='D')

        # Check no random date within 30 days of any real event
        ok = True
        for rd in random_dates:
            diffs = np.abs((ev_big['datetime'] - rd).dt.total_seconds() / 86400.0)
            if diffs.min() < 30:
                ok = False
                break
        if ok:
            break

    pseudo_ev = ev_big.copy()
    pseudo_ev['datetime'] = random_dates.values

    for station in STATIONS:
        sdf = df[df['station'] == station].copy()
        features = CANDIDATES.get(station, [])
        if not features:
            continue
        res = pipeline_full(sdf, features, pseudo_ev)
        for r in res:
            key = (station, r['feature'])
            if key in random_d_results:
                random_d_results[key].append(r['d_obs'])

    if (it + 1) % 20 == 0:
        print(f'  Iteration {it+1}/{N_RANDOM} done')

# Print results
print(f'\n  {"Station":>6s} {"Feature":>15s} {"Real d":>8s} {"Rand mean":>10s} {"Rand std":>10s} {"95th pctl":>10s} {"Pass?":>8s}')
print('  ' + '-'*75)

d1_passed = {}
for key in sorted(real_d.keys()):
    station, feat = key
    r_d = real_d[key]
    rnd = np.array(random_d_results[key])
    if len(rnd) == 0:
        print(f'  {station:>6s} {feat:>15s} {r_d:>8.4f} {"N/A":>10s} {"N/A":>10s} {"N/A":>10s} {"N/A":>8s}')
        d1_passed[key] = None
        continue
    rnd_mean = np.mean(np.abs(rnd))
    rnd_std = np.std(rnd)
    rnd_95 = np.percentile(np.abs(rnd), 95)
    passed = np.abs(r_d) > rnd_95
    d1_passed[key] = passed
    print(f'  {station:>6s} {feat:>15s} {r_d:>8.4f} {rnd_mean:>10.4f} {rnd_std:>10.4f} {rnd_95:>10.4f} {"PASS" if passed else "FAIL":>8s}')

# Plot D-1
for key in sorted(real_d.keys()):
    station, feat = key
    rnd = np.array(random_d_results[key])
    if len(rnd) == 0:
        continue
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(rnd, bins=40, alpha=0.7, color='steelblue', edgecolor='white', label='Random date d')
    ax.axvline(real_d[key], color='red', linewidth=2, label=f'Real d={real_d[key]:.2f}')
    ax.axvline(np.percentile(np.abs(rnd), 95) if real_d[key] > 0 else -np.percentile(np.abs(rnd), 95),
               color='orange', linestyle='--', linewidth=1.5, label='95th percentile')
    ax.set_title(f'H3.6D-1 {station} {feat} — Random vs Real')
    ax.set_xlabel("Cohen's d")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = rf'{OUT_DIR}\h3_6d1_{station.lower()}_{feat}.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  Plot -> {path}')

# ======================================================================
# D-2: Time-Shift Control
# ======================================================================
print('\n' + '='*70)
print('H3.6D-2 — Time-Shift Control')
print('='*70)

shift_d_results = {k: {} for k in real_d.keys()}

for shift in SHIFT_DAYS:
    shifted_ev = ev_big.copy()
    shifted_ev['datetime'] = shifted_ev['datetime'] + pd.Timedelta(days=shift)
    # Clamp to data range
    shifted_ev['datetime'] = shifted_ev['datetime'].clip(lower=t_min, upper=t_max)

    print(f'\n  Shift = +{shift} days')
    for station in STATIONS:
        sdf = df[df['station'] == station].copy()
        features = CANDIDATES.get(station, [])
        if not features:
            continue
        res = pipeline_full(sdf, features, shifted_ev)
        for r in res:
            key = (station, r['feature'])
            if key in shift_d_results:
                shift_d_results[key][shift] = r['d_obs']

print(f'\n  {"Station":>6s} {"Feature":>15s} {"Real d":>8s}', end='')
for s in SHIFT_DAYS:
    print(f' {"+"+str(s)+"d":>10s}', end='')
print(f' {"Pass?":>8s}')
print('  ' + '-'*65)

d2_passed = {}
for key in sorted(real_d.keys()):
    station, feat = key
    r_d = real_d[key]
    line = f'  {station:>6s} {feat:>15s} {r_d:>8.4f}'
    any_shifted_exceeds = False
    for s in SHIFT_DAYS:
        sd = shift_d_results[key].get(s, 0)
        line += f' {sd:>10.4f}'
        if abs(sd) >= abs(r_d):
            any_shifted_exceeds = True
    passed = not any_shifted_exceeds
    d2_passed[key] = passed
    line += f' {"PASS" if passed else "FAIL":>8s}'
    print(line)

# ======================================================================
# D-3: Year-Stratified Control
# ======================================================================
print('\n' + '='*70)
print('H3.6D-3 — Year-Stratified Control')
print('='*70)

d3_passed = {}
d3_results = {}

for station in STATIONS:
    sdf = df[df['station'] == station].copy()
    features = CANDIDATES.get(station, [])
    if not features:
        continue

    # Get events per year
    events_by_year = ev_big.groupby('year')
    years_with_events = sorted(ev_big['year'].unique())

    print(f'\n  Station: {station}')
    print(f'  Event years: {years_with_events}')

    for feat in features:
        all_strat_d = []
        year_details = []

        for yr in events_by_year:
            yr_events = yr[1]  # DataFrame for this year
            yr_windows = sdf[sdf['year'] == yr[0]]

            if len(yr_windows) < 20:
                print(f'    {feat} {yr[0]}: SKIP (n_windows={len(yr_windows)})')
                continue

            # Run pipeline with only this year's events
            res = pipeline_full(yr_windows, [feat], yr_events)
            if res and res[0]['n_pre'] >= 3 and res[0]['n_bl'] >= 3:
                d_strat = res[0]['d_obs']
                all_strat_d.append(d_strat)
                year_details.append({
                    'year': yr[0],
                    'd': d_strat,
                    'n_pre': res[0]['n_pre'],
                    'n_bl': res[0]['n_bl'],
                    'n_events': res[0]['n_events'],
                })
                print(f'    {feat} {yr[0]}: d={d_strat:.4f}  n_pre={res[0]["n_pre"]}  n_bl={res[0]["n_bl"]}  events={res[0]["n_events"]}')
            else:
                n_pre = res[0]['n_pre'] if res else 0
                n_bl = res[0]['n_bl'] if res else 0
                print(f'    {feat} {yr[0]}: SKIP (insufficient data, pre={n_pre}, bl={n_bl})')

        # Also compute same-year baseline vs cross-year baseline
        # For comparison: what was real d?
        key = (station, feat)
        real = real_d.get(key, 0)

        if all_strat_d:
            mean_strat = np.mean(all_strat_d)
            # If stratified d is much smaller than real d, drift is the explanation
            d3_passed[key] = abs(mean_strat) > 0.5 and abs(mean_strat) > abs(real) * 0.2
            d3_results[key] = {'strat_d': all_strat_d, 'year_details': year_details, 'mean': mean_strat}
            print(f'    SUMMARY: real_d={real:.4f}  stratified_mean={mean_strat:.4f}  ratio={abs(mean_strat)/abs(real)*100:.1f}%')
        else:
            d3_passed[key] = None
            d3_results[key] = None
            print(f'    SUMMARY: no valid year-stratified results')

# ======================================================================
# FINAL DECISION TABLE
# ======================================================================
print('\n\n' + '='*70)
print('H3.6D — FINAL DECISION TABLE')
print('='*70)
print(f'{"Station":>6s} {"Feature":>15s} {"Real d":>8s} {"D-1":>8s} {"D-2":>8s} {"D-3":>8s} {"VERDICT":>16s}')
print('-'*80)

all_verdicts = {}
for key in sorted(real_d.keys()):
    station, feat = key
    r_d = real_d[key]

    d1 = d1_passed.get(key)
    d2 = d2_passed.get(key)
    d3 = d3_passed.get(key)

    # All three must pass
    if d1 is None or d2 is None or d3 is None:
        verdict = 'INCONCLUSIVE'
    elif d1 and d2 and d3:
        verdict = 'PLAUSIBLE precursor'
    else:
        verdict = 'TEMPORAL ARTIFACT'

    # Also check if any fail
    fails = []
    if d1 == False: fails.append('D1')
    if d2 == False: fails.append('D2')
    if d3 == False: fails.append('D3')

    if fails:
        verdict = f'ARTIFACT ({",".join(fails)} fail)'

    all_verdicts[key] = verdict
    d1_str = 'PASS' if d1 else ('FAIL' if d1 == False else 'N/A')
    d2_str = 'PASS' if d2 else ('FAIL' if d2 == False else 'N/A')
    d3_str = 'PASS' if d3 else ('FAIL' if d3 == False else 'N/A')
    print(f'{station:>6s} {feat:>15s} {r_d:>8.4f} {d1_str:>8s} {d2_str:>8s} {d3_str:>8s} {verdict:>16s}')

print(f'\nGates:')
print(f'  D-1: |d_real| > 95th percentile of random date d')
print(f'  D-2: |d_real| > |d_shifted| for all shifts')
print(f'  D-3: Year-stratified d retains significance (|d| > 0.5)')

print(f'\nH3.6D done.')
