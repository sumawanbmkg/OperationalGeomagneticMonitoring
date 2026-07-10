"""H3.6E — Event-Level Stability Audit for YOG cx_higuchi
=======================================================
E1: Leave-One-Event-Out (LOEO)
E2: Remove 2018 event specifically
E3: Bootstrap events (1000 replicates, event-level resampling)

Gate: ALL 3 must PASS to call YOG a plausible precursor candidate.
"""
import pandas as pd
import numpy as np
import warnings, time
warnings.filterwarnings('ignore')

# === Config ===
DATA_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
CATALOG_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv'
OUT_DIR = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'

N_BOOTSTRAP = 1000
STATION = 'YOG'
FEATURE = 'cx_higuchi'

def compute_d(pre_vals, bl_vals):
    n1, n2 = len(pre_vals), len(bl_vals)
    if n1 < 3 or n2 < 3:
        return 0.0
    se = np.sqrt(pre_vals.var(ddof=1)/n1 + bl_vals.var(ddof=1)/n2)
    return (pre_vals.mean() - bl_vals.mean()) / se if se > 1e-12 else 0.0

# === Load data ===
print('Loading data...', flush=True)
t0 = time.time()
df = pd.read_csv(DATA_PATH)
df['date_str'] = df['date'].astype(str)
df['t_start_dt'] = pd.to_datetime(df['date_str'], format='%Y%m%d') + pd.to_timedelta(df['t_start'], unit='s')
df['midpoint'] = df['t_start_dt'] + pd.Timedelta(minutes=30)
df['midpoint_sec'] = df['midpoint'].astype(np.int64) // 10**9

ev = pd.read_csv(CATALOG_PATH)
ev['datetime'] = pd.to_datetime(ev['datetime'])
ev_big = ev[ev['Magnitude'] >= 5.5].copy().sort_values('datetime').reset_index(drop=True)
ev_big['ts_sec'] = ev_big['datetime'].astype(np.int64) // 10**9
ev_big['year'] = ev_big['datetime'].dt.year

t_min = df['t_start_dt'].min()
t_max = df['t_start_dt'].max()
print(f'Loaded in {time.time()-t0:.1f}s', flush=True)
print(f'Data range: {t_min} to {t_max}')
print(f'M>=5.5 events total: {len(ev_big)}')

# Filter to YOG
sdf = df[df['station'] == STATION].copy()
print(f'YOG windows: {len(sdf)}')

# =====================================================
# Vectorized pipeline for YOG
# =====================================================
def assign_nearest_vectorized(sdf, event_list, delta_min=-14, delta_max=2):
    """Returns DataFrame with delta_days, event_idx, and feature values."""
    if len(sdf) == 0 or len(event_list) == 0:
        return pd.DataFrame()
    w_sec = sdf['midpoint_sec'].values.astype(np.int64)
    e_sec = event_list['ts_sec'].values.astype(np.int64)
    deltas = (w_sec[:, np.newaxis] - e_sec[np.newaxis, :]) / 86400.0
    in_range = (deltas >= delta_min) & (deltas <= delta_max)
    dists = np.abs(deltas)
    dists[~in_range] = np.inf
    best_idx = np.argmin(dists, axis=1)
    best_dist = np.take_along_axis(deltas, best_idx[:, np.newaxis], axis=1).squeeze()
    has_match = np.isfinite(np.take_along_axis(np.abs(deltas), best_idx[:, np.newaxis], axis=1).squeeze())
    result = sdf[[FEATURE]].copy()
    result['delta_days'] = best_dist
    result['has_match'] = has_match
    result['event_idx'] = best_idx
    return result[result['has_match']].reset_index(drop=True)

def run_pipeline(sdf, event_list):
    """Return d_obs for cx_higuchi on YOG."""
    wedf = assign_nearest_vectorized(sdf, event_list)
    if len(wedf) < 20:
        return 0.0, 0, 0, 0
    pre = wedf.loc[(wedf['delta_days'] >= -7) & (wedf['delta_days'] < 0)]
    bl = wedf.loc[(wedf['delta_days'] >= -14) & (wedf['delta_days'] < -7)]
    n_pre = len(pre)
    n_bl = len(bl)
    if n_pre < 3 or n_bl < 3:
        return 0.0, n_pre, n_bl, wedf['event_idx'].nunique()
    d = compute_d(pre[FEATURE].values, bl[FEATURE].values)
    return d, n_pre, n_bl, wedf['event_idx'].nunique()

# =====================================================
# REFERENCE: All events
# =====================================================
print('\n' + '='*70)
print('REFERENCE: YOG cx_higuchi with ALL events')
print('='*70)
d_all, n_pre, n_bl, n_ev = run_pipeline(sdf, ev_big)
print(f'  d_all = {d_all:.4f}  n_pre={n_pre}  n_bl={n_bl}  events={n_ev}')

# =====================================================
# E1: Leave-One-Event-Out
# =====================================================
print('\n' + '='*70)
print('H3.6E-1: Leave-One-Event-Out')
print('='*70)

loeo_results = []
print(f'\n  Event list ({len(ev_big)} events):')
for i, row in ev_big.iterrows():
    print(f'    [{i}] {row["datetime"].strftime("%Y-%m-%d")} M{row["Magnitude"]}')

print(f'\n  {"Removed":>20s} {"d_obs":>10s} {"n_pre":>8s} {"n_bl":>8s} {"events":>8s}')
print('  ' + '-'*60)

loeo_ds = []
for i in range(len(ev_big)):
    # Remove event i
    ev_loeo = ev_big.drop(index=i).reset_index(drop=True)
    d, np_, nb, ne = run_pipeline(sdf, ev_loeo)
    loeo_ds.append(d)
    ev_info = f'[{i}] {ev_big.iloc[i]["datetime"].strftime("%Y-%m-%d")}'
    print(f'  {ev_info:>20s} {d:>10.4f} {np_:>8d} {nb:>8d} {ne:>8d}')
    loeo_results.append({'removed_idx': i, 'removed_date': ev_big.iloc[i]['datetime'], 'd': d, 'n_pre': np_, 'n_bl': nb, 'n_events': ne})

loeo_ds = np.array(loeo_ds)
d_min = loeo_ds.min()
d_max = loeo_ds.max()
d_mean = loeo_ds.mean()
d_std = loeo_ds.std()
cv = d_std / max(abs(d_mean), 1e-12) * 100

print(f'\n  Summary:')
print(f'    d_all      = {d_all:.4f}')
print(f'    d_min      = {d_min:.4f}')
print(f'    d_max      = {d_max:.4f}')
print(f'    d_mean     = {d_mean:.4f}')
print(f'    d_std      = {d_std:.4f}')
print(f'    CV(d)      = {cv:.1f}%')

e1_pass = (abs(d_min) > 3) and (cv < 30)
print(f'  Gate: d_min > 3? {"PASS" if abs(d_min) > 3 else "FAIL"} (d_min={abs(d_min):.3f})')
print(f'  Gate: CV < 30%? {"PASS" if cv < 30 else "FAIL"} (CV={cv:.1f}%)')
print(f'  E1 = {"PASS" if e1_pass else "FAIL"}')

# =====================================================
# E2: Remove 2018 event specifically
# =====================================================
print('\n' + '='*70)
print('H3.6E-2: Remove 2018 Event')
print('='*70)

# Find 2018 events (should be just 1)
ev_2018 = ev_big[ev_big['year'] == 2018]
n_2018 = len(ev_2018)
print(f'  2018 events: {n_2018}')
for i, row in ev_2018.iterrows():
    print(f'    [{i}] {row["datetime"].strftime("%Y-%m-%d")} M{row["Magnitude"]}')

ev_no_2018 = ev_big[ev_big['year'] != 2018].reset_index(drop=True)
d_no_2018, np_no, nb_no, ne_no = run_pipeline(sdf, ev_no_2018)

print(f'\n  d_all         = {d_all:.4f}')
print(f'  d_no_2018     = {d_no_2018:.4f}')
print(f'  delta         = {d_no_2018 - d_all:.4f} ({abs(d_no_2018 - d_all) / max(abs(d_all), 1e-12) * 100:.1f}% change)')
print(f'  n_pre         = {np_no}')
print(f'  n_bl          = {nb_no}')
print(f'  n_events      = {ne_no}')

# Interpretation
if abs(d_no_2018) <= 1:
    e2_verdict = 'ARTIFACT (signal collapses to 0-1)'
elif abs(d_no_2018) <= 6:
    e2_verdict = 'SIGNAL SURVIVES (d=3-6)'
else:
    e2_verdict = 'VERY ROBUST (d>6)'

e2_pass = abs(d_no_2018) > 3
print(f'\n  Verdict: {e2_verdict}')
print(f'  E2 = {"PASS" if e2_pass else "FAIL"}')

# =====================================================
# E3: Bootstrap events (event-level resampling)
# =====================================================
print('\n' + '='*70)
print(f'H3.6E-3: Bootstrap Events ({N_BOOTSTRAP} replicates)')
print('='*70)

t0 = time.time()
bootstrap_ds = []
rng = np.random.default_rng(42)
n_events = len(ev_big)

for b in range(N_BOOTSTRAP):
    # Sample events WITH replacement, same count
    boot_idx = rng.integers(0, n_events, size=n_events)
    ev_boot = ev_big.iloc[boot_idx].reset_index(drop=True)
    d_boot, _, _, _ = run_pipeline(sdf, ev_boot)
    bootstrap_ds.append(d_boot)
    if (b + 1) % 200 == 0:
        elapsed = time.time() - t0
        rate = (b + 1) / elapsed
        eta = (N_BOOTSTRAP - b - 1) / rate
        print(f'  {b+1}/{N_BOOTSTRAP} done ({elapsed:.0f}s, ETA {eta:.0f}s)', flush=True)

bootstrap_ds = np.array(bootstrap_ds)
lo = np.percentile(bootstrap_ds, 2.5)
hi = np.percentile(bootstrap_ds, 97.5)
bs_mean = bootstrap_ds.mean()
bs_std = bootstrap_ds.std()
bs_median = np.median(bootstrap_ds)

print(f'\n  Bootstrap results ({N_BOOTSTRAP} replicates):')
print(f'    Mean d     = {bs_mean:.4f}')
print(f'    Median d   = {bs_median:.4f}')
print(f'    Std d      = {bs_std:.4f}')
print(f'    95% CI     = [{lo:.4f}, {hi:.4f}]')
print(f'    CI width   = {hi - lo:.4f}')

# Stability: CI width should be < 10 (not too wide)
# And CI should not span zero
ci_spans_zero = lo < 0 < hi
ci_width = hi - lo
e3_pass = (not ci_spans_zero) and (ci_width < 10)
print(f'  Gate: CI does not span 0? {"PASS" if not ci_spans_zero else "FAIL"}')
print(f'  Gate: CI width < 10? {"PASS" if ci_width < 10 else "FAIL"} (width={ci_width:.2f})')
print(f'  E3 = {"PASS" if e3_pass else "FAIL"}')

# =====================================================
# FINAL DECISION
# =====================================================
print('\n\n' + '='*70)
print('H3.6E — FINAL DECISION')
print('='*70)
print(f'Sation: {STATION}')
print(f'Feature: {FEATURE}')
print()
print(f'  H3.6D (from H3.6D-1/2/3): PASS')
print(f'  H3.6E-1 (LOEO):           {"PASS" if e1_pass else "FAIL"}')
print(f'  H3.6E-2 (No 2018):        {"PASS" if e2_pass else "FAIL"}')
print(f'  H3.6E-3 (Bootstrap):      {"PASS" if e3_pass else "FAIL"}')
print()

all_e_pass = e1_pass and e2_pass and e3_pass
final_verdict = 'PLAUSIBLE PRECURSOR' if all_e_pass else 'REJECTED'

if final_verdict == 'PLAUSIBLE PRECURSOR':
    print(f'  *** FINAL: {final_verdict} ***')
    print(f'')
    print(f'  Implikasi:')
    print(f'  "cx_higuchi di stasiun YOG menunjukkan perubahan konsisten')
    print(f'   sebelum kejadian M>=5.5 dalam horizon 7 hari."')
    print(f'')
    print(f'  Layak untuk H3.7 (per-station modeling) dan analisis')
    print(f'  geofisika lebih mendalam.')
else:
    print(f'  *** FINAL: {final_verdict} ***')
    print(f'')
    fails = []
    if not e1_pass: fails.append('E1')
    if not e2_pass: fails.append('E2')
    if not e3_pass: fails.append('E3')
    print(f'  Failed gates: {", ".join(fails)}')
    print(f'')
    if not e2_pass and abs(d_no_2018) <= 1:
        print(f'  YOG cx_higuchi didominasi oleh 1 event 2018.')
        print(f'  Tanpa event tsb, signal = {d_no_2018:.2f} (artifact).')
    print(f'')
    print(f'  Kesimpulan: TIDAK ada bukti precursor yang konsisten.')
    print(f'  Proyek tidak dilanjutkan ke H3.7 untuk target M45_y1d.')

print(f'\nH3.6E done.')
