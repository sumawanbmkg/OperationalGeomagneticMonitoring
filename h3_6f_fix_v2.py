"""H3.6F FIX v2 — Multi-label window-to-event assignment
==========================================================
Bug: nearest-neighbor assignment → 27/30 events have n_bl=0
Fix: Each window contributes to ALL events where delta ∈ [DELTA_BL[0], DELTA_PRE[1])
"""
import pandas as pd
import numpy as np
import warnings, time, json
from scipy import stats
warnings.filterwarnings('ignore')

# === Config ===
DATA_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
CATALOG_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv'
STATION = 'YOG'
FEATURE = 'cx_higuchi'
DELTA_PRE = (-7, 0)
DELTA_BL  = (-14, -7)

# === Load ===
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

print(f'Loaded in {time.time()-t0:.1f}s')
print(f'Events M>=5.5: {len(ev_big)}')

sdf = df[df['station'] == STATION].copy()
print(f'YOG windows: {len(sdf)}')

# === FIX: Multi-label assignment ===
# For each window, find ALL events where delta ∈ [DELTA_BL[0], DELTA_PRE[1])
w_sec = sdf['midpoint_sec'].values.astype(np.int64)
e_sec = ev_big['ts_sec'].values.astype(np.int64)
deltas_all = (w_sec[:, np.newaxis] - e_sec[np.newaxis, :]) / 86400.0

# Boolean mask: True where delta is in valid range for that event
valid_mask = (deltas_all >= DELTA_BL[0]) & (deltas_all < DELTA_PRE[1])

print(f'\n=== MULTI-LABEL ASSIGNMENT ===')
print(f'Total window-event pairs in range: {valid_mask.sum()}')
print(f'Windows matched to >=1 event: {(valid_mask.any(axis=1)).sum()} / {len(sdf)}')

# Per-event statistics
event_results = []
for idx, erow in ev_big.iterrows():
    # Windows where this event is in valid range
    ev_window_mask = valid_mask[:, idx]
    ev_deltas = deltas_all[ev_window_mask, idx]
    
    pre_mask_ev = (ev_deltas >= DELTA_PRE[0]) & (ev_deltas < DELTA_PRE[1])
    bl_mask_ev  = (ev_deltas >= DELTA_BL[0]) & (ev_deltas < DELTA_BL[1])
    
    n_pre = pre_mask_ev.sum()
    n_bl = bl_mask_ev.sum()
    
    if n_pre >= 3 and n_bl >= 3:
        w_indices = np.where(ev_window_mask)[0]
        pre_indices = w_indices[pre_mask_ev]
        bl_indices = w_indices[bl_mask_ev]
        
        pre_vals = sdf.iloc[pre_indices][FEATURE].values
        bl_vals = sdf.iloc[bl_indices][FEATURE].values
        se = np.sqrt(pre_vals.var(ddof=1)/n_pre + bl_vals.var(ddof=1)/n_bl)
        d = (pre_vals.mean() - bl_vals.mean()) / se if se > 1e-12 else 0.0
        delta_mean = pre_vals.mean() - bl_vals.mean()
        pre_mean = pre_vals.mean()
        bl_mean = bl_vals.mean()
    else:
        d = np.nan
        delta_mean = np.nan
        pre_mean = np.nan
        bl_mean = np.nan
    
    event_results.append({
        'idx': idx,
        'date': erow['datetime'].strftime('%Y-%m-%d'),
        'magnitude': erow['Magnitude'],
        'n_pre': n_pre,
        'n_bl': n_bl,
        'pre_mean': pre_mean,
        'bl_mean': bl_mean,
        'delta_mean': delta_mean,
        'd': d,
    })

er_df = pd.DataFrame(event_results)

# === F1: Per-Event Effect Size Table ===
print('\n' + '='*70)
print('F1: Per-Event Effect Size Table (MULTI-LABEL)')
print('='*70)
print(f'\n  {"Date":>12s} {"Mag":>6s} {"n_pre":>6s} {"n_bl":>6s} {"pre_mean":>10s} {"bl_mean":>10s} {"delta":>10s} {"d":>8s}')
print('  ' + '-'*78)
for _, row in er_df.iterrows():
    d_str = f'{row["d"]:.4f}' if not np.isnan(row['d']) else 'N/A'
    delta_str = f'{row["delta_mean"]:.6f}' if not np.isnan(row['delta_mean']) else 'N/A'
    pre_str = f'{row["pre_mean"]:.6f}' if not np.isnan(row['pre_mean']) else 'N/A'
    bl_str = f'{row["bl_mean"]:.6f}' if not np.isnan(row['bl_mean']) else 'N/A'
    print(f'  {row["date"]:>12s} {row["magnitude"]:>6.2f} {row["n_pre"]:>6d} {row["n_bl"]:>6d} {pre_str:>10s} {bl_str:>10s} {delta_str:>10s} {d_str:>8s}')

valid_events = er_df.dropna(subset=['d'])
n_total = len(er_df)
n_valid = len(valid_events)
n_positive_d = (valid_events['d'] > 0).sum()
n_negative_d = (valid_events['d'] < 0).sum()

print(f'\n  Summary:')
print(f'    Total events:         {n_total}')
print(f'    Events with data:     {n_valid}')
print(f'    Events with d > 0:    {n_positive_d}')
print(f'    Events with d < 0:    {n_negative_d}')
if n_valid > 0:
    print(f'    Fraction positive:    {n_positive_d/n_valid:.1%}')

# === F2: Direction Consistency ===
print('\n' + '='*70)
print('F2: Direction Consistency')
print('='*70)

directions = valid_events['delta_mean'].values
direction_positive = (directions > 0).sum()
direction_negative = (directions < 0).sum()

print(f'\n  Direction (cx_higuchi_pre - cx_higuchi_base):')
print(f'    Positive (increase):  {direction_positive}')
print(f'    Negative (decrease):  {direction_negative}')
if n_valid > 0:
    print(f'    Fraction positive:    {direction_positive/n_valid:.1%}')

if n_valid >= 3:
    binom_p = stats.binomtest(direction_positive, n_valid, 0.5, alternative='greater').pvalue if direction_positive > 0 else 1.0
    print(f'    Binomial p (greater): {binom_p:.6f}')
    print(f'    Median delta:         {np.median(directions):.6f}')
    print(f'    Mean delta:           {np.mean(directions):.6f}')

f2_pass = (direction_positive / n_valid >= 0.8) if n_valid > 0 else False
print(f'\n  F2 Gate: >= 80% positive? {"PASS" if f2_pass else "FAIL"} ({direction_positive}/{n_valid})')

# === F3: Magnitude Dependence ===
print('\n' + '='*70)
print('F3: Magnitude Dependence')
print('='*70)

mags = valid_events['magnitude'].values
deltas = valid_events['delta_mean'].values

if len(mags) >= 3:
    r_pearson, p_pearson = stats.pearsonr(mags, deltas)
    r_spearman, p_spearman = stats.spearmanr(mags, deltas)
else:
    r_pearson, p_pearson = np.nan, np.nan
    r_spearman, p_spearman = np.nan, np.nan

print(f'\n  Events with valid data: {len(mags)}')
print(f'  Magnitude range:       [{mags.min():.2f}, {mags.max():.2f}]')
print(f'  Delta range:           [{deltas.min():.6f}, {deltas.max():.6f}]')
print(f'\n  Pearson r:  {r_pearson:.4f}  (p={p_pearson:.4f})')
print(f'  Spearman r: {r_spearman:.4f}  (p={p_spearman:.4f})')

median_mag = np.median(mags)
high_mag = deltas[mags >= median_mag]
low_mag = deltas[mags < median_mag]
print(f'\n  High-mag events (M>={median_mag:.2f}): n={len(high_mag)}, mean delta={np.mean(high_mag):.6f}')
print(f'  Low-mag events  (M<{median_mag:.2f}):  n={len(low_mag)}, mean delta={np.mean(low_mag):.6f}')

f3_pass = (r_spearman > 0) if not np.isnan(r_spearman) else False
print(f'\n  F3 Gate: Positive rank correlation? {"PASS" if f3_pass else "FAIL"} (r={r_spearman:.4f})')

# === Autocorrelation ===
print('\n' + '='*70)
print('AUTOCORRELATION CHECK')
print('='*70)

yog_ts = sdf.sort_values('midpoint_sec')[FEATURE].values
if len(yog_ts) > 50:
    acf1 = np.corrcoef(yog_ts[:-1], yog_ts[1:])[0, 1]
    lag24 = 24
    acf24 = np.corrcoef(yog_ts[:-lag24], yog_ts[lag24:])[0, 1] if len(yog_ts) > lag24 else np.nan
    lag168 = 168
    acf168 = np.corrcoef(yog_ts[:-lag168], yog_ts[lag168:])[0, 1] if len(yog_ts) > lag168 else np.nan
    
    print(f'  Lag-1 ACF:   {acf1:.4f}')
    print(f'  Lag-24 ACF:  {acf24:.4f}  (1 day)')
    print(f'  Lag-168 ACF: {acf168:.4f}  (7 days)')
    
    n = len(yog_ts)
    n_eff_approx = n * (1 - acf1) / (1 + acf1) if abs(acf1) < 1 else 1
    print(f'  Approx n_eff (lag-1 adjusted): {n_eff_approx:.0f} / {n}')
    
    autocorr_ok = abs(acf168) < 0.5
    print(f'  Autocorrelation gate (ACF@7d < 0.5): {"PASS" if autocorr_ok else "FAIL"}')
else:
    print('  Insufficient data')
    autocorr_ok = False

# === Window Count Balance ===
print('\n' + '='*70)
print('WINDOW COUNT BALANCE (AGGREGATE)')
print('='*70)

all_pre = 0
all_bl = 0
for idx in range(len(ev_big)):
    ev_mask = valid_mask[:, idx]
    ev_d = deltas_all[ev_mask, idx]
    all_pre += ((ev_d >= DELTA_PRE[0]) & (ev_d < DELTA_PRE[1])).sum()
    all_bl += ((ev_d >= DELTA_BL[0]) & (ev_d < DELTA_BL[1])).sum()

print(f'  Total pre windows (all events):  {all_pre}')
print(f'  Total BL windows (all events):   {all_bl}')
if all_bl > 0:
    print(f'  Ratio (pre/BL):                  {all_pre/all_bl:.3f}')
    print(f'  Imbalance gate (<2x):            {"PASS" if all_pre/all_bl < 2 else "FAIL"}')

# === FINAL ===
print('\n\n' + '='*70)
print('H3.6F v2 (MULTI-LABEL) — FINAL DECISION')
print('='*70)
print(f'Station: {STATION}')
print(f'Feature: {FEATURE}')
print()
print(f'  F1 (event-level effects):  {n_valid}/{n_total} events have data, {n_positive_d}/{n_valid} positive')
print(f'  F2 (direction consistency): {"PASS" if f2_pass else "FAIL"} ({direction_positive}/{n_valid} = {direction_positive/n_valid:.0%})')
print(f'  F3 (magnitude dependence):  {"PASS" if f3_pass else "FAIL"} (r={r_spearman:.4f})')
print(f'  Autocorrelation:            {"PASS" if autocorr_ok else "FAIL"}')
print()

all_pass = f2_pass and autocorr_ok
verdict = 'PROCEED TO H3.7' if all_pass else 'REVISE'

if verdict == 'PROCEED TO H3.7':
    print(f'  *** FINAL: {verdict} ***')
else:
    print(f'  *** FINAL: {verdict} ***')

# Save results
results = {
    'station': STATION,
    'feature': FEATURE,
    'method': 'multi_label',
    'n_events_total': int(n_total),
    'n_events_with_data': int(n_valid),
    'n_positive': int(n_positive_d),
    'f2_pass': bool(f2_pass),
    'f3_pass': bool(f3_pass),
    'autocorr_ok': bool(autocorr_ok),
    'r_spearman': float(r_spearman) if not np.isnan(r_spearman) else None,
    'verdict': verdict,
    'events': er_df.to_dict(orient='records'),
}

out_path = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\h3_6f_v2_results.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f'\nResults saved to: {out_path}')
print('H3.6F v2 done.')
