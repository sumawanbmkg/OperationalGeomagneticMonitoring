"""H3.6B — Deduplicated Trajectory + Permutation Test
====================================================
1. Nearest-event assignment (1 window = 1 event max)
2. Recompute event-aligned trajectories
3. Permutation test (1000x) for Cohen's d
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# === Config ===
DATA_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
CATALOG_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv'
OUT_DIR = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'
N_PERM = 1000

STATIONS = ['SCN', 'MLB', 'SBG', 'YOG']

# Priority features per station (user-specified)
PRIORITY = {
    'MLB': ['cx_higuchi', 'dyn_sampen', 'dyn_hurst'],
    'SCN': ['sp_power_Pc5', 'sp_power_Pc4'],
    'SBG': [],
    'YOG': ['cx_higuchi'],
}

# === Load data ===
df = pd.read_csv(DATA_PATH)
df['date_str'] = df['date'].astype(str)
df['t_start_dt'] = pd.to_datetime(df['date_str'], format='%Y%m%d') + pd.to_timedelta(df['t_start'], unit='s')
df['midpoint'] = df['t_start_dt'] + pd.Timedelta(minutes=30)

ev = pd.read_csv(CATALOG_PATH)
ev['datetime'] = pd.to_datetime(ev['datetime'])
ev_big = ev[ev['Magnitude'] >= 5.5].copy().sort_values('datetime').reset_index(drop=True)

print(f'Feature matrix: {len(df)} rows, {df.station.nunique()} stations')
print(f'M>=5.5 catalog events: {len(ev_big)}')

all_results = []

for station in STATIONS:
    print(f'\n{"="*70}')
    print(f'STATION: {station}')
    print(f'{"="*70}')

    features = PRIORITY.get(station, [])
    if not features:
        print('  No priority features specified — skip')
        continue

    sdf = df[df['station'] == station].copy()
    print(f'  Total windows: {len(sdf)}')

    # === Step 1: Nearest-event assignment (deduplication) ===
    records = []  # one per window with an event within [-14, +2] days
    for widx, wrow in sdf.iterrows():
        t_mid = wrow['midpoint']

        best_eidx, best_delta, best_dist = None, None, np.inf
        for eidx, evrow in ev_big.iterrows():
            t_event = evrow['datetime']
            delta = (t_mid - t_event).total_seconds() / 86400.0
            if -14 <= delta <= 2:
                dist = abs(delta)
                if dist < best_dist:
                    best_dist = dist
                    best_eidx = eidx
                    best_delta = delta

        if best_eidx is not None:
            rec = {
                'window_idx': widx,
                'event_idx': best_eidx,
                'delta_days': best_delta,
            }
            for f in features:
                rec[f] = wrow[f]
            records.append(rec)

    wedf = pd.DataFrame(records)
    n_dedup = len(wedf)

    # Count unique events that contributed
    n_uniq_events = wedf['event_idx'].nunique() if n_dedup > 0 else 0

    print(f'  Windows with nearest-event assignment: {n_dedup}')
    print(f'  Unique events contributing: {n_uniq_events} / {len(ev_big)}')

    if n_dedup < 20:
        print('  SKIP — insufficient windows')
        continue

    # === Step 2: Recompute trajectory (0.5-day bins) ===
    bin_width = 0.5
    bins = np.arange(-14, 2.5, bin_width)
    bin_centers = bins[:-1] + bin_width / 2
    bin_labels = np.digitize(wedf['delta_days'].values, bins) - 1

    bin_means = pd.DataFrame({'bin_center': bin_centers})
    for feat in features:
        vals = []
        for b in range(len(bins) - 1):
            mask = bin_labels == b
            vals.append(wedf.loc[mask, feat].mean() if mask.sum() > 0 else np.nan)
        bin_means[feat] = vals
        bin_means[f'{feat}_count'] = [(bin_labels == b).sum() for b in range(len(bins) - 1)]

    # Z-score for plotting
    for feat in features:
        mu = bin_means[feat].mean()
        sd = bin_means[feat].std(ddof=0)
        bin_means[f'{feat}_z'] = ((bin_means[feat] - mu) / sd) if sd > 0 else 0.0

    # Plot trajectories
    plt.figure(figsize=(12, 8))
    for feat in features:
        vals = bin_means[f'{feat}_z'].values
        plt.plot(bin_centers, vals, label=feat, marker='o', markersize=3, linewidth=1.5)

    plt.axvline(0, color='k', linestyle='--', alpha=0.5, label='Event (T=0)')
    plt.axvline(-7, color='r', linestyle=':', alpha=0.3, label='-7d boundary')
    plt.axhline(0, color='gray', alpha=0.3)
    plt.xlabel('Days relative to event')
    plt.ylabel('Feature value (z-score)')
    plt.title(f'H3.6B Deduplicated — {station} ({n_uniq_events} events, {n_dedup} windows)')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = rf'{OUT_DIR}\h3_6b_trajectory_{station.lower()}.png'
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f'  Plot saved -> {plot_path}')

    # === Step 2b: Observed effect size (bin-level) ===
    pre_mask_bin = (bin_centers >= -7) & (bin_centers < 0)
    bl_mask_bin = (bin_centers >= -14) & (bin_centers < -7)

    print(f'\n  -- Observed effect (bin-level) --')
    for feat in features:
        pre_v = bin_means.loc[pre_mask_bin, feat].dropna().values
        bl_v = bin_means.loc[bl_mask_bin, feat].dropna().values
        if len(pre_v) < 2 or len(bl_v) < 2:
            print(f'    {feat:>20s}: insufficient bins')
            continue

        pooled_se = np.sqrt(pre_v.var(ddof=1) / len(pre_v) + bl_v.var(ddof=1) / len(bl_v))
        d_obs = (pre_v.mean() - bl_v.mean()) / pooled_se if pooled_se > 1e-12 else 0.0
        pct_change = ((pre_v.mean() - bl_v.mean()) / abs(bl_v.mean())) * 100 if abs(bl_v.mean()) > 1e-12 else 0.0
        print(f'    {feat:>20s}: pre={pre_v.mean():.4f}  bl={bl_v.mean():.4f}  '
              f'd={d_obs:.4f}  pct={pct_change:+.2f}%')

    # === Step 3: Permutation test (window-level) ===
    print(f'\n  -- Permutation test ({N_PERM} iterations) --')
    perm_results = []

    for feat in features:
        pre_w = wedf.loc[(wedf['delta_days'] >= -7) & (wedf['delta_days'] < 0), feat].values
        bl_w = wedf.loc[(wedf['delta_days'] >= -14) & (wedf['delta_days'] < -7), feat].values

        if len(pre_w) < 3 or len(bl_w) < 3:
            print(f'    {feat:>20s}: insufficient windows (pre={len(pre_w)}, bl={len(bl_w)})')
            continue

        # Observed d (window-level, Welch's t approx)
        n1, n2 = len(pre_w), len(bl_w)
        pooled_se_obs = np.sqrt(pre_w.var(ddof=1) / n1 + bl_w.var(ddof=1) / n2)
        d_obs_raw = (pre_w.mean() - bl_w.mean()) / pooled_se_obs if pooled_se_obs > 1e-12 else 0.0

        # Permute: shuffle pre/bl labels
        all_vals = np.concatenate([pre_w, bl_w])
        perm_d = np.zeros(N_PERM)
        for k in range(N_PERM):
            np.random.shuffle(all_vals)
            p1 = all_vals[:n1]
            p2 = all_vals[n1:]
            se_p = np.sqrt(p1.var(ddof=1) / n1 + p2.var(ddof=1) / n2)
            perm_d[k] = (p1.mean() - p2.mean()) / se_p if se_p > 1e-12 else 0.0

        # Two-sided p-value
        p_val = np.mean(np.abs(perm_d) >= np.abs(d_obs_raw))
        z_score = (d_obs_raw - perm_d.mean()) / perm_d.std() if perm_d.std() > 1e-12 else 0.0

        # Gate verdict
        if p_val < 0.01 and abs(d_obs_raw) > 0.5:
            verdict = 'STRONG'
        elif p_val < 0.05 and abs(d_obs_raw) > 0.3:
            verdict = 'MODERATE'
        else:
            verdict = 'WEAK / artifact'

        perm_results.append({
            'station': station,
            'feature': feat,
            'n_pre': n1,
            'n_bl': n2,
            'pre_mean': pre_w.mean(),
            'bl_mean': bl_w.mean(),
            'd_obs': d_obs_raw,
            'p_value': p_val,
            'z_score': z_score,
            'null_mean': perm_d.mean(),
            'null_std': perm_d.std(),
            'verdict': verdict,
        })

        print(f'    {feat:>20s}: d={d_obs_raw:.4f}  p={p_val:.4f}  '
              f'z={z_score:.2f}  null=({perm_d.mean():.4f} +- {perm_d.std():.4f})  -> {verdict}')

    # === Print interval means table ===
    print(f'\n  -- Interval means (deduplicated, original scale) --')
    intervals = [(-14, -7), (-7, -3), (-3, 0), (0, 2)]
    header = f'  {"Interval":>10s}'
    for f in features:
        header += f'  {f:>20s}'
    print(header)
    for lo, hi in intervals:
        mask = (bin_centers >= lo) & (bin_centers < hi)
        line = f'  [{lo:>3}, {hi:>3})'
        for f in features:
            vals = bin_means.loc[mask, f].dropna().values
            line += f'  {vals.mean():>20.4f}' if len(vals) > 0 else f'  {"":>20s}'
        print(line)

    all_results.extend(perm_results)

# === Final summary table ===
print(f'\n\n{"="*70}')
print('H3.6B — FINAL VERDICT TABLE')
print(f'{"="*70}')
print(f'{"Station":>6s}  {"Feature":>20s}  {"d_obs":>8s}  {"p_val":>8s}  {"z_score":>7s}  {"n_pre":>6s}  {"n_bl":>6s}  {"Verdict":>16s}')
print('-' * 85)
for r in all_results:
    print(f'{r["station"]:>6s}  {r["feature"]:>20s}  {r["d_obs"]:>8.4f}  {r["p_value"]:>8.4f}  '
          f'{r["z_score"]:>7.2f}  {r["n_pre"]:>6d}  {r["n_bl"]:>6d}  {r["verdict"]:>16s}')

print(f'\nGates: STRONG (p<0.01, |d|>0.5) | MODERATE (p<0.05, |d|>0.3) | WEAK (else)')
print(f'\nH3.6B done.')
