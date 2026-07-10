"""H3.6A v2 Precursor Trajectory Audit — Alignment by Earthquake Event Time
========================================================================
For each M>=5.5 event in catalog, find all windows within [-14, +2] days of
the event time, for each station. Then compute mean feature trajectory
aligned to event time (T=0).
Fixes: previous version only used positive windows, causing empty baseline.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# === Load window data ===
df = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv')
df['date_str'] = df['date'].astype(str)
df['t_start_dt'] = pd.to_datetime(df['date_str'], format='%Y%m%d') + pd.to_timedelta(df['t_start'], unit='s')
df['t_end_dt'] = df['t_start_dt'] + pd.Timedelta(minutes=60)  # 1hr window
df['midpoint'] = df['t_start_dt'] + pd.Timedelta(minutes=30)

# === Load catalog ===
ev = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv')
ev['datetime'] = pd.to_datetime(ev['datetime'])
print(f'Catalog: {len(ev)} events')

# Filter M>=5.5
ev_big = ev[ev['Magnitude'] >= 5.5].copy()
print(f'M>=5.5 events: {len(ev_big)}')
print(ev_big[['datetime', 'Magnitude', 'Latitude', 'Longitude', 'Depth']].to_string())

# For each station, compute aligned trajectory
STATIONS = ['SCN', 'MLB', 'SBG', 'YOG']
FEATURES = ['cx_higuchi', 'dyn_sampen', 'dyn_hurst', 'dyn_dfa_alpha', 'sp_power_Pc4', 'sp_power_Pc5']
FEATURES = [f for f in FEATURES if f in df.columns]
WINDOW_DAYS = 16  # [-14, +2]
LEAD_DAYS = 7  # for label reference

for STATION in STATIONS:
    print(f'\n{"="*70}')
    print(f'STATION: {STATION}')
    print(f'{"="*70}')
    
    sdf = df[df['station'] == STATION].copy()
    
    # Collect all window data aligned to event times
    aligned_data = []  # list of (delta_days, feature_vector, event_idx)
    
    for eidx, evrow in ev_big.iterrows():
        t_event = evrow['datetime']
        
        # Find windows within [-14, +2] days of this event
        window_lo = t_event - pd.Timedelta(days=WINDOW_DAYS//2 + 2)  # -16
        window_hi = t_event + pd.Timedelta(days=3)  # +3
        
        candidates = sdf[(sdf['midpoint'] >= window_lo) & (sdf['midpoint'] <= window_hi)].copy()
        
        for _, wrow in candidates.iterrows():
            delta = (wrow['midpoint'] - t_event).total_seconds() / 86400.0
            if -WINDOW_DAYS/2 <= delta <= 2:  # -14 to +2
                aligned_data.append({
                    'delta_days': delta,
                    'event_idx': eidx,
                    'is_positive': wrow[f'y_M55_y7d'] == 1,
                    **{f: wrow[f] for f in FEATURES}
                })
    
    adf = pd.DataFrame(aligned_data)
    print(f'Total aligned windows (across all events): {len(adf)}')
    if len(adf) == 0:
        print('  SKIP — no aligned windows')
        continue
    
    # Bin by delta_days, 0.5 day bins
    bin_width = 0.5
    bins = np.arange(-14, 2.5, bin_width)
    bin_centers = bins[:-1] + bin_width/2
    
    # Compute mean per bin for each feature
    bin_labels = np.digitize(adf['delta_days'].values, bins) - 1
    
    # Per-station
    for feature in FEATURES:
        adf[f'{feature}_binned'] = np.nan
        for b in range(len(bins)-1):
            mask = bin_labels == b
            if mask.sum() > 0:
                mean_val = adf.loc[mask, feature].mean()
                adf.loc[mask, f'{feature}_binned'] = mean_val
    
    # Average feature per time bin
    bin_means = pd.DataFrame({'bin_center': bin_centers})
    for feature in FEATURES:
        bin_vals = []
        for b in range(len(bins)-1):
            mask = bin_labels == b
            if mask.sum() > 0:
                bin_vals.append(adf.loc[mask, feature].mean())
            else:
                bin_vals.append(np.nan)
        bin_means[feature] = bin_vals
        bin_means[f'{feature}_count'] = [(bin_labels == b).sum() for b in range(len(bins)-1)]
    
    # === Z-score normalization per feature for clean comparison ===
    for feature in FEATURES:
        mu = bin_means[feature].mean()
        sd = bin_means[feature].std(ddof=0)
        if sd > 0:
            bin_means[f'{feature}_z'] = (bin_means[feature] - mu) / sd
        else:
            bin_means[f'{feature}_z'] = 0.0
    
    # === Plot z-score trajectories ===
    plt.figure(figsize=(12, 8))
    for feature in FEATURES:
        vals = bin_means[f'{feature}_z'].values
        plt.plot(bin_centers, vals, label=feature, marker='o', markersize=3, linewidth=1.5)
    
    plt.axvline(0, color='k', linestyle='--', alpha=0.5, label='Event time (T=0)')
    plt.axvline(-7, color='r', linestyle=':', alpha=0.3, label='-7d (label boundary)')
    plt.axhline(0, color='gray', linestyle='-', alpha=0.3)
    plt.xlabel('Days relative to event time')
    plt.ylabel('Feature value (z-score)')
    plt.title(f'H3.6A Event-Aligned Trajectory — {STATION} ({len(ev_big)} M>=5.5 events, {len(adf)} windows)')
    plt.legend(fontsize=9, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_png = rf'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\h3_6a_trajectory_{STATION.lower()}.png'
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f'  Saved plot -> {out_png}')
    
    # === Print interval means (original scale) ===
    print(f'\n  Feature means by interval (original scale):')
    intervals = [(-14, -7), (-7, -3), (-3, 0), (0, 2)]
    print(f'  {"Interval":>10s} ', end='')
    for f in FEATURES:
        print(f'{f:>20s}', end=' ')
    print()
    for lo, hi in intervals:
        mask = (bin_centers >= lo) & (bin_centers < hi)
        print(f'  [{lo:>3}, {hi:>3}) ', end='')
        for f in FEATURES:
            vals = bin_means.loc[mask, f].values
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                print(f'{np.mean(vals):>20.4f}', end=' ')
            else:
                print(f'{"":>20s}', end=' ')
        print()
    
    # === Event Alignment Test: pre(-7,0) vs baseline(-14,-7) ===
    print(f'\n  Event Alignment Test ([-7,0) vs [-14,-7)):')
    for feature in FEATURES:
        pre_mask = (bin_centers >= -LEAD_DAYS) & (bin_centers < 0)
        bl_mask = (bin_centers >= -14) & (bin_centers < -LEAD_DAYS)
        
        pre_vals = bin_means.loc[pre_mask, feature].values
        bl_vals = bin_means.loc[bl_mask, feature].values
        pre_vals = pre_vals[~np.isnan(pre_vals)]
        bl_vals = bl_vals[~np.isnan(bl_vals)]
        
        if len(pre_vals) > 0 and len(bl_vals) > 0:
            diff = np.mean(pre_vals) - np.mean(bl_vals)
            pooled = np.sqrt(np.var(pre_vals, ddof=1)/len(pre_vals) + np.var(bl_vals, ddof=1)/len(bl_vals))
            cohens_d = diff / pooled if pooled > 0 else 0
            effect_pct = (diff / np.abs(np.mean(bl_vals))) * 100 if np.abs(np.mean(bl_vals)) > 1e-10 else 0
            print(f'    {feature:>20s}: pre={np.mean(pre_vals):.4f} base={np.mean(bl_vals):.4f} delta={diff:+.6f} d={cohens_d:.4f} pct={effect_pct:+.2f}%')
    
    # === Per-event precision check ===
    # Check how many of the 1430 positive windows are actually traceable to catalog events
    n_traced = adf['is_positive'].sum()
    n_total_pos = (sdf[f'y_M55_y7d'] == 1).sum()
    print(f'\n  Positive windows traced to events: {n_traced} / {n_total_pos} ({(n_traced/n_total_pos)*100:.1f}%)')

print(f'\nH3.6A v2 completed.')
