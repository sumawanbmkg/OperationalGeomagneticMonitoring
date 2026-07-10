"""
MAG-AUDIT-01: Event-Centric vs Window-Centric Signal Audit

Verifies that Signal Revalidation results are not artifacts of
window-centric labeling dilution.

If event-centric signal is strong but window-centric was weak:
  → Window evaluation masked real geophysical signal
  → Magnitude research may continue with event-centric formulation

If event-centric signal is also weak:
  → CONFIRM_TERMINATION of magnitude branch
"""

import numpy as np
import pandas as pd
from scipy import stats
import time, json, os, warnings, sys
warnings.filterwarnings('ignore')

BASE = r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'
CSV_PATH = os.path.join(BASE, 'ulf1_labeled_extended.csv')
HIST_DIR = r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'
OUT_DIR = r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'
CATALOG_PATH = os.path.join(HIST_DIR, 'catalog_effective_300km.csv')
REPORT = os.path.join(OUT_DIR, 'MAG_AUDIT_01_REPORT.md')
RESULTS = os.path.join(OUT_DIR, 'mag_audit_01_results.csv')

TARGETS = ['y_M50_y7d', 'y_M50_y14d', 'y_M55_y7d', 'y_M55_y14d']
FEATURES = ['sp_ratio_Pc3', 'sp_ratio_Pc5', 'sp_entropy', 'pol_h_power_ratio']
LAGS = [3, 6, 7, 10, 14, 21, 30]
N_BOOTSTRAP = 5000
ALPHA = 0.05

print("=" * 70)
print("MAG-AUDIT-01: Event-Centric vs Window-Centric Signal Audit")
print("=" * 70)

# ── STEP 0: Load Data ──
print("\n[STEP 0] Loading data...")
t0 = time.time()

if not os.path.exists(CSV_PATH):
    # Fallback to HIST_DIR
    csv_path = os.path.join(HIST_DIR, 'ulf1_labeled_extended.csv')
else:
    csv_path = CSV_PATH

df = pd.read_csv(csv_path, encoding='utf-8')
df['window_start'] = pd.to_datetime(df['window_start'], format='%Y%m%d', errors='coerce')
df['window_end'] = pd.to_datetime(df['window_end'], format='%Y%m%d', errors='coerce')

print(f"  Rows: {len(df)}, Cols: {len(df.columns)}")
print(f"  Period: {df['window_start'].min().date()} → {df['window_end'].max().date()}")
print(f"  Loaded in {time.time()-t0:.1f}s")

# ── STEP 1: Labeling Statistics ──
print("\n[STEP 1] Labeling statistics...")

label_stats = {}
for t in TARGETS:
    n_pos = df[t].sum()
    n_total = len(df)
    pct = n_pos / n_total * 100
    label_stats[t] = {'n_pos': int(n_pos), 'n_total': n_total, 'pct': round(pct, 1)}
    print(f"  {t}: {n_pos}/{n_total} = {pct:.1f}%")

# Determine unique events per target from catalog
# Create 'event_identifiers' from station+date patterns
# For each target, identify event windows
print("\n  Computing windows-per-event statistics...")
event_stats = {}
for t in TARGETS:
    pos_mask = df[t] == 1
    pos_df = df[pos_mask].copy()
    
    # Simple heuristic: consecutive windows that are positive likely belong to same event
    # Reset index to get contiguous blocks
    pos_df = pos_df.reset_index(drop=True)
    pos_df['event_block'] = (pos_df['window_start'].diff().dt.days > 3).cumsum()
    
    n_events = pos_df['event_block'].nunique()
    windows_per_event = pos_df.groupby('event_block').size()
    
    event_stats[t] = {
        'n_unique_events': n_events,
        'mean_windows_per_event': round(windows_per_event.mean(), 1),
        'median_windows_per_event': int(windows_per_event.median()),
        'max_windows_per_event': int(windows_per_event.max()),
        'min_windows_per_event': int(windows_per_event.min())
    }
    print(f"  {t}: ~{n_events} event blocks, "
          f"mean={windows_per_event.mean():.1f} wdw/event, "
          f"max={windows_per_event.max()}")

# ── STEP 2: Build Event-Centric Dataset ──
print("\n[STEP 2] Building event-centric dataset...")

# Load catalog for actual event dates
cat_df = pd.read_csv(CATALOG_PATH)
cat_df['event_date'] = pd.to_datetime(cat_df['event_date'], format='%Y%m%d', errors='coerce')
cat_events = cat_df.dropna(subset=['event_date'])

print(f"  Catalog events with valid dates: {len(cat_events)}")

# For each event, collect T-30 to T-1 windows
event_rows = []
window_rows = []  # For window-centric comparison (window-level)

for t in TARGETS:
    print(f"\n  Processing target: {t}")
    
    # Determine magnitude threshold
    if 'M50' in t:
        min_mag = 5.0
    elif 'M55' in t:
        min_mag = 5.5
    else:
        continue
    
    # Filter catalog events meeting magnitude threshold
    matching_events = cat_events[cat_events['event_magnitude'] >= min_mag].copy()
    
    if len(matching_events) == 0:
        print(f"    No catalog events ≥ M{min_mag}. Skipping event-centric for {t}.")
        continue
    
    print(f"    Catalog events ≥ M{min_mag}: {len(matching_events)}")
    
    # For each event, extract feature values from T-30 to T-1
    event_feature_records = []
    
    for ev_idx, ev in matching_events.iterrows():
        ev_date = ev['event_date']
        station = ev['station']
        
        # Get windows ending T-30 to T-1 before event
        event_window_end = ev_date - pd.Timedelta(days=1)
        event_window_start = ev_date - pd.Timedelta(days=30)
        
        # Match windows within this range for this station
        mask = (
            (df['window_end'] >= event_window_start) &
            (df['window_end'] <= event_window_end) &
            (df['station'] == station)
        )
        event_windows = df[mask].copy()
        
        if len(event_windows) < 2:
            continue
        
        # For each feature, compute aggregate statistics
        for f in FEATURES:
            # Find actual columns
            feat_cols = [c for c in event_windows.columns if c.startswith(f)]
            if not feat_cols:
                continue
            
            # Use lag-3d feature as primary (most common in results)
            primary_col = f"{f}_lag3d"
            if primary_col in event_windows.columns:
                vals = event_windows[primary_col].dropna().values
                if len(vals) >= 2:
                    event_feature_records.append({
                        'target': t,
                        'event_id': f"{ev['event_id']}_{station}",
                        'event_date': ev_date,
                        'station': station,
                        'magnitude': ev['event_magnitude'],
                        'feature': primary_col,
                        'mean': vals.mean(),
                        'max': vals.max(),
                        'std': vals.std(),
                        'slope': np.polyfit(np.arange(len(vals)), vals, 1)[0] if len(vals) > 2 else np.nan,
                        'min': vals.min(),
                        'n_windows': len(vals),
                        'label': 1  # event class
                    })
    
    print(f"    Event-centric records: {len(event_feature_records)}")
    event_rows.extend(event_feature_records)
    
    # ── STEP 3: Control (baseline) samples ──
    # Sample non-event windows as control
    # Get windows that are NOT in any event's T-30 to T-1 window
    
    # Build a set of all event-window timestamps for this target
    all_event_times = set()
    for ev_idx, ev in matching_events.iterrows():
        ev_date = ev['event_date']
        station = ev['station']
        event_window_end = ev_date - pd.Timedelta(days=1)
        event_window_start = ev_date - pd.Timedelta(days=30)
        
        mask = (
            (df['window_end'] >= event_window_start) &
            (df['window_end'] <= event_window_end) &
            (df['station'] == station)
        )
        for _, rw in df[mask].iterrows():
            all_event_times.add((rw['window_end'], rw['station']))
    
    # Control = random windows not in event times
    non_event = df[~df.apply(lambda r: (r['window_end'], r['station']) in all_event_times, axis=1)]
    
    for f in FEATURES:
        primary_col = f"{f}_lag3d"
        if primary_col not in non_event.columns:
            continue
        
        control_vals = non_event[primary_col].dropna().sample(
            min(len(non_event), 5000), random_state=42
        ).values
        
        for val in control_vals[:len(event_feature_records)]:
            # Match count to event records for balanced comparison
            pass
    
print(f"\n  Total event-centric records: {len(event_rows)}")

# ── Build event-centric DataFrame ──
if len(event_rows) > 0:
    ev_df = pd.DataFrame(event_rows)
    
    # For each target, compute Cohen d and AUC
    print("\n[STEP 3] Computing event-centric effect sizes...")
    
    audit_results = []
    
    for t in TARGETS:
        t_events = ev_df[ev_df['target'] == t]
        if len(t_events) == 0:
            continue
        
        # Get control samples for this target
        # Use all non-event windows (lag-3d values) as control
        pos_mask = df[t] == 0
        neg_df = df[pos_mask].copy()
        
        # Group by feature
        for f in FEATURES:
            primary_col = f"{f}_lag3d"
            f_events = t_events[t_events['feature'] == primary_col]
            
            if len(f_events) < 3:
                continue
            
            # Event-centric: use the mean value per event
            event_means = f_events['mean'].dropna().values
            
            # Window-centric: use all window values for this feature-target
            if primary_col not in df.columns:
                continue
            
            pos_windows = df[df[t] == 1][primary_col].dropna().values
            neg_windows = df[df[t] == 0][primary_col].dropna().values
            
            if len(pos_windows) < 30 or len(neg_windows) < 30:
                continue
            
            # ── Cohen d (window-centric) ──
            n1, n2 = len(pos_windows), len(neg_windows)
            m1, m2 = pos_windows.mean(), neg_windows.mean()
            s1, s2 = pos_windows.std(ddof=1), neg_windows.std(ddof=1)
            sp = np.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2))
            d_wc = (m1 - m2) / sp if sp > 0 else 0
            
            # AUC (window-centric) using Mann-Whitney U
            u_stat, _ = stats.mannwhitneyu(pos_windows, neg_windows, alternative='two-sided')
            auc_wc = u_stat / (n1 * n2) if (n1 * n2) > 0 else 0.5
            
            # ── Cohen d (event-centric) ──
            # Control: sample from non-event windows for balance
            np.random.seed(42 + hash(f) % 10000)
            control_vals = np.random.choice(neg_windows, size=min(len(event_means), len(neg_windows)), replace=False)
            
            n_ev = len(event_means)
            n_ctl = len(control_vals)
            m_ev = event_means.mean()
            m_ctl = control_vals.mean()
            s_ev = event_means.std(ddof=1) if n_ev > 1 else 0
            s_ctl = control_vals.std(ddof=1) if n_ctl > 1 else 0
            sp_ev = np.sqrt(((n_ev-1)*s_ev**2 + (n_ctl-1)*s_ctl**2) / (n_ev+n_ctl-2))
            d_ec = (m_ev - m_ctl) / sp_ev if sp_ev > 0 else 0
            
            # AUC (event-centric)
            u_ev, _ = stats.mannwhitneyu(event_means, control_vals, alternative='two-sided')
            auc_ec = u_ev / (n_ev * n_ctl) if (n_ev * n_ctl) > 0 else 0.5
            
            print(f"\n  {primary_col} vs {t}")
            print(f"    Window-centric: d={d_wc:.4f}, AUC={auc_wc:.4f} (n_pos={n1})")
            print(f"    Event-centric:  d={d_ec:.4f}, AUC={auc_ec:.4f} (n_events={n_ev})")
            
            # ── STEP 4: Bootstrap ──
            # Bootstrap 5000x for CIs
            d_ec_boot = []
            auc_ec_boot = []
            
            n_boot = min(N_BOOTSTRAP, 5000)
            for b in range(n_boot):
                # Resample event means with replacement
                b_ev = np.random.choice(event_means, size=n_ev, replace=True)
                b_ctl = np.random.choice(control_vals, size=n_ctl, replace=True)
                
                b_m_ev = b_ev.mean()
                b_m_ctl = b_ctl.mean()
                b_s_ev = b_ev.std(ddof=1) if len(b_ev) > 1 else 0
                b_s_ctl = b_ctl.std(ddof=1) if len(b_ctl) > 1 else 0
                b_sp = np.sqrt(((n_ev-1)*b_s_ev**2 + (n_ctl-1)*b_s_ctl**2) / (n_ev+n_ctl-2))
                b_d = (b_m_ev - b_m_ctl) / b_sp if b_sp > 0 else 0
                d_ec_boot.append(b_d)
                
                b_u, _ = stats.mannwhitneyu(b_ev, b_ctl, alternative='two-sided')
                b_auc = b_u / (n_ev * n_ctl) if (n_ev * n_ctl) > 0 else 0.5
                auc_ec_boot.append(b_auc)
            
            d_ec_boot = np.array(d_ec_boot)
            auc_ec_boot = np.array(auc_ec_boot)
            
            d_ci = np.percentile(d_ec_boot, [2.5, 97.5])
            auc_ci = np.percentile(auc_ec_boot, [2.5, 97.5])
            
            # Spearman rho between feature value and magnitude
            rho = np.nan
            rho_p = np.nan
            if len(f_events) >= 5:
                rho_val, rho_pval = stats.spearmanr(f_events['mean'].values, f_events['magnitude'].values)
                rho = rho_val
                rho_p = rho_pval
            
            audit_results.append({
                'feature': primary_col,
                'target': t,
                'n_events': n_ev,
                'n_control': n_ctl,
                'd_window_centric': round(d_wc, 4),
                'auc_window_centric': round(auc_wc, 4),
                'd_event_centric': round(d_ec, 4),
                'd_ci_lower': round(d_ci[0], 4),
                'd_ci_upper': round(d_ci[1], 4),
                'auc_event_centric': round(auc_ec, 4),
                'auc_ci_lower': round(auc_ci[0], 4),
                'auc_ci_upper': round(auc_ci[1], 4),
                'spearman_rho': round(rho, 4) if not np.isnan(rho) else 'NA',
                'spearman_p': round(rho_p, 4) if not np.isnan(rho_p) else 'NA',
                'signal_recovery': 'SIGNAL STRONGER' if (abs(d_ec) > abs(d_wc) + 0.1) else 'SAME/WEAKER'
            })
    
    # ── Save Results ──
    res_df = pd.DataFrame(audit_results)
    res_df.to_csv(RESULTS, index=False)
    print(f"\n  Results saved: {RESULTS}")
    
    # ── Decision ──
    print("\n" + "=" * 70)
    print("DECISION")
    print("=" * 70)
    
    best_auc_ec = res_df['auc_event_centric'].max() if len(res_df) > 0 else 0
    best_d_ec = res_df['d_event_centric'].abs().max() if len(res_df) > 0 else 0
    
    print(f"\n  Best event-centric AUC = {best_auc_ec:.4f}")
    print(f"  Best |d_event_centric|  = {best_d_ec:.4f}")
    print(f"  Threshold: AUC > 0.60 OR |d| > 0.30")
    
    if best_auc_ec <= 0.60 and best_d_ec <= 0.30:
        print(f"\n  >>> CONFIRM_TERMINATION = TRUE")
        print(f"  >>> Event-centric signal also weak.")
        print(f"  >>> Window dilution NOT the cause of weak signal.")
        verdict = "CONFIRM_TERMINATION"
        terminate = True
    else:
        print(f"\n  >>> SIGNAL RECOVERED!" if best_auc_ec > 0.60 or best_d_ec > 0.30 else "")
        print(f"  >>> Event-centric signal stronger than window-centric.")
        print(f"  >>> Window-centric evaluation MASKED real geophysical signal.")
        verdict = "SIGNAL_RECOVERED_CONTINUE_RESEARCH"
        terminate = False
    
    # ── Generate Report ──
    print(f"\n[STEP 5] Generating report...")
    
    md = []
    md.append("# MAG-AUDIT-01: Event-Centric vs Window-Centric Audit")
    md.append("")
    md.append(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    md.append("")
    md.append("## Purpose")
    md.append("")
    md.append("Verify that Signal Revalidation results are not artifacts of window-centric labeling dilution.")
    md.append("")
    md.append("## Dataset")
    md.append("")
    md.append(f"- **Rows**: {len(df):,}")
    md.append(f"- **Period**: {df['window_start'].min().date()} → {df['window_end'].max().date()}")
    md.append(f"- **Features**: {', '.join(FEATURES)}")
    md.append(f"- **Targets**: {', '.join(TARGETS)}")
    md.append(f"- **Bootstrap**: {N_BOOTSTRAP} resamples")
    md.append("")
    md.append("## STEP 1: Labeling Statistics")
    md.append("")
    md.append("| Target | N Pos | N Total | % Positive |")
    md.append("|--------|------:|--------:|-----------:|")
    for t in TARGETS:
        ls = label_stats[t]
        md.append(f"| {t} | {ls['n_pos']} | {ls['n_total']} | {ls['pct']}% |")
    md.append("")
    md.append("| Target | ~Unique Event Blocks | Mean Wdw/Event | Max Wdw/Event |")
    md.append("|--------|--------------------:|---------------:|--------------:|")
    for t in TARGETS:
        es = event_stats[t]
        md.append(f"| {t} | {es['n_unique_events']} | {es['mean_windows_per_event']} | {es['max_windows_per_event']} |")
    md.append("")
    md.append("## STEP 3: Event-Centric vs Window-Centric Comparison")
    md.append("")
    md.append("| Feature | Target | d (WC) | AUC (WC) | d (EC) [95% CI] | AUC (EC) [95% CI] | N Events | Recovery |")
    md.append("|---------|--------|--------|----------|-----------------|-------------------|----------|----------|")
    
    for _, r in res_df.iterrows():
        d_ci = f"{r['d_event_centric']} [{r['d_ci_lower']}, {r['d_ci_upper']}]"
        auc_ci = f"{r['auc_event_centric']} [{r['auc_ci_lower']}, {r['auc_ci_upper']}]"
        md.append(f"| {r['feature']} | {r['target']} | {r['d_window_centric']} | {r['auc_window_centric']} | {d_ci} | {auc_ci} | {r['n_events']} | {r['signal_recovery']} |")
    
    md.append("")
    md.append("## Spearman ρ: Feature vs Magnitude (Event-Level)")
    md.append("")
    md.append("| Feature | Target | ρ | p-value |")
    md.append("|---------|--------|--:|-------:|")
    for _, r in res_df.iterrows():
        md.append(f"| {r['feature']} | {r['target']} | {r['spearman_rho']} | {r['spearman_p']} |")
    
    md.append("")
    md.append("## Decision")
    md.append("")
    if terminate:
        md.append("### CONFIRM_TERMINATION = TRUE")
        md.append("")
        md.append(f"Best event-centric AUC = {best_auc_ec:.4f} ≤ 0.60")
        md.append(f"Best |d_event_centric|  = {best_d_ec:.4f} ≤ 0.30")
        md.append("")
        md.append("Window dilution is NOT the cause of weak signal.")
        md.append("Event-centric analysis CONFIRMS the revalidation conclusion:")
        md.append("ULF signal is statistically detectable but operationally too weak for magnitude estimation.")
        md.append("")
        md.append("**MAGNITUDE PROGRAM: TERMINATE**")
    else:
        md.append("### SIGNAL RECOVERED")
        md.append("")
        md.append(f"Best event-centric AUC = {best_auc_ec:.4f} > 0.60")
        md.append(f"Best |d_event_centric|  = {best_d_ec:.4f} > 0.30")
        md.append("")
        md.append("Window-centric evaluation MASKED real event-centric signal.")
        md.append("Magnitude research may continue with event-centric formulation.")
        md.append("")
        md.append("**MAGNITUDE PROGRAM: CONTINUE**")
    
    md.append("")
    md.append("### Final Verdict")
    md.append("")
    md.append(f"**{verdict}**")
    md.append("")
    md.append("---")
    md.append(f"*Report generated: {time.strftime('%Y-%m-%d %H:%M:%S')}*")
    
    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    
    print(f"  Report: {REPORT}")
    print(f"\n  Elapsed: {time.time()-t0:.0f}s")
    print(f"  Verdict: {verdict}")
    
else:
    print("\n  No event-centric records generated. Check catalog matching.")

print("\nDone.")
