"""H3.6C — Temporal Drift Audit
================================
Plot candidate feature values over time (2018-2023)
to detect regime shifts that could inflate Cohen's d.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# === Config ===
DATA_PATH = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv'
OUT_DIR = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1'

CANDIDATES = {
    'MLB': ['cx_higuchi', 'dyn_hurst'],
    'YOG': ['cx_higuchi'],
    'SCN': ['sp_power_Pc4', 'sp_power_Pc5'],
}

# === Load ===
df = pd.read_csv(DATA_PATH)
df['date_str'] = df['date'].astype(str)
df['t_start_dt'] = pd.to_datetime(df['date_str'], format='%Y%m%d') + pd.to_timedelta(df['t_start'], unit='s')

# Add year-month and year-quarter columns
df['ym'] = df['t_start_dt'].dt.to_period('M')
df['yq'] = df['t_start_dt'].dt.to_period('Q')
df['year'] = df['t_start_dt'].dt.year

print(f'Data range: {df["t_start_dt"].min()} to {df["t_start_dt"].max()}')
print(f'Years present: {sorted(df["year"].unique())}')
print()

for station, features in CANDIDATES.items():
    sdf = df[df['station'] == station].copy()
    print(f'{"="*60}')
    print(f'STATION: {station}  ({len(sdf)} windows)')
    print(f'{"="*60}')

    for feat in features:
        print(f'\n  Feature: {feat}')

        # === 1. Monthly time series ===
        monthly = sdf.groupby('ym')[feat].agg(['mean', 'median', 'std', 'count'])
        quarterly = sdf.groupby('yq')[feat].agg(['mean', 'median', 'std', 'count'])

        # Convert period index to datetime for plotting
        monthly_idx = monthly.index.to_timestamp()
        quarterly_idx = quarterly.index.to_timestamp()

        # === 2. Yearly summary ===
        yearly = sdf.groupby('year')[feat].agg(['mean', 'median', 'std', 'count'])
        print(f'    Yearly stats:')
        for yr, row in yearly.iterrows():
            print(f'      {int(yr)}: mean={row["mean"]:.4f}  median={row["median"]:.4f}  '
                  f'std={row["std"]:.4f}  n={int(row["count"])}')

        # === 3. First half vs second half ===
        mid_date = sdf['t_start_dt'].median()
        first = sdf[sdf['t_start_dt'] <= mid_date][feat]
        second = sdf[sdf['t_start_dt'] > mid_date][feat]

        if len(first) > 0 and len(second) > 0:
            # Cohen's d between first/second half
            n1, n2 = len(first), len(second)
            pooled_se = np.sqrt(first.var(ddof=1)/n1 + second.var(ddof=1)/n2)
            d_half = (first.mean() - second.mean()) / pooled_se if pooled_se > 1e-12 else 0
            print(f'    First half vs second half d = {d_half:.4f}')
            print(f'    First half: mean={first.mean():.4f}  n={n1}')
            print(f'    Second half: mean={second.mean():.4f}  n={n2}')

        # === 4. Plot ===
        fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)

        # Top: monthly mean with ±1 std band
        ax = axes[0]
        ax.fill_between(monthly_idx,
                        monthly['mean'] - monthly['std'],
                        monthly['mean'] + monthly['std'],
                        alpha=0.2, color='steelblue')
        ax.plot(monthly_idx, monthly['mean'], color='steelblue', linewidth=1.2, marker='o', markersize=2)
        ax.set_title(f'{station} — {feat}  Monthly Mean ± 1 Std', fontsize=12)
        ax.set_ylabel(feat)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.axvline(x=mid_date, color='r', linestyle='--', alpha=0.4, label=f'Median={mid_date.date()}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Middle: quarterly median with count (sample size)
        ax = axes[1]
        ax.plot(quarterly_idx, quarterly['median'], color='darkorange', linewidth=1.5, marker='s', markersize=4)
        ax.set_title(f'{station} — {feat}  Quarterly Median', fontsize=12)
        ax.set_ylabel(feat)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        # Add count labels
        for i, (idx, row) in enumerate(quarterly.iterrows()):
            if i % 2 == 0:  # label every other to avoid clutter
                ax.annotate(f'n={int(row["count"])}',
                            (quarterly_idx[i], row['median']),
                            xytext=(0, 8), textcoords='offset points',
                            fontsize=6, alpha=0.7, ha='center')

        ax.axvline(x=mid_date, color='r', linestyle='--', alpha=0.4)
        ax.grid(True, alpha=0.3)

        # Bottom: monthly count of windows
        ax = axes[2]
        ax.bar(monthly_idx, monthly['count'], width=20, color='gray', alpha=0.6)
        ax.set_title(f'{station} — {feat}  Monthly Window Count', fontsize=12)
        ax.set_ylabel('Count')
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = rf'{OUT_DIR}\h3_6c_drift_{station.lower()}_{feat}.png'
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f'    Plot saved -> {plot_path}')
    print()

# === Cross-station comparison for cx_higuchi (if exists in multiple stations) ===
fig, ax = plt.subplots(figsize=(14, 6))
for station in ['MLB', 'YOG']:
    sdf = df[df['station'] == station].copy()
    if 'cx_higuchi' not in sdf.columns:
        continue
    monthly = sdf.groupby('ym')['cx_higuchi'].mean()
    monthly_idx = monthly.index.to_timestamp()
    ax.plot(monthly_idx, monthly.values, label=f'{station} cx_higuchi', linewidth=1.2, marker='.', markersize=2)

ax.set_title('Cross-station Monthly Mean: cx_higuchi', fontsize=13)
ax.set_ylabel('cx_higuchi')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
cross_path = rf'{OUT_DIR}\h3_6c_drift_cross_cx_higuchi.png'
plt.savefig(cross_path, dpi=150)
plt.close()
print(f'Cross-station plot saved -> {cross_path}')

print('\nH3.6C done.')
