import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

# Load data
csv_path = r'debug\mag_v2b_swa\ulf1\ulf1_window_meta_historical.csv'
df = pd.read_csv(csv_path)

# Ensure date is datetime
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
df['year'] = df['date'].dt.year

# Get unique stations and years
stations = df['station'].unique()
years = sorted(df['year'].unique())
print(f"Stations: {len(stations)}")
print(f"Years: {years}")

# Nominal stations (all stations in data)
nominal_stations = stations
nominal_station_count = len(nominal_stations)

# 1. station_year_coverage.csv
# For each station and year
records = []
for station in stations:
    for year in years:
        sub = df[(df['station'] == station) & (df['year'] == year)]
        available_days = sub['date'].nunique()
        # Expected days in year (account for leap year)
        if year % 400 == 0 or (year % 4 == 0 and year % 100 != 0):
            expected_days = 366
        else:
            expected_days = 365
        coverage_ratio = available_days / expected_days if expected_days > 0 else 0
        window_count = len(sub)
        records.append({
            'station': station,
            'year': year,
            'available_days': available_days,
            'expected_days': expected_days,
            'coverage_ratio': coverage_ratio,
            'window_count': window_count
        })

station_year_df = pd.DataFrame(records)
station_year_df.to_csv('station_year_coverage.csv', index=False)
print("Saved station_year_coverage.csv")

# 2. station_year_coverage.json
# Effective station count: coverage_ratio >= 0.5 for a station-year? 
# But effective_station_count is likely per year? The example doesn't specify.
# Let's compute effective stations as those with average coverage_ratio across years >= 0.5
station_avg = station_year_df.groupby('station')['coverage_ratio'].mean().reset_index()
effective_stations = station_avg[station_avg['coverage_ratio'] >= 0.5]
effective_station_count = len(effective_stations)

# Coverage statistics: overall coverage_ratio across all station-years
coverage_stats = {
    'mean': float(station_year_df['coverage_ratio'].mean()),
    'median': float(station_year_df['coverage_ratio'].median()),
    'std': float(station_year_df['coverage_ratio'].std()),
    'min': float(station_year_df['coverage_ratio'].min()),
    'max': float(station_year_df['coverage_ratio'].max()),
    'p10': float(station_year_df['coverage_ratio'].quantile(0.1)),
    'p25': float(station_year_df['coverage_ratio'].quantile(0.25)),
    'p50': float(station_year_df['coverage_ratio'].quantile(0.5)),
    'p75': float(station_year_df['coverage_ratio'].quantile(0.75)),
    'p90': float(station_year_df['coverage_ratio'].quantile(0.9))
}

# Best and worst station (by average coverage_ratio)
best_station_row = station_avg.loc[station_avg['coverage_ratio'].idxmax()]
worst_station_row = station_avg.loc[station_avg['coverage_ratio'].idxmin()]
best_station = best_station_row['station']
worst_station = worst_station_row['station']

station_year_json = {
    'effective_station_count': int(effective_station_count),
    'coverage_statistics': coverage_stats,
    'best_station': best_station,
    'worst_station': worst_station
}
with open('station_year_coverage.json', 'w') as f:
    json.dump(station_year_json, f, indent=2)
print("Saved station_year_coverage.json")

# 3. network_availability.csv
# For each date, count active stations (at least one window)
# We'll consider a station active if it has any window on that date (regardless of frac_valid)
daily_active = df.groupby('date')['station'].nunique().reset_index()
daily_active.columns = ['date', 'active_station_count']
# Coverage ratio: active_station_count / nominal_station_count
daily_active['coverage_ratio'] = daily_active['active_station_count'] / nominal_station_count
daily_active.to_csv('network_availability.csv', index=False)
print("Saved network_availability.csv")

# 4. network_availability_summary.json
active_counts = daily_active['active_station_count']
network_summary = {
    'mean_active_station': float(active_counts.mean()),
    'median_active_station': float(active_counts.median()),
    'p10': float(active_counts.quantile(0.1)),
    'p25': float(active_counts.quantile(0.25)),
    'p50': float(active_counts.quantile(0.5)),
    'p75': float(active_counts.quantile(0.75)),
    'p90': float(active_counts.quantile(0.9)),
    'max_active_station': int(active_counts.max())
}
with open('network_availability_summary.json', 'w') as f:
    json.dump(network_summary, f, indent=2)
print("Saved network_availability_summary.json")

# 5. effective_network_report.json
# Top stations by average coverage_ratio (descending)
top_stations = station_avg.sort_values('coverage_ratio', ascending=False).head(4)
top_stations_list = top_stations['station'].tolist()
effective_network_report = {
    'nominal_station_count': int(nominal_station_count),
    'effective_station_count': int(effective_station_count),
    'top_stations': top_stations_list
}
with open('effective_network_report.json', 'w') as f:
    json.dump(effective_network_report, f, indent=2)
print("Saved effective_network_report.json")

# 6. STATION DOMINANCE AUDIT
# Share of windows per station
total_windows = len(df)
station_windows = df.groupby('station').size().reset_index(name='window_count')
station_windows['share_of_windows'] = station_windows['window_count'] / total_windows
dominant_threshold = 0.25
dominant_stations = station_windows[station_windows['share_of_windows'] > dominant_threshold]
dominant_station_list = dominant_stations['station'].tolist()
station_dominance_audit = {
    'share_of_windows': station_windows.set_index('station')['share_of_windows'].to_dict(),
    'dominant_station': dominant_station_list
}
with open('station_dominance_audit.json', 'w') as f:
    json.dump(station_dominance_audit, f, indent=2)
print("Saved station_dominance_audit.json")

# 7. COVERAGE LEAKAGE RISK
# We need active_station_count per date (already have) and year per date
# Merge year into daily_active
daily_active['year'] = daily_active['date'].dt.year
# Compute total windows per date (sum over stations)
windows_per_date = df.groupby('date').size().reset_index(name='window_count')
daily_active = daily_active.merge(windows_per_date, on='date')
# Compute correlations
corr_active_year = np.corrcoef(daily_active['active_station_count'], daily_active['year'])[0,1]
corr_active_window = np.corrcoef(daily_active['active_station_count'], daily_active['window_count'])[0,1]
coverage_leakage_audit = {
    'correlation_active_station_count_vs_year': float(corr_active_year),
    'correlation_active_station_count_vs_window_count': float(corr_active_window)
}
with open('coverage_leakage_audit.json', 'w') as f:
    json.dump(coverage_leakage_audit, f, indent=2)
print("Saved coverage_leakage_audit.json")

# 8. PASS / FAIL
pass_condition = (effective_station_count >= 4) and (network_summary['median_active_station'] >= 3)
pass_fail = "PASS" if pass_condition else "FAIL"
print(f"H2A PASS/FAIL: {pass_fail}")
print(f"  effective_station_count >= 4: {effective_station_count >= 4} ({effective_station_count})")
print(f"  median_active_station >= 3: {network_summary['median_active_station'] >= 3} ({network_summary['median_active_station']})")

# 9. FINAL REPORT: H2A_STATION_COVERAGE_REPORT.md
report = f"""# H2A Station Coverage Audit Report

## Summary
- **Nominal station count**: {nominal_station_count}
- **Effective station count** (coverage_ratio >= 0.5): {effective_station_count}
- **Median active station per day**: {network_summary['median_active_station']:.1f}
- **Overall PASS/FAIL**: {pass_fail}

## Questions

1. Berapa stasiun nominal?
   - {nominal_station_count} stasiun (unique stations in data: {', '.join(sorted(nominal_stations))})

2. Berapa stasiun efektif?
   - {effective_station_count} stasiun dengan coverage_ratio >= 0.5
   - Daftar stasiun efektif: {', '.join(sorted(effective_stations['station'].tolist()))}

3. Apakah jaringan stabil dari 2018–2023?
   - Lihat statistik ketersediaan jaringan harian:
     * Rata-rata stasiun aktif: {network_summary['mean_active_station']:.1f}
     * Median stasiun aktif: {network_summary['median_active_station']:.1f}
     * P10: {network_summary['p10']:.1f}, P90: {network_summary['p90']:.1f}
     * Variasi menunjukkan {'stabilitas baik' if network_summary['p90'] - network_summary['p10'] < 5 else 'variasi yang signifikan'}.

4. Apakah coherence feature dapat dipercaya?
   - Jika jaringan memiliki cukup stasiun efektif ({effective_station_count} >= 4) dan median aktif >= 3, maka coherensi kemungkinan dapat dipercaya.
   - Namun, perlu diperhatikan dominansi stasiun (lihat bawah).

5. Risiko leakage apa yang tersisa?
   - Korelasi antara jumlah stasiun aktif dan tahun: {corr_active_year:.3f}
   - Korelasi antara jumlah stasiun aktif dan jumlah window per hari: {corr_active_window:.3f}
   - Risiko leakage tinggi jika korelasi magnitude > 0.5 menunjukkan trend atau ketergantungan pada aktivitas detail.

## Station Dominance Audit
- Stasiun dengan kontribusi window > 25%: {', '.join(dominant_station_list) if dominant_station_list else 'Tidak ada'}
- Share of windows per station:
{chr(10).join([f'  - {st}: {share:.1%}' for st, share in sorted(station_windows.set_index('station')['share_of_windows'].items(), key=lambda x: x[1], reverse=True)])}

## Coverage Leakage Risk
- active_station_count vs year correlation: {corr_active_year:.3f}
- active_station_count vs window_count correlation: {corr_active_window:.3f}

## Recommendations
{'Jaringan memenuhi syarat minimum untuk analisis lebih lanjut.' if pass_fail == 'PASS' else 'Jaringan tidak memenuhi syarat minimum; pertimbangkan untuk meningkatkan ketersediaan stasiun atau mengurangi noise.'}
"""
with open('H2A_STATION_COVERAGE_REPORT.md', 'w') as f:
    f.write(report)
print("Saved H2A_STATION_COVERAGE_REPORT.md")
print("H2A processing complete.")
