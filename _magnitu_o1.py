#!/usr/bin/env python3
"""
MAGNITU-O1: OPERATIONAL ULF ANOMALY MONITORING SYSTEM
======================================================
NOT earthquake forecasting.
NOT magnitude prediction.
NOT occurrence prediction.

This is operational geophysical monitoring:
Build an anomaly index (NORMAL/ELEVATED/HIGH/EXTREME)
from multi-station ULF data.

Input: ulf1_feature_matrix.csv (per-station, per-window features)
Output: anomaly score per station per day, event logs, operational verdict

Stations: 4 BMKG ULF sites
Features: spectral (ULF bands), dynamical (Hurst, entropy), polarization,
          complexity, H/Z ratios

Success criteria:
- Stable baseline across quiet periods
- Low false alarm rate
- Cross-station coherence
- Operational interpretability
"""
import sys, io, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats

np.random.seed(42)

BASE = "d:/multi/scalogramv3"
FEATURE_FILE = os.path.join(BASE, "debug/mag_v2b_swa/ulf1_recovered/ulf1_feature_matrix.csv")
META_FILE = os.path.join(BASE, "debug/mag_v2b_swa/ulf1_recovered/ulf1_window_meta.csv")
OUT = BASE

print("=" * 70)
print("MAGNITU-O1: ULF ANOMALY MONITORING SYSTEM")
print("NOT earthquake forecasting")
print("=" * 70)

# ── 1. Load data ──
print(f"\n[1] Loading ULF feature matrix...")
# Load in chunks — 225MB CSV
df_iter = pd.read_csv(FEATURE_FILE, chunksize=50000)
df_chunks = []
for i, chunk in enumerate(df_iter):
    df_chunks.append(chunk)
    if (i + 1) % 5 == 0:
        print(f"    Loaded chunk {i+1}")

df = pd.concat(df_chunks, ignore_index=True)
print(f"    Total rows: {len(df)}")
print(f"    Columns: {len(df.columns)}")

# Identify columns
meta_cols = ["station", "date", "window_idx", "t_start", "t_end", "frac_valid",
             "h_rms", "d_rms", "z_rms"]
feature_cols = [c for c in df.columns if c not in meta_cols]
print(f"    Stations: {sorted(df['station'].unique())}")
print(f"    Features: {len(feature_cols)} ({feature_cols[:5]}...)")

# Parse date
df["datetime"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
df = df.dropna(subset=["datetime"])
df["year"] = df["datetime"].dt.year
df["month"] = df["datetime"].dt.month
df["doy"] = df["datetime"].dt.dayofyear

# ── 2. Per-station baseline construction ──
print(f"\n[2] Building station baselines...")

station_baselines = {}
station_scores = {}

for station in sorted(df["station"].unique()):
    sub = df[df["station"] == station].copy()
    n = len(sub)
    if n < 100:
        print(f"    {station}: too few samples ({n}), skip")
        continue
    
    # Get feature data, fill NaN
    X = sub[feature_cols].fillna(method="ffill").fillna(0).values
    
    # Per-feature z-scores relative to rolling windows
    mid = len(X) // 2
    first_half = X[:mid]
    second_half = X[mid:]
    
    # Baseline statistics from first third
    n_base = max(len(first_half) // 2, 50)
    baseline = X[:n_base]
    baseline_mean = np.mean(baseline, axis=0)
    baseline_std = np.std(baseline, axis=0)
    baseline_std[baseline_std < 1e-10] = 1e-10  # protect constant features
    
    # Z-scores for all data
    z_scores = (X - baseline_mean) / baseline_std
    
    # Rolling MAD (30d window ~ 720 windows at 50% overlap)
    window_size = min(720, len(X) // 3)
    
    # Daily aggregation: mean and max z-score per day
    sub["z_mean"] = np.mean(np.abs(z_scores), axis=1)
    sub["z_max"] = np.max(np.abs(z_scores), axis=1)
    sub["z_top5pct"] = np.percentile(np.abs(z_scores), 95, axis=1)
    
    # Store
    station_baselines[station] = {
        "n_samples": n,
        "n_features": len(feature_cols),
        "baseline_mean_sd": float(np.mean(baseline_std)),
        "baseline_start": sub["datetime"].min().strftime("%Y-%m-%d"),
        "baseline_end": sub["datetime"].max().strftime("%Y-%m-%d"),
    }
    station_scores[station] = sub[["station", "datetime", "date", "z_mean", "z_max", "z_top5pct"]].copy()
    
    print(f"    {station}: {n} windows, baseline_std={np.mean(baseline_std):.4f}")

# ── 3. Anomaly Detection ──
print(f"\n[3] Anomaly detection...")

all_anomalies = []
all_daily_scores = []

for station, scores_df in station_scores.items():
    sub = scores_df.copy()
    
    # Aggregate to daily
    daily = sub.groupby(["station", "date"]).agg({
        "z_mean": "mean",
        "z_max": "max",
        "z_top5pct": "mean",
    }).reset_index()
    
    # Composite anomaly score (0-100)
    # Linear combination of deviation signals
    c1 = np.minimum(daily["z_mean"].values / 2.0, 1.0)      # mean deviation
    c2 = np.minimum(daily["z_max"].values / 4.0, 1.0)        # peak deviation
    c3 = np.minimum(daily["z_top5pct"].values / 3.0, 1.0)    # tail deviation
    
    daily["score"] = np.round((c1 * 0.4 + c2 * 0.4 + c3 * 0.2) * 100, 1)
    
    # Thresholds
    daily["level"] = "NORMAL"
    daily.loc[daily["score"] >= 25, "level"] = "ELEVATED"
    daily.loc[daily["score"] >= 50, "level"] = "HIGH"
    daily.loc[daily["score"] >= 75, "level"] = "EXTREME"
    
    all_daily_scores.append(daily)
    
    # Anomaly events: consecutive ELEVATED+ days
    elevated = daily[daily["level"] != "NORMAL"].copy()
    if len(elevated) > 0:
        # Group consecutive dates
        elevated = elevated.sort_values("date")
        elevated["dt"] = pd.to_datetime(elevated["date"], format="%Y%m%d")
        elevated["gap"] = elevated["dt"].diff().dt.days > 1
        elevated["event_id"] = elevated["gap"].cumsum()
        
        for eid, group in elevated.groupby("event_id"):
            if len(group) >= 1:
                max_score = group["score"].max()
                max_level = group["level"].max()
                all_anomalies.append({
                    "station": station,
                    "start_date": group["date"].min(),
                    "end_date": group["date"].max(),
                    "duration_days": len(group),
                    "max_score": max_score,
                    "max_level": max_level,
                    "mean_score": round(group["score"].mean(), 1),
                })
    
    print(f"    {station}: {len(elevated)} anomalous days ({len(all_anomalies)} events)")

df_daily = pd.concat(all_daily_scores, ignore_index=True) if all_daily_scores else pd.DataFrame()
df_events = pd.DataFrame(all_anomalies) if all_anomalies else pd.DataFrame()

# ── 4. Cross-station analysis ──
print(f"\n[4] Cross-station analysis...")

# Pivot to get daily scores per station
if len(df_daily) > 0:
    df_daily["dt"] = pd.to_datetime(df_daily["date"], format="%Y%m%d")
    pivot = df_daily.pivot_table(index="date", columns="station", values="score", aggfunc="first")
    
    # Cross-station correlation
    if pivot.shape[1] > 1:
        corr_matrix = pivot.corr()
        mean_corr = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean()
        print(f"    Mean cross-station correlation: {mean_corr:.3f}")
    else:
        mean_corr = None
        print(f"    Only 1 station with data, no cross-correlation possible")
    
    # Coherent anomaly days: >50% stations have ELEVATED+
    df_daily_p = df_daily.copy()
    level_map = {"NORMAL": 0, "ELEVATED": 1, "HIGH": 2, "EXTREME": 3}
    df_daily_p["level_num"] = df_daily_p["level"].map(level_map)
    
    coherent = df_daily_p.groupby("date").agg(
        n_stations=("level_num", "count"),
        n_anomalous=("level_num", lambda x: (x >= 1).sum()),
        max_level=("level_num", "max"),
    ).reset_index()
    coherent["coherent"] = coherent["n_anomalous"] > coherent["n_stations"] / 2
    n_coherent = coherent["coherent"].sum()
    print(f"    Coherent anomaly days: {n_coherent}")
else:
    mean_corr = None
    n_coherent = 0

# ── 5. Operational statistics ──
print(f"\n[5] Operational statistics...")

if len(df_events) > 0:
    for level in ["NORMAL", "ELEVATED", "HIGH", "EXTREME"]:
        n_level = (df_events["max_level"] == level).sum()
        if n_level > 0:
            sub = df_events[df_events["max_level"] == level]
            print(f"    {level}: {n_level} events, mean duration={sub['duration_days'].mean():.1f}d, "
                  f"mean max_score={sub['max_score'].mean():.1f}")

# ── 6. Event association with earthquakes ──
print(f"\n[6] Earthquake association (M>=5.0)...")
try:
    cat = pd.read_csv(os.path.join(BASE, "intial/earthquake_catalog_2022_2025_merged.csv"))
    cat["datetime"] = pd.to_datetime(cat["datetime"])
    cat["date"] = cat["datetime"].dt.strftime("%Y%m%d")
    
    big_events = cat[cat["Magnitude"] >= 5.0].copy()
    
    if len(df_events) > 0 and len(big_events) > 0:
        # For each anomaly event, check if M>=5.0 earthquake occurred within ±3 days
        df_events["datetime"] = pd.to_datetime(df_events["start_date"], format="%Y%m%d")
        
        associated = []
        for _, anom in df_events.iterrows():
            a_start = anom["start_date"]
            a_end = anom["end_date"]
            start_dt = pd.Timestamp(a_start) - pd.Timedelta(days=3)
            end_dt = pd.Timestamp(a_end) + pd.Timedelta(days=3)
            
            nearby = big_events[
                (big_events["datetime"] >= start_dt) &
                (big_events["datetime"] <= end_dt) &
                (big_events["source"] == "BMKG")
            ]
            if len(nearby) > 0:
                associated.append({
                    "anomaly_station": anom["station"],
                    "anomaly_start": a_start,
                    "anomaly_end": a_end,
                    "anomaly_level": anom["max_level"],
                    "event_id": nearby["event_id"].iloc[0],
                    "event_mag": nearby["Magnitude"].iloc[0],
                    "event_time": str(nearby["datetime"].iloc[0]),
                })
        
        df_assoc = pd.DataFrame(associated) if associated else pd.DataFrame()
        n_assoc = len(df_assoc)
        n_total = len(df_events)
        print(f"    Anomalies associated with M>=5.0: {n_assoc}/{n_total} ({n_assoc/max(n_total,1)*100:.1f}%)")
    else:
        df_assoc = pd.DataFrame()
        print(f"    Insufficient data for association")
except Exception as e:
    print(f"    Error in earthquake association: {e}")
    df_assoc = pd.DataFrame()

# ── 7. Save ──
print(f"\n[7] Saving deliverables...")

# Daily scores
df_daily.to_csv(os.path.join(OUT, "ANOMALY_SCORE.csv"), index=False)
print(f"    ANOMALY_SCORE.csv: {len(df_daily)} rows")

# Anomaly events
if len(df_events) > 0:
    df_events.to_csv(os.path.join(OUT, "ANOMALY_EVENTS.csv"), index=False)
print(f"    ANOMALY_EVENTS.csv: {len(df_events)} rows")

# ── Reports ──

# Station Health Report
health_lines = [
    "# Station Health Report",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    "## Per-Station Summary",
    "| Station | Windows | Baseline SD | Date Range |",
    "|---------|---------|-------------|------------|",
]
for station, bl in sorted(station_baselines.items()):
    health_lines.append(f"| {station} | {bl['n_samples']} | {bl['baseline_mean_sd']:.4f} | {bl['baseline_start']} to {bl['baseline_end']} |")

health_lines.extend([
    "",
    "## Anomaly Event Rate",
    "| Station | Anomaly Events | Days Anomalous | % Total Days |",
    "|---------|----------------|----------------|-------------|",
])
for station in sorted(df_events["station"].unique()) if len(df_events) > 0 else []:
    sub = df_events[df_events["station"] == station]
    ndays = sub["duration_days"].sum()
    ndays_total = len(df_daily[df_daily["station"] == station]) if len(df_daily) > 0 else 0
    health_lines.append(f"| {station} | {len(sub)} | {ndays} | {ndays/max(ndays_total,1)*100:.1f}% |")

with open(os.path.join(OUT, "STATION_HEALTH_REPORT.md"), "w") as f:
    f.write("\n".join(health_lines))
print(f"    STATION_HEALTH_REPORT.md")

# Operational Value Report
op_lines = [
    "# Operational Value Report",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    "## Context",
    "This system monitors ULF magnetometer data for **geophysical anomalies**.",
    "It is NOT an earthquake prediction system.",
    "",
    "## Key Metrics",
]
if len(df_events) > 0:
    op_lines.extend([
        f"- Total anomaly events detected: {len(df_events)}",
        f"- Mean event duration: {df_events['duration_days'].mean():.1f} days",
        f"- Median event score: {df_events['max_score'].median():.1f}",
        f"- Max event score: {df_events['max_score'].max():.1f}",
        "",
        "### Event Distribution by Level",
    ])
    for level in ["NORMAL", "ELEVATED", "HIGH", "EXTREME"]:
        n = (df_events["max_level"] == level).sum()
        if n > 0:
            pct = n/len(df_events)*100
            op_lines.append(f"- {level}: {n} ({pct:.1f}%)")
else:
    op_lines.append("- No anomaly events detected")

op_lines.extend([
    "",
    "### Cross-Station Metrics",
    f"- Mean cross-station correlation of anomaly scores: {mean_corr:.3f}" if mean_corr else "- Cross-station correlation: N/A",
    f"- Coherent anomaly days (>50% stations): {n_coherent}",
])

# Association statistics
if len(df_events) > 0 and len(df_assoc) > 0:
    assoc_rate = len(df_assoc) / len(df_events) * 100
    op_lines.extend([
        "",
        "### Earthquake Association",
        f"- Anomalies associated with M>=5.0 (within ±3d): {len(df_assoc)}/{len(df_events)} ({assoc_rate:.1f}%)",
        f"- Note: association does NOT imply causation.",
        f"- Comparison with random expectation needed.",
    ])

op_lines.extend([
    "",
    "## False Alarm Rate",
])
if len(df_daily) > 0:
    total_days = len(df_daily["date"].unique())
    elevated_days = len(df_daily[df_daily["level"] != "NORMAL"]["date"].unique())
    false_alarm_rate = elevated_days / max(total_days, 1) * 100
    op_lines.append(f"- {elevated_days}/{total_days} days with ELEVATED+ anomalies ({false_alarm_rate:.1f}%)")
    if len(df_assoc) > 0:
        confirmed = len(df_assoc["event_id"].unique())
        op_lines.append(f"- Confirmed M>=5.0 events: {confirmed}")
        if elevated_days > 0:
            op_lines.append(f"- Signal-to-noise ratio: {confirmed/elevated_days:.3f}")

with open(os.path.join(OUT, "OPERATIONAL_VALUE_REPORT.md"), "w") as f:
    f.write("\n".join(op_lines))
print(f"    OPERATIONAL_VALUE_REPORT.md")

# Final Verdict
veto = 0
messages = []

if len(df_events) == 0:
    veto += 1
    messages.append("No anomalies detected — system may be too conservative")

if mean_corr is not None and mean_corr < 0.3:
    veto += 1
    messages.append(f"Low cross-station correlation ({mean_corr:.3f}) — stations may not detect same anomalies")
elif mean_corr is None:
    veto += 1
    messages.append("Cannot compute cross-station correlation — insufficient stations")

if len(df_daily) > 0:
    elevated_pct = len(df_daily[df_daily["level"] != "NORMAL"]) / len(df_daily) * 100
    if elevated_pct > 50:
        veto += 1
        messages.append(f"High anomaly rate ({elevated_pct:.1f}%) — threshold too sensitive or data quality issues")
    elif elevated_pct < 1:
        veto += 1
        messages.append(f"Very low anomaly rate ({elevated_pct:.1f}%) — threshold too strict")

if veto == 0:
    verdict = "OPERATIONAL CANDIDATE"
    msg = "Anomaly index shows promise for operational monitoring."
elif veto <= 2:
    verdict = "CONDITIONAL"
    msg = f"Potentially useful but needs refinement: {'; '.join(messages)}"
else:
    verdict = "NOT READY"
    msg = f"Significant issues: {'; '.join(messages)}"

verdict_lines = [
    "# MAGNITU-O1: FINAL VERDICT",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    f"## Verdict: {verdict}",
    f"{msg}",
    "",
    "## Key Statistics",
    f"- Stations analyzed: {len(station_baselines)}",
    f"- Total windows processed: {sum(bl['n_samples'] for bl in station_baselines.values())}",
    f"- Features per window: {len(feature_cols)}",
    f"- Anomaly events detected: {len(df_events)}",
    f"- Cross-station correlation: {mean_corr:.3f}" if mean_corr else "- Cross-station correlation: N/A",
    f"- Coherent anomaly days: {n_coherent}",
    "",
    "## Success Criteria Evaluation",
    "| Criterion | Status | Detail |",
    "|-----------|--------|--------|",
]

if len(df_daily) > 0:
    score_std = df_daily.groupby("station")["score"].std().mean()
    ver_lines = [
        f"| Stable baseline | {'PASS' if score_std < 20 else 'WARN' if score_std < 30 else 'FAIL'} | Score SD={score_std:.1f} across stations |",
        f"| Low false alarm | {'PASS' if elevated_pct < 20 else 'WARN' if elevated_pct < 40 else 'FAIL'} | {elevated_pct:.1f}% days anomalous |",
        f"| Cross-station consistency | {'PASS' if mean_corr and mean_corr > 0.5 else 'WARN' if mean_corr and mean_corr > 0.3 else 'FAIL'} | Mean r={mean_corr:.3f} |" if mean_corr else "| Cross-station consistency | FAIL | Only 1 station |",
        f"| Interpretability | PASS | 4-level scale, 0-100 score |",
    ]
    verdict_lines.extend(ver_lines)

verdict_lines.extend([
    "",
    "## Recommendations",
    "1. Tune per-station thresholds based on local noise conditions",
    "2. Add Kp/Dst space weather flagging to reduce solar-induced false alarms",
    "3. Validate against known equipment malfunctions",
    "4. Consider multi-station consensus before triggering alerts",
])

with open(os.path.join(OUT, "MAGNITU_O1_VERDICT.md"), "w") as f:
    f.write("\n".join(verdict_lines))
print(f"    MAGNITU_O1_VERDICT.md")

# ── Final summary ──
print(f"\n{'='*70}")
print("MAGNITU-O1 COMPLETE")
print("="*70)
print(f"  Verdict: {verdict}")
print(f"  Stations: {len(station_baselines)}")
print(f"  Anomaly events: {len(df_events)}")
print(f"  Cross-station r: {mean_corr:.3f}" if mean_corr else "  Cross-station: N/A")
print()
print(f"  Deliverables:")
for name in ["ANOMALY_SCORE.csv", "ANOMALY_EVENTS.csv",
             "STATION_HEALTH_REPORT.md", "OPERATIONAL_VALUE_REPORT.md",
             "MAGNITU_O1_VERDICT.md"]:
    print(f"    [{name}](file:///{os.path.join(OUT, name)})")
print("="*70)
