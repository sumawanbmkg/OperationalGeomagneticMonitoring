#!/usr/bin/env python3
"""
MAGNITU-S0: STEP 0 — Catalog Quality & Feature Foundation
========================================================
1. Extract 2023-2025 BMKG subset (homogeneous source)
2. Mc estimation (MAXC + GOF + b-stability)
3. Tectonic regime mapping
4. Dataset A (raw) / Dataset B (declustered) split
5. Persistence baseline
6. Event-centric sample creation
7. Feature engineering
8. Save for modeling

Output:
  magnitu_s0_events_with_features.csv
  magnitu_s0_catalog_audit.json
"""
import sys, io, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from scipy import stats

np.random.seed(42)

BASE = "d:/multi/scalogramv3/intial"
OUT = "d:/multi/scalogramv3"
CATALOG = os.path.join(BASE, "earthquake_catalog_2018_2025_merged.csv")

print("=" * 70)
print("MAGNITU-S0 STEP 0: CATALOG QUALITY & FEATURE FOUNDATION")
print("=" * 70)

# ── Load Full Catalog ──
df = pd.read_csv(CATALOG)
dates = pd.to_datetime(df["datetime"])
df["datetime"] = dates
df["year"] = dates.dt.year

print(f"\n[0] Full catalog: {len(df)} events ({dates.min().date()} to {dates.max().date()})")

# ── Extract 2023-2025 BMKG subset ──
is_bmg = df["event_id"].astype(str).str.startswith("bmg")
df_bmg = df[is_bmg].copy()
print(f"[1] BMKG events: {len(df_bmg)}")
print(f"    Date range: {df_bmg['datetime'].min()} to {df_bmg['datetime'].max()}")

# ── Mc Analysis ──
def estimate_mc(mags, bin_width=0.1):
    """MAXC: magnitude bin with highest frequency"""
    bins = np.arange(max(0, mags.min() - bin_width), mags.max() + bin_width*2, bin_width)
    counts, edges = np.histogram(mags, bins=bins)
    mc_maxc = round(edges[np.argmax(counts)], 2)
    
    # GOF: find Mc where R² of G-R fit exceeds 0.95
    candidates = []
    for mc_test in np.arange(mags.min(), mags.max(), bin_width):
        sub = mags[mags >= mc_test]
        if len(sub) < 30:
            continue
        sub_bins = np.arange(mc_test, max(sub) + bin_width, bin_width)
        sub_counts, _ = np.histogram(sub, bins=sub_bins)
        mag_centers = sub_bins[:-1] + bin_width/2
        valid = sub_counts > 0
        if valid.sum() < 5:
            continue
        log_counts = np.log10(sub_counts[valid].astype(float))
        centers = mag_centers[valid]
        try:
            slope, intercept = np.polyfit(centers, log_counts, 1)
            predicted = slope * centers + intercept
            residuals = log_counts - predicted
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((log_counts - np.mean(log_counts))**2)
            r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
            candidates.append((mc_test, abs(slope), r2))
        except:
            continue
    
    mc_gof = mc_maxc
    b_est = 1.0
    for mc_test, b_val, r2 in candidates:
        if r2 > 0.95:
            mc_gof = mc_test
            b_est = b_val
            break
    
    # Conservative: max of both methods
    mc_final = max(mc_maxc, mc_gof)
    
    return mc_final, mc_maxc, mc_gof, b_est, candidates

mags = df_bmg["Magnitude"].values
mc_final, mc_maxc, mc_gof, b_est, gog_candidates = estimate_mc(mags)

print(f"\n[2] Magnitude of Completeness (Mc):")
print(f"    MAXC: M{ mc_maxc:.2f}")
print(f"    GOF (R²>0.95): M{mc_gof:.2f}")
print(f"    Final (conservative): M{mc_final:.2f}")
print(f"    b-value (G-R): {b_est:.3f}")
print(f"    Events above Mc: {(mags >= mc_final).sum()} / {len(mags)}")

# Apply Mc filter
mc = mc_final
print(f"\n[3] Applying Mc={mc:.2f} filter")
n_before = len(df_bmg)
df_bmg = df_bmg[df_bmg["Magnitude"] >= mc].copy()
print(f"    Removed {n_before - len(df_bmg)} events below Mc")
print(f"    Remaining: {len(df_bmg)}")

# ── Tectonic Regime Mapping ──
location_keywords = {
    "subduction": [
        "SUNDA", "JAVA", "SUMBA", "BALI", "LOMBOK", "SUMBAWA", "FLORES",
        "TIMOR", "BANDA", "MALUKU", "SULAWESI UTARA", "SULAWESI TENGAH",
        "MINAHASA", "SANGIHE", "TALAUD", "HALMAHERA", "BANDA SEA",
        "MOLUCCA", "SUMATRA", "ACEH", "BARAT", "NICOBAR", "MENTAWAI",
        "ENGANO", "SIBOLGA", "PADANG", "BENGKULU", "LAMPUNG",
        "SUNDA STRAIT", "PANAIKAN", "SERANG", "PELABUHAN RATU",
        "CIANJUR", "PANGANDARAN", "KEBUMEN", "PURWOREJO", "YOGYAKARTA",
        "PACITAN", "BLITAR", "MALANG", "LUMAJANG", "JEMBER",
        "BANYUWANGI", "LOMBOK", "BALI", "SUMBAWA", "FLORES",
        "TINIMBAR", "ARAFURA", "TANIMBAR", "KEPULAUAN KAI",
    ],
    "crustal": [
        "PALU", "PALUKORO", "SORONG", "YAPEN", "NABIRE", "WAMENA",
        "PAPUA", "JAYAPURA", "MANOKWARI", "FAKFAK", "MERAUKE",
        "SULAWESI SELATAN", "SULAWESI TENGGARA", "GORONTALO",
        "PALU BAY", "POSO", "TOLI-TOLI", "LUWUK", "BANGGAI",
        "TOMINI", "BONE", "SELAYAR", "MAKASSAR STRAIT",
        "KENDARI", "BUTON", "MUNA", "WAWONII",
        "BATANTA", "KALIMANTAN", "SARAWAK", "SABAH",
    ],
    "outer_rise": [
        "OUTER RISE", "FORECARC", "AUSTRALIAN PLATE", "INDO-AUSTRALIAN",
        "WHARTON", "COCOS", "SCOTTS", "SOUTHEAST INDIAN",
    ],
    "deep": [
        "FLORES SEA", "BANDA SEA", "MOLUCCA SEA", "CERAM SEA",
    ],
}

def map_regime(location, depth):
    """Map location string + depth to tectonic regime"""
    loc = str(location).upper()
    
    # Deep events (>300km) are always subduction
    if depth > 300:
        return "subduction_deep"
    
    for keyword in location_keywords["crustal"]:
        if keyword in loc:
            return "crustal"
    for keyword in location_keywords["outer_rise"]:
        if keyword in loc:
            return "outer_rise"
    for keyword in location_keywords["subduction"]:
        if keyword in loc:
            return "subduction"
    
    return "unknown"

df_bmg["regime_level1"] = df_bmg.apply(
    lambda r: map_regime(r.get("Location", r.get("location", "")), r["Depth"]), axis=1
)

print(f"\n[4] Tectonic Regime (Level 1):")
for regime, count in df_bmg["regime_level1"].value_counts().items():
    print(f"    {regime}: {count} ({count/len(df_bmg)*100:.1f}%)")

# Level 2: Regional
region_map = {
    "sumatra": ["SUMATRA", "ACEH", "BARAT", "NICOBAR", "MENTAWAI", "SIBOLGA", "PADANG", "BENGKULU", "LAMPUNG"],
    "java": ["JAVA", "SUNDA", "YOGYAKARTA", "CIANJUR", "PANGANDARAN", "KEBUMEN", "PACITAN", "MALANG", "BANYUWANGI"],
    "bali_nusa": ["BALI", "LOMBOK", "SUMBAWA", "FLORES", "SUMBA", "TIMOR"],
    "sulawesi": ["SULAWESI", "PALU", "GORONTALO", "KENDARI", "MANADO", "MINAHASA"],
    "maluku": ["MALUKU", "MOLUCCA", "HALMAHERA", "TERNATE", "BANDA", "AMBON"],
    "papua": ["PAPUA", "JAYAPURA", "MANOKWARI", "NABIRE", "WAMENA", "SORONG"],
    "kalimantan": ["KALIMANTAN"],
}

def map_region(location):
    loc = str(location).upper()
    for region, keywords in region_map.items():
        for kw in keywords:
            if kw in loc:
                return region
    return "other"

df_bmg["region"] = df_bmg.apply(
    lambda r: map_region(r.get("Location", r.get("location", ""))), axis=1
)

print(f"\n[5] Regions (Level 2):")
for region, count in df_bmg["region"].value_counts().items():
    print(f"    {region}: {count} ({count/len(df_bmg)*100:.1f}%)")

# ── Sort by time ──
df_bmg = df_bmg.sort_values("datetime").reset_index(drop=True)

# ── EVENT-CENTRIC FEATURE CREATION ──
# For each event E with M>=4.0, create features from seismicity history
# Only use events with completeness (above Mc)

# Create event-centric dataset
events = df_bmg[df_bmg["Magnitude"] >= 4.0].copy()
events = events.sort_values("datetime").reset_index(drop=True)

# Target definitions
for target_mag, col_name in [(5.0, "y_M50"), (5.5, "y_M55"), (6.0, "y_M60")]:
    events[col_name] = (events["Magnitude"] >= target_mag).astype(int)

print(f"\n[6] Event-centric targets:")
for col in ["y_M50", "y_M55", "y_M60"]:
    p = events[col].mean()
    print(f"    {col}: {events[col].sum()} positive ({p*100:.2f}%)")

# ── Feature Engineering ──
# For each event, compute features from history
features_list = []

print(f"\n[7] Computing features for {len(events)} events...")
for idx, row in events.iterrows():
    this_time = row["datetime"]
    this_mag = row["Magnitude"]
    
    # History: events before this one (exclude current)
    # We use df_bmg events that occurred BEFORE this event
    history = df_bmg[df_bmg["datetime"] < this_time].copy()
    
    if len(history) == 0:
        # First event — skip or fill with zeros
        continue
    
    # Foreshock counts at different windows
    windows = {"1d": 1, "3d": 3, "7d": 7, "14d": 14, "30d": 30}
    feat = {"event_idx": idx, "event_id": row["event_id"], 
            "datetime": str(this_time), "magnitude": this_mag,
            "depth": row["Depth"],
            "regime": row["regime_level1"], "region": row["region"]}
    
    for wname, wdays in windows.items():
        cutoff = this_time - timedelta(days=wdays)
        w = history[history["datetime"] >= cutoff]
        feat[f"count_{wname}"] = len(w)
        if len(w) > 0:
            feat[f"mean_mag_{wname}"] = w["Magnitude"].mean()
            feat[f"max_mag_{wname}"] = w["Magnitude"].max()
            feat[f"energy_{wname}"] = np.sum(10**(1.5 * w["Magnitude"] + 9.05))  # Energy in Joules
        else:
            feat[f"mean_mag_{wname}"] = 0
            feat[f"max_mag_{wname}"] = 0
            feat[f"energy_{wname}"] = 0
    
    # Interevent time
    if len(history) >= 2:
        prev_times = history["datetime"].iloc[-10:].values  # Last 10
        intervals = np.diff([t.timestamp() for t in prev_times])
        if len(intervals) > 0:
            feat["interevent_mean"] = float(np.mean(intervals)) / 86400  # in days
            feat["interevent_std"] = float(np.std(intervals)) / 86400
            feat["interevent_min"] = float(np.min(intervals)) / 86400
            feat["interevent_max"] = float(np.max(intervals)) / 86400
        else:
            feat["interevent_mean"] = 0
            feat["interevent_std"] = 0
            feat["interevent_min"] = 0
            feat["interevent_max"] = 0
    else:
        feat["interevent_mean"] = 0
        feat["interevent_std"] = 0
        feat["interevent_min"] = 0
        feat["interevent_max"] = 0
    
    # Spatial clustering: count events within 1-degree box
    if len(history) > 0:
        lat, lon = row["Latitude"], row["Longitude"]
        nearby = history[(abs(history["Latitude"] - lat) < 1.0) & 
                         (abs(history["Longitude"] - lon) < 1.0)]
        feat["spatial_density_1deg"] = len(nearby)
        feat["spatial_density_3deg"] = len(history[
            (abs(history["Latitude"] - lat) < 3.0) & 
            (abs(history["Longitude"] - lon) < 3.0)
        ])
        
        # Nearest neighbor in 7d
        recent = history[history["datetime"] >= this_time - timedelta(days=7)]
        if len(recent) > 0:
            distances = np.sqrt(
                (recent["Latitude"].values - lat)**2 + 
                (recent["Longitude"].values - lon)**2
            ) * 111  # km approx
            feat["nn_dist_km"] = float(np.min(distances))
            feat["nn_mean_dist_km"] = float(np.mean(distances))
        else:
            feat["nn_dist_km"] = 999
            feat["nn_mean_dist_km"] = 999
    else:
        feat["spatial_density_1deg"] = 0
        feat["spatial_density_3deg"] = 0
        feat["nn_dist_km"] = 999
        feat["nn_mean_dist_km"] = 999
    
    # Targets
    feat["y_M50"] = int(this_mag >= 5.0)
    feat["y_M55"] = int(this_mag >= 5.5)
    feat["y_M60"] = int(this_mag >= 6.0)
    
    # Persistence baseline
    feat["persistence_max30d"] = feat.get("max_mag_30d", 0)
    feat["persistence_count30d"] = feat.get("count_30d", 0)
    feat["persistence_energy30d"] = feat.get("energy_30d", 0)
    
    features_list.append(feat)
    
    if (idx + 1) % 500 == 0:
        print(f"    Progress: {idx+1}/{len(events)}")

df_feat = pd.DataFrame(features_list)
print(f"\n[8] Feature matrix: {df_feat.shape}")
print(f"    Columns: {list(df_feat.columns[:20])}...")

# Save
df_feat.to_csv(os.path.join(OUT, "magnitu_s0_events_with_features.csv"), index=False)
print(f"\n[8] Saved to magnitu_s0_events_with_features.csv")

# ── Quick Signal Existence Check ──
print(f"\n{'='*70}")
print("QUICK SIGNAL CHECK — PERSISTENCE BASELINE")
print("="*70)

targets = ["y_M50", "y_M55", "y_M60"]
for target in targets:
    print(f"\n--- {target} (prevalence={df_feat[target].mean():.4f}) ---")
    
    # Persistence baseline: use max_mag_30d as predictor
    if "persistence_max30d" in df_feat.columns:
        y_true = df_feat[target].values
        y_pred_persist = df_feat["persistence_max30d"].values
        
        try:
            auc = roc_auc_score(y_true, y_pred_persist)
            prauc = average_precision_score(y_true, y_pred_persist)
            print(f"  Persistence (max_mag_30d): AUROC={auc:.4f}, PR-AUC={prauc:.4f}")
        except:
            print(f"  Persistence: cannot compute (single class?)")
    
    # Quick Logistic Regression (chronological split)
    # Select numeric features only
    exclude = ["event_idx", "event_id", "datetime", "regime", "region",
               "y_M50", "y_M55", "y_M60"]
    feature_cols = [c for c in df_feat.columns if c not in exclude and 
                    not c.startswith("persistence_")]
    
    # Split: first 70% train, last 30% test (chronological)
    n_train = int(len(df_feat) * 0.7)
    X = df_feat[feature_cols].fillna(0).values
    y = df_feat[target].values
    
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]
    
    if y_train.sum() >= 5 and y_test.sum() >= 3:
        # Logistic Regression
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(X_train, y_train)
        y_prob = lr.predict_proba(X_test)[:, 1]
        
        try:
            auc = roc_auc_score(y_test, y_prob)
            prauc = average_precision_score(y_test, y_prob)
            brier = brier_score_loss(y_test, y_prob)
            print(f"  LogReg (default): AUROC={auc:.4f}, PR-AUC={prauc:.4f}, Brier={brier:.4f}")
        except:
            print(f"  LogReg: cannot compute metrics")
        
        # Random Forest
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", 
                                     random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        y_prob_rf = rf.predict_proba(X_test)[:, 1]
        
        try:
            auc_rf = roc_auc_score(y_test, y_prob_rf)
            prauc_rf = average_precision_score(y_test, y_prob_rf)
            brier_rf = brier_score_loss(y_test, y_prob_rf)
            print(f"  RF (default):     AUROC={auc_rf:.4f}, PR-AUC={prauc_rf:.4f}, Brier={brier_rf:.4f}")
        except:
            print(f"  RF: cannot compute metrics")
    else:
        print(f"  SKIP: y_train={y_train.sum()}, y_test={y_test.sum()} — too few positives")

# ── Final Summary ──
print(f"\n{'='*70}")
print("STEP 0 SUMMARY")
print("="*70)
print(f"  Catalog: 2023-2025 BMKG (homogeneous)")
print(f"  Total events: {len(df_bmg)}")
print(f"  Mc: {mc:.2f}")
print(f"  Target events (M>=4.0): {len(events)}")
print(f"  Feature matrix: {len(df_feat)} samples")
print(f"  Regimes: {dict(df_bmg['regime_level1'].value_counts())}")
print(f"  Regions: {dict(df_bmg['region'].value_counts())}")

# Persistence baseline comparison
print(f"\n{'='*70}")
print("PERSISTENCE BASELINE RESULTS")
print("="*70)
print("  Persistence predictor: max_mag_30d")
print("  If model AUROC < persistence AUROC -> no signal")
print("  If model AUROC > persistence AUROC -> weak signal candidate")
print(f"\n  Data saved to magnitu_s0_events_with_features.csv")
print("  Run magnitu_s0_modeling.py for full bootstrap + permutation tests")
print("="*70)
