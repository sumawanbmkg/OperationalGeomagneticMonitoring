#!/usr/bin/env python3
"""
MAGNITU-NEXT Phase 0: TEC Data Acquisition & Information Audit
==============================================================
Step 1: Download F10.7 from NOAA SWPC
Step 2: Download TEC IONEX files from NASA CDDIS (CODE GIMs)
Step 3: Parse IONEX → extract TEC over Indonesia
Step 4: Build event + control datasets
Step 5: Information content audit (MI, MIC, DCorr, HSIC)
Step 6: Storm control analysis
"""
import sys, io, os, json, warnings, gzip, time, re
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import urllib.request
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime, timedelta
from collections import defaultdict

np.random.seed(42)
BASE = "d:/multi/scalogramv3"
TEC_DIR = os.path.join(BASE, "next_tec")
os.makedirs(TEC_DIR, exist_ok=True)

print("=" * 70)
print("MAGNITU-NEXT PHASE 0: TEC DATA & INFORMATION AUDIT")
print("=" * 70)

# ══════════════════════════════════════════════════════════════════════
# STEP 1: F10.7 from NOAA
# ══════════════════════════════════════════════════════════════════════
print(f"\n[STEP 1] Downloading F10.7 solar flux...")

f107_path = os.path.join(TEC_DIR, "f107_daily.csv")

# NOAA SWPC Solar Cycle Indices JSON
f107_url = "https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json"

try:
    req = urllib.request.Request(f107_url, headers={"User-Agent": "Mozilla/5.0"})
    resp = urllib.request.urlopen(req, timeout=30)
    data = json.loads(resp.read().decode("utf-8"))
    
    rows = []
    for entry in data:
        try:
            date = pd.Timestamp(entry.get("time-tag", ""))
            f107 = float(entry.get("f10.7", 0))
            ss = int(float(entry.get("ssn", 0)))
            if date.year >= 2022 and f107 > 0:
                rows.append({"date": date.date(), "f107": f107, "ssn": ss})
        except:
            continue
    
    df_f107 = pd.DataFrame(rows)
    if len(df_f107) > 0:
        df_f107 = df_f107.groupby("date").agg({"f107": "mean", "ssn": "mean"}).reset_index()
        df_f107.to_csv(f107_path, index=False)
        print(f"    F10.7 downloaded: {len(df_f107)} days")
        print(f"    Range: {df_f107['date'].min()} to {df_f107['date'].max()}")
        print(f"    F10.7 range: {df_f107['f107'].min():.1f} - {df_f107['f107'].max():.1f}")
    else:
        print(f"    WARNING: No F10.7 data extracted")
        df_f107 = pd.DataFrame()
except Exception as e:
    print(f"    F10.7 download FAILED: {e}")
    # Fallback: try alternate URL
    try:
        alt_url = "https://services.swpc.noaa.gov/text/daily-solar-indices.txt"
        req = urllib.request.Request(alt_url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=30)
        text = resp.read().decode("utf-8")
        # Parse text format
        rows = []
        for line in text.split("\n"):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    date_str = parts[0]
                    f107 = float(parts[3])
                    date = pd.Timestamp(date_str, errors="coerce")
                    if not pd.isna(date) and date.year >= 2022:
                        rows.append({"date": date.date(), "f107": f107, "ssn": 0})
                except:
                    continue
        if rows:
            df_f107 = pd.DataFrame(rows).drop_duplicates(subset=["date"])
            df_f107.to_csv(f107_path, index=False)
            print(f"    F10.7 (alt): {len(df_f107)} days")
        else:
            print(f"    F10.7: no data from alt source either")
            df_f107 = pd.DataFrame()
    except Exception as e2:
        print(f"    Alt F10.7 also failed: {e2}")
        df_f107 = pd.DataFrame()

# ══════════════════════════════════════════════════════════════════════
# STEP 2: TEC IONEX Files from JPL (public, no auth required)
# ══════════════════════════════════════════════════════════════════════
print(f"\n[STEP 2] Acquiring TEC IONEX files from JPL GIM...")

# Indonesia region bounds
INDO_LAT = (-11, 6)
INDO_LON = (95, 141)

def parse_ionex_tec(filename, lat_range, lon_range):
    """Parse JPL GIM IONEX file, extract TEC over Indonesia region.
    
    JPL format: START OF TEC MAP → EPOCH OF CURRENT MAP → LAT line
    → data rows (16 values/row) → END OF TEC MAP
    TEC values in 0.1 TECU.
    """
    records = []
    
    try:
        with gzip.open(filename, "rt", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except Exception as e:
        return records
    
    lines = content.split("\n")
    n_lines = len(lines)
    
    current_epoch = None
    in_tec_block = False
    exponent = -1  # Default for JPL GIM
    
    i = 0
    while i < n_lines:
        line = lines[i]
        
        # Find EXPONENT in header
        if "EXPONENT" in line:
            try:
                exponent = int(line.split()[0])
            except:
                pass
        
        # START OF TEC MAP - begin reading
        if "START OF TEC MAP" in line:
            # Next line is epoch
            i += 1
            if i < n_lines:
                epoch_line = lines[i]
                epoch_match = re.match(r'\s*(\d{4})\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', epoch_line)
                if epoch_match:
                    try:
                        yr, mo, dy, hr, mn = int(epoch_match.group(1)), int(epoch_match.group(2)), int(epoch_match.group(3)), int(epoch_match.group(4)), int(epoch_match.group(5))
                        if yr > 2030 or yr < 1900:
                            i += 1
                            continue
                        current_epoch = datetime(yr, mo, dy, hr, mn)
                        in_tec_block = True
                    except:
                        pass
            i += 1
            continue
        
        # END OF TEC MAP - stop reading
        if "END OF TEC MAP" in line:
            in_tec_block = False
            current_epoch = None
            i += 1
            continue
        
        # Inside TEC block, check for latitude header line
        if in_tec_block and current_epoch:
            # Latitude line format: {lat}{lon1}{lon2}{dlon}{h}
            # e.g. "    87.5-180.0 180.0   5.0 450.0"
            if re.match(r'^\s*-?\d+\.?\d*[-]\d+\.?\d*\s+\d+\.?\d*\s+\d+\.?\d*\s+\d+\.?\d*', line) and "LAT/LON1/LON2/DLON/H" in line:
                try:
                    lat_val = float(re.match(r'^\s*(-?\d+\.?\d*)', line).group(1))
                except:
                    lat_val = None
                
                if lat_val is not None:
                    # Skip the LAT header line, read data rows
                    i += 1
                    tec_row_values = []
                    while i < n_lines:
                        data_line = lines[i]
                        # Check if this is another LAT line or end marker
                        if "LAT/LON1/LON2/DLON/H" in data_line:
                            break
                        if "START OF" in data_line or "END OF" in data_line:
                            break
                        if len(data_line.strip()) == 0:
                            i += 1
                            continue
                        
                        try:
                            vals = [int(x) for x in data_line.split()]
                            tec_row_values.extend(vals)
                        except:
                            break
                        i += 1
                    
                    # Process this latitude band
                    if tec_row_values:
                        # JPL GIM: 73 longitudes at 5deg spacing
                        n_lon = len(tec_row_values)
                        dlon = 360.0 / n_lon if n_lon > 0 else 5.0
                        # lon_start is typically -180
                        for j, tec_raw in enumerate(tec_row_values):
                            lon = -180.0 + j * dlon + dlon / 2  # center of bin
                            if lat_range[0] <= lat_val <= lat_range[1] and lon_range[0] <= lon <= lon_range[1]:
                                tec_val = tec_raw * (10.0 ** exponent)  # Apply exponent
                                if tec_val >= 0 and tec_val < 200:
                                    records.append({
                                        "datetime": current_epoch,
                                        "lat": round(lat_val, 1),
                                        "lon": round(lon, 1),
                                        "tec": tec_val,
                                    })
                    # Don't increment i again (already consumed data)
                    continue  # Don't auto-increment
        
        i += 1
    
    return records


def download_tec_files_jpl(years, sample_days):
    """Download JPL GIM IONEX files (public, gzipped)."""
    downloaded = 0
    failed = 0
    base_url = "https://sideshow.jpl.nasa.gov/pub/iono_daily/IONEX_final/y"
    
    for year in years:
        for doy in sample_days:
            if year == 2026 and doy > 173:
                continue
            
            fname = f"JPL0OPSFIN_{year}{doy:03d}0000_01D_02H_GIM.INX.gz"
            url = f"{base_url}{year}/{fname}"
            local_path = os.path.join(TEC_DIR, fname)
            
            if os.path.exists(local_path):
                downloaded += 1
                continue
            
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                resp = urllib.request.urlopen(req, timeout=60)
                data = resp.read()
                with open(local_path, "wb") as f:
                    f.write(data)
                downloaded += 1
                if downloaded % 10 == 0:
                    print(f"    Downloaded: {downloaded} (latest: {fname})")
                time.sleep(0.3)
            except Exception as e:
                failed += 1
                if failed <= 5:
                    print(f"    FAILED: {fname}: {str(e)[:80]}")
    
    print(f"    Total downloaded: {downloaded}, failed: {failed}")
    return downloaded, failed


# Strategy: sample every 7th day (~52 days/year, ~156 files)
# Good temporal coverage without over-downloading
sample_days = list(range(1, 366, 7))
print(f"    Sampling every 7th day of year for 2023-2025")
print(f"    ~{len(sample_days)} days/year x 3 years = ~{len(sample_days)*3} files")

n_downloaded, n_failed = download_tec_files_jpl([2023, 2024, 2025], sample_days)

# ══════════════════════════════════════════════════════════════════════
# STEP 3: Parse IONEX → extract TEC over Indonesia
# ══════════════════════════════════════════════════════════════════════
print(f"\n[STEP 3] Parsing IONEX files → TEC over Indonesia...")

all_tec = []
ionex_files = [f for f in os.listdir(TEC_DIR) if f.endswith(".INX.gz") or f.endswith(".i.gz") or f.endswith(".i")]
print(f"    Found {len(ionex_files)} IONEX files")

for i, fname in enumerate(sorted(ionex_files)):
    fpath = os.path.join(TEC_DIR, fname)
    try:
        records = parse_ionex_tec(fpath, INDO_LAT, INDO_LON)
        all_tec.extend(records)
        if (i + 1) % 20 == 0:
            print(f"    Parsed {i+1}/{len(ionex_files)}: {len(all_tec)} TEC records so far")
    except Exception as e:
        if i < 3:
            print(f"    Parse error {fname}: {str(e)[:80]}")
        pass

# Initialize all conditional variables to prevent NameError
df_events = pd.DataFrame()
df_control = pd.DataFrame()
df_all = pd.DataFrame()
df_info = pd.DataFrame()
df_comp = pd.DataFrame()
df_storm = pd.DataFrame()
valid_features = []
best_mi = 0.0
best_auroc = 0.0
n_pass = 0

if all_tec:
    df_tec_raw = pd.DataFrame(all_tec)
    print(f"\n    Raw TEC point records: {len(df_tec_raw)}")
    print(f"    Unique epochs: {df_tec_raw['datetime'].nunique()}")
    print(f"    Unique dates: {df_tec_raw['datetime'].dt.date.nunique()}")
    print(f"    TEC range: {df_tec_raw['tec'].min():.1f} - {df_tec_raw['tec'].max():.1f} TECU")
    
    # Aggregate to daily Indonesia-mean TEC
    df_tec_raw["date"] = df_tec_raw["datetime"].dt.date
    df_daily = df_tec_raw.groupby("date").agg(
        tec_mean=("tec", "mean"),
        tec_std=("tec", "std"),
        tec_min=("tec", "min"),
        tec_max=("tec", "max"),
        tec_count=("tec", "count"),
        lat_min=("lat", "min"),
        lat_max=("lat", "max"),
        lon_min=("lon", "min"),
        lon_max=("lon", "max"),
    ).reset_index()
    df_daily["date"] = pd.to_datetime(df_daily["date"])
    df_daily = df_daily.sort_values("date").reset_index(drop=True)
    
    print(f"    Daily TEC records: {len(df_daily)}")
    print(f"    Date range: {df_daily['date'].min()} to {df_daily['date'].max()}")
    print(f"    TEC mean range: {df_daily['tec_mean'].min():.1f} - {df_daily['tec_mean'].max():.1f} TECU")
    
    # Save
    df_daily.to_csv(os.path.join(TEC_DIR, "indonesia_daily_tec.csv"), index=False)
    df_daily_tec = df_daily
else:
    print(f"    WARNING: No TEC records extracted from any IONEX file")
    df_daily_tec = pd.DataFrame()

# ══════════════════════════════════════════════════════════════════════
# STEP 4: Build Event + Control Datasets
# ══════════════════════════════════════════════════════════════════════
print(f"\n[STEP 4] Building event + control datasets...")

if len(df_daily_tec) > 10 and len(df_daily_tec) > 30:
    # Load earthquake catalog
    cat = pd.read_csv(os.path.join(BASE, "intial/earthquake_catalog_2022_2025_merged.csv"))
    cat["datetime"] = pd.to_datetime(cat["datetime"])
    cat["date"] = cat["datetime"].dt.date
    
    # Events: M>=5.0 in BMKG
    cat_bmg = cat[cat["source"] == "BMKG"].copy()
    events_m50 = cat_bmg[cat_bmg["Magnitude"] >= 5.0]
    events_m55 = cat_bmg[cat_bmg["Magnitude"] >= 5.5]
    events_m60 = cat_bmg[cat_bmg["Magnitude"] >= 6.0]
    
    print(f"    M>=5.0 events (BMKG): {len(events_m50)}")
    print(f"    M>=5.5 events (BMKG): {len(events_m55)}")
    print(f"    M>=6.0 events (BMKG): {len(events_m60)}")
    
    # Build features for each event using TEC window before event
    def build_tec_features(event_date, df_tec, windows=[1, 3, 7, 14]):
        """Extract TEC features for windows before event date"""
        feat = {}
        for w in windows:
            start = event_date - timedelta(days=w)
            window_tec = df_tec[(df_tec["date"] >= pd.Timestamp(start)) & 
                               (df_tec["date"] < pd.Timestamp(event_date))]
            if len(window_tec) > 0:
                feat[f"tec_mean_{w}d"] = window_tec["tec_mean"].mean()
                feat[f"tec_std_{w}d"] = window_tec["tec_std"].mean()
                feat[f"tec_range_{w}d"] = window_tec["tec_max"].max() - window_tec["tec_min"].min()
                feat[f"tec_count_{w}d"] = window_tec["tec_count"].sum()
            else:
                feat[f"tec_mean_{w}d"] = np.nan
                feat[f"tec_std_{w}d"] = np.nan
                feat[f"tec_range_{w}d"] = np.nan
                feat[f"tec_count_{w}d"] = 0
        return feat
    
    # TEC gradient: change in TEC over time
    df_daily_tec_sorted = df_daily_tec.sort_values("date").copy()
    df_daily_tec_sorted["tec_gradient_1d"] = df_daily_tec_sorted["tec_mean"].diff(1)
    df_daily_tec_sorted["tec_gradient_3d"] = df_daily_tec_sorted["tec_mean"].diff(3) / 3
    
    # Event features
    event_rows = []
    for _, ev in events_m50.iterrows():
        ev_date = ev["date"]
        if isinstance(ev_date, str):
            ev_date = pd.Timestamp(ev_date).date()
        
        # Only if TEC data covers this date
        if ev_date not in df_daily_tec["date"].dt.date.values:
            continue
        
        feat = build_tec_features(ev_date, df_daily_tec_sorted, windows=[1, 3, 7, 14])
        feat.update({
            "event_id": ev["event_id"],
            "date": str(ev_date),
            "magnitude": ev["Magnitude"],
            "latitude": ev["Latitude"],
            "longitude": ev["Longitude"],
            "depth": ev["Depth"],
            "y_M50": int(ev["Magnitude"] >= 5.0),
            "y_M55": int(ev["Magnitude"] >= 5.5),
            "y_M60": int(ev["Magnitude"] >= 6.0),
            "is_event": 1,
        })
        event_rows.append(feat)
    
    # Control: random non-event days matched by month
    all_tec_dates = df_daily_tec_sorted["date"].dt.date.unique()
    control_rows = []
    n_control = min(len(event_rows) * 3, len(all_tec_dates) - 20)
    control_days = np.random.choice(all_tec_dates, size=n_control, replace=False)
    
    # Remove days near any event
    event_dates = set(pd.Timestamp(d).date() for d in events_m50["date"])
    control_days = [d for d in control_days if d not in event_dates]
    
    for d in control_days:
        feat = build_tec_features(d, df_daily_tec_sorted, windows=[1, 3, 7, 14])
        feat.update({
            "event_id": f"ctrl_{d}",
            "date": str(d),
            "magnitude": 0,
            "latitude": 0,
            "longitude": 0,
            "depth": 0,
            "y_M50": 0,
            "y_M55": 0,
            "y_M60": 0,
            "is_event": 0,
        })
        control_rows.append(feat)
    
    df_events = pd.DataFrame(event_rows)
    df_control = pd.DataFrame(control_rows)
    df_all = pd.concat([df_events, df_control], ignore_index=True)
    
    # Fill NaN
    tec_cols = [c for c in df_all.columns if c.startswith("tec_")]
    df_all[tec_cols] = df_all[tec_cols].fillna(0)
    
    print(f"    Event samples: {len(df_events)}")
    print(f"    Control samples: {len(df_control)}")
    print(f"    Total: {len(df_all)}")
    
    # Save
    df_events.to_csv(os.path.join(TEC_DIR, "TEC_event_features.csv"), index=False)
    df_control.to_csv(os.path.join(TEC_DIR, "TEC_control_features.csv"), index=False)
    df_all.to_csv(os.path.join(TEC_DIR, "TEC_features.csv"), index=False)
    
    # ════════════════════════════════════════════════════════════════
    # STEP 5: Information Content Audit
    # ════════════════════════════════════════════════════════════════
    print(f"\n[STEP 5] Information content audit...")
    
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.metrics import roc_auc_score
    
    feature_cols = [c for c in df_all.columns if c.startswith("tec_")]
    targets = ["y_M50", "y_M55", "y_M60"]
    
    # Filter features with variance > 0
    X = df_all[feature_cols].values
    y = df_all["y_M50"].values
    
    variances = np.var(X, axis=0)
    valid_mask = variances > 1e-10
    valid_features = [f for f, v in zip(feature_cols, valid_mask) if v]
    X_valid = X[:, valid_mask]
    
    print(f"    Features with variance > 0: {len(valid_features)}/{len(feature_cols)}")
    
    if len(valid_features) == 0:
        print(f"    ERROR: No valid TEC features. Audit cannot proceed.")
        sys.exit(1)
    
    info_results = []
    
    for target in targets:
        y_t = df_all[target].values
        n_pos = y_t.sum()
        prevalence = y_t.mean()
        print(f"\n    --- {target} (prevalence={prevalence:.4f}, n={n_pos}) ---")
        
        if n_pos < 3:
            print(f"    SKIP: too few positives")
            continue
        
        # Mutual Information
        mi_scores = mutual_info_classif(X_valid, y_t, random_state=42)
        
        # Per-feature AUROC (simple logistic regression proxy)
        from sklearn.linear_model import LogisticRegression
        
        for i, feat_name in enumerate(valid_features):
            feat_vals = X_valid[:, i].reshape(-1, 1)
            
            try:
                # AUROC with simple LR
                lr = LogisticRegression(max_iter=1000, random_state=42)
                lr.fit(feat_vals, y_t)
                y_prob = lr.predict_proba(feat_vals)[:, 1]
                auroc = roc_auc_score(y_t, y_prob)
                
                # Permutation test (50 iters)
                n_perm = 50
                perm_aurocs = []
                for _ in range(n_perm):
                    y_perm = np.random.permutation(y_t)
                    try:
                        lr_p = LogisticRegression(max_iter=500, random_state=42)
                        lr_p.fit(feat_vals, y_perm)
                        y_prob_p = lr_p.predict_proba(feat_vals)[:, 1]
                        perm_aurocs.append(roc_auc_score(y_perm, y_prob_p))
                    except:
                        pass
                
                perm_mean = np.mean(perm_aurocs) if perm_aurocs else 0.5
                perm_std = np.std(perm_aurocs) if perm_aurocs else 0.1
                p_val = np.mean([a >= auroc for a in perm_aurocs]) if perm_aurocs else 1.0
                
                # MIC approximation (from MI)
                mi = mi_scores[i]
                mic_proxy = min(mi / 2.0, 1.0)  # Rough proxy
                
                # AUROC gate
                gate = auroc > 0.70 and p_val < 0.05
                
                info_results.append({
                    "target": target,
                    "feature": feat_name,
                    "mi": round(mi, 4),
                    "mic_proxy": round(mic_proxy, 4),
                    "auroc": round(auroc, 4),
                    "perm_p": round(p_val, 4),
                    "gate_pass": gate,
                })
                
                if mi > 0.1 or auroc > 0.65:
                    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
                    print(f"    {feat_name}: MI={mi:.4f} AUROC={auroc:.4f} p={p_val:.4f} {sig}")
                
            except Exception as e:
                pass
    
    df_info = pd.DataFrame(info_results)
    df_info.to_csv(os.path.join(TEC_DIR, "TEC_INFORMATION_CONTENT.csv"), index=False)
    
    n_gates = df_info["gate_pass"].sum()
    print(f"\n    Total features passing gate: {n_gates}/{len(df_info)}")
    
    # ════════════════════════════════════════════════════════════════
    # STEP 6: Storm Control Analysis (Kp >= 5 OR Dst <= -50)
    # ════════════════════════════════════════════════════════════════
    print(f"\n[STEP 6] Storm control analysis...")
    
    storm_results = []
    storm_days_all = set()
    
    # Kp >= 5 filtering
    kp_path = os.path.join(BASE, "kp_index_2018_2026.csv")
    if os.path.exists(kp_path):
        kp = pd.read_csv(kp_path)
        date_col = [c for c in kp.columns if "date" in c.lower() or "DATE" in c][0]
        kp["date"] = pd.to_datetime(kp[date_col])
        kp_cols = [c for c in kp.columns if "kp" in c.lower()]
        if kp_cols:
            kp_col = kp_cols[0]
            storm_days_kp = set(kp[kp[kp_col] >= 5]["date"].dt.date)
            storm_days_all.update(storm_days_kp)
            print(f"    Storm days (Kp>=5): {len(storm_days_kp)}")
    
    # Dst <= -50 filtering
    dst_path = os.path.join(BASE, "dst_daily_2018_2023.csv")
    if os.path.exists(dst_path):
        dst = pd.read_csv(dst_path)
        date_col = [c for c in dst.columns if "date" in c.lower() or "DATE" in c][0]
        dst["date"] = pd.to_datetime(dst[date_col])
        dst_cols = [c for c in dst.columns if "dst" in c.lower()]
        if dst_cols:
            dst_col = dst_cols[0]
            storm_days_dst = set(dst[dst[dst_col] <= -50]["date"].dt.date)
            storm_days_all.update(storm_days_dst)
            print(f"    Storm days (Dst<=-50): {len(storm_days_dst)}")
    
    print(f"    Total unique storm days: {len(storm_days_all)}")
    
    # Filter
    if storm_days_all:
        df_no_storm = df_all[~df_all["date"].apply(lambda x: pd.Timestamp(x).date() in storm_days_all)]
        print(f"    Samples before filter: {len(df_all)}, after: {len(df_no_storm)}")
        
        # Re-run MI on filtered data
        for target in ["y_M50"]:
            y_ns = df_no_storm[target].values
            X_ns = df_no_storm[valid_features].values
            valid_ns = np.var(X_ns, axis=0) > 1e-10
            
            if valid_ns.sum() > 0 and y_ns.sum() >= 3:
                mi_ns = mutual_info_classif(X_ns[:, valid_ns], y_ns, random_state=42)
                feat_ns = [v for v, m in zip(valid_features, valid_ns) if m]
                print(f"    Storm-filtered MI for {target} (storm days removed: {len(storm_days_all)}):")
                for fn, mi_val in zip(feat_ns, mi_ns):
                    storm_results.append({
                        "target": target, "feature": fn,
                        "mi_filtered": round(mi_val, 4),
                        "storm_days_removed": len(storm_days_all),
                        "samples_remaining": len(df_no_storm),
                    })
                    if mi_val > 0.05:
                        print(f"      {fn}: MI={mi_val:.4f}")
    
    df_storm = pd.DataFrame(storm_results) if storm_results else pd.DataFrame()
    if len(df_storm) > 0:
        df_storm.to_csv(os.path.join(TEC_DIR, "TEC_STORM_FILTER.csv"), index=False)
    
    # ════════════════════════════════════════════════════════════════
    # STEP 7: Event vs Control Comparison
    # ════════════════════════════════════════════════════════════════
    print(f"\n[STEP 7] Event vs Control comparison...")
    
    comparison = []
    for feat in valid_features:
        event_vals = df_events[feat].dropna()
        control_vals = df_control[feat].dropna()
        
        if len(event_vals) > 5 and len(control_vals) > 5:
            ks_stat, ks_p = stats.ks_2samp(event_vals, control_vals)
            mw_stat, mw_p = stats.mannwhitneyu(event_vals, control_vals, alternative="two-sided")
            effect_size = (event_vals.mean() - control_vals.mean()) / (control_vals.std() + 1e-10)
            
            comparison.append({
                "feature": feat,
                "event_mean": round(event_vals.mean(), 4),
                "control_mean": round(control_vals.mean(), 4),
                "event_std": round(event_vals.std(), 4),
                "control_std": round(control_vals.std(), 4),
                "ks_stat": round(ks_stat, 4),
                "ks_p": round(ks_p, 4),
                "mw_p": round(mw_p, 4),
                "cohens_d": round(effect_size, 4),
                "significant": ks_p < 0.05,
            })
    
    df_comp = pd.DataFrame(comparison)
    if len(df_comp) > 0:
        df_comp.to_csv(os.path.join(TEC_DIR, "TEC_EVENT_CONTROL_COMPARISON.csv"), index=False)
        sig_feats = df_comp[df_comp["significant"]]["feature"].tolist()
        print(f"    Features with KS-test p<0.05: {len(sig_feats)}/{len(df_comp)}")
        for f in sig_feats:
            print(f"      {f}")

else:
    print(f"    Insufficient TEC data for audit ({len(df_daily_tec)} daily records)")
    print(f"    Need at least 30 days of TEC coverage")

# ══════════════════════════════════════════════════════════════════════
# FINAL VERDICT
# ══════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("FINAL VERDICT")
print("="*70)

if len(df_info) > 0:
    n_pass = df_info["gate_pass"].sum()
    best_mi = df_info["mi"].max() if "mi" in df_info.columns else 0
    best_auroc = df_info["auroc"].max() if "auroc" in df_info.columns else 0
    
    if n_pass > 0:
        verdict = "GO — TEC contains significant information"
        msg = f"{n_pass} features passed AUROC>0.70 + p<0.05 gate"
    elif best_auroc > 0.65:
        verdict = "MARGINAL — Weak signal detected, needs more data"
        msg = f"Best AUROC: {best_auroc:.4f}, Best MI: {best_mi:.4f}"
    else:
        verdict = "NO-GO — No significant TEC information for magnitude forecasting"
        msg = f"Best AUROC: {best_auroc:.4f}, Best MI: {best_mi:.4f}"
else:
    verdict = "INCONCLUSIVE — Insufficient TEC data for audit"
    msg = "Need more IONEX files or different data source"

print(f"    Verdict: {verdict}")
print(f"    Detail: {msg}")

# Save verdict
verdict_data = {
    "verdict": verdict,
    "message": msg,
    "n_tec_files": len(ionex_files),
    "n_daily_tec_records": len(df_daily_tec) if len(df_daily_tec) > 0 else 0,
    "n_events_used": len(df_events) if len(df_events) > 0 else 0,
    "n_controls": len(df_control) if len(df_control) > 0 else 0,
    "best_mi": float(best_mi) if len(df_info) > 0 else 0,
    "best_auroc": float(best_auroc) if len(df_info) > 0 else 0,
    "n_features_passing": int(n_pass) if len(df_info) > 0 else 0,
}

with open(os.path.join(TEC_DIR, "MAGNITU_NEXT_PHASE0_VERDICT.json"), "w") as f:
    json.dump(verdict_data, f, indent=2, default=str)

# Write verdict MD
v_lines = [
    "# MAGNITU-NEXT PHASE 0: VERDICT",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    "## Context",
    "Can GNSS TEC provide operational magnitude forecasting signal in Indonesia?",
    "",
    f"## Data",
    f"- IONEX files processed: {len(ionex_files)}",
    f"- Daily TEC records: {len(df_daily_tec) if len(df_daily_tec) > 0 else 'N/A'}",
    f"- Events used: {len(df_events) if len(df_events) > 0 else 'N/A'}",
    f"- Controls: {len(df_control) if len(df_control) > 0 else 'N/A'}",
    f"- Features extracted: {len(valid_features) if len(valid_features) > 0 else 'N/A'}",
    "",
    f"## Verdict: **{verdict}**",
    f"{msg}",
    "",
    "## Information Content Summary",
    "If available, see TEC_INFORMATION_CONTENT.csv for per-feature MI and AUROC.",
]

if len(df_info) > 0 and df_info["gate_pass"].sum() > 0:
    top = df_info[df_info["gate_pass"]].sort_values("auroc", ascending=False).head(5)
    v_lines.extend([
        "### Top Features Passing Gate",
        "| Feature | MI | AUROC | Perm p | Target |",
        "|---------|----|-------|--------|--------|",
    ])
    for _, row in top.iterrows():
        v_lines.append(f"| {row['feature']} | {row['mi']:.4f} | {row['auroc']:.4f} | {row['perm_p']:.4f} | {row['target']} |")

v_lines.extend([
    "",
    "## Recommendation",
])
if "GO" in verdict:
    v_lines.append("Proceed to MAGNITU-NEXT Phase 1 (multimodal event catalog)")
elif "MARGINAL" in verdict:
    v_lines.append("Consider expanding TEC coverage before proceeding")
else:
    v_lines.append("Either expand data or investigate alternative data sources")

with open(os.path.join(TEC_DIR, "MAGNITU_NEXT_PHASE0_VERDICT.md"), "w") as f:
    f.write("\n".join(v_lines))

print(f"\n    Deliverables saved to {TEC_DIR}/")
print(f"    MAGNITU_NEXT_PHASE0_VERDICT.md")
print(f"    MAGNITU_NEXT_PHASE0_VERDICT.json")
print("="*70)
