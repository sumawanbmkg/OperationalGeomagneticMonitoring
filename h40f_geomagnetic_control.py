"""
H4.0F: Geomagnetic Activity Control on Spectral Survivors
==========================================================
Survivors: sp_ratio_Pc3, sp_entropy, sp_ratio_Pc5
Hypothesis: spectral anomalies are driven by global geomagnetic activity (Kp)
Methods:
  F1 - Quiet filter: Kp_max_day < 3
  F2 - Strict filter: Kp_max_day < 2
  F3 - Regression residual: feature ~ Kp_mean
"""
import pandas as pd
import numpy as np
import os, warnings
warnings.filterwarnings('ignore')

WORKSPACE = r'd:\multi\scalogramv3'
OUTPUT_DIR = os.path.join(WORKSPACE, 'h40f_output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

KP_CSV = os.path.join(WORKSPACE, 'kp_index_daily_2018_2023.csv')
FEAT_PATH = os.path.join(WORKSPACE, 'debug', 'mag_v2b_swa', 'h4_0e', 'h4_0e_e1_fixed_windows.csv')

print("="*70)
print("H4.0F: GEOMAGNETIC ACTIVITY CONTROL")
print("="*70)

# -------------------------------------------------------
# STEP 1: Kp data
# -------------------------------------------------------
if not os.path.exists(KP_CSV):
    print("\n[1] Download Kp from GFZ JSON API...")
    from urllib.request import urlopen
    import json as _json
    url = "https://kp.gfz-potsdam.de/app/json/?start=2018-01-01T00:00:00Z&end=2023-01-02T23:59:59Z&index=Kp"
    with urlopen(url, timeout=60) as resp:
        data = _json.loads(resp.read().decode('utf-8'))
    df_kp = pd.DataFrame({'datetime': data['datetime'], 'Kp': data['Kp']})
    df_kp['datetime'] = pd.to_datetime(df_kp['datetime'])
    df_kp['date'] = df_kp['datetime'].dt.date
    df_kp['Kp'] = pd.to_numeric(df_kp['Kp'], errors='coerce')
    kp_daily = df_kp.groupby('date').agg(Kp_mean=('Kp','mean'), Kp_max=('Kp','max'), Kp_min=('Kp','min')).reset_index()
    kp_daily.to_csv(KP_CSV, index=False)
    print(f"  {len(kp_daily)} daily records saved")
else:
    kp_daily = pd.read_csv(KP_CSV)
    kp_daily['date'] = pd.to_datetime(kp_daily['date']).dt.date
    print(f"  {len(kp_daily)} daily records loaded")

# -------------------------------------------------------
# STEP 2: Feature data (from H4.0E)
# -------------------------------------------------------
print("\n[2] Load H4.0E feature data...")
df = pd.read_csv(FEAT_PATH)
print(f"  {len(df)} rows, {df['event_id'].nunique()} events, {df['station'].nunique()} stations")

df['event_date'] = pd.to_datetime(df['event_date']).dt.date

FEATURES = ['sp_ratio_Pc3', 'sp_entropy', 'sp_ratio_Pc5']
WINDOWS = sorted(df['window'].dropna().unique())
print(f"  Windows: {WINDOWS}")

# -------------------------------------------------------
# Helper: Cohen's d
# -------------------------------------------------------
def cohens_d(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2: return np.nan
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp = np.sqrt(((nx-1)*vx + (ny-1)*vy) / (nx + ny - 2))
    if sp < 1e-12: return 0.0
    return (np.mean(x) - np.mean(y)) / sp

# -------------------------------------------------------
# STEP 3: Merge Kp with events
# -------------------------------------------------------
print("\n[3] Merge with Kp data...")
kp_map_mean = dict(zip(kp_daily['date'], kp_daily['Kp_mean']))
kp_map_max  = dict(zip(kp_daily['date'], kp_daily['Kp_max']))

df['kp_mean'] = df['event_date'].map(kp_map_mean)
df['kp_max']  = df['event_date'].map(kp_map_max)

# Print Kp coverage
miss = df[df['kp_mean'].isna()].drop_duplicates('event_date')
print(f"  Events without Kp: {len(miss)} unique dates")
df = df.dropna(subset=['kp_mean', 'kp_max'])
print(f"  After drop: {len(df)} rows")

# -------------------------------------------------------
# STEP 4: F0, F1, F2 analysis
# -------------------------------------------------------
print("\n[4] Cohen's d under geomagnetic filtering...")
results = []

for feat in FEATURES:
    pre_col = f'{feat}_pre_mean'
    bl_col  = f'{feat}_base_mean'
    if pre_col not in df.columns: continue
    
    for win in WINDOWS:
        mask = df['window'] == win
        df_win = df[mask].dropna(subset=[pre_col, bl_col])
        if len(df_win) < 4: continue
        
        # F0: All
        d_all = cohens_d(df_win[pre_col], df_win[bl_col])
        
        # F1: Kp_max < 3 (quiet)
        q1 = df_win[df_win['kp_max'] < 3]
        d_q1 = cohens_d(q1[pre_col], q1[bl_col]) if len(q1) >= 3 else np.nan
        
        # F2: Kp_max < 2 (strict)
        q2 = df_win[df_win['kp_max'] < 2]
        d_q2 = cohens_d(q2[pre_col], q2[bl_col]) if len(q2) >= 3 else np.nan
        
        # F2b: Kp_mean < 2
        q3 = df_win[df_win['kp_mean'] < 2]
        d_q3 = cohens_d(q3[pre_col], q3[bl_col]) if len(q3) >= 3 else np.nan
        
        # Active: Kp_max >= 5
        act = df_win[df_win['kp_max'] >= 5]
        d_act = cohens_d(act[pre_col], act[bl_col]) if len(act) >= 3 else np.nan
        
        # Very active: Kp_max >= 6
        act2 = df_win[df_win['kp_max'] >= 6]
        d_act2 = cohens_d(act2[pre_col], act2[bl_col]) if len(act2) >= 2 else np.nan
        
        results.append({
            'feature': feat, 'window': win,
            'N_total': len(df_win),
            'd_all': round(d_all, 3) if not np.isnan(d_all) else None,
            'd_quiet_KpMax<3': round(d_q1,3) if not np.isnan(d_q1) else None,
            'd_quiet_KpMax<2': round(d_q2,3) if not np.isnan(d_q2) else None,
            'd_quiet_KpMean<2': round(d_q3,3) if not np.isnan(d_q3) else None,
            'd_active_KpMax>=5': round(d_act,3) if not np.isnan(d_act) else None,
            'd_active_KpMax>=6': round(d_act2,3) if not np.isnan(d_act2) else None,
            'N_quiet1': len(q1), 'N_quiet2': len(q2), 'N_active5': len(act),
            'N_active6': len(act2),
        })

df_r = pd.DataFrame(results)
print(f"\n{'Feature':>16} {'Win':>4} {'N':>4} {'d_all':>7} {'d_Kp<3':>7} {'d_Kp<2':>7} {'d_Kpm<2':>8} {'d_Kp>=5':>8} {'Nq1':>4} {'Nq2':>4} {'Na5':>4}")
for _, row in df_r.iterrows():
    da = f"{row['d_all']:.3f}" if row['d_all'] is not None else "  NA "
    d1 = f"{row['d_quiet_KpMax<3']:.3f}" if row['d_quiet_KpMax<3'] is not None else "  NA "
    d2 = f"{row['d_quiet_KpMax<2']:.3f}" if row['d_quiet_KpMax<2'] is not None else "  NA "
    d3 = f"{row['d_quiet_KpMean<2']:.3f}" if row['d_quiet_KpMean<2'] is not None else "  NA "
    d4 = f"{row['d_active_KpMax>=5']:.3f}" if row['d_active_KpMax>=5'] is not None else "  NA "
    print(f"{row['feature']:>16} {row['window']:>4} {row['N_total']:>4} {da:>7} {d1:>7} {d2:>7} {d3:>8} {d4:>8} {row['N_quiet1']:>4} {row['N_quiet2']:>4} {row['N_active5']:>4}")

# -------------------------------------------------------
# STEP 5: F3 Regression residuals
# -------------------------------------------------------
print("\n\n[5] F3: OLS residual (feature ~ Kp)...")
from sklearn.linear_model import LinearRegression

for feat in FEATURES:
    pre_col = f'{feat}_pre_mean'
    bl_col  = f'{feat}_base_mean'
    if pre_col not in df.columns: continue
    print(f"\n--- {feat} ---")
    for win in WINDOWS:
        mask = df['window'] == win
        dfw = df[mask].dropna(subset=[pre_col, bl_col, 'kp_mean'])
        if len(dfw) < 6: continue
        
        X = dfw['kp_mean'].values.reshape(-1, 1)
        
        reg_pre = LinearRegression().fit(X, dfw[pre_col])
        reg_bl  = LinearRegression().fit(X, dfw[bl_col])
        
        resid_pre = dfw[pre_col].values - reg_pre.predict(X)
        resid_bl  = dfw[bl_col].values  - reg_bl.predict(X)
        
        d_resid = cohens_d(resid_pre, resid_bl)
        d_raw   = cohens_d(dfw[pre_col], dfw[bl_col])
        r_kp_pre = np.corrcoef(dfw['kp_mean'], dfw[pre_col])[0,1]
        
        print(f"  {win}: d_resid={d_resid:.3f}  d_raw={d_raw:.3f}  r(Kp,pre)={r_kp_pre:.3f}  N={len(dfw)}")

# Save
df_r.to_csv(os.path.join(OUTPUT_DIR, 'h40f_results.csv'), index=False)
print(f"\n\nResults saved: {OUTPUT_DIR}\\h40f_results.csv")
print("\nDone.")
