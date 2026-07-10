# -*- coding: utf-8 -*-
"""
Phase P2 Advanced — Event-Centered Temporal Analysis
=====================================================
P2.1  Event-Centered Probability Curves
      Mean/median/95%CI per days_before, aggregated by magnitude stratum.

P2.2  Station-Level Lead-Time Analysis
      Per-station probability contribution, sensitivity, stability.

P2.3  Bootstrap Confidence Analysis
      1000 resamples for delta, pearson_r, ROC-AUC with 95% CI.

Outputs:
  debug/figures_p2_advanced/
  debug/p2_advanced_results.json
  debug/event_centered_probability_table.csv
  debug/station_leadtime_report.csv
  debug/bootstrap_confidence_report.csv
"""

import json, datetime, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE      = Path('D:/multi/scalogramv3')
DEBUG_DIR = BASE / 'debug'
FIG_DIR   = DEBUG_DIR / 'figures_p2_advanced'
FIG_DIR.mkdir(parents=True, exist_ok=True)

PRED_FILE  = BASE / 'predictions_best_entropy.csv'
CATALOG    = BASE / '2026_blindtest_sanitized.csv'
H5_DIR     = BASE / '2026' / 'scalogram'
MAX_LEAD   = 14
N_BOOT     = 1000
MAG_STRATA = [5.0, 5.5, 6.0]

# ── Load ──────────────────────────────────────────────────────────────────
df_pred = pd.read_csv(PRED_FILE)
df_cat  = pd.read_csv(CATALOG)
if 'Event ID' in df_cat.columns:
    df_cat = df_cat.rename(columns={'Event ID': 'event_id',
                                    'Date time': 'timestamp'})
df_cat['Magnitude'] = pd.to_numeric(df_cat['Magnitude'], errors='coerce')
df_cat['ts']   = pd.to_datetime(df_cat['timestamp'], errors='coerce', utc=True)
df_cat['date'] = df_cat['ts'].dt.normalize()

df = df_pred.merge(
    df_cat[['event_id','Magnitude','ts','date','Latitude','Longitude']],
    on='event_id', how='left')
df['prob'] = df['predicted_detection_probability']
df['date'] = pd.to_datetime(df['date'], utc=True)

# Daily mean probability across all events on same date
daily_prob = (df.groupby('date')['prob']
              .mean().reset_index()
              .rename(columns={'prob': 'mean_prob'}))
daily_prob = daily_prob.sort_values('date').reset_index(drop=True)

# Per-station daily probability from HDF5 predictions
# (we have per-event predictions; map back to station via HDF5 index)
import re
pattern = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
h5_index = {}
for f in sorted(H5_DIR.glob('*.h5')):
    m = pattern.match(f.name)
    if m:
        stn, date = m.group(1), m.group(2)
        h5_index.setdefault(date, []).append(stn)

OVERALL_MEAN = float(df['prob'].mean())
OVERALL_STD  = float(df['prob'].std())
print(f'Loaded: {len(df)} predictions, {len(daily_prob)} unique dates')
print(f'Overall mean={OVERALL_MEAN:.4f}  std={OVERALL_STD:.4f}')

# ── Helpers ───────────────────────────────────────────────────────────────
def roc_auc_fast(y_true, y_score):
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return np.nan
    pos = y_score[y_true == 1]; neg = y_score[y_true == 0]
    auc = np.mean([np.mean(p > neg) + 0.5 * np.mean(p == neg) for p in pos])
    return float(auc)

def ci95(arr):
    arr = np.asarray(arr)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

def build_leadtime_records(targets_df, daily_prob_df, max_lead):
    """Build (eq_id, eq_mag, days_before, prob) records."""
    records = []
    for _, eq in targets_df.iterrows():
        eq_date = eq['date']
        for d in range(max_lead + 1):
            obs_date = eq_date - pd.Timedelta(days=d)
            row = daily_prob_df[daily_prob_df['date'] == obs_date]
            if len(row) > 0:
                records.append({
                    'eq_id':       eq['event_id'],
                    'eq_mag':      float(eq['Magnitude']),
                    'days_before': d,
                    'prob':        float(row['mean_prob'].iloc[0]),
                })
    return pd.DataFrame(records)

# ─────────────────────────────────────────────────────────────────────────────
# P2.1 — Event-Centered Probability Curves
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('P2.1 — EVENT-CENTERED PROBABILITY CURVES')
print('='*70)

p21_results = {}
csv_rows    = []
fig1, axes1 = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

for mi, mag_th in enumerate(MAG_STRATA):
    targets = df_cat[df_cat['Magnitude'] >= mag_th].copy()
    targets['date'] = pd.to_datetime(targets['date'], utc=True)
    df_lt = build_leadtime_records(targets, daily_prob, MAX_LEAD)

    if len(df_lt) == 0:
        print(f'  M>={mag_th}: no records'); continue

    # Per days_before: mean, median, 95% CI via percentile
    agg_rows = []
    for d in range(MAX_LEAD + 1):
        sub = df_lt[df_lt['days_before'] == d]['prob'].values
        if len(sub) == 0: continue
        agg_rows.append({
            'days_before': d,
            'mean':   float(sub.mean()),
            'median': float(np.median(sub)),
            'p025':   float(np.percentile(sub, 2.5)),
            'p975':   float(np.percentile(sub, 97.5)),
            'p25':    float(np.percentile(sub, 25)),
            'p75':    float(np.percentile(sub, 75)),
            'n':      len(sub),
        })
        csv_rows.append({'mag_stratum': f'M>={mag_th}',
                         'days_before': d, **agg_rows[-1]})

    agg = pd.DataFrame(agg_rows).sort_values('days_before')

    # Monotonicity check: does mean increase as days_before decreases?
    corr_mean = float(np.corrcoef(agg['days_before'], agg['mean'])[0,1])
    # Gradient: slope of mean prob from T-14 to T-0
    slope = float(np.polyfit(agg['days_before'], agg['mean'], 1)[0])

    p21_results[f'M>={mag_th}'] = {
        'n_events':       len(targets),
        'n_records':      len(df_lt),
        'pearson_r':      round(corr_mean, 4),
        'slope_per_day':  round(slope, 6),
        'mean_at_T0':     round(float(agg[agg['days_before']==0]['mean'].iloc[0]), 6),
        'mean_at_T14':    round(float(agg[agg['days_before']==14]['mean'].iloc[0])
                                if 14 in agg['days_before'].values else np.nan, 6),
        'monotonic_direction': 'INCREASING_TOWARD_EQ' if slope < 0 else 'DECREASING',
    }

    print(f'  M>={mag_th}  n={len(targets):>3}  '
          f'r={corr_mean:+.4f}  slope={slope:+.6f}  '
          f'T0={agg[agg["days_before"]==0]["mean"].iloc[0]:.4f}  '
          f'dir={p21_results[f"M>={mag_th}"]["monotonic_direction"]}')

    # Plot
    ax = axes1[mi]
    xs = agg['days_before'].values
    ax.fill_between(xs, agg['p025'], agg['p975'],
                    alpha=0.15, color='steelblue', label='95% CI')
    ax.fill_between(xs, agg['p25'],  agg['p75'],
                    alpha=0.30, color='steelblue', label='IQR')
    ax.plot(xs, agg['mean'],   color='steelblue', lw=2,
            marker='o', ms=4, label='Mean')
    ax.plot(xs, agg['median'], color='tomato',    lw=1.5,
            ls='--', label='Median')
    ax.axhline(OVERALL_MEAN, color='gray', ls=':', lw=1,
               label=f'Overall mean ({OVERALL_MEAN:.4f})')
    ax.set_xlabel('Days Before Earthquake')
    ax.set_ylabel('Predicted Probability')
    ax.set_title(f'M≥{mag_th}  (n={len(targets)})\n'
                 f'r={corr_mean:+.4f}  slope={slope:+.6f}/day')
    ax.invert_xaxis()
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

plt.suptitle('P2.1 — Event-Centered Probability Curves (best_entropy)',
             fontsize=11, y=1.01)
plt.tight_layout()
fig1.savefig(FIG_DIR / 'p21_event_centered_curves.png',
             dpi=200, bbox_inches='tight')
plt.close(fig1)

pd.DataFrame(csv_rows).to_csv(
    DEBUG_DIR / 'event_centered_probability_table.csv', index=False)
print(f'  -> Saved: p21_event_centered_curves.png')
print(f'  -> Saved: event_centered_probability_table.csv')

# ─────────────────────────────────────────────────────────────────────────────
# P2.3 — Bootstrap Confidence Analysis (before P2.2 — higher priority)
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('P2.3 — BOOTSTRAP CONFIDENCE ANALYSIS (1000 resamples)')
print('='*70)

p23_results = {}

for mag_th in MAG_STRATA:
    targets = df_cat[df_cat['Magnitude'] >= mag_th].copy()
    targets['date'] = pd.to_datetime(targets['date'], utc=True)
    df_lt = build_leadtime_records(targets, daily_prob, MAX_LEAD)
    if len(df_lt) == 0: continue

    n_events = len(targets)
    eq_ids   = df_lt['eq_id'].unique()

    boot_delta = []
    boot_corr  = []
    boot_auc   = []

    for _ in range(N_BOOT):
        # Resample events (not observations) to preserve temporal structure
        sampled_ids = np.random.choice(eq_ids, size=len(eq_ids), replace=True)
        boot_df = pd.concat([df_lt[df_lt['eq_id'] == eid]
                             for eid in sampled_ids], ignore_index=True)

        near = boot_df[boot_df['days_before'] <= 3]['prob'].values
        far  = boot_df[boot_df['days_before'] >= 11]['prob'].values
        if len(near) > 0 and len(far) > 0:
            boot_delta.append(near.mean() - far.mean())

        if len(boot_df) > 2:
            r = np.corrcoef(boot_df['days_before'], boot_df['prob'])[0,1]
            boot_corr.append(float(r))

        # ROC-AUC: label=1 if days_before <= 3
        y_true = (boot_df['days_before'] <= 3).astype(int).values
        y_prob = boot_df['prob'].values
        auc = roc_auc_fast(y_true, y_prob)
        if not np.isnan(auc):
            boot_auc.append(auc)

    # Point estimates from full data
    near_full = df_lt[df_lt['days_before'] <= 3]['prob'].values
    far_full  = df_lt[df_lt['days_before'] >= 11]['prob'].values
    delta_pt  = float(near_full.mean() - far_full.mean())
    corr_pt   = float(np.corrcoef(df_lt['days_before'], df_lt['prob'])[0,1])
    y_t = (df_lt['days_before'] <= 3).astype(int).values
    auc_pt = roc_auc_fast(y_t, df_lt['prob'].values)

    d_lo, d_hi = ci95(boot_delta) if boot_delta else (np.nan, np.nan)
    r_lo, r_hi = ci95(boot_corr)  if boot_corr  else (np.nan, np.nan)
    a_lo, a_hi = ci95(boot_auc)   if boot_auc   else (np.nan, np.nan)

    # Does CI for delta exclude 0?
    delta_sig = 'YES' if (d_lo > 0 or d_hi < 0) else 'NO'
    # Does CI for corr exclude 0?
    corr_sig  = 'YES' if (r_lo > 0 or r_hi < 0) else 'NO'

    p23_results[f'M>={mag_th}'] = {
        'n_events':          n_events,
        'n_boot':            N_BOOT,
        'delta_point':       round(delta_pt, 6),
        'delta_ci95_lo':     round(d_lo, 6),
        'delta_ci95_hi':     round(d_hi, 6),
        'delta_excludes_0':  delta_sig,
        'corr_point':        round(corr_pt, 4),
        'corr_ci95_lo':      round(r_lo, 4),
        'corr_ci95_hi':      round(r_hi, 4),
        'corr_excludes_0':   corr_sig,
        'auc_near_vs_far_point': round(auc_pt, 4) if not np.isnan(auc_pt) else None,
        'auc_ci95_lo':       round(a_lo, 4),
        'auc_ci95_hi':       round(a_hi, 4),
    }

    print(f'  M>={mag_th}  n={n_events}')
    print(f'    delta  = {delta_pt:+.4f}  95%CI [{d_lo:+.4f}, {d_hi:+.4f}]'
          f'  excl_0={delta_sig}')
    print(f'    corr   = {corr_pt:+.4f}  95%CI [{r_lo:+.4f}, {r_hi:+.4f}]'
          f'  excl_0={corr_sig}')
    print(f'    AUC    = {auc_pt:.4f}   95%CI [{a_lo:.4f}, {a_hi:.4f}]')

# Bootstrap CI plot
fig3, axes3 = plt.subplots(1, 3, figsize=(15, 5))
metrics_boot = [
    ('delta_point', 'delta_ci95_lo', 'delta_ci95_hi',
     'Delta (near−far)', 0, 'tomato'),
    ('corr_point',  'corr_ci95_lo',  'corr_ci95_hi',
     'Pearson r (days_before vs prob)', 0, 'steelblue'),
    ('auc_near_vs_far_point', 'auc_ci95_lo', 'auc_ci95_hi',
     'AUC (near vs far label)', 0.5, 'green'),
]
for ax, (pt_k, lo_k, hi_k, ylabel, ref, col) in zip(axes3, metrics_boot):
    strata = list(p23_results.keys())
    pts  = [p23_results[s].get(pt_k, np.nan) for s in strata]
    los  = [p23_results[s].get(lo_k, np.nan) for s in strata]
    his  = [p23_results[s].get(hi_k, np.nan) for s in strata]
    xs   = np.arange(len(strata))
    errs = [[p - l for p, l in zip(pts, los)],
            [h - p for p, h in zip(pts, his)]]
    ax.bar(xs, pts, color=col, alpha=0.7, edgecolor='black')
    ax.errorbar(xs, pts, yerr=errs, fmt='none',
                color='black', capsize=5, lw=1.5)
    ax.axhline(ref, color='gray', ls='--', lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(strata, fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(f'{ylabel}\n(point + 95% CI)')
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('P2.3 — Bootstrap Confidence Intervals (N=1000, event-resampled)',
             fontsize=11, y=1.01)
plt.tight_layout()
fig3.savefig(FIG_DIR / 'p23_bootstrap_ci.png', dpi=200, bbox_inches='tight')
plt.close(fig3)

pd.DataFrame([
    {'stratum': k, **{kk: vv for kk, vv in v.items()
                      if kk not in ['n_boot']}}
    for k, v in p23_results.items()
]).to_csv(DEBUG_DIR / 'bootstrap_confidence_report.csv', index=False)
print(f'  -> Saved: p23_bootstrap_ci.png')
print(f'  -> Saved: bootstrap_confidence_report.csv')

# ─────────────────────────────────────────────────────────────────────────────
# P2.2 — Station-Level Lead-Time Analysis
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('P2.2 — STATION-LEVEL LEAD-TIME ANALYSIS')
print('='*70)

# Load per-station per-date probabilities from HDF5 adapter
# Re-run inference per station using the saved predictions
# Strategy: use hdf5_adapter load_scalogram per station, run model
# For efficiency: load per-station tensors from HDF5 directly,
# compute probability using saved checkpoint

import sys, importlib.util, hashlib, torch
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'ScalogramV3_V8_Repository' / 'model'))

arch_path = BASE / 'ScalogramV3_V8_Repository' / 'model' / 'V3_Model_v8.py'
spec = importlib.util.spec_from_file_location('V3_Model_v8', str(arch_path))
mod  = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ModelClass = mod.MultiTaskScalogramV3_v8

ckpt_path = BASE / 'checkpoints' / 'best_entropy.pth'
state = torch.load(str(ckpt_path), map_location='cpu')
sd    = state.get('model_state_dict', state)
model = ModelClass(pretrained=False)
model.load_state_dict(sd, strict=False)
model.eval()
print(f'  Model loaded: best_entropy')

import h5py
# Get all stations from first available date
sample_date = list(h5_index.keys())[0]
ALL_STATIONS = sorted(h5_index[sample_date])
print(f'  Stations: {len(ALL_STATIONS)}  {ALL_STATIONS}')

# For M>=5.0 targets, compute per-station probability at T=0 and T=7
targets_50 = df_cat[df_cat['Magnitude'] >= 5.0].copy()
targets_50['date'] = pd.to_datetime(targets_50['date'], utc=True)
targets_50 = targets_50.head(30)  # limit to 30 events for speed

station_records = []
print(f'  Computing per-station probs for {len(targets_50)} events × '
      f'{len(ALL_STATIONS)} stations × 2 time points...')

with torch.no_grad():
    for _, eq in targets_50.iterrows():
        for days_offset in [0, 7]:
            obs_date = eq['date'] - pd.Timedelta(days=days_offset)
            date_str  = obs_date.strftime('%Y%m%d')
            if date_str not in h5_index:
                continue
            for stn in ALL_STATIONS:
                h5_path = H5_DIR / f'scalogram_{stn}_{date_str}.h5'
                if not h5_path.is_file():
                    continue
                try:
                    with h5py.File(str(h5_path), 'r') as hf:
                        t = np.array(hf['daily'][stn]['tensors'][0],
                                     dtype=np.float32)
                        c = np.array(hf['daily'][stn]['cosmic_features'][0],
                                     dtype=np.float32)
                    x_img    = torch.from_numpy(t).unsqueeze(0)
                    kp_n     = float(c[0]) / 9.0
                    dst_n    = float(np.tanh(c[1] / 50.0))
                    x_cosmic = torch.tensor([[kp_n, dst_n]])
                    out      = model(x_img, x_cosmic)
                    probs    = torch.softmax(out[0], dim=1)
                    prob_c1  = float(probs[0, 1].item())
                    station_records.append({
                        'eq_id':       eq['event_id'],
                        'eq_mag':      float(eq['Magnitude']),
                        'days_before': days_offset,
                        'station':     stn,
                        'prob':        prob_c1,
                    })
                except Exception:
                    continue

df_stn = pd.DataFrame(station_records)
print(f'  Records: {len(df_stn)}')

if len(df_stn) > 0:
    # Per-station: mean prob at T=0 vs T=7, delta, stability (std)
    stn_rows = []
    for stn in ALL_STATIONS:
        sub = df_stn[df_stn['station'] == stn]
        if len(sub) == 0: continue
        t0  = sub[sub['days_before'] == 0]['prob']
        t7  = sub[sub['days_before'] == 7]['prob']
        stn_rows.append({
            'station':      stn,
            'n_events':     len(t0),
            'mean_T0':      round(float(t0.mean()), 6) if len(t0) > 0 else None,
            'mean_T7':      round(float(t7.mean()), 6) if len(t7) > 0 else None,
            'delta_T0_T7':  round(float(t0.mean() - t7.mean()), 6)
                            if len(t0) > 0 and len(t7) > 0 else None,
            'std_T0':       round(float(t0.std()), 6)  if len(t0) > 1 else None,
            'sensitivity':  'HIGH'   if (len(t0) > 0 and len(t7) > 0 and
                                         t0.mean() - t7.mean() > 0.002)
                            else 'LOW',
        })

    df_stn_report = pd.DataFrame(stn_rows).sort_values(
        'delta_T0_T7', ascending=False, na_position='last')
    df_stn_report.to_csv(DEBUG_DIR / 'station_leadtime_report.csv', index=False)

    # Station ranking by delta
    df_rank = df_stn_report.dropna(subset=['delta_T0_T7'])
    df_rank['rank'] = range(1, len(df_rank) + 1)
    df_rank[['station','rank','delta_T0_T7','mean_T0','mean_T7',
             'std_T0','sensitivity']].to_csv(
        DEBUG_DIR / 'station_ranking.csv', index=False)

    print(f'\n  Top 5 stations by delta (T0 - T7):')
    print(f'  {"Station":>8} {"delta":>8} {"mean_T0":>9} '
          f'{"mean_T7":>9} {"sensitivity":>12}')
    print('  ' + '-'*50)
    for _, r in df_rank.head(5).iterrows():
        print(f'  {r["station"]:>8} {r["delta_T0_T7"]:>8.4f} '
              f'{r["mean_T0"]:>9.4f} {r["mean_T7"]:>9.4f} '
              f'{r["sensitivity"]:>12}')

    # Plot: station delta bar chart
    fig2, ax2 = plt.subplots(figsize=(14, 5))
    colors_bar = ['#2ca02c' if d > 0 else '#d62728'
                  for d in df_rank['delta_T0_T7']]
    ax2.bar(df_rank['station'], df_rank['delta_T0_T7'],
            color=colors_bar, alpha=0.8, edgecolor='black')
    ax2.axhline(0, color='black', lw=0.8)
    ax2.set_xlabel('Station')
    ax2.set_ylabel('Delta (mean_T0 − mean_T7)')
    ax2.set_title('P2.2 — Station Lead-Time Sensitivity\n'
                  '(green=prob higher at T0, red=lower)')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig2.savefig(FIG_DIR / 'p22_station_sensitivity.png',
                 dpi=200, bbox_inches='tight')
    plt.close(fig2)
    print(f'  -> Saved: p22_station_sensitivity.png')
    print(f'  -> Saved: station_leadtime_report.csv')
    print(f'  -> Saved: station_ranking.csv')

    p22_results = {
        'n_events_analyzed': len(targets_50),
        'n_stations':        len(ALL_STATIONS),
        'stations_positive_delta': int((df_rank['delta_T0_T7'] > 0).sum()),
        'stations_negative_delta': int((df_rank['delta_T0_T7'] <= 0).sum()),
        'top_station':       str(df_rank.iloc[0]['station'])
                             if len(df_rank) > 0 else None,
        'top_delta':         round(float(df_rank.iloc[0]['delta_T0_T7']), 6)
                             if len(df_rank) > 0 else None,
    }
else:
    print('  [SKIP] No station records generated')
    p22_results = {'error': 'no_records'}

# ─────────────────────────────────────────────────────────────────────────────
# Save all + Final Output
# ─────────────────────────────────────────────────────────────────────────────
out_json = DEBUG_DIR / 'p2_advanced_results.json'
with open(out_json, 'w') as fp:
    json.dump({
        'timestamp_utc': datetime.datetime.now(
                             datetime.timezone.utc).isoformat(),
        'checkpoint':    'best_entropy',
        'n_bootstrap':   N_BOOT,
        'P2_1_event_centered':   p21_results,
        'P2_3_bootstrap':        p23_results,
        'P2_2_station':          p22_results,
    }, fp, indent=2)
print(f'\n  -> Saved: {out_json}')

print('\n' + '='*70)
print('  REQUIRED FINAL OUTPUT — P2.1 / P2.3 / P2.2')
print('='*70)

print('\n  P2.1 — EVENT-CENTERED CURVES')
print(f'  {"Stratum":<10} {"n_ev":>5} {"r":>7} '
      f'{"slope/day":>11} {"T0_mean":>9} {"direction":>25}')
print('  ' + '-'*70)
for k, v in p21_results.items():
    print(f'  {k:<10} {v["n_events"]:>5} {v["pearson_r"]:>7.4f} '
          f'{v["slope_per_day"]:>11.6f} {v["mean_at_T0"]:>9.4f} '
          f'{v["monotonic_direction"]:>25}')

print('\n  P2.3 — BOOTSTRAP CI (N=1000, event-resampled)')
print(f'  {"Stratum":<10} {"delta":>8} {"CI_lo":>8} {"CI_hi":>8} '
      f'{"excl_0":>7} {"corr":>7} {"CI_lo":>8} {"CI_hi":>8} {"excl_0":>7}')
print('  ' + '-'*75)
for k, v in p23_results.items():
    print(f'  {k:<10} {v["delta_point"]:>8.4f} '
          f'{v["delta_ci95_lo"]:>8.4f} {v["delta_ci95_hi"]:>8.4f} '
          f'{v["delta_excludes_0"]:>7}  '
          f'{v["corr_point"]:>7.4f} '
          f'{v["corr_ci95_lo"]:>8.4f} {v["corr_ci95_hi"]:>8.4f} '
          f'{v["corr_excludes_0"]:>7}')

print('\n  P2.2 — STATION SENSITIVITY')
if 'error' not in p22_results:
    print(f'  stations_positive_delta = {p22_results["stations_positive_delta"]}')
    print(f'  stations_negative_delta = {p22_results["stations_negative_delta"]}')
    print(f'  top_station             = {p22_results["top_station"]}  '
          f'delta={p22_results["top_delta"]}')
else:
    print(f'  {p22_results["error"]}')

print(f'\n  Figures -> {FIG_DIR}')
print('='*70)
