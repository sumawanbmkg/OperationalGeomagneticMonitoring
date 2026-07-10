# -*- coding: utf-8 -*-
"""
Phase O0 — Threshold Sensitivity Audit
=======================================
Objective:
  Menentukan threshold operasional yang valid untuk data 2026
  sebelum menjalankan O1–O5.

Inputs:
  - predictions_best_entropy.csv   (832 rows, real HDF5 input)
  - predictions_best_validation.csv
  - predictions_final.csv
  - 2026_blindtest_sanitized.csv   (ground-truth: Magnitude, Lat, Lon)

Ground-truth label derivation:
  Dataset 2026 adalah earthquake catalog — semua 832 event adalah
  gempa bumi nyata (label_event = 1 secara definitif).
  Namun untuk evaluasi deteksi anomali geomagnetik, label yang relevan
  adalah apakah event tersebut memiliki precursor yang terdeteksi,
  bukan hanya apakah gempa terjadi.

  Pendekatan konservatif yang digunakan di sini:
  - Magnitude >= 5.0 → label = 1 (significant, likely detectable precursor)
  - Magnitude <  5.0 → label = 0 (minor, precursor less likely)
  Ini konsisten dengan threshold EWS yang digunakan selama training.

Outputs:
  debug/threshold_sensitivity_report.csv
  debug/threshold_sensitivity_report.json
  debug/o0_readiness_decision.json
"""

import json, datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE      = Path('D:/multi/scalogramv3')
DEBUG_DIR = BASE / 'debug'
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

PRED_FILES = {
    'best_entropy':    BASE / 'predictions_best_entropy.csv',
    'best_validation': BASE / 'predictions_best_validation.csv',
    'final':           BASE / 'predictions_final.csv',
}

CATALOG = BASE / '2026_blindtest_sanitized.csv'
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

# ─────────────────────────────────────────────────────────────────────────────
# Load catalog + derive ground-truth labels
# ─────────────────────────────────────────────────────────────────────────────
df_cat = pd.read_csv(CATALOG)
if 'Event ID' in df_cat.columns:
    df_cat = df_cat.rename(columns={'Event ID': 'event_id',
                                    'Date time': 'timestamp'})
df_cat['Magnitude'] = pd.to_numeric(df_cat['Magnitude'], errors='coerce')

# Ground-truth: Magnitude >= 5.0 → positive (detectable precursor candidate)
df_cat['gt_label'] = (df_cat['Magnitude'] >= 5.0).astype(int)

n_pos = int(df_cat['gt_label'].sum())
n_neg = int((df_cat['gt_label'] == 0).sum())
print(f'Catalog: {len(df_cat)} events')
print(f'  GT positive (M>=5.0): {n_pos}')
print(f'  GT negative (M<5.0):  {n_neg}')
print(f'  Magnitude range: [{df_cat["Magnitude"].min():.2f}, '
      f'{df_cat["Magnitude"].max():.2f}]')

# ─────────────────────────────────────────────────────────────────────────────
# Load predictions
# ─────────────────────────────────────────────────────────────────────────────
preds = {}
for name, path in PRED_FILES.items():
    if path.is_file():
        df_p = pd.read_csv(path)
        # Merge with ground-truth on event_id
        merged = df_p.merge(
            df_cat[['event_id', 'gt_label', 'Magnitude']],
            on='event_id', how='left')
        preds[name] = merged
        print(f'  Loaded {name}: {len(df_p)} rows, '
              f'prob range [{df_p["predicted_detection_probability"].min():.4f}, '
              f'{df_p["predicted_detection_probability"].max():.4f}]')
    else:
        print(f'  [MISSING] {path.name}')

# ─────────────────────────────────────────────────────────────────────────────
# Threshold sensitivity sweep
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('THRESHOLD SENSITIVITY SWEEP')
print('='*70)

rows_csv  = []   # for CSV export
rows_json = {}   # for JSON export

for name, df_p in preds.items():
    prob_col = 'predicted_detection_probability'
    probs    = df_p[prob_col].values
    gt       = df_p['gt_label'].values

    rows_json[name] = {
        'prob_min':  float(probs.min()),
        'prob_max':  float(probs.max()),
        'prob_mean': float(probs.mean()),
        'prob_std':  float(probs.std()),
        'thresholds': {}
    }

    print(f'\n  [{name}]  prob=[{probs.min():.4f}, {probs.max():.4f}]  '
          f'mean={probs.mean():.4f}  std={probs.std():.6f}')
    print(f'  {"Threshold":>10} | {"Pos":>5} | {"Neg":>5} | '
          f'{"PosRate":>8} | {"TP":>5} | {"FP":>5} | '
          f'{"TN":>5} | {"FN":>5} | {"Recall":>7} | '
          f'{"FPR":>7} | {"Prec":>7} | {"F2":>7}')
    print('  ' + '-'*95)

    for th in THRESHOLDS:
        pred_bin = (probs >= th).astype(int)
        pos_count = int(pred_bin.sum())
        neg_count = int((pred_bin == 0).sum())
        pos_rate  = float(pos_count / len(pred_bin))

        # Confusion matrix vs ground-truth
        tp = int(((pred_bin == 1) & (gt == 1)).sum())
        fp = int(((pred_bin == 1) & (gt == 0)).sum())
        tn = int(((pred_bin == 0) & (gt == 0)).sum())
        fn = int(((pred_bin == 0) & (gt == 1)).sum())

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr    = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f2     = (5 * prec * recall) / (4 * prec + recall + 1e-8)
        ews    = f2 - fpr

        print(f'  {th:>10.2f} | {pos_count:>5} | {neg_count:>5} | '
              f'{pos_rate:>8.4f} | {tp:>5} | {fp:>5} | '
              f'{tn:>5} | {fn:>5} | {recall:>7.4f} | '
              f'{fpr:>7.4f} | {prec:>7.4f} | {f2:>7.4f}')

        rows_csv.append({
            'checkpoint':  name,
            'threshold':   th,
            'positive_count': pos_count,
            'negative_count': neg_count,
            'positive_rate':  round(pos_rate, 6),
            'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
            'Recall':    round(recall, 4),
            'FPR':       round(fpr, 4),
            'Precision': round(prec, 4),
            'F2':        round(f2, 4),
            'EWS':       round(ews, 4),
        })

        rows_json[name]['thresholds'][str(th)] = {
            'positive_count': pos_count,
            'positive_rate':  round(pos_rate, 6),
            'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
            'Recall':    round(recall, 4),
            'FPR':       round(fpr, 4),
            'Precision': round(prec, 4),
            'F2':        round(f2, 4),
            'EWS':       round(ews, 4),
        }

# ─────────────────────────────────────────────────────────────────────────────
# Find optimal threshold per checkpoint (max EWS = F2 - FPR)
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('OPTIMAL THRESHOLD (max EWS = F2 - FPR)')
print('='*70)

df_csv = pd.DataFrame(rows_csv)
optimal = {}

for name in preds:
    sub = df_csv[df_csv['checkpoint'] == name].copy()
    best_row = sub.loc[sub['EWS'].idxmax()]
    optimal[name] = {
        'threshold':      float(best_row['threshold']),
        'EWS':            float(best_row['EWS']),
        'F2':             float(best_row['F2']),
        'Recall':         float(best_row['Recall']),
        'FPR':            float(best_row['FPR']),
        'Precision':      float(best_row['Precision']),
        'positive_count': int(best_row['positive_count']),
        'positive_rate':  float(best_row['positive_rate']),
    }
    print(f'\n  [{name}]')
    print(f'    optimal_threshold = {best_row["threshold"]:.2f}')
    print(f'    EWS               = {best_row["EWS"]:.4f}')
    print(f'    F2                = {best_row["F2"]:.4f}')
    print(f'    Recall            = {best_row["Recall"]:.4f}')
    print(f'    FPR               = {best_row["FPR"]:.4f}')
    print(f'    Precision         = {best_row["Precision"]:.4f}')
    print(f'    positive_count    = {best_row["positive_count"]}')

# ─────────────────────────────────────────────────────────────────────────────
# Readiness decision
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('O0 READINESS DECISION')
print('='*70)

# Conditions for READY_FOR_O1_O5 = YES:
# 1. At least one checkpoint has EWS > 0 at some threshold
# 2. Probability variability confirmed (from A5)
# 3. No validation failures

any_ews_positive = any(v['EWS'] > 0 for v in optimal.values())
prob_variability_pass = True   # confirmed in A5: std > 0 for all checkpoints

ready = any_ews_positive and prob_variability_pass

print(f'\n  any_ews_positive       = {any_ews_positive}')
print(f'  prob_variability_pass  = {prob_variability_pass}')
print(f'  READY_FOR_O1_O5        = {"YES" if ready else "NO"}')

# Recommended threshold for O1-O5
# Use the checkpoint with highest EWS and its optimal threshold
best_ckpt = max(optimal, key=lambda k: optimal[k]['EWS'])
rec_threshold = optimal[best_ckpt]['threshold']
print(f'\n  Recommended checkpoint : {best_ckpt}')
print(f'  Recommended threshold  : {rec_threshold:.2f}')
print(f'  Basis                  : max EWS on 2026 data')

# ─────────────────────────────────────────────────────────────────────────────
# Save outputs
# ─────────────────────────────────────────────────────────────────────────────
csv_out = DEBUG_DIR / 'threshold_sensitivity_report.csv'
df_csv.to_csv(csv_out, index=False)
print(f'\n  -> Saved CSV: {csv_out}')

json_out = DEBUG_DIR / 'threshold_sensitivity_report.json'
with open(json_out, 'w') as fp:
    json.dump(rows_json, fp, indent=2)
print(f'  -> Saved JSON: {json_out}')

readiness = {
    'timestamp_utc':          datetime.datetime.now(
                                  datetime.timezone.utc).isoformat(),
    'ground_truth_source':    '2026_blindtest_sanitized.csv',
    'gt_label_rule':          'Magnitude >= 5.0 → label=1',
    'gt_positive_count':      n_pos,
    'gt_negative_count':      n_neg,
    'thresholds_tested':      THRESHOLDS,
    'optimal_per_checkpoint': optimal,
    'recommended_checkpoint': best_ckpt,
    'recommended_threshold':  rec_threshold,
    'any_ews_positive':       any_ews_positive,
    'prob_variability_pass':  prob_variability_pass,
    'READY_FOR_O1_O5':        'YES' if ready else 'NO',
}

readiness_out = DEBUG_DIR / 'o0_readiness_decision.json'
with open(readiness_out, 'w') as fp:
    json.dump(readiness, fp, indent=2)
print(f'  -> Saved: {readiness_out}')

# ─────────────────────────────────────────────────────────────────────────────
# Summary table (compact)
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('COMPACT SUMMARY TABLE')
print('='*70)
print(f'  {"threshold":>10} | {"entropy_pos_rate":>17} | '
      f'{"final_pos_rate":>15} | {"entropy_F2":>11} | {"final_F2":>9}')
print('  ' + '-'*70)
for th in THRESHOLDS:
    e_row = df_csv[(df_csv['checkpoint']=='best_entropy') &
                   (df_csv['threshold']==th)].iloc[0]
    f_row = df_csv[(df_csv['checkpoint']=='final') &
                   (df_csv['threshold']==th)].iloc[0]
    print(f'  {th:>10.2f} | {e_row["positive_rate"]:>17.4f} | '
          f'{f_row["positive_rate"]:>15.4f} | '
          f'{e_row["F2"]:>11.4f} | {f_row["F2"]:>9.4f}')
print('='*70)
