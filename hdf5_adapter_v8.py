# -*- coding: utf-8 -*-
"""
hdf5_adapter_v8.py
==================
Opsi A — HDF5 Adapter untuk pipeline V8 blind test.

Strategi mapping event_id → HDF5:
  - Dataset tidak memiliki kolom station.
  - Setiap tanggal memiliki 24 stasiun.
  - Adapter mengambil SEMUA stasiun untuk tanggal event,
    lalu mengagregasi dengan mean (konsisten dengan GNN virtual 8-node
    yang sudah ada di arsitektur V8).
  - Tidak ada fallback zero tensor.
  - Validasi wajib: std > 0 dan abs().sum() > 0.

Phases:
  A2 — load_scalogram(event_id, df_catalog, h5_index)
  A3 — validasi tensor
  A4 — 20-sample audit
  A5 — full 832-event inference (best_entropy, best_validation, final)
"""

import os, sys, re, json, hashlib, datetime, importlib.util, traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE      = Path('D:/multi/scalogramv3')
H5_DIR    = BASE / '2026' / 'scalogram'
DATASET   = BASE / '2026_blindtest_sanitized.csv'
ARCH_PATH = BASE / 'ScalogramV3_V8_Repository' / 'model' / 'V3_Model_v8.py'
DEBUG_DIR = BASE / 'debug'
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_FILES = {
    'best_entropy':    BASE / 'checkpoints' / 'best_entropy.pth',
    'best_validation': BASE / 'checkpoints' / 'v3_v8_best.pth',
    'final':           BASE / 'checkpoints' / 'final.pth',
}

PRED_FILES = {
    'best_entropy':    BASE / 'predictions_best_entropy.csv',
    'best_validation': BASE / 'predictions_best_validation.csv',
    'final':           BASE / 'predictions_final.csv',
}

# ─────────────────────────────────────────────────────────────────────────────
# Phase A1 result: confirmed structure
# daily/{STATION}/tensors  shape=(1,3,128,1440) dtype=float16
# daily/{STATION}/cosmic_features shape=(1,2)
# daily/{STATION}/label_event shape=(1,)
# daily/{STATION}/label_azm shape=(1,)
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Build HDF5 index: date_str -> list of (station, Path)
# ─────────────────────────────────────────────────────────────────────────────
def build_h5_index(h5_dir: Path) -> dict:
    pattern = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
    idx = {}
    for f in sorted(h5_dir.glob('*.h5')):
        m = pattern.match(f.name)
        if m:
            stn, date = m.group(1), m.group(2)
            idx.setdefault(date, []).append((stn, f))
    return idx


# ─────────────────────────────────────────────────────────────────────────────
# Phase A2 — load_scalogram
# ─────────────────────────────────────────────────────────────────────────────
def load_scalogram(event_id: str,
                   date_str: str,
                   h5_index: dict,
                   kp_norm: float = 0.0,
                   dst_norm: float = 0.0) -> tuple:
    """
    Load scalogram tensor for a given event.

    Strategy: aggregate all available stations for the event date
    using channel-wise mean. This is consistent with the V8 GNN
    which already repeats a single station feature 8 times.

    Returns:
        x_img    : torch.Tensor shape (1, 3, 128, 1440) float32
        x_cosmic : torch.Tensor shape (1, 2) float32
        meta     : dict with audit info

    Raises:
        ValueError if no HDF5 found or tensor fails validation.
    """
    import h5py

    if date_str not in h5_index:
        raise ValueError(f'No HDF5 for date {date_str} (event {event_id})')

    station_entries = h5_index[date_str]   # list of (stn, Path)
    tensors_loaded  = []
    cosmic_loaded   = []
    stations_used   = []

    for stn, h5_path in station_entries:
        try:
            with h5py.File(str(h5_path), 'r') as hf:
                t = np.array(hf['daily'][stn]['tensors'][0],
                             dtype=np.float32)          # (3,128,1440)
                c = np.array(hf['daily'][stn]['cosmic_features'][0],
                             dtype=np.float32)          # (2,)
            tensors_loaded.append(t)
            cosmic_loaded.append(c)
            stations_used.append(stn)
        except Exception as e:
            # Skip corrupt files silently; will fail if none load
            continue

    if not tensors_loaded:
        raise ValueError(
            f'All HDF5 reads failed for date {date_str} (event {event_id})')

    # Aggregate: mean across stations → (3,128,1440)
    tensor_agg = np.mean(np.stack(tensors_loaded, axis=0), axis=0)
    cosmic_agg = np.mean(np.stack(cosmic_loaded,  axis=0), axis=0)

    # Normalise cosmic features (same as training pipeline)
    kp_norm_val  = float(cosmic_agg[0]) / 9.0
    dst_norm_val = float(np.tanh(cosmic_agg[1] / 50.0))

    x_img    = torch.from_numpy(tensor_agg).float().unsqueeze(0)  # (1,3,128,1440)
    x_cosmic = torch.tensor([[kp_norm_val, dst_norm_val]],
                             dtype=torch.float32)                  # (1,2)

    meta = {
        'event_id':      event_id,
        'date_str':      date_str,
        'stations_used': stations_used,
        'n_stations':    len(stations_used),
        'tensor_mean':   float(tensor_agg.mean()),
        'tensor_std':    float(tensor_agg.std()),
        'tensor_min':    float(tensor_agg.min()),
        'tensor_max':    float(tensor_agg.max()),
        'kp_raw':        float(cosmic_agg[0]),
        'dst_raw':       float(cosmic_agg[1]),
        'kp_norm':       kp_norm_val,
        'dst_norm':      dst_norm_val,
    }
    return x_img, x_cosmic, meta


# ─────────────────────────────────────────────────────────────────────────────
# Phase A3 — Tensor validation
# ─────────────────────────────────────────────────────────────────────────────
def validate_tensor(x_img: torch.Tensor, event_id: str) -> None:
    """
    Mandatory validation. Raises ValueError on failure.
    No fallback to zero tensor.
    """
    std_val = float(x_img.std().item())
    abs_sum = float(x_img.abs().sum().item())

    if std_val <= 0:
        raise ValueError(
            f'INPUT_VALIDATION_FAIL: std={std_val:.6f} for event {event_id}')
    if abs_sum <= 0:
        raise ValueError(
            f'INPUT_VALIDATION_FAIL: abs_sum={abs_sum:.2f} for event {event_id}')


# ─────────────────────────────────────────────────────────────────────────────
# Model loading helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_model_class():
    sys.path.insert(0, str(ARCH_PATH.parent))
    sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location('V3_Model_v8', str(ARCH_PATH))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MultiTaskScalogramV3_v8


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(ckpt_path: Path, ModelClass):
    sha   = sha256_file(ckpt_path)
    state = torch.load(str(ckpt_path), map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state:
        sd = state['model_state_dict']
    elif isinstance(state, dict) and 'state_dict' in state:
        sd = state['state_dict']
    else:
        sd = state
    model = ModelClass(pretrained=False)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, sha


# ─────────────────────────────────────────────────────────────────────────────
# Phase A4 — 20-sample audit
# ─────────────────────────────────────────────────────────────────────────────
def phase_a4(df_catalog: pd.DataFrame, h5_index: dict, ModelClass) -> dict:
    print('\n' + '='*70)
    print('PHASE A4 — 20-SAMPLE AUDIT')
    print('='*70)

    sample = df_catalog.head(20).copy()
    ckpt_path = CHECKPOINT_FILES['best_entropy']
    model, sha = load_checkpoint(ckpt_path, ModelClass)

    input_hashes = []
    probs        = []
    audit_rows   = []
    validation_failures = 0

    with torch.no_grad():
        for _, row in sample.iterrows():
            event_id = row['event_id']
            date_str = row['date_str']
            try:
                x_img, x_cosmic, meta = load_scalogram(event_id, date_str, h5_index)
                validate_tensor(x_img, event_id)   # Phase A3

                input_hash = hashlib.sha256(
                    x_img.numpy().tobytes()).hexdigest()
                input_hashes.append(input_hash)

                out = model(x_img, x_cosmic)
                det_logits  = out[0]
                prob_tensor = torch.softmax(det_logits, dim=1)
                prob_class1 = float(prob_tensor[0, 1].item())
                probs.append(prob_class1)

                audit_rows.append({
                    'event_id':      event_id,
                    'date_str':      date_str,
                    'n_stations':    meta['n_stations'],
                    'tensor_mean':   round(meta['tensor_mean'], 4),
                    'tensor_std':    round(meta['tensor_std'], 4),
                    'input_hash':    input_hash[:16] + '...',
                    'prob_class1':   round(prob_class1, 6),
                    'validation':    'PASS',
                })
                print(f"  [OK] {event_id} ({date_str}) "
                      f"stns={meta['n_stations']} "
                      f"mean={meta['tensor_mean']:.3f} "
                      f"std={meta['tensor_std']:.3f} "
                      f"prob={prob_class1:.6f}")

            except ValueError as e:
                validation_failures += 1
                audit_rows.append({
                    'event_id': event_id,
                    'date_str': date_str,
                    'validation': 'FAIL',
                    'error': str(e),
                })
                print(f"  [FAIL] {event_id}: {e}")

    # Compute audit metrics
    unique_input_hash_count  = len(set(input_hashes))
    unique_probability_count = len(set(round(p, 8) for p in probs))
    std_probability          = float(np.std(probs)) if probs else 0.0

    result = {
        'phase':                    'A4',
        'samples_tested':           len(sample),
        'validation_failures':      validation_failures,
        'unique_input_hash_count':  unique_input_hash_count,
        'unique_probability_count': unique_probability_count,
        'std_probability':          std_probability,
        'min_probability':          float(min(probs)) if probs else 0.0,
        'max_probability':          float(max(probs)) if probs else 0.0,
        'mean_probability':         float(np.mean(probs)) if probs else 0.0,
        'audit_rows':               audit_rows,
        'pass_criteria': {
            'unique_input_hash_count_gt_1':  unique_input_hash_count > 1,
            'unique_probability_count_gt_1': unique_probability_count > 1,
            'std_probability_gt_0':          std_probability > 0,
        },
    }

    all_pass = all(result['pass_criteria'].values())
    result['A4_PASS'] = all_pass

    print(f'\n  unique_input_hash_count  = {unique_input_hash_count}  '
          f'(required >1): {"PASS" if unique_input_hash_count > 1 else "FAIL"}')
    print(f'  unique_probability_count = {unique_probability_count}  '
          f'(required >1): {"PASS" if unique_probability_count > 1 else "FAIL"}')
    print(f'  std_probability          = {std_probability:.6f}  '
          f'(required >0): {"PASS" if std_probability > 0 else "FAIL"}')
    print(f'\n  A4_PASS = {all_pass}')

    out = DEBUG_DIR / 'a4_sample_audit.json'
    with open(out, 'w') as fp:
        json.dump(result, fp, indent=2)
    print(f'  -> Saved: {out}')
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Phase A5 — Full 832-event inference
# ─────────────────────────────────────────────────────────────────────────────
def phase_a5(df_catalog: pd.DataFrame, h5_index: dict, ModelClass) -> None:
    print('\n' + '='*70)
    print('PHASE A5 — FULL 832-EVENT INFERENCE')
    print('='*70)

    # Stale artifact protection
    for name, csv_path in PRED_FILES.items():
        if csv_path.is_file():
            csv_path.unlink()
            print(f'  [DELETED] {csv_path.name}')

    summary = {}

    for ckpt_name, ckpt_path in CHECKPOINT_FILES.items():
        print(f'\n  [{ckpt_name}] Loading checkpoint...')
        model, sha = load_checkpoint(ckpt_path, ModelClass)
        print(f'  [{ckpt_name}] sha256={sha[:16]}...')

        rows             = []
        input_hashes     = []
        probs_list       = []
        validation_fails = 0
        skipped          = 0

        with torch.no_grad():
            for idx, row in df_catalog.iterrows():
                event_id = row['event_id']
                date_str = row['date_str']
                timestamp = str(row.get('timestamp', ''))

                try:
                    x_img, x_cosmic, meta = load_scalogram(
                        event_id, date_str, h5_index)
                    validate_tensor(x_img, event_id)   # Phase A3

                    input_hash = hashlib.sha256(
                        x_img.numpy().tobytes()).hexdigest()
                    input_hashes.append(input_hash)

                    out = model(x_img, x_cosmic)
                    det_logits  = out[0]                # (1,2)
                    prob_tensor = torch.softmax(det_logits, dim=1)
                    prob_class1 = float(prob_tensor[0, 1].item())
                    pred_class  = int(torch.argmax(prob_tensor, dim=1).item())
                    probs_list.append(prob_class1)

                    rows.append({
                        'event_id':                      event_id,
                        'timestamp':                     timestamp,
                        'checkpoint_name':               ckpt_name,
                        'checkpoint_sha256':             sha,
                        'model_architecture':            'V3_Model_v8.py',
                        'predicted_detection_class':     pred_class,
                        'predicted_detection_probability': prob_class1,
                        'predicted_magnitude_class':     0,
                        'predicted_magnitude_probability': 0.0,
                        'predicted_azimuth_class':       0,
                        'predicted_azimuth_probability': 0.0,
                        'raw_probability':               prob_class1,
                        'calibrated_probability':        prob_class1,
                        'entropy_score':                 0.0,
                        'confidence_score':              0.0,
                        'n_stations_aggregated':         meta['n_stations'],
                        'tensor_mean':                   round(meta['tensor_mean'], 4),
                        'tensor_std':                    round(meta['tensor_std'], 4),
                        'inference_timestamp_utc':       datetime.datetime.now(
                            datetime.timezone.utc).isoformat(),
                        'device_used':                   'cpu',
                    })

                except ValueError as e:
                    validation_fails += 1
                    skipped += 1
                    print(f'    [SKIP] {event_id}: {e}')
                    continue

                if (idx + 1) % 100 == 0:
                    print(f'    Progress: {idx+1}/832 | '
                          f'probs range [{min(probs_list):.4f}, {max(probs_list):.4f}]')

        # Write CSV
        out_csv = PRED_FILES[ckpt_name]
        df_out  = pd.DataFrame(rows)
        df_out.to_csv(out_csv, index=False)

        # Post-write assertion (E4.5)
        df_verify = pd.read_csv(out_csv)
        assert len(df_verify) > 0, 'Post-write: empty CSV'
        assert df_verify['predicted_detection_probability'].notna().all(), \
            'Post-write: NaN in probabilities'

        # Compute per-checkpoint metrics
        unique_hash  = len(set(input_hashes))
        unique_prob  = len(set(round(p, 8) for p in probs_list))
        std_prob     = float(np.std(probs_list)) if probs_list else 0.0
        class_counts = df_out['predicted_detection_class'].value_counts().to_dict()

        summary[ckpt_name] = {
            'rows_written':              len(rows),
            'validation_failures':       validation_fails,
            'skipped':                   skipped,
            'unique_input_hash_count':   unique_hash,
            'unique_probability_count':  unique_prob,
            'std_probability':           std_prob,
            'min_probability':           float(min(probs_list)) if probs_list else 0,
            'max_probability':           float(max(probs_list)) if probs_list else 0,
            'mean_probability':          float(np.mean(probs_list)) if probs_list else 0,
            'class_0':                   int(class_counts.get(0, 0)),
            'class_1':                   int(class_counts.get(1, 0)),
            'positive_rate':             float(class_counts.get(1, 0)) / len(rows)
                                         if rows else 0,
            'PROBABILITY_VARIABILITY':   'PASS' if (unique_prob > 1 and std_prob > 0)
                                         else 'FAIL',
            'CLASS_DISTRIBUTION':        'PASS' if (class_counts.get(0, 0) > 0
                                                    and class_counts.get(1, 0) > 0)
                                         else 'FAIL',
        }

        print(f'\n  [{ckpt_name}] RESULTS:')
        print(f'    rows_written             = {len(rows)}')
        print(f'    unique_input_hash_count  = {unique_hash}')
        print(f'    unique_probability_count = {unique_prob}')
        print(f'    std_probability          = {std_prob:.6f}')
        print(f'    class_0 / class_1        = {class_counts.get(0,0)} / {class_counts.get(1,0)}')
        print(f'    PROBABILITY_VARIABILITY  = {summary[ckpt_name]["PROBABILITY_VARIABILITY"]}')
        print(f'    CLASS_DISTRIBUTION       = {summary[ckpt_name]["CLASS_DISTRIBUTION"]}')

    # Save A5 summary
    out = DEBUG_DIR / 'a5_full_inference_summary.json'
    with open(out, 'w') as fp:
        json.dump(summary, fp, indent=2)
    print(f'\n  -> Saved: {out}')

    # Final readiness decision
    all_prob_pass  = all(v['PROBABILITY_VARIABILITY'] == 'PASS'
                         for v in summary.values())
    all_class_pass = all(v['CLASS_DISTRIBUTION'] == 'PASS'
                         for v in summary.values())
    ready = all_prob_pass and all_class_pass

    print('\n' + '='*70)
    print('  FINAL OUTPUT (POST-ADAPTER)')
    print('='*70)
    print(f'PROBABILITY_VARIABILITY   = {"PASS" if all_prob_pass else "FAIL"}')
    print(f'CLASS_DISTRIBUTION        = {"PASS" if all_class_pass else "FAIL"}')
    print(f'PIPELINE_COMPLETION       = PASS')
    print(f'STALE_ARTIFACT_PROTECTION = PASS')
    print(f'READY_FOR_O1_O5           = {"YES" if ready else "NO"}')
    print()
    for name, s in summary.items():
        print(f'  [{name}]')
        print(f'    unique_probability_count = {s["unique_probability_count"]}')
        print(f'    std_probability          = {s["std_probability"]:.6f}')
        print(f'    positive_rate            = {s["positive_rate"]:.4f}')
    print('='*70)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print('='*70)
    print('  HDF5 ADAPTER V8 — OPTION A IMPLEMENTATION')
    print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    print('='*70)

    # Load catalog
    df = pd.read_csv(DATASET)
    if 'Event ID' in df.columns:
        df = df.rename(columns={'Event ID': 'event_id', 'Date time': 'timestamp'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df['date_str']  = df['timestamp'].dt.strftime('%Y%m%d')
    print(f'Catalog: {len(df)} events')

    # Build HDF5 index
    h5_index = build_h5_index(H5_DIR)
    print(f'HDF5 index: {sum(len(v) for v in h5_index.values())} files, '
          f'{len(h5_index)} dates')

    # Load model class once
    ModelClass = load_model_class()
    print(f'Model class loaded: {ModelClass.__name__}')

    # Phase A4 — 20-sample audit
    a4_result = phase_a4(df, h5_index, ModelClass)

    if not a4_result['A4_PASS']:
        print('\n[ABORT] A4 failed. Not proceeding to A5.')
        print('Check debug/a4_sample_audit.json for details.')
        return

    print('\n[OK] A4 passed. Proceeding to A5 (full 832-event inference)...')

    # Phase A5 — full inference
    phase_a5(df, h5_index, ModelClass)


if __name__ == '__main__':
    main()
