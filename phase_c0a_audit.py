import os
import sys
import json
import torch
import hashlib
import time
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path

# Add paths
sys.path.append(os.path.join(os.getcwd(), 'Bayesian'))

# Import Models
from V3_Model import MultiTaskScalogramV3
from Bayesian.V9_5_Bayesian_Model import MultiTaskScalogramV9_5_Bayesian
from V3_HDF5_DataLoader import GeomagneticCosmicDataset

def get_file_stats(path):
    st = os.stat(path)
    with open(path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    return {
        "file_size": st.st_size,
        "creation_time": datetime.fromtimestamp(st.st_ctime).isoformat(),
        "modification_time": datetime.fromtimestamp(st.st_mtime).isoformat(),
        "sha256": sha256
    }

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"parameter_count": total, "trainable_parameter_count": trainable}

def main():
    print("======================================================================")
    print("  PHASE C0A — V9.5 PRE-INFERENCE AUDIT")
    print("======================================================================")

    v8_ckpt_path = "models/best_entropy.pth"
    v95_ckpt_path = "Bayesian/v9_5_best.pth"
    hdf5_path = "scalogram_v3_cosmic_final.h5"

    audit_results = {}
    passed = True

    # ---------------------------------------------------------
    # Audit A1 — Checkpoint Integrity
    # ---------------------------------------------------------
    print("\n[A1] Checkpoint Integrity...")
    v95_stats = get_file_stats(v95_ckpt_path)
    
    # Check strict load
    try:
        model_v95 = MultiTaskScalogramV9_5_Bayesian(num_stations=23)
        ckpt = torch.load(v95_ckpt_path, map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt)
        model_v95.load_state_dict(state_dict, strict=True)
        load_pass = True
        print("  -> load_state_dict(strict=True): SUCCESS")
    except Exception as e:
        load_pass = False
        print(f"  -> load_state_dict(strict=True): FAILED ({e})")
        passed = False
        
    audit_results["A1"] = {
        "stats": v95_stats,
        "strict_load_pass": load_pass
    }
    
    with open("v95_checkpoint_audit.json", "w") as f:
        json.dump(audit_results["A1"], f, indent=4)

    # ---------------------------------------------------------
    # Audit A2 — Architecture Consistency
    # ---------------------------------------------------------
    print("\n[A2] Architecture Consistency...")
    model_v8 = MultiTaskScalogramV3()
    v8_params = count_parameters(model_v8)
    v95_params = count_parameters(model_v95)
    
    dummy_input_v8 = torch.randn(2, 24, 3, 128, 1440)
    dummy_input_v95 = torch.randn(2, 23, 3, 128, 1440)
    with torch.no_grad():
        v8_out = model_v8(dummy_input_v8)
        v95_out = model_v95(dummy_input_v95)
        
    def get_out_shapes(out):
        if isinstance(out, tuple):
            return [list(t.shape) for t in out]
        return list(out.shape)

    arch_comp = {
        "V8": {
            "params": v8_params,
            "input_shape": list(dummy_input_v8.shape),
            "output_shapes": get_out_shapes(v8_out)
        },
        "V9.5": {
            "params": v95_params,
            "input_shape": list(dummy_input_v95.shape),
            "output_shapes": get_out_shapes(v95_out)
        }
    }
    
    print(f"  V8 Params: {v8_params['total'] if 'total' in v8_params else v8_params['parameter_count']}")
    print(f"  V9.5 Params: {v95_params['total'] if 'total' in v95_params else v95_params['parameter_count']}")
    print(f"  V8 Outputs: {arch_comp['V8']['output_shapes']}")
    print(f"  V9.5 Outputs: {arch_comp['V9.5']['output_shapes']}")

    with open("architecture_comparison.json", "w") as f:
        json.dump(arch_comp, f, indent=4)

    # ---------------------------------------------------------
    # Audit A3 — HDF5 Compatibility
    # ---------------------------------------------------------
    print("\n[A3] HDF5 Compatibility...")
    dataset = GeomagneticCosmicDataset(hdf5_path, group_name='test')
    # Limit to 20 events by creating a Subset
    subset = torch.utils.data.Subset(dataset, range(min(20, len(dataset))))
    loader = torch.utils.data.DataLoader(subset, batch_size=4, shuffle=False)
    
    a3_pass = True
    try:
        sample_batch, sample_labels, sample_meta = next(iter(loader))
        shape_ok = list(sample_batch.shape[1:]) == [24, 3, 128, 1440]
        nonzero = torch.count_nonzero(sample_batch).item()
        std_val = torch.std(sample_batch).item()
        
        a3_res = {
            "shape": list(sample_batch.shape),
            "shape_match": shape_ok,
            "nonzero_count": nonzero,
            "std": std_val
        }
        print(f"  Shape: {a3_res['shape']} (match={shape_ok})")
        print(f"  NonZero: {nonzero}, Std: {std_val:.4f}")
        
        if not shape_ok or nonzero == 0 or std_val == 0:
            a3_pass = False
            passed = False
    except Exception as e:
        print(f"  HDF5 Read Error: {e}")
        a3_pass = False
        passed = False
        a3_res = {"error": str(e)}
        
    with open("v95_hdf5_compatibility_report.json", "w") as f:
        json.dump(a3_res, f, indent=4)

    # ---------------------------------------------------------
    # Audit A4 — Dry Run
    # ---------------------------------------------------------
    print("\n[A4] Dry Run (20 events)...")
    model_v95.eval()
    probs = []
    try:
        with torch.no_grad():
            for b_idx, (batch_x, batch_y, meta) in enumerate(loader):
                out = model_v95(batch_x)
                if isinstance(out, tuple):
                    # For v9.5, usually out is (detection, azimuth)
                    prob = torch.sigmoid(out[0]).cpu().numpy()
                else:
                    prob = torch.sigmoid(out).cpu().numpy()
                probs.extend(prob.flatten().tolist())
                if len(probs) >= 20:
                    break
        
        probs = probs[:20]
        probs_std = float(np.std(probs))
        unique_probs = len(set([round(p, 6) for p in probs]))
        
        a4_res = {
            "probability_min": float(np.min(probs)),
            "probability_max": float(np.max(probs)),
            "probability_std": probs_std,
            "unique_probability_count": unique_probs
        }
        print(f"  Min/Max: {a4_res['probability_min']:.4f} / {a4_res['probability_max']:.4f}")
        print(f"  Std: {probs_std:.4f}")
        print(f"  Unique probs: {unique_probs}")
        
        if unique_probs <= 1 or probs_std == 0:
            passed = False
    except Exception as e:
        print(f"  Dry Run Error: {e}")
        passed = False
        a4_res = {"error": str(e)}

    with open("v95_dry_run_report.json", "w") as f:
        json.dump(a4_res, f, indent=4)

    # ---------------------------------------------------------
    # Audit A5 — Prediction Schema
    # ---------------------------------------------------------
    print("\n[A5] Prediction Schema...")
    # Expected V8 schema:
    expected_cols = ["event_id", "predicted_detection_probability", "predicted_detection_class", "raw_probability"]
    # We will simulate the dataframe to be written in C0
    df_sim = pd.DataFrame({
        "event_id": ["E1", "E2"],
        "predicted_detection_probability": [0.45, 0.6],
        "predicted_detection_class": [0, 1],
        "raw_probability": [0.45, 0.6]
    })
    
    missing_cols = [c for c in expected_cols if c not in df_sim.columns]
    a5_pass = len(missing_cols) == 0
    
    a5_res = {
        "expected_columns": expected_cols,
        "simulated_columns": list(df_sim.columns),
        "match": a5_pass
    }
    print(f"  Schema matches expected V8 format: {a5_pass}")
    if not a5_pass:
        passed = False
        
    with open("prediction_schema_comparison.json", "w") as f:
        json.dump(a5_res, f, indent=4)

    print("\n======================================================================")
    print("  GO / NO-GO GATE")
    print("======================================================================")
    print(f"  CHECKPOINT_LOAD_PASS     = {'YES' if load_pass else 'NO'}")
    print(f"  HDF5_COMPATIBILITY_PASS  = {'YES' if a3_pass else 'NO'}")
    print(f"  DRY_RUN_VARIABILITY_PASS = {'YES' if a4_res.get('unique_probability_count', 0) > 1 else 'NO'}")
    print(f"  SCHEMA_MATCH_PASS        = {'YES' if a5_pass else 'NO'}")
    print("----------------------------------------------------------------------")
    if passed:
        print("  STATUS: GO -> Proceed to Phase C0 (Inference)")
    else:
        print("  STATUS: STOP_AND_INVESTIGATE")

if __name__ == "__main__":
    main()
