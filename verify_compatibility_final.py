import os
import pathlib
import hashlib
import json
import csv
import sys

# Setup paths
REPO_ROOT = pathlib.Path(r"D:/multi/scalogramv3")
sys.path.append(str(REPO_ROOT))

CHECKPOINTS = {
    "BEST_ENTROPY": REPO_ROOT / "models" / "best_entropy.pth",
    "BEST_VALIDATION": REPO_ROOT / "checkpoints" / "v3_v8_best.pth",
    "FINAL_MODEL": REPO_ROOT / "models" / "final.pth"
}

# 1. SPATIAL GNN BRIDGE (Ported from V4)
from V3_Model import MultiTaskScalogramV3
import torch

def get_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

print("Initializing MultiTaskScalogramV3...")
try:
    model = MultiTaskScalogramV3(pretrained=False)
    print("Model initialized successfully!")
except Exception as e:
    print(f"Error initializing model: {e}")
    exit(1)

results = {}

for logical_name, path in CHECKPOINTS.items():
    print(f"\nAuditing logical name: {logical_name} (File: {path})")
    
    file_exists = path.exists()
    sha = "N/A"
    size = 0
    load_success = False
    state_dict_present = False
    param_count = 0
    tensor_count = 0
    missing_keys = []
    unexpected_keys = []
    shape_mismatch_count = 0
    nan_count = 0
    inf_count = 0
    strict_load_success = False
    
    if file_exists:
        sha = get_sha256(path)
        size = path.stat().st_size
        
        # Load checkpoint
        try:
            ckpt = torch.load(path, map_location="cpu")
            load_success = True
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")
            load_success = False
            
        if load_success and ckpt is not None:
            # Check state dict
            state_dict = None
            if isinstance(ckpt, dict):
                if "model_state_dict" in ckpt:
                    state_dict = ckpt["model_state_dict"]
                    state_dict_present = True
                elif "state_dict" in ckpt:
                    state_dict = ckpt["state_dict"]
                    state_dict_present = True
                else:
                    # Treat the dict itself as state dict
                    state_dict = ckpt
                    state_dict_present = True
            else:
                state_dict = ckpt
                state_dict_present = True
                
            if state_dict:
                tensor_count = len(state_dict.keys())
                
                # Check parameters and count nan/inf
                for k, v in state_dict.items():
                    if isinstance(v, torch.Tensor):
                        param_count += v.numel()
                        nan_count += torch.isnan(v).sum().item()
                        inf_count += torch.isinf(v).sum().item()
                        
                # Check compatibility with strict=False
                model_state = model.state_dict()
                model_keys = set(model_state.keys())
                ckpt_keys = set(state_dict.keys())
                missing_keys = list(model_keys - ckpt_keys)
                unexpected_keys = list(ckpt_keys - model_keys)
                
                for k, v in state_dict.items():
                    if k in model_state:
                        if v.shape != model_state[k].shape:
                            shape_mismatch_count += 1
                            print(f"Shape mismatch in key {k}: checkpoint shape {v.shape} vs model shape {model_state[k].shape}")
                            
                try:
                    res = model.load_state_dict(state_dict, strict=False)
                except Exception as e:
                    print(f"strict=False load failed: {e}")
                    
                # Repeat with strict=True if keys and shape matches perfectly
                if shape_mismatch_count == 0 and len(missing_keys) == 0 and len(unexpected_keys) == 0:
                    try:
                        model.load_state_dict(state_dict, strict=True)
                        strict_load_success = True
                    except Exception as e:
                        print(f"strict=True load failed: {e}")
                        strict_load_success = False
                        
    # Architecture signature: e.g. layer count + first few keys
    arch_sig = "None"
    if file_exists and load_success and state_dict:
        sig_keys = sorted(list(state_dict.keys()))[:3]
        arch_sig = f"Tensors:{len(state_dict.keys())}_Keys:{'_'.join(sig_keys)}"
        
    # Determine status
    # FAIL conditions: Any of checkpoint_not_loadable, shape_mismatch, nan_parameters, architecture_incompatible
    # We define architecture_incompatible if shape_mismatch_count > 0 or load_success is False or state_dict_present is False
    status = "PASS"
    fail_reasons = []
    if not file_exists:
        status = "FAIL"
        fail_reasons.append("file_not_found")
    elif not load_success:
        status = "FAIL"
        fail_reasons.append("checkpoint_not_loadable")
    elif not state_dict_present:
        status = "FAIL"
        fail_reasons.append("state_dict_not_found")
    elif shape_mismatch_count > 0:
        status = "FAIL"
        fail_reasons.append("shape_mismatch")
    elif nan_count > 0:
        status = "FAIL"
        fail_reasons.append("nan_parameters")
    elif inf_count > 0:
        status = "FAIL"
        fail_reasons.append("inf_parameters")
    # Note: having missing/unexpected keys under strict=False is an architectural incompatibility if it is strict=True but wait:
    # is model from V3_Model.py fully compatible? Let's check missing_keys/unexpected_keys.
    # If there are missing/unexpected keys, let's mark it as FAIL due to architecture_incompatible if strict=True load fails.
    elif not strict_load_success:
        status = "FAIL"
        fail_reasons.append("architecture_incompatible")
        
    results[logical_name] = {
        "logical_name": logical_name,
        "file_name": os.path.basename(path),
        "file_exists": file_exists,
        "sha256": sha,
        "file_size": size,
        "load_success": load_success,
        "state_dict_present": state_dict_present,
        "parameter_count": param_count,
        "tensor_count": tensor_count,
        "missing_keys_count": len(missing_keys),
        "unexpected_keys_count": len(unexpected_keys),
        "shape_mismatch_count": shape_mismatch_count,
        "nan_parameter_count": nan_count,
        "inf_parameter_count": inf_count,
        "architecture_signature": arch_sig,
        "strict_load_success": strict_load_success,
        "status": status,
        "fail_reasons": ", ".join(fail_reasons) if fail_reasons else "None"
    }

# Write matrix CSV
csv_path = REPO_ROOT / "checkpoint_consistency_matrix.csv"
csv_cols = [
    "logical_name", "file_name", "file_exists", "sha256", "file_size", "load_success",
    "state_dict_present", "parameter_count", "tensor_count", "missing_keys_count",
    "unexpected_keys_count", "shape_mismatch_count", "nan_parameter_count",
    "inf_parameter_count", "architecture_signature", "strict_load_success", "status"
]
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=csv_cols)
    writer.writeheader()
    for logical_name, r in results.items():
        row_to_write = {k: r[k] for k in csv_cols}
        writer.writerow(row_to_write)
print(f"Generated {csv_path}")

# Write md report
report_path = REPO_ROOT / "model_checkpoint_consistency_report.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("# Model Checkpoint Consistency Report\n\n")
    f.write("## Checkpoint Consistency Matrix\n\n")
    f.write("| Logical Name | File Name | Exists | SHA256 | Size (Bytes) | Load Success | Params | Tensors | Shape Mismatches | NaNs | Infs | Status |\n")
    f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    for logical_name, r in results.items():
        f.write(f"| {logical_name} | {r['file_name']} | {r['file_exists']} | {r['sha256']} | {r['file_size']} | {r['load_success']} | {r['parameter_count']} | {r['tensor_count']} | {r['shape_mismatch_count']} | {r['nan_parameter_count']} | {r['inf_parameter_count']} | **{r['status']}** |\n")
        
    f.write("\n## Compatibility Details\n\n")
    for logical_name, r in results.items():
        f.write(f"### {logical_name} ({r['file_name']})\n")
        f.write(f"- File Path: `{CHECKPOINTS[logical_name]}`\n")
        f.write(f"- Strict Load Success: `{r['strict_load_success']}`\n")
        f.write(f"- Missing Keys Count: `{r['missing_keys_count']}`\n")
        f.write(f"- Unexpected Keys Count: `{r['unexpected_keys_count']}`\n")
        f.write(f"- Fail Reasons: `{r['fail_reasons']}`\n")
        f.write(f"- Architecture Signature: `{r['architecture_signature']}`\n\n")
print(f"Generated {report_path}")

# Print out the required decision outputs
print("==========================================")
print("COMPATIBILITY DECISION SUMMARY:")
print("==========================================")
all_approved = "YES" if all(r["status"] == "PASS" for r in results.values()) else "NO"
print(f"BEST_ENTROPY_COMPATIBLE\n{'YES' if results['BEST_ENTROPY']['status'] == 'PASS' else 'NO'}")
print(f"BEST_VALIDATION_COMPATIBLE\n{'YES' if results['BEST_VALIDATION']['status'] == 'PASS' else 'NO'}")
print(f"FINAL_MODEL_COMPATIBLE\n{'YES' if results['FINAL_MODEL']['status'] == 'PASS' else 'NO'}")
print(f"ALL_CHECKPOINTS_APPROVED\n{all_approved}")
next_phase = "INFERENCE_EXECUTION" if all_approved == "YES" else "MANUAL_REVIEW_REQUIRED"
print(f"NEXT_AUTHORIZED_PHASE\n{next_phase}")
print("==========================================")
