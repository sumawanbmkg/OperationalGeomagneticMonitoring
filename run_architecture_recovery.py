import os
import pathlib
import hashlib
import json
import csv
import sys
import importlib.util
import re

# Setup paths
REPO_ROOT = pathlib.Path(r"D:/multi/scalogramv3")
sys.path.append(str(REPO_ROOT))

CHECKPOINTS = {
    "best_entropy": REPO_ROOT / "models" / "best_entropy.pth",
    "v3_v8_best": REPO_ROOT / "checkpoints" / "v3_v8_best.pth",
    "final": REPO_ROOT / "models" / "final.pth"
}

# Find all potential model definition files
potential_files = []
ignored_dirs = [".git", ".claude", ".pytest_cache", ".vscode", "venv", "venv_cuda", "venv_cuda_310", "venv_cuda_311", "__pycache__"]

for root, dirs, files in os.walk(REPO_ROOT):
    dirs[:] = [d for d in dirs if d not in ignored_dirs]
    for file in files:
        if file.endswith(".py") and ("model" in file.lower() or "v8" in file.lower()):
            potential_files.append(pathlib.Path(root) / file)

print(f"Found {len(potential_files)} potential model/architecture files:")
for f in potential_files:
    print(f"  - {f.relative_to(REPO_ROOT)}")

import torch
import torch.nn as nn

results = []

def import_class_from_path(module_path, class_name):
    try:
        spec = importlib.util.spec_from_file_location("temp_module", str(module_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if hasattr(module, class_name):
            return getattr(module, class_name)
    except Exception as e:
        print(f"Error importing {class_name} from {module_path}: {e}")
    return None

for path in potential_files:
    # Look for classes like MultiTaskScalogramV3 or MultiTaskScalogramV3_v8 or MultiTaskScalogramV8
    code = path.read_text(encoding="utf-8", errors="ignore")
    class_names = re.findall(r"class\s+(MultiTaskScalogram\w*)", code)
    if not class_names:
        continue
        
    for class_name in class_names:
        print(f"\nTesting class: {class_name} in {path.relative_to(REPO_ROOT)}")
        
        # Load the class
        cls = import_class_from_path(path, class_name)
        if cls is None:
            continue
            
        try:
            model = cls(pretrained=False)
            model.eval()
        except Exception as e:
            print(f"Failed to instantiate {class_name}: {e}")
            continue
            
        # Analyze parameters
        gru_input_size = 0
        gru_hidden_size = 0
        det_out = 0
        mag_out = 0
        contains_gru_proj = hasattr(model, "gru_proj")
        
        if hasattr(model, "gru"):
            gru_input_size = model.gru.input_size
            gru_hidden_size = model.gru.hidden_size
            
        if hasattr(model, "head_detection"):
            # Check last layer
            last_layer = list(model.head_detection.children())[-1]
            if isinstance(last_layer, nn.Linear):
                det_out = last_layer.out_features
                
        if hasattr(model, "head_magnitude"):
            last_layer = list(model.head_magnitude.children())[-1]
            if isinstance(last_layer, nn.Linear):
                mag_out = last_layer.out_features
                
        param_count = sum(p.numel() for p in model.parameters())
        
        # Test compatibility with each checkpoint
        for cp_name, cp_path in CHECKPOINTS.items():
            if not cp_path.exists():
                continue
                
            try:
                ckpt = torch.load(cp_path, map_location="cpu")
                state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                
                model_state = model.state_dict()
                model_keys = set(model_state.keys())
                ckpt_keys = set(state_dict.keys())
                
                missing = list(model_keys - ckpt_keys)
                unexpected = list(ckpt_keys - model_keys)
                shape_mismatch = 0
                
                for k, v in state_dict.items():
                    if k in model_state:
                        if v.shape != model_state[k].shape:
                            shape_mismatch += 1
                            
                score = 100 - (len(missing) + len(unexpected) + shape_mismatch)
                
                results.append({
                    "model_file": str(path.relative_to(REPO_ROOT)),
                    "class_name": class_name,
                    "checkpoint_name": cp_name,
                    "gru_input_size": gru_input_size,
                    "gru_hidden_size": gru_hidden_size,
                    "detection_head_output": det_out,
                    "magnitude_head_output": mag_out,
                    "contains_gru_proj": contains_gru_proj,
                    "parameter_count": param_count,
                    "missing_keys": len(missing),
                    "unexpected_keys": len(unexpected),
                    "shape_mismatch": shape_mismatch,
                    "match_score": score
                })
                
                print(f"  - Checkpoint {cp_name}: Match Score = {score} (Missing={len(missing)}, Unexpected={len(unexpected)}, ShapeMismatch={shape_mismatch})")
            except Exception as e:
                print(f"  - Error matching {cp_name}: {e}")

import re

# Write report
report_path = REPO_ROOT / "checkpoint_architecture_recovery.md"

# Determine best matches
best_matches = {}
for cp_name in CHECKPOINTS.keys():
    cp_results = [r for r in results if r["checkpoint_name"] == cp_name]
    if cp_results:
        best = max(cp_results, key=lambda x: x["match_score"])
        best_matches[cp_name] = best

with open(report_path, "w", encoding="utf-8") as f:
    f.write("# Checkpoint Architecture Recovery Report\n\n")
    f.write("This report documents the forensic search for the exact model architecture matching the approved checkpoints.\n\n")
    
    f.write("## Best Match Results\n\n")
    for cp_name, best in best_matches.items():
        f.write(f"### Checkpoint: `{cp_name}.pth`\n")
        f.write(f"- **BEST_MATCH_MODEL**: `{best['model_file']}` (Class: `{best['class_name']}`)\n")
        f.write(f"- **MATCH_SCORE**: `{best['match_score']}/100`\n")
        f.write(f"- **MISSING_KEYS**: `{best['missing_keys']}`\n")
        f.write(f"- **UNEXPECTED_KEYS**: `{best['unexpected_keys']}`\n")
        f.write(f"- **SHAPE_MISMATCH**: `{best['shape_mismatch']}`\n")
        
        # Confidence rules
        confidence = "LOW"
        if best['missing_keys'] == 0 and best['unexpected_keys'] == 0 and best['shape_mismatch'] == 0:
            confidence = "HIGH"
        elif best['match_score'] > 90:
            confidence = "MEDIUM"
            
        f.write(f"- **ARCHITECTURE_CONFIDENCE**: `{confidence}`\n")
        
        recom = "D:/multi/scalogramv3/" + best['model_file']
        f.write(f"- **RECOMMENDED_INFERENCE_MODEL**: `{recom}`\n\n")
        
    f.write("## Complete Search Results Matrix\n\n")
    f.write("| Model File | Class Name | Checkpoint | GRU In | GRU Hidden | Det Out | Mag Out | GRU Proj | Params | Missing Keys | Unexpected Keys | Shape Mismatch | Match Score |\n")
    f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    for r in results:
        f.write(f"| {r['model_file']} | {r['class_name']} | {r['checkpoint_name']} | {r['gru_input_size']} | {r['gru_hidden_size']} | {r['detection_head_output']} | {r['magnitude_head_output']} | {r['contains_gru_proj']} | {r['parameter_count']} | {r['missing_keys']} | {r['unexpected_keys']} | {r['shape_mismatch']} | **{r['match_score']}** |\n")

print(f"Generated {report_path}")

# Output results exactly as requested
print("==========================================")
print("ARCHITECTURAL RECOVERY DECISION SUMMARY:")
print("==========================================")
for cp_name in ["best_entropy", "v3_v8_best", "final"]:
    best = best_matches.get(cp_name, None)
    if best:
        confidence = "HIGH" if (best['missing_keys'] == 0 and best['unexpected_keys'] == 0 and best['shape_mismatch'] == 0) else "LOW"
        print(f"CHECKPOINT: {cp_name}.pth")
        print(f"BEST_MATCH_MODEL\n{best['model_file']}")
        print(f"MATCH_SCORE\n{best['match_score']}")
        print(f"MISSING_KEYS\n{best['missing_keys']}")
        print(f"UNEXPECTED_KEYS\n{best['unexpected_keys']}")
        print(f"SHAPE_MISMATCH\n{best['shape_mismatch']}")
        print(f"ARCHITECTURE_CONFIDENCE\n{confidence}")
        print(f"RECOMMENDED_INFERENCE_MODEL\nD:/multi/scalogramv3/{best['model_file']}")
        print("---")
