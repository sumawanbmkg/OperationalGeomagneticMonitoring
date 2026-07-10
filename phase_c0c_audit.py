import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib

sys.path.insert(0, os.path.join(os.getcwd(), 'Bayesian'))
sys.path.insert(0, os.path.join(os.getcwd(), 'ScalogramV3_V8_Repository', 'model'))

from Bayesian.V9_5_Bayesian_Model import MultiTaskScalogramV9_5_Bayesian
from ScalogramV3_V8_Repository.model.V3_Model_v8 import MultiTaskScalogramV3_v8

def sha256_tensor(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()

def pearson_r(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    num = np.sum((x - x_mean) * (y - y_mean))
    den = np.sqrt(np.sum((x - x_mean)**2)) * np.sqrt(np.sum((y - y_mean)**2))
    return float(num / (den + 1e-8))

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("======================================================================")
    print("  PHASE C0C — DETECTION PATH EQUIVALENCE AUDIT")
    print("======================================================================")
    
    # 1. State-Dict Lineage Audit
    print("\n[Test 1] State-Dict Lineage & Weight Equivalence...")
    
    model_v8 = MultiTaskScalogramV3_v8(pretrained=False).to(device)
    ckpt_v8 = torch.load("checkpoints/v3_v8_conv_fpr_best_weights.pth", map_location=device)
    sd_v8 = ckpt_v8.get('state_dict', ckpt_v8.get('model_state_dict', ckpt_v8))
    model_v8.load_state_dict(sd_v8, strict=False)
    
    model_v95 = MultiTaskScalogramV9_5_Bayesian(num_stations=23).to(device)
    ckpt_v95 = torch.load("Bayesian/v9_5_best.pth", map_location=device)
    sd_v95 = ckpt_v95.get('model_state_dict', ckpt_v95)
    model_v95.load_state_dict(sd_v95, strict=True)
    
    modules_to_check = ['features.', 'gru.', 'gnn.', 'cosmic_mlp.', 'head_detection.']
    lineage_results = []
    
    # Clean keys for v8 and v95
    # v8 state dict usually doesn't have '_v8.' prefix in raw checkpoint
    # v95 state dict has '_v8.' prefix for these modules
    
    for k in model_v8.state_dict().keys():
        if not any(k.startswith(m) for m in modules_to_check):
            continue
            
        t_v8 = model_v8.state_dict()[k]
        k_v95 = f"_v8.{k}"
        
        exists_v95 = k_v95 in model_v95.state_dict()
        if exists_v95:
            t_v95 = model_v95.state_dict()[k_v95]
            same_shape = (t_v8.shape == t_v95.shape)
            hash_v8 = sha256_tensor(t_v8)
            hash_v95 = sha256_tensor(t_v95)
            same_hash = (hash_v8 == hash_v95)
            max_diff = torch.max(torch.abs(t_v8 - t_v95)).item() if same_shape else float('inf')
        else:
            same_shape = False
            hash_v8 = sha256_tensor(t_v8)
            hash_v95 = "N/A"
            same_hash = False
            max_diff = float('inf')
            
        lineage_results.append({
            "parameter": k,
            "exists_in_v8": True,
            "exists_in_v95": exists_v95,
            "same_tensor_shape": same_shape,
            "same_sha256": same_hash,
            "max_abs_diff": max_diff
        })
        
    df_lineage = pd.DataFrame(lineage_results)
    df_lineage.to_csv("detection_lineage_audit.csv", index=False)
    
    weight_equivalence = all(r['same_sha256'] for r in lineage_results)
    print(f"  Weight Equivalence: {'YES' if weight_equivalence else 'NO'}")
    
    # 2. Frozen Layer Audit
    print("\n[Test 3] Frozen Layer Audit...") # Test 3 first to check grad logic
    frozen_results = []
    for k, p in model_v95.named_parameters():
        if k.startswith('_v8.'):
            frozen_results.append({
                "parameter": k,
                "requires_grad": p.requires_grad
            })
    
    df_frozen = pd.DataFrame(frozen_results)
    df_frozen.to_json("frozen_layer_audit.json", orient='records')
    
    all_frozen = not any(r['requires_grad'] for r in frozen_results)
    print(f"  All V8 Submodules Frozen in V9.5: {'YES' if all_frozen else 'NO'}")
    
    # 3. Intermediate Activation Audit (Forward Equivalence)
    print("\n[Test 2] Forward Activation Equivalence...")
    
    model_v8.eval()
    model_v95.eval()
    
    activations_v8 = {}
    activations_v95 = {}
    
    def get_hook(name, storage):
        def hook(model, input, output):
            # For GRU, output is tuple (out, h_n)
            if isinstance(output, tuple):
                storage[name] = output[0].detach()
            else:
                storage[name] = output.detach()
        return hook
        
    # Register hooks on V8
    model_v8.features.register_forward_hook(get_hook('features', activations_v8))
    model_v8.gru.register_forward_hook(get_hook('gru', activations_v8))
    model_v8.gnn.register_forward_hook(get_hook('gnn', activations_v8))
    model_v8.head_detection.register_forward_hook(get_hook('head_detection', activations_v8))
    
    # Register hooks on V9.5
    model_v95._v8.features.register_forward_hook(get_hook('features', activations_v95))
    model_v95._v8.gru.register_forward_hook(get_hook('gru', activations_v95))
    model_v95._v8.gnn.register_forward_hook(get_hook('gnn', activations_v95))
    model_v95._v8.head_detection.register_forward_hook(get_hook('head_detection', activations_v95))
    
    # Dummy inputs
    torch.manual_seed(42)
    B = 100
    x_img = torch.randn(B, 3, 128, 1440).to(device)
    x_cosmic = torch.randn(B, 2).to(device)
    prior_vec = torch.randn(B, 360).to(device)
    stn_id = torch.randint(0, 23, (B,)).to(device)
    
    with torch.no_grad():
        out_det_v8, _, _, _, _, _, v_fusion_v8 = model_v8(x_img, x_cosmic)
        out_det_v95, _, _, _ = model_v95(x_img, x_cosmic, prior_vec, stn_id)
        
        # Manually grab v_fusion for v95 since it's not hooked directly
        # v_fusion = consensus_feat * cosmic_attention
        # consensus_feat is activations_v95['gnn']
        cons_feat_v95 = activations_v95['gnn']
        cosmic_att_v95 = model_v95._v8.cosmic_mlp(x_cosmic)
        v_fusion_v95 = cons_feat_v95 * cosmic_att_v95
    
    activations_v8['v_fusion'] = v_fusion_v8
    activations_v95['v_fusion'] = v_fusion_v95
    activations_v8['out_detection'] = out_det_v8
    activations_v95['out_detection'] = out_det_v95
    
    act_keys = ['features', 'gru', 'gnn', 'v_fusion', 'head_detection', 'out_detection']
    act_results = []
    
    for k in act_keys:
        t8 = activations_v8[k].cpu().numpy()
        t95 = activations_v95[k].cpu().numpy()
        
        mad = np.max(np.abs(t8 - t95))
        mean_ad = np.mean(np.abs(t8 - t95))
        pearson = pearson_r(t8.flatten(), t95.flatten())
        
        act_results.append({
            "stage": k,
            "mean_abs_difference": float(mean_ad),
            "max_abs_difference": float(mad),
            "pearson_r": float(pearson)
        })
        
    df_act = pd.DataFrame(act_results)
    df_act.to_csv("activation_equivalence_report.csv", index=False)
    
    out_diff = act_results[-1]['max_abs_difference']
    out_pearson = act_results[-1]['pearson_r']
    
    output_equivalence = (out_diff < 1e-7 and out_pearson > 0.999999)
    activation_equivalence = all((r['max_abs_difference'] < 1e-7 and r['pearson_r'] > 0.999999) for r in act_results)
    
    print(f"  Activation Equivalence: {'YES' if activation_equivalence else 'NO'}")
    print(f"  Output Equivalence: {'YES' if output_equivalence else 'NO'}")
    
    # Decision Matrix
    if weight_equivalence and activation_equivalence and output_equivalence:
        case = "Case A"
        path_identical = "YES"
        sci_value = "LOW"
        func_equiv = "YES"
        recommendation = "SKIP_C1_TO_C6 (PROCEED_TO_S1)"
    elif not weight_equivalence and not activation_equivalence and not output_equivalence:
        case = "Case B"
        path_identical = "NO"
        sci_value = "HIGH"
        func_equiv = "NO"
        recommendation = "PROCEED_TO_C1_TO_C6"
    elif not weight_equivalence and not activation_equivalence and output_equivalence:
        case = "Case C"
        path_identical = "NO" # Architecturally different
        sci_value = "HIGH"
        func_equiv = "YES"
        recommendation = "PROCEED_TO_C1_TO_C6 (Investigate Functional Equivalence)"
    else:
        # Fallback
        path_identical = "YES" if output_equivalence else "NO"
        sci_value = "LOW" if output_equivalence else "HIGH"
        func_equiv = "YES" if output_equivalence else "NO"
        recommendation = "SKIP_C1_TO_C6" if output_equivalence else "PROCEED_TO_C1_TO_C6"
        case = "Mixed/Unknown"
        
    verdict = f"""# Detection Path Equivalence Verdict

WEIGHT_EQUIVALENCE = {'YES' if weight_equivalence else 'NO'}
ACTIVATION_EQUIVALENCE = {'YES' if activation_equivalence else 'NO'}
OUTPUT_EQUIVALENCE = {'YES' if output_equivalence else 'NO'}

DETECTION_PATH_IDENTICAL = {path_identical}
FUNCTIONALLY_EQUIVALENT = {func_equiv}

SCIENTIFIC_VALUE_OF_V95_COMPARISON = {sci_value}

FINAL_RECOMMENDATION = {recommendation}

Case Logic Matched: {case}
"""
    with open("detection_equivalence_verdict.md", "w") as f:
        f.write(verdict)

    print("\n======================================================================")
    print(f"  DETECTION_PATH_IDENTICAL = {path_identical}")
    print(f"  RECOMMENDATION           = {recommendation}")
    print("======================================================================")

if __name__ == "__main__":
    main()
