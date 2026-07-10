import torch
import numpy as np
import os
from V3_Model import MultiTaskScalogramV3
import matplotlib.pyplot as plt

def run_forensic_audit():
    print("--- SCALOGRAM V3: FORENSIC HALLUCINATION AUDIT ---")
    device = torch.device('cpu')
    
    # 1. Load Model (Latest checkpoint or initial)
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    ckpt_path = 'checkpoints/v3_fusion_best.pth'
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded weights from {ckpt_path}")
    model.eval()
    
    # 2. Scenarios
    # Scenario A: Clear Day (Kp=1, Dst=0)
    # Scenario B: Solar Storm (Kp=9, Dst=-400)
    
    # Create Dummy Precursor Tensor (Simulating an anomaly)
    dummy_anomaly = torch.randn(1, 3, 128, 1440) * 0.5 + 1.0 
    
    cosmic_clear = torch.tensor([[1.0 / 9.0, 0.0 / 100.0]]) # Normalized
    cosmic_storm = torch.tensor([[9.0 / 9.0, -400.0 / 100.0]]) # Normalized
    
    with torch.no_grad():
        # Test Case A
        out_det_A, _, _ = model(dummy_anomaly, cosmic_clear)
        prob_A = torch.softmax(out_det_A, dim=1)[0][1].item()
        
        # Test Case B
        out_det_B, _, _ = model(dummy_anomaly, cosmic_storm)
        prob_B = torch.softmax(out_det_B, dim=1)[0][1].item()
        
    print(f"Confidence (Clear Sky): {prob_A*100:.2f}%")
    print(f"Confidence (Solar Storm): {prob_B*100:.2f}%")
    
    if prob_B < prob_A:
        print(">>> SUCCESS: Model successfully suppressed confidence under high cosmic noise.")
    else:
        print(">>> WARNING: Cosmic injection not yet influencing the decision head.")

if __name__ == "__main__":
    run_forensic_audit()
