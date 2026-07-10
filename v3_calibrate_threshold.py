import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import sys
from pathlib import Path

# Setup paths
PROJECT_DIR = Path(__file__).parent
sys.path.append(str(PROJECT_DIR))

from V3_Model import MultiTaskScalogramV3
from V3_HDF5_DataLoader import create_v3_dataloaders

# CONFIG
V3_WEIGHTS = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"
DATA_H5    = r"d:\multi\scalogramv3\scalogram_v3_augmented.h5"
THRESHOLDS = [0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]

def calibrate_v3():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Calibrating V3 on {device}")
    
    # 1. Load Model
    model = MultiTaskScalogramV3(pretrained=False).to(device).float()
    if os.path.exists(V3_WEIGHTS):
        ckpt = torch.load(V3_WEIGHTS, map_location=device)
        state_dict = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
        model.load_state_dict({k.replace('module.', ''): v for k, v in state_dict.items()})
        print(f"Loaded weights from {V3_WEIGHTS}")
    else:
        print(f"Error: Weights not found at {V3_WEIGHTS}")
        return
    model.eval()

    # 2. Load Validation Data
    _, val_loader = create_v3_dataloaders(DATA_H5, batch_size=32, use_sampler=False)
    
    all_probs = []
    all_labels = []
    
    print("Inference on Validation Set...")
    with torch.no_grad():
        for img, cosmic, y_det, _, _ in tqdm(val_loader):
            img = img.to(device)
            cosmic = cosmic.to(device)
            
            out_det, _, _ = model(img, cosmic)
            probs = torch.softmax(out_det, dim=1)[:, 1].cpu().numpy()
            
            all_probs.extend(probs)
            all_labels.extend(y_det.cpu().numpy())
            
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # 3. Threshold Sweep
    print("\n" + "="*70)
    print(f"{'Threshold':<10} | {'Recall':<10} | {'Precision':<10} | {'TP':<6} | {'FP':<6}")
    print("-" * 70)
    
    for t in THRESHOLDS:
        preds = (all_probs >= t).astype(int)
        
        tp = np.sum((preds == 1) & (all_labels == 1))
        fp = np.sum((preds == 1) & (all_labels == 0))
        fn = np.sum((preds == 0) & (all_labels == 1))
        tn = np.sum((preds == 0) & (all_labels == 0))
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        print(f"{t:<10.2f} | {recall*100:<9.1f}% | {precision*100:<9.1f}% | {tp:<6} | {fp:<6}")
    
    print("="*70)
    print("Target Recommendation: Choose a threshold where Recall > 90% and PF is manageable.")

if __name__ == "__main__":
    calibrate_v3()
