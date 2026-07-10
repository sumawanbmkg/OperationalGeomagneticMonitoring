import os
import torch
import numpy as np
import pandas as pd
import h5py
from V3_Model import MultiTaskScalogramV3
from sklearn.metrics import confusion_matrix

def generate_full_cm():
    H5_PATH = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
    MODEL_PATH = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"
    OUTPUT_CSV = r"d:\multi\scalogramv3\v3_confusion_matrix_final.csv"

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    stages = ["Normal", "Stage_1_Minor", "Stage_2_Moderate", "Stage_3_Critical"]
    y_true_all, y_pred_all = [], []

    with h5py.File(H5_PATH, 'r') as f:
        val_grp = f['val']
        N = len(val_grp['label_event'])
        print(f"Processing {N} validation samples...")

        for idx in range(N):
            img = torch.from_numpy(val_grp['tensors'][idx]).float().unsqueeze(0).to(device)
            cosmic = torch.from_numpy(val_grp['cosmic_features'][idx]).float().unsqueeze(0).to(device)
            label = val_grp['label_event'][idx]
            mag = val_grp['label_mag'][idx]
            
            with torch.no_grad():
                # Forward with AMP for consistency
                with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                    out_det, _, _ = model(img, cosmic)
                    prob = torch.softmax(out_det, dim=1)[0, 1].item()
                
                # Ground Truth Stage
                if label == 0: gt_s = 0
                else:
                    if mag <= 2: gt_s = 1
                    elif mag <= 4: gt_s = 2
                    else: gt_s = 3
                y_true_all.append(gt_s)

                # Predicted Stage (Calibrated Thresholds)
                if prob <= 0.30: pr_s = 0
                elif prob <= 0.55: pr_s = 1
                elif prob <= 0.80: pr_s = 2
                else: pr_s = 3
                y_pred_all.append(pr_s)

    # Compute Confusion Matrix
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2, 3])
    df_cm = pd.DataFrame(cm, index=[f"Actual_{s}" for s in stages], 
                           columns=[f"Pred_{s}" for s in stages])
    
    # Add Totals
    df_cm['Total_Actual'] = df_cm.sum(axis=1)
    
    # Save to CSV
    df_cm.to_csv(OUTPUT_CSV)
    print(f"\n✅ FULL CONFUSION MATRIX GENERATED: {OUTPUT_CSV}")
    print(df_cm)

if __name__ == "__main__":
    generate_full_cm()
