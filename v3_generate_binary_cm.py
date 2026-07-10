import os
import torch
import numpy as np
import pandas as pd
import h5py
from V3_Model import MultiTaskScalogramV3
from sklearn.metrics import confusion_matrix

def generate_binary_cm():
    H5_PATH = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
    MODEL_PATH = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"
    OUTPUT_CSV = r"d:\multi\scalogramv3\v3_binary_cm_th030.csv"
    THRESHOLD = 0.10

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    y_true, y_pred = [], []

    with h5py.File(H5_PATH, 'r') as f:
        val_grp = f['val']
        N = len(val_grp['label_event'])
        print(f"Processing {N} validation samples (Th={THRESHOLD})...")

        for idx in range(N):
            img = torch.from_numpy(val_grp['tensors'][idx]).float().unsqueeze(0).to(device)
            cosmic = torch.from_numpy(val_grp['cosmic_features'][idx]).float().unsqueeze(0).to(device)
            label = val_grp['label_event'][idx]
            
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                    out_det, _, _ = model(img, cosmic)
                    prob = torch.softmax(out_det, dim=1)[0, 1].item()
                
                y_true.append(label)
                y_pred.append(1 if prob >= THRESHOLD else 0)

    # Compute Binary Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # Mapping: 0=Normal, 1=Anomali
    df_cm = pd.DataFrame(cm, index=["Actual_Normal", "Actual_Anomali"], 
                           columns=["Pred_Normal", "Pred_Anomali"])
    
    # Calculate Metrics
    tp = cm[1, 1]
    tn = cm[0, 0]
    fp = cm[0, 1]
    fn = cm[1, 0]
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    print(f"\n--- BINARY CM (THRESHOLD {THRESHOLD}) ---")
    print(df_cm)
    print(f"\nMetrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    
    # Save to CSV
    df_cm.to_csv(OUTPUT_CSV)
    print(f"\n✅ BINARY CM GENERATED: {OUTPUT_CSV}")

if __name__ == "__main__":
    generate_binary_cm()
