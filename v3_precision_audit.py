import torch
import numpy as np
import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from V3_Model import MultiTaskScalogramV3

def run_precision_audit_v3(checkpoint_path, data_dir, cosmic_csv, output_report):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting V3 Precision (Normal-Set) Audit on: {device}")
    
    cosmic_df = pd.read_csv(cosmic_csv)
    cosmic_df['Date_Time_UTC'] = pd.to_datetime(cosmic_df['Date_Time_UTC'])
    cosmic_df['Date_Only'] = cosmic_df['Date_Time_UTC'].dt.strftime('%Y%m%d')
    daily_cosmic = cosmic_df.groupby('Date_Only').agg({'Kp_Index': 'max', 'Dst_Index': 'min'}).to_dict('index')
    
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')])
    results = []
    
    print(f"Evaluating {len(files)} 'Normal' files to identify False Positives...")
    with torch.no_grad():
        for filename in tqdm(files):
            filepath = os.path.join(data_dir, filename)
            date_str = filename.split('_')[-1].split('.')[0]
            cos_vals = daily_cosmic.get(date_str, {'Kp_Index': 0.0, 'Dst_Index': 0.0})
            
            kp_feat = cos_vals['Kp_Index'] / 9.0
            dst_feat = cos_vals['Dst_Index'] / 100.0
            cosmic_tensor = torch.tensor([[kp_feat, dst_feat]]).float().to(device)
            tensor = torch.from_numpy(np.load(filepath)).float().unsqueeze(0).to(device)
            
            out_det, _, _ = model(tensor, cosmic_tensor)
            prob_event = torch.softmax(out_det, dim=1)[0][1].item()
            
            # Record ANY detection above 0.85 as a False Positive
            if prob_event > 0.85:
                results.append({
                    'filename': filename,
                    'prob_seismic': prob_event,
                    'kp': cos_vals['Kp_Index'],
                    'dst': cos_vals['Dst_Index']
                })
            
    report_df = pd.DataFrame(results)
    report_df.to_csv(output_report, index=False)
    print(f"Precision Audit Complete. Total False Positives Found: {len(report_df)}")
    if len(report_df) > 0:
        print(f"Top FP suspect: {report_df.iloc[0]['filename']} (Kp={report_df.iloc[0]['kp']})")

if __name__ == "__main__":
    WORKSPACE = r"d:\multi\scalogramv3"
    CHECKPOINT = os.path.join(WORKSPACE, "checkpoints", "v3_fusion_best.pth")
    NORMAL_DATA = r"d:\multi\scalogramv2\processed_tensors_v2\val\normal"
    COSMIC_CSV = os.path.join(WORKSPACE, "cosmic_features_v3.csv")
    
    run_precision_audit_v3(CHECKPOINT, NORMAL_DATA, COSMIC_CSV, "v3_precision_audit.csv")
