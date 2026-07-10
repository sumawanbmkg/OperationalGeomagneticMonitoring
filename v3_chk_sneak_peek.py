
import h5py
import torch
import numpy as np
import os
from V3_Model import MultiTaskScalogramV3

def sneak_peek_hdf5():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    
    ckpt_path = 'checkpoints/v3_fusion_latest.pth'
    if not os.path.exists(ckpt_path):
        print("Checkpoint not found.")
        return
        
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded Checkpoint from Epoch {ckpt['epoch']+1}")
    
    h5_path = r'd:\multi\scalogramv3\scalogram_v3_cosmic.h5'
    with h5py.File(h5_path, 'r') as f:
        # Get a few samples from validation set
        val_grp = f['val']
        # Try to find samples with diversity
        indices = [10, 50, 100, 200, 300, 400] 
        
        print(f"{'Index':<10} | {'True Azm':<10} | {'Pred Azm':<10} | {'Prob':<10}")
        print("-" * 50)
        
        for idx in indices:
            if idx >= len(val_grp['tensors']): continue
            
            img = val_grp['tensors'][idx]
            cosmic = val_grp['cosmic_features'][idx]
            true_azm = val_grp['label_azm'][idx]
            
            img_t = torch.from_numpy(img).float().unsqueeze(0).to(device)
            cos_t = torch.from_numpy(cosmic).float().unsqueeze(0).to(device)
            
            with torch.no_grad():
                out_det, out_mag, out_azm = model(img_t, cos_t)
                
                # Decode Azimuth
                pred_sin, pred_cos = out_azm[0, 0].item(), out_azm[0, 1].item()
                pred_rad = np.arctan2(pred_sin, pred_cos)
                # Convert back to [0, 360]
                pred_deg = (np.degrees(pred_rad) + 360) % 360
                
                prob = torch.softmax(out_det, dim=1)[0, 1].item()
                
                print(f"{idx:<10} | {true_azm:<10.2f} | {pred_deg:<10.2f} | {prob:<10.4f}")

if __name__ == "__main__":
    sneak_peek_hdf5()
