import torch
from V3_Model import MultiTaskScalogramV3
from V3_HDF5_DataLoader import create_v3_dataloaders
import torch.nn as nn

# Fake specialized losses
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.ce = nn.CrossEntropyLoss()
    def forward(self, inputs, targets):
        return self.ce(inputs, targets) # Simplified for debug

class VonMisesLoss(nn.Module):
    def __init__(self, kappa=1.0):
        super(VonMisesLoss, self).__init__()
    def forward(self, pred, target_rad):
        return torch.mean((pred[:, 0] - torch.sin(target_rad))**2) # Simplified

def debug_full_compute():
    print("Starting Model Compute Debug...")
    h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
    device = torch.device('cpu') # Force CPU for debug consistency
    
    try:
        # Load Model
        model = MultiTaskScalogramV3(pretrained=False).to(device)
        print("Model Loaded.")
        
        # Load 1 Batch
        loader, _ = create_v3_dataloaders(h5_path, batch_size=2, num_workers=0)
        img, cosmic, y_det, y_mag, y_azm = next(iter(loader))
        print(f"Data Batch Loaded. Img: {img.shape}")
        
        # Forward
        print("Starting Forward Pass...")
        out_det, out_mag, out_azm = model(img, cosmic)
        print(f"Forward Success. Det Out: {out_det.shape}")
        
        # Loss
        print("Starting Loss Computation...")
        crit_d = FocalLoss()
        crit_m = nn.CrossEntropyLoss()
        crit_a = VonMisesLoss()
        
        l_d = crit_d(out_det, y_det.long())
        l_m = crit_m(out_mag, y_mag.long())
        l_a = crit_a(out_azm, y_azm)
        total_loss = l_d + l_m + l_a
        print(f"Loss Computed: {total_loss.item():.4f}")
        
        # Backward
        print("Starting Backward Pass...")
        total_loss.backward()
        print("Backward Success!")
        
    except Exception as e:
        print(f"COMPUTE ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_full_compute()
