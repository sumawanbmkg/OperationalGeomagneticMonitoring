import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from V3_Model import MultiTaskScalogramV3
from V3_HDF5_DataLoader import create_v3_dataloaders
import os

class TemperatureScaler(nn.Module):
    """
    Implements Temperature Scaling for probability calibration.
    T is a single scalar parameter learned on a validation set.
    """
    def __init__(self):
        super().__init__()
        self.T = nn.Parameter(torch.tensor(1.0))

    def forward(self, logits):
        # Divide logits by T before softmax
        return logits / self.T

def optimize_temperature(model, val_loader, device, epochs=50, lr=0.01):
    """
    Optimizes Temperature T by minimizing NLL on validation set.
    """
    scaler = TemperatureScaler().to(device)
    optimizer = optim.Adam([scaler.T], lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.eval()
    all_logits = []
    all_labels = []

    # 1. Collect logits from validation set
    print("Collecting validation logits...")
    with torch.no_grad():
        for img, cosmic, y_det, _, _ in val_loader:
            img, cosmic = img.to(device), cosmic.to(device)
            out_det, _, _, _, _ = model(img, cosmic)
            all_logits.append(out_det)
            all_labels.append(y_det)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # 2. Optimize T
    print("Optimizing Temperature T...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        calibrated_logits = scaler(all_logits)
        loss = criterion(calibrated_logits, all_labels)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f} | T: {scaler.T.item():.4f}")

    return scaler.T.item()

if __name__ == "__main__":
    h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic_final.h5"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = MultiTaskScalogramV3(pretrained=False).to(device)
    ckpt_path = 'checkpoints/v3_best_fusion_model.pth'
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path))
        print(f"Loaded checkpoint: {ckpt_path}")

    _, val_loader = create_v3_dataloaders(h5_path, batch_size=32, num_workers=0)

    best_t = optimize_temperature(model, val_loader, device)
    print(f"\nOptimal Temperature T: {best_t:.4f}")

    # Save calibration parameter
    os.makedirs('calibration', exist_ok=True)
    torch.save({'T': best_t}, 'calibration/temp_scaling.pt')
    print("Calibration parameter saved to calibration/temp_scaling.pt")
