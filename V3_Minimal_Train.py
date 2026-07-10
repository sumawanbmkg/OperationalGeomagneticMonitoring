import torch
import torch.nn as nn
import torch.optim as optim
from V3_Model import MultiTaskScalogramV3
from V3_HDF5_DataLoader import create_v3_dataloaders
import os

def minimal_train():
    print("--- SCALOGRAM V3 MINIMAL TRAINER ---")
    device = torch.device('cpu')
    h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
    
    print("1. Loading Model...")
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    
    print("2. Loading Data...")
    loader, _ = create_v3_dataloaders(h5_path, batch_size=4, num_workers=0)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    print("3. Starting Loop (5 Batches)...")
    model.train()
    for i, (img, cosmic, y_det, y_mag, y_azm) in enumerate(loader):
        img, cosmic, y_det = img.to(device), cosmic.to(device), y_det.long().to(device)
        
        optimizer.zero_grad()
        out_det, _, _ = model(img, cosmic)
        loss = criterion(out_det, y_det)
        loss.backward()
        optimizer.step()
        
        print(f"   Batch {i+1} Success. Loss: {loss.item():.4f}")
        if i >= 4: break
    
    print("--- MINIMAL TRAIN FINISHED ---")

if __name__ == "__main__":
    minimal_train()
