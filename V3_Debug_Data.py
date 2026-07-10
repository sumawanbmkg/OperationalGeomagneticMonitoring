import torch
from V3_HDF5_DataLoader import create_v3_dataloaders
import time

def debug_dataloader():
    print("Starting DataLoader Debug...")
    h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5"
    
    try:
        train_loader, _ = create_v3_dataloaders(h5_path, batch_size=4, num_workers=0)
        print(f"Loader created. Total batches: {len(train_loader)}")
        
        start_time = time.time()
        for i, batch in enumerate(train_loader):
            img, cosmic, y_det, y_mag, y_azm = batch
            print(f"Batch {i+1} loaded. Img: {img.shape}, Cosmic: {cosmic.shape}")
            if i >= 4: # Test 5 batches
                break
        
        print(f"Debug Finished in {time.time() - start_time:.2f} seconds.")
        
    except Exception as e:
        print(f"DATALOADER ERROR: {e}")

if __name__ == "__main__":
    debug_dataloader()
