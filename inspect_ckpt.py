import torch
import os

ckpt_path = r"d:\multi\scalogramv3\checkpoints\v3_fusion_checkpoint.pth"
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    print(f"Best Val Loss: {ckpt.get('best_loss')}")
    print(f"Current Epoch: {ckpt.get('epoch') + 1}")
else:
    print("Checkpoint not found.")
