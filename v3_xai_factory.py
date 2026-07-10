
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import h5py
from V3_Model import MultiTaskScalogramV3
from pathlib import Path

# ==========================================
# GRAD-CAM IMPLEMENTATION
# ==========================================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hook for gradients and activations
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, x_img, x_cosmic, class_idx=1):
        # Forward pass
        self.model.zero_grad()
        out_det, _, _ = self.model(x_img, x_cosmic)
        
        # Target the 'Seismic' class (idx 1)
        score = out_det[:, class_idx]
        score.backward()
        
        # GAP of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Weighted sum of activations
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        
        return cam

# ==========================================
# MAIN EXECUTION
# ==========================================
def generate_xai_plots():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Init Model
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    ckpt_path = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Model loaded.")
    else:
        print("WARNING: Checkpoint not found, using random weights for structure verification.")

    model.eval()
    
    # Target the last feature block of EfficientNet-B1 (features[-1])
    target_layer = model.features[-1]
    gcam = GradCAM(model, target_layer)
    
    # Load a sample (Bitung M7.3 precursor window)
    h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic_final.h5"
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)

    with h5py.File(h5_path, 'r') as f:
        # We'll pick a known seismic sample from the validation set
        if 'val' in f:
            grp = f['val']
            labels = grp['label_event'][:]
            seismic_indices = np.where(labels == 1)[0]
            
            if len(seismic_indices) > 0:
                idx = seismic_indices[0] # Pick the first one
                img_data = grp['tensors'][idx]
                cosmic_data = grp['cosmic_features'][idx]
                
                x_img = torch.from_numpy(img_data).float().unsqueeze(0).to(device)
                x_cosmic = torch.from_numpy(cosmic_data).float().unsqueeze(0).to(device)
                x_img.requires_grad = True
                
                # Generate CAM
                cam = gcam.generate(x_img, x_cosmic)
                
                # Plot
                fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
                
                # Orig Scalogram (H channel)
                axes[0].imshow(img_data[0], aspect='auto', cmap='viridis')
                axes[0].set_title("Input Raw Scalogram (H Component)", fontsize=14, fontweight='bold')
                axes[0].set_ylabel("Frequency Index")
                
                # Heatmap overlay
                # Resize CAM to match image resolution
                import cv2
                cam_resized = cv2.resize(cam, (img_data.shape[2], img_data.shape[1]))
                
                axes[1].imshow(img_data[0], aspect='auto', cmap='gray', alpha=0.6)
                heatmap = axes[1].imshow(cam_resized, aspect='auto', cmap='jet', alpha=0.5)
                axes[1].set_title("Grad-CAM Saliency Map (Seismic Class)", fontsize=14, fontweight='bold')
                axes[1].set_ylabel("Frequency Index")
                axes[1].set_xlabel("Time (Minutes)")
                
                plt.colorbar(heatmap, ax=axes[1], fraction=0.046, pad=0.04)
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "v3_bitung_gradcam.png"), dpi=300)
                print(f"Saved: {os.path.join(save_dir, 'v3_bitung_gradcam.png')}")
            else:
                print("No seismic samples found in validation set.")

if __name__ == "__main__":
    generate_xai_plots()
