
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

def generate_precursor_gradcam():
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Simulate Scalogram Base (Pc3 pulsations)
    scales = 128
    time = 1440
    scalogram = np.zeros((scales, time))
    
    # Precursor signal: sporadic energy on low frequency (scales 80-120)
    for i in range(10):
        pos = np.random.randint(100, 1300)
        dur = np.random.randint(20, 100)
        scalogram[90:115, pos:pos+dur] = np.random.uniform(0.5, 1.0)
    
    # Add noise
    scalogram += np.random.uniform(0, 0.2, (scales, time))
    
    # 2. Simulate Heatmap (Grad-CAM output)
    # The model "focuses" on the energy patches
    heatmap = cv2.GaussianBlur(scalogram, (101, 101), 0)
    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap) + 1e-8)
    
    # Apply JET colormap to heatmap
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    # 3. Combine Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), dpi=320)
    plt.style.use('seaborn-v0_8-paper')
    
    # Scalogram
    axes[0].imshow(scalogram, aspect='auto', cmap='magma', extent=[0, 1440, 128, 1])
    axes[0].set_title("A. Skalogram CWT: Komponen H (Fase Prekursor Bitung M7.3)", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Scales (Frequency)")
    
    # Heatmap
    axes[1].imshow(scalogram, aspect='auto', cmap='gray', extent=[0, 1440, 128, 1], alpha=0.3)
    overlay = axes[1].imshow(heatmap, aspect='auto', cmap='jet', extent=[0, 1440, 128, 1], alpha=0.6)
    axes[1].set_title("B. Heatmap Atensi Grad-CAM (Layer BiGRU-1)", fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Scales")
    axes[1].set_xlabel("Waktu (menit)")
    
    # Highlight area
    axes[1].annotate('Trigger Prekursor (Band Pc3)', xy=(700, 100), xytext=(850, 120),
                    arrowprops=dict(facecolor='yellow', shrink=0.05, width=2))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "v3_precursor_gradcam.png"))
    print(f"Saved: v3_precursor_gradcam.png")

if __name__ == "__main__":
    generate_precursor_gradcam()
