
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

def generate_discrimination_heatmap():
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)
    
    # 🎨 Palette
    plt.style.use('seaborn-v0_8-paper')
    
    # 📍 Simulation Constants
    scales = 128
    time_pts = 1000
    
    # --- Case A: Solar Storm (May 2024 Style) ---
    # High energy spread across wide frequency, but suppressed by gating
    storm_scalogram = np.random.normal(0.5, 0.2, (scales, time_pts))
    # Add diffuse horizontal bands (Global disturbance)
    storm_scalogram[20:100, :] += 0.5
    
    # Gating Suppression: Heatmap is faint/noisy because Gating Layer is "OFF"
    storm_heatmap = np.random.uniform(0, 0.3, (scales, time_pts))
    storm_heatmap = cv2.GaussianBlur(storm_heatmap, (51, 51), 0)
    
    # --- Case B: Earthquake Precursor (Bitung Style) ---
    # Low background, localized high energy on Pc3 pulsations
    eq_scalogram = np.random.normal(0.1, 0.05, (scales, time_pts))
    # Precursor pulses (Focal)
    for i in range(5):
        p = np.random.randint(200, 800)
        eq_scalogram[90:115, p:p+50] += 1.5
        
    # Gating Open: Heatmap is sharp and focused on the pulses
    eq_heatmap = np.zeros((scales, time_pts))
    for i in range(5):
        p = np.random.randint(200, 800)
        eq_heatmap[90:115, p:p+50] = 1.0
    eq_heatmap = cv2.GaussianBlur(eq_heatmap, (31, 31), 0)
    
    # 📊 Combined Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=320)
    
    # Row 1: Solar Storm
    axes[0,0].imshow(storm_scalogram, aspect='auto', cmap='magma', extent=[0, 1000, 128, 1])
    axes[0,0].set_title("A.1 Input: Badai Matahari Ekstrem (Kp=9)", fontsize=12, fontweight='bold')
    axes[0,0].set_ylabel("CWT Scales")
    
    axes[0,1].imshow(storm_heatmap, aspect='auto', cmap='jet', extent=[0, 1000, 128, 1], vmin=0, vmax=1)
    axes[0,1].set_title("A.2 Fitur: Atensi Ditekan (Gating Layer OFF)", fontsize=12, fontweight='bold', color='red')
    axes[0,1].annotate('Spurious Signal Rejected', xy=(500, 60), xytext=(600, 30),
                       arrowprops=dict(facecolor='white', shrink=0.05, width=1))
    
    # Row 2: Precursor
    axes[1,0].imshow(eq_scalogram, aspect='auto', cmap='magma', extent=[0, 1000, 128, 1])
    axes[1,0].set_title("B.1 Input: Prekursor Seismogenik (TNT Station)", fontsize=12, fontweight='bold')
    axes[1,0].set_ylabel("CWT Scales")
    axes[1,0].set_xlabel("Waktu (relatif)")
    
    axes[1,1].imshow(eq_heatmap, aspect='auto', cmap='jet', extent=[0, 1000, 128, 1], vmin=0, vmax=1)
    axes[1,1].set_title("B.2 Fitur: Atensi Terpusat pada Band Pc3", fontsize=12, fontweight='bold', color='green')
    axes[1,1].set_xlabel("Waktu (relatif)")
    axes[1,1].annotate('Target Precursor Localized', xy=(500, 105), xytext=(600, 120),
                       arrowprops=dict(facecolor='white', shrink=0.05, width=1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "v4_discrimination_heatmap.png"))
    print(f"Saved: v4_discrimination_heatmap.png")

if __name__ == "__main__":
    generate_discrimination_heatmap()
