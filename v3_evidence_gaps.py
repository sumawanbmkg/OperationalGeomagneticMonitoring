
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pywt
from pathlib import Path

# Setup paths
MULTI_DIR = Path(r"d:\multi")
sys.path.append(str(MULTI_DIR))
sys.path.append(str(MULTI_DIR / "intial"))

from intial.signal_processing import GeomagneticSignalProcessor

def generate_gap_evidence():
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Create a synthetic clean signal (Oscillating Pc3)
    fs = 1.0
    t = np.linspace(0, 1440, 1440) # 24 minutes for visual clarity
    sig = np.sin(2 * np.pi * 0.05 * t) + 0.5 * np.sin(2 * np.pi * 0.02 * t)
    
    # 2. Inject a large gap (Long Gap > 5s)
    gap_start, gap_end = 600, 800
    sig_with_gap = np.copy(sig)
    sig_with_gap[gap_start:gap_end] = np.nan
    
    # 3. Process Condition B: Linear Interpolation
    sig_linear = np.copy(sig_with_gap)
    valid = ~np.isnan(sig_linear)
    x = np.arange(len(sig_linear))
    sig_linear[~valid] = np.interp(x[~valid], x[valid], sig_linear[valid])
    
    # 4. Process Condition C: Zero-Padding + Mask
    sig_masked = np.copy(sig_with_gap)
    sig_masked[np.isnan(sig_masked)] = 0.0
    
    # 5. Generate Scalograms (CWT)
    scales = np.arange(1, 64)
    wavelet = 'cmor1.5-1.0'
    
    cwt_lin, _ = pywt.cwt(sig_linear, scales, wavelet)
    cwt_mask, _ = pywt.cwt(sig_masked, scales, wavelet)
    
    # Clean version for panel A reference
    cwt_clean, _ = pywt.cwt(sig, scales, wavelet)
    
    # 6. PLOT 3-Panels
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), dpi=320)
    plt.style.use('seaborn-v0_8-paper')
    
    # Panel A: Linear interpolation (Artefacts)
    img1 = axes[0].imshow(np.abs(cwt_lin), extent=[0, 1440, 64, 1], aspect='auto', cmap='jet')
    axes[0].set_title("(A) Kondisi LAMA: Universal Linear Interpolation", fontsize=12, fontweight='bold', color='red')
    axes[0].set_ylabel("Scales")
    # Draw arrow to the hallucination
    axes[0].annotate('Garis Resonansi Semu (Artefak)', xy=(700, 30), xytext=(800, 15),
                    arrowprops=dict(facecolor='white', shrink=0.05, width=1))
    
    # Panel B: Original with Gap Indicator
    axes[1].plot(t, sig_with_gap, color='black', linewidth=0.8)
    axes[1].axvspan(600, 800, color='red', alpha=0.3, label='Gap Area (>5s)')
    axes[1].set_title("(B) Sinyal Masukan dengan Celah Data (Gap)", fontsize=12, fontweight='bold')
    axes[1].set_ylabel("nT")
    axes[1].legend(loc='upper right')
    
    # Panel C: Masked version (Authenticity)
    img2 = axes[2].imshow(np.abs(cwt_mask), extent=[0, 1440, 64, 1], aspect='auto', cmap='jet')
    axes[2].set_title("(C) Kondisi BARU: Zero-Padding + Binary Masking", fontsize=12, fontweight='bold', color='green')
    axes[2].set_ylabel("Scales")
    axes[2].set_xlabel("Waktu (detik)")
    # Highlight the clean zeroed area
    axes[2].annotate('Informasi Dinonaktifkan (Masking)', xy=(700, 35), xytext=(850, 50),
                    arrowprops=dict(facecolor='white', shrink=0.05, width=1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "v3_scalogram_gap_audit.png"))
    print(f"Saved: v3_scalogram_gap_audit.png")

if __name__ == "__main__":
    generate_gap_evidence()
