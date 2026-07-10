
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pywt
from pathlib import Path

def generate_masking_proof():
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)
    
    # Simulate signal with gaps
    fs = 1.0
    t = np.linspace(0, 1000, 1000)
    sig = np.sin(2 * np.pi * 0.05 * t)
    
    # Inject large gap
    sig_gap = np.copy(sig)
    sig_gap[400:600] = np.nan
    
    # A: Linear Interpolation (Artificial resonance)
    sig_lin = np.copy(sig_gap)
    valid = ~np.isnan(sig_lin)
    sig_lin[~valid] = np.interp(np.where(~valid)[0], np.where(valid)[0], sig_lin[valid])
    
    # B: Masked (Zero-Padding)
    sig_mask = np.copy(sig_gap)
    sig_mask[np.isnan(sig_mask)] = 0.0
    
    scales = np.arange(1, 128)
    wavelet = 'cmor1.5-1.0'
    cwt_lin, _ = pywt.cwt(sig_lin, scales, wavelet)
    cwt_mask, _ = pywt.cwt(sig_mask, scales, wavelet)
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), dpi=320)
    plt.style.use('seaborn-v0_8-paper')
    
    # Panel A
    axes[0].imshow(np.abs(cwt_lin), extent=[0, 1000, 128, 1], aspect='auto', cmap='magma')
    axes[0].set_title("Opsi A: Linear Interpolation (Menghasilkan Resonansi Semu / Aliasing)", fontsize=12, fontweight='bold', color='darkred')
    axes[0].set_ylabel("CWT Scales")
    axes[0].annotate('Artefak Spektral', xy=(500, 40), xytext=(650, 20),
                    arrowprops=dict(facecolor='white', shrink=0.05, width=1))
    
    # Panel B
    axes[1].imshow(np.abs(cwt_mask), extent=[0, 1000, 128, 1], aspect='auto', cmap='magma')
    axes[1].set_title("Opsi B: Proposed Zero-Padding + Masking (Autentisitas Data Terjaga)", fontsize=12, fontweight='bold', color='darkgreen')
    axes[1].set_ylabel("CWT Scales")
    axes[1].set_xlabel("Waktu (s)")
    axes[1].annotate('Area Ter-Masking (Nilai 0)', xy=(500, 60), xytext=(650, 40),
                    arrowprops=dict(facecolor='white', shrink=0.05, width=1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "v3_masking_backprop_proof.png"))
    print(f"Saved: v3_masking_backprop_proof.png")

if __name__ == "__main__":
    generate_masking_proof()
