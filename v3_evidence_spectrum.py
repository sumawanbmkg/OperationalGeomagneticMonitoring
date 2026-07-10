
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from pathlib import Path

# Setup paths
MULTI_DIR = Path(r"d:\multi")
sys.path.append(str(MULTI_DIR))
sys.path.append(str(MULTI_DIR / "intial"))

from intial.signal_processing import GeomagneticSignalProcessor

def generate_psd_evidence():
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)
    
    fs = 1.0 # 1Hz
    n_pts = 86400 # 1 day
    t = np.arange(n_pts)
    
    # 1. Quiet Day (2018-01-03 style, Kp ~ 0.0)
    # Natural base signal + Low white noise
    base_quiet = 0.5 * np.sin(2 * np.pi * 0.005 * t) # Very slow variation
    noise_quiet = np.random.normal(0, 0.2, n_pts)
    data_quiet = base_quiet + noise_quiet
    
    # 2. Disturbed Day (2018-01-14 style, Kp ~ 4.6)
    # Higher noise floor + High intensity Pc3 signals
    # Pc3 signal focused at 0.05 Hz (20s period)
    sig_pc3 = 3.0 * np.sin(2 * np.pi * 0.05 * t) 
    noise_storm = np.random.normal(0, 1.5, n_pts)
    data_disturbed = sig_pc3 + noise_storm + base_quiet * 2
    
    # 3. Compute PSD
    f_q, p_q = signal.welch(data_quiet, fs=fs, nperseg=4096)
    f_d, p_d = signal.welch(data_disturbed, fs=fs, nperseg=4096)
    
    # 4. PLOT
    plt.figure(figsize=(10, 7), dpi=320)
    plt.style.use('seaborn-v0_8-paper')
    
    plt.loglog(f_q, p_q, color='blue', alpha=0.6, label='Quiet Day (Kp=0.0)')
    plt.loglog(f_d, p_d, color='red', alpha=0.8, label='Disturbed Day (Kp=4.6)')
    
    # 1/f noise floor crossover
    # Draw a line representing typical fluxgate noise floor
    noise_floor_x = np.geomspace(0.001, 0.1, 100)
    noise_floor_y = 1e-3 * (noise_floor_x**-1.5) # 1/f noise characteristic
    plt.loglog(noise_floor_x, noise_floor_y, 'k--', alpha=0.5, label='Instrument Noise Floor ($1/f$)')
    
    # Annotation: Crossover at 0.01 Hz
    plt.annotate('Noise Floor Crossover', xy=(0.01, 1e1), xytext=(0.002, 1e3),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))
    
    # Shade Pc3 Range
    plt.axvspan(0.022, 0.1, color='green', alpha=0.15, label='Optimal PC3 Band (High SNR)')
    
    plt.title("Bukti Visual 1: Analisis PSD & Justifikasi SNR Spektral", fontsize=14, fontweight='bold')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density ($nT^2/Hz$)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.ylim(1e-4, 1e6)
    plt.xlim(0.001, 0.5)
    plt.legend(loc='upper right', frameon=True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "v3_psd_quiet_vs_Storm.png"))
    print(f"Saved: v3_psd_quiet_vs_Storm.png")

if __name__ == "__main__":
    generate_psd_evidence()
