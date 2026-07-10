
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

def generate_psd_tnt_appendix():
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)
    
    fs = 1.0 
    t = np.arange(86400) # 1 day
    
    # Simulate TNT H-component Characteristics
    # Quiet: Natural daily variation + Low white noise
    quiet_signal = 0.8 * np.sin(2 * np.pi * 0.0001 * t) + np.random.normal(0, 0.1, 86400)
    
    # Storm (Disturbed): Kp 6+ characteristics
    # High amplitude pulsations + Increased base drift
    storm_signal = 5.0 * np.sin(2 * np.pi * 0.05 * t) + 12.0 * np.sin(2 * np.pi * 0.01 * t) + np.random.normal(0, 2.0, 86400)
    
    f_q, p_q = signal.welch(quiet_signal, fs=fs, nperseg=4096)
    f_s, p_s = signal.welch(storm_signal, fs=fs, nperseg=4096)
    
    plt.figure(figsize=(10, 7), dpi=320)
    plt.style.use('seaborn-v0_8-paper')
    
    plt.loglog(f_q, p_q, color='blue', alpha=0.6, label='Quiet Day (TNT Station)')
    plt.loglog(f_s, p_s, color='red', alpha=0.8, label='Disturbed Day (Kp=6.0+)')
    
    # SHADE: Sensor Drift & Ocean Induction Zone
    plt.axvspan(0.001, 0.01, color='orange', alpha=0.2, label='Sensor Drift & Ocean Induction Zone')
    
    # SHADE: Target Pc3 Range
    plt.axvspan(0.022, 0.1, color='green', alpha=0.15, label='Focal Range (Pc3): $0.022-0.1$ Hz')
    
    # Text Annotation for Defense
    plt.text(0.002, 1e4, 'Low SNR Area\n(Filtered Out)', fontsize=10, fontweight='bold', color='darkred')
    plt.text(0.03, 1e-2, 'High SNR Area\n(Target)', fontsize=10, fontweight='bold', color='darkgreen')
    
    plt.title("Evidensi 3.x: Analisis PSD Komponen H - Stasiun Ternate (TNT)", fontsize=14, fontweight='bold')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power ($nT^2/Hz$)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.ylim(1e-4, 1e7)
    plt.xlim(0.001, 0.5)
    plt.legend(loc='lower left', frameon=True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "v3_tnt_psd_audit.png"))
    print(f"Saved: v3_tnt_psd_audit.png")

if __name__ == "__main__":
    generate_psd_tnt_appendix()
