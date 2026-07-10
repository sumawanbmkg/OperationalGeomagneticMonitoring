
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
import sys
from pathlib import Path
MULTI_DIR = Path(r"d:\multi")
sys.path.append(str(MULTI_DIR))
sys.path.append(str(MULTI_DIR / "intial"))

from intial.signal_processing import GeomagneticSignalProcessor

def generate_spectrum_audit():
    processor = GeomagneticSignalProcessor(sampling_rate=1.0)
    save_dir = r"d:\multi\scalogramv3\disertasi3\plots"
    os.makedirs(save_dir, exist_ok=True)

    # 1. Simulate SNR Analysis (Pc3 vs Pc4/Pc5)
    t = np.linspace(0, 3600, 3600)  # 1 hour
    # Signals
    sig_pc3 = 2.0 * np.sin(2 * np.pi * 0.05 * t)  # 50mHz (Pc3)
    sig_pc4 = 5.0 * np.sin(2 * np.pi * 0.01 * t)  # 10mHz (Pc4)
    # Noise: Higher noise at lower frequencies (1/f)
    noise = np.random.normal(0, 1.0, len(t))
    noise_low_freq = signal.filtfilt(*signal.butter(2, 0.01, 'low'), noise) * 10.0 # 1/f noise mimic
    
    data_mix = sig_pc3 + sig_pc4 + noise + noise_low_freq
    
    freqs, psd = processor.calculate_power_spectrum(data_mix)
    
    plt.figure(figsize=(10, 6), dpi=320)
    plt.style.use('seaborn-v0_8-paper')
    plt.loglog(freqs, psd, color='black', alpha=0.7, label='Raw Station PSD')
    
    # Shade bands
    plt.axvspan(0.022, 0.1, color='green', alpha=0.2, label='Target: Pc3 (High SNR)')
    plt.axvspan(0.001, 0.022, color='red', alpha=0.1, label='Pc4/Pc5 (Noise Dominated)')
    
    plt.title("Audit 1: Power Spectral Density & SNR Justification", fontsize=14, fontweight='bold')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power ($nT^2/Hz$)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    
    plt.savefig(os.path.join(save_dir, "v3_psd_justification.png"), bbox_inches='tight')
    print(f"Saved: v3_psd_justification.png")

    # 2. Simulate Masking vs Linear Interpolation (Anti-Aliasing)
    # Create a signal with a large gap
    data_gap = np.copy(sig_pc3)
    gap_start, gap_end = 1500, 1800
    data_gap[gap_start:gap_end] = np.nan
    
    # Old Way: Linear Interpolation
    data_linear = np.copy(data_gap)
    valid = ~np.isnan(data_linear)
    x = np.arange(len(data_linear))
    data_linear[~valid] = np.interp(x[~valid], x[valid], data_linear[valid])
    
    # New Way: Masking
    data_masked, mask = processor.handle_gaps(data_gap)
    
    # FFT comparison
    f_lin, p_lin = signal.welch(data_linear, fs=1.0, nperseg=512)
    f_mask, p_mask = signal.welch(data_masked, fs=1.0, nperseg=512)
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=False, dpi=320)
    
    # Time Domain
    axes[0].plot(t, data_linear, color='red', alpha=0.5, label='Old: Linear Interpolation (Hallucination)')
    axes[0].plot(t, data_masked, color='blue', alpha=0.7, label='New: Zero-Padding + Masking')
    axes[0].axvspan(gap_start, gap_end, color='gray', alpha=0.2, label='Data Gap Area')
    axes[0].set_title("Audit 2: Time Domain Gap Recovery Strategy", fontsize=14, fontweight='bold')
    axes[0].set_ylabel("Amplitude (nT)")
    axes[0].legend()
    
    # Frequency Domain (The "Proof")
    axes[1].semilogy(f_lin, p_lin, color='red', alpha=0.5, label='Spectrum with Linear Artifacts')
    axes[1].semilogy(f_mask, p_mask, color='blue', alpha=0.7, label='Clean Spectrum (Masked)')
    axes[1].set_title("Audit 3: Anti-Aliasing Spectral Proof", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Power")
    axes[1].set_xlim(0, 0.2)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "v3_masking_comparison.png"), bbox_inches='tight')
    print(f"Saved: v3_masking_comparison.png")

if __name__ == "__main__":
    generate_spectrum_audit()
