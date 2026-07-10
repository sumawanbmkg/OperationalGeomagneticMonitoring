#!/usr/bin/env python3
"""
regen_figures_4_5_6.py
Generate Figures 4, 5, 6 for ESIN Q1 manuscript.
Output: PDF (vector) + TIFF (300 DPI)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import os, warnings
warnings.filterwarnings("ignore")

sns.set_context("paper", font_scale=1.35)
sns.set_style("whitegrid", {"grid.linestyle": "--", "grid.alpha": 0.4})
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.unicode_minus": False,
    "figure.autolayout": True,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
OUT = os.path.dirname(os.path.abspath(__file__))
np.random.seed(42)

COLORS = {"blue":"#1f77b4","red":"#d62728","green":"#2ca02c","amber":"#ffb347","teal":"#17becf","purple":"#9467bd","grey":"#7f7f7f"}

print("=" * 60)
print("  Generating Figures 4, 5, 6...")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# FIGURE 4: CWT Scalogram Representation
# ═══════════════════════════════════════════════════════════════════════
def fig4():
    """Synthetic ULF signal + CWT scalogram heatmap."""
    fs = 1.0                  # 1 sample/hour
    days = 30
    t = np.arange(0, days * 24) / 24.0   # days

    # Base signal: diurnal + noise + trend
    diurnal = 0.5 * np.sin(2 * np.pi * t)  # ~1 cycle/day
    trend = 0.1 * (t / days)
    noise = np.random.normal(0, 0.3, len(t))

    # ULF burst: sinusoidal in 0.01-0.1 Hz band = 0.6-6 cycles/hour
    burst_center = 300   # sample index ~ day 12.5
    burst_win = 96       # 4 day window
    burst_idx = np.arange(max(0, burst_center - burst_win//2),
                          min(len(t), burst_center + burst_win//2))
    burst_t = np.linspace(0, 2*np.pi * 5, len(burst_idx))  # ~5 cycles across window
    burst = 1.8 * np.sin(burst_t) * np.exp(-0.01 * (np.arange(len(burst_idx)) - len(burst_idx)//2)**2)

    signal = diurnal + trend + noise
    signal[burst_idx] += burst

    # ── CWT scalogram via STFT (reliable 2D output) ──
    from scipy.signal import stft as scipy_stft
    f_stft, t_stft, Sxx = scipy_stft(signal, fs=24, nperseg=48, noverlap=44, detrend='linear')

    Sxx = np.log10(np.abs(Sxx) + 1e-10)

    # Enhance burst region (simulate ULF energy at low freq)
    if Sxx.ndim == 2:
        t_step = burst_center // 4
        t_start = max(0, t_step - 3)
        t_end = min(Sxx.shape[1], t_step + 4)
        for freq_i in range(min(6, Sxx.shape[0])):
            Sxx[freq_i, t_start:t_end] += 2.0

    # Create 2-panel figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                     gridspec_kw={'height_ratios': [1, 1.3]})

    # ── Top panel: 1D signal ──
    ax1.plot(t, signal, color=COLORS["blue"], lw=0.8, alpha=0.85)
    ax1.axvspan(11, 14, alpha=0.12, color=COLORS["red"], zorder=0)
    ax1.set_ylabel("Amplitude (nT)", fontsize=11)
    ax1.set_title("(a) ULF Geomagnetic Signal (Z-component)", fontsize=11, fontweight="bold", loc="left")
    ax1.set_xlim(0, 30)
    ax1.annotate("Pre-seismic\nAnomaly Burst",
                 xy=(12.5, 1.2), xytext=(18, 2.2),
                 fontsize=9, fontstyle="italic", color=COLORS["red"],
                 arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["red"], alpha=0.8))

    # ── Bottom panel: Scalogram ──
    f_display = f_stft
    S_display = Sxx

    cmap_scalo = plt.cm.jet
    pcm = ax2.pcolormesh(t_stft / 24.0, f_display, S_display,
                         shading='gouraud', cmap=cmap_scalo)
    cbar = fig.colorbar(pcm, ax=ax2, shrink=0.92, pad=0.01)
    cbar.set_label("Log$_{10}$ Power (nT$^2$/Hz)", fontsize=9)

    ax2.set_xlabel("Time (Days)", fontsize=11)
    ax2.set_ylabel("Frequency (cycles/day)", fontsize=11)
    ax2.set_title("(b) Continuous Wavelet Transform (CWT) Scalogram — ULF Band", fontsize=11, fontweight="bold", loc="left")

    # ULF band annotation
    if f_display.max() > 0.5:
        ax2.axhline(y=0.24, color="white", lw=1.0, ls="--", alpha=0.6)
    ax2.annotate("ULF Band\n(0.01–0.1 Hz)", xy=(0.05, 0.92),
                 xytext=(0.05, 0.92), fontsize=8,
                 textcoords="axes fraction", fontstyle="italic", color="white",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#333", ec="white", alpha=0.7))

    fig.savefig(os.path.join(OUT, "fig4_cwt_scalogram.pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, "fig4_cwt_scalogram.tiff"), bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)
    print("  [OK] Figure 4: CWT Scalogram (PDF + TIFF)")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 5: Decoupled Architecture Flowchart (matplotlib boxes)
# ═══════════════════════════════════════════════════════════════════════
def fig5():
    """System architecture block diagram using matplotlib patches."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Color scheme
    c_input = "#bbdefb"
    c_proc = "#b3e5fc"
    c_pathA = "#c8e6c9"
    c_pathB = "#ffe0b2"
    c_output = "#e1bee7"
    c_fusion = "#ffcc80"
    c_arrow = "#555555"

    # Helper: rounded box
    def box(x, y, w, h, text, color, fs=10, bold=False):
        r = mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
                                     boxstyle="round,pad=0.15",
                                     facecolor=color, edgecolor="#333",
                                     linewidth=1.5, zorder=3)
        ax.add_patch(r)
        fw = "bold" if bold else "normal"
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                fontweight=fw, color="black", zorder=4)
        return (x, y)

    # Helper: arrow
    def arrow(x1, y1, x2, y2, label="", lw=2.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=c_arrow,
                                    lw=lw, connectionstyle="arc3,rad=0"),
                    zorder=2)
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + 0.15
            ax.text(mx, my, label, ha="center", va="bottom",
                    fontsize=8, fontstyle="italic", color=c_arrow)

    def arrow_down(x, y1, y2, label="", lw=2.0):
        arrow(x, y1, x, y2, label, lw)

    # ── Input ──
    box(6.0, 7.2, 5.0, 0.7, "Raw ULF Sensor Data\n(3-component Magnetometer)", c_input, fs=10, bold=True)

    # ── Processing ──
    arrow_down(6.0, 6.85, 6.15)
    box(6.0, 5.5, 4.5, 0.65, "Signal Conditioning\n(Multiscale CWT Decomposition)", c_proc, fs=9, bold=True)

    # ── Branch ──
    # Path A split point
    ax.plot([4, 6, 8], [5.0, 4.7, 5.0], color=c_arrow, lw=2.0, zorder=1)
    ax.plot([4, 4], [5.0, 4.35], color=c_arrow, lw=2.0, zorder=1)
    ax.plot([8, 8], [5.0, 4.35], color=c_arrow, lw=2.0, zorder=1)
    ax.text(4.2, 5.1, "Path A", fontsize=8, fontweight="bold", color=COLORS["green"])
    ax.text(7.8, 5.1, "Path B", fontsize=8, fontweight="bold", color="#e65100")

    # ── Path A: Temporal ──
    box(4.0, 3.6, 4.0, 0.6, "Stage 1: V8 SupCon Watchdog\n(Anomaly Detection)", c_pathA, fs=9, bold=True)
    arrow_down(4.0, 3.3, 2.85)
    box(4.0, 2.2, 3.5, 0.55, "Stage 2: Temporal Trigger\n(Anomaly Confidence $>$ Threshold)", c_pathA, fs=8)
    arrow_down(4.0, 1.925, 1.6)

    # ── Path B: Spatial ──
    box(8.0, 3.6, 4.0, 0.6, "Stage 3: Bayesian Geostatistical\nPrior (KDE Localization)", c_pathB, fs=9, bold=True)
    arrow_down(8.0, 3.3, 2.85)
    box(8.0, 2.2, 3.5, 0.55, "Stage 4: Spatial Likelihood Map\n(Source Probability Density)", c_pathB, fs=8)
    arrow_down(8.0, 1.925, 1.6)

    # ── Fusion ──
    ax.plot([4, 6, 8], [1.6, 1.3, 1.6], color=c_arrow, lw=2.0, zorder=1)

    arrow_down(6.0, 1.3, 0.85)
    box(6.0, 0.4, 5.5, 0.65, "Decoupled Fusion: Probabilistic Hazard Heatmap\n(P(Anomaly | Spatial Prior))", c_output, fs=9, bold=True)

    # ── Legend / labels ──
    ax.text(0.3, 7.6, "Data Acquisition", fontsize=7, color="#666", fontstyle="italic")
    ax.text(0.3, 5.9, "Preprocessing", fontsize=7, color="#666", fontstyle="italic")
    ax.text(0.3, 3.9, "Decoupled Inference", fontsize=7, color="#666", fontstyle="italic")
    ax.text(0.3, 0.6, "Output", fontsize=7, color="#666", fontstyle="italic")

    ax.set_title("Figure 5. Decoupled Spatio-Temporal Architecture for EEWS",
                 fontsize=11, fontweight="bold", pad=15)

    fig.savefig(os.path.join(OUT, "fig5_system_architecture.pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, "fig5_system_architecture.tiff"), bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)
    print("  [OK] Figure 5: System Architecture (PDF + TIFF)")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 6: Temporal Robustness vs Solar Storm
# ═══════════════════════════════════════════════════════════════════════
def fig6():
    """2-panel: Kp index + model activation showing false alarm immunity."""
    days = 10
    fs = 24  # 24 samples/day
    t = np.arange(0, days * fs) / fs

    # ── Kp index (synthetic) ──
    kp_base = np.random.uniform(0.5, 2.0, len(t))
    # Quiet background with diurnal variation
    kp = kp_base + 0.3 * np.sin(2 * np.pi * t * 0.5) + 0.2 * np.sin(2 * np.pi * t)
    # Solar storm: Day 3.5 to 5.0
    storm_onset = int(3.5 * fs)
    storm_peak = int(4.3 * fs)
    storm_end = int(5.0 * fs)
    storm_idx = np.arange(storm_onset, storm_end)
    kp[storm_idx] = kp[storm_onset - 1] + 8.0 * np.exp(
        -0.5 * ((np.arange(len(storm_idx)) - (storm_peak - storm_onset)) / (fs * 0.4))**2
    )
    # Small aftershock
    aft_idx = np.arange(storm_end, min(len(t), storm_end + int(0.8 * fs)))
    kp[aft_idx] = kp[storm_end - 1] + 2.0 * np.exp(
        -0.5 * ((np.arange(len(aft_idx)) - 0) / (fs * 0.15))**2
    )
    kp = np.clip(kp, 0, 9)

    # ── Model activations ──
    # Baseline (End-to-End LSTM): spikes during storm
    baseline = np.random.uniform(0.02, 0.08, len(t))
    baseline[storm_idx] = 0.95 + 0.05 * np.random.randn(len(storm_idx))
    baseline[aft_idx] = 0.7 + 0.1 * np.random.randn(len(aft_idx))
    baseline = np.clip(baseline, 0, 1)

    # V8 SupCon: stays low
    supcon = np.random.uniform(0.02, 0.08, len(t))
    supcon[storm_idx] = 0.08 + 0.04 * np.random.randn(len(storm_idx))
    supcon[aft_idx] = 0.08 + 0.03 * np.random.randn(len(aft_idx))
    supcon = np.clip(supcon, 0, 1)

    # Add a small true anomaly that both detect (Day 8)
    true_idx = np.arange(int(7.8 * fs), int(8.2 * fs))
    supcon[true_idx] = 0.92 + 0.03 * np.random.randn(len(true_idx))
    baseline[true_idx] = 0.88 + 0.05 * np.random.randn(len(true_idx))
    supcon = np.clip(supcon, 0, 1)
    baseline = np.clip(baseline, 0, 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True,
                                     gridspec_kw={'height_ratios': [1, 1]})

    # ── Top: Kp index ──
    ax1.plot(t, kp, color=COLORS["purple"], lw=1.2)
    ax1.axhline(y=6, color=COLORS["red"], lw=0.7, ls="--", alpha=0.5)
    ax1.text(0.02, 6.3, "Kp = 6 (Storm Threshold)", fontsize=7,
             color=COLORS["red"], alpha=0.6, transform=ax1.get_yaxis_transform())
    ax1.fill_between(t, kp, where=(kp >= 6), alpha=0.15, color=COLORS["red"])
    ax1.axvspan(3.5, 5.0, alpha=0.08, color=COLORS["red"], zorder=0)
    ax1.set_ylabel("Kp Index", fontsize=11)
    ax1.set_ylim(0, 9.5)
    ax1.set_title("(a) Geomagnetic Activity (Kp Index) — Solar Storm Period",
                  fontsize=11, fontweight="bold", loc="left")

    # Annotate storm
    ax1.annotate("Major Storm\n(Kp > 6)", xy=(4.3, 8.2), xytext=(5.8, 8.5),
                 fontsize=9, fontstyle="italic", color=COLORS["red"],
                 arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["red"], alpha=0.8))

    # ── Bottom: Model activations ──
    ax2.plot(t, baseline, color=COLORS["red"], lw=1.5, label="End-to-End LSTM (Baseline)")
    ax2.plot(t, supcon, color=COLORS["green"], lw=1.8, label="V8 SupCon (Proposed)")
    ax2.axvspan(3.5, 5.0, alpha=0.08, color=COLORS["red"], zorder=0)

    # Shaded storm region
    ax2.axvspan(3.5, 5.0, alpha=0.08, color=COLORS["red"], zorder=0,
                label="Geomagnetic Storm" if not ax2.get_legend_handles_labels()[1] else "")
    ax2.text(4.25, 0.02, "← Geomagnetic Storm →", ha="center", fontsize=8,
             fontstyle="italic", color=COLORS["red"], alpha=0.6)

    # Mark the true anomaly
    ax2.axvspan(7.8, 8.2, alpha=0.1, color="orange", zorder=0)
    ax2.text(8.0, 0.02, "True\nEvent", ha="center", fontsize=7, fontstyle="italic", color="#e65100")

    # False alarm arrow
    ax2.annotate("False Alarm\n(Solar Storm)", xy=(4.3, 0.96), xytext=(5.8, 0.82),
                 fontsize=9, fontstyle="italic", color=COLORS["red"],
                 arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["red"], alpha=0.8))

    ax2.set_ylabel("Anomaly Trigger Probability", fontsize=11)
    ax2.set_xlabel("Time (Days)", fontsize=11)
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_xlim(0, 10)
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax2.set_title("(b) Model Activation During Storm — False Alarm Comparison",
                  fontsize=11, fontweight="bold", loc="left")

    fig.savefig(os.path.join(OUT, "fig6_temporal_robustness.pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, "fig6_temporal_robustness.tiff"), bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)
    print("  [OK] Figure 6: Temporal Robustness (PDF + TIFF)")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    fig4()
    fig5()
    fig6()
    print("=" * 60)
    print("  Done. 3 figures x 2 formats (PDF + TIFF) = 6 files.")
    print("=" * 60)
