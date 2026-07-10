#!/usr/bin/env python3
"""
visualize_architecture.py
Generate visualisasi arsitektur ScalogramV3 V8:
  1. Model architecture diagram (text-based + matplotlib)
  2. Loss function comparison
  3. Training curves (FPR, EWS, F2)
  4. Latent space visualization (t-SNE projection)
  5. Parameter distribution per component

Output: architecture/plots/
"""

import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pull_real'))

PLOT_DIR = Path(__file__).parent / 'plots'
PLOT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Architecture Block Diagram
# ─────────────────────────────────────────────────────────────────────────────
def plot_architecture_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14); ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('#f8f9fa')

    def box(x, y, w, h, label, sublabel='', color='#4a90d9', fontsize=9):
        rect = mpatches.FancyBboxPatch((x, y), w, h,
            boxstyle="round,pad=0.1", facecolor=color,
            edgecolor='white', linewidth=1.5, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2+(0.1 if sublabel else 0), label,
                ha='center', va='center', fontsize=fontsize,
                fontweight='bold', color='white')
        if sublabel:
            ax.text(x+w/2, y+h/2-0.2, sublabel,
                    ha='center', va='center', fontsize=7, color='#e8f4f8')

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    # Title
    ax.text(7, 9.6, 'ScalogramV3 V8 — Architecture Overview',
            ha='center', va='center', fontsize=13, fontweight='bold',
            color='#2c3e50')

    # Input
    box(0.3, 8.5, 3.5, 0.7, 'Input: Scalogram', '(B, 3, 128, 1440)', '#2ecc71', fontsize=8)
    box(4.2, 8.5, 2.5, 0.7, 'Cosmic', '[Kp, Dst]', '#e67e22', fontsize=8)

    # EfficientNet
    box(0.3, 7.2, 3.5, 0.9, 'EfficientNet-B1', 'Backbone (~6.5M params)', '#3498db')
    arrow(2.05, 8.5, 2.05, 8.1)

    # GRU Proj
    box(0.3, 6.0, 3.5, 0.9, 'GRU Projection', '1280 → 256 (VRAM fix)', '#9b59b6')
    arrow(2.05, 7.2, 2.05, 6.9)

    # BiGRU
    box(0.3, 4.8, 3.5, 0.9, 'BiGRU', '256 → 512 (2 layers, bidirectional)', '#1abc9c')
    arrow(2.05, 6.0, 2.05, 5.7)

    # GNN
    box(0.3, 3.6, 3.5, 0.9, 'Spatial GNN', '8 virtual stations, 4 heads', '#e74c3c')
    arrow(2.05, 4.8, 2.05, 4.5)

    # Cosmic MLP
    box(4.2, 7.2, 2.5, 0.9, 'Cosmic MLP', '2→32→512, Sigmoid', '#e67e22')
    arrow(5.45, 8.5, 5.45, 8.1)

    # Fusion
    box(1.5, 2.4, 5.5, 0.9, 'Cosmic Gating Fusion',
        'v_fusion = GNN_feat × cosmic_attention  (B, 512)', '#34495e')
    arrow(2.05, 3.6, 2.05, 3.3)
    arrow(5.45, 7.2, 5.45, 3.3)

    # Task heads
    colors = ['#e74c3c', '#f39c12', '#27ae60', '#8e44ad']
    labels = ['Detection\n512→128→2\nLogits', 'Magnitude\n512→128→5\nLogits',
              'Azimuth\n512→128→2\nSineCosine', 'Projection\n512→128→128\nSupCon']
    sublabels = ['LS-Focal Loss', 'CrossEntropy', 'SineCosine Loss', 'SupCon Loss']
    for i, (lbl, sub, col) in enumerate(zip(labels, sublabels, colors)):
        x = 0.3 + i * 3.3
        box(x, 0.8, 3.0, 1.3, lbl, sub, col, fontsize=7)
        arrow(4.25, 2.4, x+1.5, 2.1)

    # Loss total
    ax.text(7, 0.3, 'L_total = L_det + L_mag + 2×L_azm + λ×L_supcon',
            ha='center', va='center', fontsize=9, style='italic',
            color='#2c3e50',
            bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))

    plt.tight_layout()
    out = PLOT_DIR / 'architecture_diagram.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Training Curves
# ─────────────────────────────────────────────────────────────────────────────
def plot_training_curves():
    csv_path = ROOT / 'pull_real' / 'logs' / 'training_v8_convergence_history.csv'
    if not csv_path.exists():
        print(f"  CSV not found: {csv_path}")
        return

    import csv
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        return

    epochs = [int(r['epoch']) for r in rows]
    train_loss = [float(r['train_loss']) for r in rows]
    val_loss   = [float(r['val_loss'])   for r in rows]
    fpr        = [float(r['fpr'])        for r in rows]
    f2         = [float(r['f2'])         for r in rows]
    ews        = [float(r['ews_score'])  for r in rows]
    brier      = [float(r['brier'])      for r in rows]
    recall     = [float(r['recall'])     for r in rows]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('ScalogramV3 V8 — Training Curves (25 Epochs)',
                 fontsize=13, fontweight='bold')

    # Loss
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, 'b-o', ms=4, label='Train Loss')
    ax.plot(epochs, val_loss,   'r-s', ms=4, label='Val Loss')
    ax.set_title('Loss'); ax.set_xlabel('Epoch'); ax.legend()
    ax.grid(True, alpha=0.3)

    # FPR
    ax = axes[0, 1]
    ax.plot(epochs, fpr, 'r-o', ms=4, label='FPR')
    ax.axhline(0.125, color='green', ls='--', label='Best FPR=0.125')
    ax.axhline(0.20,  color='orange', ls=':', label='Target <0.20')
    ax.set_title('False Positive Rate'); ax.set_xlabel('Epoch')
    ax.set_ylim(0, 1.1); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Recall
    ax = axes[0, 2]
    ax.plot(epochs, recall, 'g-o', ms=4, label='Recall')
    ax.axhline(0.90, color='orange', ls=':', label='Target >0.90')
    ax.set_title('Recall'); ax.set_xlabel('Epoch')
    ax.set_ylim(0, 1.1); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # F2
    ax = axes[1, 0]
    ax.plot(epochs, f2, 'purple', marker='o', ms=4, label='F2 Score')
    ax.axhline(0.90, color='orange', ls=':', label='Target >0.90')
    ax.set_title('F2 Score'); ax.set_xlabel('Epoch')
    ax.set_ylim(0, 1.1); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # EWS Score
    ax = axes[1, 1]
    ax.plot(epochs, ews, 'teal', marker='o', ms=4, label='EWS = F2 - FPR')
    ax.axhline(0, color='gray', ls='--', alpha=0.5, label='Zero line')
    ax.axhline(0.829, color='green', ls='--', label='Best EWS=0.829')
    ax.set_title('EWS Score (F2 - FPR)'); ax.set_xlabel('Epoch')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Brier
    ax = axes[1, 2]
    ax.plot(epochs, brier, 'brown', marker='o', ms=4, label='Brier Score')
    ax.axhline(0.10, color='orange', ls=':', label='Target <0.10')
    ax.axhline(0.25, color='red', ls=':', label='Target <0.25')
    ax.set_title('Brier Score'); ax.set_xlabel('Epoch')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = PLOT_DIR / 'training_curves.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Loss Function Comparison
# ─────────────────────────────────────────────────────────────────────────────
def plot_loss_functions():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Loss Functions — ScalogramV3 V8', fontsize=12, fontweight='bold')

    # SineCosineLoss vs MSE for azimuth
    ax = axes[0]
    theta_true = 0.0
    theta_pred = np.linspace(-180, 180, 360)
    mse_loss = (theta_pred - theta_true) ** 2 / (180**2)
    # Circular: 1 - cos(Δθ)
    delta = np.radians(theta_pred - theta_true)
    sincos_loss = 1 - np.cos(delta)
    ax.plot(theta_pred, mse_loss / mse_loss.max(), 'r-', label='MSE (normalized)', lw=2)
    ax.plot(theta_pred, sincos_loss / sincos_loss.max(), 'b-', label='SineCosineLoss', lw=2)
    ax.set_xlabel('Predicted Azimuth (°)'); ax.set_ylabel('Loss (normalized)')
    ax.set_title('Azimuth Loss: MSE vs SineCosineLoss\n(true=0°)')
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.axvline(0, color='green', ls='--', alpha=0.5, label='True')

    # LabelSmoothing effect on probability
    ax = axes[1]
    p = np.linspace(0.01, 0.99, 100)
    # Hard CE: -log(p) for positive class
    ce_hard = -np.log(p)
    # Soft CE with epsilon=0.1: -(0.95*log(p) + 0.05*log(1-p))
    ce_soft = -(0.95 * np.log(p) + 0.05 * np.log(1 - p + 1e-8))
    ax.plot(p, ce_hard, 'r-', label='Hard CE (ε=0)', lw=2)
    ax.plot(p, ce_soft, 'b-', label='Label Smooth CE (ε=0.1)', lw=2)
    ax.set_xlabel('Predicted Probability'); ax.set_ylabel('Loss')
    ax.set_title('Label Smoothing Effect\n(positive class)')
    ax.set_ylim(0, 5); ax.legend(); ax.grid(True, alpha=0.3)

    # SupCon: hypersphere visualization (2D projection)
    ax = axes[2]
    np.random.seed(42)
    n = 30
    # Positive cluster (top)
    pos_angles = np.random.normal(np.pi/2, 0.3, n)
    pos_x = np.cos(pos_angles); pos_y = np.sin(pos_angles)
    # Negative cluster (bottom)
    neg_angles = np.random.normal(-np.pi/2, 0.3, n)
    neg_x = np.cos(neg_angles); neg_y = np.sin(neg_angles)
    # Unit circle
    theta_c = np.linspace(0, 2*np.pi, 100)
    ax.plot(np.cos(theta_c), np.sin(theta_c), 'gray', alpha=0.3, lw=1)
    ax.scatter(pos_x, pos_y, c='red', s=30, alpha=0.7, label='Positive (Gempa)')
    ax.scatter(neg_x, neg_y, c='blue', s=30, alpha=0.7, label='Negative (Normal)')
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.set_title('SupCon: Latent Space\n(Unit Hypersphere, 2D projection)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.text(0, 1.15, 'Positive Pole', ha='center', fontsize=8, color='red')
    ax.text(0, -1.15, 'Negative Pole', ha='center', fontsize=8, color='blue')

    plt.tight_layout()
    out = PLOT_DIR / 'loss_functions.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Parameter Distribution
# ─────────────────────────────────────────────────────────────────────────────
def plot_parameter_distribution():
    components = {
        'EfficientNet-B1\nBackbone': 6.5,
        'BiGRU\n(2 layers)': 1.57,
        'Spatial GNN\n(4 heads)': 0.53,
        'GRU Projection\n(1280→256)': 0.33,
        'Task Heads\n(4×)': 0.27,
        'Cosmic MLP\n(2→32→512)': 0.02,
        'Projection Head\n(SupCon)': 0.08,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('ScalogramV3 V8 — Parameter Distribution (9.4M total)',
                 fontsize=12, fontweight='bold')

    # Pie chart
    labels = list(components.keys())
    sizes  = list(components.values())
    colors = ['#3498db','#1abc9c','#e74c3c','#9b59b6','#f39c12','#e67e22','#8e44ad']
    wedges, texts, autotexts = ax1.pie(
        sizes, labels=None, autopct='%1.1f%%',
        colors=colors, startangle=90,
        pctdistance=0.75)
    for at in autotexts:
        at.set_fontsize(8)
    ax1.legend(wedges, [f"{l.replace(chr(10),' ')}: {s:.2f}M"
                        for l, s in zip(labels, sizes)],
               loc='lower left', fontsize=7, bbox_to_anchor=(-0.1, -0.1))
    ax1.set_title('Parameter Distribution')

    # Bar chart
    y_pos = range(len(components))
    bars = ax2.barh(y_pos, sizes, color=colors, alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([l.replace('\n', ' ') for l in labels], fontsize=8)
    ax2.set_xlabel('Parameters (Millions)')
    ax2.set_title('Parameters per Component')
    for bar, size in zip(bars, sizes):
        ax2.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                 f'{size:.2f}M', va='center', fontsize=8)
    ax2.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    out = PLOT_DIR / 'parameter_distribution.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. FPR Evolution
# ─────────────────────────────────────────────────────────────────────────────
def plot_fpr_evolution():
    phases = [
        ('Model V3\n(Baseline)', 1.000, '#e74c3c'),
        ('Phase 1\nSupCon Start\n(Ep.1)', 0.681, '#e67e22'),
        ('Phase 1\nEp.2', 0.250, '#f39c12'),
        ('Phase 1\nBest (Ep.15)', 0.236, '#f1c40f'),
        ('Phase 2\nResume (Ep.19)', 0.181, '#2ecc71'),
        ('Phase 2\nEp.22', 0.194, '#27ae60'),
        ('Phase 3\nTrue Neg\n(Ep.25)', 0.125, '#1abc9c'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('FPR Evolution — ScalogramV3 V3 → V8',
                 fontsize=12, fontweight='bold')

    labels = [p[0] for p in phases]
    fprs   = [p[1] for p in phases]
    colors = [p[2] for p in phases]

    # Bar chart
    bars = ax1.bar(range(len(phases)), fprs, color=colors, alpha=0.85, width=0.6)
    ax1.set_xticks(range(len(phases)))
    ax1.set_xticklabels(labels, fontsize=7)
    ax1.set_ylabel('False Positive Rate')
    ax1.set_title('FPR Reduction Journey')
    ax1.axhline(0.20, color='orange', ls='--', label='Target <0.20', lw=1.5)
    ax1.axhline(0.02, color='green',  ls='--', label='Ideal <0.02', lw=1.5)
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, 1.1)
    for bar, fpr in zip(bars, fprs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{fpr:.3f}', ha='center', fontsize=7, fontweight='bold')

    # Improvement visualization
    improvements = [(1.0 - f) / 1.0 * 100 for f in fprs]
    ax2.plot(range(len(phases)), improvements, 'go-', ms=8, lw=2)
    ax2.fill_between(range(len(phases)), improvements, alpha=0.2, color='green')
    ax2.set_xticks(range(len(phases)))
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_ylabel('FPR Reduction (%)')
    ax2.set_title('Cumulative FPR Improvement')
    ax2.grid(True, alpha=0.3)
    for i, (imp, fpr) in enumerate(zip(improvements, fprs)):
        ax2.annotate(f'{imp:.1f}%', (i, imp), textcoords='offset points',
                     xytext=(0, 8), ha='center', fontsize=7)

    plt.tight_layout()
    out = PLOT_DIR / 'fpr_evolution.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("Generating architecture visualizations...")
    print(f"Output: {PLOT_DIR}")
    print()

    print("1. Architecture diagram...")
    plot_architecture_diagram()

    print("2. Training curves...")
    plot_training_curves()

    print("3. Loss functions...")
    plot_loss_functions()

    print("4. Parameter distribution...")
    plot_parameter_distribution()

    print("5. FPR evolution...")
    plot_fpr_evolution()

    print(f"\nAll plots saved to: {PLOT_DIR}")
    plots = list(PLOT_DIR.glob('*.png'))
    for p in sorted(plots):
        size_kb = p.stat().st_size / 1024
        print(f"  {p.name}: {size_kb:.0f} KB")


if __name__ == "__main__":
    main()
