import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
visual_dir = Path(__file__).resolve().parent

# Paths
output_txt = r"d:/multi/scalogramv3/visualizations/v8_confusion_matrices.txt"
heatmap_dir = visual_dir / 'heatmaps'

# Ensure output directory exists
os.makedirs(heatmap_dir, exist_ok=True)

# Helper to parse confusion matrix sections from the txt file
def parse_stage1(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    match = re.search(r"STAGE 1 \(Binary\) CONFUSION MATRIX.*?(TN:\s*(\d+)\s*\|\s*FP:\s*(\d+)).*?(FN:\s*(\d+)\s*\|\s*TP:\s*(\d+))", content, re.DOTALL)
    if not match:
        raise ValueError("Stage 1 block not found or format incorrect")
    
    tn = int(match.group(2))
    fp = int(match.group(3))
    fn = int(match.group(5))
    tp = int(match.group(6))
    
    return np.array([[tn, fp], [fn, tp]])

def parse_stage3(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    # Find stage3 block start
    start = None
    for i, line in enumerate(lines):
        if "STAGE 3 (Azimuth Quadrant) CONFUSION MATRIX" in line:
            start = i
            break
    if start is None:
        raise ValueError("Stage 3 block not found")
    # The header line after blank line contains column labels
    header = lines[start + 2].strip().split()
    cols = header[1:]  # skip leading empty cell
    data = []
    for row_line in lines[start + 3:start + 7]:
        parts = row_line.strip().split()
        data.append([int(v) for v in parts[1:]])
    cm = np.array(data)
    row_labels = [r.split('_')[1] for r in header[0].split()]  # Not needed; we'll set manually
    return cm, cols

# Plot heatmap function
def plot_heatmap(cm, xticklabels, yticklabels, title, fmt="d", cmap="Blues", output_path=None):
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap, xticklabels=xticklabels, yticklabels=yticklabels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
    plt.close()

# Main execution
if __name__ == "__main__":
    stage1_cm = parse_stage1(output_txt)
    # Normalized percentages for stage1
    stage1_norm = (stage1_cm / stage1_cm.sum()) * 100
    plot_heatmap(stage1_cm, ['Neg', 'Pos'], ['Neg', 'Pos'], "Stage 1 Binary Confusion Matrix (Counts)", fmt="d", output_path=os.path.join(heatmap_dir, "v8_stage1_counts.png"))
    plot_heatmap(stage1_norm, ['Neg', 'Pos'], ['Neg', 'Pos'], "Stage 1 Binary Confusion Matrix (% )", fmt=".1f", output_path=os.path.join(heatmap_dir, "v8_stage1_percent.png"))

    stage3_cm, quad_labels = parse_stage3(output_txt)
    # Normalized percentages per true class
    stage3_norm = (stage3_cm / stage3_cm.sum(axis=1, keepdims=True)) * 100
    plot_heatmap(stage3_cm, quad_labels, quad_labels, "Stage 3 Azimuth Quadrant Confusion (Counts)", fmt="d", output_path=os.path.join(heatmap_dir, "v8_stage3_counts.png"))
    plot_heatmap(stage3_norm, quad_labels, quad_labels, "Stage 3 Azimuth Quadrant Confusion (% )", fmt=".1f", output_path=os.path.join(heatmap_dir, "v8_stage3_percent.png"))
