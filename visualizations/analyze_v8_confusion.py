import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
output_txt_path = r'd:/multi/scalogramv3/visualizations/v8_confusion_matrices.txt'
# Output heatmaps (saved in artifact directory for easy embedding)
artifact_dir = r'C:/Users/Admin/.gemini/antigravity/brain/c0393b41-c317-461d-979b-49ce94a12af8'
stage1_heatmap_path = os.path.join(artifact_dir, 'v8_stage1_heatmap.png')
stage3_heatmap_path = os.path.join(artifact_dir, 'v8_stage3_heatmap.png')
summary_path = os.path.join(artifact_dir, 'v8_confusion_diagnostic_summary.txt')

def parse_stage1(text):
    # Expected lines like "TN: 50  |  FP: 1" and "FN: 97  |  TP: 2"
    tn_fp = re.search(r'TN:\s*(\d+)\s*\|\s*FP:\s*(\d+)', text)
    fn_tp = re.search(r'FN:\s*(\d+)\s*\|\s*TP:\s*(\d+)', text)
    if not tn_fp or not fn_tp:
        raise ValueError('Stage1 confusion matrix format not recognized')
    tn, fp = map(int, tn_fp.groups())
    fn, tp = map(int, fn_tp.groups())
    return np.array([[tn, fp], [fn, tp]])

def parse_stage3(text):
    # Find the block starting with "=== STAGE 3" and then a pandas‑style table
    block_match = re.search(r'=== STAGE 3.*?\n((?:.+\n)+?)\n', text, re.DOTALL)
    if not block_match:
        raise ValueError('Stage3 block not found')
    table_str = block_match.group(1)
    # Split lines, first line has column headers prefixed by spaces
    lines = [ln.rstrip() for ln in table_str.strip().split('\n') if ln.strip()]
    # Header line may be like "        Pred_U  Pred_T  Pred_S  Pred_B"
    header = re.split(r'\s+', lines[0].strip())
    # Remaining lines start with row label like "True_U       1       0       0       1"
    data = []
    row_labels = []
    for ln in lines[1:]:
        parts = re.split(r'\s+', ln.strip())
        row_labels.append(parts[0])
        data.append(list(map(int, parts[1:])))
    cm = np.array(data)
    return cm, row_labels, header

def plot_heatmap(cm, row_labels, col_labels, title, out_path):
    plt.figure(figsize=(6,5))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                     xticklabels=col_labels, yticklabels=row_labels)
    ax.set_xlabel('Predicted Quadrant')
    ax.set_ylabel('True Quadrant')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_stage1(cm, out_path):
    # Simple 2x2 heatmap with labels
    labels = ['TN', 'FP', 'FN', 'TP']
    # Re‑order to 2x2 matrix layout
    matrix = np.array([[cm[0,0], cm[0,1]], [cm[1,0], cm[1,1]]])
    plt.figure(figsize=(4,3))
    ax = sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues',
                     xticklabels=['Neg','Pos'], yticklabels=['Neg','Pos'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Stage‑1 Binary Confusion')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def diagnostic_summary(stage1_cm, stage3_cm, row_labels, col_labels):
    tn, fp = stage1_cm[0,0], stage1_cm[0,1]
    fn, tp = stage1_cm[1,0], stage1_cm[1,1]
    total = tn+fp+fn+tp
    recall = tp/(tp+fn) if (tp+fn) > 0 else 0.0
    precision = tp/(tp+fp) if (tp+fp) > 0 else 0.0
    # Stage‑3 analysis
    dominant_pred = np.unravel_index(stage3_cm.argmax(), stage3_cm.shape)
    dominant_true = np.unravel_index(stage3_cm.max(axis=1).argmax(), stage3_cm.shape)
    # adjacency check – count off‑diagonal but adjacent (e.g., U↔T, T↔S, S↔B, B↔U)
    adj_pairs = [(0,1),(1,2),(2,3),(3,0)]
    adj_errors = 0
    for i,j in adj_pairs:
        adj_errors += stage3_cm[i,j] + stage3_cm[j,i]
    # total errors (non‑diagonal)
    total_errors = stage3_cm.sum() - np.trace(stage3_cm)
    summary_lines = []
    summary_lines.append('=== Stage‑1 Binary Confusion Summary ===')
    summary_lines.append(f'TN={tn}, FP={fp}, FN={fn}, TP={tp} (total {total})')
    summary_lines.append(f'Recall={recall:.3f}, Precision={precision:.3f}')
    if tp == 0 and fn > 0:
        summary_lines.append('>>> Recall collapse detected (no true positives).')
    if fp > (tn/2):
        summary_lines.append('>>> High false‑positive rate – possible storm confusion.')
    summary_lines.append('\n=== Stage‑3 Azimuth Quadrant Summary ===')
    summary_lines.append('Quadrant order: U,T,S,B')
    summary_lines.append('Confusion matrix (rows true, cols pred):')
    summary_lines.append(str(stage3_cm))
    summary_lines.append(f'Dominant prediction: {col_labels[dominant_pred[1]]} for true {row_labels[dominant_pred[0]]}')
    summary_lines.append(f'Adjacency errors (next‑door quadrants): {adj_errors}')
    summary_lines.append(f'Total off‑diagonal errors: {total_errors}')
    if adj_errors == total_errors:
        summary_lines.append('>>> Errors are mostly adjacent – geometry reasoning emerging.')
    else:
        summary_lines.append('>>> Many non‑adjacent errors – possible directional collapse.')
    return '\n'.join(summary_lines)

def main():
    if not os.path.exists(output_txt_path):
        raise FileNotFoundError(f'Cannot find {output_txt_path}')
    with open(output_txt_path, 'r', encoding='utf-8') as f:
        txt = f.read()
    # Parse matrices
    stage1_cm = parse_stage1(txt)
    stage3_cm, row_labels, col_labels = parse_stage3(txt)
    # Plot heatmaps
    plot_stage1(stage1_cm, stage1_heatmap_path)
    plot_heatmap(stage3_cm, row_labels, col_labels, 'Stage‑3 Azimuth Quadrant Confusion', stage3_heatmap_path)
    # Write diagnostic summary
    summary = diagnostic_summary(stage1_cm, stage3_cm, row_labels, col_labels)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)
    # Print summary for console feedback
    print('=== Diagnostic Summary ===')
    print(summary)
    print('\nHeatmaps saved to:')
    print(stage1_heatmap_path)
    print(stage3_heatmap_path)

if __name__ == '__main__':
    main()
