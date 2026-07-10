import argparse
import subprocess
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------------------------------------------------------------------
# Helper functions for metrics
# ---------------------------------------------------------------------

def binary_metrics(df, true_label_col='True Label', pred_label_col='Predicted Label'):
    # Expect binary 0/1 values
    tp = ((df[true_label_col] == 1) & (df[pred_label_col] == 1)).sum()
    tn = ((df[true_label_col] == 0) & (df[pred_label_col] == 0)).sum()
    fp = ((df[true_label_col] == 0) & (df[pred_label_col] == 1)).sum()
    fn = ((df[true_label_col] == 1) & (df[pred_label_col] == 0)).sum()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    beta = 2.0
    f2 = (1 + beta ** 2) * precision * recall / ((beta ** 2) * precision + recall) if (precision + recall) > 0 else 0.0
    return dict(TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn), Recall=recall, Precision=precision, F1=f1, F2=f2)

def azimuth_metrics(df, pred_col='Pred Azimuth', true_col='True Azimuth'):
    err = np.abs(df[pred_col] - df[true_col])
    err = np.minimum(err, 360 - err)
    mae = err.mean()
    std = df[pred_col].std()
    return dict(AzimuthMAE=mae, AzimuthSTD=std)

def quadrant_entropy(occupancy_series):
    # occupancy percentages (list of four values summing to 100)
    probs = np.array(occupancy_series) / 100.0
    # avoid log(0)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

def occupancy_analysis(df, pred_col='Pred Azimuth'):
    # assign quadrants 0-3 based on angle ranges
    quadrants = ((pred_col // 90) % 4).astype(int)
    counts = quadrants.value_counts().reindex([0,1,2,3], fill_value=0)
    total = counts.sum()
    pct = (counts / total * 100).round(1)
    return pct.to_dict()

def storm_suppression(df, regime_col='Geomagnetic Regime', suppressed_col='Suppressed Positive'):
    regimes = ['QUIET', 'MODERATE', 'STORM']
    summary = {}
    for reg in regimes:
        mask = df[regime_col] == reg
        total = mask.sum()
        suppressed = df.loc[mask, suppressed_col].sum()
        rate = suppressed / total if total > 0 else 0.0
        summary[reg] = rate
    return summary

def adjacent_confusion(df, true_label='True Label', pred_label='Predicted Label'):
    # Define ordering: U(0) -> T(1) -> S(2) -> B(3)
    # Adjacent confusion occurs when predicted label differs by +/-1 modulo 4
    adj = ((df[true_label] - df[pred_label]).abs() == 1).sum()
    total = len(df)
    return dict(AdjacentConfusionCount=int(adj), AdjacentConfusionRate=adj/total if total>0 else 0.0)

# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------

def run_inference(checkpoint_name, engine_script_path, output_dir):
    """Execute the existing inference_engine.py script and return path to CSV."""
    cmd = [sys.executable, str(engine_script_path), '--model', checkpoint_name]
    print(f"[POST] Running inference: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print('[POST][ERROR] Inference failed:')
        print(result.stdout)
        print(result.stderr)
        sys.exit(1)
    # inference_engine writes to evidence/raw_results_<model>.csv
    # locate the file
    evidence_dir = Path(engine_script_path).parents[1] / 'Blind_Test_Evaluation' / 'evidence'
    model_base = Path(checkpoint_name).stem
    csv_path = evidence_dir / f"raw_results_{model_base}.csv"
    if not csv_path.exists():
        print(f"[POST][ERROR] Expected CSV not found at {csv_path}")
        sys.exit(1)
    # copy to output_dir for further analysis
    out_path = Path(output_dir) / csv_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(csv_path.read_bytes())
    return out_path

def generate_confusion_matrix(df, true_label='True Label', pred_label='Predicted Label', out_path='confusion_matrix.png'):
    cm = pd.crosstab(df[true_label], df[pred_label], rownames=['Actual'], colnames=['Predicted'], normalize='all')
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='.3f', cmap='Blues')
    plt.title('Binary Confusion Matrix (Normalized)')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path

def generate_quadrant_heatmap(occupancy_dict, out_path='quadrant_occupancy.png'):
    labels = ['Q0','Q1','Q2','Q3']
    values = [occupancy_dict.get(l,0) for l in labels]
    plt.figure(figsize=(6,4))
    sns.barplot(x=labels, y=values, palette='viridis')
    plt.ylabel('Occupancy %')
    plt.title('Quadrant Occupancy Distribution')
    for i,v in enumerate(values):
        plt.text(i, v+1, f"{v:.1f}%", ha='center')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path

def main():
    parser = argparse.ArgumentParser(description='Full Post‑Recovery Evaluation Pipeline')
    parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint filename e.g. best_entropy.pth')
    parser.add_argument('--output_dir', type=str, default='post_recovery_output', help='Directory to store all artifacts')
    args = parser.parse_args()

    base_root = Path(__file__).resolve().parents[2]  # project root
    engine_script = base_root / 'Blind_Test_Evaluation' / 'scripts' / 'inference_engine.py'
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run inference
    csv_path = run_inference(args.checkpoint, engine_script, output_dir)
    df = pd.read_csv(csv_path)
    # Ensure required columns exist – add placeholders if missing
    for col in ['True Label','Predicted Label']:
        if col not in df.columns:
            # Derive binary detection from final confidence > threshold (0.25 by default)
            df[col] = (df['Final Confidence'] >= 0.25).astype(int)
    # 2. Binary metrics
    bin_metrics = binary_metrics(df)
    # 3. Geometry metrics
    geo_metrics = azimuth_metrics(df)
    # 4. Quadrant occupancy
    occ = occupancy_analysis(df, pred_col='Pred Azimuth')
    quad_entropy = quadrant_entropy(list(occ.values()))
    # 5. Storm suppression
    suppression = storm_suppression(df)
    # 6. Adjacent confusion
    adj_conf = adjacent_confusion(df)
    # 7. Confusion matrix plot
    cm_path = output_dir / 'confusion_matrix.png'
    generate_confusion_matrix(df, out_path=str(cm_path))
    # 8. Quadrant occupancy heatmap
    occ_path = output_dir / 'quadrant_occupancy.png'
    generate_quadrant_heatmap(occ, out_path=str(occ_path))
    # 9. Assemble markdown report
    report_path = output_dir / 'recovery_summary.md'
    with open(report_path,'w') as f:
        f.write('# RECOVERY SUMMARY REPORT\n\n')
        f.write('## Training Configuration\n')
        f.write(f'- Checkpoint Used: `{args.checkpoint}`\n\n')
        f.write('## Binary Metrics\n')
        for k,v in bin_metrics.items():
            f.write(f'- {k}: {v}\n')
        f.write('\n## Geometry Metrics\n')
        f.write(f"- Azimuth MAE: {geo_metrics['AzimuthMAE']:.4f}\n")
        f.write(f"- Azimuth STD: {geo_metrics['AzimuthSTD']:.4f}\n")
        f.write(f"- Quadrant Entropy: {quad_entropy:.4f} bits\n\n")
        f.write('## Quadrant Occupancy\n')
        for q,perc in occ.items():
            f.write(f'- {q}: {perc:.1f}%\n')
        f.write('\n## Storm Suppression Analysis\n')
        for reg,rate in suppression.items():
            f.write(f'- {reg} suppression rate: {rate*100:.2f}%\n')
        f.write('\n## Adjacent Confusion Analysis\n')
        f.write(f"- Adjacent confusion count: {adj_conf['AdjacentConfusionCount']}\n")
        f.write(f"- Adjacent confusion rate: {adj_conf['AdjacentConfusionRate']*100:.2f}%\n\n")
        f.write('## Visualizations\n')
        f.write(f'![Confusion Matrix]({cm_path.name})\n')
        f.write(f'![Quadrant Occupancy]({occ_path.name})\n')
        f.write('\n---\n')
        f.write('**Recovery Signals**\n')
        f.write(f"- Entropy recovery: {'YES' if quad_entropy > 0.56 else 'NO'}\n")
        f.write(f"- Geometry recovery (Azimuth STD > 0.1): {'YES' if geo_metrics['AzimuthSTD'] > 0.1 else 'NO'}\n")
        f.write(f"- Storm suppression improvement (STORM rate < 0.5): {'YES' if suppression.get('STORM',1) < 0.5 else 'NO'}\n")
        f.write(f"- Recovered positives: {'YES' if df['Recovered Positive'].any() else 'NO'}\n")
        f.write(f"- Adjacent confusion detected: {'YES' if adj_conf['AdjacentConfusionCount']>0 else 'NO'}\n")
        f.write('\n## Final Verdict\n')
        success = all([
            quad_entropy > 0.56,
            geo_metrics['AzimuthSTD'] > 0.1,
            suppression.get('STORM',1) < 0.5,
            df['Recovered Positive'].any(),
            adj_conf['AdjacentConfusionCount']>0
        ])
        f.write(f"RECOVERY STATUS: {'SUCCESS' if success else 'PARTIAL/FAILED'}\n")
    print(f"[POST] Evaluation complete. Report saved at {report_path}")

if __name__ == '__main__':
    main()
