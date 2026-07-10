import argparse
import pathlib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 12,
    'font.family': 'sans-serif',
    'text.usetex': False,
})

def load_reports(root: pathlib.Path, checkpoint: str):
    chk_dir = root / checkpoint
    entropy = pd.read_csv(chk_dir / 'entropy_report.csv')
    occupancy = pd.read_csv(chk_dir / 'occupancy_report.csv')
    suppression = pd.read_csv(chk_dir / 'suppression_report.csv')
    adj = pd.read_csv(chk_dir / 'adjacent_confusion_report.csv')
    return entropy, occupancy, suppression, adj

def plot_entropy(root, checkpoints, out_dir):
    values = []
    for cp in checkpoints:
        entropy, _, _, _ = load_reports(root, cp)
        values.append(entropy['global_entropy'].iloc[0])
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(checkpoints, values, marker='o', linestyle='-')
    ax.axhline(y=0.56, color='r', linestyle='--', label='Baseline')
    ax.set_xlabel('Checkpoint')
    ax.set_ylabel('Global Entropy')
    ax.set_title('Entropy Evolution')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'entropy_evolution.png')

def plot_occupancy(root, checkpoints, out_dir):
    fig, ax = plt.subplots(figsize=(6,4))
    width = 0.2
    indices = range(len(checkpoints))
    for i, quad in enumerate(['q0_pct','q1_pct','q2_pct','q3_pct']):
        vals = []
        for cp in checkpoints:
            _, occ, _, _ = load_reports(root, cp)
            vals.append(occ[quad].iloc[0])
        ax.bar([x + i*width for x in indices], vals, width, label=quad.upper())
    ax.set_xlabel('Checkpoint')
    ax.set_ylabel('Quadrant %')
    ax.set_title('Occupancy Heatmap (Bar representation)')
    ax.set_xticks([x + 1.5*width for x in indices])
    ax.set_xticklabels(checkpoints)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'occupancy_heatmap.png')

def plot_suppression(root, checkpoints, out_dir):
    fig, ax = plt.subplots(figsize=(6,4))
    width = 0.35
    indices = range(len(checkpoints))
    sup_vals = []
    rec_vals = []
    for cp in checkpoints:
        _, _, sup, _ = load_reports(root, cp)
        sup_vals.append(sup['storm_suppression_rate'].iloc[0])
        rec_vals.append(sup['recovered_positive_rate'].iloc[0])
    ax.bar([x - width/2 for x in indices], sup_vals, width, label='Storm Suppression')
    ax.bar([x + width/2 for x in indices], rec_vals, width, label='Recovered Positives')
    ax.set_xlabel('Checkpoint')
    ax.set_ylabel('Rate')
    ax.set_title('Storm Suppression Comparison')
    ax.set_xticks(indices)
    ax.set_xticklabels(checkpoints)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'suppression_comparison.png')

def plot_adjacent_confusion(root, checkpoints, out_dir):
    fig, ax = plt.subplots(figsize=(6,4))
    vals = []
    for cp in checkpoints:
        _, _, _, adj = load_reports(root, cp)
        match = adj.loc[adj['Metric'] == 'AdjacentConfusionCount', 'Value']
        vals.append(match.iloc[0] if not match.empty else 0)
    ax.bar(checkpoints, vals, color='steelblue')
    ax.set_xlabel('Checkpoint')
    ax.set_ylabel('Adjacency Count')
    ax.set_title('Adjacent Confusion Heatmap (Bar)')
    fig.tight_layout()
    fig.savefig(out_dir / 'adjacent_confusion_heatmap.png')

def plot_recovery_trend(ranking_path, out_dir):
    df = pd.read_csv(ranking_path)
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(df['Checkpoint'], df['RecoveryScore'], marker='o')
    ax.set_xlabel('Checkpoint')
    ax.set_ylabel('Recovery Score')
    ax.set_title('Recovery Trend (Composite Score)')
    fig.tight_layout()
    fig.savefig(out_dir / 'recovery_trend_plot.png')

def main():
    parser = argparse.ArgumentParser(description='Generate publication‑grade figures')
    parser.add_argument('--output_dir', type=str, required=True, help='Root folder with checkpoint CSVs')
    parser.add_argument('--ranking', type=str, required=True, help='Path to ranking_report.csv')
    parser.add_argument('--fig_dir', type=str, default='figures', help='Directory to store generated PNGs')
    args = parser.parse_args()

    root = pathlib.Path(args.output_dir)
    fig_dir = pathlib.Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Gather only checkpoints that contain all required CSV reports
    all_checkpoints = [p.name for p in root.iterdir() if p.is_dir()]
    valid_checkpoints = []
    for cp in all_checkpoints:
        chk_dir = root / cp
        if (chk_dir / 'entropy_report.csv').exists() and \
           (chk_dir / 'occupancy_report.csv').exists() and \
           (chk_dir / 'suppression_report.csv').exists() and \
           (chk_dir / 'adjacent_confusion_report.csv').exists():
            valid_checkpoints.append(cp)
    checkpoints = sorted(valid_checkpoints)

    plot_entropy(root, checkpoints, fig_dir)
    plot_occupancy(root, checkpoints, fig_dir)
    plot_suppression(root, checkpoints, fig_dir)
    plot_adjacent_confusion(root, checkpoints, fig_dir)
    # Sigma evolution placeholder
    fig, ax = plt.subplots(figsize=(6,4))
    ax.text(0.5,0.5,'Sigma evolution not applicable (model frozen)',
            ha='center', va='center', fontsize=12, color='gray')
    ax.set_axis_off()
    fig.savefig(fig_dir / 'sigma_evolution.png')
    plot_recovery_trend(args.ranking, fig_dir)

if __name__ == '__main__':
    main()
