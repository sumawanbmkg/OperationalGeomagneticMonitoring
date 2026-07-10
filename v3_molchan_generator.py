
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from V3_Model import MultiTaskScalogramV3
from tqdm import tqdm

def calculate_molchan(y_true, y_probs):
    """
    Calculate alarm rate and miss rate for various thresholds.
    """
    # Sort by probability descending
    indices = np.argsort(y_probs)[::-1]
    y_true_sorted = y_true[indices]
    
    total_eq = np.sum(y_true)
    total_samples = len(y_true)
    
    alarm_rates = []
    miss_rates = []
    
    # Threshold sweep
    for i in range(0, total_samples, max(1, total_samples // 100)):
        num_alarms = i
        num_correct = np.sum(y_true_sorted[:i])
        num_missed = total_eq - num_correct
        
        alarm_rate = num_alarms / total_samples
        miss_rate = num_missed / total_eq
        
        alarm_rates.append(alarm_rate)
        miss_rates.append(miss_rate)
        
    return np.array(alarm_rates), np.array(miss_rates)

def generate_molchan_diagram():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    ckpt_path = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic_final.h5"
    y_true = []
    y_probs = []

    with h5py.File(h5_path, 'r') as f:
        if 'val' in f:
            grp = f['val']
            N = len(grp['label_event'])
            # Take a substantial subset for calculation
            subset_size = min(N, 300)
            indices = np.random.choice(N, subset_size, replace=False)
            
            for idx in tqdm(indices, desc="Gleaning model scores"):
                img = torch.from_numpy(grp['tensors'][idx]).float().unsqueeze(0).to(device)
                cosmic = torch.from_numpy(grp['cosmic_features'][idx]).float().unsqueeze(0).to(device)
                label = grp['label_event'][idx]
                
                with torch.no_grad():
                    out_det, _, _ = model(img, cosmic)
                    prob = torch.softmax(out_det, dim=1)[0, 1].item()
                    
                y_true.append(label)
                y_probs.append(prob)

    y_true = np.array(y_true)
    y_probs = np.array(y_probs)
    
    alarm_rates, miss_rates = calculate_molchan(y_true, y_probs)
    
    # Plotting
    plt.figure(figsize=(8, 8), dpi=300)
    plt.plot([0, 1], [1, 0], 'k--', label='Random Chance (Poisson)')
    plt.plot(alarm_rates, miss_rates, 'r-', linewidth=2, label='ScalogramV3 (CNN-BiGRU)')
    
    plt.fill_between(alarm_rates, miss_rates, [1-ar for ar in alarm_rates], color='red', alpha=0.1, label='Model Gain')
    
    plt.title("Molchan Error Diagram: Validation Performance", fontsize=14, fontweight='bold')
    plt.xlabel("Alarm Rate (Fraction of Time/Space)", fontsize=12)
    plt.ylabel("Miss Rate (Fraction of Unpredicted Earthquakes)", fontsize=12)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    
    save_path = r"d:\multi\scalogramv3\disertasi3\plots\v3_molchan_diagram.png"
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    generate_molchan_diagram()
