import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader
from V3_Model import MultiTaskScalogramV3
from V3_HDF5_DataLoader import create_v3_dataloaders

def calculate_ece(probs, labels, n_bins=10):
    """
    Calculates the Expected Calibration Error (ECE).
    probs: (N, 2) - softmax probabilities
    labels: (N,) - ground truth labels
    """
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(1)

    # Only consider the confidence of the predicted class
    confidences = torch.max(probs, dim=1)[0]
    predictions = torch.argmax(probs, dim=1)
    accuracies = (predictions == labels).float()

    for bin_low, bin_high in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        # Mask for samples falling into this bin
        in_bin = (confidences >= bin_low) & (confidences < bin_high)
        prop_in_bin = in_bin.float().mean()

        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += prop_in_bin * torch.abs(avg_confidence_in_bin - accuracy_in_bin)

    return ece.item()

def plot_reliability_diagram(probs, labels, n_bins=10):
    """
    Plots Accuracy vs Confidence.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_accs = []
    bin_confs = []

    confidences = torch.max(probs, dim=1)[0].numpy()
    predictions = torch.argmax(probs, dim=1).numpy()
    labels_np = labels.numpy()
    accuracies = (predictions == labels_np).astype(float)

    for bin_low, bin_high in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences >= bin_low) & (confidences < bin_high)
        if np.any(in_bin):
            bin_accs.append(np.mean(accuracies[in_bin]))
            bin_confs.append(np.mean(confidences[in_bin]))

    plt.figure(figsize=(6, 6))
    plt.plot(bin_confs, bin_accs, 'o-', label='Model')
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
    plt.xlabel('Confidence')
    plt.ylabel('Accuracy')
    plt.title('Reliability Diagram')
    plt.legend()
    plt.grid(True)
    plt.savefig('reliability_diagram.png')
    print("Reliability diagram saved to reliability_diagram.png")

if __name__ == "__main__":
    # Setup
    h5_path = r"d:\multi\scalogramv3\scalogram_v3_cosmic_final.h5"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load Model (Assuming a checkpoint exists from Phase 2)
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    ckpt_path = 'checkpoints/v3_best_fusion_model.pth'
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path))
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print("No checkpoint found, using random weights for smoke test.")

    model.eval()
    _, val_loader = create_v3_dataloaders(h5_path, batch_size=32, num_workers=0)

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for img, cosmic, y_det, y_mag, y_azm in val_loader:
            img, cosmic = img.to(device), cosmic.to(device)
            out_det, _, _, _, _ = model(img, cosmic)

            probs = torch.softmax(out_det, dim=1)
            all_probs.append(probs.cpu())
            all_labels.append(y_det)

    all_probs = torch.cat(all_probs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    ece_val = calculate_ece(all_probs, all_labels)
    print(f"\nExpected Calibration Error (ECE): {ece_val:.4f}")

    plot_reliability_diagram(all_probs, all_labels)
