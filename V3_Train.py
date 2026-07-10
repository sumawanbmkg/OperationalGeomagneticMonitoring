print(">>> V3_Train.py: Module Loading...")
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import sys
from tqdm import tqdm
from pathlib import Path
import argparse
from torch.utils.tensorboard import SummaryWriter
import csv
import numpy as np

# Local Imports
from V3_Model import MultiTaskScalogramV3, freeze_backbone
from utils.azimuth_utils import azimuth_vector_to_deg
from utils.uncertainty_loss import UncertaintyWeightedLoss
from V3_HDF5_DataLoader import create_v3_dataloaders
from utils.circular_azimuth_loss import SmoothCircularAzimuthLoss
from scalogramv4.models.V4_PINN_Loss import HierarchicalMultiTaskLoss

# ---------------------------------------------------------
# 1. Specialized Loss Functions
# ---------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss()

    def forward(self, inputs, targets):
        log_pt = -self.ce(inputs, targets)
        pt = torch.exp(log_pt)
        loss = -self.alpha * (1 - pt) ** self.gamma * log_pt
        return loss

class VonMisesLoss(nn.Module):
    """Circular Regression Loss for Azimuth."""
    def __init__(self, kappa=1.0):
        super(VonMisesLoss, self).__init__()
        self.kappa = kappa

    def forward(self, pred, target_rad):
        # pred: [sin, cos]
        # target_rad: scalar radian
        pred_sin = pred[:, 0]
        pred_cos = pred[:, 1]

        target_sin = torch.sin(target_rad)
        target_cos = torch.cos(target_rad)

        # Mean Square Error on [sin, cos] space
        loss_sin = (pred_sin - target_sin) ** 2
        loss_cos = (pred_cos - target_cos) ** 2
        return torch.mean(loss_sin + loss_cos)

# ---------------------------------------------------------
# 2. Training Routine
# ---------------------------------------------------------
def train_v3(data_h5, epochs=15, batch_size=32, lr=1e-4, log_dir='logs', snapshot_dir='logs/latent_snapshots', collapse_thresh=0.01, collapse_patience=3, use_uncertainty_loss=True, clamp_sigma=True, sigma_min=-5.0, sigma_max=5.0, freeze_backbone_flag=False, mask_prob=0.12):
    # Freeze schedule configuration (Stage 1: epochs 0-9, Stage 2: 10-24, Stage 3: 25+)
    stage1_end = 9
    stage2_end = 24
    writer = SummaryWriter(log_dir=log_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"ScalogramV3: Training on {device}")

    # Model
    print("Loading ScalogramV3 Model...")
    model = MultiTaskScalogramV3(pretrained=False).to(device)
    # Stage 1: freeze efficientnet backbone except stem (only if requested)
    if freeze_backbone_flag:
        freeze_backbone(model, freeze_all=True, unfreeze_stem=True, unfreeze_last_n=0)
    else:
        print('=== Backbone freezing skipped per CLI flag ===')
    # Instantiate uncertainty loss if enabled
    if use_uncertainty_loss:
        uncertainty_loss = UncertaintyWeightedLoss(clamp_sigma=clamp_sigma, sigma_min=sigma_min, sigma_max=sigma_max)
    else:
        uncertainty_loss = None
    # Circular azimuth loss (always active for recovery)
    azimuth_loss = SmoothCircularAzimuthLoss()

    # Data
    print(f"Opening HDF5 Dataset: {data_h5}")
    train_loader, val_loader = create_v3_dataloaders(data_h5, batch_size=batch_size, num_workers=0)
    print(f"Ready. Total Train Batches: {len(train_loader)}")

    # Optimizer & Scheduler
    if use_uncertainty_loss and uncertainty_loss is not None:
        optimizer = optim.AdamW(list(model.parameters()) + list(uncertainty_loss.parameters()), lr=lr, weight_decay=1e-3)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    # Note: optimizer is kept across freeze schedule changes
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # Losses
    # We now use HierarchicalMultiTaskLoss from V4 for the physics-informed constraint
    # The lambdas are [det, mag, azm, phys]
    criterion_hier = HierarchicalMultiTaskLoss(lambdas=[1.0, 0.5, 0.2, 0.5]).to(device)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        # Adjust freeze schedule at epoch boundaries
        if epoch == stage1_end + 1 and freeze_backbone_flag:
            # Stage 2: unfreeze last EfficientNet block (keep stem frozen)
            freeze_backbone(model, freeze_all=True, unfreeze_stem=True, unfreeze_last_n=1)
            print('=== Stage 2: Unfrozen last EfficientNet block ===')
        if epoch == stage2_end + 1 and freeze_backbone_flag:
            # Stage 3: unfreeze entire backbone
            freeze_backbone(model, freeze_all=False)
            print('=== Stage 3: Full backbone unfrozen ===')
        model.train()
        train_loss = 0
        print(f"\n>>> Starting Epoch {epoch+1}/{epochs}")

        for i, (img, cosmic, y_det, y_mag, y_azm) in enumerate(train_loader):
            img = img.to(device)
            cosmic = cosmic.to(device)
            y_det = y_det.long().to(device)
            y_mag = y_mag.long().to(device)
            y_azm = y_azm.to(device)

            optimizer.zero_grad()

            # Forward
            # V3 now returns (out_det, out_mag, out_azm, reg_score, att_weights)
            out_det, out_mag, out_azm, reg_score, att_weights = model(img, cosmic)

            # Prepare targets for Hierarchical Loss
            # targets = {'det': y_det, 'mag': y_mag, 'azm': y_azm, 'epc_coords': None}
            # Note: y_azm is assumed to be in [sin, cos] for V4 compatibility.
            # If it's radians, it needs conversion.

            # For V3 training stability, we can either use the HierarchicalLoss or
            # the custom manual weighted sum. To fully port V4 physics, we use:

            outputs = {
                'stage1_det': out_det,
                'stage2_mag': out_mag.max(dim=1)[0].unsqueeze(1), # Proxy mag as max logit
                'stage3_azm': out_azm,
                'regional_score': reg_score,
                'attention': att_weights
            }
            targets = {
                'det': y_det,
                'mag': y_mag.float(),
                'azm': y_azm # Assume y_azm is provided as [sin, cos] vectors
            }

            # We use a dummy adj_matrix (identity) for V3 as it is single-station per sample
            adj_dummy = torch.eye(8, device=device)

            if use_uncertainty_loss:
                # Individual task losses
                loss_cls = FocalLoss()(out_det, y_det)
                loss_mag = nn.MSELoss()(out_mag.max(dim=1)[0].unsqueeze(1), y_mag.float())
                loss_azm = azimuth_loss(out_azm, y_azm)
                loss_out = uncertainty_loss(loss_cls, loss_mag, loss_azm)
                total_loss = loss_out['total_loss']
                # Log raw and weighted losses per step
                writer.add_scalar('Loss/raw_cls', loss_cls.item(), global_step := epoch * len(train_loader) + i)
                writer.add_scalar('Loss/raw_mag', loss_mag.item(), global_step)
                writer.add_scalar('Loss/raw_azm', loss_azm.item(), global_step)
                writer.add_scalar('Loss/weighted_cls', loss_out['weighted_cls'].item(), global_step)
                writer.add_scalar('Loss/weighted_mag', loss_out['weighted_mag'].item(), global_step)
                writer.add_scalar('Loss/weighted_azm', loss_out['weighted_azm'].item(), global_step)
                writer.add_scalar('Uncertainty/sigma_cls', loss_out['sigma_cls'].item(), global_step)
                writer.add_scalar('Uncertainty/sigma_mag', loss_out['sigma_mag'].item(), global_step)
                writer.add_scalar('Uncertainty/sigma_azm', loss_out['sigma_azm'].item(), global_step)
                # Task contribution ratios
                ratio_cls = loss_out['weighted_cls'].item() / total_loss.item()
                ratio_mag = loss_out['weighted_mag'].item() / total_loss.item()
                ratio_azm = loss_out['weighted_azm'].item() / total_loss.item()
                writer.add_scalar('Loss/ratio_cls', ratio_cls, global_step)
                writer.add_scalar('Loss/ratio_mag', ratio_mag, global_step)
                writer.add_scalar('Loss/ratio_azm', ratio_azm, global_step)
            else:
                loss_dict = criterion_hier(outputs, targets, adj_dummy)
                total_loss = loss_dict['total']
                global_step = epoch * len(train_loader) + i
                writer.add_scalar("Loss/Train", total_loss.item(), global_step)

            # Backward
            total_loss.backward()
            # Monitoring prediction norm and azimuth diversity
            pred_norm = torch.norm(out_azm, dim=-1)
            writer.add_scalar('Metric/PredNormMean', pred_norm.mean().item(), global_step)
            writer.add_scalar('Metric/PredNormStd', pred_norm.std().item(), global_step)
            # Azimuth angle std (degrees)
            az_deg = azimuth_vector_to_deg(out_azm)
            writer.add_scalar('Metric/AzimuthSTD', az_deg.std().item(), epoch)
            # Angular entropy
            hist = torch.histc(az_deg, bins=36, min=0.0, max=360.0)
            prob = hist / (hist.sum() + 1e-8)
            entropy = -(prob * torch.log(prob + 1e-8)).sum()
            writer.add_scalar('Metric/AzimuthEntropy', entropy.item(), epoch)
            # Gradient norm for azimuth head
            az_head_norm_sq = 0.0
            for p in model.head_azimuth.parameters():
                if p.grad is not None:
                    az_head_norm_sq += p.grad.detach().norm(2).item() ** 2
            az_head_norm = az_head_norm_sq ** 0.5
            writer.add_scalar('Gradient/AzimuthHeadNorm', az_head_norm, global_step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += total_loss.item()
            
            if i % 10 == 0:
                print(f"  Batch {i}/{len(train_loader)} | Loss: {total_loss.item():.4f}")

        avg_loss = train_loss / len(train_loader)
        print(f"Done. Avg Train Loss: {avg_loss:.5f}")

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for img, cosmic, y_det, y_mag, y_azm in val_loader:
                img, cosmic = img.to(device), cosmic.to(device)
                y_det, y_mag, y_azm = y_det.to(device), y_mag.to(device), y_azm.to(device)

                out_det, out_mag, out_azm, reg_score, att_weights = model(img, cosmic)

                outputs = {
                    'stage1_det': out_det,
                    'stage2_mag': out_mag.max(dim=1)[0].unsqueeze(1),
                    'stage3_azm': out_azm,
                    'regional_score': reg_score,
                    'attention': att_weights
                }
                targets = {
                    'det': y_det.long(),
                    'mag': y_mag.float(),
                    'azm': y_azm
                }

                loss = criterion_hier(outputs, targets, adj_dummy)['total']
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        writer.add_scalar("Loss/Val", avg_val_loss, epoch)
        print(f"Validation Loss: {avg_val_loss:.5f}")
        scheduler.step(avg_val_loss)

        # Save Best Model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs('checkpoints', exist_ok=True)
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'best_val_loss': best_val_loss
            }
            if use_uncertainty_loss and uncertainty_loss is not None:
                checkpoint['uncertainty_loss_state_dict'] = uncertainty_loss.state_dict()
            torch.save(checkpoint, 'checkpoints/v3_best_fusion_model.pth')
            print("Checkpoint Saved!")
    writer.close()

if __name__ == "__main__":
    print(">>> V3_Train.py: Main Entry Point Hit")
    parser = argparse.ArgumentParser(description="ScalogramV3 Training")
    parser.add_argument('--data_path', type=str, default=r"d:\multi\scalogramv3\scalogram_v3_cosmic.h5")
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--freeze_backbone', action='store_true', help='Freeze backbone during training (default: off)')
    parser.add_argument('--mask_prob', type=float, default=0.12, help='Station masking probability (0.05-0.20)')
    args = parser.parse_args()

    print(f">>> Parameters: Batch={args.batch_size}, Epochs={args.epochs}")

    if os.path.exists(args.data_path):
        try:
    train_v3(args.data_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            freeze_backbone_flag=args.freeze_backbone,
            mask_prob=args.mask_prob)
        except Exception as e:
            print(f"QUIT DUE TO ERROR: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"Error: {args.data_path} not found.")
