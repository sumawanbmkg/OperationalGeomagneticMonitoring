import torch
import numpy as np

def compute_quadrant_entropy(pred_azimuth, target_azimuth=None):
    """Compute Shannon entropy of predicted azimuth quadrants.

    Args:
        pred_azimuth (Tensor): Tensor of shape [B, 2] containing [sin, cos] components.
        target_azimuth (Tensor, optional): Ignored in this simple implementation; kept for compatibility.

    Returns:
        float: Entropy in bits (0 if input is malformed).
    """
    if pred_azimuth.ndim != 2 or pred_azimuth.shape[-1] != 2:
        return 0.0

    # Convert sin/cos to angle in degrees (0‑360)
    sin_v = pred_azimuth[:, 0]
    cos_v = pred_azimuth[:, 1]
    theta = torch.atan2(sin_v, cos_v)
    deg = (torch.rad2deg(theta) + 360.0) % 360.0

    # Determine quadrant index (0‑3)
    quadrants = torch.div(deg, 90.0, rounding_mode='floor').long()
    counts = torch.bincount(quadrants, minlength=4).float()
    probs = counts / (counts.sum() + 1e-8)
    probs = probs[probs > 0]
    entropy = -(probs * torch.log2(probs)).sum()
    return float(entropy.item())
