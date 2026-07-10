import torch
import torch.nn as nn
import torch.nn.functional as F

class SmoothCircularAzimuthLoss(nn.Module):
    """Geodesic distance on the unit circle.
    loss = sqrt(2 * (1 - cos_sim) + eps)
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Ensure unit norm with small epsilon for FP16 safety
        pred = F.normalize(pred + 1e-6, dim=-1)
        target = F.normalize(target + 1e-6, dim=-1)
        cos_sim = F.cosine_similarity(pred, target, dim=-1)  # (B,)
        loss = torch.sqrt(2 * (1 - cos_sim) + self.eps)
        return loss.mean()
