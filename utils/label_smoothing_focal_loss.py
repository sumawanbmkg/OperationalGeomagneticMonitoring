import torch
import torch.nn as nn
import torch.nn.functional as F

class LabelSmoothingFocalLoss(nn.Module):
    """Label‑smoothing + focal loss for binary classification.

    Parameters
    ----------
    gamma: float, focusing parameter (default 2.0)
    alpha: float, balancing factor for the positive class (default 0.25)
    smoothing: float, label‑smoothing epsilon (default 0.1)
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, smoothing: float = 0.1):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.smoothing = smoothing
        self.epsilon = smoothing
        self.num_classes = 2  # binary

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss.

        logits: raw model outputs (B, 1) or (B, 2). If (B, 1) we treat as positive logit.
        targets: integer class labels (0 or 1).
        """
        # Ensure logits shape (B, 2)
        if logits.shape[-1] == 1:
            # expand to two‑class logits by adding negative logit
            neg = -logits
            logits = torch.cat([neg, logits], dim=1)
        # One‑hot encode targets
        one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
        # Apply label smoothing
        smoothed = (1 - self.epsilon) * one_hot + self.epsilon / self.num_classes
        # Log‑softmax for numerical stability
        log_prob = F.log_softmax(logits, dim=1)
        prob = torch.exp(log_prob)
        # Focal weighting
        focal_weight = self.alpha * (1 - prob) ** self.gamma
        # Compute loss per class then sum over classes
        loss = -focal_weight * smoothed * log_prob
        loss = loss.sum(dim=1).mean()
        return loss

# Example usage
# criterion = LabelSmoothingFocalLoss(gamma=2.0, alpha=0.25, smoothing=0.1)
# loss = criterion(model_outputs, labels)
