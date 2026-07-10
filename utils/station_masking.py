import torch
import torch.nn as nn

class StationMasking(nn.Module):
    """Per‑sample station (node) masking for training.

    - Applies attenuation (1.0 for kept stations, 0.1 for dropped).
    - Guarantees at least one station per graph stays active.
    - Supports optional region‑aware masking (metadata‑driven).
    - Returns the masked tensor, a diagnostics dict, and the raw keep_mask (binary) for visualisation.
    """

    def __init__(self,
                 min_drop_ratio: float = 0.05,
                 max_drop_ratio: float = 0.20,
                 region_aware: bool = False,
                 attenuation_dropout: float = 0.1):
        super().__init__()
        self.min_drop = min_drop_ratio
        self.max_drop = max_drop_ratio
        self.region_aware = region_aware
        self.attenuation_dropout = attenuation_dropout
        # RNG is not stored; rely on global torch seed for proper multi‑worker randomness

    def forward(self,
                x: torch.Tensor,
                *,
                training: bool = True,
                min_drop_ratio: float | None = None,
                max_drop_ratio: float | None = None,
                region_ids: torch.Tensor | None = None):
        """Apply masking.

        Args:
            x: Tensor of shape [B, N, C, F, T] (batch of station feature cubes).
            training: Apply mask only when True.
            min_drop_ratio / max_drop_ratio: Optional overrides for the schedule.
            region_ids: Optional 1‑D tensor of length N with region identifiers for region‑aware masking.
        Returns:
            masked_x: Tensor of same shape as ``x`` with attenuation applied.
            diagnostics: dict with ``active_nodes``, ``mask_ratio``, ``keep_mask``.
        """
        if not training:
            B, N = x.shape[:2]
            keep_mask = torch.ones(B, N, device=x.device, dtype=torch.float)
            diagnostics = {
                "active_nodes_mean": float(N),
                "active_nodes_std": 0.0,
                "mask_ratio": 0.0,
                "keep_mask": keep_mask,
            }
            return x, diagnostics

        B, N = x.shape[:2]
        min_drop = min_drop_ratio if min_drop_ratio is not None else self.min_drop
        max_drop = max_drop_ratio if max_drop_ratio is not None else self.max_drop
        drop_ratio = torch.empty(1, device=x.device).uniform_(min_drop, max_drop).item()
        prob = torch.rand(B, N, device=x.device)
        keep_mask = (prob > drop_ratio).float()

        if self.region_aware and region_ids is not None:
            for rid in torch.unique(region_ids):
                idx = (region_ids == rid).nonzero(as_tuple=True)[0]
                prob_r = torch.rand(B, idx.numel(), device=x.device)
                keep_r = (prob_r > drop_ratio).float()
                keep_mask[:, idx] = keep_r

        empty_batches = (keep_mask.sum(dim=1) == 0)
        if empty_batches.any():
            for b_idx in empty_batches.nonzero(as_tuple=False).flatten():
                rnd = torch.randint(0, N, (1,), device=x.device)
                keep_mask[b_idx, rnd] = 1.0

        attenuation_mask = torch.where(keep_mask == 1.0,
                                       torch.tensor(1.0, device=x.device),
                                       torch.tensor(self.attenuation_dropout, device=x.device))
        # Dynamically reshape mask to match input dimensions for broadcasting
        mask_shape = [B, N] + [1] * (x.dim() - 2)
        attenuation_mask = attenuation_mask.view(*mask_shape)
        masked_x = x * attenuation_mask

        active_nodes = keep_mask.sum(dim=1)
        diagnostics = {
            "active_nodes_mean": active_nodes.mean().item(),
            "active_nodes_std": active_nodes.std().item(),
            "mask_ratio": drop_ratio,
            "keep_mask": keep_mask,
        }
        return masked_x, diagnostics
