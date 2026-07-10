import torch
import torch.nn as nn


class UncertaintyWeightedLoss(nn.Module):
    """Learnable homoscedastic uncertainty weighting for multi‑task loss.

    Implements the formulation from Kendall et al. (2018):
        L_total = exp(-s1) * L1 + s1 + exp(-s2) * L2 + s2 + exp(-s3) * L3 + s3
    where s_i are learnable log‑variances.
    """

    def __init__(self, clamp_sigma: bool = True, sigma_min: float = -5.0, sigma_max: float = 5.0):
        super().__init__()
        # Log‑variance parameters initialized at 0 (sigma = 1)
        self.s_cls = nn.Parameter(torch.zeros(1))
        self.s_mag = nn.Parameter(torch.zeros(1))
        self.s_azm = nn.Parameter(torch.zeros(1))
        self.clamp_sigma = clamp_sigma
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def forward(self, loss_cls: torch.Tensor, loss_mag: torch.Tensor, loss_azm: torch.Tensor):
        # Optional clamping for numerical stability
        if self.clamp_sigma:
            s_cls = torch.clamp(self.s_cls, min=self.sigma_min, max=self.sigma_max)
            s_mag = torch.clamp(self.s_mag, min=self.sigma_min, max=self.sigma_max)
            s_azm = torch.clamp(self.s_azm, min=self.sigma_min, max=self.sigma_max)
        else:
            s_cls, s_mag, s_azm = self.s_cls, self.s_mag, self.s_azm

        weighted_cls = torch.exp(-s_cls) * loss_cls + s_cls
        weighted_mag = torch.exp(-s_mag) * loss_mag + s_mag
        weighted_azm = torch.exp(-s_azm) * loss_azm + s_azm

        total_loss = weighted_cls + weighted_mag + weighted_azm

        # Sigma values for interpretation (sigma = exp(s))
        sigma_cls = torch.exp(s_cls)
        sigma_mag = torch.exp(s_mag)
        sigma_azm = torch.exp(s_azm)

        return {
            "total_loss": total_loss,
            "weighted_cls": weighted_cls,
            "weighted_mag": weighted_mag,
            "weighted_azm": weighted_azm,
            "sigma_cls": sigma_cls,
            "sigma_mag": sigma_mag,
            "sigma_azm": sigma_azm,
        }

    @property
    def sigmas(self):
        """Return the sigma (standard deviation) values for each task.

        The training loop uses this for logging and diagnostics.
        ``sigma = exp(s)`` where ``s`` are the learnable log‑variances.
        """
        sigma_cls = torch.exp(self.s_cls)
        sigma_mag = torch.exp(self.s_mag)
        sigma_azm = torch.exp(self.s_azm)
        return sigma_cls, sigma_mag, sigma_azm
