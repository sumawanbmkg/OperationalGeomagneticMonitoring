import torch
import warnings

def check_finite(tensor: torch.Tensor, name: str) -> None:
    """Raise RuntimeError with detailed info if any element of *tensor* is NaN or Inf.
    Works even when Python is run with the -O flag (asserts stripped)."""
    if not torch.isfinite(tensor).all():
        clean = tensor.nan_to_num()
        raise RuntimeError(
            f"Non‑finite tensor detected → {name}\n"
            f"  shape : {tensor.shape}\n"
            f"  min   : {clean.min().item():.6e}\n"
            f"  max   : {clean.max().item():.6e}"
        )
