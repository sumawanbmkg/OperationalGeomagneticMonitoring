import torch

def azimuth_from_sincos(x):
    """
    Convert normalized [sin(theta), cos(theta)] vectors into azimuth degrees.

    Args:
        x: Tensor [..., 2]

    Returns:
        Tensor [...] in degrees [0, 360)
    """
    sin_v = x[..., 0]
    cos_v = x[..., 1]
    theta = torch.atan2(sin_v, cos_v)
    deg = (torch.rad2deg(theta) + 360.0) % 360.0
    return deg
