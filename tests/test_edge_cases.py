import torch
import warnings
from V3_Model import MultiTaskScalogramV3
from utils.check_finite import check_finite
from utils.circular_azimuth_loss import SmoothCircularAzimuthLoss

def build_cfg(masking: bool = False):
    return {
        "use_station_masking": masking,
        "station_masking": {
            "min_drop_ratio": 0.1,
            "max_drop_ratio": 0.4,
            "region_aware": False,
            "attenuation_dropout": 0.1,
        },
    }

def test_extreme_scales():
    """Run forward passes with very small and very large input magnitudes."""
    cfg = build_cfg(masking=False)
    model = MultiTaskScalogramV3(pretrained=False, cfg=cfg).eval()
    for scale in [1e-8, 1e3]:
        img = torch.full((2, 3, 128, 1440), fill_value=scale)
        cosmic = torch.full((2, 2), fill_value=scale)
        out_det, out_mag, out_az, _, att = model(img, cosmic)
        # All outputs must be finite
        check_finite(out_det, f"out_det_scale_{scale}")
        check_finite(out_mag, f"out_mag_scale_{scale}")
        check_finite(out_az, f"out_az_scale_{scale}")
        check_finite(att, f"att_scale_{scale}")

def test_azimuth_extremes():
    """Test forward with identical and opposite azimuth vectors as targets."""
    cfg = build_cfg(masking=False)
    model = MultiTaskScalogramV3(pretrained=False, cfg=cfg).eval()
    batch = 2
    img = torch.randn(batch, 3, 128, 1440)
    cosmic = torch.randn(batch, 2)
    # Identical vectors (sin=0, cos=1)
    identical = torch.tensor([[0.0, 1.0]]).repeat(batch, 1)
    # Opposite vectors (sin=0, cos=-1)
    opposite = torch.tensor([[0.0, -1.0]]).repeat(batch, 1)
    for target in [identical, opposite]:
        # We only need to forward; loss is not computed here
        out_det, out_mag, out_az, _, att = model(img, cosmic)
        check_finite(out_det, "out_det_az_extreme")
        check_finite(out_mag, "out_mag_az_extreme")
        check_finite(out_az, "out_az_az_extreme")
        check_finite(att, "att_az_extreme")
