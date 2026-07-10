import torch
import warnings
from V3_Model import MultiTaskScalogramV3
from utils.check_finite import check_finite

def build_cfg(masking: bool = True):
    return {
        "use_station_masking": masking,
        "station_masking": {
            "min_drop_ratio": 0.1,
            "max_drop_ratio": 0.4,
            "region_aware": False,
            "attenuation_dropout": 0.1,
        },
    }

def test_model_forward_shapes():
    """Run a synthetic forward pass and verify output shapes and finiteness."""
    cfg = build_cfg(masking=True)
    model = MultiTaskScalogramV3(pretrained=False, cfg=cfg)
    model.eval()
    batch, C, H, W = 2, 3, 128, 1440
    img = torch.randn(batch, C, H, W)
    cosmic = torch.randn(batch, 2)
    out_det, out_mag, out_az, reg_score, att = model(img, cosmic)
    # Expected shapes (may vary depending on model, adjust if needed)
    assert out_det.shape[0] == batch
    assert out_mag.shape[0] == batch
    assert out_az.shape[0] == batch and out_az.shape[-1] == 2
    # Finite checks
    check_finite(out_det, "out_det")
    check_finite(out_mag, "out_mag")
    check_finite(out_az, "out_az")
    check_finite(att, "att")
