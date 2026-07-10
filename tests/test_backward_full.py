import torch
import warnings
from V3_Model import MultiTaskScalogramV3
from utils.check_finite import check_finite
from utils.uncertainty_loss import UncertaintyWeightedLoss
from utils.circular_azimuth_loss import SmoothCircularAzimuthLoss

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

def test_full_backward():
    """Run a realistic loss composition and check that all gradients are finite."""
    cfg = build_cfg(masking=True)
    model = MultiTaskScalogramV3(pretrained=False, cfg=cfg)
    model.train()
    batch = 2
    img = torch.randn(batch, 3, 128, 1440)
    cosmic = torch.randn(batch, 2)
    # synthetic targets
    y_det = torch.randint(0, 2, (batch,)).float()
    y_mag = torch.randint(0, 5, (batch,)).float()
    theta = torch.rand(batch) * 2 * torch.pi
    y_az = torch.stack([torch.sin(theta), torch.cos(theta)], dim=1)

    # loss components
    bce = torch.nn.BCEWithLogitsLoss()
    mse = torch.nn.MSELoss()
    az_loss_fn = SmoothCircularAzimuthLoss()
    uncertainty = UncertaintyWeightedLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    out_det, out_mag, out_az, _, att = model(img, cosmic)
    loss_det = bce(out_det.squeeze(), y_det)
    loss_mag = mse(out_mag.squeeze(), y_mag)
    loss_az = az_loss_fn(out_az, y_az)
    loss_dict = uncertainty(loss_det, loss_mag, loss_az)
    total = loss_dict["total_loss"]
    total.backward()
    # Verify gradients are finite
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non‑finite grad in param shape {p.shape}"
    # also check final loss is finite
    check_finite(total, "total_loss")
