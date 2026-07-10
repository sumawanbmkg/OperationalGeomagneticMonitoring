# [ignoring loop detection]
import torch
import warnings

from V3_Model import MultiTaskScalogramV3
from utils.check_finite import check_finite
from utils.uncertainty_loss import UncertaintyWeightedLoss
from utils.circular_azimuth_loss import SmoothCircularAzimuthLoss

def build_cfg(masking: bool = False):
    """Return a minimal configuration for the model.
    Masking disabled to test pure learning dynamics.
    """
    return {
        "use_station_masking": masking,
        "station_masking": {
            "min_drop_ratio": 0.1,
            "max_drop_ratio": 0.4,
            "region_aware": False,
            "attenuation_dropout": 0.1,
        },
    }

def synthetic_batch(batch_size: int = 2):
    """Create a tiny synthetic batch of inputs and targets."""
    img = torch.randn(batch_size, 3, 128, 1440)
    cosmic = torch.randn(batch_size, 2)
    y_det = torch.randint(0, 2, (batch_size,)).float()
    y_mag = torch.randint(0, 5, (batch_size,)).float()
    theta = torch.rand(batch_size) * 2 * torch.pi
    y_az = torch.stack([torch.sin(theta), torch.cos(theta)], dim=1)
    return img, cosmic, y_det, y_mag, y_az

def test_tiny_overfit_learning():
    """Verify that the model can learn on a tiny synthetic dataset.
    The test runs a 5‑epoch loop on two synthetic batches with masking OFF.
    It tracks prediction diversity and asserts a modest loss reduction
    (final loss < 0.8 * initial loss) together with non‑collapsed outputs.
    """
    torch.manual_seed(0)
    cfg = build_cfg(masking=False)
    model = MultiTaskScalogramV3(pretrained=False, cfg=cfg)
    # Freeze the EfficientNet backbone – we only want to test head dynamics.
    from V3_Model import freeze_backbone
    freeze_backbone(model, freeze_all=True, unfreeze_stem=False, unfreeze_last_n=0)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    mse = torch.nn.MSELoss()
    az_loss_fn = SmoothCircularAzimuthLoss()
    uncertainty = UncertaintyWeightedLoss()

    # tiny dataset – two batches reused each epoch
    dataset = [synthetic_batch(), synthetic_batch()]

    # ------------------------------------------------------------------
    # First forward pass (baseline loss and diversity metrics)
    img, cosmic, y_det, y_mag, y_az = dataset[0]
    out_det, out_mag, out_az, _, att = model(img, cosmic)
    loss_det = bce(out_det.squeeze(), y_det)
    loss_mag = mse(out_mag.squeeze(), y_mag)
    loss_az = az_loss_fn(out_az, y_az)
    loss_dict = uncertainty(loss_det, loss_mag, loss_az)
    initial_loss = loss_dict["total_loss"].item()
    # Diversity metrics for the first forward pass
    det_std_initial = torch.sigmoid(out_det).std().item()
    angles_initial = torch.atan2(out_az[:, 0], out_az[:, 1])
    az_std_initial = angles_initial.std().item()
    # ------------------------------------------------------------------
    # Training loop (5 epochs)
    for epoch in range(5):
        for img, cosmic, y_det, y_mag, y_az in dataset:
            optimizer.zero_grad()
            out_det, out_mag, out_az, _, att = model(img, cosmic)
            # loss components
            loss_det = bce(out_det.squeeze(), y_det)
            loss_mag = mse(out_mag.squeeze(), y_mag)
            loss_az = az_loss_fn(out_az, y_az)
            loss_dict = uncertainty(loss_det, loss_mag, loss_az)
            total = loss_dict["total_loss"]
            # finite checks on forward outputs
            check_finite(out_det, "out_det")
            check_finite(out_mag, "out_mag")
            check_finite(out_az, "out_az")
            check_finite(att, "att")
            total.backward()
            # gradient sanity
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), "Non‑finite gradient"
            optimizer.step()
        # End‑of‑epoch diversity monitoring (optional, helps surface collapse)
        with torch.no_grad():
            det_std = torch.sigmoid(out_det).std().item()
            angles = torch.atan2(out_az[:, 0], out_az[:, 1])
            az_std = angles.std().item()
            # Ensure predictions are not collapsed to a constant
            assert det_std > 1e-3, f"Detection std collapsed (epoch {epoch})"
            assert az_std > 1e-3, f"Azimuth std collapsed (epoch {epoch})"
    # ------------------------------------------------------------------
    # Final loss and diversity metrics
    img, cosmic, y_det, y_mag, y_az = dataset[0]
    out_det, out_mag, out_az, _, att = model(img, cosmic)
    loss_det = bce(out_det.squeeze(), y_det)
    loss_mag = mse(out_mag.squeeze(), y_mag)
    loss_az = az_loss_fn(out_az, y_az)
    final_loss = uncertainty(loss_det, loss_mag, loss_az)["total_loss"].item()
    det_std_final = torch.sigmoid(out_det).std().item()
    angles_final = torch.atan2(out_az[:, 0], out_az[:, 1])
    az_std_final = angles_final.std().item()

    # Log the reduction ratio for diagnostic purposes
    reduction_ratio = (initial_loss - final_loss) / initial_loss
    print(f"Loss reduction ratio: {reduction_ratio:.4f} (initial={initial_loss:.4f}, final={final_loss:.4f})")

    # Assert modest loss reduction (>=20% decrease)
    assert final_loss < 0.8 * initial_loss, (
        f"Learning stagnated: initial={initial_loss:.4f}, final={final_loss:.4f}"
    )

    # Additional sanity: final outputs must still be finite and non‑collapsed
    check_finite(out_det, "out_det_final")
    check_finite(out_mag, "out_mag_final")
    check_finite(out_az, "out_az_final")
    check_finite(att, "att_final")
    assert det_std_final > 1e-3, "Detection std collapsed after training"
    assert az_std_final > 1e-3, "Azimuth std collapsed after training"
