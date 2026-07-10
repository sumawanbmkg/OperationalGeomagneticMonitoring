import torch
from utils.station_masking import StationMasking
from utils.check_finite import check_finite

def test_station_masking_basic():
    """Verify shape, per‑graph stats and finiteness of masked features."""
    batch, num_stations = 2, 10
    # Dummy 5‑D tensor [B, N, C, F, T] matching masking implementation
    x = torch.randn(batch, num_stations, 1, 1, 1)
    cfg = {
        "use_station_masking": True,
        "station_masking": {
            "min_drop_ratio": 0.1,
            "max_drop_ratio": 0.4,
            "region_aware": False,
            "attenuation_dropout": 0.1,
        },
    }
    masker = StationMasking(**cfg["station_masking"])
    masked_x, diag = masker(x, training=True)
    # Shape unchanged
    assert masked_x.shape == x.shape
    # At least one node per graph survives
    active_nodes = diag.get("active_nodes_mean")
    assert active_nodes > 0
    # Mask ratio within configured bounds
    mask_ratio = diag.get("mask_ratio")
    assert 0.1 <= mask_ratio <= 0.4
    # All values finite
    check_finite(masked_x, "masked_x")
