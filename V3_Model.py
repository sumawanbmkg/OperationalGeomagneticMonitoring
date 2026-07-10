import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from scalogramv4.models.V4_GNN_Module import SpatialGNNModule

class MultiTaskScalogramV3(nn.Module):
    """
    ScalogramV3: MTL-CRNN with Spatial GNN Fusion and Cosmic Feature Injection.
    Inputs:
        - Image: (Batch, 3, 128, 1440) -> Continuous Wavelet Transform
        - Cosmic: (Batch, 2) -> [Kp Index, Dst Index]
    """
    def __init__(self, pretrained=True, use_soft_gate: bool = True, gate_min_scale: float = 0.6, gate_learnable_alpha: bool = False, cfg: dict | None = None):
        super(MultiTaskScalogramV3, self).__init__()
        # Soft Physics Gate
        if use_soft_gate:
            self.soft_gate = SoftPhysicsGate(min_scale=gate_min_scale, learnable_alpha=gate_learnable_alpha)
        else:
            self.soft_gate = nn.Identity()
        # Metric buffers for observability
        self.logit_std_buffer = []
        self.latent_std_buffer = []
        self.gate_stats_buffer = []
        # Station masking configuration
        cfg = cfg or {}
        self.use_station_masking = cfg.get('use_station_masking', False)
        mask_cfg = cfg.get('station_masking', {})
        self.mask_cfg = mask_cfg
        # Debug flag to enable shape tracing
        self.debug = cfg.get('debug', False)
        if self.use_station_masking:
            from utils.station_masking import StationMasking
            self.station_masker = StationMasking(
                min_drop_ratio=mask_cfg.get('min_drop_ratio', 0.05),
                max_drop_ratio=mask_cfg.get('max_drop_ratio', 0.20),
                region_aware=mask_cfg.get('region_aware', False),
                attenuation_dropout=mask_cfg.get('attenuation_dropout', 0.1),
            )
            self.current_mask_diag = {}
        else:
            self.station_masker = None
            self.current_mask_diag = {}


        # 1. SPATIAL FEATURE EXTRACTOR (EfficientNet-B1)
        self.backbone = models.efficientnet_b1(weights='DEFAULT' if pretrained else None)
        self.features = self.backbone.features

        # 2. TEMPORAL SEQUENCE MODEL (BiGRU)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))

        self.gru = nn.GRU(
            input_size=1280,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        # 3. SPATIAL GNN BRIDGE (Ported from V4)
        # V3 now treats the BiGRU output (512) as the node feature for GNN.
        # We assume a fixed 8-station layout for regional consensus.
        self.gnn = SpatialGNNModule(in_features=512, hidden=256, out_features=512, n_heads=4)

        # 4. AUXILIARY COSMIC HEAD -> ATTENTION GENERATOR
        self.cosmic_mlp = nn.Sequential(
            nn.Linear(2, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 512), # Match GNN output dim
            nn.Sigmoid()
        )

        # 5. TASK-SPECIFIC HEADS
        self.fusion_dim = 512

        self.head_detection = nn.Sequential(
            nn.Linear(self.fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

        self.head_magnitude = nn.Sequential(
            nn.Linear(self.fusion_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.head_azimuth = nn.Sequential(
            nn.Linear(self.fusion_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

        self.apply(self._init_weights)
        nn.init.constant_(self.cosmic_mlp[-2].bias, 3.0)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x_img, x_cosmic, T=1.0):
        # 1. Extract Spatial Features
        x = self.features(x_img)

        # 2. Sequence Modeling
        x = self.adaptive_pool(x)
        x = x.squeeze(2).permute(0, 2, 1)

        self.gru.flatten_parameters()
        gru_out, _ = self.gru(x)  # (B, 45, 512)

        # Global Temporal Pooling -> Node Feature
        v_img = torch.mean(gru_out, dim=1) # (B, 512)

        # 3. GNN SPATIAL FUSION
        # In V3, we simulate N=8 nodes by expanding v_img or using a multi-station batch.
        # Since V3 typically processes one station image at a time,
        # we treat the current sample as the 'active' node in a virtual 8-node graph.
        B = v_img.shape[0]
        # Expand to (B, 8, 512) - in a real multi-station setup, these would be distinct station features.
        station_features = v_img.unsqueeze(1).repeat(1, 8, 1)
        station_probs = torch.ones(B, 8, device=v_img.device) * 0.5  # Default confidence

        # Apply station masking if enabled
        if self.use_station_masking and self.station_masker is not None:
            station_features, mask_diag = self.station_masker(
                station_features,
                training=self.training,
                min_drop_ratio=self.mask_cfg.get('min_drop_ratio'),
                max_drop_ratio=self.mask_cfg.get('max_drop_ratio'),
                region_ids=None,
            )
            self.current_mask_diag = mask_diag
        else:
            self.current_mask_diag = {}

        # Ensure station_features is 3‑D (B, N, C) before GNN
        if station_features.dim() > 3:
            B, N = station_features.shape[:2]
            station_features = station_features.view(B, N, -1)

        # GNN output: consensus_feat (B, 128), regional_score (B, 1), adaptive_th (B, 1), att_weights (B, 8)
        consensus_feat, reg_score, th, att_weights = self.gnn(station_features, station_probs)
        # Validate attention tensor shape (at least 2‑D)
        if att_weights.ndim < 2:
            raise RuntimeError(f"Unexpected attention shape: {att_weights.shape}")
        # Finite check for attention
        from utils.check_finite import check_finite
        check_finite(att_weights, "att_weights")
        # Warn on attention collapse
        if att_weights.std() < 1e-4:
            import warnings
            warnings.warn("Attention collapse detected (std < 1e-4)")


        # 4. Cosmic Gating
        cosmic_attention = self.cosmic_mlp(x_cosmic)
        v_fusion = consensus_feat * cosmic_attention

        # Store latent representation for snapshotting
        self.last_latent = v_img.detach().cpu()
        # 5. Predict
        out_detection = self.head_detection(v_fusion)
        out_magnitude = self.head_magnitude(v_fusion)
        out_azimuth = self.head_azimuth(v_fusion)
        out_azimuth = torch.nn.functional.normalize(out_azimuth + 1e-6, dim=-1)
        # Finite check for azimuth output
        from utils.check_finite import check_finite
        check_finite(out_azimuth, "out_azimuth")



        # Record logits and latent variance for observability
        self.logit_std_buffer.append(out_detection.std().item())
        self.latent_std_buffer.append(v_img.std().item())

        # Temperature Scaling for Detection Probabilities
        if T != 1.0:
            out_detection = out_detection / T

        return out_detection, out_magnitude, out_azimuth, reg_score, att_weights

# -------------------------------------------------------------------
# Soft Physics Gate
# -------------------------------------------------------------------
class SoftPhysicsGate(nn.Module):
    """Differentiable attenuation based on Kp index.

    Parameters
    ----------
    alpha: float – scaling factor for sigmoid steepness.
    threshold: float – Kp value where attenuation is 0.5.
    min_scale: float – minimum scaling factor (e.g., 0.6).
    """
    def __init__(self, alpha: float = 1.5, threshold: float = 5.0, min_scale: float = 0.6, learnable_alpha: bool = False):
        super().__init__()
        self.threshold = threshold
        self.min_scale = min_scale
        if learnable_alpha:
            self.alpha = nn.Parameter(torch.tensor(alpha))
        else:
            self.register_buffer("alpha", torch.tensor(alpha))
        super().__init__()
        self.alpha = alpha
        self.threshold = threshold
        self.min_scale = min_scale

    def forward(self, raw_prob: torch.Tensor, kp_norm: torch.Tensor) -> torch.Tensor:
        # Convert normalized kp (0‑1) back to original Kp range (0‑9)
        kp = kp_norm * 9.0
        gate = torch.sigmoid(-self.alpha * (kp - self.threshold))
        scale = self.min_scale + (1.0 - self.min_scale) * gate
        return raw_prob * scale

# -------------------------------------------------------------------
# Backbone freezing helper
# -------------------------------------------------------------------
def freeze_backbone(model: nn.Module, freeze_all: bool = True, unfreeze_stem: bool = True, unfreeze_last_n: int = 0):
    """Freeze EfficientNet backbone according to the warm‑up schedule.

    Parameters
    ----------
    model: nn.Module – the MultiTaskScalogramV3 instance.
    freeze_all: bool – if True, freeze every parameter in the backbone.
    unfreeze_stem: bool – keep the first conv stem trainable.
    unfreeze_last_n: int – number of last EfficientNet blocks to unfreeze.
    """
    # Freeze all EfficientNet parameters first
    for param in model.backbone.parameters():
        param.requires_grad = not freeze_all

    if unfreeze_stem:
        # EfficientNet conv stem is the first module in model.backbone.features
        for param in model.backbone.features[0].parameters():
            param.requires_grad = True

    if unfreeze_last_n > 0:
        # EfficientNet blocks are in model.backbone.features[1:]
        blocks = list(model.backbone.features[1:])
        for blk in blocks[-unfreeze_last_n:]:
            for param in blk.parameters():
                param.requires_grad = True

    # Ensure non‑backbone parts stay trainable
    for name, param in model.named_parameters():
        if "backbone" not in name:
            param.requires_grad = True

if __name__ == "__main__":
    model = MultiTaskScalogramV3(pretrained=False)
    dummy_img = torch.randn(2, 3, 128, 1440)
    dummy_cosmic = torch.randn(2, 2)

    det, mag, azm, reg, att = model(dummy_img, dummy_cosmic)
    print("ScalogramV3 GNN-Fused Forward Pass Success!")
    print(f"Detection shape: {det.shape}")
    print(f"Magnitude shape: {mag.shape}")
    print(f"Azimuth shape:   {azm.shape}")
    print(f"Regional Score:  {reg.shape}")
    print(f"Attention:       {att.shape}")

# -------------------------------------------------------------------
# Observability utilities
# -------------------------------------------------------------------
    def log_metrics(self, writer, epoch, csv_path=None):
        """Log per‑epoch observability metrics.

        Parameters
        ----------
        writer : SummaryWriter
            TensorBoard writer.
        epoch : int
            Current epoch number.
        csv_path : str, optional
            Path to CSV file to append a row.
        """
        if not self.logit_std_buffer:
            return
        logit_std = self.logit_std_buffer[-1]
        latent_std = self.latent_std_buffer[-1]
        gate_mean, gate_std = self.gate_stats_buffer[-1]
        writer.add_scalar('Metrics/logit_std', logit_std, epoch)
        writer.add_scalar('Metrics/latent_std', latent_std, epoch)
        writer.add_scalar('Metrics/gate_mean', gate_mean, epoch)
        writer.add_scalar('Metrics/gate_std', gate_std, epoch)
        if csv_path:
            with open(csv_path, 'a', newline='') as f:
                csv.writer(f).writerow([epoch, logit_std, latent_std, gate_mean, gate_std])

    def snapshot_latent(self, epoch, out_dir):
        """Save the latent representation of the current batch.

        Parameters
        ----------
        epoch : int
            Current epoch number.
        out_dir : str
            Directory to store the .npy file.
        """
        if hasattr(self, 'last_latent'):
            os.makedirs(out_dir, exist_ok=True)
            np.save(os.path.join(out_dir, f'features_epoch_{epoch}.npy'), self.last_latent)

