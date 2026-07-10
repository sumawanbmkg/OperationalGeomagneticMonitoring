#!/usr/bin/env python3
"""
model_inspector.py
Inspeksi detail arsitektur model V8:
  - Layer-by-layer parameter count
  - Forward pass shape trace
  - Weight statistics per layer
  - Gradient flow analysis
"""

import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pull_real'))

from V3_Model_v8 import MultiTaskScalogramV3_v8


def count_parameters(model):
    """Count parameters per module."""
    total = 0
    print(f"\n{'Module':<45} {'Params':>12} {'Trainable':>12}")
    print("-" * 72)
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # leaf modules only
            params = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            if params > 0:
                total += params
                print(f"  {name:<43} {params:>12,} {trainable:>12,}")
    print("-" * 72)
    print(f"  {'TOTAL':<43} {total:>12,} {total:>12,}")
    print(f"  {'TOTAL (M)':<43} {total/1e6:>12.3f}M")
    return total


def trace_forward_shapes(model):
    """Trace tensor shapes through forward pass."""
    print("\n=== FORWARD PASS SHAPE TRACE ===")

    hooks = []
    shapes = {}

    def make_hook(name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                shapes[name] = output.shape
            elif isinstance(output, (tuple, list)):
                shapes[name] = [o.shape if isinstance(o, torch.Tensor) else type(o)
                                 for o in output]
        return hook

    # Register hooks on key layers
    key_layers = {
        'features': model.features,
        'adaptive_pool': model.adaptive_pool,
        'gru_proj': model.gru_proj,
        'gru': model.gru,
        'gnn': model.gnn,
        'cosmic_mlp': model.cosmic_mlp,
        'head_detection': model.head_detection,
        'head_magnitude': model.head_magnitude,
        'head_azimuth': model.head_azimuth,
        'projection_head': model.projection_head,
    }

    for name, layer in key_layers.items():
        hooks.append(layer.register_forward_hook(make_hook(name)))

    # Forward pass
    model.eval()
    with torch.no_grad():
        x_img    = torch.randn(2, 3, 128, 1440)
        x_cosmic = torch.randn(2, 2)
        outputs  = model(x_img, x_cosmic)

    # Remove hooks
    for h in hooks:
        h.remove()

    print(f"\n  Input x_img    : {x_img.shape}")
    print(f"  Input x_cosmic : {x_cosmic.shape}")
    print()
    for name, shape in shapes.items():
        print(f"  {name:<20} → {shape}")

    print(f"\n  Output det     : {outputs[0].shape}")
    print(f"  Output mag     : {outputs[1].shape}")
    print(f"  Output azm     : {outputs[2].shape}  (unit vector)")
    print(f"  Output proj    : {outputs[5].shape}  (SupCon)")
    print(f"  Azm norm       : {outputs[2].norm(dim=1).mean():.6f}  (should be 1.0)")
    print(f"  Proj norm      : {outputs[5].norm(dim=1).mean():.6f}  (should be 1.0)")


def analyze_weights(model, ckpt_path=None):
    """Analyze weight statistics."""
    if ckpt_path and Path(ckpt_path).exists():
        state = torch.load(ckpt_path, map_location='cpu')
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        model.load_state_dict(state, strict=False)
        print(f"\n=== WEIGHT ANALYSIS (from {Path(ckpt_path).name}) ===")
    else:
        print("\n=== WEIGHT ANALYSIS (random init) ===")

    print(f"\n  {'Layer':<40} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print("  " + "-" * 68)

    key_params = [
        ('cosmic_mlp.0.weight', 'Cosmic MLP W1'),
        ('cosmic_mlp.4.weight', 'Cosmic MLP W2'),
        ('head_detection.0.weight', 'Detection Head W1'),
        ('head_detection.3.weight', 'Detection Head W2'),
        ('head_azimuth.0.weight', 'Azimuth Head W1'),
        ('head_azimuth.2.weight', 'Azimuth Head W2'),
        ('projection_head.0.weight', 'Projection W1'),
        ('projection_head.2.weight', 'Projection W2'),
    ]

    state_dict = model.state_dict()
    for key, label in key_params:
        if key in state_dict:
            w = state_dict[key].float().numpy()
            print(f"  {label:<40} {w.mean():>8.4f} {w.std():>8.4f} "
                  f"{w.min():>8.4f} {w.max():>8.4f}")


def vram_estimate():
    """Estimate VRAM usage for different batch sizes."""
    print("\n=== VRAM ESTIMATE ===")
    print(f"\n  {'Batch Size':>12} {'Tensor MB':>12} {'Est. Total':>12} {'Fits 2GB':>10}")
    print("  " + "-" * 50)

    # Tensor: (B, 3, 128, 1440) float32
    tensor_bytes_per_sample = 3 * 128 * 1440 * 4  # float32
    model_bytes = 9.4e6 * 4  # 9.4M params × 4 bytes

    for bs in [1, 2, 4, 8, 16]:
        tensor_mb = bs * tensor_bytes_per_sample / 1024**2
        # Rough estimate: model + activations (~3x tensor) + gradients (~2x model)
        total_mb = model_bytes/1024**2 + tensor_mb * 3 + model_bytes/1024**2 * 2
        fits = "✅" if total_mb < 1800 else "❌"
        print(f"  {bs:>12} {tensor_mb:>12.1f} {total_mb:>12.0f}  {fits}")


def main():
    print("=" * 65)
    print("  ScalogramV3 V8 — Model Inspector")
    print("=" * 65)

    model = MultiTaskScalogramV3_v8(pretrained=False)

    # 1. Parameter count
    print("\n=== PARAMETER COUNT ===")
    count_parameters(model)

    # 2. Forward pass shapes
    trace_forward_shapes(model)

    # 3. Weight analysis
    ckpt = ROOT / 'checkpoints' / 'v3_v8_conv_fpr_best_weights.pth'
    analyze_weights(model, ckpt)

    # 4. VRAM estimate
    vram_estimate()

    print("\n" + "=" * 65)
    print("  Inspection complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
