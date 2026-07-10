import os
import torch
import numpy as np
from pathlib import Path
from ScalogramV3_V8_Repository.model.V3_Model_v8 import MultiTaskScalogramV3_v8

def test_checkpoint_state_dict_keys():
    """Verify that all authorized checkpoints contain the 'model_state_dict' key."""
    base_dir = Path(__file__).parent.parent
    checkpoints = {
        'best_entropy': base_dir / 'checkpoints' / 'best_entropy.pth',
        'v3_v8_best': base_dir / 'checkpoints' / 'v3_v8_best.pth',
        'final': base_dir / 'checkpoints' / 'final.pth',
    }

    for name, path in checkpoints.items():
        assert path.is_file(), f"Checkpoint file missing: {path}"
        state = torch.load(str(path), map_location='cpu')
        assert isinstance(state, dict), f"Checkpoint {name} is not a dict"
        assert 'model_state_dict' in state, f"model_state_dict key missing in checkpoint {name}"

def test_checkpoint_reproducibility_on_tiny_subset():
    """Verify that loading checkpoints twice results in identical, zero-difference predictions (max_diff == 0)."""
    base_dir = Path(__file__).parent.parent
    checkpoints = {
        'best_entropy': base_dir / 'checkpoints' / 'best_entropy.pth',
        'v3_v8_best': base_dir / 'checkpoints' / 'v3_v8_best.pth',
        'final': base_dir / 'checkpoints' / 'final.pth',
    }

    # Setup determinism seeds
    torch.manual_seed(42)
    np.random.seed(42)

    # Reusable model-loading helper
    def load_and_inference(ckpt_path):
        model = MultiTaskScalogramV3_v8(pretrained=False)
        state = torch.load(str(ckpt_path), map_location='cpu')
        state_dict = state['model_state_dict']
        
        # Check critical detection path
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        detection_path_prefixes = (
            'features.', 'gru_proj.', 'gru.', 'gnn.',
            'cosmic_mlp.', 'head_detection.'
        )
        missing_det = [k for k in missing if any(k.startswith(p) for p in detection_path_prefixes)]
        assert len(missing_det) == 0, f"Critical missing keys in detection path: {missing_det}"

        model.eval()
        
        # Forward pass on small subset
        dummy_img = torch.zeros(1, 3, 256, 256)
        dummy_cos = torch.zeros(1, 2)
        with torch.no_grad():
            out = model(dummy_img, dummy_cos)
            
        logits = out[0] if isinstance(out, tuple) else out
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    for name, path in checkpoints.items():
        # Run inference 1
        probs1 = load_and_inference(path)
        # Run inference 2 (fresh load)
        probs2 = load_and_inference(path)
        
        diff = np.abs(probs1 - probs2).max()
        assert diff == 0.0, f"Divergence detected in checkpoint {name}: max diff {diff}"
