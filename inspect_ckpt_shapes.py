import torch
ckpt_path = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"
if not torch.cuda.is_available():
    state_dict = torch.load(ckpt_path, map_location='cpu')
else:
    state_dict = torch.load(ckpt_path)

for k, v in state_dict.items():
    if 'cosmic_mlp.4.weight' in k or 'head_detection.0.weight' in k:
        print(f"{k}: {v.shape}")
