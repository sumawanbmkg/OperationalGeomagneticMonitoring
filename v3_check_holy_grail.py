import torch
import numpy as np
from V3_Model import MultiTaskScalogramV3

def deep_forensic():
    device = torch.device('cpu')
    model = MultiTaskScalogramV3(pretrained=False)
    model.load_state_dict(torch.load('checkpoints/v3_fusion_best.pth', map_location=device))
    model.eval()

    def get_mask(kp, dst):
        vec = torch.tensor([[kp/9.0, np.tanh(dst/50.0)]], dtype=torch.float32)
        return model.cosmic_mlp(vec).detach().numpy()[0]

    mask_storm = get_mask(9, -406)
    mask_quiet = get_mask(0, 0)
    
    # Analyze Channels
    diff = mask_quiet - mask_storm
    suppressed_channels = np.where(diff > 0.05)[0] # channels suppressed by more than 5%
    
    print("="*50)
    print(" CHANNEL-WISE GATING FORENSICS ")
    print("="*50)
    print(f"Total Suppressed Channels (>5% drop): {len(suppressed_channels)} / 512")
    
    if len(suppressed_channels) > 0:
        top_indices = np.argsort(diff)[-5:]
        print(f"Top 5 Suppressed Channels: {top_indices}")
        print(f"Top Drops: {diff[top_indices]}")
        
    print(f"\nMask Variance (Storm): {np.var(mask_storm):.6f}")
    print(f"Mask Variance (Quiet): {np.var(mask_quiet):.6f}")
    
    # Verdict
    if len(suppressed_channels) > 10:
        print("\nVERDICT: [SUCCESS] Selective channel gating detected. The AI is 'Equalizing' noise.")
    else:
        print("\nVERDICT: [LOW SELECTIVITY] The gating is acting as a global dampener.")

if __name__ == "__main__":
    deep_forensic()
