import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from V3_Model import MultiTaskScalogramV3
import os

def create_equalizer_animation():
    # Setup Device & Model
    device = torch.device('cpu')
    model = MultiTaskScalogramV3(pretrained=False)
    ckpt_path = 'checkpoints/v3_fusion_best.pth'
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Define Scenarios
    # Kp: 0->9, Dst: 0->-406
    steps = 40
    kp_vals = np.linspace(0, 9.0, steps)
    dst_vals = np.linspace(0, -406.0, steps)
    
    # Setup Plot
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0B0E14')
    ax.set_facecolor('#0B0E14')
    
    channels = np.arange(512)
    bars = ax.bar(channels, np.ones(512), color='#00FFCC', alpha=0.8, width=1.0)
    
    ax.set_ylim(0, 1.1)
    ax.set_xlim(0, 512)
    ax.set_title("SCALOGRAM-V3: COSMIC GATING EQUALIZER (ADAPTIVE SHIELD)", color='white', fontsize=14, pad=20)
    ax.set_xlabel("Feature Channels (MTL-CRNN Backbone)", color='#888888')
    ax.set_ylabel("Transmission Rate (Confidence Mask)", color='#888888')
    
    ax.tick_params(colors='#888888', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#333333')

    # Status Text
    status_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='yellow', fontsize=12, fontweight='bold')
    
    # Highlight specific channels (targets)
    targets = [136, 285, 16, 241, 504]

    def update(frame):
        kp = kp_vals[frame]
        dst = dst_vals[frame]
        
        vec = torch.tensor([[kp/9.0, np.tanh(dst/50.0)]], dtype=torch.float32)
        with torch.no_grad():
            mask = model.cosmic_mlp(vec).numpy()[0]
        
        # Update bars
        for i, b in enumerate(bars):
            val = mask[i]
            b.set_height(val)
            
            # Color Logic: Red if suppressed
            if val < 0.6:
                b.set_color('#FF3366')
            elif i in targets:
                b.set_color('#FFFF00') # Highlight major targets in yellow
            else:
                b.set_color('#00FFCC')
        
        state = "QUIET SUN" if kp < 3 else "GEOMAGNETIC STORM (G5)" if kp > 7 else "ACTIVE CONDITIONS"
        status_text.set_text(f"ENVIRONMENT: {state} | Kp: {kp:.1f} | Dst: {dst:.1f} nT")
        
        return bars

    print(">>> Generating Animation (this may take a minute)...")
    ani = FuncAnimation(fig, update, frames=steps, blit=False)
    
    # Save as GIF
    output_path = 'cosmic_equalizer_v3.gif'
    # Fallback to saving frames then using a tool or just displaying
    # Since we can't 'play' the animation live, we save it.
    try:
        from matplotlib.animation import PillowWriter
        ani.save(output_path, writer=PillowWriter(fps=10))
        print(f"Animation saved to: {output_path}")
    except Exception as e:
        print(f"Error saving GIF: {e}. Saving static frame for now.")
        plt.savefig('cosmic_equalizer_static.png', dpi=150)

if __name__ == "__main__":
    create_equalizer_animation()
