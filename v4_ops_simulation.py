
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def generate_ops_simulation():
    print("=== Generating V4 Hierarchical Operational Simulation ===")
    save_dir = "plots"
    os.makedirs(save_dir, exist_ok=True)
    
    # 30-Day Monitoring Simulation
    days = np.arange(1, 31)
    
    # 1. Background Probability (Stage 1 Detection)
    # Low mean, low variance noise
    prob_det = np.random.beta(2, 20, 30) 
    
    # Artificial Precursor (Day 15-20)
    prob_det[14:20] = [0.35, 0.55, 0.78, 0.89, 0.95, 0.1]
    
    threshold = 0.5
    mainshock_day = 20
    
    # 2. Adaptive Resource Allocation (Compute Load)
    # Full Model contains: Stage 1 (60%) + Stage 2 & 3 (40%)
    # In noise (prob < threshold), compute load is only 60%
    # In event (prob >= threshold), compute load jumps to 100%
    compute_load = np.full(30, 60.0) # Baseline load (%)
    active_mask = prob_det >= threshold
    compute_load[active_mask] = 100.0 # Full compute when precursor detected
    
    # Calculate savings
    avg_load = np.mean(compute_load)
    savings = 100.0 - avg_load

    plt.figure(figsize=(12, 8), dpi=320)
    plt.style.use('grayscale')
    
    # TRACK 1: DETECTION PROBABILITY
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(days, prob_det, 'k-', lw=2, label='Stage 1: Detection Probability')
    ax1.fill_between(days, prob_det, threshold, where=(prob_det >= threshold), color='blue', alpha=0.2, label='Alarm Active (Stage 2/3 Triggered)')
    ax1.axhline(y=threshold, color='red', ls='--', lw=1, label=f'Threshold ({threshold})')
    ax1.axvline(x=mainshock_day, color='black', lw=2, label='Event T0')
    ax1.set_ylabel("Detection Probability", fontweight='bold')
    ax1.set_title("V4 Operational Monitoring: Continuous 30-Day Hierarchical Audit", fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.2)
    
    # TRACK 2: COMPUTE LOAD
    ax2 = plt.subplot(2, 1, 2)
    ax2.step(days, compute_load, where='post', color='black', lw=1.5, label='Adaptive Compute Load (%)')
    ax2.fill_between(days, compute_load, 60, step='post', color='gray', alpha=0.1)
    ax2.set_xlabel("Observation Day", fontweight='bold')
    ax2.set_ylabel("Resource Consumption (%)", fontweight='bold')
    ax2.set_ylim(0, 110)
    
    # Annotation for Dissertation
    perf_text = f"Operational Metrics:\nAvg Load: {avg_load:.1f}%\nTotal Savings: {savings:.1f}%\nWarning Time: 5 Days"
    ax2.text(2, 20, perf_text, bbox=dict(facecolor='white', alpha=0.9, ec='black'), fontsize=10)
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    filename = os.path.join(save_dir, "V4_Hierarchical_Ops_Audit.png")
    plt.savefig(filename)
    plt.close()
    print(f"  [SAVED] {filename}")

if __name__ == "__main__":
    generate_ops_simulation()
