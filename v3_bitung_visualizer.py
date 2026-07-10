import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pywt
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

# Setup paths
PROJECT_DIR = Path(__file__).parent
MULTI_DIR = PROJECT_DIR.parent
sys.path.append(str(MULTI_DIR))
sys.path.append(str(MULTI_DIR / 'intial'))

from intial.geomagnetic_fetcher import GeomagneticDataFetcher
from intial.signal_processing import GeomagneticSignalProcessor
from V3_Model import MultiTaskScalogramV3
sys.path.append(str(MULTI_DIR / 'scalogramv2'))
from scalogramv2.V2_Model import ScalogramV2Model

# CONFIGURATION
EPICENTER = (1.21, 126.25)
STATIONS = {
    'TNT': (0.8126, 127.3670),
    'PLU': (-0.6203, 119.8590),
    'TND': (1.2946, 124.9250),
    'GTO': (0.5560, 123.1410),
    'LWK': (-1.0002, 122.7840),
    'KPY': (-3.6800, 102.5820)
}
DATE_RANGE = [datetime(2026, 3, 24) + timedelta(days=i) for i in range(7)]
OUTPUT_DIR = Path(r"d:\multi\scalogramv3\case_study_plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# WEIGHTS
V2_WEIGHTS = r"d:\multi\scalogramv2\experiments\v2_60pct_snapshot\best_model_snap.pth"
V3_WEIGHTS = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"
KP_CSV = r"d:\multi\scalogramv3\kp_index_2018_2026.csv"
DST_TXT = r"d:\multi\intial\dst.txt"

class BitungVisualizer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_v2 = self.load_v2()
        self.model_v3 = self.load_v3()
        self.kp_lookup, self.dst_lookup = self.load_cosmic()
        self.processor = GeomagneticSignalProcessor()
        self.fs = 1.0
        self.wavelet = 'cmor1.5-1.0'
        freqs = np.geomspace(0.001, 0.1, num=128)
        self.scales = pywt.frequency2scale(self.wavelet, freqs / self.fs)

    def load_v2(self):
        model = ScalogramV2Model(pretrained=False).to(self.device).float()
        ckpt = torch.load(V2_WEIGHTS, map_location=self.device)
        sd = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
        model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
        return model.eval()

    def load_v3(self):
        model = MultiTaskScalogramV3(pretrained=False).to(self.device).float()
        ckpt = torch.load(V3_WEIGHTS, map_location=self.device)
        sd = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
        model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)
        return model.eval()

    def load_cosmic(self):
        kp_df = pd.read_csv(KP_CSV)
        kp_df['Date_Only'] = pd.to_datetime(kp_df['Date_Only'])
        kp_map = kp_df.groupby('Date_Only')['Kp_Index'].max().to_dict()
        
        dst_map = {}
        with open(DST_TXT, 'r') as f:
            for line in f:
                if line.startswith('20'):
                    pts = line.split()
                    dt = datetime.strptime(pts[0], '%Y-%m-%d')
                    dt_only = datetime(dt.year, dt.month, dt.day)
                    v = float(pts[3])
                    if v < 500: # filter missing
                        if dt_only not in dst_map: dst_map[dt_only] = []
                        dst_map[dt_only].append(v)
        dst_min = {d: min(vals) for d, vals in dst_map.items()}
        return kp_map, dst_min

    def get_tensor(self, raw):
        if not raw or raw['stats']['valid_samples'] < 5000: return None
        proc = self.processor.process_components(raw['Hcomp'], raw['Dcomp'], raw['Zcomp'], apply_pc3=True)
        pool_size = 60
        def pool(a):
            pad = (pool_size - len(a) % pool_size) % pool_size
            return np.pad(a, (0, pad), 'edge').reshape(-1, pool_size).mean(axis=1)
        h, d, z = pool(proc['h_pc3']), pool(proc['d_pc3']), pool(proc['z_pc3'])
        def cwt(s): return np.abs(pywt.cwt(s, self.scales, self.wavelet)[0])
        tensor = np.stack([cwt(h), cwt(d), cwt(z)], axis=0)
        norm = (tensor - np.mean(tensor)) / (np.std(tensor) + 1e-8)
        return torch.tensor(norm, dtype=torch.float32).unsqueeze(0).to(self.device)

    def run_plot_1_map(self, audit_results):
        print("Generating Plot 1: Spatiotemporal Alert Map...")
        fig, axes = plt.subplots(1, 2, figsize=(20, 10), dpi=300)
        
        # Region: Indonesia Central/East (Expand to Sumatra for KPY)
        lon_min, lon_max = 100, 131
        lat_min, lat_max = -5, 5
        
        for idx, (model_name, key) in enumerate([('ScalogramV2 Baseline', 'prob_v2'), ('ScalogramV3 Cosmic-Gated', 'prob_v3')]):
            ax = axes[idx]
            ax.set_title(f"Pre-Seismic Network Activation: {model_name}\n(24-30 March 2026)", fontsize=16, fontweight='bold')
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_facecolor('#f0f0f5')
            
            # Map elements
            ax.scatter(EPICENTER[1], EPICENTER[0], marker='*', s=800, color='red', edgecolor='black', zorder=10, label='M7.3 Epicenter')
            
            for stn, (lat, lon) in STATIONS.items():
                if stn not in audit_results or not audit_results[stn]: continue
                probs = [d[key] for d in audit_results[stn]]
                if not probs: continue
                
                # Use the latest probability in the window for the "Current Status" dot
                # Use the max probability for the "Alarm Chain" rings
                curr_prob = probs[-1]
                max_prob = max(probs)
                
                # Threshold Logic for Dissertation (High Selective Tiering)
                # Green: < 0.50, Orange: 0.50-0.75, Red: > 0.75
                if curr_prob > 0.75: color = 'red'; label_stn = 'ALERT'
                elif curr_prob > 0.50: color = 'orange'; label_stn = 'Warning'
                else: color = 'green'; label_stn = 'Normal'
                
                ax.scatter(lon, lat, s=300, color=color, edgecolor='black', linewidth=1.5, zorder=10)
                ax.text(lon + 0.3, lat + 0.3, stn, fontsize=10, fontweight='bold', bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray'))
                
                # Plot "Alarm Chain" for all days
                for p in probs:
                    circle = plt.Circle((lon, lat), p * 2.5, color=color, alpha=0.04, fill=True)
                    ax.add_patch(circle)

            ax.set_xlabel('Longitude', fontsize=12)
            ax.set_ylabel('Latitude', fontsize=12)
            
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "bitung_spatiotemporal_alert_map.png", dpi=300)
        plt.close()

    def run_plot_2_timeline(self, audit_results):
        print("Generating Plot 2: Comparative Activation Timeline...")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12), dpi=300, sharex=True)
        
        stn = 'TNT' # Best station
        data = audit_results[stn]
        dates = [d['date'].strftime('%d %b') for d in data]
        v2_probs = [d['prob_v2'] for d in data]
        v3_probs = [d['prob_v3'] for d in data]
        
        # Panel 1: Probabilities
        ax1.plot(dates, v2_probs, marker='o', linewidth=4, color='#e63946', label='ScalogramV2 Baseline', alpha=0.8)
        ax1.plot(dates, v3_probs, marker='s', linewidth=4, color='#1d3557', label='ScalogramV3 (Gated & Calibrated)')
        
        # Dual Threshold Lines
        ax1.axhline(0.50, color='#e63946', linestyle='--', linewidth=2, alpha=0.6, label='V2 Threshold (0.50)')
        ax1.axhline(0.30, color='#1d3557', linestyle='-.', linewidth=2, alpha=0.9, label='V3 Threshold (0.30)')
        
        ax1.set_ylabel('Detection Probability', fontsize=14, fontweight='bold')
        ax1.set_title(f"Forensic Activation Timeline: Station {stn} (Ternate)", fontsize=18, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=12)
        ax1.grid(True, alpha=0.2)
        
        # Panel 2: Cosmic Weather
        kp_vals = [self.kp_lookup.get(d['date'], 0) for d in data]
        dst_vals = [self.dst_lookup.get(d['date'], 0) for d in data]
        
        ax2_b = ax2.twinx()
        line_kp = ax2.plot(dates, kp_vals, color='#fca311', linewidth=2, linestyle='--', label='Kp Index (Geomagnetic Storm)')
        line_dst = ax2_b.plot(dates, dst_vals, color='#14213d', linewidth=2, label='Dst Index (Ring Current)')
        
        ax2.set_ylabel('Kp Index', color='#fca311', fontsize=12, fontweight='bold')
        ax2_b.set_ylabel('Dst Index (nT)', color='#14213d', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Pre-Seismic Window (March 2026)', fontsize=14)
        
        # Highlight lead-time
        ax1.axvspan(dates[0], dates[-1], color='gray', alpha=0.1, label='Pre-Seismic (3-9d)')
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "bitung_activation_timeline.png", dpi=300)
        plt.close()

    def run_plot_3_saliency(self, stn='TNT', date=datetime(2026, 3, 28)):
        print(f"Generating Plot 3: Physics Sunglasses Verification ({stn} @ {date.date()})...")
        with GeomagneticDataFetcher() as fetcher:
            raw = fetcher.fetch_data(date, stn)
            tensor = self.get_tensor(raw)
            if tensor is None: return
            
            # 1. Saliency Map (V3)
            tensor.requires_grad = True
            det, mag, azm = self.model_v3(tensor, torch.tensor([[0.5, -0.5]]).to(self.device)) # sample cosmic
            
            # Backward from detection class 1 (Seismic)
            score = det[0, 1]
            self.model_v3.zero_grad()
            score.backward()
            
            saliency = torch.abs(tensor.grad).squeeze(0).cpu().numpy()
            saliency = np.mean(saliency, axis=0) # Average over H, D, Z
            
            # 2. Extract Cosmic Attention Mask
            with torch.no_grad():
                # We need to hook or manually compute the mask
                # In forward pass: cosmic_attention = self.cosmic_mlp(x_cosmic)
                # Let's recreate it manually for the plot
                kp, dst = self.kp_lookup.get(date, 0)/9.0, np.tanh(self.dst_lookup.get(date, 0)/50.0)
                cosmic_in = torch.tensor([[kp, dst]], dtype=torch.float32).to(self.device)
                mask = self.model_v3.cosmic_mlp(cosmic_in).cpu().numpy().flatten()

            # Plotting
            fig = plt.figure(figsize=(18, 12), dpi=300)
            gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.6])
            
            # A: Scalogram Original
            ax0 = fig.add_subplot(gs[0, 0])
            ax0.set_title("Original Scalogram (3-Channel Fusion)", fontsize=14, fontweight='bold')
            ax0.imshow(tensor[0, 0].detach().cpu().numpy(), aspect='auto', cmap='magma')
            ax0.set_ylabel('Frequency (Scales)')
            
            # B: Saliency Map
            ax1 = fig.add_subplot(gs[0, 1])
            ax1.set_title("V3 Saliency Map (Focus Areas for Detection)", fontsize=14, fontweight='bold')
            im_sal = ax1.imshow(saliency, aspect='auto', cmap='jet')
            plt.colorbar(im_sal, ax=ax1)
            
            # C: Cosmic Equalizer Bar Chart
            ax2 = fig.add_subplot(gs[1, :])
            ax2.set_title(f"Cosmic Gating Mask [Physics Sunglasses] @ {date.date()}", fontsize=16, fontweight='bold')
            ax2.bar(range(512), mask, color='#457b9d', alpha=0.8, label='Channel Gain (0.0=Suppressed, 1.0=Active)')
            ax2.axhline(0.5, color='red', linestyle='--', alpha=0.5)
            ax2.set_xlabel('Feature Channel (EfficientNet Latent Space)', fontsize=12)
            ax2.set_ylabel('Attention Weight', fontsize=12)
            ax2.set_ylim(0, 1.1)
            ax2.legend()
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f"bitung_physics_sunglasses_proof_{stn}.png", dpi=300)
            plt.close()

    def run_visualizer(self):
        print("Starting Bitung Visualizer Pipeline...")
        audit_results = {}
        
        with GeomagneticDataFetcher() as fetcher:
            for stn in STATIONS:
                audit_results[stn] = []
                for dt in tqdm(DATE_RANGE, desc=f"Processing {stn}"):
                    raw = fetcher.fetch_data(dt, stn)
                    tensor = self.get_tensor(raw)
                    if tensor is not None:
                        # Cosmic features
                        kp = self.kp_lookup.get(dt, 0) / 9.0
                        dst = np.tanh(self.dst_lookup.get(dt, 0) / 50.0)
                        cosmic = torch.tensor([[kp, dst]], dtype=torch.float32).to(self.device)
                        
                        with torch.no_grad():
                            d2, _, _ = self.model_v2(tensor)
                            p2 = torch.softmax(d2, dim=1)[0, 1].item()
                            d3, _, _ = self.model_v3(tensor, cosmic)
                            p3 = torch.softmax(d3, dim=1)[0, 1].item()
                            
                        audit_results[stn].append({'date': dt, 'prob_v2': p2, 'prob_v3': p3})

        self.run_plot_1_map(audit_results)
        self.run_plot_2_timeline(audit_results)
        self.run_plot_3_saliency('TNT', datetime(2026, 3, 28))
        print("Visual Proof Generation Complete. Files saved to d:\\multi\\scalogramv3\\case_study_plots")

if __name__ == "__main__":
    vis = BitungVisualizer()
    vis.run_visualizer()
