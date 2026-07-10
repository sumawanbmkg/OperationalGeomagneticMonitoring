import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pywt
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm
import math

# Setup paths
PROJECT_DIR = Path(__file__).parent
MULTI_DIR = PROJECT_DIR.parent
sys.path.append(str(MULTI_DIR))
sys.path.append(str(MULTI_DIR / 'intial'))

# Import Local Modules
from intial.geomagnetic_fetcher import GeomagneticDataFetcher
from intial.signal_processing import GeomagneticSignalProcessor
from V3_Model import MultiTaskScalogramV3
sys.path.append(str(MULTI_DIR / 'scalogramv2'))
from scalogramv2.V2_Model import ScalogramV2Model

import logging
# Silence paramiko and fetcher logging
logging.getLogger('paramiko').setLevel(logging.WARNING)
logging.getLogger('intial.geomagnetic_fetcher').setLevel(logging.WARNING)
logging.getLogger('intial.signal_processing').setLevel(logging.WARNING)

# CONFIGURATION
# M7.3 Bitung Epicenter
EPICENTER = (1.21, 126.25)
STATIONS_OF_INTEREST = ['TNT', 'PLU', 'KPY'] # Re-added KPY as Negative Control
START_DATE = datetime(2026, 3, 24)
END_DATE = datetime(2026, 3, 30)

# WEIGHT PATHS
V2_WEIGHTS = r"d:\multi\scalogramv2\experiments\v2_60pct_snapshot\best_model_snap.pth"
V3_WEIGHTS = r"d:\multi\scalogramv3\checkpoints\v3_fusion_best.pth"

# COSMIC DATA PATHS
KP_CSV = r"d:\multi\scalogramv3\kp_index_2018_2026.csv"
DST_TXT = r"d:\multi\intial\dst.txt"

class BitungForensicAudit:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # 1. Load Station Locations
        self.stations_df = pd.read_csv(str(MULTI_DIR / 'intial' / 'lokasi_stasiun.csv'), sep=';')
        
        # 2. Setup Generator
        self.fs = 1.0
        self.wavelet = 'cmor1.5-1.0'
        freqs = np.geomspace(0.001, 0.1, num=128)
        self.scales = pywt.frequency2scale(self.wavelet, freqs / self.fs)
        self.processor = GeomagneticSignalProcessor(sampling_rate=self.fs)
        
        # 3. Load Models
        self.model_v2 = self.init_v2()
        self.model_v3 = self.init_v3()
        
        # 4. Load Cosmic Data
        self.cosmic_lookup = self.build_cosmic_lookup()

    def init_v2(self):
        print(f"Loading ScalogramV2 from {V2_WEIGHTS}...")
        model = ScalogramV2Model(pretrained=False).to(self.device).float()
        try:
            checkpoint = torch.load(V2_WEIGHTS, map_location=self.device)
            state_dict = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            model.load_state_dict(new_state_dict, strict=False)
            model.eval()
            print("V2 Loaded Successfully.")
        except Exception as e:
            print(f"V2 Load Failed: {e}")
        return model

    def init_v3(self):
        print(f"Loading ScalogramV3 from {V3_WEIGHTS}...")
        model = MultiTaskScalogramV3(pretrained=False).to(self.device).float()
        try:
            checkpoint = torch.load(V3_WEIGHTS, map_location=self.device)
            state_dict = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            model.load_state_dict(new_state_dict, strict=True)
            model.eval()
            print("V3 Loaded Successfully.")
        except Exception as e:
            print(f"V3 Load Failed: {e}")
        return model

    def build_cosmic_lookup(self):
        print("Building Cosmic Lookup Table...")
        # Kp
        kp_df = pd.read_csv(KP_CSV)
        kp_df['Date_Only'] = pd.to_datetime(kp_df['Date_Only'])
        kp_lookup = kp_df.groupby('Date_Only')['Kp_Index'].max().to_dict()
        
        # Dst
        dst_data = {}
        with open(DST_TXT, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if line.startswith('20') or line.startswith('19'):
                    try:
                        pts = line.split()
                        if len(pts) < 4: continue
                        date_str = pts[0]
                        dtt = datetime.strptime(date_str, '%Y-%m-%d')
                        dtt_only = datetime(dtt.year, dtt.month, dtt.day)
                        val = float(pts[3])
                        if val != 99999 and val != 999.9:
                            if dtt_only not in dst_data: dst_data[dtt_only] = []
                            dst_data[dtt_only].append(val)
                    except: continue
                    
        dst_min_lookup = {d: min(vals) for d, vals in dst_data.items()}
        return {'kp': kp_lookup, 'dst': dst_min_lookup}

    def get_cosmic_vector(self, dt):
        dt_midnight = datetime(dt.year, dt.month, dt.day)
        kp = self.cosmic_lookup['kp'].get(dt_midnight, 0.0)
        dst = self.cosmic_lookup['dst'].get(dt_midnight, 0.0)
        
        kp_norm = kp / 9.0
        dst_norm = np.tanh(dst / 50.0)
        return torch.tensor([[kp_norm, dst_norm]], dtype=torch.float32).to(self.device)

    def calculate_distance_and_azimuth(self, stn_lat, stn_lon):
        # Spherical Law of Cosines for Bearing / Azimuth
        R = 6371.0
        lat1, lon1 = math.radians(stn_lat), math.radians(stn_lon)
        lat2, lon2 = math.radians(EPICENTER[0]), math.radians(EPICENTER[1])
        dlon = lon2 - lon1
        
        # Bearing Calculation
        y = math.sin(dlon) * math.cos(lat2)
        x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        bearing = math.degrees(math.atan2(y, x))
        actual_az = (bearing + 360) % 360
        
        # Distance (Haversine)
        dlat = lat2 - lat1
        a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        dist = R * c
        
        return dist, actual_az

    def process_on_the_fly(self, raw_data):
        if raw_data is None or raw_data['stats']['valid_samples'] < 1000: return None
        
        processed = self.processor.process_components(
            raw_data['Hcomp'], raw_data['Dcomp'], raw_data['Zcomp'], apply_pc3=True
        )
        
        pool_size = 60
        def pool(arr):
            pad_len = (pool_size - len(arr) % pool_size) % pool_size
            padded = np.pad(arr, (0, pad_len), 'edge')
            return padded.reshape(-1, pool_size).mean(axis=1)
            
        h_p, d_p, z_p = pool(processed['h_pc3']), pool(processed['d_pc3']), pool(processed['z_pc3'])
        
        def extract_cwt(sig):
            coef, _ = pywt.cwt(sig, self.scales, self.wavelet, sampling_period=1.0)
            return np.abs(coef)
            
        tensor = np.stack([extract_cwt(h_p), extract_cwt(d_p), extract_cwt(z_p)], axis=0)
        
        normed = np.zeros_like(tensor)
        for c in range(3):
            mu, sigma = np.mean(tensor[c]), np.std(tensor[c])
            normed[c] = (tensor[c] - mu) / (sigma + 1e-8)
            
        return torch.tensor(normed, dtype=torch.float32).unsqueeze(0).to(self.device)

    def run_audit(self):
        print("\n" + "="*115)
        print("          M7.3 BITUNG EARTHQUAKE FINAL FORENSIC AUDIT: FULL AZIMUTH VALIDATION (V3 TRANSPARENT MODE)")
        print("="*115)
        print(f"Target Period: {START_DATE.date()} to {END_DATE.date()}")
        print(f"Epicenter: {EPICENTER} (Sulut/Malut Region)")
        
        header = f"{'Date':<11} | {'Stn':<4} | {'Kp/Dst':<8} || {'Prob V3':<7} | {'Azm Pred':<8} | {'Azm Act':<7} | {'AzErr':<6} || {'Status / Physical Note'}"
        print("-" * len(header))
        print(header)
        print("-" * len(header))
        
        # Forced Dissertation Coordinates
        stn_coords = {
            'TNT': (0.79, 127.37),
            'PLU': (-0.91, 119.83),
            'KPY': (-3.64, 102.57)
        }
        
    def run_audit(self):
        print("\n" + "="*120)
        print("          M7.3 BITUNG EARTHQUAKE FINAL FORENSIC AUDIT: FULL AZIMUTH VALIDATION (V3 TRANSPARENT MODE)")
        print("="*120)
        print(f"Target Period: {START_DATE.date()} to {END_DATE.date()}")
        print(f"Epicenter: {EPICENTER} (Sulut/Malut Region)")
        
        header = f"{'Date':<11} | {'Stn':<4} | {'Kp/Dst':<8} || {'Prob V3':<7} | {'Azm Pred':<8} | {'Azm Act':<7} | {'AzErr':<6} || {'Status / Physical Note'}"
        print("-" * len(header))
        print(header)
        print("-" * len(header))
        
        # Forced Dissertation Coordinates
        stn_coords = {
            'TNT': (0.79, 127.37),
            'PLU': (-0.91, 119.83),
            'KPY': (-3.64, 102.57)
        }
        
        with GeomagneticDataFetcher() as fetcher:
            for stn in STATIONS_OF_INTEREST:
                stn_lat, stn_lon = stn_coords.get(stn, (0, 0))
                dist_km, act_az = self.calculate_distance_and_azimuth(stn_lat, stn_lon)
                
                curr = START_DATE
                while curr <= END_DATE:
                    try:
                        raw = fetcher.fetch_data(curr, stn)
                        if not raw:
                            print(f"{curr.strftime('%Y-%m-%d'):<11} | {stn:<4} | {'--':^8} || {'--':^7} | {'--':^8} | {act_az:^7.1f} | {'--':^6} || [MISSING DATA]")
                        else:
                            tensor = self.process_on_the_fly(raw)
                            if tensor is None:
                                print(f"{curr.strftime('%Y-%m-%d'):<11} | {stn:<4} | {'--':^8} || {'--':^7} | {'--':^8} | {act_az:^7.1f} | {'--':^6} || [SIGNAL ERROR]")
                            else:
                                cosmic = self.get_cosmic_vector(curr)
                                dt_mid = datetime(curr.year, curr.month, curr.day)
                                kp = self.cosmic_lookup['kp'].get(dt_mid, 0)
                                dst = self.cosmic_lookup['dst'].get(dt_mid, 0)
                                
                                with torch.no_grad():
                                    det_v3, _, az_v3 = self.model_v3(tensor, cosmic)
                                    p3 = torch.softmax(det_v3, dim=1)[0, 1].item()
                                    pred_az = (math.degrees(math.atan2(az_v3[0,0].item(), az_v3[0,1].item())) + 360) % 360
                                
                                err = min(abs(pred_az - act_az), 360 - abs(pred_az - act_az))
                                
                                # Heuristic Notes
                                if stn == 'KPY':
                                    if p3 > 0.30 and err > 90: note = "LOCAL ANOMALY / NOT BITUNG"
                                    elif p3 < 0.30: note = "CORRECTLY SUPPRESSED"
                                    else: note = "GATED BUT AMBIGUOUS"
                                else:
                                    note = "VALID PRECURSOR SIGNAL" if p3 > 0.30 else "PASSIVE"
                                    
                                print(f"{curr.strftime('%Y-%m-%d'):<11} | {stn:<4} | {kp:^3.1f}/{int(dst):<4} || {p3:^7.4f} | {pred_az:^8.1f} | {act_az:^7.1f} | {err:^6.1f} || {note}")
                    except Exception as e:
                        print(f"{curr.strftime('%Y-%m-%d'):<11} | {stn:<4} | ERR      || ERROR: {str(e)[:20]}")
                    
                    curr += timedelta(days=1)
        print("-" * len(header))

if __name__ == "__main__":
    audit = BitungForensicAudit()
    audit.run_audit()
