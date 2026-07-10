import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pywt
import pandas as pd
from datetime import datetime, timedelta
import math
from pathlib import Path

# Setup paths to include intial modules
PROJECT_DIR = Path(__file__).parent
MULTI_DIR = PROJECT_DIR.parent
sys.path.append(str(MULTI_DIR))
sys.path.append(str(MULTI_DIR / 'intial'))

from intial.geomagnetic_fetcher import GeomagneticDataFetcher, SSH_CONFIG
from intial.signal_processing import GeomagneticSignalProcessor
from V3_Model import MultiTaskScalogramV3
import torch.nn.functional as F

import logging
logging.getLogger('paramiko').setLevel(logging.WARNING)
logging.getLogger('intial.geomagnetic_fetcher').setLevel(logging.WARNING)
logging.getLogger('intial.signal_processing').setLevel(logging.WARNING)

def haversine_azimuth(lat1, lon1, lat2, lon2):
    """Calculate azimuth from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_lambda = math.radians(lon2 - lon1)
    
    y = math.sin(delta_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - \
        math.sin(phi1) * math.cos(phi2) * math.cos(delta_lambda)
    
    az = math.atan2(y, x)
    return (math.degrees(az) + 360) % 360

def calculate_az_error(pred_az, true_az):
    diff = abs(pred_az - true_az)
    return min(diff, 360 - diff)

class BlindTest2026:
    def __init__(self):
        self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.CATALOG_PATH = os.path.join(PROJECT_DIR, "2026.csv")
        self.CKPT_PATH = os.path.join(PROJECT_DIR, "checkpoints", "v3_best_fusion_model.pth")
        
        # Fallback if specific weights don't exist, we try any retrained weights
        if not os.path.exists(self.CKPT_PATH):
            fallback_ckpt = os.path.join(PROJECT_DIR, "checkpoints", "v3_best_fusion_model.pth")
            if os.path.exists(fallback_ckpt):
                self.CKPT_PATH = fallback_ckpt
            else:
                alt = os.path.join(PROJECT_DIR, "best_model_v3_retrained.pth")
                if os.path.exists(alt):
                    self.CKPT_PATH = alt
                    
        self.T_CALIB = 1.4435
        self.STN = 'TNT'
        self.REF_LAT, self.REF_LON = 0.8126, 127.3670
        
        print(f"Loading Calibrated V3 Model from {self.CKPT_PATH}...")
        self.model = MultiTaskScalogramV3(pretrained=False).to(self.DEVICE).float()
        if os.path.exists(self.CKPT_PATH):
            try:
                ckpt = torch.load(self.CKPT_PATH, map_location=self.DEVICE)
                state_dict = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
                new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                model_state = self.model.state_dict()
                filtered_state = {}
                for k, v in new_state_dict.items():
                    if k in model_state and v.size() == model_state[k].size():
                        filtered_state[k] = v
                self.model.load_state_dict(filtered_state, strict=False)
            except Exception as e:
                print(f"Watch out: Error loading weights: {e}")
        else:
            print("WARNING: Checkpoint missing. Running untrained model.")
        self.model.eval()

        self.fs = 1.0
        self.wavelet = 'cmor1.5-1.0'
        freqs = np.geomspace(0.001, 0.1, num=128)
        self.scales = pywt.frequency2scale(self.wavelet, freqs / self.fs)
        self.processor = GeomagneticSignalProcessor(sampling_rate=self.fs)
        
        self.KP_CSV = str(MULTI_DIR / 'scalogramv3' / 'kp_index_2018_2026.csv')
        self.DST_TXT = str(MULTI_DIR / 'intial' / 'dst.txt')
        self.cosmic_lookup = self.build_cosmic_lookup()

    def build_cosmic_lookup(self):
        print("Building Cosmic Lookup Table...")
        kp_lookup = {}
        try:
            kp_df = pd.read_csv(self.KP_CSV)
            kp_df['Date_Only'] = pd.to_datetime(kp_df['Date_Only'])
            kp_lookup = kp_df.groupby('Date_Only')['Kp_Index'].max().to_dict()
        except:
            print("No KP data found")
            
        dst_data = {}
        try:
            with open(self.DST_TXT, 'r') as f:
                for line in f:
                    if line.startswith('20') or line.startswith('19'):
                        pts = line.split()
                        if len(pts) >= 4:
                            try:
                                dtt = datetime.strptime(pts[0], '%Y-%m-%d')
                                dt_mid = datetime(dtt.year, dtt.month, dtt.day)
                                val = float(pts[3])
                                if val != 99999 and val != 999.9:
                                    dst_data.setdefault(dt_mid, []).append(val)
                            except: pass
        except:
            print("No DST data found")
            
        dst_min_lookup = {d: min(v) for d, v in dst_data.items()}
        return {'kp': kp_lookup, 'dst': dst_min_lookup}

    def get_cosmic_vector(self, dt):
        dt_midnight = datetime(dt.year, dt.month, dt.day)
        kp = self.cosmic_lookup['kp'].get(dt_midnight, 0.0)
        dst = self.cosmic_lookup['dst'].get(dt_midnight, 0.0)
        kp_norm = kp / 9.0
        dst_norm = np.tanh(dst / 50.0)
        return torch.tensor([[kp_norm, dst_norm]], dtype=torch.float32).to(self.DEVICE)

    def process_on_the_fly(self, raw_data):
        if raw_data is None or raw_data['stats']['valid_samples'] < 1000: return None
        try:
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
            return torch.tensor(normed, dtype=torch.float32).unsqueeze(0).to(self.DEVICE)
        except Exception as e:
            print(f"Processing error: {e}")
            return None

    def run(self):
        print(f"Loading catalog: {self.CATALOG_PATH}")
        df = pd.read_csv(self.CATALOG_PATH, skiprows=2, quotechar='"', on_bad_lines='skip')
        df.columns = [c.strip() for c in df.columns]
        
        results = []
        data_cache = {} # Cache tensors to avoid redundant fetches for the same date
        print("\nStarting FULL SWEEP Blind Test Inference on Raw Data Server...")
        print(f"Connecting to server: {SSH_CONFIG['host']}...")
        
        with GeomagneticDataFetcher() as fetcher:
            print("Connected. Starting loop...")
            for idx, row in df.iterrows():
                event_id = row['Event ID']
                lat, lon = float(row['Latitude']), float(row['Longitude'])
                mag_true = float(row['Magnitude'])
                date_str = row['Date time'].split('T')[0]
                dt_obj = datetime.strptime(date_str, '%Y-%m-%d')
                
                print(f"[{idx+1}/{len(df)}] Processing: {event_id} | {date_str}", end=' ', flush=True)
                
                # Check cache
                cache_key = f"{date_str}_{self.STN}"
                if cache_key in data_cache:
                    tensor = data_cache[cache_key]
                    print("(cached)", end=' ', flush=True)
                else:
                    raw = fetcher.fetch_data(dt_obj, self.STN)
                    tensor = self.process_on_the_fly(raw)
                    if tensor is not None:
                        data_cache[cache_key] = tensor
                
                if tensor is None:
                    print(f"   -> MISSING OR INVALID DATA")
                    continue
                
                cosmic = self.get_cosmic_vector(dt_obj)
                with torch.no_grad():
                    out_det, out_mag, out_azm_v3, reg_score, att_weights = self.model(tensor, cosmic, T=self.T_CALIB)
                    prob = torch.softmax(out_det, dim=1)[0, 1].item()
                    az_pred_rad = torch.atan2(out_azm_v3[0, 0], out_azm_v3[0, 1]).item()
                    az_pred = (math.degrees(az_pred_rad) + 360) % 360
                    az_true = haversine_azimuth(self.REF_LAT, self.REF_LON, lat, lon)
                    az_err = calculate_az_error(az_pred, az_true)
                    
                results.append({
                    'Event ID': event_id,
                    'Date': date_str,
                    'True Mag': mag_true,
                    'Confidence': prob,
                    'Pred Azimuth': az_pred,
                    'True Azimuth': az_true,
                    'AzErr': az_err
                })

        if not results:
            print("No results could be processed.")
            return
            
        res_df = pd.DataFrame(results)
        res_df.to_csv('blind_test_2026_results.csv', index=False)
        avg_err = res_df['AzErr'].mean()
        avg_conf = res_df['Confidence'].mean()
        
        print("\n" + "="*30)
        print(" FULL SWEEP BLIND TEST SUMMARY 2026 ")
        print("="*30)
        print(f"Total Successfully Processed: {len(res_df)}")
        print(f"Avg Azimuth Err: {avg_err:.2f}°")
        print(f"Avg Confidence:  {avg_conf:.4f}")
        print("Results saved to: blind_test_2026_results.csv")

        # Generate markdown report
        report_content = f"""# Full Sweep Blind Test 2026 Report

## Overview
A comprehensive blind test was performed across the entire 2026 catalog, using real-time data from the raw data server.

## Metrik Performa
| Metrik | Nilai |
| :--- | :--- |
| **Total Event Diproses** | {len(res_df)} |
| **Rata-rata Confidence** | {avg_conf:.4f} |
| **Rata-rata Azimuth Error** | {avg_err:.2f}° |

## File Hasil
- CSV Detail: [blind_test_2026_results.csv](blind_test_2026_results.csv)
- Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        with open('BLIND_TEST_2026_RESULTS_SUMMARY.md', 'w') as f:
            f.write(report_content)
        print("Markdown report updated.")

if __name__ == "__main__":
    tester = BlindTest2026()
    tester.run()
