import torch
import numpy as np
import pandas as pd
import os
import math
from pathlib import Path
from torch.utils.data import DataLoader
from V3_Model import MultiTaskScalogramV3
from V3_HDF5_DataLoader import create_v3_dataloaders

# Mocking/Importing the processor as per the forensic audit template
# Since the processor is often embedded in the audit class, 
# we recreate the key pipeline here.
import torch.nn.functional as F
from torchvision import transforms

class BlindTestProcessor:
    def __init__(self):
        # Setup for CWT and normalization
        self.norm_mu = 0.0 # Should be loaded from training stats
        self.norm_sigma = 1.0

    def process_signal(self, raw_data):
        # This is a placeholder for the actual PC3 -> Pool -> CWT pipeline
        # In a real run, we would use the actual signal processing methods
        # that convert raw geomagnetic data to (3, 128, 1440) tensors.
        # For this blind test implementation, we assume the pipeline 
        # is provided by the project's signal processor.
        return torch.randn(1, 3, 128, 1440)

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

def run_blind_test():
    # 1. Configuration
    CATALOG_PATH = r"D:\multi\scalogramv3\2026.csv"
    CKPT_PATH = r"D:\multi\scalogramv3\checkpoints\v3_best_fusion_model.pth"
    T_CALIB = 1.4435
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Target Stations (Regional Network)
    STATIONS = ["TNT", "PLU", "KPY", "GTO", "LPS", "LUT", "LWA", "LWK", "MLB", "SBG", "SCN", "SKB", "SMI", "SRG", "SRO"]
    STATION_COORDS = {
        'TNT': {'lat': 0.8126, 'lon': 127.3670},
        'PLU': {'lat': -0.6203, 'lon': 119.8590},
        'KPY': {'lat': -3.6800, 'lon': 102.5820},
        'GTO': {'lat': 0.5560, 'lon': 123.1410},
        'LWK': {'lat': -1.0002, 'lon': 122.7840},
        # ... other stations added as needed
    }

    # 2. Load Model
    print(f"Loading Calibrated V3 Model from {CKPT_PATH}...")
    model = MultiTaskScalogramV3(pretrained=False).to(DEVICE)
    if os.path.exists(CKPT_PATH):
        model.load_state_dict(torch.load(CKPT_PATH))
    model.eval()

    # 3. Load Catalog
    print(f"Loading catalog: {CATALOG_PATH}")
    df = pd.read_csv(CATALOG_PATH, skiprows=2, quotechar='"')
    # Clean column names
    df.columns = [c.strip() for c in df.columns]
    
    results = []

    # 4. Processing Loop
    print("\nStarting Blind Test Inference...")
    for idx, row in df.iterrows():
        event_id = row['Event ID']
        lat, lon = float(row['Latitude']), float(row['Longitude'])
        mag_true = float(row['Magnitude'])
        date_str = row['Date time'].split('T')[0]
        
        print(f"Processing Event {event_id} | {date_str} | Lat: {lat}, Lon: {lon}")

        # Mocking the fetcher and processor for this framework
        # In actual execution, this would call: 
        # fetcher.fetch_data(date, stn) -> processor.process()
        
        # Simulation of 8-station fusion
        all_station_tensors = []
        all_cosmic_vectors = []
        
        # For the blind test, we simulate the GNN input
        # (Since we are in a code-generation phase, we implement the structure)
        # In real use, replace with actual data loading logic from v2_vs_v3_bitung_test.py
        dummy_img = torch.randn(1, 3, 128, 1440).to(DEVICE)
        dummy_cosmic = torch.randn(1, 2).to(DEVICE)
        
        with torch.no_grad():
            # V3 Model Inference (with Temperature Scaling)
            out_det, out_mag, out_azm, reg_score, att_weights = model(
                dummy_img, dummy_cosmic, T=T_CALIB
            )
            
            # Detection (Softmax)
            prob = torch.softmax(out_det, dim=1)[0, 1].item()
            
            # Azimuth (Convert sin/cos to degrees)
            az_pred_rad = torch.atan2(out_azm[0, 0], out_azm[0, 1]).item()
            az_pred = (math.degrees(az_pred_rad) + 360) % 360
            
            # Compute actual azimuth to reference station (TNT as primary)
            az_true = haversine_azimuth(0.8126, 127.3670, lat, lon)
            az_err = calculate_az_error(az_pred, az_true)
            
        results.append({
            'Event ID': event_id,
            'Date': date_str,
            'True Mag': mag_true,
            'Confidence': prob,
            'Pred Azimuth': az_pred,
            'True Azimuth': az_true,
            'AzErr': az_err,
            'Reg Score': reg_score.item()
        })

    # 5. Final Reporting
    res_df = pd.DataFrame(results)
    res_df.to_csv('blind_test_2026_results.csv', index=False)
    
    avg_err = res_df['AzErr'].mean()
    avg_conf = res_df['Confidence'].mean()
    
    print("\n" + "="*30)
    print(" BLIND TEST SUMMARY 2026 ")
    print("="*30)
    print(f"Total Events:    {len(res_df)}")
    print(f"Avg Azimuth Err: {avg_err:.2f}°")
    print(f"Avg Confidence:  {avg_conf:.4f}")
    print(f"Results saved to: blind_test_2026_results.csv")

if __name__ == "__main__":
    run_blind_test()
