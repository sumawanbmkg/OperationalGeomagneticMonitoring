import os
import requests
import json
import pandas as pd
from datetime import datetime
import time

def fetch_kp_data(start_date, end_date, output_dir):
    """
    Mengunduh data Indeks Kp historis dari API GFZ Potsdam 
    (Pusat Referensi Geofisika Global untuk Kp-Index).
    """
    print("="*60)
    print("SCALOGRAM_V3: HISTORICAL Kp-INDEX FETCHER (GFZ POTSDAM)")
    print("="*60)
    print(f"Mengunduh data observasi Kp dari {start_date} hingga {end_date}...")
    
    # URL Endpoint Resmi API JSON GFZ Potsdam
    url = f"https://kp.gfz-potsdam.de/app/json/?start={start_date}T00:00:00Z&end={end_date}T23:59:59Z&index=Kp"
    
    try:
        start_time = time.time()
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            
            timestamps = data.get('datetime', [])
            kp_values = data.get('Kp', [])
            
            if len(timestamps) != len(kp_values):
                print("Error: Inkonsistensi data dari server (panjang kolom tidak sama).")
                return
                
            print(f"Sukses! Berhasil mengunduh {len(timestamps)} baris observasi dalam {time.time() - start_time:.2f} detik.")
            
            # Membentuk DataFrame
            df = pd.DataFrame({
                'Date_Time_UTC': timestamps,
                'Kp_Index': kp_values
            })
            
            # Pembersihan Format Tanggal
            df['Date_Time_UTC'] = pd.to_datetime(df['Date_Time_UTC'])
            
            # Ekstraksi komponen untuk kemudahan Filter HDF5 nanti
            df['Date_Only'] = df['Date_Time_UTC'].dt.date
            df['Time_Only'] = df['Date_Time_UTC'].dt.time
            
            # Simpan ke CSV
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, "kp_index_2018_2026.csv")
            df.to_csv(output_path, index=False)
            
            print(f"\n[OK] Data tersimpan aman di: {output_path}")
            print(df.head(10))
            print("...")
            return output_path
            
        else:
            print(f"Gagal mengunduh! Server merespons dengan kode: {response.status_code}")
            
    except requests.exceptions.RequestException as e:
        print(f"Koneksi terputus ke server pusat GFZ Potsdam: {e}")

if __name__ == "__main__":
    # Direktori workspace Scalogram V3
    WORKSPACE_DIR = r"d:\multi\scalogramv3"
    
    # Rentang Dataset Nasional BMKG (2018 sd Q1 2026)
    START_DATE = "2018-01-01"
    END_DATE = "2026-06-30" # Extended to June 2026
    
    fetch_kp_data(START_DATE, END_DATE, WORKSPACE_DIR)
