#!/usr/bin/env python3
"""
CR1D-1 — Pilot Recovery
Fetch geomagnetic data for January 2024 from MLB, YOG, SBG stations via BMKG server.
Data saved as compressed .npz files for further ULF1 processing.
"""

import os
import sys
import logging
from datetime import datetime, timedelta
import numpy as np

# Add intial directory to path to import geomagnetic_fetcher
sys.path.append(os.path.join(os.path.dirname(__file__), 'intial'))
from geomagnetic_fetcher import GeomagneticDataFetcher

# Configuration
STATIONS = ['MLB', 'YOG', 'SBG']
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 1, 31)
SAVE_BASE = os.path.join(os.path.dirname(__file__), 'recovered', '2024_01')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), 'cr1d_1_pilot_recovery.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Main recovery function."""
    logger.info("Starting CR1D-1 Pilot Recovery for January 2024")
    logger.info(f"Stations: {STATIONS}")
    logger.info(f"Date range: {START_DATE.date()} to {END_DATE.date()}")
    
    # Create save directory
    os.makedirs(SAVE_BASE, exist_ok=True)
    logger.info(f"Save directory: {SAVE_BASE}")
    
    # Initialize fetcher (remote mode)
    fetcher = GeomagneticDataFetcher(use_local=False, prefer_compressed=True)
    
    try:
        fetcher.connect()
        logger.info("Connected to BMKG server")
        
        total_days = (END_DATE - START_DATE).days + 1
        total_attempts = len(STATIONS) * total_days
        success_count = 0
        fail_count = 0
        
        current_date = START_DATE
        while current_date <= END_DATE:
            date_str = current_date.strftime('%Y-%m-%d')
            date_folder = current_date.strftime('%Y%m%d')
            
            for station in STATIONS:
                try:
                    logger.info(f"Fetching {station} for {date_str}")
                    data = fetcher.fetch_data(current_date, station=station)
                    
                    if data is not None:
                        # Save as compressed .npz
                        filename = f"{station}_{date_folder}.npz"
                        filepath = os.path.join(SAVE_BASE, filename)
                        
                        # Prepare data for saving
                        save_dict = {
                            'Hcomp': data['Hcomp'],
                            'Dcomp': data['Dcomp'],
                            'Zcomp': data['Zcomp'],
                            'Xcomp': data['Xcomp'],
                            'Ycomp': data['Ycomp'],
                            'IXcomp': data['IXcomp'],
                            'IYcomp': data['IYcomp'],
                            'TempS': data['TempS'],
                            'TempP': data['TempP'],
                            'Voltage': data['Voltage'],
                            'Time': data['Time'],
                            'date': data['date'],
                            'station': data['station']
                        }
                        
                        np.savez_compressed(filepath, **save_dict)
                        logger.info(f"Saved {filename} ({data['stats']['valid_samples']} samples, {data['stats']['coverage']:.1f}% coverage)")
                        success_count += 1
                    else:
                        logger.warning(f"No data found for {station} on {date_str}")
                        fail_count += 1
                        
                except Exception as e:
                    logger.error(f"Error fetching {station} for {date_str}: {e}")
                    fail_count += 1
            
            current_date += timedelta(days=1)
        
        logger.info(f"Recovery complete. Success: {success_count}/{total_attempts}, Failed: {fail_count}/{total_attempts}")
        
    finally:
        fetcher.disconnect()
        logger.info("Disconnected from server")

if __name__ == '__main__':
    main()
