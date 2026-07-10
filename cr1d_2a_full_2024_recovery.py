#!/usr/bin/env python3
"""
CR1D-2A — Full 2024 Recovery (10 Stations)
Fetch geomagnetic data for all of 2024 from 10 BMKG stations.
Data saved as compressed .npz files for ULF1 processing + coverage audit.

Stations: SCN, MLB, YOG, SBG, ALR, CLP, GTO, KPY, LUT, LWA
Period: 2024-01-01 to 2024-12-31 (366 days — leap year)
"""

import os
import sys
import json
import logging
import time
from datetime import datetime, timedelta
import numpy as np

# Add intial directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'intial'))
from geomagnetic_fetcher import GeomagneticDataFetcher

# ═══════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════
STATIONS = ['SCN', 'MLB', 'YOG', 'SBG', 'ALR', 'CLP', 'GTO', 'KPY', 'LUT', 'LWA']
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 12, 31)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_BASE = os.path.join(BASE_DIR, 'recovered', '2024_full')
LOG_FILE = os.path.join(BASE_DIR, 'cr1d_2a_full_2024.log')
PROGRESS_FILE = os.path.join(BASE_DIR, 'recovered', '2024_full', '_progress.json')

# ═══════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_progress():
    """Load existing progress to support resumption."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {"completed": {}, "stats": {"total": 0, "success": 0, "failed": 0, "skipped": 0}}


def save_progress(progress):
    """Save progress for crash recovery."""
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2, default=str)


def main():
    """Main recovery function with resume support."""
    total_days = (END_DATE - START_DATE).days + 1
    total_files = len(STATIONS) * total_days
    
    logger.info("=" * 60)
    logger.info("CR1D-2A — Full 2024 Recovery (10 Stations)")
    logger.info("=" * 60)
    logger.info(f"Stations: {STATIONS}")
    logger.info(f"Date range: {START_DATE.date()} to {END_DATE.date()} ({total_days} days)")
    logger.info(f"Total expected files: {total_files}")
    logger.info(f"Save directory: {SAVE_BASE}")
    
    # Load progress (resume support)
    progress = load_progress()
    completed = progress["completed"]
    stats = progress["stats"]
    already_done = sum(1 for key in completed if completed[key] == "ok")
    logger.info(f"Previously completed: {already_done}/{total_files}")
    
    os.makedirs(SAVE_BASE, exist_ok=True)
    
    # Connect
    fetcher = GeomagneticDataFetcher(use_local=False, prefer_compressed=True)
    t_start = time.time()
    
    try:
        fetcher.connect()
        logger.info("Connected to BMKG server")
        
        current_date = START_DATE
        while current_date <= END_DATE:
            date_str = current_date.strftime('%Y-%m-%d')
            date_folder = current_date.strftime('%Y%m%d')
            
            for station in STATIONS:
                progress_key = f"{station}_{date_folder}"
                
                # Skip if already done
                if progress_key in completed:
                    stats["skipped"] = stats.get("skipped", 0) + 1
                    current_date += timedelta(days=0)  # no-op, will increment at end
                    continue
                
                try:
                    data = fetcher.fetch_data(current_date, station=station)
                    
                    if data is not None:
                        filename = f"{station}_{date_folder}.npz"
                        filepath = os.path.join(SAVE_BASE, filename)
                        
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
                        completed[progress_key] = "ok"
                        stats["success"] += 1
                    else:
                        completed[progress_key] = "missing"
                        stats["failed"] += 1
                        logger.warning(f"No data: {station} {date_str}")
                    
                    stats["total"] += 1
                    
                    # Save progress every 30 files
                    if stats["total"] % 30 == 0:
                        progress["completed"] = completed
                        progress["stats"] = stats
                        save_progress(progress)
                        
                        elapsed = time.time() - t_start
                        done_count = stats["success"] + stats["failed"]
                        rate = done_count / elapsed if elapsed > 0 else 0
                        remaining = total_files - already_done - done_count
                        eta_min = remaining / rate / 60 if rate > 0 else 0
                        
                        logger.info(
                            f"PROGRESS: {done_count}/{total_files} "
                            f"({done_count/total_files*100:.1f}%) | "
                            f"OK={stats['success']} MISS={stats['failed']} | "
                            f"Rate={rate:.1f}/s ETA={eta_min:.0f}min"
                        )
                        
                except Exception as e:
                    completed[progress_key] = f"error: {str(e)[:80]}"
                    stats["failed"] += 1
                    stats["total"] += 1
                    logger.error(f"Error: {station} {date_str}: {e}")
            
            current_date += timedelta(days=1)
        
        # Final save
        progress["completed"] = completed
        progress["stats"] = stats
        save_progress(progress)
        
        elapsed = time.time() - t_start
        logger.info("=" * 60)
        logger.info("CR1D-2A COMPLETE")
        logger.info(f"Total files: {stats['total']}")
        logger.info(f"Success: {stats['success']}")
        logger.info(f"Failed/Missing: {stats['failed']}")
        logger.info(f"Skipped (already done): {stats.get('skipped', 0)}")
        logger.info(f"Time: {elapsed/60:.1f} minutes")
        logger.info(f"Data saved to: {SAVE_BASE}")
        logger.info("=" * 60)
        
    except KeyboardInterrupt:
        logger.info("Interrupted — saving progress...")
        progress["completed"] = completed
        progress["stats"] = stats
        save_progress(progress)
    finally:
        fetcher.disconnect()
        logger.info("Disconnected from server")


if __name__ == '__main__':
    main()
