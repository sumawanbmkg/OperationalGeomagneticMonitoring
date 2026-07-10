#!/usr/bin/env python3
"""
fix_2026_labels.py — Cross-match 2026 earthquake catalog with HDF5 files and correct labels
"""

import os
import sys
import logging
import h5py
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

DATA_2026_DIR = Path("2026")
SCALOGRAM_DIR = DATA_2026_DIR / "scalogram"

def load_earthquake_catalog():
    """Load earthquake catalog from EQ*.2026.csv files"""
    logger.info("Loading earthquake catalog...")
    
    csv_files = sorted(DATA_2026_DIR.glob("EQ*.2026.csv"))
    if not csv_files:
        logger.warning("No EQ*.csv files found")
        return pd.DataFrame()
    
    frames = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, comment='#', on_bad_lines='skip')
            df.columns = [c.strip().strip('"') for c in df.columns]
            frames.append(df)
            logger.info(f"  Loaded {f.name}: {len(df)} events")
        except Exception as e:
            logger.warning(f"  Failed to load {f.name}: {e}")
    
    if not frames:
        return pd.DataFrame()
    
    catalog = pd.concat(frames, ignore_index=True)
    
    # Standardize columns
    rename_map = {}
    for col in catalog.columns:
        cl = col.lower()
        if 'date' in cl and 'time' in cl:
            rename_map[col] = 'datetime'
        elif 'magnitude' in cl:
            rename_map[col] = 'magnitude'
    catalog = catalog.rename(columns=rename_map)
    
    # Parse dates
    if 'datetime' in catalog.columns:
        catalog['datetime'] = pd.to_datetime(catalog['datetime'], errors='coerce')
        catalog['date'] = catalog['datetime'].dt.date
    
    logger.info(f"Total events in catalog: {len(catalog)}")
    return catalog

def get_events_by_date(catalog):
    """Create dictionary of events grouped by date for fast lookup"""
    events_by_date = {}
    for _, row in catalog.iterrows():
        if pd.notna(row.get('date')):
            date_key = str(row['date']).replace('-', '')  # Format: YYYYMMDD
            if date_key not in events_by_date:
                events_by_date[date_key] = []
            events_by_date[date_key].append({
                'magnitude': float(row.get('magnitude', 0.0)),
                'azimuth': float(row.get('Azimuth Gap', 0.0))  # Use Azimuth Gap as proxy
            })
    return events_by_date

def fix_h5_file(file_path, events_by_date):
    """Update HDF5 file label_event if date matches earthquake catalog"""
    try:
        station_code = file_path.name.split('_')[1]  # Extract station from filename
        date_str = file_path.name.split('_')[2].split('.')[0]  # Extract date: YYYYMMDD
        
        # Check if date has events
        if date_str not in events_by_date:
            return False, None
        
        events = events_by_date[date_str]
        if not events:
            return False, None
        
        # Get first event (or average if multiple)
        event_magnitude = np.mean([e['magnitude'] for e in events])
        event_azimuth = np.mean([e['azimuth'] for e in events]) if events[0]['azimuth'] > 0 else 0.0
        
        # Update HDF5 file
        with h5py.File(str(file_path), 'r+') as hf:
            grp = hf['daily'][station_code]
            
            # Update label_event to 1
            old_label = int(grp['label_event'][0])
            grp['label_event'][0] = 1
            
            # Update magnitude if available
            if event_magnitude > 0:
                grp['label_mag'][0] = event_magnitude
            
            # Update azimuth if available
            if event_azimuth > 0:
                grp['label_azm'][0] = event_azimuth
        
        return True, {
            'station': station_code,
            'date': date_str,
            'magnitude': event_magnitude,
            'azimuth': event_azimuth,
            'old_label': old_label
        }
        
    except Exception as e:
        logger.debug(f"Error processing {file_path.name}: {e}")
        return False, None

def main():
    logger.info("=" * 70)
    logger.info("🔧 PHASE 14: 2026 DATASET FORENSICS & LABEL CORRECTION")
    logger.info("=" * 70)
    
    # Step 1: Load catalog
    catalog = load_earthquake_catalog()
    if catalog.empty:
        logger.error("No earthquake catalog loaded. Aborting.")
        return
    
    # Step 2: Create lookup dictionary
    events_by_date = get_events_by_date(catalog)
    logger.info(f"Events mapped to {len(events_by_date)} unique dates")
    
    # Step 3: Scan and fix HDF5 files
    logger.info("")
    logger.info("📂 [INVESTIGATION] Scanning HDF5 files...")
    h5_files = sorted(SCALOGRAM_DIR.glob("scalogram_*.h5"))
    
    fixed_count = 0
    total_count = len(h5_files)
    fixed_files = []
    
    for i, h5_file in enumerate(h5_files):
        if (i + 1) % 100 == 0:
            logger.info(f"  Processed {i+1}/{total_count} files ({fixed_count} fixed)")
        
        success, info = fix_h5_file(h5_file, events_by_date)
        if success:
            fixed_count += 1
            fixed_files.append(info)
    
    # Step 4: Report results
    logger.info("")
    logger.info("=" * 70)
    logger.info("📊 FORENSIC REPORT")
    logger.info("=" * 70)
    logger.info(f"Total HDF5 files scanned: {total_count}")
    logger.info(f"Files with matching earthquake events: {fixed_count}")
    logger.info(f"Correction rate: {100*fixed_count/total_count:.1f}%")
    logger.info("")
    
    if fixed_files:
        logger.info("Sample of corrected files:")
        for info in fixed_files[:10]:
            logger.info(f"  {info['station']}/{info['date']}: Mw={info['magnitude']:.2f}, Az={info['azimuth']:.1f}°")
        if len(fixed_files) > 10:
            logger.info(f"  ... and {len(fixed_files)-10} more")
    
    logger.info("")
    logger.info("✅ LABEL CORRECTION COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Next step: Run blind test again with python run_blind_test_2026.py")
    logger.info("=" * 70)

if __name__ == "__main__":
    main()
