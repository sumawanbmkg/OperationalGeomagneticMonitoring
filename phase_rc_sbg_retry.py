#!/usr/bin/env python3
"""
PHASE-RC — SBG 2025 Targeted Retry
Only fetch SBG station for 137 missing dates (2025-03-13 to 2025-07-28).
Saves to recovered/2025_full/ to patch existing 2025 dataset.
"""
import os
import sys
import json
import logging
import time
from datetime import datetime, timedelta
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'intial'))
from geomagnetic_fetcher import GeomagneticDataFetcher

STATION = 'SBG'
# 137 missing dates: 2025-03-13 to 2025-07-28
MISSING_DATES = [
    datetime(2025, 3, 13) + timedelta(days=i)
    for i in range(138)  # Jul 13 + 137 days = Jul 28
]
# But NOT Jul 18 (that one succeeded)
MISSING_DATES = [d for d in MISSING_DATES if d != datetime(2025, 7, 18)]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_BASE = os.path.join(BASE_DIR, 'recovered', '2025_full')
LOG_FILE = os.path.join(BASE_DIR, 'phase_rc_sbg_retry.log')
PROGRESS_FILE = os.path.join(BASE_DIR, 'recovered', '2025_full', '_progress.json')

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
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {"completed": {}, "stats": {"total": 0, "success": 0, "failed": 0, "skipped": 0}}

def save_progress(progress):
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2, default=str)

def main():
    progress = load_progress()
    completed = progress["completed"]
    stats = progress["stats"]

    logger.info(f"{'='*60}")
    logger.info(f"PHASE-RC — SBG 2025 Targeted Retry")
    logger.info(f"{'='*60}")
    logger.info(f"Target: {STATION}, {len(MISSING_DATES)} missing dates to retry")
    logger.info(f"Save: {SAVE_BASE}")

    # Pre-filter: only dates still marked as missing or not in progress
    to_retry = []
    already_done = 0
    for d in MISSING_DATES:
        key = f"{STATION}_{d.strftime('%Y%m%d')}"
        if key in completed and completed[key] == "ok":
            already_done += 1
            continue
        to_retry.append(d)

    logger.info(f"Already ok: {already_done}, Still need: {len(to_retry)}")

    if not to_retry:
        logger.info("Nothing to retry. Exiting.")
        return

    os.makedirs(SAVE_BASE, exist_ok=True)
    fetcher = GeomagneticDataFetcher(use_local=False, prefer_compressed=True)
    t_start = time.time()

    try:
        fetcher.connect()
        logger.info("Connected to BMKG server")

        for i, current_date in enumerate(to_retry):
            date_str = current_date.strftime('%Y-%m-%d')
            date_folder = current_date.strftime('%Y%m%d')
            progress_key = f"{STATION}_{date_folder}"

            try:
                data = fetcher.fetch_data(current_date, station=STATION)

                if data is not None:
                    filename = f"{STATION}_{date_folder}.npz"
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
                    logger.info(f"[{i+1}/{len(to_retry)}] OK  {STATION} {date_str}")
                else:
                    completed[progress_key] = "missing"
                    stats["failed"] += 1
                    logger.warning(f"[{i+1}/{len(to_retry)}] MISS {STATION} {date_str}")

                stats["total"] += 1

                # Save progress every 10 files
                if stats["total"] % 10 == 0:
                    progress["completed"] = completed
                    progress["stats"] = stats
                    save_progress(progress)

                    elapsed = time.time() - t_start
                    rate = stats["total"] / elapsed if elapsed > 0 else 0
                    remaining = len(to_retry) - stats["total"]
                    eta_sec = remaining / rate if rate > 0 else 0
                    logger.info(
                        f"PROGRESS: {stats['total']}/{len(to_retry)} | "
                        f"OK={stats['success']} MISS={stats['failed']} | "
                        f"Rate={rate:.1f}/s ETA={eta_sec:.0f}s"
                    )

            except Exception as e:
                completed[progress_key] = f"error: {str(e)[:80]}"
                stats["failed"] += 1
                stats["total"] += 1
                logger.error(f"[{i+1}/{len(to_retry)}] ERR {STATION} {date_str}: {e}")

                # Save on error too
                progress["completed"] = completed
                progress["stats"] = stats
                save_progress(progress)

        # Final save
        progress["completed"] = completed
        progress["stats"] = stats
        save_progress(progress)

        elapsed = time.time() - t_start
        logger.info(f"{'='*60}")
        logger.info(f"SBG 2025 RETRY COMPLETE")
        logger.info(f"Attempted: {stats['total']}")
        logger.info(f"Success: {stats['success']}")
        logger.info(f"Failed: {stats['failed']}")
        logger.info(f"Time: {elapsed/60:.1f} minutes")
        logger.info(f"{'='*60}")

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
