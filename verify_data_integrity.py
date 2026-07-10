import os
import glob
from pathlib import Path

def verify_station_data(base_dir, stations, target_dates):
    """
    Verifies if .STN or .gz files exist for a list of stations over a date range.
    """
    print(f"Checking data integrity in: {base_dir}")
    print("-" * 60)

    results = {}

    for station in stations:
        station_gaps = []
        for date in target_dates:
            # Search in base_dir recursively for patterns like 2026-03-24_KPY.STN
            found = False

            # Try .STN
            if glob.glob(f"{base_dir}/**/{date}_{station}.STN", recursive=True):
                found = True
            # Try .gz
            elif glob.glob(f"{base_dir}/**/{date}_{station}.gz", recursive=True):
                found = True

            if not found:
                station_gaps.append(date)

        results[station] = station_gaps
        if station_gaps:
            print(f"[MISSING] Station {station}: Gaps on {', '.join(station_gaps)}")
        else:
            print(f"[OK] Station {station}: All dates present.")

    return results

if __name__ == "__main__":
    # Workspace configurations
    WORKSPACE = r"d:\multi\scalogramv3"
    # Target stations from audit reports
    STATIONS = ["TNT", "PLU", "KPY", "GTO", "LPS", "LUT", "LWA", "LWK", "MLB", "SBG", "SCN", "SKB", "SMI", "SRG", "SRO"]
    # Target dates from the Bitung audit (March 24-30, 2026)
    TARGET_DATES = [f"2026-03-{d:02d}" for d in range(24, 31)]

    gaps = verify_station_data(WORKSPACE, STATIONS, TARGET_DATES)

    print("\n--- FINAL INTEGRITY REPORT ---")
    total_gaps = sum(len(v) for v in gaps.values())
    print(f"Total missing files: {total_gaps}")
    if total_gaps == 0:
        print("STATUS: ALL CLEAR")
    else:
        print("STATUS: DATA GAPS DETECTED")
