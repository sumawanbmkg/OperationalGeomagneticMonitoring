"""Check if pre-event windows for E27-E30 have local data."""
import pandas as pd
import os
from datetime import datetime, timedelta

# Event dates
events = {
    'E27': '2024-05-28',
    'E28': '2025-04-07',
    'E29': '2025-05-11',
    'E30': '2025-08-23',
}

stations = ['SCN', 'SBG', 'MLB', 'YOG']
base = r'd:\multi\missing\mdata2'

print('=== Pre-event data check (7-day window) ===')
print()

for ev_id, ev_date_str in events.items():
    ev_date = datetime.strptime(ev_date_str, '%Y-%m-%d')
    window_start = ev_date - timedelta(days=7)
    
    print(f'{ev_id}: event={ev_date_str}, window={window_start.date()} to {ev_date.date()}')
    
    for stn in stations:
        stn_dir = os.path.join(base, stn)
        if not os.path.isdir(stn_dir):
            print(f'  {stn}: DIR NOT FOUND')
            continue
        
        # List all files and filter by date in pre-event window
        all_files = os.listdir(stn_dir)
        in_window = []
        for f in all_files:
            # Extract date from filename like S240521.SCN
            parts = f.split('.')
            if len(parts) >= 2:
                date_part = parts[0][1:]  # Remove 'S' prefix
                try:
                    fdate = datetime.strptime(date_part, '%y%m%d')
                    if window_start <= fdate <= ev_date:
                        in_window.append(f)
                except:
                    pass
        
        status = 'OK' if in_window else 'MISSING'
        print(f'  {stn}: {len(in_window)} files [{status}]')
        if in_window:
            print(f'    files: {", ".join(sorted(in_window)[:5])}{"..." if len(in_window) > 5 else ""}')
    print()
