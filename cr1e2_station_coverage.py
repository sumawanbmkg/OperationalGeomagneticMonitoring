"""Analyze paired event station coverage vs ULF2 feature station sets."""
import pandas as pd
import json

# Load paired events
evt = pd.read_csv(r'D:\multi\scalogramv3\cr1e2_paired_event_detail.csv')
print(f'Total events: {len(evt)}')

# Parse paired_stations string (may be quoted list)
def parse_stations(s):
    if pd.isna(s) or s == '':
        return []
    # remove quotes if any
    s = str(s).strip()
    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1]
    # split by comma
    return [x.strip() for x in s.split(',') if x.strip()]

evt['station_list'] = evt['paired_stations'].apply(parse_stations)
evt['n_from_list'] = evt['station_list'].str.len()
print('n_paired_stations matches list length?', (evt['n_paired_stations'] == evt['n_from_list']).all())

# Flatten all stations
from collections import Counter
all_stations = []
for lst in evt['station_list']:
    all_stations.extend(lst)
cnt = Counter(all_stations)
print('Station frequency in paired events:')
for sta, f in cnt.most_common():
    print(f'  {sta}: {f} ({f/len(evt)*100:.1f}%)')

# Unique stations in events
event_stations = set(all_stations)
print(f'Unique stations in events: {sorted(event_stations)}')

# Load historical ULF2 stations (from earlier)
hist_stations = {'ALR','CLP','GTO','KPY','LUT','LWA','MLB','SBG','SCN','YOG'}
# Load current ULF2 stations
curr_stations = {'ALR','GTO','KPY','SCN','SKB','SRG','TRT'}

print()
print('Historical ULF2 stations:', sorted(hist_stations))
print('Current ULF2 stations:   ', sorted(curr_stations))
print()
print('Event stations (in Historical):', sorted(event_stations & hist_stations))
print('Event stations (in Current):   ', sorted(event_stations & curr_stations))
print('Event stations NOT in Historical:', sorted(event_stations - hist_stations))
print('Event stations NOT in Current:   ', sorted(event_stations - curr_stations))

# For each event, see if all its stations are in current set
def all_in_current(sta_list):
    return all(sta in curr_stations for sta in sta_list)

evt['all_in_curr'] = evt['station_list'].apply(all_in_current)
print()
print(f'Events whose stations are ALL in current ULF2 set: {evt["all_in_curr"].sum()} / {len(evt)} ({evt["all_in_curr"].mean()*100:.1f}%)')
print(f'Events whose stations are ALL in historical ULF2 set: {(evt["station_list"].apply(lambda lst: all(sta in hist_stations for sta in lst))).sum()} / {len(evt)}')

# Show events that have stations outside current set
outside = evt[~evt['all_in_curr']]
if len(outside) > 0:
    print()
    print('Events with at least one station NOT in current ULF2 set:')
    for _, row in outside.head(10).iterrows():
        print(f"  {row['event_id']} stations:{row['paired_stations']} mag:{row['magnitude']:.2f}")
else:
    print()
    print('All events use only stations present in current ULF2 feature set.')

# Save summary
summary = {
    'total_events': int(len(evt)),
    'station_frequency': {sta: int(f) for sta, f in cnt.most_common()},
    'unique_event_stations': sorted(list(event_stations)),
    'historical_ulf2_stations': sorted(list(hist_stations)),
    'current_ulf2_stations': sorted(list(curr_stations)),
    'intersection_with_historical': sorted(list(event_stations & hist_stations)),
    'intersection_with_current': sorted(list(event_stations & curr_stations)),
    'events_all_in_current': int(evt['all_in_curr'].sum()),
    'events_all_in_current_pct': float(evt['all_in_curr'].mean()*100),
}
with open(r'D:\multi\scalogramv3\cr1e2_station_coverage.json','w') as f:
    json.dump(summary, f, indent=2)
print()
print('Saved station coverage summary to cr1e2_station_coverage.json')
