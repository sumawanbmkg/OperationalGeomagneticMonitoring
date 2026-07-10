"""H2.1C-Final: Event-to-Station Multiplicity Audit"""
import pandas as pd, numpy as np
from math import radians, sin, cos, sqrt, atan2

EARTH_R = 6371.0
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * EARTH_R * atan2(sqrt(a), sqrt(1-a))

cat = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv')
stn = pd.DataFrame({
    'station': ['SCN','MLB','YOG','SBG'],
    'lat': [-0.5459, 4.0490, -7.7312, 5.8768],
    'lon': [100.2980, 96.2477, 110.3540, 95.3382]
})

m45 = cat[cat['Magnitude'] >= 4.5].copy()
print(f'M>=4.5 events in effective catalog: {len(m45)}')

n_stations_per_event = []
for _, ev in m45.iterrows():
    dists = [haversine(ev['Latitude'], ev['Longitude'], r['lat'], r['lon']) for _, r in stn.iterrows()]
    n_stations_per_event.append(sum(1 for d in dists if d <= 300))

nst = np.array(n_stations_per_event)
print(f'\nEvents within 300km to >=1 effective station: {(nst > 0).sum()}')

print('\nStation multiplicity distribution:')
for i in range(1, 5):
    cnt = (nst == i).sum()
    print(f'  {i} station(s): {cnt:>5d} events ({cnt/len(m45)*100:.2f}%)')

print(f'\n  Mean stations/event: {nst.mean():.3f}')
print(f'  Median stations/event: {np.median(nst):.1f}')
print(f'  Max stations/event: {nst.max()}')

print('\nEvents within 300km per station:')
for _, r in stn.iterrows():
    dists = [haversine(ev['Latitude'], ev['Longitude'], r['lat'], r['lon']) for _, ev in m45.iterrows()]
    cnt = sum(1 for d in dists if d <= 300)
    print(f'  {r["station"]}: {cnt} events')

all4 = (nst == 4).sum()
print(f'\nEvents affecting ALL 4 stations: {all4} ({all4/len(m45)*100:.1f}%)')
if all4 > 0:
    idx = np.where(nst == 4)[0]
    mags = m45.iloc[idx]['Magnitude']
    print(f'  Mag range: {mags.min():.1f} - {mags.max():.1f}')
    print(f'  Mag median: {mags.median():.1f}')
    print(f'  Distances:')
    for _, r in stn.iterrows():
        dists = [haversine(m45.iloc[i]['Latitude'], m45.iloc[i]['Longitude'], r['lat'], r['lon']) for i in idx]
        print(f'    {r["station"]}: {min(dists):.0f} - {max(dists):.0f} km')
    # Show first few event IDs
    print(f'  Sample event IDs: {m45.iloc[idx]["event_id"].head(10).tolist()}')
