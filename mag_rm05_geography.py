# -*- coding: utf-8 -*-
"""
RM0.5 — Geophysical Coverage Audit
====================================
Tujuan: Apakah 18 stasiun cukup untuk magnitude study di Indonesia?
Audit: latitude, geomagnetic_lat, distance to seismic zones, coverage geometry.
"""

import json, math, datetime, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE = Path('D:/multi/scalogramv3')
DBG  = BASE / 'debug'
OUT  = DBG / 'mag_v2b_rm0'
FIG  = OUT / 'figures'
FIG.mkdir(exist_ok=True)

# ── Available stations (from RM0 probe) ─────────────────────────────────────
STATIONS_AVAILABLE = {
    'GTO': (-0.556, 123.141), 'ALR': (-8.144, 124.590),
    'CLP': (-7.719, 109.015), 'SCN': (-0.546, 100.298),
    'MLB': ( 4.049,  96.248), 'SBG': ( 5.877,  95.338),
    'YOG': (-7.731, 110.354), 'LWK': (-1.000, 122.784),
    'SMG': (-7.669, 131.579), 'SKB': (-7.074, 106.531),
    'TRT': (-7.705, 112.635), 'PLU': (-0.620, 119.859),
    'KPY': (-3.680, 102.582), 'LPS': (-5.789, 105.583),
    'SRG': (-6.171, 106.051), 'LUT': (-8.220, 116.407),
    'SMI': (-7.669, 131.579), 'TNT': ( 0.813, 127.367),
}

# Stations NOT available (for completeness map)
STATIONS_MISSING = {
    'GSI': (1.304, 97.576), 'AMB': (-3.676, 128.111),
    'BTN': None, 'TND': (1.295, 124.925), 'MJB': None, 'LWA': (-5.017, 104.058),
}

# ── Major seismic zones (approximate centroids) ──────────────────────────────
SEISMIC_ZONES = {
    'Sumatra_Trench':       (-3.0, 100.0),
    'Java_Trench':          (-9.0, 111.0),
    'Banda_Sea':            (-5.5, 127.0),
    'Sulawesi':             (-2.0, 121.0),
    'Maluku':               (-3.5, 128.5),
    'Papua':                (-5.0, 140.0),
    'Flores_Sunda':         (-8.5, 121.5),
    'North_Molucca':        (2.0, 127.5),
}

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    dphi = math.radians(lat2-lat1); dlam = math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlam/2)**2
    return 2*R*math.asin(math.sqrt(a))

def geomag_lat_proxy(lat, lon):
    """IGRF dipole approximation for Indonesia."""
    return float(lat + 11.5*math.cos(math.radians(lon-291.5)))

# =============================================================================
# Build comprehensive station table
# =============================================================================
rows = []
for stn, (lat, lon) in STATIONS_AVAILABLE.items():
    gmlat = geomag_lat_proxy(lat, lon)
    dist_to_zones = {z: round(haversine(lat,lon,zl,zo),0)
                     for z,(zl,zo) in SEISMIC_ZONES.items()}
    min_zone = min(dist_to_zones, key=dist_to_zones.get)
    min_dist = dist_to_zones[min_zone]

    rows.append({
        'station':            stn,
        'latitude':           lat,
        'longitude':          lon,
        'geomag_lat':         round(gmlat, 2),
        'available':          True,
        'dist_sumatra_km':    dist_to_zones['Sumatra_Trench'],
        'dist_java_km':       dist_to_zones['Java_Trench'],
        'dist_banda_km':      dist_to_zones['Banda_Sea'],
        'dist_sulawesi_km':   dist_to_zones['Sulawesi'],
        'dist_maluku_km':     dist_to_zones['Maluku'],
        'dist_papua_km':      dist_to_zones['Papua'],
        'nearest_zone':       min_zone,
        'nearest_dist_km':    min_dist,
        'dobrovolsky_M7_km':  round(10**(0.43*7.0),0),   # ~2900 km for M7
        'inside_dobrovolsky_M7': min_dist < 10**(0.43*7.0),
    })

for stn, coord in STATIONS_MISSING.items():
    if coord is None: continue
    lat, lon = coord
    rows.append({
        'station': stn, 'latitude': lat, 'longitude': lon,
        'available': False, 'nearest_zone': 'N/A', 'nearest_dist_km': None,
    })

df = pd.DataFrame(rows)
avail = df[df['available']==True].copy()

print('='*70)
print('  RM0.5 — GEOPHYSICAL COVERAGE AUDIT')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print('='*70)

# Coverage statistics
print(f'\n  Available stations: {len(avail)}')
print(f'  Latitude range: {avail["latitude"].min():.2f}°N to {avail["latitude"].max():.2f}°N')
print(f'  Longitude range: {avail["longitude"].min():.2f}°E to {avail["longitude"].max():.2f}°E')
print(f'  Geomag lat range: {avail["geomag_lat"].min():.2f}° to {avail["geomag_lat"].max():.2f}°')

# Distance to seismic zones
print(f'\n  Distance to seismic zones (mean km):')
for zone in ['Sumatra_Trench','Java_Trench','Banda_Sea','Sulawesi','Maluku','Papua']:
    col = f'dist_{zone.lower().split("_")[0]}_km'
    if col in avail.columns:
        print(f'    {zone:<25}: {avail[col].mean():.0f} km mean  '
              f'(min={avail[col].min():.0f}, max={avail[col].max():.0f})')

# Dobrovolsky radius coverage
d_m5 = 10**(0.43*5.0)
d_m6 = 10**(0.43*6.0)
d_m7 = 10**(0.43*7.0)
print(f'\n  Dobrovolsky radii:')
print(f'    M5.0: {d_m5:.0f} km  M6.0: {d_m6:.0f} km  M7.0: {d_m7:.0f} km')

for mag, d_km in [(5.0,d_m5),(6.0,d_m6),(7.0,d_m7)]:
    # For each seismic zone, how many stations are within Dobrovolsky radius?
    zone_coverage = {}
    for z,(zl,zo) in SEISMIC_ZONES.items():
        n_in = sum(1 for _,r in avail.iterrows()
                   if haversine(r['latitude'],r['longitude'],zl,zo) <= d_km)
        zone_coverage[z] = n_in
    min_cov = min(zone_coverage.values())
    print(f'    M{mag} ({d_km:.0f}km): min={min_cov} stations/zone  '
          f'max={max(zone_coverage.values())}  mean={np.mean(list(zone_coverage.values())):.1f}')

# Geographic convex hull area (proxy for network coverage)
try:
    pts = avail[['longitude','latitude']].values
    hull = ConvexHull(pts)
    # Area in deg² (approx km² at center)
    lat_c = avail['latitude'].mean()
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * math.cos(math.radians(lat_c))
    area_km2 = hull.volume * km_per_deg_lat * km_per_deg_lon
    print(f'\n  Network convex hull area: ~{area_km2:,.0f} km²')
except Exception:
    area_km2 = None

# Spatial gaps analysis
print(f'\n  Per-station nearest zone and distance:')
print(f'  {"Station":<8} {"Lat":>7} {"Lon":>8} {"GeomagLat":>10} {"Nearest Zone":<25} {"Dist(km)":>9}')
print('  ' + '-'*73)
for _,r in avail.sort_values('nearest_dist_km').iterrows():
    print(f'  {r["station"]:<8} {r["latitude"]:>7.2f} {r["longitude"]:>8.2f} '
          f'{r["geomag_lat"]:>10.2f} {r["nearest_zone"]:<25} {r["nearest_dist_km"]:>9.0f}')

# Save
df.to_csv(OUT/'RM0_5_STATION_GEOGRAPHY.csv', index=False)
print(f'\n  Saved: RM0_5_STATION_GEOGRAPHY.csv')

# =============================================================================
# Visualization
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
fig.suptitle('RM0.5: Station Geography & Seismic Zone Coverage', fontsize=12, fontweight='bold')

# Panel 1: Indonesia map with stations + seismic zones
ax = axes[0]
colors_avail = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(avail)))

for i, (_, r) in enumerate(avail.sort_values('nearest_dist_km').iterrows()):
    ax.scatter(r['longitude'], r['latitude'], s=100, zorder=4,
               color=colors_avail[i], edgecolors='black', linewidths=0.7)
    ax.annotate(r['station'], (r['longitude'], r['latitude']+0.4),
                fontsize=7, ha='center', color='black')

for stn, coord in STATIONS_MISSING.items():
    if coord is None: continue
    ax.scatter(coord[1], coord[0], s=80, marker='x', color='red',
               zorder=3, linewidths=1.5)
    ax.annotate(stn, (coord[1], coord[0]+0.4), fontsize=7, ha='center', color='red')

for z,(zl,zo) in SEISMIC_ZONES.items():
    ax.scatter(zo, zl, s=120, marker='*', color='orange', zorder=5,
               edgecolors='darkred', linewidths=0.7)
    ax.annotate(z.replace('_','\n'), (zo+0.3, zl), fontsize=6, color='darkred')
    # Dobrovolsky M6 circle
    theta = np.linspace(0, 2*np.pi, 60)
    r_deg = d_m6 / 111.32
    ax.plot(zo + r_deg*np.cos(theta), zl + r_deg*np.sin(theta),
            '--', color='orange', alpha=0.3, lw=0.8)

ax.set_xlim(90, 145); ax.set_ylim(-12, 8)
ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
ax.set_title('Station Network (green=available, x=missing)\n* = Seismic zones, dashed = Dobrovolsky M6')
ax.set_facecolor('#e8f4f8')
ax.grid(True, alpha=0.3)

# Panel 2: Distance distribution
ax = axes[1]
zones_plot = ['Sumatra_Trench','Java_Trench','Banda_Sea','Sulawesi','Maluku']
zone_dists = []
for z in zones_plot:
    col = f'dist_{z.lower().split("_")[0]}_km'
    if col in avail.columns:
        zone_dists.append(avail[col].values)

if zone_dists:
    bp = ax.boxplot(zone_dists, labels=[z.replace('_','\n') for z in zones_plot],
                    patch_artist=True, notch=False)
    colors_box = ['#2166ac','#74add1','#fee090','#f46d43','#d73027']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.axhline(d_m6, color='orange', linestyle='--', lw=1.5, label=f'Dobrovolsky M6 ({d_m6:.0f}km)')
    ax.axhline(d_m7, color='green', linestyle='--', lw=1.5, label=f'Dobrovolsky M7 ({d_m7:.0f}km)')
    ax.set_ylabel('Distance to Seismic Zone (km)')
    ax.set_title('Distance Distribution per Seismic Zone')
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(FIG/'rm05_geography.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {FIG}/rm05_geography.png')

# =============================================================================
# Readiness verdict
# =============================================================================
# Check coverage gaps
min_zone_stations = min(
    sum(1 for _,r in avail.iterrows()
        if haversine(r['latitude'],r['longitude'],zl,zo) <= d_m7)
    for z,(zl,zo) in SEISMIC_ZONES.items()
)
all_zones_covered = min_zone_stations >= 3  # at least 3 stations per zone at M7

verdict = {
    'n_stations': len(avail),
    'lat_range': [float(avail['latitude'].min()), float(avail['latitude'].max())],
    'lon_range': [float(avail['longitude'].min()), float(avail['longitude'].max())],
    'dobrovolsky_M7_min_stations_per_zone': min_zone_stations,
    'all_major_zones_covered_M7': bool(all_zones_covered),
    'network_area_km2': round(area_km2,0) if area_km2 else None,
    'GEOGRAPHIC_COVERAGE_SUFFICIENT': bool(all_zones_covered and len(avail) >= 15),
}
json.dump(verdict, open(OUT/'RM0_5_VERDICT.json','w'), indent=2)

print('\n' + '='*70)
print('  RM0.5 VERDICT')
print('='*70)
print(f'  N stations available:           {len(avail)}')
print(f'  Min stations per zone (M7):     {min_zone_stations}')
print(f'  All zones covered at M7:        {all_zones_covered}')
print(f'  Geographic coverage adequate:   {verdict["GEOGRAPHIC_COVERAGE_SUFFICIENT"]}')
print(f'\n  → PROCEED TO SWA1')
print('='*70)
