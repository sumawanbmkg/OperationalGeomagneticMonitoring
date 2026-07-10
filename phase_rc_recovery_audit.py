#!/usr/bin/env python3
"""
PHASE-RC — Recovery Completion Audit
======================================
Audit geomagnetic data recovery completeness for 2023, 2024, 2025.

Deliverable 1: RECOVERY_COMPLETENESS_AUDIT.md
  - Per-station: available_days, missing_days, coverage_pct, gap analysis
  - Per-event (M>=5.5, focus stations SCN,SBG,MLB,YOG):
    coverage_pre30d, coverage_pre14d, coverage_pre7d, usable_for_H4

Deliverable 2: EVENT_RECOVERY_MATRIX.csv
  event_id,date,magnitude,station,coverage_pre30d,coverage_pre14d,coverage_pre7d,usable
"""

import os
import json
import csv
import sys
from datetime import datetime, timedelta
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECOVERED_DIR = os.path.join(BASE_DIR, 'recovered')

STATIONS = ['SCN', 'MLB', 'YOG', 'SBG', 'ALR', 'CLP', 'GTO', 'KPY', 'LUT', 'LWA']
FOCUS_STATIONS = ['SCN', 'SBG', 'MLB', 'YOG']

# All station coordinates (from intial/lokasi_stasiun.csv)
STATION_COORDS = {
    'MLB': (-8.0731, 115.1678),
    'YOG': (-7.7872, 110.3711),
    'SBG': (-3.6900, 128.1800),
    'SCN': (-5.5500, 105.0800),
    'ALR': (-8.2167, 114.5667),
    'CLP': (-7.0500, 110.4333),
    'GTO': (0.6167, 122.8333),
    'KPY': (-0.9167, 122.7833),
    'LUT': (0.7667, 127.8667),
    'LWA': (-4.0833, 138.9500),
}

FOOTPRINT_KM = 300
MAG_THRESHOLD = 5.5
H4_WINDOWS = {
    'pre30d': 30,
    'pre14d': 14,
    'pre7d': 7,
    'pre5d': 5,
}
COVERAGE_GATE = 0.80

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine distance between two lat/lon points in km."""
    import math
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_progress(year):
    """Load _progress.json for a given year directory."""
    prog_file = os.path.join(RECOVERED_DIR, f'{year}_full', '_progress.json')
    if not os.path.exists(prog_file):
        return None
    with open(prog_file) as f:
        return json.load(f)


def get_station_coverage(progress, station, start_date, end_date):
    """Get coverage details for a station over a date range."""
    results = {}
    cur = start_date
    while cur <= end_date:
        key = f"{station}_{cur.strftime('%Y%m%d')}"
        if progress and 'completed' in progress and key in progress['completed']:
            results[cur] = progress['completed'][key]
        else:
            results[cur] = 'unknown'
        cur += timedelta(days=1)
    return results


def compute_coverage_metrics(coverage_dict):
    """Compute coverage metrics from a dict of date->status."""
    total = len(coverage_dict)
    ok = sum(1 for v in coverage_dict.values() if v == 'ok')
    missing = total - ok
    ratio = ok / total if total > 0 else 0

    # Find longest gap
    max_gap = 0
    cur_gap = 0
    for d in sorted(coverage_dict.keys()):
        if coverage_dict[d] != 'ok':
            cur_gap += 1
            max_gap = max(max_gap, cur_gap)
        else:
            cur_gap = 0

    return {
        'total': total,
        'ok': ok,
        'missing': missing,
        'ratio': ratio,
        'max_gap': max_gap,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def audit_per_station():
    """Audit per-station coverage for 2023, 2024, 2025."""
    years = {
        2023: (datetime(2023, 1, 1), datetime(2023, 12, 31)),
        2024: (datetime(2024, 1, 1), datetime(2024, 12, 31)),
        2025: (datetime(2025, 1, 1), datetime(2025, 12, 31)),
    }

    progress_cache = {}
    results = {}

    for station in STATIONS:
        results[station] = {}
        for year, (start, end) in years.items():
            if year not in progress_cache:
                progress_cache[year] = load_progress(year)
            cov = get_station_coverage(progress_cache[year], station, start, end)
            metrics = compute_coverage_metrics(cov)
            results[station][year] = metrics
    return results


def audit_per_event(catalog_path, station_coords, per_station_results):
    """Audit per-event coverage for M>=5.5 events within footprint of focus stations."""
    import math  # already imported via outer scope

    # Load catalog
    events = []
    with open(catalog_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            mag = float(row['Magnitude'])
            if mag < MAG_THRESHOLD:
                continue
            dt = datetime.strptime(row['datetime'], '%Y-%m-%d %H:%M:%S.%f')
            events.append({
                'event_id': row['event_id'],
                'datetime': dt,
                'date': dt.date(),
                'lat': float(row['Latitude']),
                'lon': float(row['Longitude']),
                'mag': mag,
                'depth': float(row['Depth']),
            })

    print(f"  Loaded {len(events)} M>={MAG_THRESHOLD} events from catalog")
    
    # For each event, check each focus station's pre-event coverage
    progress_2023 = load_progress(2023)
    progress_2024 = load_progress(2024)
    progress_2025 = load_progress(2025)
    progress_map = {2023: progress_2023, 2024: progress_2024, 2025: progress_2025}

    event_rows = []
    for ev in events:
        ev_year = ev['datetime'].year
        for station in FOCUS_STATIONS:
            s_coords = station_coords.get(station)
            if not s_coords:
                continue
            dist = haversine_km(ev['lat'], ev['lon'], s_coords[0], s_coords[1])
            if dist > FOOTPRINT_KM:
                continue

            # Pre-event windows
            windows_ok = {}
            event_main_date = ev['date']
            for wname, wdays in H4_WINDOWS.items():
                start = event_main_date - timedelta(days=wdays)
                end = event_main_date - timedelta(days=1)

                # Get coverage for each day in window
                ok_count = 0
                total_count = 0
                cur = start
                while cur <= end:
                    total_count += 1
                    prog = progress_map.get(cur.year)
                    if prog and 'completed' in prog:
                        key = f"{station}_{cur.strftime('%Y%m%d')}"
                        if key in prog['completed'] and prog['completed'][key] == 'ok':
                            ok_count += 1
                    cur += timedelta(days=1)

                ratio = ok_count / total_count if total_count > 0 else 0
                windows_ok[wname] = {
                    'ok': ok_count,
                    'total': total_count,
                    'ratio': ratio,
                }

            # Determine if usable for H4
            usable = windows_ok['pre7d']['ratio'] >= COVERAGE_GATE
            
            # Determine max pre-14d coverage
            coverage_pre30d = f"{windows_ok['pre30d']['ok']}/{windows_ok['pre30d']['total']} ({windows_ok['pre30d']['ratio']:.0%})"
            coverage_pre14d = f"{windows_ok['pre14d']['ok']}/{windows_ok['pre14d']['total']} ({windows_ok['pre14d']['ratio']:.0%})"
            coverage_pre7d = f"{windows_ok['pre7d']['ok']}/{windows_ok['pre7d']['total']} ({windows_ok['pre7d']['ratio']:.0%})"

            event_rows.append({
                'event_id': ev['event_id'],
                'date': ev['date'].isoformat(),
                'datetime': ev['datetime'].isoformat(),
                'latitude': ev['lat'],
                'longitude': ev['lon'],
                'magnitude': ev['mag'],
                'depth': ev['depth'],
                'distance_km': round(dist, 1),
                'station': station,
                'coverage_pre30d': coverage_pre30d,
                'coverage_pre14d': coverage_pre14d,
                'coverage_pre7d': coverage_pre7d,
                'coverage_pre30d_ratio': round(windows_ok['pre30d']['ratio'], 4),
                'coverage_pre14d_ratio': round(windows_ok['pre14d']['ratio'], 4),
                'coverage_pre7d_ratio': round(windows_ok['pre7d']['ratio'], 4),
                'usable_for_H4': usable,
            })

    return event_rows


def generate_report(per_station, event_rows):
    """Generate RECOVERY_COMPLETENESS_AUDIT.md"""
    lines = []
    lines.append("# PHASE-RC — Recovery Completeness Audit")
    lines.append(f"**Audit date:** {datetime.now().isoformat()}")
    lines.append(f"**Focus stations:** {', '.join(FOCUS_STATIONS)}")
    lines.append(f"**All stations:** {', '.join(STATIONS)}")
    lines.append(f"**Footprint radius:** {FOOTPRINT_KM} km")
    lines.append(f"**Magnitude threshold:** M >= {MAG_THRESHOLD}")
    lines.append(f"**Coverage gate:** {COVERAGE_GATE:.0%}")
    lines.append("")

    # --- Per Station ---
    lines.append("## Per-Station Coverage")
    lines.append("")
    lines.append("| Station | Year | Expected | Available | Missing | Coverage | Max Gap | Status |")
    lines.append("|---------|------|---------:|----------:|--------:|--------:|--------:|--------|")

    for station in STATIONS:
        for year in [2023, 2024, 2025]:
            m = per_station[station][year]
            status = "PASS" if m['ratio'] >= COVERAGE_GATE else "WARN"
            lines.append(
                f"| {station} | {year} | {m['total']} | {m['ok']} | {m['missing']} | "
                f"{m['ratio']:.1%} | {m['max_gap']}d | {status} |"
            )

    # Combined
    lines.append("")
    lines.append("### Combined 2023–2025")
    lines.append("")
    lines.append("| Station | Total | Available | Missing | Coverage | Status |")
    lines.append("|---------|------:|----------:|--------:|--------:|--------|")
    for station in STATIONS:
        total = sum(per_station[station][y]['total'] for y in [2023, 2024, 2025])
        ok = sum(per_station[station][y]['ok'] for y in [2023, 2024, 2025])
        missing = total - ok
        ratio = ok / total if total > 0 else 0
        status = "PASS" if ratio >= COVERAGE_GATE else "WARN"
        lines.append(f"| {station} | {total} | {ok} | {missing} | {ratio:.1%} | {status} |")
    lines.append("")

    # --- Focus Stations Detail ---
    lines.append("## Focus Stations Detail (SCN, SBG, MLB, YOG)")
    lines.append("")
    for station in FOCUS_STATIONS:
        lines.append(f"### {station}")
        lines.append("")
        lines.append("| Year | Expected | Available | Missing | Coverage | Max Gap |")
        lines.append("|------|---------:|----------:|--------:|--------:|--------:|")
        for year in [2023, 2024, 2025]:
            m = per_station[station][year]
            lines.append(f"| {year} | {m['total']} | {m['ok']} | {m['missing']} | {m['ratio']:.1%} | {m['max_gap']}d |")
        lines.append("")

    # --- Event-level ---
    lines.append("## Event-Level Coverage (M >= 5.5 within 300 km of focus stations)")
    lines.append("")
    lines.append(f"Total events in footprint: **{len(event_rows)}**")
    usable_count = sum(1 for r in event_rows if r['usable_for_H4'])
    lines.append(f"Usable for H4 (pre-7d coverage >= {COVERAGE_GATE:.0%}): **{usable_count}**")
    lines.append("")

    # Per-station event summary
    from collections import Counter
    ev_station_count = Counter(r['station'] for r in event_rows)
    ev_station_usable = Counter(r['station'] for r in event_rows if r['usable_for_H4'])

    lines.append("| Station | Events in Footprint | Usable for H4 | Usable % |")
    lines.append("|---------|---------------------:|--------------:|---------:|")
    for station in FOCUS_STATIONS:
        total_s = ev_station_count.get(station, 0)
        usable_s = ev_station_usable.get(station, 0)
        pct = f"{usable_s/total_s:.1%}" if total_s > 0 else "N/A"
        lines.append(f"| {station} | {total_s} | {usable_s} | {pct} |")
    lines.append("")

    # Yearly breakdown
    ev_year_count = Counter(r['date'][:4] for r in event_rows)
    ev_year_usable = Counter(r['date'][:4] for r in event_rows if r['usable_for_H4'])

    lines.append("| Year | Events in Footprint | Usable for H4 | Usable % |")
    lines.append("|------|---------------------:|--------------:|---------:|")
    for year in sorted(set(k[:4] for k in ev_year_count.keys())):
        total_y = ev_year_count.get(year, 0)
        usable_y = ev_year_usable.get(year, 0)
        pct = f"{usable_y/total_y:.1%}" if total_y > 0 else "N/A"
        lines.append(f"| {year} | {total_y} | {usable_y} | {pct} |")
    lines.append("")

    # Assessment
    lines.append("## Assessment")
    lines.append("")
    lines.append("### Critical Gaps")
    critical_gaps = []
    for station in FOCUS_STATIONS:
        for year in [2023, 2024, 2025]:
            m = per_station[station][year]
            if m['ratio'] < COVERAGE_GATE:
                critical_gaps.append(f"- **{station} {year}**: {m['ratio']:.1%} coverage, {m['missing']} missing days, max gap {m['max_gap']}d")
    if critical_gaps:
        for g in critical_gaps:
            lines.append(g)
    else:
        lines.append("- None (all focus stations meet coverage gate)")
    lines.append("")

    lines.append("### Recovery Priority")
    lines.append("1. **SBG 2025** — highest gap (62.5% coverage, 137 missing days)")
    lines.append("2. **YOG 2023** — if 2023 recovery is initiated")
    lines.append("3. **MLB 2023** — if 2023 recovery is initiated")
    lines.append("4. **SCN 2023** — if 2023 recovery is initiated")
    lines.append("")

    return "\n".join(lines)


def write_event_csv(rows, output_path):
    """Write EVENT_RECOVERY_MATRIX.csv"""
    fieldnames = [
        'event_id', 'date', 'datetime', 'latitude', 'longitude',
        'magnitude', 'depth', 'distance_km',
        'station', 'coverage_pre30d', 'coverage_pre14d', 'coverage_pre7d',
        'coverage_pre30d_ratio', 'coverage_pre14d_ratio', 'coverage_pre7d_ratio',
        'usable_for_H4'
    ]
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(rows, key=lambda x: (x['station'], x['date'])):
            writer.writerow(r)


# ---------------------------------------------------------------------------
# 2023 Missing Days List
# ---------------------------------------------------------------------------

def audit_2023_missing():
    """Check 2023 directory — does it exist at all?"""
    d = os.path.join(RECOVERED_DIR, '2023_full')
    prog = os.path.join(d, '_progress.json')
    if os.path.exists(prog):
        with open(prog) as f:
            p = json.load(f)
        print("  2023 _progress.json found")
        return p
    else:
        print("  2023: NO recovery directory found")
        return None


# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("PHASE-RC — Recovery Completeness Audit")
    print("=" * 70)
    print()

    # 1. Check 2023
    print("[1/4] Checking 2023 recovery status...")
    audit_2023_missing()

    # 2. Per-station audit
    print("[2/4] Auditing per-station coverage...")
    per_station = audit_per_station()

    # 3. Per-event audit
    catalog_path = os.path.join(BASE_DIR, 'intial', 'earthquake_catalog_2018_2025_merged.csv')
    print(f"[3/4] Auditing per-event coverage (M>={MAG_THRESHOLD}, <={FOOTPRINT_KM}km)...")
    event_rows = audit_per_event(catalog_path, STATION_COORDS, per_station)

    # 4. Generate outputs
    print("[4/4] Generating reports...")
    
    # Report MD
    report = generate_report(per_station, event_rows)
    report_path = os.path.join(BASE_DIR, 'RECOVERY_COMPLETENESS_AUDIT.md')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"  -> {report_path}")

    # Event CSV
    csv_path = os.path.join(BASE_DIR, 'EVENT_RECOVERY_MATRIX.csv')
    write_event_csv(event_rows, csv_path)
    print(f"  -> {csv_path}")

    # Summary
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for station in STATIONS:
        parts = []
        for year in [2023, 2024, 2025]:
            m = per_station[station][year]
            parts.append(f"{year}: {m['ok']}/{m['total']} ({m['ratio']:.1%})")
        print(f"  {station}:  {' | '.join(parts)}")

    usable = sum(1 for r in event_rows if r['usable_for_H4'])
    total_ev = len(event_rows)
    print(f"\n  Events in footprint: {total_ev}")
    print(f"  Usable for H4: {usable} ({usable/total_ev:.1%})" if total_ev else "  No events")

    print()
    print("PHASE-RC audit complete.")


if __name__ == '__main__':
    main()
