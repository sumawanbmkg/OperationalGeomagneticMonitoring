"""
HISTORICAL FEATURE INVENTORY
Audits: A (raw archive), B (pipeline re-runnability), C (event estimate)
"""
import os
import sys
from pathlib import Path
from collections import defaultdict
import json

ROOT = Path(r"d:/multi/scalogramv3")

results = {
    "audit_A_raw_archive": {},
    "audit_B_pipeline_runnability": {},
    "audit_C_event_estimate": {},
}

# ============================================================
# AUDIT A: Raw geomagnetic archive inventory
# ============================================================
print("=" * 60)
print("AUDIT A: RAW GEOMAGNETIC ARCHIVE")
print("=" * 60)

# Scan for HDF5 files
hdf5_files = []
for root, dirs, files in os.walk(ROOT):
    for f in files:
        if f.endswith(('.h5', '.hdf5', '.hdf')):
            full = os.path.join(root, f)
            try:
                size = os.path.getsize(full)
                hdf5_files.append((full, size))
            except:
                pass

# Group by year
hdf5_by_year = defaultdict(int)
hdf5_by_year_count = defaultdict(int)
for f, sz in hdf5_files:
    # Try to extract year from path
    for part in f.split(os.sep):
        if part.isdigit() and len(part) == 4:
            yr = int(part)
            if 2015 <= yr <= 2026:
                hdf5_by_year[yr] += sz
                hdf5_by_year_count[yr] += 1
                break

print(f"Total HDF5 files: {len(hdf5_files)}")
print(f"Total size: {sum(s for _,s in hdf5_files)/1e9:.2f} GB")
print("By year:")
for yr in sorted(hdf5_by_year.keys()):
    print(f"  {yr}: {hdf5_by_year_count[yr]} files, {hdf5_by_year[yr]/1e6:.1f} MB")

results["audit_A_raw_archive"]["hdf5_total"] = len(hdf5_files)
results["audit_A_raw_archive"]["hdf5_size_gb"] = sum(s for _,s in hdf5_files)/1e9
results["audit_A_raw_archive"]["hdf5_by_year"] = dict(hdf5_by_year)
results["audit_A_raw_archive"]["hdf5_by_year_count"] = dict(hdf5_by_year_count)

# Sample first 20 HDF5 files
print("\nSample HDF5 paths:")
for f, sz in hdf5_files[:20]:
    print(f"  {sz/1e6:.1f}MB  {f}")

# Scan for daily waveform / 1Hz archives
print("\n--- Looking for daily/1Hz data directories ---")
for sub in ['data', 'waveform', 'raw', 'archive', 'magnetometer', 'daily', 'scalogram']:
    target = ROOT / sub
    if target.exists():
        print(f"  EXISTS: {target}")
        try:
            for item in sorted(target.iterdir())[:5]:
                print(f"    {item.name}")
        except:
            pass

# Scan intial and 2026 subdirs
for sub in ['intial', '2026', 'initial']:
    target = ROOT / sub
    if target.exists():
        print(f"\n--- {sub}/ ---")
        for item in sorted(target.iterdir())[:20]:
            print(f"  {item.name}")

# ============================================================
# AUDIT B: Pipeline re-runnability check
# ============================================================
print("\n" + "=" * 60)
print("AUDIT B: PIPELINE RE-RUNNABILITY")
print("=" * 60)

# Check hardcoded dates in pipeline scripts
pipeline_scripts = [
    'ulf1_run_pipeline.py',
    'ulf1_window_loader.py',
    'ulf1_residualizer.py',
    'ulf1_audit.py',
    'ulf2_*.py',
    'ulf3_*.py',
    'ulf4_*.py',
    'mag_swa_v2.py',
]

hardcoded_findings = {}
for script_pattern in pipeline_scripts:
    if '*' in script_pattern:
        prefix = script_pattern.replace('*.py', '')
        for f in ROOT.glob(f"{prefix}*.py"):
            try:
                content = f.read_text(encoding='utf-8', errors='ignore')
                # Find year references
                years_found = []
                for line_num, line in enumerate(content.split('\n'), 1):
                    for yr in [2026, 2025, 2024, 2023, 2018]:
                        if f"'{yr}" in line or f'"{yr}' in line or f'{yr}-' in line:
                            years_found.append((line_num, line.strip()[:100]))
                            break
                if years_found:
                    hardcoded_findings[str(f.name)] = years_found[:5]
            except:
                pass
    else:
        f = ROOT / script_pattern
        if f.exists():
            try:
                content = f.read_text(encoding='utf-8', errors='ignore')
                years_found = []
                for line_num, line in enumerate(content.split('\n'), 1):
                    for yr in [2026, 2025, 2024, 2023, 2018]:
                        if f"'{yr}" in line or f'"{yr}' in line or f'{yr}-' in line:
                            years_found.append((line_num, line.strip()[:100]))
                            break
                if years_found:
                    hardcoded_findings[script_pattern] = years_found[:5]
            except:
                pass

print("Hardcoded year references in pipeline scripts:")
for script, findings in hardcoded_findings.items():
    print(f"\n  {script}:")
    for line_num, line in findings:
        print(f"    L{line_num}: {line}")

results["audit_B_pipeline_runnability"]["hardcoded_years"] = hardcoded_findings

# Check index data availability (AE, SYM-H, Kp, Dst)
print("\n--- Space weather index availability ---")
index_files = []
for pattern in ['*kp*', '*ae*', '*sym*', '*dst*', '*omni*']:
    for f in ROOT.glob(f"**/{pattern}"):
        if f.is_file():
            sz = f.stat().st_size
            index_files.append((str(f), sz))
            print(f"  {sz/1e3:.1f}KB  {f.name}")

results["audit_B_pipeline_runnability"]["index_files"] = index_files

# Check fetcher
fetcher = ROOT / "intial" / "geomagnetic_fetcher.py"
if fetcher.exists():
    print(f"\n  Fetcher: {fetcher} (exists)")
    content = fetcher.read_text(encoding='utf-8', errors='ignore')
    # Look for year params
    for line in content.split('\n')[:30]:
        print(f"    {line}")

# ============================================================
# AUDIT C: Event count estimate
# ============================================================
print("\n" + "=" * 60)
print("AUDIT C: EVENT COUNT ESTIMATE")
print("=" * 60)

# Look for catalog files
catalogs = []
for f in ROOT.glob("**/*.csv"):
    name = f.name.lower()
    if any(k in name for k in ['catalog', 'event', 'earthquake', 'mag']):
        sz = f.stat().st_size
        catalogs.append((str(f), sz))
        print(f"  {sz/1e3:.1f}KB  {f.name}")

results["audit_C_event_estimate"]["catalogs_found"] = catalogs

# Look for catalog in intial/
catalog_dir = ROOT / "intial"
if catalog_dir.exists():
    print(f"\n--- intial/ contents ---")
    for f in sorted(catalog_dir.glob("*.csv"))[:10]:
        print(f"  {f.name} ({f.stat().st_size/1e3:.1f}KB)")

# Look for catalog in 2026/
test_dir = ROOT / "2026"
if test_dir.exists():
    print(f"\n--- 2026/ contents ---")
    for f in sorted(test_dir.glob("*.csv"))[:10]:
        print(f"  {f.name} ({f.stat().st_size/1e3:.1f}KB)")

# Write report
report_path = ROOT / "HISTORICAL_FEATURE_INVENTORY.json"
with open(report_path, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\n\nReport written: {report_path}")
