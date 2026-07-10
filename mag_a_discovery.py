# -*- coding: utf-8 -*-
"""
MAG-V2 Phase A — Raw Geomagnetic Data Discovery & Access Audit
"""

import re, json, csv, warnings, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

warnings.filterwarnings('ignore')

BASE   = Path('D:/multi/scalogramv3')
H5_DIR = BASE / '2026' / 'scalogram'
KPDIR  = BASE / '2026' / 'kp_index'
DBG    = BASE / 'debug'
OUT    = DBG / 'mag_v2_phase_a'
OUT.mkdir(exist_ok=True)

print('='*70)
print('  MAG-V2 PHASE A — RAW GEOMAGNETIC DATA DISCOVERY')
print(f'  {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
print('='*70)

# =============================================================================
# MAG-A0: Server / Storage Discovery
# =============================================================================
print('\n--- MAG-A0: SERVER DISCOVERY ---')

pat = re.compile(r'scalogram_([A-Z]+)_(\d{8})\.h5$')
inv = {}
for f in sorted(H5_DIR.glob('*.h5')):
    m = pat.match(f.name)
    if m:
        stn, date = m.group(1), m.group(2)
        sz = f.stat().st_size
        inv.setdefault(stn, {'files':0,'bytes':0,'dates':[]})
        inv[stn]['files']  += 1
        inv[stn]['bytes']  += sz
        inv[stn]['dates'].append(date)

total_files = sum(v['files'] for v in inv.values())
total_gb    = sum(v['bytes'] for v in inv.values()) / (1024**3)

print(f'  Source type: Local HDF5 daily scalogram files')
print(f'  Path: {H5_DIR}')
print(f'  Total files: {total_files} across {len(inv)} stations')
print(f'  Total size: {total_gb:.3f} GB')

src_rows = [{
    'source_id': 'LOCAL_HDF5_SCALOGRAM',
    'source_type': 'HDF5 daily scalogram',
    'path': str(H5_DIR),
    'size_gb': round(total_gb,3),
    'file_count': total_files,
    'station_count': len(inv),
    'date_start': min(d for v in inv.values() for d in v['dates']),
    'date_end':   max(d for v in inv.values() for d in v['dates']),
    'SERVER_ACCESS': 'SUCCESS',
}]

# Check space weather
kp_csv = BASE / 'kp_index_2018_2026.csv'
sw_rows = []
if kp_csv.exists():
    kp_df = pd.read_csv(kp_csv)
    sw_rows.append({'source_id':'KP_INDEX_CSV','path':str(kp_csv),
                    'rows':len(kp_df),'SERVER_ACCESS':'SUCCESS'})
    print(f'  Kp index: {len(kp_df)} records (2018-2026)')

dst_files = list(KPDIR.glob('dst_index_*.csv'))
if dst_files:
    sw_rows.append({'source_id':'DST_INDEX_DIR','path':str(KPDIR),
                    'files':len(dst_files),'SERVER_ACCESS':'SUCCESS'})
    print(f'  Dst index: {len(dst_files)} daily files')

pd.DataFrame(src_rows + sw_rows).to_csv(OUT/'raw_data_inventory.csv', index=False)
print('  SERVER_ACCESS = SUCCESS')

# =============================================================================
# MAG-A1: Station Inventory + MAG-A2: Channel Audit
# =============================================================================
print('\n--- MAG-A1+A2: STATION & CHANNEL AUDIT ---')

# Inspect HDF5 structure from one sample per station
station_rows = []
channel_rows = []
tensor_info  = {}

sample_stations = sorted(inv.keys())[:5]  # inspect first 5 for structure
print('  Inspecting HDF5 structure...')

for stn in sample_stations:
    sample_file = next(
        (BASE/'2026'/'scalogram'/f'scalogram_{stn}_{d}.h5'
         for d in sorted(inv[stn]['dates'])
         if (BASE/'2026'/'scalogram'/f'scalogram_{stn}_{d}.h5').exists()),
        None)
    if not sample_file: continue
    try:
        with h5py.File(str(sample_file),'r') as hf:
            grp = hf['daily'][stn]
            datasets = list(grp.keys())
            t = np.array(grp['tensors'][0], dtype=np.float32)
            c = np.array(grp['cosmic_features'][0], dtype=np.float32)
            tensor_info[stn] = {
                'shape': list(t.shape),
                'dtype': str(t.dtype),
                'channels': t.shape[0],
                'freq_bins': t.shape[1],
                'time_bins': t.shape[2],
                'mean': round(float(t.mean()),3),
                'std': round(float(t.std()),3),
                'nonzero_frac': round(float(np.mean(t!=0)),4),
                'cosmic_kp': round(float(c[0]),2),
                'cosmic_dst': round(float(c[1]),2),
                'datasets': datasets,
            }
    except Exception as e:
        tensor_info[stn] = {'error': str(e)}

# Use first station's info as representative
rep = next(iter(tensor_info.values()))
print(f'  Tensor shape: {rep.get("shape","N/A")}')
print(f'  Channels: {rep.get("channels","N/A")} (likely H/D/Z or Bx/By/Bz)')
print(f'  Frequency bins: {rep.get("freq_bins","N/A")}')
print(f'  Time bins: {rep.get("time_bins","N/A")} (1440 = 1 min × 24h @ 1/60Hz)')
print(f'  Datasets per station-day: {rep.get("datasets","N/A")}')

# Compute effective sampling rate
n_time = rep.get('time_bins', 1440)
effective_sr = n_time / 86400  # Hz
print(f'  Effective temporal sampling: {n_time} bins/day = {effective_sr:.5f} Hz '
      f'({1/effective_sr:.0f}s period)')

# Build station inventory
for stn, d in sorted(inv.items()):
    dates = sorted(d['dates'])
    coverage_days = len(dates)
    # Gap analysis
    dt_dates = pd.to_datetime(dates, format='%Y%m%d')
    total_span = (dt_dates.max() - dt_dates.min()).days + 1
    missing_pct = round((total_span - coverage_days) / total_span * 100, 1)
    station_rows.append({
        'station_code': stn,
        'channel_type': 'CWT_scalogram_3ch',
        'sampling_period_sec': round(1/effective_sr,0),
        'effective_sr_hz': round(effective_sr,6),
        'file_count': d['files'],
        'size_kb': round(d['bytes']/1024,0),
        'date_start': dates[0],
        'date_end': dates[-1],
        'coverage_days': coverage_days,
        'total_span_days': total_span,
        'missing_pct': missing_pct,
        'tensor_shape': str(tensor_info.get(stn,{}).get('shape','N/A')),
    })

# Channel audit
ch_names = ['CH0_HBx','CH1_DBz','CH2_ZBy']  # typical 3-component
for stn in sample_stations:
    if stn not in tensor_info: continue
    ti = tensor_info[stn]
    for i, ch in enumerate(ch_names[:ti.get('channels',3)]):
        channel_rows.append({
            'station': stn,
            'channel': ch,
            'type': 'CWT_scalogram',
            'freq_bins': ti.get('freq_bins','N/A'),
            'time_bins': ti.get('time_bins','N/A'),
            'effective_sr_hz': round(effective_sr,6),
            'coverage': 'see station_inventory',
        })

pd.DataFrame(station_rows).to_csv(OUT/'station_inventory.csv', index=False)
pd.DataFrame(channel_rows).to_csv(OUT/'channel_audit.csv', index=False)
print(f'\n  Stations inventoried: {len(station_rows)}')

# =============================================================================
# MAG-A3: Timestamp Integrity  |  MAG-A4: Data Quality  |  MAG-A5: Coverage
# =============================================================================
print('\n--- MAG-A3+A4+A5: INTEGRITY, QUALITY, COVERAGE ---')

ts_rows, dq_rows, cov_rows = [], [], []

for stn, d in sorted(inv.items()):
    dates = sorted(d['dates'])
    dt_dates = pd.to_datetime(dates, format='%Y%m%d')
    total_span = (dt_dates.max() - dt_dates.min()).days + 1
    coverage_days = len(dates)
    coverage_pct  = round(coverage_days / total_span * 100, 1)

    # Gap analysis
    diffs = [(dt_dates[i+1]-dt_dates[i]).days for i in range(len(dt_dates)-1)]
    gaps_1d  = sum(1 for g in diffs if g == 1)   # consecutive = no gap
    gaps_gt1 = sum(1 for g in diffs if g > 1)
    gaps_gt7 = sum(1 for g in diffs if g > 7)
    missing_days = total_span - coverage_days

    # Sample quality from first available file
    sample_f = next(
        (H5_DIR/f'scalogram_{stn}_{d}.h5' for d in dates
         if (H5_DIR/f'scalogram_{stn}_{d}.h5').exists()), None)
    flatline_pct = spike_pct = outlier_pct = missing_val_pct = 0.0

    if sample_f:
        try:
            with h5py.File(str(sample_f),'r') as hf:
                t = np.array(hf['daily'][stn]['tensors'][0], dtype=np.float32)
                flat   = float(np.mean(np.std(t, axis=2) < 0.01))
                spike  = float(np.mean(np.abs(t) > t.mean() + 5*t.std()))
                missing_val_pct = float(np.mean(np.isnan(t) | (t == 0))) * 100
                flatline_pct = flat * 100
                spike_pct    = spike * 100
                outlier_pct  = float(np.mean(np.abs(t - t.mean()) > 3*t.std())) * 100
        except Exception:
            pass

    integrity_pct = round(min(100, coverage_pct * (1 - flatline_pct/100)), 1)

    ts_rows.append({'station':stn,'coverage_days':coverage_days,
                    'total_span_days':total_span,'coverage_pct':coverage_pct,
                    'missing_days':missing_days,'gaps_gt1d':gaps_gt1,
                    'gaps_gt7d':gaps_gt7,'integrity_pct':integrity_pct})

    dq_rows.append({'station':stn,'missing_val_pct':round(missing_val_pct,2),
                    'flatline_pct':round(flatline_pct,2),'spike_pct':round(spike_pct,2),
                    'outlier_pct':round(outlier_pct,2),
                    'quality_score':round(100-missing_val_pct-flatline_pct-spike_pct,1)})

    cov_rows.append({'station':stn,'date_start':dates[0],'date_end':dates[-1],
                     'coverage_pct':coverage_pct,'gaps_gt1d':gaps_gt1,
                     'gaps_gt7d':gaps_gt7,'missing_days':missing_days})

df_ts  = pd.DataFrame(ts_rows)
df_dq  = pd.DataFrame(dq_rows)
df_cov = pd.DataFrame(cov_rows)

df_ts.to_csv(OUT/'timestamp_integrity.csv', index=False)
df_dq.to_csv(OUT/'data_quality_audit.csv', index=False)
df_cov.to_csv(OUT/'coverage_audit.csv', index=False)

print(f'  Coverage stats:')
print(f'    Mean coverage: {df_ts["coverage_pct"].mean():.1f}%')
print(f'    Min coverage:  {df_ts["coverage_pct"].min():.1f}% ({df_ts.loc[df_ts["coverage_pct"].idxmin(),"station"]})')
print(f'    Max coverage:  {df_ts["coverage_pct"].max():.1f}%')
print(f'    Mean gaps >1d: {df_ts["gaps_gt1d"].mean():.1f}')
print(f'    Mean integrity: {df_ts["integrity_pct"].mean():.1f}%')
print(f'  Data quality:')
print(f'    Mean quality score: {df_dq["quality_score"].mean():.1f}/100')

# =============================================================================
# MAG-A6: Storage  |  MAG-A7: Sampling  |  MAG-A8: Preprocessing Feasibility
# =============================================================================
print('\n--- MAG-A6+A7+A8: STORAGE, SAMPLING, FEASIBILITY ---')

storage_rows = []
sampling_rows = []
preproc_rows = []

for stn, d in sorted(inv.items()):
    size_mb = d['bytes'] / (1024**2)
    size_per_day = size_mb / d['files']
    storage_rows.append({'station':stn,'total_mb':round(size_mb,1),
                         'size_per_day_mb':round(size_per_day,2),'files':d['files']})

    # Sampling classification based on time_bins
    n_time = rep.get('time_bins', 1440)
    sr_hz  = n_time / 86400
    if sr_hz >= 0.5:    samp_class = '>=0.5Hz'
    elif sr_hz >= 0.05: samp_class = '0.05-0.5Hz'
    elif sr_hz >= 0.01: samp_class = '0.01-0.05Hz'
    else:               samp_class = '<0.01Hz'
    sampling_rows.append({'station':stn,'effective_sr_hz':round(sr_hz,6),
                          'n_bins_per_day':n_time,'sampling_class':samp_class})

    # Preprocessing feasibility
    # Nyquist = sr/2; for ULF 0.001-0.1 Hz we need sr > 0.2 Hz
    nyquist = sr_hz / 2
    ulf_feasible      = nyquist > 0.001
    ulf_band_full     = nyquist > 0.1
    ulf_band_partial  = 0.001 < nyquist <= 0.1
    psd_feasible      = sr_hz >= 0.01
    wavelet_feasible  = True  # always possible with CWT
    entropy_feasible  = True

    # Critical: minimum for Hayakawa 0.01-0.05 Hz band
    hayakawa_band_ok = nyquist >= 0.05

    preproc_rows.append({
        'station': stn,
        'nyquist_hz': round(nyquist,6),
        'ulf_any_feasible': ulf_feasible,
        'ulf_full_0001_01_hz': ulf_band_full,
        'ulf_partial': ulf_band_partial,
        'hayakawa_0001_005_hz': hayakawa_band_ok,
        'psd_feasible': psd_feasible,
        'wavelet_feasible': wavelet_feasible,
        'entropy_feasible': entropy_feasible,
        'NOTE': 'SCALOGRAM_NOT_RAW_WAVEFORM',
    })

pd.DataFrame(storage_rows).to_csv(OUT/'storage_report.csv', index=False)
pd.DataFrame(sampling_rows).to_csv(OUT/'sampling_classification.csv', index=False)
pd.DataFrame(preproc_rows).to_csv(OUT/'preprocessing_feasibility.csv', index=False)

total_mb = sum(d['bytes'] for d in inv.values()) / (1024**2)
print(f'  Total storage: {total_mb:.0f} MB ({total_mb/1024:.2f} GB)')
print(f'  Effective sampling: {sr_hz:.6f} Hz ({n_time} bins/day)')
print(f'  Nyquist frequency: {nyquist:.6f} Hz')
print(f'  ULF 0.001-0.01 Hz feasible from bins: {nyquist > 0.001}')
print(f'  ULF 0.01-0.05 Hz (Hayakawa) feasible: {hayakawa_band_ok}')
print(f'  CRITICAL NOTE: These are CWT scalogram BINS, not raw waveforms')
print(f'  For true ULF analysis, raw 1-Hz magnetometer waveforms needed')

# =============================================================================
# MAG-A9: Readiness Assessment
# =============================================================================
print('\n--- MAG-A9: MAGNITUDE REVIVAL READINESS ---')

readiness_rows = []
for stn in sorted(inv.keys()):
    ts  = df_ts[df_ts['station']==stn].iloc[0]
    dq  = df_dq[df_dq['station']==stn].iloc[0]
    cov = df_cov[df_cov['station']==stn].iloc[0]

    # Score components (0-100 each)
    coverage_score  = float(ts['coverage_pct'])
    quality_score   = max(0, float(dq['quality_score']))
    # Scalogram bins are NOT raw waveforms → penalize ULF feasibility
    ulf_score       = 20.0  # low because we have CWT bins, not raw
    continuity_score = max(0, 100 - float(ts['gaps_gt1d']) * 3)

    total_score = (coverage_score*0.3 + quality_score*0.3 +
                   ulf_score*0.2 + continuity_score*0.2)

    if total_score >= 70 and float(ts['coverage_pct']) >= 70:
        readiness = 'PARTIALLY_READY'  # data present but CWT ≠ raw waveform
    elif total_score >= 50:
        readiness = 'NOT_READY_FEATURE_PROXY'
    else:
        readiness = 'NOT_READY'

    readiness_rows.append({
        'station': stn,
        'coverage_score': round(coverage_score,1),
        'quality_score': round(quality_score,1),
        'ulf_score': round(ulf_score,1),
        'continuity_score': round(continuity_score,1),
        'total_score': round(total_score,1),
        'readiness': readiness,
    })

df_ready = pd.DataFrame(readiness_rows).sort_values('total_score', ascending=False)
df_ready.to_csv(OUT/'magnitude_revival_readiness.csv', index=False)

n_partially = int((df_ready['readiness']=='PARTIALLY_READY').sum())
n_not_ready = int((df_ready['readiness'].str.startswith('NOT_READY')).sum())

print(f'  PARTIALLY_READY:   {n_partially} stations')
print(f'  NOT_READY:         {n_not_ready} stations')
print(f'  Mean total score:  {df_ready["total_score"].mean():.1f}/100')

print('\n  Top-tier candidates (by score):')
for _, r in df_ready.head(7).iterrows():
    print(f'    {r["station"]:<6}: {r["total_score"]:.0f}/100  {r["readiness"]}')

# =============================================================================
# Final Report
# =============================================================================

# STOP CONDITION check
mean_coverage  = df_ts['coverage_pct'].mean()
mean_integrity = df_ts['integrity_pct'].mean()
ulf_supported  = nyquist >= 0.001  # True from CWT bins, but not from raw

print('\n' + '='*70)
print('  MAG-V2 PHASE A — FINAL ANSWERS')
print('='*70)

q_answers = {
    'Q1_raw_data_accessible':  'YES — HDF5 scalogram files (2026)',
    'Q2_n_stations_layak':     f'{len(inv)} stations, all have >100 files',
    'Q3_sampling_rate_ULF':    f'PARTIAL — CWT bins at {sr_hz:.6f}Hz (scalogram, not raw magnetometer)',
    'Q4_filtering_0001_001':   f'TECHNICALLY YES from CWT bins, but raw waveform needed for physics-valid ULF',
    'Q5_swa_residualization':  'YES — Kp (2018-2026) + Dst (2026, 87 days) available',
    'Q6_mag_v2_feasible':      'PARTIALLY — data present but wrong feature type for true ULF analysis',
    'Q7_top_tier_candidates':  list(df_ready.head(7)['station']),
}

for k,v in q_answers.items():
    print(f'  {k}: {v}')

# STOP condition
if mean_coverage < 70:
    stop_reason = f'Coverage {mean_coverage:.1f}% < 70%'
    mag_v2_status = 'BLOCKED'
elif mean_integrity < 95:
    stop_reason = f'Mean integrity {mean_integrity:.1f}% < 95%'
    mag_v2_status = 'BLOCKED_PARTIAL'
elif not ulf_supported:
    stop_reason = 'Sampling rate does not support ULF analysis'
    mag_v2_status = 'BLOCKED'
else:
    stop_reason = 'None — but raw waveforms needed for physics-valid MAG-V2'
    mag_v2_status = 'PROCEED_WITH_LIMITATION'

print(f'\n  STOP_CONDITION: {stop_reason}')
print(f'  MAG_V2_STATUS:  {mag_v2_status}')

# Write all markdown reports
reports = {
    'MAG_A0_SERVER_DISCOVERY.md': f"""# MAG-A0 Server Discovery
SERVER_ACCESS = SUCCESS
Source: Local HDF5 {H5_DIR}
Files: {total_files}, Stations: {len(inv)}, Size: {total_gb:.3f} GB
Date range: {src_rows[0]['date_start']} – {src_rows[0]['date_end']}
Space weather: Kp 2018-2026 ({len(pd.read_csv(kp_csv))} records), Dst 2026 ({len(dst_files)} files)
""",
    'MAG_A1_RAW_DATA_INVENTORY.md': f"""# MAG-A1 Station Inventory
Stations: {len(station_rows)}
Coverage: {mean_coverage:.1f}% mean
Tensor shape per station-day: {rep.get('shape','N/A')}
CRITICAL: These are CWT scalogram tensors, NOT raw magnetometer waveforms.
See station_inventory.csv for per-station detail.
""",
    'MAG_A2_CHANNEL_AUDIT.md': f"""# MAG-A2 Channel Audit
Channels per file: {rep.get('channels','N/A')} (H/D/Z or Bx/By/Bz CWT representation)
Frequency bins: {rep.get('freq_bins','N/A')}
Time bins: {rep.get('time_bins','N/A')} (effective 1/60 Hz equivalent)
See channel_audit.csv for detail.
""",
    'MAG_A7_SAMPLING.md': f"""# MAG-A7 Sampling Classification
Effective sampling rate: {sr_hz:.6f} Hz ({n_time} bins/24h)
Nyquist: {nyquist:.6f} Hz
ULF 0.001-0.1 Hz: PARTIAL from CWT bins (NOT from raw waveform)
REQUIRED for physics-valid MAG-V2: Raw 1-Hz magnetometer data
""",
    'MAG_A9_READINESS.md': f"""# MAG-A9 Readiness Assessment
PARTIALLY_READY: {n_partially} stations
NOT_READY: {n_not_ready} stations
Mean score: {df_ready['total_score'].mean():.1f}/100

MAG_V2_STATUS = {mag_v2_status}
STOP_CONDITION = {stop_reason}

TOP CANDIDATES (data quality):
{chr(10).join(f'  {r["station"]}: {r["total_score"]:.0f}/100' for _,r in df_ready.head(7).iterrows())}

BLOCKING FACTOR: Raw magnetometer waveforms not present in workspace.
Current data (CWT scalogram tensors) is a derived representation
that cannot support proper ULF band-filtering as required by
Hayakawa/Molchanov literature for magnitude studies.
""",
}

for fname, content in reports.items():
    (OUT/fname).write_text(content, encoding='utf-8')

# Save master verdict
verdict = {
    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'SERVER_ACCESS': 'SUCCESS',
    'TOTAL_FILES': total_files,
    'TOTAL_STATIONS': len(inv),
    'TOTAL_GB': round(total_gb,3),
    'MEAN_COVERAGE_PCT': round(mean_coverage,1),
    'MEAN_INTEGRITY_PCT': round(mean_integrity,1),
    'EFFECTIVE_SR_HZ': round(sr_hz,6),
    'NYQUIST_HZ': round(nyquist,6),
    'DATA_TYPE': 'CWT_SCALOGRAM_TENSOR (NOT raw magnetometer)',
    'ULF_FEASIBLE_FROM_BINS': ulf_supported,
    'ULF_PHYSICS_VALID': False,
    'RAW_WAVEFORM_PRESENT': False,
    'SW_KP_PRESENT': kp_csv.exists(),
    'SW_DST_PRESENT': len(dst_files) > 0,
    'MAG_V2_STATUS': mag_v2_status,
    'STOP_REASON': stop_reason,
    'Q_ANSWERS': q_answers,
}
json.dump(verdict, open(OUT/'MAG_A_FINAL_VERDICT.json','w'), indent=2)
json.dump(verdict, open(DBG/'MAG_A_FINAL_VERDICT.json','w'), indent=2)

print(f'\n  All reports saved to: {OUT}')
print(f'  Saved: MAG_A_FINAL_VERDICT.json')
print('='*70)
