#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ULF1 RUN PIPELINE
=================
Orchestrate the complete ULF1 pipeline:
  1. window_loader   -> ulf1_windows.h5 + ulf1_window_meta.csv
  2. feature_extractor -> ulf1_features.h5 + ulf1_feature_matrix.csv + ulf1_feature_metadata.json
  3. feature_audit   -> ulf1_feature_quality.csv + ulf1_feature_stats.csv + ulf1_qc_summary.json
  4. station_audit   -> ulf1_station_audit.csv + ulf1_station_audit.json + ulf1_intra_station_autocorrelation.csv
  5. output_writer   -> ulf1_analysis_ready.csv + ulf1_station_summary.csv + ulf1_feature_data_dictionary.csv + ulf1_pipeline_summary.json

All outputs go to: debug/mag_v2b_swa/ulf1/

Hard constraint: NO magnitude labels in any output.
"""

import sys, json, time, subprocess, os
from pathlib import Path

BASE = Path('D:/multi/scalogramv3')
OUT = BASE / 'debug' / 'mag_v2b_swa' / 'ulf1'

def run_script(script_name, description):
    """Run a Python script and return success."""
    print(f'\n{'='*70}')
    print(f'  {description}')
    print('='*70)
    
    script_path = BASE / script_name
    if not script_path.exists():
        print(f'  [ERROR] {script_name} not found')
        return False
    
    t0 = time.time()
    result = subprocess.run([sys.executable, str(script_path)], 
                          capture_output=True, text=True)
    elapsed = time.time() - t0
    
    # Print output
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(f'  [STDERR] {result.stderr}')
    
    if result.returncode == 0:
        print(f'  [SUCCESS] {script_name} completed in {elapsed:.1f}s')
        return True
    else:
        print(f'  [FAILED] {script_name} failed with return code {result.returncode}')
        return False

def main():
    print('ULF1 PIPELINE ORCHESTRATOR')
    print('='*70)
    
    # Ensure output directory exists
    OUT.mkdir(parents=True, exist_ok=True)
    
    t0_total = time.time()
    
    # Define pipeline steps
    steps = [
        ('ulf1_window_loader.py', 'ULF1 WINDOW LOADER'),
        ('ulf1_feature_extractor.py', 'ULF1 FEATURE EXTRACTOR'),
        ('ulf1_feature_audit.py', 'ULF1 FEATURE AUDIT'),
        ('ulf1_station_audit.py', 'ULF1 STATION AUDIT'),
        ('ulf1_output_writer.py', 'ULF1 OUTPUT WRITER'),
    ]
    
    failed_steps = []
    
    for script, desc in steps:
        success = run_script(script, desc)
        if not success:
            failed_steps.append((script, desc))
        
        # Optional: break on first failure to avoid cascading errors
        # Uncomment the following lines if you want to stop on first failure
        # if not success:
        #     print(f'\n  Pipeline stopped due to failure in {script}')
        #     break
    
    # Final summary
    total_elapsed = time.time() - t0_total
    print('\n' + '='*70)
    print('  ULF1 PIPELINE SUMMARY')
    print('='*70)
    
    if not failed_steps:
        print(f'  [SUCCESS] All {len(steps)} steps completed successfully')
    else:
        print(f'  [FAILED] {len(failed_steps)} step(s) failed:')
        for script, desc in failed_steps:
            print(f'    - {script}: {desc}')
    
    print(f'  Total elapsed time: {total_elapsed:.1f}s')
    
    # List output files
    print(f'\n  Output files in {OUT}:')
    if OUT.exists():
        for f in sorted(OUT.iterdir()):
            if f.is_file():
                print(f'    - {f.name}')
    else:
        print('    (no output directory)')
    
    print('\n  ULF1 PIPELINE DONE')
    print('='*70)
    
    # Return appropriate exit code
    return 0 if not failed_steps else 1

if __name__ == '__main__':
    sys.exit(main())
