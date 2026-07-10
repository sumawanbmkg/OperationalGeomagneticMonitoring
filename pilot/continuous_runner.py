#!/usr/bin/env python
"""Pilot Continuous Runner — 24/7 pipeline execution."""
import sys, os, time, json, signal
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'magbind'))

def main():
    import argparse
    parser = argparse.ArgumentParser(description="BMKG EEW Continuous Runner")
    parser.add_argument("--shadow", action="store_true", help="Run in shadow mode (no operator alerts)")
    parser.add_argument("--interval", type=int, default=300, help="Seconds between runs (default: 300)")
    args = parser.parse_args()
    
    mode = "SHADOW" if args.shadow else "OPERATIONAL"
    print(f"Starting continuous runner in {mode} mode")
    print(f"Interval: {args.interval}s")
    print("Press Ctrl+C to stop")
    
    run_count = 0
    try:
        while True:
            run_count += 1
            print(f"\n[{run_count}] {datetime.now().isoformat()} — Starting run...")
            
            try:
                from run_once import run_once
                run_once()
            except Exception as e:
                print(f"  ERROR: {e}")
            
            print(f"  Next run in {args.interval}s")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print(f"\nStopped after {run_count} runs")

if __name__ == "__main__":
    main()
