#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test historical data fetching capability
"""

import sys
from pathlib import Path
from datetime import datetime

BASE = Path('D:/multi/scalogramv3')
sys.path.insert(0, str(BASE / 'intial'))
from geomagnetic_fetcher import GeomagneticDataFetcher

def test_date_fetch(year, month, day, station='GTO'):
    """Test fetching for a specific date"""
    date = datetime(year, month, day)
    print(f'Testing {date.strftime("%Y-%m-%d")} for station {station}...')
    
    with GeomagneticDataFetcher() as fetcher:
        data = fetcher.fetch_data(date, station)
        if data is None:
            print(f'  FAILED: No data returned')
            return False
        else:
            print(f'  SUCCESS: Got H={len(data["Hcomp"])} samples, coverage={data["stats"]["coverage"]:.2%}')
            return True

if __name__ == '__main__':
    print('Testing historical geomagnetic data fetching...')
    print('=' * 50)
    
    test_cases = [
        (2018, 6, 15),
        (2020, 3, 10),
        (2022, 12, 25),
        (2024, 2, 29),
        (2026, 1, 15),
    ]
    
    results = []
    for year, month, day in test_cases:
        success = test_date_fetch(year, month, day)
        results.append((f'{year}-{month:02d}-{day:02d}', success))
    
    print('\n' + '=' * 50)
    print('SUMMARY:')
    for date_str, success in results:
        status = 'PASS' if success else 'FAIL'
        print(f'  {date_str}: {status}')
    
    all_passed = all(success for _, success in results)
    print(f'\nOverall: {"ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED"}')
