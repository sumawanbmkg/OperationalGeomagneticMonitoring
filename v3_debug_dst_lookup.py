import pandas as pd
import numpy as np

dst_txt = r"d:\multi\intial\dst.txt"
print(f"Reading {dst_txt}...")

try:
    # Read everything
    df = pd.read_csv(dst_txt, sep=r'\s+', skiprows=1, header=None, engine='python', on_bad_lines='skip')
    
    # Get Date (Col 0) and Dst (Last Col)
    df = df.iloc[:, [0, -1]]
    df.columns = ['raw_date', 'dst']
    
    # Clean numeric
    df['dst'] = pd.to_numeric(df['dst'], errors='coerce')
    
    # Parse date
    df['date_obj'] = pd.to_datetime(df['raw_date'], errors='coerce')
    df['date_str'] = df['date_obj'].dt.strftime('%Y-%m-%d')
    
    # Filter to May 2024
    may_2024 = df[df['date_str'].str.contains('2024-05', na=False)]
    print("\nMay 2024 Samples found:")
    print(may_2024.head(10))
    
    if len(may_2024) > 0:
        print(f"\nMin Dst in May 2024: {may_2024['dst'].min()}")
    else:
        print("\nNO MAY 2024 SAMPLES FOUND in the parsed dataframe!")
        
    # Check if 2024-05-11 exists specifically
    specific = df[df['date_str'] == '2024-05-11']
    print(f"\n2024-05-11 result: {len(specific)} rows found.")
    if len(specific) > 0:
        print(specific)

except Exception as e:
    print(f"ERROR: {e}")
