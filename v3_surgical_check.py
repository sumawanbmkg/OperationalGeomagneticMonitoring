import re, pandas as pd
from pathlib import Path

# Load Lookup (Simplified)
def get_lookup():
    dst_txt = r"d:\multi\intial\dst.txt"
    df = pd.read_csv(dst_txt, sep=r'\s+', skiprows=1, header=None, engine='python', on_bad_lines='skip')
    df = df.iloc[:, [0, -1]]
    df.columns = ['date', 'dst']
    df['dst'] = pd.to_numeric(df['dst'], errors='coerce')
    df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.strftime('%Y-%m-%d')
    return df.groupby('date')['dst'].min().to_dict()

lookup = get_lookup()
print(f"Lookup Size: {len(lookup)}")
print(f"2024-05-11 in lookup? {'2024-05-11' in lookup}. Val: {lookup.get('2024-05-11')}")

# Test file
test_file = "ALR_20240511_H13_M4.7.npy" # I know this one is in the Event folder
m = re.search(r'(\d{8})', test_file)
if m:
    raw = m.group(1)
    d_str = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    print(f"Filename: {test_file} -> Key: [{d_str}]")
    print(f"Result: {lookup.get(d_str, 'MISSING')}")
else:
    print("Regex Failed")
