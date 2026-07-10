import pandas as pd
import numpy as np

# Load raw
with open(r'D:\multi\intial\lokasi_stasiun.csv', 'r', encoding='utf-8') as f:
    lines = f.readlines()
print(f"Total lines: {len(lines)}")
for i, line in enumerate(lines):
    print(f"  {i}: {repr(line)}")
