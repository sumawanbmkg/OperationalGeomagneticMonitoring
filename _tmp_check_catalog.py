import pandas as pd
import os

p = r'D:\multi\scalogramv3\intial\earthquake_catalog_2018_2025_merged.csv'
df = pd.read_csv(p)
print('Rows:', len(df))
print('Columns:', df.columns.tolist())

for col in df.columns:
    if 'date' in col.lower() or 'time' in col.lower():
        print(f'\nUsing column: {col}')
        df['_dt'] = pd.to_datetime(df[col], errors='coerce')
        print('Year range:', int(df['_dt'].dt.year.min()), '-', int(df['_dt'].dt.year.max()))
        print('\nYear distribution:')
        print(df['_dt'].dt.year.value_counts().sort_index().to_string())
        print(f'\nTotal valid dates: {df["_dt"].notna().sum()}')
        break

for col in df.columns:
    if 'mag' in col.lower() or 'magnitude' in col.lower():
        print(f'\nMagnitude column: {col}')
        print(f'Range: {df[col].min():.2f} - {df[col].max():.2f}')
        print(f'Mean: {df[col].mean():.2f}')
        break
