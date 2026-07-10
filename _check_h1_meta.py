import pandas as pd
df = pd.read_csv(r'D:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_window_meta_historical.csv')
print(f'Rows: {len(df)}')
print(f'Columns: {list(df.columns)}')
print(f'First 3 rows:')
print(df.head(3).to_string())
print()

if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
    print(f'Date range: {df["date"].min()} to {df["date"].max()}')
    df['year'] = df['date'].dt.year
    print(f'Year distribution: {df["year"].value_counts().sort_index().to_dict()}')

if 'station' in df.columns:
    print(f'Station distribution: {df["station"].value_counts().to_dict()}')

# Cross-tab year x station
if 'station' in df.columns and 'date' in df.columns:
    print('\nYear-Station cross-tab:')
    print(pd.crosstab(df['year'], df['station']))
