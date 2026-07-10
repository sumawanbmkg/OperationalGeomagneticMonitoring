"""Quick check recovered feature matrix."""
import pandas as pd
df = pd.read_csv("debug/mag_v2b_swa/ulf1_recovered/ulf1_feature_matrix.csv")
print(f"Rows: {len(df)}, Cols: {len(df.columns)}")
print(f"Date range: {df['date'].min()} -> {df['date'].max()}")
print(f"Stations: {df['station'].nunique()}")
print(f"Columns: {list(df.columns)}")
