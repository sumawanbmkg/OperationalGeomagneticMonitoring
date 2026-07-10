"""Quick check historical labeled CSV structure."""
import pandas as pd
hist = pd.read_csv("debug/mag_v2b_swa/ulf1/ulf1_labeled_historical.csv", nrows=3)
print("Historical shape:", hist.shape)
print("Historical columns:", list(hist.columns))
print("Date range:", hist.date.min(), "->", hist.date.max())
print("Station nunique:", hist.station.nunique(), "stations:", sorted(hist.station.unique()))

# Count label columns
label_cols = [c for c in hist.columns if c.startswith("y_")]
print(f"Label cols ({len(label_cols)}):", label_cols)
