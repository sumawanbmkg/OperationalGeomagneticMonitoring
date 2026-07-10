import pandas as pd

# Historical labeled CSV schema
h = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_labeled_historical.csv', nrows=5)
print("=== Historical labeled CSV columns ===")
print(f"Total: {len(h.columns)}")
print(list(h.columns))
print(f"\ndate range sample: {h['date'].iloc[0]} -> {h['date'].iloc[-1] if len(h)>1 else 'N/A'}")

# Historical feature metadata
import json
with open(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\ulf1_feature_metadata_historical.json') as f:
    hmeta = json.load(f)
print(f"\nHistorical features: {hmeta['n_features']}")

# Recovered feature metadata  
with open(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1_recovered\ulf1_feature_metadata.json') as f:
    rmeta = json.load(f)
print(f"Recovered features: {rmeta['n_features']}")

# Compare feature columns
h_feats = set()
for cat, cols in hmeta['feature_categories'].items():
    h_feats.update(cols)
    
r_feats = set()
for cat, cols in rmeta['feature_categories'].items():
    r_feats.update(cols)

print(f"\nHistorical feature names: {sorted(h_feats)}")
print(f"Recovered feature names: {sorted(r_feats)}")
print(f"\nIn historical but not recovered: {sorted(h_feats - r_feats)}")
print(f"In recovered but not historical: {sorted(r_feats - h_feats)}")
print(f"Common: {len(h_feats & r_feats)}")
