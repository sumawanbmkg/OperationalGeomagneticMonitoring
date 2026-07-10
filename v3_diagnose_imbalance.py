import h5py
import numpy as np
import pandas as pd

def check_v3_distribution(h5_path):
    print(f"--- Dataset Audit (Augmented): {h5_path} ---")
    with h5py.File(h5_path, 'r') as f:
        grp = f['train']
        cosmic = grp['cosmic_features'][:]
        labels = grp['label_event'][:]
        
        df = pd.DataFrame(cosmic, columns=['Kp', 'Dst'])
        df['label'] = labels
        
        print("\nStatistics (Augmented Train Group):")
        print(df.describe())
        
        # Check for High Kp
        storms = df[df['Kp'] >= 5.0]
        print(f"\nTotal Extreme Storm Samples (Kp >= 5.0): {len(storms)}")
        print(f"Storm Samples with Label 0 (Suppression Signal): {len(storms[storms['label'] == 0])}")

if __name__ == "__main__":
    check_v3_distribution(r"d:\multi\scalogramv3\scalogram_v3_augmented.h5")
