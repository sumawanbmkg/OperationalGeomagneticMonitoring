import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# 1. Load Data
file_path = 'blind_test_2026_results.csv'
if not os.path.exists(file_path):
    print(f"Error: {file_path} not found.")
    exit()

df = pd.read_csv(file_path)

# 2. Basic Statistics
stats = df[['AzErr', 'Confidence', 'True Mag']].describe()
print("=== STATISTICAL SUMMARY ===")
print(stats)

# 3. Distribution Plot (Bar Curve / Histogram)
plt.figure(figsize=(15, 6))

# Plot A: Azimuth Error Distribution
plt.subplot(1, 2, 1)
sns.histplot(df['AzErr'], bins=30, kde=True, color='royalblue', edgecolor='white')
plt.title('Distribution of Azimuth Errors (2026 Blind Test)', fontsize=14, fontweight='bold')
plt.xlabel('Azimuth Error (degrees)', fontsize=12)
plt.ylabel('Frequency (Count)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Plot B: Confidence Score Distribution
plt.subplot(1, 2, 2)
sns.histplot(df['Confidence'], bins=30, kde=True, color='darkorange', edgecolor='white')
plt.title('Distribution of Confidence Scores', fontsize=14, fontweight='bold')
plt.xlabel('Model Confidence (Softmax Prob)', fontsize=12)
plt.ylabel('Frequency (Count)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('blind_test_2026_statistics.png', dpi=300)
print("\nPlot saved to: blind_test_2026_statistics.png")

# 4. Success Tiers
print("\n=== SUCCESS TIERS (Azimuth) ===")
tiers = [
    ('Highly Accurate (< 5 deg)', (df['AzErr'] < 5).sum()),
    ('Good Accuracy (5 - 30 deg)', ((df['AzErr'] >= 5) & (df['AzErr'] < 30)).sum()),
    ('Moderate (30 - 90 deg)', ((df['AzErr'] >= 30) & (df['AzErr'] < 90)).sum()),
    ('Divergent (> 90 deg)', (df['AzErr'] >= 90).sum())
]
for label, count in tiers:
    pct = (count / len(df)) * 100
    print(f"{label:30}: {count:4} events ({pct:5.1f}%)")
