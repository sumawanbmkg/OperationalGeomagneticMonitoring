import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths
csv_path = r"d:/multi/scalogramv3/blind_test_2026_results.csv"
output_dir = r"d:/multi/scalogramv3/visualizations"
os.makedirs(output_dir, exist_ok=True)

# Load data
df = pd.read_csv(csv_path)

# Ensure expected columns exist (fallback if different names)
prob_col = "Pred_Probability" if "Pred_Probability" in df.columns else "Confidence"
az_err_col = "AzErr" if "AzErr" in df.columns else "AzErr"

# Plot 1: Detection probability histogram
plt.figure(figsize=(8, 5))
sns.histplot(df[prob_col], bins=30, kde=True, color="#4A90E2")
plt.title("Detection Probability Distribution (Blind Test 2026)")
plt.xlabel("Detection Probability")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "blind_test_2026_detection_probability.png"), dpi=300)
plt.close()

# Plot 2: Azimuth error histogram
plt.figure(figsize=(8, 5))
sns.histplot(df[az_err_col], bins=30, kde=True, color="#E94A4A")
plt.title("Azimuth Error Distribution (Blind Test 2026)")
plt.xlabel("Azimuth Error (degrees)")
plt.ylabel("Count")
# Show trimmed mean line (45.20° from report)
trimmed_mean = 45.20
plt.axvline(trimmed_mean, color="black", linestyle="--", label=f"Trimmed MAE = {trimmed_mean:.2f}°")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "blind_test_2026_azimuth_error.png"), dpi=300)
plt.close()

# Plot 3: Confusion matrix (using threshold 0.5)
threshold = 0.5
preds = (df[prob_col] >= threshold).astype(int)
# Assuming ground truth: 1 if True Mag >= 5 (significant earthquake) else 0 – infer from dataset if available
# If no explicit label, we approximate using True Mag >= 5 as positive
y_true = (df["True Mag"] >= 5).astype(int)
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_true, preds, labels=[1, 0])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred Pos", "Pred Neg"], yticklabels=["Actual Pos", "Actual Neg"], cbar=False)
plt.title("Confusion Matrix (threshold=0.5)")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "blind_test_2026_confusion_matrix.png"), dpi=300)
plt.close()

print("Visualizations generated in", output_dir)
