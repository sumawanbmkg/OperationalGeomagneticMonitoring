# -*- coding: utf-8 -*-
"""
Script to compute confusion matrices for ScalogramV3 V8 using the
`raw_results_v8_best.csv` file.

The file contains the following columns (confirmed by printing df.columns):
    Event ID, Date, True Mag, Confidence, Pred Azimuth, True Azimuth, AzErr

We derive the required targets/predictions:
* **Stage 1 (Binary)** – Earthquake vs Noise.
  - Ground‑truth: Earthquake if `True Mag >= 4.5` else Noise.
  - Prediction: Use the model confidence (`Confidence`) with a threshold of 0.5.
* **Stage 2 (Magnitude)** – Not available in this CSV (no predicted magnitude column).
  - The script will note this limitation.
* **Stage 3 (Azimuth Quadrant)** – Convert azimuth angles (0‑360°) to four quadrants:
  - U:   [315°, 360°) ∪ [0°, 45°)
  - T:   [45°, 135°)
  - S:   [135°, 225°)
  - B:   [225°, 315°)
  - Apply to both `True Azimuth` and `Pred Azimuth`.

The script prints:
1. The column list.
2. Stage 1 confusion matrix (TN, FP, FN, TP).
3. A notice that Stage 2 cannot be computed.
4. Stage 3 4×4 confusion matrix.

All matrices are printed in a clean, copy‑paste‑friendly format suitable for IEEE manuscripts.
"""

import pandas as pd
from sklearn.metrics import confusion_matrix

# ---------------------------------------------------------------------------
# Helper for azimuth -> quadrant conversion
# ---------------------------------------------------------------------------
def azimuth_to_quad(angle: float) -> str:
    """Map an azimuth angle (0‑360) to one of four quadrants.
    U: 315‑360 or 0‑45
    T: 45‑135
    S: 135‑225
    B: 225‑315
    """
    angle %= 360
    if angle < 45 or angle >= 315:
        return "U"
    if 45 <= angle < 135:
        return "T"
    if 135 <= angle < 225:
        return "S"
    return "B"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
csv_path = r"d:/multi/scalogramv3/Blind_Test_Evaluation/evidence/raw_results_v8_best.csv"
df = pd.read_csv(csv_path)

# 1. Print column names
print("=== COLUMN LIST ===")
print(df.columns.tolist())
print("\nTotal rows:", len(df))

# ---------------------------------------------------------------------------
# Stage 1 – Binary classification (EQ vs Noise)
# ---------------------------------------------------------------------------
# Ground truth: earthquake if magnitude >= 4.5
binary_threshold_mag = 4.5
true_binary = (df["True Mag"] >= binary_threshold_mag).astype(int)  # 1 = EQ, 0 = Noise
# Prediction: use confidence as probability, threshold 0.5
pred_binary = (df["Confidence"] >= 0.5).astype(int)
cm_stage1 = confusion_matrix(true_binary, pred_binary)
# Ensure 2x2 layout (TN, FP; FN, TP)
if cm_stage1.shape != (2, 2):
    # pad missing rows/cols
    cm_stage1 = pd.DataFrame(cm_stage1).reindex(index=[0,1], columns=[0,1], fill_value=0).values
print("\n=== STAGE 1 (Binary) CONFUSION MATRIX ===")
print(f"TN: {cm_stage1[0,0]}  |  FP: {cm_stage1[0,1]}")
print(f"FN: {cm_stage1[1,0]}  |  TP: {cm_stage1[1,1]}")

# ---------------------------------------------------------------------------
# Stage 2 – Magnitude class (Not present in this CSV)
# ---------------------------------------------------------------------------
print("\n=== STAGE 2 (Magnitude) ===")
print("Prediction column for magnitude is not available in raw_results_v8_best.csv.")
print("Therefore, a confusion matrix for magnitude cannot be computed with the current data.")

# ---------------------------------------------------------------------------
# Stage 3 – Azimuth quadrant classification
# ---------------------------------------------------------------------------
true_quad = df["True Azimuth"].apply(azimuth_to_quad)
pred_quad = df["Pred Azimuth"].apply(azimuth_to_quad)
labels = ["U", "T", "S", "B"]
cm_stage3 = confusion_matrix(true_quad, pred_quad, labels=labels)
print("\n=== STAGE 3 (Azimuth Quadrant) CONFUSION MATRIX ===")
print(pd.DataFrame(cm_stage3, index=[f"True_{l}" for l in labels], columns=[f"Pred_{l}" for l in labels]))

# ---------------------------------------------------------------------------
# Save matrices to a text file for easy copy‑paste in the manuscript
# ---------------------------------------------------------------------------
output_path = r"d:/multi/scalogramv3/visualizations/v8_confusion_matrices.txt"
with open(output_path, "w", encoding="utf-8") as f:
    f.write("=== COLUMN LIST ===\n")
    f.write(str(df.columns.tolist()) + "\n\n")
    f.write("=== STAGE 1 (Binary) CONFUSION MATRIX ===\n")
    f.write(f"TN: {cm_stage1[0,0]}  |  FP: {cm_stage1[0,1]}\n")
    f.write(f"FN: {cm_stage1[1,0]}  |  TP: {cm_stage1[1,1]}\n\n")
    f.write("=== STAGE 2 (Magnitude) ===\n")
    f.write("Prediction column for magnitude not available – matrix omitted.\n\n")
    f.write("=== STAGE 3 (Azimuth Quadrant) CONFUSION MATRIX ===\n")
    f.write(pd.DataFrame(cm_stage3, index=[f"True_{l}" for l in labels], columns=[f"Pred_{l}" for l in labels]).to_string())
    f.write("\n")
print("\nMatrices saved to", output_path)
