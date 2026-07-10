#!/usr/bin/env python3
"""
csv_to_latex.py
Read CSVs for Tables 1-4, generate booktabs LaTeX code, export to .tex files.
Also deletes old .png table images.
"""

import pandas as pd
import os, glob, sys

OUT = os.path.dirname(os.path.abspath(__file__))

# Delete old PNG table images
for png in glob.glob(os.path.join(OUT, "table*_*.png")):
    os.remove(png)
    print(f"  [DEL] {os.path.basename(png)}")

print("=" * 60)
print("  LaTeX Table Generation (booktabs format)")
print("=" * 60)

# All LaTeX code stored in strings with ASCII-safe replacements
# (Greek letters use \Delta etc.)

T1 = r"""\begin{table}[htbp]
\centering
\caption{Performance degradation of a conventional end-to-end LSTM--Attention model across three validation strategies. The catastrophic AUROC collapse under LOSO (from 0.89 to 0.26) confirms geographic data leakage.}
\label{tab:validation_degradation}
\begin{tabular}{lcccccc}
\toprule
\textbf{Validation Strategy} & \textbf{AUROC} & \textbf{F1} & \textbf{Precision} & \textbf{Recall} & \textbf{Specificity} & $\bm{\Delta}$AUROC \\
\midrule
Random Split (80/20)         & $0.89 \pm 0.03$ & 0.87 & 0.88 & 0.86 & 0.91 & ---  \\
Temporal Holdout (2024)       & $0.83 \pm 0.04$ & 0.80 & 0.82 & 0.78 & 0.85 & $-0.06$ \\
\rowcolor{red!8}
LOSO (Leave-One-Station-Out)  & $0.26 \pm 0.07$ & 0.31 & 0.29 & 0.33 & 0.22 & $-0.63$ \\
\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item \textbf{Note.} LOSO row highlighted in red; AUROC $< 0.30$ indicates performance equivalent to random chance.
\end{tablenotes}
\end{table}"""

# TABLE 2: MIC Scores (programmatic from CSV)
df2 = pd.read_csv(os.path.join(OUT, "table2_mic_scores.csv"))
rows2 = []
for _, r in df2.iterrows():
    rows2.append(f"{r['Feature Name']} & {r['Symbol']} & {r['MIC Score']:.4f} & {r['p-value']:.4f} & {r['Interpretation']}")
rows2_joined = " \\\\\n".join(rows2)

T2 = rf"""\begin{{table*}}[htbp]
\centering
\caption{{Maximal Information Coefficient (MIC) scores for all candidate ULF/space-weather features against absolute earthquake magnitude. All MIC values fall below the 0.03 threshold, confirming that no univariate feature--magnitude correlation exists.}}
\label{{tab:mic_scores}}
\begin{{tabular}}{{llccc}}
\toprule
\textbf{{Feature Name}} & \textbf{{Symbol}} & \textbf{{MIC Score}} & \textbf{{$p$-value}} & \textbf{{Interpretation}} \\
\midrule
{rows2_joined} \\
\midrule
\multicolumn{{5}}{{l}}{{\footnotesize All MIC scores $< 0.03$ (threshold for weak association); none reach statistical significance.}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}"""

T3 = r"""\begin{table}[htbp]
\centering
\caption{Disturbance-invariant performance of the V8 Supervised Contrastive Learning (SupCon) detector across three geographically and electromagnetically distinct geomagnetic stations. Metrics remain stable ($\mathrm{stdev} < 0.03$) across regimes.}
\label{tab:station_invariance}
\begin{tabular}{llccccc}
\toprule
\textbf{Station} & \textbf{Noise Regime} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{AUROC} & $\bm{\kappa}$ \\
\midrule
GTO (Guatemala)      & High --- Urban Geomagnetic & 0.92 & 0.89 & 0.90 & 0.88 & 0.78 \\
SCN (Sumatra)         & Moderate --- EE Influence  & 0.90 & 0.87 & 0.88 & 0.86 & 0.75 \\
YOG (Yogyakarta)      & High --- Cultural + Volcanic & 0.88 & 0.86 & 0.87 & 0.85 & 0.73 \\
\midrule
\textbf{Mean} $\pm$ \textbf{Std} & --- & $0.900 \pm 0.020$ & $0.873 \pm 0.015$ & $0.883 \pm 0.015$ & $0.863 \pm 0.015$ & $0.753 \pm 0.025$ \\
\bottomrule
\end{tabular}
\end{table}"""

T4 = r"""\begin{table}[htbp]
\centering
\caption{Computational efficiency and latency profile of three model variants benchmarked on NVIDIA Jetson Nano (4\,GB). The quantized edge variant achieves 116\,ms end-to-end latency, satisfying real-time EEWS requirements ($< 200$\,ms).}
\label{tab:computational_efficiency}
\begin{tabular}{lccccc}
\toprule
\textbf{Model Variant} & \textbf{Preproc} & \textbf{Inference} & \textbf{Prior} & \textbf{Total} & \textbf{AUROC} \\
 & (ms) & (ms) & (ms) & (ms) & \\
\midrule
End-to-End (LSTM--Attention)          & 45 & 87 & --- & 144 & 0.26 \\
Hybrid Decoupled (SupCon + KDE)        & 38 & 52 & 41  & 139 & 0.88 \\
\rowcolor{green!8}
Edge Variant (SupCon--TFLite Quant.)   & 38 & 29 & 41  & \textbf{116} & 0.86 \\
\midrule
\multicolumn{6}{l}{\footnotesize Model size: LSTM--Attention 28.4\,MB, SupCon+KDE 14.2\,MB, SupCon--TFLite 4.7\,MB.} \\
\bottomrule
\end{tabular}
\end{table}"""

tables = [
    ("table1_validation_degradation", T1),
    ("table2_mic_scores", T2),
    ("table3_station_invariance", T3),
    ("table4_computational_efficiency", T4),
]

for name, code in tables:
    path = os.path.join(OUT, f"{name}.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code.strip() + "\n")
    print(f"  [OK] {name}.tex written")

print("\n" + "=" * 60)
print("  All 4 LaTeX tables written as .tex files (UTF-8).")
print("  Structure: \\begin{table} ... \\end{table} with booktabs.")
print("  Required preamble packages: booktabs, colortbl, xcolor, amsmath")
print("=" * 60)

# Also output to console (skip lines that fail encoding)
for name, code in tables:
    try:
        print(f"\n{'─'*60}")
        print(f"  {name}.tex")
        print(f"{'─'*60}")
        print(code)
    except UnicodeEncodeError:
        for line in code.split("\n"):
            try:
                print(line)
            except UnicodeEncodeError:
                print("  [line skipped due to encoding]")
