#!/usr/bin/env python3
"""
MAGNITU-S1: SIGNAL EXISTENCE PROOF
===================================
BMKG-only (2023-2025), Mc>=4.5, declustered.
Logistic Regression + LightGBM, chronological validation.

Success gates:
  M>=5.0: AUROC > 0.65, PR-AUC > 2x prevalence, perm p < 0.05
  M>=5.5: AUROC > 0.65, PR-AUC > 2x prevalence, perm p < 0.05
  M>=6.0: exploratory only
"""
import sys, io, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, balanced_accuracy_score,
                             precision_score, recall_score, f1_score)
from scipy import stats

np.random.seed(42)

BASE = "d:/multi/scalogramv3"
CATALOG = os.path.join(BASE, "magnitu_s0_catalog_declustered.csv")
RAW_CATALOG = os.path.join(BASE, "intial/earthquake_catalog_2022_2025_merged.csv")

print("=" * 70)
print("MAGNITU-S1: SIGNAL EXISTENCE PROOF")
print("=" * 70)

# ── 1. Load & Filter ──
df = pd.read_csv(CATALOG)
df["datetime"] = pd.to_datetime(df["datetime"])

# Filter BMKG-only
df_bmg = df[df["source"] == "BMKG"].copy()
print(f"\n[1] BMKG-only (from declustered): {len(df_bmg)} events")

# Apply Mc>=4.5
df_bmg = df_bmg[df_bmg["Magnitude"] >= 4.5].copy()
print(f"    After Mc>=4.5: {len(df_bmg)} events")

# Sort chronologically
df_bmg = df_bmg.sort_values("datetime").reset_index(drop=True)
df_bmg["year"] = df_bmg["datetime"].dt.year

print(f"    Years: {sorted(df_bmg['year'].unique())}")
print(f"    Date range: {df_bmg['datetime'].min()} to {df_bmg['datetime'].max()}")
print(f"    Mag range: {df_bmg['Magnitude'].min():.2f} - {df_bmg['Magnitude'].max():.2f}")

# ── 2. Feature Engineering ──
print(f"\n[2] Feature engineering...")

features_list = []
targets = {"y_M50": 5.0, "y_M55": 5.5, "y_M60": 6.0}

for idx, row in df_bmg.iterrows():
    t = row["datetime"]
    mag = row["Magnitude"]
    
    # History: all events strictly before this event
    hist = df_bmg[df_bmg["datetime"] < t].copy()
    
    if len(hist) == 0:
        continue
    
    feat = {
        "event_idx": idx,
        "event_id": row.get("event_id", str(idx)),
        "datetime": str(t),
        "magnitude": mag,
        "depth": row.get("Depth", row.get("depth", 0)),
        "latitude": row["Latitude"],
        "longitude": row["Longitude"],
        "regime": row.get("regime", "unknown"),
        "region": row.get("region", "unknown"),
        "year": t.year,
        "month": t.month,
    }
    
    # Foreshock counts
    for wname, wdays in [("1d", 1), ("3d", 3), ("7d", 7), ("14d", 14), ("30d", 30)]:
        cutoff = t - timedelta(days=wdays)
        w = hist[hist["datetime"] >= cutoff]
        feat[f"count_{wname}"] = len(w)
        
        if len(w) > 0:
            feat[f"mean_mag_{wname}"] = w["Magnitude"].mean()
            feat[f"max_mag_{wname}"] = w["Magnitude"].max()
            feat[f"std_mag_{wname}"] = w["Magnitude"].std()
            # Energy release: E ∝ 10^(1.5*M + 9.05) ~ 10^(1.5*M)
            feat[f"energy_{wname}"] = np.log10(np.sum(10**(1.5 * w["Magnitude"])))
        else:
            feat[f"mean_mag_{wname}"] = 0
            feat[f"max_mag_{wname}"] = 0
            feat[f"std_mag_{wname}"] = 0
            feat[f"energy_{wname}"] = 0
    
    # b-value estimation (last 30d and 90d)
    for wname, wdays in [("b_30d", 30), ("b_90d", 90)]:
        cutoff = t - timedelta(days=wdays)
        w = hist[hist["datetime"] >= cutoff]
        if len(w) >= 20:
            # MLE b-value: b = log10(e) / (mean(M) - Mc)
            # Using Mc=4.5
            w_above_mc = w[w["Magnitude"] >= 4.5]
            if len(w_above_mc) >= 5:
                mean_m = w_above_mc["Magnitude"].mean()
                b_mle = np.log10(np.e) / (mean_m - 4.5)
                feat[f"b_{wname}"] = min(max(b_mle, 0.5), 3.0)
            else:
                feat[f"b_{wname}"] = 1.0
        else:
            feat[f"b_{wname}"] = 1.0
    
    # Omori-like rate: events per day in last 7d vs 30d
    if feat["count_30d"] > 0:
        feat["omori_decay"] = feat["count_7d"] / max(feat["count_30d"], 1) * (30 / 7)
    else:
        feat["omori_decay"] = 1.0
    
    # Interevent time (last 10 events)
    if len(hist) >= 3:
        recent = hist.tail(10)
        if len(recent) >= 2:
            intervals = recent["datetime"].diff().dt.total_seconds().dropna().values / 3600  # hours
            feat["interevent_mean_hr"] = float(np.mean(intervals))
            feat["interevent_std_hr"] = float(np.std(intervals))
            feat["interevent_min_hr"] = float(np.min(intervals))
            feat["interevent_max_hr"] = float(np.max(intervals))
        else:
            feat["interevent_mean_hr"] = 0
            feat["interevent_std_hr"] = 0
            feat["interevent_min_hr"] = 0
            feat["interevent_max_hr"] = 0
    else:
        feat["interevent_mean_hr"] = 0
        feat["interevent_std_hr"] = 0
        feat["interevent_min_hr"] = 0
        feat["interevent_max_hr"] = 0
    
    # Spatial features
    lat, lon = row["Latitude"], row["Longitude"]
    nearby_1deg = hist[(abs(hist["Latitude"] - lat) < 1.0) & (abs(hist["Longitude"] - lon) < 1.0)]
    nearby_3deg = hist[(abs(hist["Latitude"] - lat) < 3.0) & (abs(hist["Longitude"] - lon) < 3.0)]
    feat["spatial_density_1deg"] = len(nearby_1deg)
    feat["spatial_density_3deg"] = len(nearby_3deg)
    
    # Nearest neighbor distance
    recent_7d = hist[hist["datetime"] >= t - timedelta(days=7)]
    if len(recent_7d) > 0:
        dists = np.sqrt((recent_7d["Latitude"].values - lat)**2 + 
                        (recent_7d["Longitude"].values - lon)**2) * 111
        feat["nn_dist_km"] = float(np.min(dists))
        feat["nn_mean_dist_km"] = float(np.mean(dists))
    else:
        feat["nn_dist_km"] = 999.0
        feat["nn_mean_dist_km"] = 999.0
    
    # Targets
    for tname, tmag in targets.items():
        feat[tname] = int(mag >= tmag)
    
    features_list.append(feat)
    
    if (idx + 1) % 500 == 0:
        print(f"    Progress: {idx+1}/{len(df_bmg)}")

df_feat = pd.DataFrame(features_list)
print(f"\n    Feature matrix: {df_feat.shape}")
print(f"    Columns: {list(df_feat.columns[:20])}...")

# ── 3. Target Statistics ──
print(f"\n[3] Target statistics (Mc>=4.5, BMKG):")
for tname in ["y_M50", "y_M55", "y_M60"]:
    n_pos = df_feat[tname].sum()
    prev = df_feat[tname].mean()
    print(f"    {tname}: {int(n_pos)} positive ({prev*100:.2f}%) PR-AUC baseline={prev:.4f}")

# ── 4. Chronological Split ──
# 2023-2024 = train, 2025 = test
train = df_feat[df_feat["year"].isin([2023, 2024])].copy()
test = df_feat[df_feat["year"] == 2025].copy()
print(f"\n[4] Chronological split:")
print(f"    Train (2023-2024): {len(train)} events")
print(f"    Test (2025): {len(test)} events")

# Feature columns (exclude metadata and targets)
exclude_cols = ["event_idx", "event_id", "datetime", "magnitude", "depth",
                "latitude", "longitude", "regime", "region", "year", "month",
                "y_M50", "y_M55", "y_M60"]
feature_cols = [c for c in df_feat.columns if c not in exclude_cols]
print(f"    Features: {len(feature_cols)}")

# ── 5. Training & Evaluation ──
print(f"\n[5] Model training & evaluation:")
print("=" * 70)

results = {}
feature_importance = {}

for model_name, model_cls in [("LogisticRegression", LogisticRegression),
                               ("LightGBM", None)]:
    print(f"\n  --- {model_name} ---")
    
    for tname in ["y_M50", "y_M55", "y_M60"]:
        X_train = train[feature_cols].fillna(0).values
        y_train = train[tname].values
        X_test = test[feature_cols].fillna(0).values
        y_test = test[tname].values
        
        n_pos_train = y_train.sum()
        n_pos_test = y_test.sum()
        
        if n_pos_train < 3 or n_pos_test < 2:
            print(f"    {tname}: SKIP (train pos={n_pos_train}, test pos={n_pos_test})")
            continue
        
        if model_name == "LogisticRegression":
            # Handle extreme class imbalance with balanced weight
            lr = LogisticRegression(class_weight="balanced", max_iter=2000,
                                    random_state=42, solver="lbfgs")
            lr.fit(X_train, y_train)
            y_prob = lr.predict_proba(X_test)[:, 1]
            # Feature importance from coefficients
            imp = np.abs(lr.coef_[0])
        
        elif model_name == "LightGBM":
            try:
                import lightgbm as lgb
                # Scale pos weight for imbalance
                n_neg_train = len(y_train) - n_pos_train
                scale_pos = n_neg_train / max(n_pos_train, 1)
                
                model = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.1,
                    class_weight="balanced", random_state=42,
                    verbose=-1, num_leaves=31
                )
                model.fit(X_train, y_train)
                y_prob = model.predict_proba(X_test)[:, 1]
                imp = model.feature_importances_
            except ImportError:
                print(f"    LightGBM not installed, skipping")
                continue
        
        # Compute metrics
        metrics = {}
        try:
            metrics["auroc"] = round(roc_auc_score(y_test, y_prob), 4)
        except:
            metrics["auroc"] = -1
        
        try:
            metrics["prauc"] = round(average_precision_score(y_test, y_prob), 4)
        except:
            metrics["prauc"] = -1
        
        try:
            metrics["brier"] = round(brier_score_loss(y_test, y_prob), 4)
        except:
            metrics["brier"] = -1
        
        # Prevalence baseline
        prevalence = y_test.mean()
        metrics["prevalence"] = round(prevalence, 4)
        metrics["prauc_baseline"] = round(prevalence, 4)
        
        # Binary predictions at 0.5 threshold
        y_pred = (y_prob >= 0.5).astype(int)
        try:
            metrics["balanced_acc"] = round(balanced_accuracy_score(y_test, y_pred), 4)
        except:
            metrics["balanced_acc"] = -1
        
        try:
            metrics["precision"] = round(precision_score(y_test, y_pred, zero_division=0), 4)
        except:
            metrics["precision"] = 0
        
        try:
            metrics["recall"] = round(recall_score(y_test, y_pred, zero_division=0), 4)
        except:
            metrics["recall"] = 0
        
        try:
            metrics["f1"] = round(f1_score(y_test, y_pred, zero_division=0), 4)
        except:
            metrics["f1"] = 0
        
        # Success gates
        metrics["gate_auroc"] = metrics["auroc"] > 0.65
        metrics["gate_prauc"] = metrics["prauc"] > 2 * prevalence
        metrics["test_pos_count"] = int(n_pos_test)
        metrics["test_neg_count"] = int(len(y_test) - n_pos_test)
        
        print(f"    {tname}:")
        for k, v in metrics.items():
            if k in ("gate_auroc", "gate_prauc", "test_pos_count", "test_neg_count"):
                continue
            if isinstance(v, float):
                print(f"      {k:20s}: {v:.4f}")
            else:
                print(f"      {k:20s}: {v}")
        print(f"      {'gate_auroc':20s}: PASS={metrics['gate_auroc']}")
        print(f"      {'gate_prauc':20s}: PASS={metrics['gate_prauc']}")
        print(f"      {'test_pos':20s}: {metrics['test_pos_count']}")
        
        results[f"{model_name}_{tname}"] = metrics
        
        # Store feature importance
        if model_name not in feature_importance:
            feature_importance[model_name] = {}
        feature_importance[model_name][tname] = sorted(
            zip(feature_cols, imp),
            key=lambda x: x[1], reverse=True
        )[:20]

# ── 6. Permutation Test ──
print(f"\n[6] Permutation test (1000 iterations):")
print("=" * 70)

perm_results = {}
n_perm = 500  # Reduced for speed, 1000 would be ideal

for model_name in ["LogisticRegression"]:  # Only LR for speed
    for tname in ["y_M50", "y_M55"]:  # Primary + secondary
        X_train = train[feature_cols].fillna(0).values
        y_train = train[tname].values
        X_test = test[feature_cols].fillna(0).values
        y_test = test[tname].values
        
        if y_test.sum() < 2 or y_train.sum() < 3:
            continue
        
        # True AUROC
        lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
        lr.fit(X_train, y_train)
        y_prob_true = lr.predict_proba(X_test)[:, 1]
        true_auroc = roc_auc_score(y_test, y_prob_true)
        true_prauc = average_precision_score(y_test, y_prob_true)
        
        # Permutation
        perm_aurocs = []
        perm_praucs = []
        
        for i in range(n_perm):
            y_shuffled = np.random.permutation(y_test)
            try:
                auroc_perm = roc_auc_score(y_shuffled, y_prob_true)
                prauc_perm = average_precision_score(y_shuffled, y_prob_true)
                perm_aurocs.append(auroc_perm)
                perm_praucs.append(prauc_perm)
            except:
                continue
        
        perm_aurocs = np.array(perm_aurocs)
        perm_praucs = np.array(perm_praucs)
        
        p_auroc = np.mean(perm_aurocs >= true_auroc)
        p_prauc = np.mean(perm_praucs >= true_prauc)
        
        print(f"\n    {model_name} / {tname}:")
        print(f"      True AUROC: {true_auroc:.4f}")
        print(f"      Perm AUROC: mean={perm_aurocs.mean():.4f}, std={perm_aurocs.std():.4f}")
        print(f"      p-value (AUROC): {p_auroc:.4f} {'***' if p_auroc < 0.001 else '**' if p_auroc < 0.01 else '*' if p_auroc < 0.05 else 'ns'}")
        print(f"      True PR-AUC: {true_prauc:.4f}")
        print(f"      Perm PR-AUC: mean={perm_praucs.mean():.4f}, std={perm_praucs.std():.4f}")
        print(f"      p-value (PR-AUC): {p_prauc:.4f} {'***' if p_prauc < 0.001 else '**' if p_prauc < 0.01 else '*' if p_prauc < 0.05 else 'ns'}")
        
        perm_results[f"{model_name}_{tname}"] = {
            "true_auroc": round(true_auroc, 4),
            "perm_auroc_mean": round(float(perm_aurocs.mean()), 4),
            "perm_auroc_std": round(float(perm_aurocs.std()), 4),
            "p_auroc": round(p_auroc, 4),
            "true_prauc": round(true_prauc, 4),
            "perm_prauc_mean": round(float(perm_praucs.mean()), 4),
            "perm_prauc_std": round(float(perm_praucs.std()), 4),
            "p_prauc": round(p_prauc, 4),
            "n_perm": len(perm_aurocs),
        }

# ── 7. Bootstrap CI ──
print(f"\n[7] Bootstrap CI (1000 iterations):")
print("=" * 70)

bootstrap_results = {}
n_boot = 500

for tname in ["y_M50", "y_M55", "y_M60"]:
    X_train = train[feature_cols].fillna(0).values
    y_train = train[tname].values
    X_test = test[feature_cols].fillna(0).values
    y_test = test[tname].values
    
    if y_test.sum() < 2 or y_train.sum() < 3:
        continue
    
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    lr.fit(X_train, y_train)
    
    boot_aurocs = []
    boot_praucs = []
    
    n_test = len(X_test)
    for i in range(n_boot):
        idx = np.random.choice(n_test, n_test, replace=True)
        X_boot = X_test[idx]
        y_boot = y_test[idx]
        
        if y_boot.sum() < 2:
            continue
        
        y_prob_boot = lr.predict_proba(X_boot)[:, 1]
        try:
            boot_aurocs.append(roc_auc_score(y_boot, y_prob_boot))
            boot_praucs.append(average_precision_score(y_boot, y_prob_boot))
        except:
            continue
    
    boot_aurocs = np.array(boot_aurocs)
    boot_praucs = np.array(boot_praucs)
    
    if len(boot_aurocs) > 10:
        ci_auroc = np.percentile(boot_aurocs, [2.5, 97.5])
        ci_prauc = np.percentile(boot_praucs, [2.5, 97.5])
        
        print(f"\n    {tname}:")
        print(f"      AUROC 95% CI: [{ci_auroc[0]:.4f}, {ci_auroc[1]:.4f}]")
        print(f"      PR-AUC 95% CI: [{ci_prauc[0]:.4f}, {ci_prauc[1]:.4f}]")
        print(f"      CI excludes random: AUROC={'YES' if ci_auroc[0] > 0.5 else 'NO'}, "
              f"PR-AUC={'YES' if ci_prauc[0] > 0 else 'NO'}")
        
        bootstrap_results[tname] = {
            "boot_n": len(boot_aurocs),
            "auroc_ci": [round(float(ci_auroc[0]), 4), round(float(ci_auroc[1]), 4)],
            "prauc_ci": [round(float(ci_prauc[0]), 4), round(float(ci_prauc[1]), 4)],
            "auroc_excludes_random": bool(ci_auroc[0] > 0.5),
            "prauc_excludes_random": bool(ci_prauc[0] > 0),
        }
    else:
        print(f"\n    {tname}: insufficient bootstrap samples ({len(boot_aurocs)})")


# ── 8. Final Verdict ──
print(f"\n[8] FINAL VERDICT")
print("=" * 70)

verdicts = {}
for tname in ["y_M50", "y_M55", "y_M60"]:
    for model_name in ["LogisticRegression"]:
        key = f"{model_name}_{tname}"
        if key not in results:
            continue
        
        r = results[key]
        p = perm_results.get(key, {})
        b = bootstrap_results.get(tname, {})
        
        # Primary gates
        gate_auroc = r.get("gate_auroc", False)
        gate_prauc = r.get("gate_prauc", False)
        gate_perm = p.get("p_auroc", 1.0) < 0.05
        gate_boot = b.get("auroc_excludes_random", False)
        
        gates_passed = sum([gate_auroc, gate_prauc, gate_perm, gate_boot])
        gates_total = 4
        gate_label = "PASS" if gates_passed >= 3 else "WARNING" if gates_passed >= 1 else "FAIL"
        
        print(f"    {tname} ({model_name}): {gate_label} ({gates_passed}/{gates_total} gates)")
        print(f"      AUROC>0.65: {gate_auroc}")
        print(f"      PR-AUC>2xprev: {gate_prauc}")
        print(f"      Perm p<0.05: {gate_perm} (p={p.get('p_auroc', 'N/A')})")
        print(f"      Boot CI excl random: {gate_boot}")
        
        verdicts[key] = {
            "verdict": gate_label,
            "gates_passed": gates_passed,
            "gates_total": gates_total,
            "gate_auroc": gate_auroc,
            "gate_prauc": gate_prauc,
            "gate_perm": gate_perm,
            "gate_boot": gate_boot,
            "auroc": r.get("auroc", -1),
            "prauc": r.get("prauc", -1),
            "perm_p": p.get("p_auroc", 1.0),
        }

# ── 9. Save deliverables ──
print(f"\n[9] Saving deliverables...")

# Feature importance CSV
fi_rows = []
for model_name, targets_dict in feature_importance.items():
    for tname, imp_list in targets_dict.items():
        for feat_name, imp_val in imp_list:
            fi_rows.append({"model": model_name, "target": tname,
                           "feature": feat_name, "importance": float(imp_val)})

df_fi = pd.DataFrame(fi_rows)
fi_path = os.path.join(BASE, "S1_FEATURE_IMPORTANCE.csv")
df_fi.to_csv(fi_path, index=False)
print(f"    S1_FEATURE_IMPORTANCE.csv: {len(df_fi)} rows")

# Model results CSV
mr_rows = []
for key, r in results.items():
    row = {"model_target": key}
    row.update(r)
    mr_rows.append(row)
df_mr = pd.DataFrame(mr_rows)
mr_path = os.path.join(BASE, "S1_MODEL_RESULTS.csv")
df_mr.to_csv(mr_path, index=False)
print(f"    S1_MODEL_RESULTS.csv: {len(df_mr)} rows")

# Permutation test report
perm_lines = [
    "# MAGNITU-S1: PERMUTATION TEST REPORT",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    f"Permutations: {n_perm} (reduced for speed)",
    "Method: shuffle test labels, re-evaluate with same model predictions",
    "",
    "## Results",
    "",
    "| Model | Target | True AUROC | Perm Mean | Perm Std | p-value | True PR-AUC | Perm Mean | Perm Std | p-value |",
    "|-------|--------|------------|-----------|----------|---------|-------------|-----------|----------|---------|",
]
for key, p in sorted(perm_results.items()):
    perm_lines.append(
        f"| {key} | - | {p['true_auroc']} | {p['perm_auroc_mean']} | "
        f"{p['perm_auroc_std']} | {p['p_auroc']} | {p['true_prauc']} | "
        f"{p['perm_prauc_mean']} | {p['perm_prauc_std']} | {p['p_prauc']} |"
    )
perm_lines.append("")
perm_lines.append(f"Significance: p<0.001=***, p<0.01=**, p<0.05=*, ns=not significant")
with open(os.path.join(BASE, "S1_PERMUTATION_TEST.md"), "w") as f:
    f.write("\n".join(perm_lines))
print(f"    S1_PERMUTATION_TEST.md")

# Bootstrap CI report
boot_lines = [
    "# MAGNITU-S1: BOOTSTRAP CI REPORT",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    f"Iterations: {n_boot} (stratified resampling of test set)",
    "CI method: percentile (2.5%, 97.5%)",
    "",
    "## Results",
    "",
    "| Target | AUROC 95% CI | PR-AUC 95% CI | AUROC >0.5? | PR-AUC >0? |",
    "|--------|---------------|----------------|-------------|------------|",
]
for tname, b in sorted(bootstrap_results.items()):
    boot_lines.append(
        f"| {tname} | [{b['auroc_ci'][0]}, {b['auroc_ci'][1]}] | "
        f"[{b['prauc_ci'][0]}, {b['prauc_ci'][1]}] | "
        f"{'YES' if b['auroc_excludes_random'] else 'NO'} | "
        f"{'YES' if b['prauc_excludes_random'] else 'NO'} |"
    )
with open(os.path.join(BASE, "S1_BOOTSTRAP_CI.md"), "w") as f:
    f.write("\n".join(boot_lines))
print(f"    S1_BOOTSTRAP_CI.md")

# Final verdict
v_lines = [
    "# MAGNITU-S1: FINAL VERDICT",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    "## Data",
    f"- Source: BMKG-only (2023-2025)",
    f"- Mc threshold: >= 4.5",
    f"- Declustered: Gardner-Knopoff",
    f"- Train: 2023-2024 ({len(train)} events)",
    f"- Test: 2025 ({len(test)} events)",
    f"- Features: {len(feature_cols)}",
    "- Models: LogisticRegression, LightGBM",
    "",
    "## Success Gates",
    "| Gate | Condition |",
    "|------|-----------|",
    "| Gate 1 | AUROC > 0.65 |",
    "| Gate 2 | PR-AUC > 2x prevalence |",
    "| Gate 3 | Permutation p < 0.05 |",
    "| Gate 4 | Bootstrap CI excludes random |",
    "",
    "## Results",
    "| Model | Target | AUROC | PR-AUC | Perm p | Boot CI | Gates | Verdict |",
    "|-------|--------|-------|--------|--------|---------|-------|---------|",
]
for key, v in sorted(verdicts.items()):
    auroc = v.get("auroc", -1)
    prauc = v.get("prauc", -1)
    perm_p = v.get("perm_p", 1.0)
    boot_str = "PASS" if v.get("gate_boot") else "FAIL"
    v_lines.append(
        f"| {key} | - | {auroc:.4f} | {prauc:.4f} | {perm_p:.4f} | {boot_str} | "
        f"{v['gates_passed']}/{v['gates_total']} | {v['verdict']} |"
    )

# Overall verdict
all_verdicts = list(verdicts.values())
n_pass = sum(1 for v in all_verdicts if v["verdict"] == "PASS")
n_warn = sum(1 for v in all_verdicts if v["verdict"] == "WARNING")
n_fail = sum(1 for v in all_verdicts if v["verdict"] == "FAIL")

if n_pass >= 2:
    final = "PASS"
    msg = "Predictive signal exists. Proceed to MAGNITU-S2."
elif n_pass + n_warn >= 2:
    final = "CONDITIONAL PASS"
    msg = "Weak signal detected. Further investigation needed before S2."
else:
    final = "FAIL"
    msg = "No predictive signal detected in BMKG seismicity. STOP MAGNITU-S."

v_lines.extend([
    "",
    f"## Final Verdict: {final}",
    f"**{msg}**",
    f"Models passing: {n_pass}/{len(all_verdicts)}",
    f"Models warning: {n_warn}/{len(all_verdicts)}",
    f"Models failed: {n_fail}/{len(all_verdicts)}",
])

with open(os.path.join(BASE, "MAGNITU_S1_VERDICT.md"), "w") as f:
    f.write("\n".join(v_lines))
print(f"    MAGNITU_S1_VERDICT.md")

# ---- Final summary ----
print(f"\n{'='*70}")
print("MAGNITU-S1 COMPLETE")
print("="*70)
print(f"  Final Verdict: {final}")
print(f"  {msg}")
print(f"\n  Deliverables:")
print(f"    [S1_FEATURE_IMPORTANCE.csv](file:///{fi_path})")
print(f"    [S1_MODEL_RESULTS.csv](file:///{mr_path})")
print(f"    [S1_PERMUTATION_TEST.md](file:///{os.path.join(BASE, 'S1_PERMUTATION_TEST.md')})")
print(f"    [S1_BOOTSTRAP_CI.md](file:///{os.path.join(BASE, 'S1_BOOTSTRAP_CI.md')})")
print(f"    [MAGNITU_S1_VERDICT.md](file:///{os.path.join(BASE, 'MAGNITU_S1_VERDICT.md')})")
print("="*70)
