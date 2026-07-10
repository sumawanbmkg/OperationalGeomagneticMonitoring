#!/usr/bin/env python3
"""
MAGNITU-S1R: REALITY CHECK
===========================
Determine whether M>=6.0 signal (AUROC~0.70) is
real predictive signal or clustering artifact.

Datasets: A (Mc4.5 declustered), B (Mc4.0 declustered), C (Mc4.0 raw)
Targets: P(M>=6.0 within 7d), P(M>=6.0 within 14d) — window-based
Validation: chronological 2023-2024 train, 2025 test
"""
import sys, io, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, precision_recall_curve)
from scipy import stats

np.random.seed(42)

BASE = "d:/multi/scalogramv3"
DECLUSTERED_CATALOG = os.path.join(BASE, "magnitu_s0_catalog_declustered.csv")
RAW_CATALOG = os.path.join(BASE, "intial/earthquake_catalog_2022_2025_merged.csv")
OUT = BASE

print("=" * 70)
print("MAGNITU-S1R: REALITY CHECK")
print("Is M>=6.0 signal real or clustering artifact?")
print("=" * 70)

# ── Load ──
df_dec = pd.read_csv(DECLUSTERED_CATALOG)
df_dec["datetime"] = pd.to_datetime(df_dec["datetime"])
df_raw = pd.read_csv(RAW_CATALOG)
df_raw["datetime"] = pd.to_datetime(df_raw["datetime"])

print(f"\nLoaded: declustered={len(df_dec)}, raw={len(df_raw)}")


def build_window_dataset(df_source, mc_threshold, label_for_logging):
    """
    Window-based target construction.
    For each day with events >= mc_threshold, check if M>=6.0 occurs within horizon.
    Features computed from history BEFORE each day.
    """
    # Filter to BMKG only
    df_src = df_source[df_source["source"] == "BMKG"].copy()
    df_src = df_src[df_src["Magnitude"] >= mc_threshold]
    df_src = df_src.sort_values("datetime").reset_index(drop=True)
    df_src["date"] = df_src["datetime"].dt.date

    print(f"\n  [{label_for_logging}] BMKG events >= M{mc_threshold}: {len(df_src)}")

    # Build daily bins
    all_dates = sorted(df_src["date"].unique())
    if len(all_dates) < 10:
        print(f"  [{label_for_logging}] Too few days ({len(all_dates)}), skipping")
        return None

    # For each day, compute features and target
    rows = []
    events_by_date = df_src.groupby("date")

    for day_idx, day in enumerate(all_dates):
        day_dt = pd.Timestamp(day)

        # Events on this day
        day_events = df_src[df_src["date"] == day]
        if len(day_events) == 0:
            continue

        # History: all events strictly BEFORE this day
        hist = df_src[df_src["datetime"] < day_dt].copy()

        if len(hist) < 10:
            continue

        # Target: any M>=6.0 event in [day, day + horizon]
        feat = {
            "date": str(day),
            "year": day_dt.year,
            "month": day_dt.month,
            "day_of_year": day_dt.dayofyear,
        }

        for horizon, h_name in [(7, "7d"), (14, "14d")]:
            horizon_end = day_dt + timedelta(days=horizon)
            future = df_src[(df_src["datetime"] >= day_dt) &
                           (df_src["datetime"] < horizon_end)]
            target = int((future["Magnitude"] >= 6.0).any())
            feat[f"y_M60_{h_name}"] = target

        # --- Features from history (strictly before this day) ---

        # Foreshock counts at windows
        for wname, wdays in [("1d", 1), ("3d", 3), ("7d", 7), ("14d", 14), ("30d", 30)]:
            cutoff = day_dt - timedelta(days=wdays)
            w = hist[hist["datetime"] >= cutoff]
            feat[f"count_{wname}"] = len(w)
            if len(w) > 0:
                feat[f"mean_mag_{wname}"] = w["Magnitude"].mean()
                feat[f"max_mag_{wname}"] = w["Magnitude"].max()
                feat[f"energy_{wname}"] = np.log10(np.sum(10**(1.5 * w["Magnitude"])))
                feat[f"std_mag_{wname}"] = w["Magnitude"].std() if len(w) > 1 else 0
            else:
                feat[f"mean_mag_{wname}"] = 0
                feat[f"max_mag_{wname}"] = 0
                feat[f"energy_{wname}"] = 0
                feat[f"std_mag_{wname}"] = 0

        # b-value (30d, 90d)
        for wname, wdays in [("30d", 30), ("90d", 90)]:
            cutoff = day_dt - timedelta(days=wdays)
            w = hist[hist["datetime"] >= cutoff]
            if len(w) >= 10:
                mean_m = w["Magnitude"].mean()
                mc_local = max(mc_threshold, 4.0)
                if mean_m > mc_local:
                    feat[f"b_{wname}"] = min(max(np.log10(np.e) / (mean_m - mc_local), 0.5), 3.0)
                else:
                    feat[f"b_{wname}"] = 1.0
            else:
                feat[f"b_{wname}"] = 1.0

        # Omori rate
        feat["omori_rate"] = feat["count_7d"] / max(feat["count_30d"], 1) * (30/7) if feat["count_30d"] > 0 else 1.0

        # Interevent time
        recent = hist.tail(15)
        if len(recent) >= 2:
            intervals = recent["datetime"].diff().dt.total_seconds().dropna() / 3600
            feat["interevent_mean_hr"] = float(intervals.mean())
            feat["interevent_std_hr"] = float(intervals.std()) if len(intervals) > 1 else 0
            feat["interevent_min_hr"] = float(intervals.min())
        else:
            feat["interevent_mean_hr"] = 0
            feat["interevent_std_hr"] = 0
            feat["interevent_min_hr"] = 0

        # Spatial: cluster density (events within 1° and 3° of mean location)
        recent_30d = hist[hist["datetime"] >= day_dt - timedelta(days=30)]
        if len(recent_30d) > 0:
            mean_lat = recent_30d["Latitude"].mean()
            mean_lon = recent_30d["Longitude"].mean()
            feat["cluster_density_1deg"] = int(len(recent_30d[
                (abs(recent_30d["Latitude"] - mean_lat) < 1.0) &
                (abs(recent_30d["Longitude"] - mean_lon) < 1.0)
            ]))
            feat["cluster_density_3deg"] = int(len(recent_30d[
                (abs(recent_30d["Latitude"] - mean_lat) < 3.0) &
                (abs(recent_30d["Longitude"] - mean_lon) < 3.0)
            ]))
            # Mean distance to nearest neighbor
            if len(recent_30d) > 1:
                dists = []
                for _, ev in recent_30d.tail(20).iterrows():
                    others = recent_30d[recent_30d["datetime"] != ev["datetime"]]
                    if len(others) > 0:
                        d = np.sqrt((others["Latitude"] - ev["Latitude"])**2 +
                                    (others["Longitude"] - ev["Longitude"])**2) * 111
                        dists.append(d.min())
                feat["nn_dist_km"] = float(np.mean(dists)) if dists else 999.0
            else:
                feat["nn_dist_km"] = 999.0
        else:
            feat["cluster_density_1deg"] = 0
            feat["cluster_density_3deg"] = 0
            feat["nn_dist_km"] = 999.0

        # Seismic moment sum (30d)
        recent_30d = hist[hist["datetime"] >= day_dt - timedelta(days=30)]
        if len(recent_30d) > 0:
            # M0 ∝ 10^(1.5*M + 9.05) — log10 scale
            feat["seismic_moment_log"] = np.log10(np.sum(10**(1.5 * recent_30d["Magnitude"] + 9.05)))
        else:
            feat["seismic_moment_log"] = 0

        # Magnitude variance (30d)
        feat["mag_var_30d"] = recent_30d["Magnitude"].var() if len(recent_30d) > 1 else 0

        rows.append(feat)

    df_out = pd.DataFrame(rows)
    print(f"  [{label_for_logging}] Window samples: {len(df_out)}")
    for h in ["7d", "14d"]:
        col = f"y_M60_{h}"
        n = df_out[col].sum()
        p = df_out[col].mean()
        print(f"  [{label_for_logging}] {col}: {int(n)} positive ({p*100:.2f}%) prevalence={p:.4f}")

    return df_out


def train_and_evaluate(X_train, y_train, X_test, y_test, feature_cols, target_name, dataset_name):
    """Train LR + LightGBM, return results dict"""
    results = {}

    if y_test.sum() < 2:
        print(f"    {target_name}: SKIP (test pos={y_test.sum()})")
        return results

    for model_name in ["LogisticRegression", "LightGBM"]:
        if model_name == "LogisticRegression":
            lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
            lr.fit(X_train, y_train)
            y_prob = lr.predict_proba(X_test)[:, 1]
        elif model_name == "LightGBM":
            try:
                import lightgbm as lgb
                model = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.1,
                    class_weight="balanced", random_state=42, verbose=-1
                )
                model.fit(X_train, y_train)
                y_prob = model.predict_proba(X_test)[:, 1]
            except ImportError:
                continue

        try:
            auroc = round(roc_auc_score(y_test, y_prob), 4)
        except:
            auroc = -1
        try:
            prauc = round(average_precision_score(y_test, y_prob), 4)
        except:
            prauc = -1

        prev = y_test.mean()
        gate_auroc = auroc > 0.70
        gate_prauc = prauc > 3 * prev

        results[f"{model_name}_{target_name}"] = {
            "auroc": auroc, "prauc": prauc, "prevalence": round(prev, 4),
            "gate_auroc": gate_auroc, "gate_prauc": gate_prauc,
            "test_pos": int(y_test.sum()),
        }

    return results


def compute_lead_time(df_source, df_with_dates, target_col):
    """Compute median lead time: days between first feature sample and M>=6.0 event"""
    # Get all M>=6.0 events in test set
    df_raw = df_source.copy()
    big_events = df_raw[(df_raw["Magnitude"] >= 6.0)].copy()
    big_events["date"] = pd.to_datetime(big_events["datetime"]).dt.date

    # For each test date where target is positive, find how many days before the first M>=6.0 event
    test_pos_dates = df_with_dates[df_with_dates[target_col] == 1]["date"].values
    if len(test_pos_dates) == 0:
        return None, []

    lead_times = []
    for pos_date in test_pos_dates:
        pos_dt = pd.Timestamp(pos_date).date()
        # Find first M>=6.0 event on or after this date
        future_big = big_events[big_events["date"] >= pos_dt]
        if len(future_big) > 0:
            first_big = future_big["date"].min()
            lead_days = (pd.Timestamp(first_big) - pd.Timestamp(pos_dt)).days
            lead_times.append(lead_days)

    if lead_times:
        return float(np.median(lead_times)), lead_times
    return None, []


# ── MAIN ──
all_results = {}
all_perm = {}
all_boot = {}
lead_time_results = {}

DATASETS = {
    "A": {"threshold": 4.5, "source": "declustered", "label": "Dataset A: Mc4.5+decl"},
    "B": {"threshold": 4.0, "source": "declustered", "label": "Dataset B: Mc4.0+decl"},
    "C": {"threshold": 4.0, "source": "raw",         "label": "Dataset C: Mc4.0+raw"},
}

for ds_key, ds_config in DATASETS.items():
    print(f"\n{'='*70}")
    print(f"DATASET {ds_key}: {ds_config['label']}")
    print("="*70)

    df_src = df_dec if ds_config["source"] == "declustered" else df_raw

    df_feat = build_window_dataset(df_src, ds_config["threshold"], ds_config["label"])
    if df_feat is None:
        continue

    # Chronological split
    train = df_feat[df_feat["year"].isin([2023, 2024])].copy()
    test = df_feat[df_feat["year"] == 2025].copy()
    print(f"  Train (2023-2024): {len(train)}, Test (2025): {len(test)}")

    # Feature columns
    exclude = ["date", "year", "month", "day_of_year",
               "y_M60_7d", "y_M60_14d"]
    feat_cols = [c for c in df_feat.columns if c not in exclude]

    for target_col in ["y_M60_7d", "y_M60_14d"]:
        print(f"\n  --- {target_col} ---")

        X_train = train[feat_cols].fillna(0).values
        y_train = train[target_col].values
        X_test = test[feat_cols].fillna(0).values
        y_test = test[target_col].values

        prev = y_test.mean()
        print(f"    Train pos: {int(y_train.sum())} ({y_train.mean():.4f}), "
              f"Test pos: {int(y_test.sum())} ({prev:.4f})")

        if y_test.sum() < 2:
            print(f"    SKIP: too few test positives")
            continue

        # Train & evaluate
        res = train_and_evaluate(X_train, y_train, X_test, y_test, feat_cols, target_col, ds_key)
        for k, v in res.items():
            print(f"    {k}: AUROC={v['auroc']:.4f}  PR-AUC={v['prauc']:.4f}  "
                  f"(baseline={v['prevalence']:.4f})  gates: A={v['gate_auroc']} P={v['gate_prauc']}")
            all_results[f"{ds_key}_{k}"] = v

        # Lead time for test set positive dates
        median_lt, lead_times = compute_lead_time(
            df_src, test, target_col
        )
        if median_lt is not None:
            print(f"    Lead time: median={median_lt:.1f} days, n={len(lead_times)}")
            for k in res:
                res_key = f"{ds_key}_{k}"
                if res_key in all_results:
                    all_results[res_key]["lead_time_median"] = median_lt
        else:
            print(f"    Lead time: N/A")

        # Permutation test (LR only, 300 iters)
        print(f"\n    Permutation test (300 iterations)...")
        n_perm = 300
        lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
        lr.fit(X_train, y_train)
        y_prob_true = lr.predict_proba(X_test)[:, 1]
        true_auroc = roc_auc_score(y_test, y_prob_true)

        perm_aurocs = []
        for _ in range(n_perm):
            y_perm = np.random.permutation(y_test)
            try:
                perm_aurocs.append(roc_auc_score(y_perm, y_prob_true))
            except:
                pass

        perm_aurocs = np.array(perm_aurocs)
        p_val = float(np.mean(perm_aurocs >= true_auroc))
        gate_perm = p_val < 0.05

        print(f"    True AUROC: {true_auroc:.4f}")
        print(f"    Permuted AUROC: mean={perm_aurocs.mean():.4f}, std={perm_aurocs.std():.4f}")
        print(f"    p-value: {p_val:.4f} {'***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'}")

        perm_key = f"{ds_key}_LR_{target_col}"
        all_perm[perm_key] = {
            "true_auroc": round(true_auroc, 4),
            "perm_mean": round(float(perm_aurocs.mean()), 4),
            "perm_std": round(float(perm_aurocs.std()), 4),
            "p_value": p_val,
            "gate": gate_perm,
            "n_perm": len(perm_aurocs),
        }

        # Bootstrap CI (200 iters)
        print(f"\n    Bootstrap CI (200 iterations)...")
        n_boot = 200
        n_test = len(X_test)
        boot_aurocs = []
        boot_praucs = []
        for _ in range(n_boot):
            idx = np.random.choice(n_test, n_test, replace=True)
            X_b = X_test[idx]
            y_b = y_test[idx]
            if y_b.sum() < 2:
                continue
            y_prob_b = lr.predict_proba(X_b)[:, 1]
            try:
                boot_aurocs.append(roc_auc_score(y_b, y_prob_b))
                boot_praucs.append(average_precision_score(y_b, y_prob_b))
            except:
                continue

        boot_aurocs = np.array(boot_aurocs)
        boot_praucs = np.array(boot_praucs)

        if len(boot_aurocs) > 10:
            ci_auroc = np.percentile(boot_aurocs, [2.5, 97.5])
            ci_prauc = np.percentile(boot_praucs, [2.5, 97.5])
            gate_boot = ci_auroc[0] > 0.5

            print(f"    AUROC 95% CI: [{ci_auroc[0]:.4f}, {ci_auroc[1]:.4f}]")
            print(f"    PR-AUC 95% CI: [{ci_prauc[0]:.4f}, {ci_prauc[1]:.4f}]")
            print(f"    CI excludes 0.5: {'YES' if gate_boot else 'NO'}")

            boot_key = f"{ds_key}_LR_{target_col}"
            all_boot[boot_key] = {
                "auroc_ci": [round(float(ci_auroc[0]), 4), round(float(ci_auroc[1]), 4)],
                "prauc_ci": [round(float(ci_prauc[0]), 4), round(float(ci_prauc[1]), 4)],
                "excludes_random": gate_boot,
            }

# ══════════════════════════════════════════════════════════════════════
# FINAL VERDICT
# ══════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("S1R FINAL VERDICT MATRIX")
print("="*70)

print(f"\n{'Key':<35} {'AUROC':>8} {'PR-AUC':>8} {'GateA':>7} {'GateP':>7} {'Perm':>6} {'Boot':>6} {'Overall':>10}")
print("-" * 90)

final_matrix = {}
for key in sorted(all_results.keys()):
    r = all_results[key]
    perm = all_perm.get(key, {})
    boot = all_boot.get(key, {})

    gate_perm = perm.get("gate", False)
    gate_boot = boot.get("excludes_random", False)
    gates = sum([r.get("gate_auroc", False), r.get("gate_prauc", False),
                 gate_perm, gate_boot])
    verdict = "PASS" if gates >= 3 else "WARN" if gates >= 1 else "FAIL"

    perm_p = perm.get("p_value", 1.0)
    boot_str = "EXCL" if gate_boot else "incl"

    print(f"{key:<35} {r['auroc']:>8.4f} {r['prauc']:>8.4f} "
          f"{str(r['gate_auroc']):>7} {str(r['gate_prauc']):>7} "
          f"{perm_p:>6.3f} {boot_str:>6} {verdict:>10}")

    final_matrix[key] = {
        "auroc": r.get("auroc", -1),
        "prauc": r.get("prauc", -1),
        "prevalence": r.get("prevalence", 0),
        "gate_auroc": r.get("gate_auroc", False),
        "gate_prauc": r.get("gate_prauc", False),
        "gate_perm": gate_perm,
        "perm_p": round(perm_p, 4),
        "gate_boot": gate_boot,
        "boot_ci": boot.get("auroc_ci", []),
        "lead_time": r.get("lead_time_median"),
        "gates_passed": gates,
        "verdict": verdict,
    }

# ── Cross-dataset analysis ──
print(f"\n{'='*70}")
print("CROSS-DATASET ANALYSIS")
print("="*70)

dataset_pass = {}
for ds_key in ["A", "B", "C"]:
    ds_results = {k: v for k, v in final_matrix.items() if k.startswith(f"{ds_key}_")}
    n_pass = sum(1 for v in ds_results.values() if v["verdict"] == "PASS")
    n_total = len(ds_results)
    best_auroc = max((v["auroc"] for v in ds_results.values()), default=0)
    best_key = max(ds_results.keys(), key=lambda k: ds_results[k]["auroc"], default="N/A")
    print(f"\n  Dataset {ds_key}: {n_pass}/{n_total} PASS, best AUROC={best_auroc:.4f} ({best_key})")
    dataset_pass[ds_key] = n_pass

# Decision logic
a_pass = dataset_pass.get("A", 0) > 0
b_pass = dataset_pass.get("B", 0) > 0
c_pass = dataset_pass.get("C", 0) > 0

print(f"\n  Decision tree:")
print(f"    A passes: {a_pass}")
print(f"    B passes: {b_pass}")
print(f"    C passes: {c_pass}")

if a_pass and b_pass and c_pass:
    final_verdict = "STRONG PASS"
    final_message = "All datasets show signal. Proceed to MAGNITU-S2."
elif a_pass or b_pass:
    final_verdict = "PASS"
    final_message = "Declustered datasets show signal. Not clustering artifact. Proceed to S2."
elif c_pass and not a_pass and not b_pass:
    final_verdict = "CLUSTERING ARTIFACT"
    final_message = "Signal only in raw catalog. Clustering artifact, NOT real forecast. NO-GO."
else:
    final_verdict = "FINAL NO-GO"
    final_message = "No signal in any dataset. STOP MAGNITU-S permanently."

print(f"\n{'='*70}")
print(f"S1R FINAL VERDICT: {final_verdict}")
print(f"  {final_message}")
print(f"{'='*70}")

# ── Save ──
deliverables = {
    "matrix": final_matrix,
    "perm_test": all_perm,
    "bootstrap": all_boot,
    "final_verdict": final_verdict,
    "final_message": final_message,
    "dataset_pass": dataset_pass,
}

with open(os.path.join(OUT, "MAGNITU_S1R_RESULTS.json"), "w") as f:
    json.dump(deliverables, f, indent=2, default=str)

# Write verdict MD
v_lines = [
    "# MAGNITU-S1R: REALITY CHECK FINAL VERDICT",
    f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
    "",
    "## Question",
    "Is the M>=6.0 signal (AUROC~0.70) real predictive or clustering artifact?",
    "",
    "## Datasets",
    "| Dataset | Mc | Catalog |",
    "|---------|-----|---------|",
    "| A | >=4.5 | Declustered |",
    "| B | >=4.0 | Declustered |",
    "| C | >=4.0 | Raw |",
    "",
    "## Results Matrix",
    "| Dataset | Target | AUROC | PR-AUC | Prev | Gates | Verdict |",
    "|---------|--------|-------|--------|------|-------|---------|",
]

for key in sorted(final_matrix.keys()):
    v = final_matrix[key]
    ds = key[0]
    target = key[2:]
    v_lines.append(
        f"| {ds} | {target} | {v['auroc']:.4f} | {v['prauc']:.4f} | "
        f"{v['prevalence']:.4f} | {v['gates_passed']}/4 | {v['verdict']} |"
    )

v_lines.extend([
    "",
    f"## Final Verdict: **{final_verdict}**",
    f"{final_message}",
])

with open(os.path.join(OUT, "MAGNITU_S1R_VERDICT.md"), "w") as f:
    f.write("\n".join(v_lines))

print(f"\n  Deliverables saved:")
print(f"    MAGNITU_S1R_RESULTS.json")
print(f"    MAGNITU_S1R_VERDICT.md")
print("="*70)
