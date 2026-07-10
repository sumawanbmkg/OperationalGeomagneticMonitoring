"""
run_blind_test_2026_v8.py
=========================
2026 Operational Blind Test — Model V8 (SupCon + True Negatives)
Folder output: blind_test_2026_v8_results/

Tasks:
  1. Load V8 from checkpoints/v3_v8_conv_fpr_best_weights.pth
  2. Inferensi semua HDF5 Jan-Apr 2026 dengan threshold yang sama
  3. Hitung metrik operasional (CM, Recall, FPR, F2, MAE)
  4. Export report + predictions untuk analisis perbandingan
"""

import os, sys, re, glob, warnings, logging, time, json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent
OUT_DIR   = ROOT / "blind_test_2026_v8_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCALOGRAM_DIR = ROOT / "2026" / "scalogram"
KP_DIR        = ROOT / "2026" / "kp_index"
EQ_CSVS       = sorted((ROOT / "2026").glob("EQ*.2026.csv"))
CKPT_PATH     = ROOT / "checkpoints" / "v3_v8_conv_fpr_best_weights.pth"
V8_REPO       = ROOT / "ScalogramV3_V8_Repository"

# Add model paths
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V8_REPO / "model"))

# ── Config ─────────────────────────────────────────────────────────────────
THRESHOLD         = 0.50  # Same as V9.5
DATE_START        = "20260101"
DATE_END          = "20260430"
ANOMALY_STATIONS  = {"PLU", "TNT", "LWK", "SRO"}
BATCH_SIZE        = 8

STATION_MAP = {
    'ALR':1,'AMB':2,'CLP':3,'GTO':4,'GSI':4,'JYP':4,
    'KPY':5,'LPS':6,'LUT':7,'LWA':8,'LWK':9,'MLB':10,
    'PLU':11,'ROT':12,'SBG':13,'SCN':14,'SKB':15,
    'SMI':16,'SRG':17,'SRO':18,'TNT':19,'TND':19,
    'TRD':20,'TRT':21,'YOG':22
}

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(OUT_DIR / "evaluation.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════
# 1. MODEL LOADING (V8)
# ══════════════════════════════════════════════════════════════════════════

def load_model_v8(ckpt_path: Path, device: torch.device):
    """Load V8 model (SupCon + True Negatives) in eval() mode."""
    log.info(f"Loading V8 from: {ckpt_path}")
    try:
        from V3_Model_v8 import MultiTaskScalogramV3_v8
        model = MultiTaskScalogramV3_v8(pretrained=False)
        state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        
        # Handle both raw state_dict and wrapped checkpoint
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        elif isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        
        # Strip 'module.' prefix if present
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            log.warning(f"Missing keys ({len(missing)}): {missing[:5]}...")
        if unexpected:
            log.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
        
        model.to(device).eval()
        log.info(f"[OK] V8 Model loaded on {device}")
        return model
    except Exception as e:
        log.error(f"Model load failed: {e}")
        raise


# ══════════════════════════════════════════════════════════════════════════
# 2. KP-INDEX LOADING
# ══════════════════════════════════════════════════════════════════════════

def load_kp_daily(kp_dir: Path) -> pd.DataFrame:
    """Load all Kp CSVs from 2026/kp_index/."""
    rows = []
    for f in sorted(kp_dir.glob("kp_index_*.csv")):
        try:
            df = pd.read_csv(f)
            if "timestamp" in df.columns and "kp_value" in df.columns:
                df["Date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.date
                rows.append(df[["Date", "kp_value"]].rename(columns={"kp_value": "Kp"}))
        except Exception:
            pass

    if not rows:
        log.warning("No Kp files parsed — using zeros")
        dates = pd.date_range("2026-01-01", "2026-04-30").date
        return pd.DataFrame({"Date": dates, "Kp_max": 0.0})

    all_kp = pd.concat(rows, ignore_index=True)
    all_kp["Date"] = pd.to_datetime(all_kp["Date"])
    daily = all_kp.groupby("Date")["Kp"].max().reset_index().rename(columns={"Kp": "Kp_max"})
    log.info(f"[OK] Kp loaded: {len(daily)} days, max Kp={daily['Kp_max'].max():.1f}")
    return daily


# ══════════════════════════════════════════════════════════════════════════
# 3. EARTHQUAKE CATALOGUE
# ══════════════════════════════════════════════════════════════════════════

def load_eq_catalogue(eq_csvs) -> pd.DataFrame:
    """Load all EQ*.2026.csv files into one catalogue."""
    frames = []
    for f in eq_csvs:
        try:
            df = pd.read_csv(f, comment="#", on_bad_lines="skip")
            df.columns = [c.strip().strip('"') for c in df.columns]
            frames.append(df)
        except Exception as e:
            log.warning(f"EQ CSV error {f.name}: {e}")
    if not frames:
        return pd.DataFrame()
    cat = pd.concat(frames, ignore_index=True)
    cat.columns = [c.strip().strip('"') for c in cat.columns]
    
    # Normalise column names
    rename = {}
    for c in cat.columns:
        cl = c.lower()
        if "date" in cl and "time" in cl: rename[c] = "datetime"
        elif "magnitude" == cl:           rename[c] = "magnitude"
        elif "latitude" == cl:            rename[c] = "latitude"
        elif "longitude" == cl:           rename[c] = "longitude"
    cat = cat.rename(columns=rename)
    if "datetime" in cat.columns:
        cat["Date"] = pd.to_datetime(cat["datetime"], errors="coerce").dt.normalize()
    if "magnitude" in cat.columns:
        cat["magnitude"] = pd.to_numeric(cat["magnitude"], errors="coerce")
    log.info(f"[OK] EQ catalogue: {len(cat)} events")
    return cat


# ══════════════════════════════════════════════════════════════════════════
# 4. INFERENCE LOOP — V8 MODEL
# ══════════════════════════════════════════════════════════════════════════

def circular_error(pred_deg: float, true_deg: float) -> float:
    diff = abs(pred_deg - true_deg) % 360
    return min(diff, 360 - diff)


def azimuth_from_sincos(out_azm):
    """Convert sin/cos to azimuth degrees (V8 output format)."""
    if out_azm.dim() == 1:  # [2]
        sin_v, cos_v = out_azm[0].item(), out_azm[1].item()
    else:  # [B, 2]
        sin_v, cos_v = out_azm[0, 0].item(), out_azm[0, 1].item()
    az = (np.degrees(np.arctan2(sin_v, cos_v)) + 360) % 360
    return az


def run_inference_v8(model, device: torch.device) -> pd.DataFrame:
    """
    Iterate over every scalogram_STATION_DATE.h5 in 2026/scalogram/
    for dates 20260101–20260430. Run V8 inference.
    """
    pattern = re.compile(r"scalogram_([A-Z]+)_(\d{8})\.h5$")
    h5_files = sorted(SCALOGRAM_DIR.glob("scalogram_*.h5"))

    # Filter to Jan-Apr 2026
    filtered = []
    for f in h5_files:
        m = pattern.match(f.name)
        if m and DATE_START <= m.group(2) <= DATE_END:
            filtered.append((f, m.group(1), m.group(2)))

    log.info(f"Found {len(filtered)} HDF5 files in {DATE_START}–{DATE_END}")

    records = []
    t0 = time.time()

    with torch.no_grad():
        for i, (h5_path, station, date_str) in enumerate(filtered):
            try:
                with h5py.File(str(h5_path), "r") as hf:
                    grp = hf["daily"][station]
                    tensor  = torch.from_numpy(
                        np.array(grp["tensors"][0], copy=True)).float()       # [3,128,1440]
                    cosmic  = torch.from_numpy(
                        np.array(grp["cosmic_features"][0], copy=True)).float()  # [2]
                    y_event = int(grp["label_event"][0])
                    y_azm   = float(grp["label_azm"][0])

                # Normalise cosmic features (same as training)
                kp_norm  = cosmic[0] / 9.0
                dst_norm = torch.tanh(cosmic[1] / 50.0)
                x_cosmic = torch.stack([kp_norm, dst_norm]).unsqueeze(0).to(device)

                x_img    = tensor.unsqueeze(0).to(device)          # [1,3,128,1440]

                # V8 inference returns 7 outputs: det, mag, azm, reg_score, att_weights, proj_vec, v_fusion
                out_det, out_mag, out_azm, _, _, _, _ = model(x_img, x_cosmic)

                # Detection probability
                det_t = out_det.squeeze()
                if det_t.dim() == 0:               # scalar logit
                    prob = torch.sigmoid(det_t).item()
                elif det_t.shape[-1] == 2:         # [2] class logits → softmax P(class=1)
                    prob = torch.softmax(det_t, dim=-1)[1].item()
                else:                              # [1] logit
                    prob = torch.sigmoid(det_t[0]).item()

                # Azimuth from sin/cos unit vector
                pred_az = azimuth_from_sincos(out_azm[0])

                az_err = circular_error(pred_az, y_azm) if y_azm > 0 else float("nan")

                records.append({
                    "Date":        pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"),
                    "Station":     station,
                    "True_Label":  y_event,
                    "Pred_Prob":   round(prob, 6),
                    "Pred_Binary": int(prob >= THRESHOLD),
                    "True_Az":     round(y_azm, 2),
                    "Pred_Az":     round(pred_az, 2),
                    "Az_Error":    round(az_err, 2) if not np.isnan(az_err) else None,
                    "Kp_Index":    round(float(cosmic[0].item()), 3),
                })

            except Exception as e:
                log.warning(f"  SKIP {h5_path.name}: {e}")
                continue

            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                log.info(f"  Processed {i+1}/{len(filtered)} files "
                         f"({elapsed:.0f}s, {(i+1)/elapsed:.1f} files/s)")

    df = pd.DataFrame(records)
    log.info(f"[OK] Inference complete: {len(df)} samples in {time.time()-t0:.1f}s")
    return df


# ══════════════════════════════════════════════════════════════════════════
# 5. METRICS CALCULATION
# ══════════════════════════════════════════════════════════════════════════

def compute_metrics(df: pd.DataFrame) -> dict:
    """Compute all operational metrics from predictions DataFrame."""
    y_true = df["True_Label"].values
    y_pred = df["Pred_Binary"].values
    probs  = df["Pred_Prob"].values

    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    TN = int(((y_pred == 0) & (y_true == 0)).sum())
    FP = int(((y_pred == 1) & (y_true == 0)).sum())
    FN = int(((y_pred == 0) & (y_true == 1)).sum())

    recall  = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    fpr     = FP / (FP + TN) if (FP + TN) > 0 else 0.0
    prec    = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    f1      = (2 * prec * recall) / (prec + recall) if (prec + recall) > 0 else 0.0
    f2      = (5 * prec * recall) / (4 * prec + recall) if (4*prec + recall) > 0 else 0.0
    acc     = (TP + TN) / len(df) if len(df) > 0 else 0.0

    # Azimuth MAE — only rows with valid Az_Error
    az_df = df.dropna(subset=["Az_Error"])
    global_mae  = az_df["Az_Error"].mean() if len(az_df) > 0 else float("nan")

    # Trimmed MAE — exclude anomaly stations
    trimmed_df  = az_df[~az_df["Station"].isin(ANOMALY_STATIONS)]
    trimmed_mae = trimmed_df["Az_Error"].mean() if len(trimmed_df) > 0 else float("nan")

    # Storm performance (Kp >= 4)
    storm_df = df[df["Kp_Index"] >= 4.0]
    storm_fp  = int(((storm_df["Pred_Binary"] == 1) & (storm_df["True_Label"] == 0)).sum())
    storm_tn  = int(((storm_df["Pred_Binary"] == 0) & (storm_df["True_Label"] == 0)).sum())
    storm_fpr = storm_fp / (storm_fp + storm_tn) if (storm_fp + storm_tn) > 0 else 0.0

    metrics = {
        "total_samples":  len(df),
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "Accuracy":       round(acc, 4),
        "Recall":         round(recall, 4),
        "Precision":      round(prec, 4),
        "F1_Score":       round(f1, 4),
        "F2_Score":       round(f2, 4),
        "FPR":            round(fpr, 4),
        "Global_MAE_deg": round(global_mae, 2),
        "Trimmed_MAE_deg":round(trimmed_mae, 2),
        "Storm_days":     len(storm_df["Date"].unique()) if len(storm_df) > 0 else 0,
        "Storm_FPR":      round(storm_fpr, 4),
        "Threshold":      THRESHOLD,
    }
    return metrics


def print_metrics(m: dict):
    sep = "=" * 60
    trimmed_ok = abs(m['Trimmed_MAE_deg'] - 45.0) < 10.0 if not (m['Trimmed_MAE_deg'] != m['Trimmed_MAE_deg']) else False
    log.info(sep)
    log.info("  2026 OPERATIONAL BLIND TEST -- V8 MODEL")
    log.info(sep)
    log.info(f"  Period        : Jan-Apr 2026 ({m['total_samples']} samples)")
    log.info(f"  Threshold     : {m['Threshold']}")
    log.info("")
    log.info("  CONFUSION MATRIX")
    log.info(f"    TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}")
    log.info("")
    log.info("  DETECTION METRICS")
    log.info(f"    Accuracy             : {m['Accuracy']:.4f}")
    log.info(f"    Recall (Sensitivity) : {m['Recall']:.4f}")
    log.info(f"    Precision            : {m['Precision']:.4f}")
    log.info(f"    F1 Score             : {m['F1_Score']:.4f}")
    log.info(f"    F2 Score             : {m['F2_Score']:.4f}")
    log.info(f"    False Positive Rate  : {m['FPR']:.4f}")
    log.info("")
    log.info("  SPATIAL METRICS")
    log.info(f"    Global MAE           : {m['Global_MAE_deg']:.2f} deg")
    log.info(f"    Trimmed MAE          : {m['Trimmed_MAE_deg']:.2f} deg"
             f"  (excl. PLU/TNT/LWK/SRO)")
    log.info(f"    Trimmed ~45 deg target : {'PASS' if trimmed_ok else 'CHECK'}")
    log.info("")
    log.info("  CRY WOLF MITIGATION")
    log.info(f"    Storm days (Kp>=4)   : {m['Storm_days']}")
    log.info(f"    Storm FPR            : {m['Storm_FPR']:.4f}  "
             f"{'ZERO FALSE ALARMS' if m['Storm_FPR'] == 0 else 'NON-ZERO'}")
    log.info(sep)


# ══════════════════════════════════════════════════════════════════════════
# 6. EXPORT
# ══════════════════════════════════════════════════════════════════════════

def export_report(metrics: dict, df: pd.DataFrame):
    """Write metrics to blind_test_2026_v8_report.txt"""
    report_path = OUT_DIR / "blind_test_2026_v8_report.txt"
    lines = [
        "=" * 65,
        "  2026 OPERATIONAL BLIND TEST REPORT — MODEL V8",
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
        "",
        f"  Evaluation Period  : Jan 01 – Apr 30, 2026",
        f"  Model Checkpoint   : checkpoints/v3_v8_conv_fpr_best_weights.pth",
        f"  Decision Threshold : {metrics['Threshold']}",
        f"  Total Samples      : {metrics['total_samples']}",
        f"  Stations           : {df['Station'].nunique()}",
        "",
        "  CONFUSION MATRIX",
        f"    True Positives  (TP) : {metrics['TP']}",
        f"    True Negatives  (TN) : {metrics['TN']}",
        f"    False Positives (FP) : {metrics['FP']}",
        f"    False Negatives (FN) : {metrics['FN']}",
        "",
        "  DETECTION METRICS",
        f"    Accuracy             : {metrics['Accuracy']:.4f}",
        f"    Recall (Sensitivity) : {metrics['Recall']:.4f}",
        f"    Precision            : {metrics['Precision']:.4f}",
        f"    F1 Score             : {metrics['F1_Score']:.4f}",
        f"    F2 Score             : {metrics['F2_Score']:.4f}",
        f"    False Positive Rate  : {metrics['FPR']:.4f}",
        "",
        "  SPATIAL METRICS",
        f"    Global MAE           : {metrics['Global_MAE_deg']:.2f}°",
        f"    Trimmed MAE          : {metrics['Trimmed_MAE_deg']:.2f}°",
        f"    (Anomaly stations excluded: PLU, TNT, LWK, SRO)",
        f"    Trimmed ~45° target  : {'PASS' if abs(metrics['Trimmed_MAE_deg']-45)<10 else 'CHECK'}",
        "",
        "  CRY WOLF MITIGATION",
        f"    Storm days (Kp≥4)    : {metrics['Storm_days']}",
        f"    Storm FPR            : {metrics['Storm_FPR']:.4f}",
        f"    Verdict              : {'ZERO FALSE ALARMS during storms' if metrics['Storm_FPR']==0 else 'Non-zero storm FPR'}",
        "",
        "=" * 65,
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"[OK] Report saved: {report_path}")


def export_predictions(df: pd.DataFrame):
    """Write per-sample predictions to blind_test_2026_v8_predictions.csv"""
    csv_path = OUT_DIR / "blind_test_2026_v8_predictions.csv"
    out = df[[
        "Date", "Station", "True_Label", "Pred_Prob",
        "Pred_Binary", "True_Az", "Pred_Az", "Az_Error", "Kp_Index"
    ]].copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.to_csv(csv_path, index=False, float_format="%.4f")
    log.info(f"[OK] Predictions saved: {csv_path}  ({len(out)} rows)")


# ══════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 65)
    log.info("  START: 2026 Operational Blind Test — V8 Model")
    log.info("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────
    model = load_model_v8(CKPT_PATH, device)

    # ── Load auxiliary data ───────────────────────────────────────────────
    kp_daily = load_kp_daily(KP_DIR)
    eq_cat   = load_eq_catalogue(EQ_CSVS)

    # ── Inference ────────────────────────────────────────────────────────
    df = run_inference_v8(model, device)

    if len(df) == 0:
        log.error("No predictions generated — check HDF5 paths and model.")
        sys.exit(1)

    # ── Metrics ───────────────────────────────────────────────────────────
    metrics = compute_metrics(df)
    print_metrics(metrics)

    # ── Export ────────────────────────────────────────────────────────────
    export_report(metrics, df)
    export_predictions(df)

    # ── Save metrics as JSON ──────────────────────────────────────────────
    json_path = OUT_DIR / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info(f"[OK] Metrics JSON saved: {json_path}")

    log.info("=" * 65)
    log.info("  DONE. All outputs in: blind_test_2026_v8_results/")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
