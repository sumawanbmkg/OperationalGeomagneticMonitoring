#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# V6.2 Representation Dominance Cascade Screening
import sys, json, time, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import h5py
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, average_precision_score)
warnings.filterwarnings("ignore")
np.random.seed(42); torch.manual_seed(42)
BASE = Path(r"d:\multi\scalogramv3")
H5 = BASE / "scalogram_v3_cosmic_final.h5"
LGBM_CSV = BASE / "debug" / "mag_v2b_swa" / "ulf1" / "ulf1_labeled_historical.csv"
OUT = BASE / "cascade_results"; OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cpu"); SEED = 42
PA = dict(train_samples=400, val_ratio=0.2, enc_ep=3, cls_ep=5,
          enc_lr=1e-3, cls_lr=5e-4, bs=8)
PB = dict(train_samples=800, val_ratio=0.125, enc_ep=5, cls_ep=10,
          enc_lr=5e-4, cls_lr=1e-4, bs=8)
TH = {"M>=5.0": 5.0, "M>=5.5": 5.5, "M>=6.0": 6.0}

# ---- Data ----
def sub_idx(path, split="train", th=5.0, n=10000, vr=0.2, seed=42):
    with h5py.File(str(path), "r") as f:
        mag = np.array(f[split]["label_mag"][:], dtype=np.float32)
    rng = np.random.RandomState(seed)
    b = (mag >= th).astype(np.int64)
    c0, c1 = np.where(b == 0)[0], np.where(b == 1)[0]
    rng.shuffle(c0); rng.shuffle(c1)
    nv = int(n * vr / (1 - vr))
    pr = max(min(b.mean(), len(c1) / max(len(b), 1)), 0.01)
    n1 = min(len(c1), max(1, int(n * pr)))
    n0 = min(len(c0), max(1, n - n1))
    ti = np.concatenate([c0[:n0], c1[:n1]])
    r0, r1 = c0[n0:], c1[n1:]
    v1 = min(len(r1), max(1, nv // 2))
    v0 = min(len(r0), max(1, nv - v1))
    vi = np.concatenate([r0[:v0], r1[:v1]])
    rng.shuffle(ti); rng.shuffle(vi)
    ai = np.sort(np.concatenate([ti, vi]))
    return ti, vi, mag, ai

def load_batch(path, idx, split="train"):
    with h5py.File(str(path), "r") as f:
        g = f[split]
        t = np.array(g["tensors"][idx], dtype=np.float16)
        m = np.array(g["label_mag"][idx], dtype=np.float32)
    print(f"  Loaded {len(idx)} rows: {t.shape}")
    return t, m

def reth(mag, ti, vi, th):
    ty = (mag[ti] >= th).astype(np.float32)
    vy = (mag[vi] >= th).astype(np.float32)
    print(f"  @{th}: train={len(ty)} pos={ty.mean():.3f} val={len(vy)} pos={vy.mean():.3f}")
    return ty, vy

# ---- Reps ----
def gen_reps(tensors, ti, vi):
    """Generator yielding (rep_name, X_train, X_val) one-at-a-time."""
    H = tensors[ti, 0:1]  # (T, 1, 128, 1440) float16
    Z = tensors[ti, 2:3]
    Hv = tensors[vi, 0:1]
    Zv = tensors[vi, 2:3]
    yield "R1_H", (H.copy(), Hv.copy())
    yield "R2_Z", (Z.copy(), Zv.copy())
    yield "R3_HZ", (np.concatenate([H, Z], 1), np.concatenate([Hv, Zv], 1))
    eps = 1e-6
    for prefix, HH, ZZ, in [("tr", H, Z), ("va", Hv, Zv)]:
        ratio = np.abs(ZZ) / (np.abs(HH) + eps)
        ratio = np.nan_to_num(ratio, nan=0.0, posinf=1e3, neginf=0.0)
        for i in range(ratio.shape[0]):
            cv = np.percentile(ratio[i].flatten(), 99.5)
            ratio[i] = np.clip(ratio[i], 0.0, cv)
        pol = np.log1p(ratio)
        if prefix == "tr":
            pol_tr = pol
        else:
            yield "R4_HZPOL", (np.concatenate([H, Z, pol_tr], 1), np.concatenate([Hv, Zv, pol], 1))
    print(f"  Built all reps")

# ---- Models ----
class TinyEnc(nn.Module):
    def __init__(self, ic, ed=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(ic, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(True),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32, ed)
    def forward(self, x):
        x = self.enc(x.mean(dim=2))
        x = self.gap(x).squeeze(-1)
        return self.fc(x)

class MedEnc(nn.Module):
    def __init__(self, ic, ed=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(ic, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(True),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(True),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, ed)
    def forward(self, x):
        x = self.enc(x.mean(dim=2))
        x = self.gap(x).squeeze(-1)
        return self.fc(x)

class LinClf(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 1)
    def forward(self, x):
        return self.fc(x)

# ---- Train ----
def mk_loader(X, y, bs, sh=True):
    return DataLoader(
        TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float()),
        batch_size=bs, shuffle=sh, num_workers=0,
    )

def train_enc(enc, tl, vl, ep, lr):
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    best = float("inf"); best_s = None
    for _ in range(ep):
        enc.train()
        for xb, _ in tl:
            xb = xb.to(DEV)
            z = enc(xb)
            target = xb.mean(dim=(-1, -2))  # (B, C)
            # Pad target to match encoder output dim
            ed = z.shape[1]
            if target.shape[1] < ed:
                import torch.nn.functional as F
                target = F.pad(target, (0, ed - target.shape[1]))
            elif target.shape[1] > ed:
                target = target[:, :ed]
            loss = (z - target).pow(2).mean()
            loss.backward(); opt.step(); opt.zero_grad()
        enc.eval(); vl_ = 0; nv = 0
        with torch.no_grad():
            for xb, _ in vl:
                xb_ = xb.to(DEV)
                z = enc(xb_)
                target = xb_.mean(dim=(-1, -2))
                ed = z.shape[1]
                if target.shape[1] < ed:
                    import torch.nn.functional as F
                    target = F.pad(target, (0, ed - target.shape[1]))
                elif target.shape[1] > ed:
                    target = target[:, :ed]
                vl_ += (z - target).pow(2).mean().item()
                nv += 1
        v = vl_ / max(nv, 1)
        if v < best:
            best = v
            best_s = {k: v.clone() for k, v in enc.state_dict().items()}
    if best_s:
        enc.load_state_dict(best_s)
    return enc

def train_clf(enc, clf, tl, vl, ep, lr):
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss()
    best_a = 0; best_s = None
    for _ in range(ep):
        clf.train()
        for xb, yb in tl:
            xb, yb = xb.to(DEV), yb.to(DEV)
            with torch.no_grad():
                z = enc(xb)
            loss = crit(clf(z).squeeze(-1), yb)
            loss.backward(); opt.step(); opt.zero_grad()
        clf.eval(); vp = []; vl_ = []
        with torch.no_grad():
            for xb, yb in vl:
                lp = clf(enc(xb.to(DEV))).squeeze(-1)
                vp.append(torch.sigmoid(lp).cpu().numpy())
                vl_.append(yb.numpy())
        vp = np.concatenate(vp); vl_ = np.concatenate(vl_)
        try:
            a = roc_auc_score(vl_, vp)
        except Exception:
            a = 0.5
        if a > best_a:
            best_a = a
            best_s = {k: v.clone() for k, v in clf.state_dict().items()}
    if best_s:
        clf.load_state_dict(best_s)
    return clf

def evaluate(enc, clf, X, y, th):
    enc.eval(); clf.eval()
    l = mk_loader(X, y, 128, False)
    pp = []; ll = []
    with torch.no_grad():
        for xb, yb in l:
            lp = clf(enc(xb.to(DEV))).squeeze(-1)
            pp.append(torch.sigmoid(lp).cpu().numpy())
            ll.append(yb.numpy())
    p = np.concatenate(pp)
    lb = np.concatenate(ll)
    bi = (p >= 0.5).astype(int)
    m = dict(threshold=th, n=len(lb), pos=float(lb.mean()))
    try:
        m["roc_auc"] = roc_auc_score(lb, p)
    except Exception:
        m["roc_auc"] = 0.5
    m["balanced_acc"] = balanced_accuracy_score(lb, bi)
    m["precision"] = precision_score(lb, bi, zero_division=0)
    m["recall"] = recall_score(lb, bi, zero_division=0)
    m["f1"] = f1_score(lb, bi, zero_division=0)
    m["pr_auc"] = average_precision_score(lb, p)
    return m

# ---- Baselines ----
def stat_baseline(y):
    pr = y.mean()
    ba = balanced_accuracy_score(y, np.zeros_like(y))
    try:
        ra = roc_auc_score(y, np.full_like(y, float(pr)))
    except Exception:
        ra = 0.5
    print(f"  Stat: bal_acc={ba:.4f} roc_auc={ra:.4f}")
    return dict(majority_bal_acc=float(ba), base_rate_roc_auc=float(ra), pos_rate=float(pr))

def lgbm_baseline(tk):
    if not LGBM_CSV.exists():
        return None
    try:
        import lightgbm as lgb
        from sklearn.model_selection import GroupKFold
        df = pd.read_csv(LGBM_CSV)
        tm = {"M>=5.0": "y_M50_y7d", "M>=5.5": "y_M55_y7d", "M>=6.0": "y_M55_y7d"}
        tc = tm.get(tk, "y_M55_y7d")
        if tc not in df.columns:
            return None
        meta = ["station", "date", "window_idx", "t_start", "t_end",
                "window_start", "window_end", "date_str"]
        lc = [c for c in df.columns if c.startswith("y_")]
        fc = [c for c in df.columns if c not in meta + lc]
        dc = df.dropna(subset=fc + [tc])
        X = dc[fc].values; y = dc[tc].values; g = dc["station"].values
        ns = min(5, len(np.unique(g)))
        gkf = GroupKFold(n_splits=ns)
        oof = np.zeros_like(y, dtype=float)
        aucs = []
        params = dict(objective="binary", metric="auc", boosting_type="gbdt",
                      learning_rate=0.05, num_leaves=31, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=5, verbose=-1, seed=42)
        for ti_, vi_ in gkf.split(X, y, g):
            md = lgb.train(
                params, lgb.Dataset(X[ti_], label=y[ti_]), 1000,
                valid_sets=[lgb.Dataset(X[vi_], label=y[vi_])],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
            )
            pp = md.predict(X[vi_], num_iteration=md.best_iteration)
            oof[vi_] = pp
            aucs.append(roc_auc_score(y[vi_], pp))
        ov = roc_auc_score(y, oof)
        print(f"  LGBM OOF ROC-AUC: {ov:.4f} (+-{np.std(aucs):.4f}) [{len(fc)} feats]")
        return dict(roc_auc=float(ov), mean_fold_auc=float(np.mean(aucs)), n_features=len(fc))
    except Exception as e:
        print(f"  [SKIP] LGBM: {e}")
        return None

# ---- Phases ----
def phase_a(path, cfg, th=5.0):
    print("=" * 60 + "\nPHASE A: ULTRA-FAST SCREEN\n" + "=" * 60)
    ti, vi, mag, ai = sub_idx(path, th=th, n=cfg["train_samples"],
                               vr=cfg["val_ratio"], seed=SEED)
    tensors, mag = load_batch(path, ai)
    tl = np.where(np.isin(ai, ti))[0]
    vl = np.where(np.isin(ai, vi))[0]
    reps = dict(gen_reps(tensors, tl, vl))
    ty, vy = reth(mag, tl, vl, th)
    results = {}
    for rn, (Xtr, Xva) in reps.items():
        print(f"\n  --- {rn} ---")
        t0 = time.time()
        e = TinyEnc(Xtr.shape[1], 32).to(DEV)
        c = LinClf(32).to(DEV)
        tl_ = mk_loader(Xtr, ty, cfg["bs"])
        vl_ = mk_loader(Xva, vy, cfg["bs"])
        e = train_enc(e, tl_, vl_, cfg["enc_ep"], cfg["enc_lr"])
        c = train_clf(e, c, tl_, vl_, cfg["cls_ep"], cfg["cls_lr"])
        met = evaluate(e, c, Xva, vy, th)
        met["time"] = round(time.time() - t0, 1)
        met["ch"] = Xtr.shape[1]
        results[rn] = met
        print(f"    AUC={met['roc_auc']:.4f} BA={met['balanced_acc']:.4f} "
              f"P={met['precision']:.4f} R={met['recall']:.4f} T={met['time']}s")
    rk = sorted(results.items(), key=lambda x: x[1]["roc_auc"], reverse=True)
    top2 = [n for n, _ in rk[:2]]
    print("\n  RANKING:")
    for i, (n, m) in enumerate(rk):
        tag = "** TOP-2 **" if i < 2 else "DISCARDED"
        print(f"    #{i+1} {n}: AUC={m['roc_auc']:.4f} {tag}")
    return results, rk, top2, tensors, mag, tl, vl

def phase_b(path, cfg, top2):
    print("\n" + "=" * 60 + "\nPHASE B: MEDIUM AUDIT\n" + "=" * 60)
    mth = max(TH.values())
    ti, vi, mag, ai = sub_idx(path, th=mth, n=cfg["train_samples"],
                               vr=cfg["val_ratio"], seed=SEED)
    tensors, mag = load_batch(path, ai)
    tl = np.where(np.isin(ai, ti))[0]
    vl = np.where(np.isin(ai, vi))[0]
    reps = dict(gen_reps(tensors, tl, vl))
    results = {}
    for rn in top2:
        print(f"\n  === {rn} ===")
        Xtr, Xva = reps[rn]
        e = MedEnc(Xtr.shape[1], 128).to(DEV)
        ty, _ = reth(mag, tl, vl, TH["M>=5.0"])
        e = train_enc(e, mk_loader(Xtr, ty, cfg["bs"]),
                       mk_loader(Xva, ty, cfg["bs"]),
                       cfg["enc_ep"], cfg["enc_lr"])
        results[rn] = {}
        for tk, tv in TH.items():
            ty, vy = reth(mag, tl, vl, tv)
            c = LinClf(128).to(DEV)
            c = train_clf(e, c, mk_loader(Xtr, ty, cfg["bs"]),
                          mk_loader(Xva, vy, cfg["bs"]),
                          cfg["cls_ep"], cfg["cls_lr"])
            mt = evaluate(e, c, Xva, vy, tv)
            results[rn][tk] = mt
            print(f"    {tk}: AUC={mt['roc_auc']:.4f} BA={mt['balanced_acc']:.4f} "
                  f"P={mt['precision']:.4f} R={mt['recall']:.4f}")
    w = max(results, key=lambda r: max(
        results[r][t].get("roc_auc", 0) for t in results[r]))
    ba = max(results[w][t]["roc_auc"] for t in results[w])
    print(f"\n  WINNER: {w} (ROC-AUC={ba:.4f})")
    return results, w

def phase_c(w, br, bl):
    print("\n" + "=" * 60 + "\nPHASE C: RECOMMENDATION\n" + "=" * 60)
    rec = dict(winner=w, baselines=bl, pass_gates={})
    if w in br:
        for tk in ["M>=5.0", "M>=5.5"]:
            if tk in br[w]:
                a = br[w][tk]["roc_auc"]
                sb = bl.get("statistical", {}).get(tk, {})
                lg = bl.get("lightgbm", {}).get(tk, {})
                rec["pass_gates"][tk] = dict(
                    auc=round(a, 4),
                    stat_auc=round(sb.get("base_rate_roc_auc", 0.5), 4),
                    lgbm_auc=round(lg.get("roc_auc", 0), 4),
                    gate1_statistical="PASS" if a > sb.get("base_rate_roc_auc", 0.5) else "FAIL",
                    gate2_lightgbm="PASS" if a > lg.get("roc_auc", 0) else "FAIL",
                )
    return rec

def main():
    print("=" * 70)
    print("  REPRESENTATION DOMINANCE AUDIT V6.2")
    print(f"  {datetime.now().isoformat()}")
    print("=" * 70)
    t_start = time.time()
    print("\n--- Baselines ---")
    with h5py.File(str(H5), "r") as f:
        mag_all = np.array(f["train"]["label_mag"][:], dtype=np.float32)
    bl = {"statistical": {}}
    for tk, tv in TH.items():
        bl["statistical"][tk] = stat_baseline((mag_all >= tv).astype(np.int64))
    bl["lightgbm"] = {}
    for tk in TH:
        r = lgbm_baseline(tk)
        if r:
            bl["lightgbm"][tk] = r
    del mag_all
    ar, ark, top2, tensors_a, mag_a, tl_a, vl_a = phase_a(H5, PA, TH["M>=5.0"])
    pd.DataFrame([dict(rep=n, **mt) for n, mt in ar.items()]).to_csv(
        OUT / "phase_a_results.csv", index=False
    )
    json.dump(
        dict(
            ranking=[
                dict(rank=i + 1, rep=n, auc=round(m["roc_auc"], 4),
                     ba=round(m["balanced_acc"], 4),
                     prec=round(m["precision"], 4), rec=round(m["recall"], 4))
                for i, (n, m) in enumerate(ark)
            ],
            top2=top2,
            discarded=[n for n, _ in ark[2:]],
        ),
        open(OUT / "phase_a_summary.json", "w"),
        indent=2,
    )
    br, winner = phase_b(H5, PB, top2)
    rb = []
    for rn, tr in br.items():
        for tk, mt in tr.items():
            row = dict(rep=rn, threshold=tk)
            for k, v in mt.items():
                if isinstance(v, (int, str)):
                    row[k] = v
                elif isinstance(v, float):
                    row[k] = round(v, 4)
            rb.append(row)
    pd.DataFrame(rb).to_csv(OUT / "phase_b_results.csv", index=False)
    json.dump(
        dict(
            winner=winner,
            results={
                rn: {
                    tk: {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in mt.items()}
                    for tk, mt in tr.items()
                }
                for rn, tr in br.items()
            },
        ),
        open(OUT / "phase_b_summary.json", "w"),
        indent=2,
    )
    rec = phase_c(winner, br, bl)
    json.dump(rec, open(OUT / "phase_c_recommendation.json", "w"), indent=2)
    t_tot = time.time() - t_start
    print(f"\n  Total time: {t_tot:.1f}s")
    print(f"  Phase A top-2: {top2}")
    print(f"  Phase B winner: {winner}")
    print("\n  Output files:")
    for f in sorted(OUT.glob("*")):
        print(f"    {f.name}")
    print("=" * 70)

if __name__ == "__main__":
    main()
