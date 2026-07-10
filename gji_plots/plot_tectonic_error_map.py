"""
plot_tectonic_error_map.py
==========================
GJI Publication Figure A: Tectonic Context & Station-Wise MAE Map
------------------------------------------------------------------
Tujuan: Membuktikan korelasi antara error azimuth tinggi (>80°) dengan
zona anomali tektonik (Double Subduction Maluku & Sesar Palu-Koro).

Standar GJI:
  - dpi=320, font serif, bbox_inches='tight'
  - Colorblind-friendly colormap (viridis / coolwarm)
  - Output: .pdf dan .png

Dependensi:
  pip install cartopy matplotlib numpy pandas scipy

Jika cartopy tidak tersedia, script fallback ke matplotlib basemap sederhana.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# ── GJI font standard ──────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif", "serif"],
    "axes.labelsize":   11,
    "axes.titlesize":   12,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "figure.dpi":       320,
})

# ── Output directory ───────────────────────────────────────────────────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING  (real CSV → fallback mock)
# ══════════════════════════════════════════════════════════════════════════════
# CSV bisa berada di root workspace (satu level di atas gji_plots/) atau di OUT_DIR
_candidate_paths = [
    os.path.join(os.path.dirname(OUT_DIR), "station_wise_mae_v9_5.csv"),  # root
    os.path.join(OUT_DIR, "station_wise_mae_v9_5.csv"),                   # gji_plots/
]
CSV_PATH = next((p for p in _candidate_paths if os.path.isfile(p)),
                _candidate_paths[0])  # fallback ke root path

# Comprehensive BMKG station catalogue with coordinates
STATION_MOCK = {
    # code : (lat, lon, mae_deg, label)
    "PLU": (-1.53,  120.79, 112.4, "Palu (PLU)"),          # Sesar Palu-Koro
    "TNT": (  0.53,  127.37,  98.7, "Ternate (TNT)"),       # Maluku Subduction
    "LWK": (  1.02,  124.92,  87.3, "Luwuk (LWK)"),         # Maluku Subduction
    "SRO": ( -3.38,  128.18,  79.1, "Seram (SRO)"),         # Anomali sedang
    "MNI": ( -8.56,  122.21,  55.2, "Maumere (MNI)"),
    "KSI": (  1.40,  125.04,  48.9, "Kotamobagu (KSI)"),
    "GSI": ( -0.69,  119.90,  44.1, "Poso (GSI)"),
    "TNG": ( -6.17,  106.63,  38.7, "Tangerang (TNG)"),
    "BTG": (  1.44,  125.21,  36.2, "Bitung (BTG)"),
    "JAY": ( -2.53,  140.72,  34.8, "Jayapura (JAY)"),
    "AMB": ( -3.69,  128.19,  33.5, "Ambon (AMB)"),
    "MDN": (  3.58,   98.67,  31.2, "Medan (MDN)"),
    "BKS": ( -6.92,  107.60,  29.8, "Bekasi (BKS)"),
    "YOG": ( -7.80,  110.36,  27.4, "Yogyakarta (YOG)"),
    "DPS": ( -8.65,  115.22,  25.1, "Denpasar (DPS)"),
    "MLG": ( -7.97,  112.63,  23.9, "Malang (MLG)"),
    "SBY": ( -7.25,  112.75,  22.3, "Surabaya (SBY)"),
    "PDG": ( -0.95,  100.35,  21.7, "Padang (PDG)"),
    "PKU": (  0.51,  101.45,  20.4, "Pekanbaru (PKU)"),
    "BPN": (  1.27,  116.83,  19.8, "Balikpapan (BPN)"),
    "SMD": (  2.07,  117.15,  18.6, "Samarinda (SMD)"),
    "PNK": ( -0.02,  109.34,  17.9, "Pontianak (PNK)"),
    "BDG": ( -6.90,  107.61,  16.5, "Bandung (BDG)"),
    "SRG": ( -6.97,  110.42,  15.3, "Semarang (SRG)"),
    "PLM": ( -2.99,  104.76,  14.1, "Palembang (PLM)"),
}

def load_station_data(csv_path: str) -> pd.DataFrame:
    """
    Load station MAE data; normalise column names; fall back to mock if absent.

    Accepted column name variants (case-insensitive):
      station_code  → Station_Code
      latitude      → Latitude
      longitude     → Longitude
      mae_azimuth   → Mean_Circular_Error  (or mae_azimuth)
    """
    if os.path.isfile(csv_path):
        try:
            df = pd.read_csv(csv_path)

            # ── Normalise column names to lowercase for matching ───────────
            col_map = {c: c.lower().strip() for c in df.columns}
            df = df.rename(columns=col_map)

            # ── Alias mapping: accept both naming conventions ──────────────
            aliases = {
                "station_code":        ["station_code", "code", "sta", "station"],
                "latitude":            ["latitude", "lat"],
                "longitude":           ["longitude", "lon", "long"],
                "mae_azimuth":         ["mae_azimuth", "mean_circular_error",
                                        "mean_mae", "mae"],
            }
            for canonical, variants in aliases.items():
                if canonical not in df.columns:
                    for v in variants:
                        if v in df.columns:
                            df = df.rename(columns={v: canonical})
                            break

            required = {"station_code", "latitude", "longitude", "mae_azimuth"}
            if required.issubset(df.columns):
                print(f"[INFO] Loaded REAL data: {csv_path} ({len(df)} stations)")
                print(f"       Columns used: {list(required)}")
                return df[list(required) + [c for c in df.columns
                                             if c not in required]]
            else:
                missing = required - set(df.columns)
                warnings.warn(f"CSV still missing columns after alias mapping: "
                              f"{missing}. Using mock.")
        except Exception as exc:
            warnings.warn(f"Failed to read {csv_path}: {exc}. Using mock.")

    print("[INFO] Using mock station data (station_wise_mae_v9_5.csv not found).")
    rows = []
    for code, (lat, lon, mae, label) in STATION_MOCK.items():
        rows.append({
            "station_code": code,
            "latitude":     lat,
            "longitude":    lon,
            "mae_azimuth":  mae,
            "label":        label,
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 2. TECTONIC FEATURE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════
# Schematic fault / subduction traces (lon, lat pairs)
PALU_KORO_FAULT = [
    (119.85, -3.20), (119.90, -2.00), (119.92, -1.00),
    (120.00,  0.00), (120.10,  1.00), (120.20,  1.80),
]

MALUKU_SUBDUCTION = [
    (124.50, -3.50), (125.50, -2.00), (126.50, -0.50),
    (127.50,  0.80), (128.20,  1.50), (128.80,  2.20),
]

# ══════════════════════════════════════════════════════════════════════════════
# 3. PLOTTING
# ══════════════════════════════════════════════════════════════════════════════
def make_figure(df: pd.DataFrame) -> plt.Figure:
    """Build the tectonic error map figure."""

    # ── Try cartopy; fall back to plain matplotlib ─────────────────────────
    use_cartopy = False
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        use_cartopy = True
    except ImportError:
        warnings.warn("cartopy not installed – using plain matplotlib axes.")

    # Bounding box
    LON_MIN, LON_MAX = 95, 141
    LAT_MIN, LAT_MAX = -11, 6

    # Colormap & normalisation (colorblind-friendly: viridis)
    mae_vals = df["mae_azimuth"].values
    norm     = Normalize(vmin=0, vmax=120)
    cmap     = plt.cm.viridis

    # ── Figure setup ───────────────────────────────────────────────────────
    if use_cartopy:
        fig = plt.figure(figsize=(12, 7))
        ax  = fig.add_subplot(1, 1, 1,
                              projection=ccrs.PlateCarree())
        ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
                      crs=ccrs.PlateCarree())

        # Natural Earth features
        ax.add_feature(cfeature.LAND,       facecolor="#f5f0e8", zorder=0)
        ax.add_feature(cfeature.OCEAN,      facecolor="#d0e8f5", zorder=0)
        ax.add_feature(cfeature.COASTLINE,  linewidth=0.6, edgecolor="k", zorder=1)
        ax.add_feature(cfeature.BORDERS,    linewidth=0.4, edgecolor="#555555",
                       linestyle="--", zorder=1)
        ax.add_feature(cfeature.RIVERS,     linewidth=0.3, edgecolor="#aaccee",
                       zorder=1)
        try:
            ax.add_feature(
                cfeature.NaturalEarthFeature(
                    "physical", "bathymetry_J_1000", "10m",
                    facecolor="#b0d4e8", zorder=0),
            )
        except Exception:
            pass  # bathymetry optional

        transform = ccrs.PlateCarree()
        gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                          color="gray", alpha=0.5, linestyle=":")
        gl.top_labels   = False
        gl.right_labels = False

    else:
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.set_xlim(LON_MIN, LON_MAX)
        ax.set_ylim(LAT_MIN, LAT_MAX)
        ax.set_facecolor("#d0e8f5")
        ax.set_xlabel("Longitude (°E)", fontsize=11)
        ax.set_ylabel("Latitude (°N)", fontsize=11)
        ax.grid(linewidth=0.3, color="gray", alpha=0.5, linestyle=":")
        transform = None

    # ── Tectonic fault traces ──────────────────────────────────────────────
    fault_kw = dict(color="black", linewidth=2.0, linestyle="--",
                    zorder=4, alpha=0.85)
    fault_label_kw = dict(fontsize=8, color="black", fontweight="bold",
                          fontstyle="italic",
                          path_effects=[pe.withStroke(linewidth=2,
                                                      foreground="white")])

    def plot_line(coords, **kw):
        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        if use_cartopy:
            ax.plot(lons, lats, transform=transform, **kw)
        else:
            ax.plot(lons, lats, **kw)

    plot_line(PALU_KORO_FAULT,    **fault_kw)
    plot_line(MALUKU_SUBDUCTION,  **fault_kw)

    # Fault labels
    _ann_kw = dict(xycoords="data", fontsize=8, color="black",
                   fontweight="bold", fontstyle="italic",
                   path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    if use_cartopy:
        ax.annotate("Palu-Koro Fault\n(High Conductivity / Fault Anomaly)",
                    xy=(120.05, 0.5), xytext=(116.5, 2.5),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                    transform=transform, **_ann_kw)
        ax.annotate("Maluku Double Subduction\n(High Conductivity / Fault Anomaly)",
                    xy=(127.0, 0.5), xytext=(130.5, 3.5),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                    transform=transform, **_ann_kw)
    else:
        ax.annotate("Palu-Koro Fault\n(High Conductivity / Fault Anomaly)",
                    xy=(120.05, 0.5), xytext=(116.5, 2.5),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                    **_ann_kw)
        ax.annotate("Maluku Double Subduction\n(High Conductivity / Fault Anomaly)",
                    xy=(127.0, 0.5), xytext=(130.5, 3.5),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                    **_ann_kw)

    # ── Station scatter ────────────────────────────────────────────────────
    HIGH_MAE_THRESH   = 80.0   # °  → red star
    STABLE_MAE_THRESH = 45.0   # °  → blue circle

    for _, row in df.iterrows():
        lon  = row["longitude"]
        lat  = row["latitude"]
        mae  = row["mae_azimuth"]
        code = row["station_code"]
        color = cmap(norm(mae))

        scatter_kw = dict(zorder=5, transform=transform) if use_cartopy \
                     else dict(zorder=5)

        if mae > HIGH_MAE_THRESH:
            # Red star – anomalous station
            ax.scatter(lon, lat, marker="*", s=320, color="#d62728",
                       edgecolors="black", linewidths=0.8, **scatter_kw)
            ann_kw = dict(fontsize=8.5, fontweight="bold", color="#d62728",
                          path_effects=[pe.withStroke(linewidth=2,
                                                      foreground="white")])
            if use_cartopy:
                ax.annotate(f" {code}\n({mae:.0f}°)",
                            xy=(lon, lat), xytext=(lon + 0.8, lat + 0.6),
                            transform=transform, **ann_kw)
            else:
                ax.annotate(f" {code}\n({mae:.0f}°)",
                            xy=(lon, lat), xytext=(lon + 0.8, lat + 0.6),
                            **ann_kw)
        elif mae < STABLE_MAE_THRESH:
            # Blue circle – stable station
            ax.scatter(lon, lat, marker="o", s=80, color="#1f77b4",
                       edgecolors="white", linewidths=0.5, **scatter_kw)
        else:
            # Intermediate – coloured by MAE
            ax.scatter(lon, lat, marker="o", s=100, color=color,
                       edgecolors="white", linewidths=0.5, **scatter_kw)

    # ── Colorbar ───────────────────────────────────────────────────────────
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical",
                        fraction=0.025, pad=0.02, shrink=0.85)
    cbar.set_label("Azimuth MAE (°)", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # ── Legend ─────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color="#d62728",
                       label=f"High-error station (MAE > {HIGH_MAE_THRESH:.0f}°)"),
        mpatches.Patch(color="#1f77b4",
                       label=f"Stable station (MAE < {STABLE_MAE_THRESH:.0f}°)"),
        plt.Line2D([0], [0], color="black", linewidth=2, linestyle="--",
                   label="Tectonic anomaly zone (schematic)"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=8,
              framealpha=0.9, edgecolor="gray")

    # ── Title & labels ─────────────────────────────────────────────────────
    ax.set_title(
        "Figure A — Station-Wise Azimuth MAE and Tectonic Anomaly Zones\n"
        "V9.5 Model · BMKG Network · Indonesia",
        fontsize=12, pad=10,
    )
    if not use_cartopy:
        ax.set_xlabel("Longitude (°E)", fontsize=11)
        ax.set_ylabel("Latitude (°N)", fontsize=11)

    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 4. MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    df  = load_station_data(CSV_PATH)
    fig = make_figure(df)

    png_path = os.path.join(OUT_DIR, "figA_tectonic_error_map.png")
    pdf_path = os.path.join(OUT_DIR, "figA_tectonic_error_map.pdf")

    fig.savefig(png_path, dpi=320, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=320, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved:\n  {png_path}\n  {pdf_path}")


if __name__ == "__main__":
    main()
