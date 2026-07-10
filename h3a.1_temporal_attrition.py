"""
H3A.1 Temporal Attrition Audit
================================
Menghitung distribusi event per tahun pada tiap tahap pipeline:

  Tahap 1  Catalog Total       (catalog_year_distribution.csv)
  Tahap 2  Footprint Eligible  (event in 300 km of any station)
  Tahap 3  Paired              (is_paired == True in h3a_paired_event_detail.csv)
  Tahap 4  Gate B Pass         (is_gate_b_pass == True in gate_b_alignment_detail.csv)

Output:
  - h3a.1_temporal_attrition.csv       (long form, all stages)
  - h3a.1_temporal_attrition_pivot.csv (wide form, easier to read)
  - h3a.1_temporal_attrition.md        (narrative report)
  - h3a.1_temporal_attrition.json      (machine readable)

"""

import pandas as pd
import json
import os
from pathlib import Path

WORK = Path("D:/multi/scalogramv3")
CATALOG_CSV = WORK / "catalog_year_distribution.csv"
H3A_CSV = WORK / "h3a_paired_event_detail.csv"
GATEB_CSV = WORK / "gate_b_alignment_detail.csv"

OUT_CSV = WORK / "h3a.1_temporal_attrition.csv"
OUT_PIVOT = WORK / "h3a.1_temporal_attrition_pivot.csv"
OUT_MD = WORK / "h3a.1_temporal_attrition.md"
OUT_JSON = WORK / "h3a.1_temporal_attrition.json"

YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]


def load_catalog():
    df = pd.read_csv(CATALOG_CSV)
    return dict(zip(df["year"].astype(int), df["event_count"].astype(int)))


def load_paired():
    df = pd.read_csv(H3A_CSV)
    # footprint-eligible = in 300 km radius (n_nearby_stations > 0)
    # paired = is_paired == True
    return df


def load_gateb():
    df = pd.read_csv(GATEB_CSV)
    return df


def compute_attrition(catalog_counts, paired_df, gateb_df):
    rows = []
    for y in YEARS:
        catalog_n = catalog_counts.get(y, 0)

        if len(paired_df):
            year_paired = paired_df[paired_df["year"] == y]
            footprint_n = int((year_paired["n_nearby_stations"] > 0).sum())
            paired_n = int((year_paired["is_paired"] == True).sum())
        else:
            footprint_n = 0
            paired_n = 0

        if len(gateb_df):
            year_gb = gateb_df[gateb_df["year"] == y]
            gateb_n = int((year_gb["is_gate_b_pass"] == True).sum())
        else:
            gateb_n = 0

        rows.append({
            "year": y,
            "catalog_n": catalog_n,
            "footprint_n": footprint_n,
            "paired_n": paired_n,
            "gate_b_pass_n": gateb_n,
        })
    return pd.DataFrame(rows)


def make_pivot(df):
    df2 = df.copy()
    # retention
    df2["footprint_ret_pct"] = (df2["footprint_n"] / df2["catalog_n"] * 100).round(2)
    df2["paired_ret_pct"] = (df2["paired_n"] / df2["catalog_n"] * 100).round(2)
    df2["gateb_ret_pct"] = (df2["gate_b_pass_n"] / df2["catalog_n"] * 100).round(2)
    return df2


def main():
    print("=" * 70)
    print("H3A.1 TEMPORAL ATTRITION AUDIT")
    print("=" * 70)

    catalog = load_catalog()
    print(f"Catalog years available: {sorted(catalog.keys())}")
    print(f"Total catalog events:   {sum(catalog.values())}")

    paired_df = load_paired()
    print(f"Paired detail rows:     {len(paired_df)}")

    gateb_df = load_gateb()
    print(f"Gate B detail rows:     {len(gateb_df)}")

    df = compute_attrition(catalog, paired_df, gateb_df)
    df_pivot = make_pivot(df)

    print("\n--- Long form ---")
    print(df.to_string(index=False))
    print("\n--- Wide form (with retention) ---")
    print(df_pivot.to_string(index=False))

    df.to_csv(OUT_CSV, index=False)
    df_pivot.to_csv(OUT_PIVOT, index=False)
    print(f"\n[SAVED] {OUT_CSV}")
    print(f"[SAVED] {OUT_PIVOT}")

    # JSON dump
    out_json = {
        "catalog_total": int(sum(catalog.values())),
        "by_year": df_pivot.to_dict(orient="records"),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"[SAVED] {OUT_JSON}")

    # Markdown report
    md = []
    md.append("# H3A.1 Temporal Attrition Audit\n")
    md.append("## Ringkasan\n")
    md.append("Tabel ini menjawab: *Berapa event yang lolos di setiap gate per tahun?*\n")
    md.append("Tujuan: mengisolasi di mana event paling banyak hilang (catalog → footprint → pairing → Gate B).\n")
    md.append("\n## Tabel Distribusi\n")
    md.append("| Year | Catalog (M≥4.5) | Footprint Eligible | Footprint Ret % | Paired | Paired Ret % | Gate B Pass | Gate B Ret % |")
    md.append("|-----:|---------------:|-------------------:|----------------:|-------:|-------------:|------------:|-------------:|")
    for _, r in df_pivot.iterrows():
        md.append(
            f"| {int(r['year'])} | {int(r['catalog_n'])} | {int(r['footprint_n'])} | "
            f"{r['footprint_ret_pct']:.2f}% | {int(r['paired_n'])} | {r['paired_ret_pct']:.2f}% | "
            f"{int(r['gate_b_pass_n'])} | {r['gateb_ret_pct']:.2f}% |"
        )
    md.append("\n## Temuan Utama\n")

    # Diagnose
    nonzero = df_pivot[df_pivot["catalog_n"] > 0]
    if len(nonzero) > 0:
        peak_year = int(nonzero.loc[nonzero["gate_b_pass_n"].idxmax(), "year"])
        last_active_year = int(nonzero[nonzero["gate_b_pass_n"] > 0]["year"].max())
        first_active_year = int(nonzero[nonzero["gate_b_pass_n"] > 0]["year"].min())
        zero_after = nonzero[nonzero["year"] > last_active_year]
        md.append(f"- **Tahun puncak Gate B PASS**: {peak_year}")
        md.append(f"- **Tahun terakhir Gate B PASS**: {last_active_year}")
        md.append(f"- **Tahun pertama Gate B PASS**: {first_active_year}")
        if len(zero_after) > 0:
            zero_years = ", ".join(str(int(y)) for y in zero_after["year"].tolist())
            md.append(f"- **Tahun kosong setelah {last_active_year}**: {zero_years}")
        # Identify dominant loss stage
        df_pivot["footprint_loss"] = df_pivot["catalog_n"] - df_pivot["footprint_n"]
        df_pivot["pair_loss"] = df_pivot["footprint_n"] - df_pivot["paired_n"]
        df_pivot["gateb_loss"] = df_pivot["paired_n"] - df_pivot["gate_b_pass_n"]
        total_loss_fp = int(df_pivot["footprint_loss"].sum())
        total_loss_pair = int(df_pivot["pair_loss"].sum())
        total_loss_gb = int(df_pivot["gateb_loss"].sum())
        md.append(f"\n## Akumulasi Kehilangan Kumulatif (seluruh periode)\n")
        md.append(f"- Catalog → Footprint loss: **{total_loss_fp}** event")
        md.append(f"- Footprint → Paired loss:  **{total_loss_pair}** event")
        md.append(f"- Paired → Gate B loss:     **{total_loss_gb}** event")
        # dominant stage
        losses = {"footprint": total_loss_fp, "pairing": total_loss_pair, "gate_b": total_loss_gb}
        dominant = max(losses, key=losses.get)
        md.append(f"\n**Bottleneck utama**: `{dominant}` stage (kehilangan {losses[dominant]} event).")

    md.append("\n## Interpretasi\n")
    md.append("Distribusi temporal menunjukkan apakah masalahnya *jumlah event* atau *distribusi waktu*.\n"
        "Jika hampir semua Gate B PASS terkonsentrasi di 2018-2019, maka masalahnya bukan radius "
        "tapi **temporal coverage collapse** yang harus diselesaikan lewat:"
    )
    md.append("1. Coverage extension (tambah tahun data) -> rekomendasi utama")
    md.append("2. Coverage relaxation (longgarkan syarat Gate B) -> alternatif")
    md.append("3. Radius expansion -> pilihan terakhir karena data historis terbatas")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[SAVED] {OUT_MD}")
    print("\n[DONE] H3A.1 Temporal Attrition Audit complete.")


if __name__ == "__main__":
    main()
