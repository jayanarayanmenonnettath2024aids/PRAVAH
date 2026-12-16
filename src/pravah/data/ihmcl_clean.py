"""Clean the IHMCL plaza-month panel parsed from PDFs.

Two parser defects were found by comparing the PDF parse with IHMCL's own Excel
releases for Apr-Nov 2026 (experiments/ihmcl_parse_check.py):

1. OSV shift. Where the PDF prints "-" for oversize vehicles, the parse shifted the
   row left, so osv_cnt (and osv_amt) hold the row total and total_cnt is doubled.
   Detected exactly: osv_cnt == sum of the other five counts. Fix: OSV = 0, totals recomputed.
2. Count/amount swap. A few rows hold rupee amounts in the count columns.
   Detected: car_amt < car_cnt (a car toll is never under Rs 1). Fix: drop the row.

Then, for months where IHMCL published Excel files, the Excel values replace the parse.
Output: data/derived/ihmcl_plaza_month_panel_clean.csv (+ source column).

Run: uv run python -m pravah.data.ihmcl_clean
"""
from __future__ import annotations

import json

import pandas as pd

from ..paths import DATA, DERIVED, OUTPUTS

CLS = ["car", "lcv", "bus_truck2", "axle3", "axle4_6", "osv"]
CNT = [c + "_cnt" for c in CLS]
AMT = [c + "_amt" for c in CLS]
XDIR = DATA / "raw" / "team_2026-12" / "A5_ihmcl_fastag"
XCOLS = {"CAR_JEEP": "car", "LCV": "lcv", "BUS_TRUCK": "bus_truck2", "3_AXLE": "axle3", "AXLE_3": "axle3",
         "4_6_AXLE": "axle4_6", "4-6_AXLE": "axle4_6", "AXLE_4_6": "axle4_6", "OSV": "osv"}


def fix_pdf(p: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    p = p.copy()
    osv = (p.osv_cnt > 0) & (p.osv_cnt == p[CNT[:5]].sum(axis=1))
    p.loc[osv, ["osv_cnt", "osv_amt"]] = 0
    swap = (p.car_cnt > 0) & (p.car_amt < p.car_cnt)
    p = p[~swap].copy()
    p["total_cnt"] = p[CNT].sum(axis=1)
    p["total_amt"] = p[AMT].sum(axis=1)
    return p, {"osv_shift_fixed": int(osv.sum()), "count_amount_swap_dropped": int(swap.sum())}


def load_xlsx() -> pd.DataFrame:
    out = []
    for f in sorted(XDIR.glob("*2026-*.xlsx")):
        d = pd.read_excel(f, header=1)
        ren = {}
        for col in d.columns:
            for pre, c in XCOLS.items():
                if col in (f"{pre}_CNT", f"{pre}_AMT"):
                    ren[col] = f"{c}_{col[-3:].lower()}"
        d = d.rename(columns=ren)
        d = d[d["PLAZA_NAME"].notna() & pd.to_numeric(d["car_cnt"], errors="coerce").notna()].copy()
        for c in CNT + AMT:  # IHMCL writes "-" for zero
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        d = d.assign(year=2026, month=int(f.stem[-2:]), plaza_name=d["PLAZA_NAME"].str.strip())
        d["total_cnt"], d["total_amt"] = d[CNT].sum(axis=1), d[AMT].sum(axis=1)
        out.append(d[["year", "month", "plaza_name", *[x for c in CLS for x in (c + "_cnt", c + "_amt")],
                      "total_cnt", "total_amt"]])
    return pd.concat(out, ignore_index=True)


def main():
    raw = pd.read_csv(DERIVED / "ihmcl_plaza_month_panel_raw_parse.csv")
    pdf, rep = fix_pdf(raw)
    x = load_xlsx()
    xm = set(zip(x.year, x.month))
    keep = ~pd.Series(list(zip(pdf.year, pdf.month)), index=pdf.index).isin(xm)
    clean = pd.concat([pdf[keep].assign(source="ihmcl_pdf_parse_cleaned"),
                       x.assign(source="ihmcl_xlsx_official")], ignore_index=True)
    clean = clean.sort_values(["year", "month", "plaza_name"]).reset_index(drop=True)
    clean.to_csv(DERIVED / "ihmcl_plaza_month_panel_clean.csv", index=False)
    rep.update(raw_rows=len(raw), clean_rows=len(clean), xlsx_months=sorted(f"{y}-{m:02d}" for y, m in xm),
               rows_from_xlsx=int(len(x)))
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "ihmcl_clean_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    main()
