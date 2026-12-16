"""Check the IHMCL PDF parse against IHMCL's own Excel releases (Apr-Nov 2026).

The plaza-month panel used by E10, the monthly fusion and the UI was parsed from IHMCL
PDFs. For Apr-Nov 2026 IHMCL also published Excel files (team import,
data/raw/team_2026-12/A5_ihmcl_fastag). Where both exist the parse should agree.
We score the raw parse and the cleaned parse (data/ihmcl_clean.fix_pdf) against Excel:
national totals per month, and plaza-level counts matched by name (rows that share a
name within a month are summed on both sides first).

Run: uv run python -m pravah.experiments.ihmcl_parse_check
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from ..data.ihmcl_clean import CNT, fix_pdf, load_xlsx
from ..paths import DERIVED, OUTPUTS

HEAVY = ["axle3_cnt", "axle4_6_cnt", "osv_cnt"]


def key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def score(p: pd.DataFrame, x: pd.DataFrame) -> dict:
    xs = x.assign(k=x.plaza_name.map(key)).groupby(["month", "k"])[CNT].sum()
    ps = p.assign(k=p.plaza_name.map(key)).groupby(["month", "k"])[CNT].sum()
    b = xs.join(ps, how="inner", rsuffix="_p")
    hx, hp = b[HEAVY].sum(axis=1), b[[h + "_p" for h in HEAVY]].sum(axis=1)
    exact = (b[CNT].values == b[[c + "_p" for c in CNT]].values).all(axis=1)
    tx, tp = x.groupby("month")[CNT].sum().sum(axis=1), p.groupby("month")[CNT].sum().sum(axis=1)
    rel = (tp - tx) / tx
    return {
        "plaza_months_xlsx": int(len(xs)), "plaza_months_pdf": int(len(ps)), "matched_by_name": int(len(b)),
        "exact_row_match_share": round(float(exact.mean()), 4),
        "heavy_corr_log": round(float(np.corrcoef(np.log1p(hx), np.log1p(hp))[0, 1]), 5),
        "national_total_max_abs_rel_err": round(float(rel.abs().max()), 5),
        "national_total_rel_err_by_month": {int(m): round(float(v), 5) for m, v in rel.items()},
    }


def main():
    x = load_xlsx()
    raw = pd.read_csv(DERIVED / "ihmcl_plaza_month_panel_raw_parse.csv")
    cleaned, rep = fix_pdf(raw)
    sel = lambda d: d[(d.year == 2026) & d.month.isin(x.month.unique())]
    res = {"months": sorted(int(m) for m in x.month.unique()), "fixes_whole_panel": rep,
           "raw_parse_vs_xlsx": score(sel(raw), x), "cleaned_parse_vs_xlsx": score(sel(cleaned), x)}
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "ihmcl_parse_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
