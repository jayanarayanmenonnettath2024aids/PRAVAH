"""Real-data audit: DGCI&S state x state road tables vs GSTN state e-way bill totals.

Two independent official publications of the same e-way bills:
  DGCI&S Table I  : state x state value by road (FY 2022-23, 2023-24), INR crore
  GSTN statistics : per state, within-state / outgoing / incoming value, monthly
For each year and state we compare DGCI&S row sums (outward), column sums (inward) and
diagonal (internal) with GSTN outgoing, incoming and within-state values. Cells whose
ratio is far from the national ratio are flagged: a product must catch these before
calibration (ADR-0004 data contracts).

Run: uv run python -m pravah.experiments.ledger_audit
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..data import dgcis, gstn
from ..paths import OUTPUTS, RAW

ALIAS = {"DADRA AND NAGAR HAVELI AND DAMAN AND DIU": "DNH-DD", "DAMAN AND DIU": "DNH-DD",
         "DADRA AND NAGAR HAVELI": "DNH-DD", "OTHER TERRITORY": "OTHER TERRITORY",
         "ANDAMAN AND NICOBAR": "ANDAMAN & NICOBAR", "ANDAMAN & NICOBAR ISLANDS": "ANDAMAN & NICOBAR"}


def norm(s: str) -> str:
    s = " ".join(str(s).upper().replace("&", "AND").split())
    s = ALIAS.get(s, s)
    return {"ANDAMAN AND NICOBAR ISLANDS": "ANDAMAN & NICOBAR"}.get(s, s)


def year(fy: str):
    m = dgcis.road_state_matrix(RAW / "dgcis_eway" / f"eway_{fy}.xlsx")
    m = m.assign(orig=m.orig.map(norm), dest=m.dest.map(norm)).groupby(["orig", "dest"]).value_cr.sum().reset_index()
    out = m[m.orig != m.dest].groupby("orig").value_cr.sum()
    inc = m[m.orig != m.dest].groupby("dest").value_cr.sum()
    intra = m[m.orig == m.dest].set_index("orig").value_cr
    g = gstn.annual(fy)
    g.index = g.index.map(norm)
    g = g.groupby(level=0).sum()
    df = pd.DataFrame({"dgcis_out": out, "dgcis_in": inc, "dgcis_intra": intra,
                       "gstn_out": g.out_val, "gstn_in": g.inc_val, "gstn_intra": g.in_val}).fillna(0.0)
    df["fy"] = fy
    return df, m


def main():
    rows, summ = [], {}
    for fy in ("2022-23", "2023-24"):
        df, m = year(fy)
        for k in ("out", "in", "intra"):
            df[f"ratio_{k}"] = df[f"dgcis_{k}"] / df[f"gstn_{k}"].replace(0, np.nan)
        nat = {k: float(df[f"dgcis_{k}"].sum() / df[f"gstn_{k}"].sum()) for k in ("out", "in", "intra")}
        big = df.gstn_out + df.gstn_in + df.gstn_intra > 1e4
        med = {k: float(df.loc[big, f"ratio_{k}"].median()) for k in ("out", "in", "intra")}
        for k in ("out", "in", "intra"):
            r = df[f"ratio_{k}"] / med[k]          # robust: relative to the median state
            df[f"flag_{k}"] = (r > 2) | (r < 0.5)
        summ[fy] = dict(
            national_ratio_dgcis_over_gstn=nat,
            totals_cr=dict(dgcis_inter=float(df.dgcis_out.sum()), gstn_out=float(df.gstn_out.sum()),
                           gstn_in=float(df.gstn_in.sum()), dgcis_intra=float(df.dgcis_intra.sum()),
                           gstn_intra=float(df.gstn_intra.sum())),
            median_state_ratio={k: float(df.loc[big, f"ratio_{k}"].median()) for k in ("out", "in", "intra")},
            flagged_states={k: sorted(df.index[df[f"flag_{k}"] & big]) for k in ("out", "in", "intra")},
            corr_log_unflagged={k: float(np.corrcoef(np.log1p(df.loc[big & ~df[f"flag_{k}"], f"dgcis_{k}"]), np.log1p(df.loc[big & ~df[f"flag_{k}"], f"gstn_{k}"]))[0, 1]) for k in ("out", "in", "intra")},
            share_of_dgcis_value_in_flagged_states={k: float(df.loc[df[f"flag_{k}"], f"dgcis_{k}"].sum() / df[f"dgcis_{k}"].sum()) for k in ("out", "in", "intra")},
        )
        rows.append(df)
        m.to_csv(OUTPUTS / f"dgcis_road_pairs_{fy}.csv", index=False)
    out = pd.concat(rows)
    out.to_csv(OUTPUTS / "ledger_audit_states.csv")
    json.dump(summ, open(OUTPUTS / "ledger_audit.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
