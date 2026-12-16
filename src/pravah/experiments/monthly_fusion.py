"""E10b, real data: do monthly e-way bills (GSTN, INR and count) and FASTag heavy-truck
counts (IHMCL, balanced plaza panel) move together, 2022-2026?

Balanced panel = plazas present in every month of the window, so new plazas do not
create fake growth. Compared on year-on-year growth (removes seasonality and level).

Run: uv run python -m pravah.experiments.monthly_fusion
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..data import gstn
from ..paths import DERIVED, OUTPUTS

HEAVY = ["axle3_cnt", "axle4_6_cnt", "osv_cnt"]


def main():
    p = pd.read_csv(DERIVED / "ihmcl_plaza_month_panel_clean.csv")
    p["ym"] = p.year * 100 + p.month
    nplz = p.groupby("ym").plaza_name.nunique()
    good = nplz[nplz >= 100].index                      # drop bad-parse months (R11)
    p = p[p.ym.isin(good)]
    months = sorted(p.ym.unique())
    full = p.groupby("plaza_name").ym.nunique()
    panel = full[full == len(months)].index
    q = p[p.plaza_name.isin(panel)].copy()
    q["heavy"] = q[HEAVY].sum(1)
    tr = q.groupby("ym")[["heavy", "bus_truck2_cnt", "car_cnt"]].sum()

    g = []
    for fy in ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]:
        try:
            m = gstn.monthly(fy)
        except FileNotFoundError:
            continue
        m["ym"] = m.year.astype(int) * 100 + m.month.astype(int)
        g.append(m.groupby("ym")[["in_val", "out_val", "in_n", "out_n"]].sum())
    g = pd.concat(g).groupby(level=0).sum()
    g["ewb_val"] = g.in_val + g.out_val
    g["ewb_n"] = g.in_n + g.out_n
    df = tr.join(g[["ewb_val", "ewb_n"]], how="inner").sort_index()
    df.index = pd.PeriodIndex([f"{i // 100}-{i % 100:02d}" for i in df.index], freq="M")
    df = df.asfreq("M")
    yoy = np.log(df).diff(12).dropna()
    res = dict(panel_plazas=int(len(panel)), months=int(len(df)), yoy_months=int(len(yoy)),
               first=str(df.index.min()), last=str(df.index.max()),
               corr_yoy={f"heavy_vs_{k}": float(yoy.heavy.corr(yoy[k])) for k in ("ewb_val", "ewb_n")}
               | {f"car_vs_{k}": float(yoy.car_cnt.corr(yoy[k])) for k in ("ewb_val", "ewb_n")},
               corr_level_log={k: float(np.log(df.heavy).corr(np.log(df[k]))) for k in ("ewb_val", "ewb_n")},
               mean_yoy_growth=dict(heavy=float(yoy.heavy.mean()), ewb_n=float(yoy.ewb_n.mean()), ewb_val=float(yoy.ewb_val.mean())))
    print(json.dumps(res, indent=1))
    json.dump(res, open(OUTPUTS / "monthly_fusion.json", "w"), indent=1)
    df.to_csv(OUTPUTS / "monthly_fusion.csv")


if __name__ == "__main__":
    main()
