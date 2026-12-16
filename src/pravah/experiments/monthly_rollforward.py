"""E11, real data: can PRAVAH update state freight totals every month?

Rolling-origin test on GSTN monthly state e-way bill value (within-state, outgoing,
incoming), Apr 2023 onward. At each origin month t we use only data up to t and
forecast month t+h (h = 1, 2, 3). Methods:
  N1  last month                       x_{t+h} = x_t
  SN  same month last year             x_{t+h} = x_{t+h-12}
  SNg seasonal naive x recent growth   x_{t+h} = x_{t+h-12} * (sum x_{t-2..t} / sum x_{t-14..t-12}), seasonal fallback on zero history
Scores: WAPE (value-weighted abs % error) over states, and CPC of each state's share
of the national total (shares are what the Ledger uses, E9).

Run: uv run python -m pravah.experiments.monthly_rollforward
"""
from __future__ import annotations

import json

import numpy as np
from ..models.seasonal import predict, RULE
import pandas as pd

from ..data import gstn
from ..models.district_ipf import cpc
from ..paths import OUTPUTS
from .ledger_audit import norm

FYS = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
COLS = {"in_val": "within", "out_val": "outgoing", "inc_val": "incoming"}


def panel():
    fr = []
    for fy in FYS:
        try:
            m = gstn.monthly(fy)
        except FileNotFoundError:
            continue
        if m.duplicated(["year","month","code"]).any():
            raise ValueError(f"Duplicate state code in GSTN {fy}")
        m["state"] = m.state.map(norm)
        m["t"] = pd.PeriodIndex.from_fields(year=m.year.astype(int), month=m.month.astype(int), freq="M")
        values = m.groupby(["t", "state"])[list(COLS)]
        # Keep missing historical values missing, including partial merged territories.
        fr.append(values.sum(min_count=1).where(values.count().eq(values.size(),axis=0)))
    out = pd.concat(fr).sort_index()
    if out.index.has_duplicates:
        raise ValueError("Duplicate month across GST releases")
    months = out.index.get_level_values(0).unique()
    if not months.equals(pd.period_range(months.min(), months.max(), freq="M")):
        raise ValueError("GST panel has a missing month")
    return out


def main():
    P = panel()
    months = sorted(P.index.get_level_values(0).unique())
    rows = []
    for col, nm in COLS.items():
        X = P[col].unstack("state").reindex(months)
        X = X.loc[:, X.sum() > 0]
        A = X.values
        for h in (1, 2, 3):
            for t in range(len(A)):
                tgt = t + h
                if tgt >= len(A) or X.index[t] < pd.Period("2023-03", "M") or t < 15:
                    continue
                y = A[tgt]
                if not np.isfinite(y).all() or y.sum() <= 0:
                    raise ValueError(f"Invalid target month {months[tgt]}")
                sng, fallback = predict(A[:t+1], h)
                f = {"N1_last_month": A[t],
                     "SN_same_month_last_year": A[tgt - 12],
                     "SNg_seasonal_x_recent_growth": sng,
                     "pooled_25": predict(A[:t+1], h, pooled_weight=0.25)[0]}
                for k, yh in f.items():
                    rows.append(dict(series=nm, h=h, origin=str(X.index[t]), method=k, target=str(months[tgt]),
                                     fallback_states="|".join(X.columns[fallback]) if k.startswith(("SNg","pooled")) else "",
                                     wape=float(np.abs(yh - y).sum() / y.sum()),
                                     national_ape=float(abs(yh.sum() - y.sum()) / y.sum()),
                                     share_cpc=cpc(yh / yh.sum(), y / y.sum())))
    df = pd.DataFrame(rows)
    s = df.groupby(["series", "h", "method"])[["wape", "national_ape", "share_cpc"]].median().round(4)
    s["n_origins"] = df.groupby(["series", "h", "method"]).size()
    errors = df.groupby(["series", "h", "method"]).wape
    s["mean_wape"] = errors.mean().round(6)
    s["p90_wape"] = errors.quantile(.9).round(6)
    s["max_wape"] = errors.max().round(6)
    s["months_within_5pct"] = errors.apply(lambda v: int((v <= .05).sum()))
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    by_period = df.assign(period=np.where(df.target < "2025-11", "early", "recent_12"))
    by_period.groupby(["period","series","h","method"]).wape.agg(["count","mean","median","max"]).to_csv(
        OUTPUTS / "forecast_periods.csv")
    print(s.to_string())
    print("months:", str(months[0]), "to", str(months[-1]))
    df.to_csv(OUTPUTS / "monthly_rollforward_all.csv", index=False)
    json.dump(dict(rule=RULE, first=str(months[0]), last=str(months[-1]),
                   summary=s.reset_index().to_dict(orient="records")),
              open(OUTPUTS / "monthly_rollforward.json", "w"), indent=1)


if __name__ == "__main__":
    main()
