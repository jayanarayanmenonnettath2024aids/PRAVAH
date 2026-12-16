"""E11b, does a time-series transformer beat the seasonal rule for next-month state totals?

Same panel, origins, horizons and scores as E11 (`monthly_rollforward`). Adds:
  C2      Chronos-2 (amazon/chronos-2, Apache-2.0), zero-shot median, each state on its own
  C2x     Chronos-2 with cross-learning across states in one batch
  ENS     mean of C2 and the E11 seasonal x growth rule (SNg)
Only data up to the origin month is passed in. Chronos-2 sees no future values.

Run: uv run python -m pravah.experiments.chronos_rollforward
"""
from __future__ import annotations

import json
import time

import numpy as np
from ..models.seasonal import predict
import pandas as pd
import torch

from ..models.district_ipf import cpc
from ..paths import OUTPUTS
from .monthly_rollforward import COLS, panel

MODEL = "amazon/chronos-2"


def load():
    from chronos import Chronos2Pipeline
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return Chronos2Pipeline.from_pretrained(MODEL, device_map=dev)


def main(ctx_start="2018-01"):
    """ctx_start: first month Chronos-2 may see (2021-04 drops the COVID collapse)."""
    t0 = time.time()
    pipe = load()
    P = panel()
    months = sorted(P.index.get_level_values(0).unique())
    rows = []
    for col, nm in COLS.items():
        X = P[col].unstack("state").reindex(months).fillna(0.0)
        X = X.loc[:, X.sum() > 0]
        A = X.values
        for t in range(len(A)):
            if X.index[t] < pd.Period("2023-03", "M") or t < 15 or t + 1 >= len(A):
                continue
            s0 = max(0, int(np.searchsorted([str(m) for m in X.index], ctx_start)))
            ctx = [torch.tensor(A[s0: t + 1, j], dtype=torch.float32) for j in range(A.shape[1])]
            fc = {}
            _, mean = pipe.predict_quantiles(ctx, prediction_length=3, quantile_levels=[0.5])
            fc["C2"] = np.stack([m.squeeze(0).numpy() for m in mean], axis=1)          # (3, states)
            _, mean = pipe.predict_quantiles(ctx, prediction_length=3, quantile_levels=[0.5], cross_learning=True)
            fc["C2x"] = np.stack([m.squeeze(0).numpy() for m in mean], axis=1)
            for h in (1, 3):
                tgt = t + h
                if tgt >= len(A):
                    continue
                y = A[tgt]
                sng, _ = predict(A[:t+1], h)
                f = {"SNg_seasonal_x_recent_growth": sng,
                     "C2_chronos2": np.maximum(fc["C2"][h - 1], 0),
                     "C2x_chronos2_cross": np.maximum(fc["C2x"][h - 1], 0),
                     "ENS_mean_C2_SNg": (np.maximum(fc["C2"][h - 1], 0) + sng) / 2}
                for k, yh in f.items():
                    rows.append(dict(series=nm, h=h, origin=str(X.index[t]), method=k,
                                     wape=float(np.abs(yh - y).sum() / y.sum()),
                                     share_cpc=cpc(yh / yh.sum(), y / y.sum())))
        print(nm, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    s = df.groupby(["series", "h", "method"])[["wape", "share_cpc"]].median().round(4)
    s["n_origins"] = df.groupby(["series", "h", "method"]).size()
    print(s.to_string())
    json.dump(dict(model=MODEL, ctx_start=ctx_start, first=str(months[0]), last=str(months[-1]), seconds=round(time.time() - t0),
                   summary=s.reset_index().to_dict(orient="records")),
              open(OUTPUTS / f"chronos_rollforward_{ctx_start}.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
