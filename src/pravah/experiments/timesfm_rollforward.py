"""E11c: TimesFM 2.5 (200M, Apache-2.0) against the E11 seasonal x growth rule.

Same panel, origins and scores as chronos_rollforward (E11b). Methods:
  SNg       same month last year x recent 3-month growth (the E11 rule)
  TFM       TimesFM 2.5 on raw monthly levels
  TFMr      TimesFM 2.5 on the year-on-year ratio y[t]/y[t-12]; level = y[tgt-12] x forecast ratio
  ENS       mean of TFMr and SNg
Run (TimesFM is not a project dependency; it is only needed here):
  uv run --with "timesfm[torch]" python -m pravah.experiments.timesfm_rollforward
"""
from __future__ import annotations

import json
import time

import numpy as np
from ..models.seasonal import predict
import pandas as pd

from ..models.district_ipf import cpc
from ..paths import OUTPUTS
from .monthly_rollforward import COLS, panel

MODEL = "google/timesfm-2.5-200m-pytorch"


def load():
    import timesfm
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(MODEL)
    m.compile(timesfm.ForecastConfig(max_context=256, max_horizon=16, normalize_inputs=True,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=True, fix_quantile_crossing=True))
    return m


def main():
    t0 = time.time()
    model = load()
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
            lev, _ = model.forecast(horizon=3, inputs=[A[: t + 1, j] for j in range(A.shape[1])])
            R = np.divide(A[12:t+1], A[:t-11], out=np.ones_like(A[12:t+1]), where=A[:t-11]>=1e-4)
            R = np.clip(R, 0, 5)
            rat, _ = model.forecast(horizon=3, inputs=[R[:, j] for j in range(A.shape[1])])
            for h in (1, 3):
                tgt = t + h
                if tgt >= len(A):
                    continue
                y = A[tgt]
                sng, _ = predict(A[:t+1], h)
                tfm = np.maximum(lev[:, h - 1], 0)
                tfmr = A[tgt - 12] * np.maximum(rat[:, h - 1], 0)
                f = {"SNg_seasonal_x_recent_growth": sng, "TFM_timesfm25_levels": tfm,
                     "TFMr_timesfm25_yoy_ratio": tfmr, "ENS_mean_TFMr_SNg": (tfmr + sng) / 2}
                for k, yh in f.items():
                    rows.append(dict(series=nm, h=h, origin=str(X.index[t]), method=k,
                                     wape=float(np.abs(yh - y).sum() / y.sum()),
                                     share_cpc=cpc(yh / yh.sum(), y / y.sum())))
        print(nm, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    s = df.groupby(["series", "h", "method"])[["wape", "share_cpc"]].median().round(4)
    s["n_origins"] = df.groupby(["series", "h", "method"]).size()
    print(s.to_string())
    json.dump(dict(model=MODEL, first=str(months[0]), last=str(months[-1]), seconds=round(time.time() - t0),
                   summary=s.reset_index().to_dict(orient="records")),
              open(OUTPUTS / "timesfm_rollforward.json", "w"), indent=1)


if __name__ == "__main__":
    main()
