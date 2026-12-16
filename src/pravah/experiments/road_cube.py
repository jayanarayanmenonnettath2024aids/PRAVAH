"""Early output: reconstruct India's ROAD inter-state commodity flow cube.

Inputs (DGCI&S, e-way-bill based, FY2023-24, value INR crore):
  state x state matrix, chapter x state outward, chapter x state inward.
Method: reconcile margins to a common grand total, 3-D Furness (max-entropy,
uniform seed; E3 in R10), Monte-Carlo bands by perturbing published margins
(log-normal 20% on pair totals, 10% on commodity margins), 30 draws.

Outputs: outputs/road_cube_fy2324.parquet (orig, dest, chapter, p05, p50, p95,
point), outputs/road_cube_summary.json.

Run:  uv run python -m pravah.experiments.road_cube
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..data import dgcis
from ..models import distribution as D
from ..paths import OUTPUTS
from ..zones import DGCIS_TO_GB


def load():
    m = dgcis.road_state_matrix()
    o = dgcis.road_outward()
    i = dgcis.road_inward()
    # 'OTHER TERRITORY' = small UTs + invalid/unmapped GSTIN state codes (~29% of
    # inter-state value!). Kept as an explicit latent zone; the uniform seed needs no geometry.
    keep = set(DGCIS_TO_GB) | {"OTHER TERRITORY"}
    m = m[m.orig.isin(keep) & m.dest.isin(keep) & (m.orig != m.dest)]
    o = o[o.state.isin(keep)]
    i = i[i.state.isin(keep)]
    states = sorted(set(m.orig) | set(m.dest) | set(o.state) | set(i.state))
    chapters = sorted(set(o.chapter) | set(i.chapter))
    si = {s: n for n, s in enumerate(states)}
    ki = {k: n for n, k in enumerate(chapters)}
    n, K = len(states), len(chapters)
    T = np.zeros((n, n))
    for a, b, v in m.itertuples(index=False):
        T[si[a], si[b]] += v
    O = np.zeros((n, K))
    I = np.zeros((n, K))
    for ch, s, v in o.itertuples(index=False):
        O[si[s], ki[ch]] += v
    for ch, s, v in i.itertuples(index=False):
        I[si[s], ki[ch]] += v
    return T, O, I, states, chapters


def reconcile(T, O, I, iters=200):
    """Make O, I consistent with T's row/col sums and with each other (2-D IPF on margins)."""
    rT, cT = T.sum(1), T.sum(0)
    O = O * (T.sum() / O.sum())
    I = I * (T.sum() / I.sum())
    # commodity totals: average of the two published versions
    kt = 0.5 * (O.sum(0) + I.sum(0))
    for _ in range(iters):
        O *= np.where(O.sum(1) > 0, rT / np.maximum(O.sum(1), D.EPS), 0)[:, None]
        O *= np.where(O.sum(0) > 0, kt / np.maximum(O.sum(0), D.EPS), 0)[None, :]
        I *= np.where(I.sum(1) > 0, cT / np.maximum(I.sum(1), D.EPS), 0)[:, None]
        I *= np.where(I.sum(0) > 0, kt / np.maximum(I.sum(0), D.EPS), 0)[None, :]
    return O, I


def run(draws: int = 30, seed: int = 0):
    T, O, I, states, chapters = load()
    raw_gap = {"matrix_interstate_lakh_cr": round(T.sum() / 1e5, 3),
               "outward_lakh_cr": round(O.sum() / 1e5, 3), "inward_lakh_cr": round(I.sum() / 1e5, 3)}
    O, I = reconcile(T, O, I)
    n, K = len(states), len(chapters)
    seed_u = np.ones((n, n, K)) * D.offdiag_mask(n)[:, :, None]
    point, info = D.furness_3d(seed_u, T, O, I)
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(draws):
        Tn = T * np.exp(rng.normal(0, 0.2, T.shape))
        On = O * np.exp(rng.normal(0, 0.1, O.shape))
        In = I * np.exp(rng.normal(0, 0.1, I.shape))
        On, In = reconcile(Tn, On, In, iters=100)
        x, _ = D.furness_3d(seed_u, Tn, On, In, iters=600, tol=1e-5)
        sims.append(x)
    S = np.stack(sims)
    p05, p50, p95 = np.percentile(S, [5, 50, 95], axis=0)
    idx = np.argwhere(point > 1.0)  # > INR 1 crore
    df = pd.DataFrame({
        "orig": [states[a] for a, _, _ in idx], "dest": [states[b] for _, b, _ in idx],
        "chapter": [chapters[k] for _, _, k in idx],
        "point_cr": point[tuple(idx.T)], "p05_cr": p05[tuple(idx.T)],
        "p50_cr": p50[tuple(idx.T)], "p95_cr": p95[tuple(idx.T)],
    })
    df["rel_band"] = (df.p95_cr - df.p05_cr) / df.point_cr.clip(lower=1e-9)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUTS / "road_cube_fy2324.parquet", index=False)
    top = df.sort_values("point_cr", ascending=False).head(15)
    summ = {
        "source": "DGCI&S inter-state movement of goods by road (e-way bill), FY2023-24, INR crore",
        "raw_margin_totals": raw_gap, "states": n, "chapters": K,
        "cells_over_1cr": int(len(df)),
        "other_territory_share_of_interstate": round(float(T[[states.index("OTHER TERRITORY")]].sum() + T[:, states.index("OTHER TERRITORY")].sum()) / float(T.sum()), 3), "ipf": {k: float(v) for k, v in info.items()},
        "value_weighted_median_rel_band_p05_p95": float(np.average(df.rel_band, weights=df.point_cr)),
        "top_flows": top[["orig", "dest", "chapter", "point_cr", "p05_cr", "p95_cr"]].round(0).to_dict("records"),
    }
    (OUTPUTS / "road_cube_summary.json").write_text(json.dumps(summ, indent=2))
    return summ


if __name__ == "__main__":
    s = run()
    print(json.dumps({k: v for k, v in s.items() if k != "top_flows"}, indent=2))
    for r in s["top_flows"][:10]:
        print(r)
