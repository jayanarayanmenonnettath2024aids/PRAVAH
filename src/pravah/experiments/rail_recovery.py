"""Round-2 identifiability experiment on REAL Indian data.

Question: given only the margins that India publishes for road freight
(e-way-bill based: state x state totals; outward / inward / internal by HS
chapter) plus a trip-length statistic, how well can we reconstruct the full
origin x destination x commodity cube?

Test bed: DGCI&S rail FY2024-25 Table V, where the full state-pair x chapter
cube in TONNES is published. We hide the cube, give each estimator only the
margins, and score the reconstruction against the truth (inter-state cells;
intra-state diagonal is published directly so it is not estimated).

Run:  uv run python -m pravah.experiments.rail_recovery
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ..data import dgcis
from ..models import distribution as D
from ..paths import OUTPUTS
from ..zones import DGCIS_TO_GB, distance_matrix


def build_truth(mode: str = "rail"):
    long = dgcis.rail_state_chapter_cube() if mode == "rail" else dgcis.river_state_chapter_cube()
    long = long[long.orig.isin(DGCIS_TO_GB) & long.dest.isin(DGCIS_TO_GB)]
    X, states, chapters = dgcis.to_cube(long, "tonnes")
    return X, states, chapters


def margins(X: np.ndarray):
    n = X.shape[0]
    off = D.offdiag_mask(n)[:, :, None]
    Xo = X * off
    T = Xo.sum(axis=2)             # state-pair totals (inter-state)
    O = Xo.sum(axis=1)             # outward by commodity
    I = Xo.sum(axis=0)             # inward by commodity
    diag = np.stack([X[i, i, :] for i in range(n)])  # internal (published)
    return Xo, T, O, I, diag


TABLES = {"rail": "Rail, 2024-25, Table V", "river": "River, 2024-25, Table XIII"}


def run(seed: int = 0, mode: str = "rail") -> dict:
    t0 = time.time()
    X, states, chapters = build_truth(mode)
    n, K = X.shape[0], X.shape[2]
    d = distance_matrix(states)
    Xo, T, O, I, _ = margins(X)
    obs = Xo
    total = obs.sum()

    # Trip-length targets (what published distance bands would give).
    tl_all = D.mean_trip_length(obs, d)
    tl_k = np.array([D.mean_trip_length(obs[:, :, k], d) if obs[:, :, k].sum() > 0 else tl_all
                     for k in range(K)])

    res: dict[str, dict] = {}

    # E0: state-pair totals split by origin commodity mix (no destination info by commodity)
    mix = O / np.maximum(O.sum(axis=1, keepdims=True), D.EPS)
    e0 = T[:, :, None] * mix[:, None, :]
    res["E0 pair-total x origin-mix"] = D.scores(e0, obs)

    # E1: World-Bank-style gravity per commodity, single beta from aggregate mean trip length
    b1 = D.fit_beta_mean_tl(O, I, d, tl_all)
    e1 = D.gravity_2d(O, I, d, b1)
    res["E1 gravity (O_k,I_k) + aggregate TLD"] = D.scores(e1, obs)

    # E2: gravity with commodity-specific beta from commodity mean trip lengths
    bk = D.fit_beta_per_commodity(O, I, d, tl_k)
    e2 = D.gravity_2d(O, I, d, bk)
    res["E2 gravity (O_k,I_k) + commodity TLD"] = D.scores(e2, obs)

    # E3: 3-D Furness, uniform seed (pair totals + outward + inward)
    seed_u = np.ones_like(obs) * D.offdiag_mask(n)[:, :, None]
    e3, info3 = D.furness_3d(seed_u, T, O, I)
    res["E3 3-D Furness, uniform seed"] = D.scores(e3, obs) | {"ipf": info3}

    # E4: 3-D Furness, gravity seed (aggregate TLD)
    e4, info4 = D.furness_3d(np.maximum(e1, 1e-9) * D.offdiag_mask(n)[:, :, None], T, O, I)
    res["E4 3-D Furness, gravity seed (agg TLD)"] = D.scores(e4, obs) | {"ipf": info4}

    # E5: 3-D Furness, gravity seed (commodity TLD)
    e5, info5 = D.furness_3d(np.maximum(e2, 1e-9) * D.offdiag_mask(n)[:, :, None], T, O, I)
    res["E5 3-D Furness, gravity seed (commodity TLD)"] = D.scores(e5, obs) | {"ipf": info5}

    # Bootstrap-free sensitivity: how much do results move if pair totals are noisy (+-20% lognormal)?
    rng = np.random.default_rng(seed)
    cpcs = []
    for _ in range(20):
        Tn = T * np.exp(rng.normal(0, 0.2, T.shape))
        Tn *= T.sum() / Tn.sum()
        # Equal grand totals alone cannot make three overlapping margins compatible.
        # Balance noisy pair totals to both state totals, then test convergence.
        for _ in range(100):
            Tn *= (T.sum(1)/np.maximum(Tn.sum(1), D.EPS))[:,None]
            Tn *= (T.sum(0)/np.maximum(Tn.sum(0), D.EPS))[None,:]
        en, info = D.furness_3d(np.maximum(e1, 1e-9) * D.offdiag_mask(n)[:, :, None], Tn, O, I, iters=1000, tol=1e-5)
        if info["margin_error"] >= 1e-5:
            continue
        cpcs.append(D.cpc(en, obs))
    res["E4 with 20% noise on pair totals (20 draws)"] = {
        "converged_draws": len(cpcs), "excluded_draws": 20-len(cpcs),
        "CPC_mean": round(float(np.mean(cpcs)), 4) if cpcs else None,
        "CPC_p5": round(float(np.percentile(cpcs, 5)), 4) if cpcs else None,
        "CPC_p95": round(float(np.percentile(cpcs, 95)), 4) if cpcs else None}

    meta = {
        "limits": "E5 uses target-derived chapter distances. Noise experiment excludes nonconvergent draws.",
        "data": f"DGCI&S Inter/Intra-State Movements of Goods on ITCHS Chapter by {TABLES[mode]} (tonnes)",
        "states_list": states,
        "states": n, "chapters": K, "interstate_tonnes_Mt": round(total / 1e6, 1),
        "nonzero_interstate_cells": int((obs > 0).sum()), "cells": int(n * (n - 1) * K),
        "beta_aggregate_per_km": round(b1, 6), "mean_TL_km": round(tl_all, 1),
        "distance": "great-circle x 1.3 between geoBoundaries ADM1 centroids",
        "runtime_s": round(time.time() - t0, 1),
    }
    out = {"meta": meta, "results": res}
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / f"{mode}_recovery.json").write_text(json.dumps(out, indent=2))

    # per-commodity table for the best estimator vs WB-style
    rows = []
    for k, ch in enumerate(chapters):
        tk = obs[:, :, k].sum()
        if tk < (1e6 if mode == "rail" else 1e4):
            continue
        rows.append({"chapter": ch, "Mt": round(tk / 1e6, 1),
                     "CPC_E1_gravity": round(D.cpc(e1[:, :, k], obs[:, :, k]), 3),
                     "CPC_E4_furness": round(D.cpc(e4[:, :, k], obs[:, :, k]), 3)})
    pd.DataFrame(rows).sort_values("Mt", ascending=False).to_csv(OUTPUTS / f"{mode}_recovery_by_chapter.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    out = run(mode=sys.argv[1] if len(sys.argv) > 1 else "rail")
    print(json.dumps(out["meta"], indent=2))
    for k, v in out["results"].items():
        print(f"{k:48s} {v}")
