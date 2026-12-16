"""Real held-out back-test (Bench B3): predict the FY 2023-24 road state x state table.

This is PRAVAH's monthly roll-forward, tested a year ahead on published data:
take the last published DGCI&S table (FY 2022-23), repair cells that fail a data
contract against GSTN, and balance it to the new year's state margins. Score against
the FY 2023-24 table DGCI&S actually published (inter-state cells, CPC).

Data contract (no look-ahead): a cell is corrupt if it exceeds its origin state's
GSTN outgoing value or its destination's GSTN incoming value for the same year
(inter-state), or twice the state's GSTN within-state value (intra-state).

Estimators, all balanced to the same margins:
  P0 independence   : row x column / total (no structure)
  P1 gravity        : exp(-beta d), beta fitted to FY 2022-23 mean trip length
  P2 last year raw  : FY 2022-23 table as published
  P3 last year fixed: FY 2022-23 table after the data contract (corrupt cells -> gravity fill)
Margins:
  M-oracle : FY 2023-24 DGCI&S row/column sums (isolates the structure question)
  M-gstn   : FY 2023-24 GSTN outgoing/incoming, scaled to the national road total
             of last year's ratio (conditional on contemporaneous GSTN totals)

Run: uv run python -m pravah.experiments.road_backtest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..data import gstn
from ..models import distribution as D
from ..models.district_ipf import cpc
from ..paths import OUTPUTS
from ..zones import DGCIS_TO_GB, distance_matrix
from .ledger_audit import norm, year


def ipf2(seed, r, c, iters=500):
    X = seed.copy()
    for _ in range(iters):
        X *= (r / np.maximum(X.sum(1), D.EPS))[:, None]
        X *= (c / np.maximum(X.sum(0), D.EPS))[None, :]
    return X


def matrix(m: pd.DataFrame, states):
    i = {s: n for n, s in enumerate(states)}
    T = np.zeros((len(states), len(states)))
    for a, b, v in m.itertuples(index=False):
        if a in i and b in i:
            T[i[a], i[b]] += v
    return T


def main():
    keymap = {norm(k): k for k in DGCIS_TO_GB}
    _, m23 = year("2022-23")
    _, m24 = year("2023-24")
    states = sorted(set(m24.orig) & set(m23.orig) & set(keymap))
    n = len(states)
    off = ~np.eye(n, dtype=bool)
    T23, T24 = matrix(m23, states), matrix(m24, states)
    d = distance_matrix([keymap[s] for s in states])

    # --- data contract on FY 2022-23 against GSTN FY 2022-23 (no look-ahead) ---
    g23 = gstn.annual("2022-23"); g23.index = g23.index.map(norm); g23 = g23.groupby(level=0).sum()
    gout = g23.reindex(states).out_val.fillna(0).values
    ginc = g23.reindex(states).inc_val.fillna(0).values
    gin = g23.reindex(states).in_val.fillna(0).values
    bad = np.zeros((n, n), bool)
    bad[off] = ((T23 > gout[:, None]) | (T23 > ginc[None, :]))[off]
    bad[~off] = (np.diag(T23) > 2 * gin)
    flagged = [(states[a], states[b], float(T23[a, b])) for a, b in zip(*np.nonzero(bad))]

    # gravity: fit one beta on FY 2022-23 repaired inter-state mean trip length
    clean = np.where(bad, np.nan, T23)
    def grav(beta, r, c):
        return ipf2(np.exp(-beta * d) * off, r, c)
    Tc = np.nan_to_num(clean) * off
    tl_target = (Tc * d).sum() / Tc.sum()
    betas = np.geomspace(1e-4, 1e-2, 60)
    r23, c23 = Tc.sum(1), Tc.sum(0)
    tl = [(grav(b, r23, c23) * d).sum() / grav(b, r23, c23).sum() for b in betas]
    beta = float(betas[int(np.argmin(np.abs(np.array(tl) - tl_target)))])

    # repaired FY 2022-23: corrupt inter-state cells filled from gravity on the clean margins
    G = grav(beta, r23, c23)
    T23f = np.where(bad, G, T23) * off

    # margins for FY 2023-24
    T24o = T24 * off
    M_oracle = (T24o.sum(1), T24o.sum(0))
    g24 = gstn.annual("2023-24"); g24.index = g24.index.map(norm); g24 = g24.groupby(level=0).sum()
    ratio = Tc.sum() / (gout.sum())                         # last year's road/GSTN ratio (clean cells)
    ro, co = g24.reindex(states).out_val.fillna(0).values, g24.reindex(states).inc_val.fillna(0).values
    co = co * ro.sum() / co.sum()
    M_gstn = (ro * ratio, co * ratio)

    # E9: shape-only forecast. FY22-23 matches GSTN all-mode totals (ratio ~1.00) while FY23-24
    # is road only (~0.6-0.9), a definitional break no earlier data reveals. So also test GSTN
    # state shares scaled to the published national road total (one number).
    tot = T24o.sum()
    M_shape = (ro / ro.sum() * tot, co / co.sum() * tot)
    mh = states.index("MAHARASHTRA") if "MAHARASHTRA" in states else None
    margin_cpc = {nm: dict(out=cpc(r, T24o.sum(1)), inc=cpc(c, T24o.sum(0)),
                           out_excl_MH=cpc(np.delete(r, mh), np.delete(T24o.sum(1), mh)) if mh is not None else None)
                  for nm, (r, c) in (("gstn_forecast_margins", M_gstn), ("gstn_shares_known_total", M_shape))}
    print("margin CPC (predicted vs published FY24 state totals):", json.dumps(margin_cpc, indent=0))
    keep = np.array([s != "MAHARASHTRA" for s in states])
    rows = []
    for mname, (r, c) in (("oracle_margins", M_oracle), ("gstn_forecast_margins", M_gstn), ("gstn_shares_known_total", M_shape)):
        ests = {
            "P0_independence": ipf2(np.outer(r, c) * off, r, c),
            "P1_gravity": grav(beta, r, c),
            "P2_last_year_raw": ipf2(T23 * off + 1e-9 * off, r, c),
            "P3_last_year_fixed": ipf2(T23f + 1e-9 * off, r, c),
        }
        for k, X in ests.items():
            err = np.abs(X - T24o)[off] / np.maximum(T24o[off], 1)
            big = T24o[off] > np.quantile(T24o[off], 0.75)
            ko = off & keep[:, None] & keep[None, :]
            rows.append(dict(margins=mname, estimator=k, cpc_inter=cpc(X * off, T24o),
                             cpc_inter_excl_MH=cpc(X * ko, T24o * ko),
                             median_abs_pct_err_top_quartile_pairs=float(np.median(err[big]) * 100),
                             share_pairs_within_25pct_top_quartile=float(np.mean(err[big] < 0.25))))
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    res = dict(states=n, beta_per_km=beta, tl_target_km=float(tl_target), flagged_cells=flagged,
               flagged_inter_count=int((bad & off).sum()),
               flagged_share_full_fy23_inter_value=float(T23[bad & off].sum() / m23.loc[m23.orig != m23.dest,"value_cr"].sum()),
               flagged_share_matched_fy23_inter_value=float(T23[bad & off].sum() / (T23 * off).sum()),
               results=df.to_dict(orient="records"), margin_cpc=margin_cpc,
               note="Inter-state cells only; Other Territory and unmapped UTs excluded; value INR crore")
    json.dump(res, open(OUTPUTS / "road_backtest.json", "w"), indent=1)
    print("flagged:", [(a, b, round(v)) for a, b, v in flagged])
    print("beta", beta, "flagged share", round(res["flagged_share_matched_fy23_inter_value"], 3))


if __name__ == "__main__":
    main()
