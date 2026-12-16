"""E10, real data: do e-way-bill road flows explain FASTag heavy-truck counts at toll plazas?

Rupees (DGCI&S FY 2023-24 road state x state table) and vehicles (IHMCL FASTag monthly
counts, FY 2023-24, classes 3-axle + 4-6 axle + oversize) are independent sources in
different units. If PRAVAH's state flows are right, routing them past plazas should
predict where heavy trucks are counted.

Model per plaza p (state level, coarse):
    c_p = a * sum_{state pairs (s,t) whose centroid line passes near p} T_st
        + b * D_s(p) / n_s(p)                     (intra-state flow spread over the state's plazas)
a, b >= 0 fitted on 70% of plazas; scored on the held-out 30% (log correlation, CPC).
Compared flow structures, all with the same state totals: published table, gravity,
independence. This is a volume/consistency check, not a district accuracy claim (ADR-0013).

Run: uv run python -m pravah.experiments.plaza_crosscheck
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ..models.district_ipf import cpc
from ..paths import DERIVED, OUTPUTS
from ..synth.generator import haversine_km
from ..synth.zones import load as load_zones
from ..zones import DGCIS_TO_GB, distance_matrix, state_centroids
from .ledger_audit import norm, year
from .road_backtest import ipf2, matrix

HEAVY = ["axle3_cnt", "axle4_6_cnt", "osv_cnt"]


def plaza_counts():
    p = pd.read_csv(DERIVED / "ihmcl_plaza_month_panel_clean.csv")
    g = pd.read_csv(DERIVED / "ihmcl_plaza_geocoded.csv").drop_duplicates("plaza_name")
    fy = p[((p.year == 2023) & (p.month >= 4)) | ((p.year == 2024) & (p.month <= 3))].copy()
    fy["heavy"] = fy[HEAVY].sum(1)
    fy["two_axle"] = fy["bus_truck2_cnt"]
    c = fy.groupby("plaza_name")[["heavy", "two_axle", "total_cnt"]].mean()
    c["months"] = fy.groupby("plaza_name").size()
    c = c.join(g.set_index("plaza_name")[["lat", "lon"]], how="inner").dropna()
    return c[(c.months >= 6) & (c.heavy > 0)]


def main(detour=0.10, slack_km=40.0, seed=0):
    keymap = {norm(k): k for k in DGCIS_TO_GB}
    _, m24 = year("2023-24")
    states = sorted(set(m24.orig) & set(keymap))
    n = len(states)
    off = ~np.eye(n, dtype=bool)
    T = matrix(m24, states)
    Tinter, D = T * off, np.diag(T).copy()

    # plaza -> state via nearest district centroid
    pc = plaza_counts()
    z = load_zones()
    gz = haversine_km(np.r_[pc.lon.values, z.lon.values], np.r_[pc.lat.values, z.lat.values])[:len(pc), len(pc):]
    gb2dg = {v: norm(k) for k, v in DGCIS_TO_GB.items()}
    pc["state"] = [gb2dg.get(z.state.values[i]) for i in gz.argmin(1)]
    pc = pc[pc.state.isin(states)].copy()
    P = len(pc)

    # crossing incidence at state-centroid level
    cents = state_centroids()
    lon = np.array([cents[DGCIS_TO_GB[keymap[s]]][0] for s in states])
    lat = np.array([cents[DGCIS_TO_GB[keymap[s]]][1] for s in states])
    gss = haversine_km(lon, lat)
    gsp = haversine_km(np.r_[lon, pc.lon.values], np.r_[lat, pc.lat.values])[:n, n:]   # [S, P]
    inc = (gsp[:, None, :] + gsp[None, :, :]) <= ((1 + detour) * gss + slack_km)[:, :, None]
    inc &= off[:, :, None]
    sidx = np.array([states.index(s) for s in pc.state])
    n_in_state = np.bincount(sidx, minlength=n)

    # competing flow structures with identical state totals
    d = distance_matrix([keymap[s] for s in states])
    r, c = Tinter.sum(1), Tinter.sum(0)
    tl = (Tinter * d).sum() / Tinter.sum()
    best = min(np.geomspace(1e-4, 1e-2, 60), key=lambda b: abs((ipf2(np.exp(-b * d) * off, r, c, 300) * d).sum() / Tinter.sum() - tl))
    flows = {"published_DGCIS": Tinter, "gravity_same_totals": ipf2(np.exp(-best * d) * off, r, c),
             "independence_same_totals": ipf2(np.outer(r, c) * off, r, c)}

    rng = np.random.default_rng(seed)
    test = rng.random(P) < 0.3
    rows = []
    for cls in ("heavy", "two_axle"):
        y = pc[cls].values
        for nm, F in flows.items():
            through = np.einsum("st,stp->p", F, inc)
            intra = D[sidx] / np.maximum(n_in_state[sidx], 1)
            A = np.c_[through, intra]
            w = 1 / np.sqrt(y)                                  # roughly Poisson-scaled
            coef, _ = nnls(A[~test] * w[~test, None], y[~test] * w[~test])
            yh = A @ coef
            m = test & (yh > 0)
            st_obs = np.bincount(sidx[test], y[test], n)
            st_hat = np.bincount(sidx[test], yh[test], n)
            ks = st_obs > 0
            rows.append(dict(vehicle_class=cls, flows=nm, plazas=int(P), test_plazas=int(test.sum()),
                             logcorr_test=float(np.corrcoef(np.log(y[m]), np.log(yh[m]))[0, 1]),
                             cpc_test=cpc(yh[test], y[test]),
                             state_logcorr_test=float(np.corrcoef(np.log(st_obs[ks]), np.log(st_hat[ks] + 1))[0, 1]),
                             share_through=float((coef[0] * through[test]).sum() / max(yh[test].sum(), 1e-9))))
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    json.dump(dict(note="FY 2023-24; state-centroid crossing rule (10% + 40 km); 70/30 plaza split; "
                        "volume consistency check only", results=rows),
              open(OUTPUTS / "plaza_crosscheck.json", "w"), indent=1)
    return df


if __name__ == "__main__":
    main()
