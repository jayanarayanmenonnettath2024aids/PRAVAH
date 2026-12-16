"""E18, route assignment on the real road network, checked against FASTag plaza counts.

The fourth step of a freight model (which route) on the OSM national road graph
(`pravah.data.road_network`). FY 2023-24 road flows between states (DGCI&S value table)
are split to districts by population (Kontur 2023), intra-state flows with a travel-time
decay, then loaded all-or-nothing on fastest truck paths. Each located toll plaza
(`ihmcl_plaza_geocoded.csv`) reads the two-way load on its nearest edge (within 2 km).

Check: on held-out plazas, does the routed load explain heavy-truck counts (3+ axles,
FY 2023-24 monthly mean)? Compared flow structures, all with identical state totals:
published DGCI&S table, gravity, independence; plus the earlier straight-line rule (E10b).
This tests consistency of volumes and paths, not district accuracy (ADR-0013).

Run: uv run python -m pravah.experiments.road_assignment
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.sparse import coo_matrix, csr_matrix, identity
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ..models.district_ipf import cpc
from ..paths import DERIVED, OUTPUTS
from ..zones import DGCIS_TO_GB, distance_matrix
from .ledger_audit import norm, year
from .plaza_crosscheck import plaza_counts
from .road_backtest import ipf2, matrix


def graph():
    nodes = pd.read_parquet(DERIVED / "road_nodes.parquet")
    e = pd.read_parquet(DERIVED / "road_edges.parquet")
    e["a"], e["b"] = np.minimum(e.u, e.v), np.maximum(e.u, e.v)
    e = e.sort_values("hr").drop_duplicates(["a", "b"]).reset_index(drop=True)   # one edge per vertex pair
    n = len(nodes)
    G = coo_matrix((np.r_[e.hr, e.hr], (np.r_[e.a, e.b], np.r_[e.b, e.a])), shape=(n, n)).tocsr()
    E = csr_matrix((np.r_[e.index, e.index] + 1, (np.r_[e.a, e.b], np.r_[e.b, e.a])), shape=(n, n))
    return nodes, e, G, E


def state_flows():
    keymap = {norm(k): k for k in DGCIS_TO_GB}
    _, m24 = year("2023-24")
    states = sorted(set(m24.orig) & set(keymap))
    n = len(states)
    off = ~np.eye(n, dtype=bool)
    T = matrix(m24, states)
    Tin, Dg = T * off, np.diag(T).copy()
    d = distance_matrix([keymap[s] for s in states])
    r, c = Tin.sum(1), Tin.sum(0)
    tl = (Tin * d).sum() / Tin.sum()
    best = min(np.geomspace(1e-4, 1e-2, 60), key=lambda b: abs((ipf2(np.exp(-b * d) * off, r, c, 300) * d).sum() / Tin.sum() - tl))
    flows = {"published_DGCIS": Tin, "gravity_same_totals": ipf2(np.exp(-best * d) * off, r, c),
             "independence_same_totals": ipf2(np.outer(r, c) * off, r, c)}
    gb = [DGCIS_TO_GB[keymap[s]] for s in states]
    return gb, flows, Dg


def district_od(gb, F, Dg, z, pop, hr, tau=6.0):
    """Split a state x state matrix (and intra-state totals) to districts by population."""
    sidx = np.array([gb.index(s) if s in gb else -1 for s in z.state])
    ok = sidx >= 0
    w = np.where(ok, pop, 0.0)
    tot = np.bincount(sidx[ok], weights=w[ok], minlength=len(gb))
    a = np.where(ok, w / np.where(tot[np.maximum(sidx, 0)] > 0, tot[np.maximum(sidx, 0)], 1), 0)
    OD = np.zeros((len(z), len(z)))
    S = np.where(ok, sidx, 0)
    OD[np.ix_(ok, ok)] = F[np.ix_(S[ok], S[ok])] * np.outer(a[ok], a[ok])
    for s in range(len(gb)):                       # intra-state: population x travel-time decay
        m = np.flatnonzero(sidx == s)
        if len(m) > 1 and Dg[s] > 0:
            seed = np.outer(a[m], a[m]) * np.exp(-hr[np.ix_(m, m)] / tau)
            np.fill_diagonal(seed, 0)
            if seed.sum() > 0:
                OD[np.ix_(m, m)] = Dg[s] * seed / seed.sum()
    return OD


def assign(ODs, snap, G, E, n_edges):
    """All-or-nothing on fastest paths for several OD matrices at once (one tree per origin)."""
    K = len(ODs)
    load = np.zeros((K, n_edges))
    n = G.shape[0]
    I = identity(n, format="csc")
    active = np.flatnonzero(sum(od.sum(1) for od in ODs) > 0)
    for o in active:
        _, pred = dijkstra(G, indices=snap[o], return_predecessors=True)
        B = np.stack([np.bincount(snap, weights=od[o], minlength=n) for od in ODs], axis=1)
        B[snap[o]] = 0
        v = np.flatnonzero(pred >= 0)
        M = csr_matrix((np.ones(len(v)), (pred[v], v)), shape=(n, n))   # x = b + M x (flow passes up the tree)
        X = spsolve(I - M.tocsc(), B)
        X = X.reshape(n, K)
        eid = np.asarray(E[v, pred[v]]).ravel() - 1
        for k in range(K):
            np.add.at(load[k], eid, X[v, k])
    return load


def main(seed=0, max_snap_km=2.0):
    t0 = time.time()
    nodes, e, G, E = graph()
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")
    z["did"] = z.district + "|" + z.state
    sn = pd.read_csv(DERIVED / "district_snap.csv").set_index("did").loc[z.did]
    snap = sn.vid.values
    island = sn.snap_km.values > 200          # Andaman & Nicobar, Lakshadweep: no road link, excluded
    hr = np.load(DERIVED / "district_road_hr.npy")
    pop = pd.read_csv(DERIVED / "district_covariates.csv").set_index("did").loc[z.did, "pop"].values
    gb, flows, Dg = state_flows()
    pc = plaza_counts()
    lat0 = np.cos(np.radians(22))
    mid = np.c_[(nodes.lon.values[e.a] + nodes.lon.values[e.b]) / 2 * lat0, (nodes.lat.values[e.a] + nodes.lat.values[e.b]) / 2]
    dd, pe = cKDTree(mid).query(np.c_[pc.lon.values * lat0, pc.lat.values])
    near = dd * 111.2 <= max_snap_km
    pc, pe = pc[near], pe[near]
    y = pc["heavy"].values
    test = np.random.default_rng(seed).random(len(pc)) < 0.3
    rows = []
    names = list(flows)
    ODs = []
    for nm in names:
        od = district_od(gb, flows[nm], Dg, z, pop, hr)
        od[island, :] = 0
        od[:, island] = 0
        ODs.append(od)
    loads = assign(ODs, snap, G, E, len(e))
    np.save(DERIVED / "road_edge_load_fy2324.npy", loads[names.index("published_DGCIS")])
    for nm, load in zip(names, loads):
        L = load[pe]
        A = np.c_[L, np.ones_like(L)]
        coef, _ = nnls(A[~test], y[~test])
        yh = A @ coef
        m = test & (L > 0)
        rows.append(dict(flows=nm, plazas=int(len(pc)), test_plazas=int(test.sum()),
                         plazas_with_load=int((L > 0).sum()),
                         positive_load_test=int(m.sum()),
                         wape_test=float(np.abs(yh[test]-y[test]).sum()/y[test].sum()),
                         mean_baseline_cpc=float(cpc(np.full(test.sum(), y[~test].mean()),y[test])),
                         logcorr_test=round(float(np.corrcoef(np.log(y[m]), np.log(L[m]))[0, 1]), 4),
                         cpc_test=round(float(cpc(yh[test], y[test])), 4),
                         share_from_load=round(float((coef[0] * L[test]).sum() / max(yh[test].sum(), 1e-9)), 4)))
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    out = {"note": "FY 2023-24 road value; districts by population; all-or-nothing fastest truck path on OSM motorway/trunk/primary; plazas within 2 km of an edge; 70/30 split",
           "results": rows, "calibration": "equal-weight NNLS, positive loads only for log correlation, all test plazas for CPC",
           "seconds": round(time.time() - t0)}
    (OUTPUTS / "road_assignment.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
