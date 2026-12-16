"""E18b, attempt to improve the held-out plaza fit of E18 (route assignment vs FASTag heavy trucks).

A NEW experiment. It does not change E18, its gate, or any frozen output. It reuses E18's
graph, flows, district split, plaza snapping and 70/30 split, and writes only
outputs/plaza_improvement.json.

Variants (all use the published DGCI&S FY 2023-24 road table, as in E18's headline row)
  V0  baseline          all-or-nothing fastest path, one load per edge (reproduces E18)
  V1  route spread      stochastic assignment: edge times x lognormal(0, sigma), D draws,
                        loads averaged; spreads flow over near-equal routes (a probit
                        stand-in for logit k-shortest paths, cheaper on a 385k-edge graph)
  V2  regional value density
                        load split by origin region (6 regions); NNLS fits one
                        trucks-per-rupee coefficient per region on training plazas, so
                        regions shipping bulky low-value goods can carry more trucks per rupee
  V3  V1 + V2
  T   truck-class target: heavy (3+ axle) + 2-axle trucks instead of heavy only, for V0..V3

Spatial check, added after the first results: hold out all plazas in one region at a time
(plaza region = region of the nearest district), fit on the rest. Random splits let a
regional coefficient learn from neighbours of the test plazas; this check does not.

Acceptance rule, fixed before running: a variant is adopted only if, averaged over five
random 70/30 splits (seeds 0-4), held-out log correlation rises by at least 0.03 over V0
AND held-out CPC does not fall. Results are reported whatever they show.

Run: python -m pravah.experiments.plaza_improvement
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from ..paths import DERIVED, OUTPUTS
from .plaza_crosscheck import plaza_counts
from .road_assignment import assign, district_od, graph, state_flows

REGIONS = {
    "North": ["Chandigarh", "Delhi", "Haryana", "Himachal Pradesh", "Jammu & Kashmir", "Punjab",
              "Rajasthan", "Uttarakhand", "Uttar Pradesh"],
    "East": ["Bihar", "Jharkhand", "Odisha", "West Bengal", "Sikkim"],
    "Northeast": ["Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura"],
    "Central": ["Chhattisgarh", "Madhya Pradesh"],
    "West": ["Goa", "Gujarat", "Maharashtra"],
    "South": ["Andhra Pradesh", "Karnataka", "Kerala", "Puducherry", "Tamil Nadu", "Telangana"],
}
SEEDS = range(5)
CACHE = DERIVED / "_plaza_improvement_cache"


def cpc(a, b):
    return float(2 * np.minimum(a, b).sum() / max(a.sum() + b.sum(), 1e-12))


def setup():
    nodes, e, G, E = graph()
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")
    z["did"] = z.district + "|" + z.state
    sn = pd.read_csv(DERIVED / "district_snap.csv").set_index("did").loc[z.did]
    snap, island = sn.vid.values, sn.snap_km.values > 200
    hr = np.load(DERIVED / "district_road_hr.npy")
    pop = pd.read_csv(DERIVED / "district_covariates.csv").set_index("did").loc[z.did, "pop"].values
    gb, flows, Dg = state_flows()
    od = district_od(gb, flows["published_DGCIS"], Dg, z, pop, hr)
    od[island, :] = 0
    od[:, island] = 0
    reg_of_state = {s: r for r, ss in REGIONS.items() for s in ss}
    dreg = np.array([reg_of_state.get(s, "") for s in z.state])
    comps = [od * (dreg == r)[:, None] for r in REGIONS]          # split by origin region
    assert np.isclose(sum(c.sum() for c in comps), od.sum(), rtol=1e-9), "region split must keep all flow"
    pc = plaza_counts()
    lat0 = np.cos(np.radians(22))
    mid = np.c_[(nodes.lon.values[e.a] + nodes.lon.values[e.b]) / 2 * lat0,
                (nodes.lat.values[e.a] + nodes.lat.values[e.b]) / 2]
    dd, pe = cKDTree(mid).query(np.c_[pc.lon.values * lat0, pc.lat.values])
    near = dd * 111.2 <= 2.0
    return e, G, E, snap, comps, pc[near], pe[near]


def loads(e, G, E, snap, comps, sigma, draws, seed=11):
    """Edge loads per region component: (6, n_edges). sigma=0 is all-or-nothing."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"load_s{sigma}_d{draws}.npy"
    if f.exists():
        return np.load(f)
    if sigma == 0:
        out = assign(comps, snap, G, E, len(e))
    else:
        rng = np.random.default_rng(seed)
        Gc = G.tocoo()
        out = 0
        for d in range(draws):
            t0 = time.time()
            noise = np.exp(rng.normal(0, sigma, len(e)))
            eid = np.asarray(E[Gc.row, Gc.col]).ravel() - 1        # same noise both directions
            Gd = coo_matrix((Gc.data * noise[eid], (Gc.row, Gc.col)), shape=G.shape).tocsr()
            out = out + assign(comps, snap, Gd, E, len(e)) / draws
            print(f"  sigma={sigma} draw {d + 1}/{draws} {time.time() - t0:.0f}s", flush=True)
    np.save(f, out)
    return out


def evaluate(Lr, y, regional, seed):
    """Fit on 70% of plazas, score on the held-out 30% (same split rule as E18)."""
    test = np.random.default_rng(seed).random(len(y)) < 0.3
    A = np.c_[Lr.T, np.ones(len(y))] if regional else np.c_[Lr.sum(0), np.ones(len(y))]
    coef, _ = nnls(A[~test], y[~test])
    load_part = A[:, :-1] @ coef[:-1] if regional else A[:, 0]
    yh = A @ coef
    m = test & (load_part > 0)
    return dict(logcorr=float(np.corrcoef(np.log(y[m]), np.log(load_part[m]))[0, 1]),
                cpc=cpc(yh[test], y[test]),
                wape=float(np.abs(yh[test] - y[test]).sum() / y[test].sum()),
                positive_load_test=int(m.sum()), test=int(test.sum()))


def spatial_check(L, pc, regional):
    """Leave-one-region-out over plazas (regions with >= 15 plazas)."""
    from ..paths import DERIVED as D
    z = pd.read_csv(D / "district_zones_v0.csv")
    lat0 = np.cos(np.radians(22))
    _, i = cKDTree(np.c_[z.lon * lat0, z.lat]).query(np.c_[pc.lon * lat0, pc.lat])
    reg_of = {s: r for r, ss in REGIONS.items() for s in ss}
    preg = np.array([reg_of.get(s, "?") for s in z.state.values[i]])
    y, Ls = pc["heavy"].values, L.sum(0)
    rows = []
    for r in REGIONS:
        test = preg == r
        if test.sum() < 15:
            continue
        A = np.c_[L.T, np.ones(len(y))] if regional else np.c_[Ls, np.ones(len(y))]
        c, _ = nnls(A[~test], y[~test])
        lp = A[:, :-1] @ c[:-1]
        m = test & (lp > 0) & (Ls > 0)
        rows.append(dict(region=r, plazas=int(test.sum()), positive_load=int(m.sum()),
                         logcorr=round(float(np.corrcoef(np.log(y[m]), np.log(lp[m]))[0, 1]), 4),
                         cpc=round(cpc((lp + c[-1])[test], y[test]), 4)))
    return dict(by_region=rows, mean_logcorr=round(float(np.mean([r["logcorr"] for r in rows])), 4),
                mean_cpc=round(float(np.mean([r["cpc"] for r in rows])), 4))


def main(sigmas=(0.3,), draws=4):
    t0 = time.time()
    e, G, E, snap, comps, pc, pe = setup()
    print(f"setup {time.time() - t0:.0f}s, plazas {len(pc)}", flush=True)
    L = {0.0: loads(e, G, E, snap, comps, 0, 1)}
    for s in sigmas:
        L[s] = loads(e, G, E, snap, comps, s, draws)
    targets = {"heavy": pc["heavy"].values, "heavy_plus_2axle": (pc["heavy"] + pc["two_axle"]).values}
    rows = []
    for tname, y in targets.items():
        for s, load in L.items():
            for regional in (False, True):
                per = [evaluate(load[:, pe], y, regional, sd) for sd in SEEDS]
                name = ("V0 baseline" if s == 0 else f"V1 spread sigma={s}") if not regional else \
                       ("V2 regional" if s == 0 else f"V3 spread sigma={s} + regional")
                rows.append(dict(target=tname, variant=name, sigma=s, regional=regional,
                                 seed0=per[0],
                                 mean_logcorr=round(float(np.mean([p["logcorr"] for p in per])), 4),
                                 sd_logcorr=round(float(np.std([p["logcorr"] for p in per])), 4),
                                 mean_cpc=round(float(np.mean([p["cpc"] for p in per])), 4),
                                 mean_wape=round(float(np.mean([p["wape"] for p in per])), 4)))
                print(rows[-1]["target"], rows[-1]["variant"], rows[-1]["mean_logcorr"], rows[-1]["mean_cpc"], flush=True)
    for r in rows:
        if r["target"] == "heavy":
            r["spatial_leave_one_region_out"] = spatial_check(L[r["sigma"]][:, pe], pc, r["regional"])
    base = {r["target"]: r for r in rows if r["variant"] == "V0 baseline"}
    for r in rows:
        b = base["heavy"]                         # always judged against the E18 definition
        r["delta_logcorr_vs_E18"] = round(r["mean_logcorr"] - b["mean_logcorr"], 4)
        r["delta_cpc_vs_E18"] = round(r["mean_cpc"] - b["mean_cpc"], 4)
        r["passes_rule"] = bool(r["delta_logcorr_vs_E18"] >= 0.03 and r["delta_cpc_vs_E18"] >= 0)
    out = {"label": "REAL (held-out plazas, FY 2023-24)",
           "rule": "adopt only if mean held-out log correlation over seeds 0-4 rises >= 0.03 vs V0 heavy AND mean CPC does not fall",
           "draws": draws, "sigmas": list(sigmas), "regions": REGIONS, "results": rows,
           "e18_reproduced_seed0_logcorr": round(base["heavy"]["seed0"]["logcorr"], 4),
           "seconds": round(time.time() - t0)}
    (OUTPUTS / "plaza_improvement.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(draws=int(sys.argv[1]) if len(sys.argv) > 1 else 6)
