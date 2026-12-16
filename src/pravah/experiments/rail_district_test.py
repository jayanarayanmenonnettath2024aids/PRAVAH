"""E17, REAL district test: split state rail flows into district flows, score against stations.

Truth. DGCI&S Table VII (FY 2024-25) gives station-to-station rail tonnes by ITC-HS chapter.
Stations and sidings are placed in districts by `pravah.data.rail_geo` (see rail_district_atlas.json for paired coverage);
flows with both ends placed are summed to a real district x district x commodity table.

Task. Given only the state x state x commodity totals of that table (what DGCI&S publishes
as Table V) plus open district covariates (`pravah.data.district_covariates`), estimate the
district table. Methods:
  uniform       every district in a state gets an equal share
  population    shares proportional to Kontur 2023 population (the usual default)
  rail_access   shares proportional to rail stations in the district (OSM + datameet)
  learned       commodity-specific log-linear shares on all covariates, plus a distance
                decay inside each state pair; fitted on training states only
  mixture       commodity-specific mix of covariate shares (e.g. coal arriving: 46% by coal
                power capacity, 25% by OSM spurs), weights fitted by EM on training states
  tabpfn        (off by default; tried 11 Dec, OD CPC 0.104 < mixture 0.123, outputs/rail_district_test_tabpfn.json)
                TabPFN-2 (tabular transformer, Prior Labs, Apache-2.0 + attribution) predicts each
                district's share of its state's tonnes from the same covariates + commodity group;
                one pooled model per fold for origins, one for destinations
  oracle        true district totals (unknowable): the ceiling for this pairing rule
Historical experiments before the stricter split and facility review. Tried and dropped: doubly constrained Furness with strong distance decay (coal does not go to
the nearest plant), an average of learned and mixture shares (no gain), and picking learned or
mixture per commodity by training fit (picks learned, which overfits: 0.163 < 0.171); 12 Dec:
the same pick by inner CV over training states (0.164: too few states, ores fold flips), and
stacking out-of-fold learned shares as one more mixture component (0.173, inside the +-0.005
gate noise), with and without BPS port tonnes (0.171). Method side is saturated; the gap to the
oracle (0.47) is district totals, i.e. data. Data added 12 Dec (pravah.data.osm_mine_areas):
OSM mine footprint km2 by resource, OSM coal power plants with MW (fresher than GPPD 2019) and
GPPD coal generation: mixture 0.171 -> 0.175, better on all 5 fold splits (`--seeds`). Then CEA daily
coal receipts per plant, FY 2024-25 days (pravah.data.cea_coal): 0.175 -> 0.178, better on 5/5. Then OSM
steel and cement works footprint km2 (integrated plants: Vizag, Bellary, Bokaro, Bhilai...): 0.178 -> 0.183
on 5/5 (steel group 0.10 -> 0.21). Port coal/ore loading tonnes tried with it: 2/5, dropped. Then rail ICD operator counts per
district from the JNPA ICD code list (pravah.data.rail_icds): 0.1831 -> 0.1841 mean, 5/5 (containers 0.05 -> 0.06).
OSM name matches for ICDs, FCI godowns and fertilizer plants (pravah.data.osm_named_sites): 1/5, dropped.
Scoring. 5-fold cross-validation over origin states: a method is fitted on 4/5 of states and
scored only on district flows leaving the held-out states (CPC, and CPC of district
origin totals). No district truth from a held-out state is ever used to fit it.

Run: uv run python -m pravah.experiments.rail_district_test
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..paths import DERIVED, OUTPUTS
from ..data.siding_review import mapping
from ..synth.generator import haversine_km

GROUPS = {
    "fuels_coal": ["MINERAL FUELS"],
    "stone_cement": ["SALT; SULPHUR", "ARTICLES OF STONE"],
    "ores": ["ORES, SLAG"],
    "containers": ["RAILWAY/TRAMWAY"],
    "fertilizers": ["FERTILIZERS"],
    "cereals": ["CEREALS"],
    "steel": ["IRON & STEEL", "ARTICLES OF IRON"],
}
FEATS = ["pop", "rail_stations", "goods_yards", "coal_mw", "gas_mw", "mines", "industry", "ports", "town_pop", "area_km2",
         "osm_sidings", "osm_spurs", "osm_yards", "osm_quarries", "osm_works", "osm_industrial_areas",
         "osm_coal_mines", "osm_iron_ore_mines", "osm_limestone_mines",
         "osm_quarry_km2", "osm_coal_km2", "osm_iron_ore_km2", "osm_limestone_km2", "coal_gwh", "osm_coal_plant_mw", "cea_rail_coal_in", "cea_coal_in", "osm_steel_works_km2", "osm_cement_works_km2", "icd_operators",
         "osm_cement_sites", "osm_steel_sites", "osm_fertilizer_sites", "osm_aluminium_sites"]


def group_of(ch: str) -> str:
    return next((g for g, keys in GROUPS.items() if any(ch.startswith(k) for k in keys)), "other")


def load(original=False):
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")
    z["did"] = z.district + "|" + z.state
    cov = pd.read_csv(DERIVED / "district_covariates.csv").set_index("did").loc[z.did]
    geo = mapping(original)
    od = pd.read_parquet(DERIVED / "rail_station_od_fy2425.parquet")
    od["o"] = geo.reindex(list(zip(od.from_code, od.from_state))).values
    od["d"] = geo.reindex(list(zip(od.to_code, od.to_state))).values
    located = od.o.notna() & od.d.notna()
    od["g"] = od.chapter.map(group_of)
    idx = {d: i for i, d in enumerate(z.did)}
    gl = list(GROUPS) + ["other"]
    N, G = len(z), len(gl)
    T = np.zeros((G, N, N))
    sub = od[located]
    np.add.at(T, (sub.g.map(gl.index).values, sub.o.map(idx).values, sub.d.map(idx).values), sub.tonnes.values)
    states = sorted(z.state.unique())
    sid = z.state.map(states.index).values
    P = np.eye(len(states))[sid]                     # N x S one-hot
    D = haversine_km(z.lon.values, z.lat.values)
    if missing := set(FEATS) - set(cov.columns):
        raise ValueError(f"Missing district features: {sorted(missing)}")
    feats = FEATS
    if not np.isfinite(cov[feats].values).all() or (cov[feats] < 0).any().any():
        raise ValueError("Invalid district feature values")
    X = np.log1p(cov[feats].values)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    info = {"od_tonnes_total": float(od.tonnes.sum()), "located_both_ends_share": float(sub.tonnes.sum() / od.tonnes.sum()),
            "districts": N, "states": len(states), "groups": gl, "features": feats}
    return z, T, P, sid, D, X, cov, gl, info


def shares(w, sid, S):
    """Normalise positive weights to sum to 1 within each state."""
    tot = np.bincount(sid, weights=w, minlength=S)
    return w / np.where(tot[sid] > 0, tot[sid], 1)


def disaggregate(T, a, b, P, D, gamma):
    """T-hat[d,e] = S[s,t] * a[d] b[e] exp(-gamma D) / block sum."""
    S_tot = P.T @ T @ P
    seed = a[:, None] * b[None, :] * np.exp(-gamma * D / 100.0)
    blk = P.T @ seed @ P
    scale = np.divide(S_tot, blk, out=np.zeros_like(S_tot), where=blk > 0)
    return seed * (P @ scale @ P.T)


def cpc(a, b):
    return 2 * np.minimum(a, b).sum() / (a.sum() + b.sum())


def fit_beta(y, X, sid, rows, lam=0.3):
    """Multinomial-within-state log-linear shares; y = district totals, rows = training districts."""
    S = sid.max() + 1

    def f(beta):
        eta = X @ beta
        m = eta.max()
        e = np.exp(eta - m)
        tot = np.bincount(sid[rows], weights=e[rows], minlength=S)
        logp = (eta - m) - np.log(np.where(tot[sid] > 0, tot[sid], 1))
        val = -(y[rows] * logp[rows]).sum() / max(y[rows].sum(), 1) + lam * beta @ beta / len(beta)
        p = np.exp(logp)
        ys = np.bincount(sid[rows], weights=y[rows], minlength=S)
        grad = -(X[rows] * (y[rows] - ys[sid[rows]] * p[rows])[:, None]).sum(0) / max(y[rows].sum(), 1) + 2 * lam * beta / len(beta)
        return val, grad
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def fit_mixture(y, comps, rows, iters=300):
    """EM for weights w on the simplex: share(d) = sum_j w_j comp_j(d) (comp_j = feature share in state)."""
    C = comps[rows]
    yy = y[rows]
    w = np.full(C.shape[1], 1.0 / C.shape[1])
    for _ in range(iters):
        mix = C @ w
        r = C * w / np.where(mix[:, None] > 0, mix[:, None], 1)
        w = (yy[:, None] * r).sum(0)
        w = w / w.sum() if w.sum() > 0 else np.full_like(w, 1.0 / len(w))
    return w


TABPFN_CKPT = DERIVED.parent / "models" / "tabpfn-v2-regressor.ckpt"


def tabpfn_shares(T, comps, X, sid, S, tr, te, axis):
    """Pooled TabPFN-2 regression of within-state share on covariates; returns (G, N) shares."""
    import torch
    from tabpfn import TabPFNRegressor
    G, N = T.shape[0], T.shape[1]
    tot = T.sum(axis)                                       # (G, N) district totals
    st = np.stack([np.bincount(sid, weights=tot[g], minlength=S) for g in range(G)])
    feat = lambda g: np.column_stack([comps, X, np.tile(np.eye(G)[g], (N, 1))])
    Xtr, ytr = [], []
    for g in range(G):
        ok = tr & (st[g][sid] > 0)
        Xtr.append(feat(g)[ok]); ytr.append(tot[g][ok] / st[g][sid][ok])
    reg = TabPFNRegressor(model_path=str(TABPFN_CKPT), device="mps" if torch.backends.mps.is_available() else "cpu",
                          n_estimators=8, random_state=0, ignore_pretraining_limits=True)
    reg.fit(np.vstack(Xtr), np.concatenate(ytr))
    out = np.zeros((G, N))
    for g in range(G):
        out[g] = shares(np.maximum(reg.predict(feat(g)), 0) + 1e-6, sid, S)
    return out


def training_flows(T, tr):
    """Held-out geography cannot contribute to either training marginal or tuning."""
    return T * tr[:, None] * tr[None, :]


def run(seed=0, folds=5, use_tabpfn=False, original=False, write=True):
    z, T, P, sid, D, X, cov, gl, info = load(original)
    S = P.shape[1]
    rng = np.random.default_rng(seed)
    fold_of_state = rng.permutation(np.arange(S) % folds)
    fold = fold_of_state[sid]
    gammas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    feats = info["features"]
    names = ["uniform", "population", "rail_access", "osm_sidings", "learned", "mixture"] + (["tabpfn"] if use_tabpfn else []) + ["oracle_district_totals"]
    raw = cov[feats].values.astype(float)
    comps = np.column_stack([shares(raw[:, j] + 1e-6, sid, S) for j in range(raw.shape[1])] + [shares(np.ones(len(z)), sid, S)])
    comp_names = feats + ["uniform"]

    pred = {n: np.zeros_like(T) for n in names}
    betas = {}
    for f in range(folds):
        tr, te = fold != f, fold == f
        train = training_flows(T, tr)
        # Standardise on training districts only, separately for every split.
        logged = np.log1p(raw)
        X = (logged - logged[tr].mean(0)) / (logged[tr].std(0) + 1e-9)
        if use_tabpfn:
            A_o = tabpfn_shares(train, comps, X, sid, S, tr, te, axis=2)
            A_d = tabpfn_shares(train, comps, X, sid, S, tr, te, axis=1)
        for g in range(len(gl)):
            Tg = T[g]
            if Tg.sum() == 0:
                continue
            base = {"uniform": np.ones(len(z)), "population": cov["pop"].values + 1,
                    "rail_access": cov["rail_stations"].values + 0.1,
                    "osm_sidings": cov[["osm_sidings", "osm_spurs"]].sum(axis=1).values + 0.1}
            for n, w in base.items():
                a = shares(w, sid, S)
                pred[n][g][te] = disaggregate(Tg, a, a, P, D, 0.0)[te]
            fit = train[g]
            block = np.ix_(tr,tr)
            bo = fit_beta(fit.sum(1), X, sid, np.flatnonzero(tr))
            bd = fit_beta(fit.sum(0), X, sid, np.flatnonzero(tr))
            a, b = shares(np.exp(X @ bo), sid, S), shares(np.exp(X @ bd), sid, S)
            best = max(gammas, key=lambda gm: cpc(disaggregate(fit, a, b, P, D, gm)[block], fit[block]) if fit.sum() else 0)
            pred["learned"][g][te] = disaggregate(Tg, a, b, P, D, best)[te]
            wo = fit_mixture(fit.sum(1), comps, np.flatnonzero(tr))
            wd = fit_mixture(fit.sum(0), comps, np.flatnonzero(tr))
            a, b = comps @ wo, comps @ wd
            best_m = max(gammas, key=lambda gm: cpc(disaggregate(fit, a, b, P, D, gm)[block], fit[block]) if fit.sum() else 0)
            M_mix = disaggregate(Tg, a, b, P, D, best_m)
            pred["mixture"][g][te] = M_mix[te]
            if use_tabpfn:
                a, b = A_o[g], A_d[g]
                best_t = max(gammas, key=lambda gm: cpc(disaggregate(fit, a, b, P, D, gm)[block], fit[block]) if fit.sum() else 0)
                pred["tabpfn"][g][te] = disaggregate(Tg, a, b, P, D, best_t)[te]
            # upper bound: true district totals (unknowable in practice), same distance rule
            ao, bd_ = shares(Tg.sum(1) + 1e-9, sid, S), shares(Tg.sum(0) + 1e-9, sid, S)
            pred["oracle_district_totals"][g][te] = max((disaggregate(Tg, ao, bd_, P, D, gm) for gm in gammas),
                                                        key=lambda M: cpc(M[tr], Tg[tr]))[te]
            betas.setdefault(gl[g], []).append({"fold": f, "gamma_per_100km": best,
                                                "origin": dict(zip(feats, np.round(bo, 3))), "dest": dict(zip(feats, np.round(bd, 3)))})
            betas[gl[g]][-1]["mixture_origin"] = {k: round(float(v), 3) for k, v in zip(comp_names, wo) if v > 0.01}
            betas[gl[g]][-1]["mixture_dest"] = {k: round(float(v), 3) for k, v in zip(comp_names, wd) if v > 0.01}
    if not np.allclose(P.T @ pred["mixture"] @ P, P.T @ T @ P):
        raise ValueError("District allocation violates observed state-pair controls")
    res = {}
    for n in names:
        res[n] = {"cpc_district_od": round(cpc(pred[n], T), 4),
                  "cpc_district_origin_totals": round(cpc(pred[n].sum((0, 2)), T.sum((0, 2))), 4),
                  "cpc_district_dest_totals": round(cpc(pred[n].sum((0, 1)), T.sum((0, 1))), 4),
                  "cpc_by_group": {gl[g]: round(cpc(pred[n][g], T[g]), 4) for g in range(len(gl)) if T[g].sum() > 0}}
    share = {gl[g]: round(float(T[g].sum() / T.sum()), 4) for g in range(len(gl))}
    out = {"info": info, "group_share_of_located_tonnes": share, "results": res, "learned_fits": betas,
           "note": "Fit on training-to-training flows, score held-out origins with mapped-subset state-pair group totals. Oracle uses true district totals."}
    if not write:
        return out
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "rail_district_test.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"info": info, "results": res}, indent=1, default=float))
    return out


def seeds(n=5):
    """Same test over n random state-to-fold splits: how much of a difference is split luck."""
    rows = []
    for sd in range(n):
        r = run(seed=sd, write=False)["results"]
        rows.append({m: r[m]["cpc_district_od"] for m in ("learned", "mixture", "population")})
    mix = [x["mixture"] for x in rows]
    out = {"per_seed": rows, "mixture_mean": round(float(np.mean(mix)), 4), "mixture_min": min(mix), "mixture_max": max(mix)}
    out["original_coverage_seed0"] = run(original=True, write=False)["results"]["mixture"]["cpc_district_od"]
    (OUTPUTS / "rail_district_seeds.json").write_text(json.dumps(out, indent=1))
    run(seed=0)                                   # leave the gated seed-0 file in place
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    seeds() if "--seeds" in sys.argv else run()
