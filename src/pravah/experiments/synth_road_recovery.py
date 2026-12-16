"""Known-truth district recovery test (Bench B-synthetic, ADR-0015).

Question: from state-level published tables plus noisy district covariates, how
well can each estimator recover district x district x commodity flows, and does
that depend on the true deterrence family?

Estimators (all reconciled exactly to the published state tables by grouped IPF):
  D0 share split   : seed = P_hat * A_hat (no distance)
  D1 gravity fixed : seed = P_hat * A_hat * exp(-d / 400 km)
  D2 gravity calib : as D1 with one length scale L chosen by fit to the inter-state
                     pair table T before T is imposed (calibration on published data)
  D3 oracle shape  : seed = P_hat * A_hat * true f  (upper bound for any learned
                     deterrence, e.g. E6; still limited by covariate noise)
  D4 oracle masses : seed = P * A * exp(-d / L*) with true masses (bound for better covariates)

Run: uv run python -m pravah.experiments.synth_road_recovery [n_seeds]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pravah.models.district_ipf import cpc, make_ipf
from pravah.synth import generator as G
from pravah.synth.zones import load

OUT = Path(__file__).resolve().parents[3] / "outputs"
LS = [100.0, 200.0, 300.0, 450.0, 650.0, 900.0, 1300.0, 2000.0]


def main(n_seeds: int = 3, K: int = 20, cov_noise: float = 0.6, tag: str = ""):
    z = load()
    states = sorted(z.state.unique())
    sidx = z.state.map({s: i for i, s in enumerate(states)}).values
    nS = len(states)
    d = G.road_distance(z)
    dj = jnp.asarray(d)[:, :, None]
    ipf = make_ipf(sidx, nS)
    ipf_noT = make_ipf(sidx, nS, use_T=False)
    S = np.eye(nS)[sidx]
    inter = (sidx[:, None] != sidx[None, :])
    rows = []
    for fam in G.FAMILIES:
        for s in range(n_seeds):
            t0 = time.perf_counter()
            w = G.draw_world(1000 * (G.FAMILIES.index(fam) + 1) + s, fam, d, sidx, nS, K=K, cov_noise=cov_noise)
            o = {k: jnp.asarray(v, jnp.float32) for k, v in w.obs.items()}
            base = jnp.asarray(w.P_hat[:, None, :] * w.A_hat[None, :, :], jnp.float32)
            base = base / base.mean()

            def run(seed):
                return np.asarray(ipf(seed, o["T"], o["O"], o["I"], o["D"]), np.float64)

            # D2: choose L by fit of the seed (reconciled to O, I only) to the pair table T
            best = None
            for L in LS:
                # fit of the seed to the published pair table before T is imposed
                Xo = np.asarray(ipf_noT(base * jnp.exp(-dj / L), o["T"], o["O"], o["I"], o["D"]))
                Th = S.T @ (Xo * inter[:, :, None]).sum(2) @ S
                sc = cpc(Th, w.obs["T"])
                if best is None or sc > best[0]:
                    best = (sc, L)
            best = (best[0], best[1], run(base * jnp.exp(-dj / best[1])))
            truth = w.X
            ftrue = G.deterrence(fam, jnp.asarray(d), jax.random.split(jax.random.PRNGKey(1000 * (G.FAMILIES.index(fam) + 1) + s), 10)[7], K)
            ests = {
                "D0_share": run(base),
                "D1_grav400": run(base * jnp.exp(-dj / 400.0)),
                "D2_grav_calib": best[2],
                "D3_oracle_shape": run(base * ftrue),
                "D4_oracle_mass": run(jnp.asarray(w.P[:, None, :] * w.A[None, :, :] / (w.P.mean() * w.A.mean()), jnp.float32) * jnp.exp(-dj / best[1])),
            }
            # reconciliation check: published inter-state pair table reproduced?
            Xc = ests["D1_grav400"]
            Th = S.T @ (Xc * inter[:, :, None]).sum(2) @ S
            m = w.obs["T"] > w.obs["T"].sum() * 1e-6
            rel_T = float(np.max(np.abs(Th[m] / w.obs["T"][m] - 1)))
            Dh = np.einsum("is,ik->sk", S, (Xc * ~inter[:, :, None]).sum(1))
            md = w.obs["D"] > 0
            rel_D = float(np.max(np.abs(Dh[md] / w.obs["D"][md] - 1)))
            for name, X in ests.items():
                rows.append(dict(
                    family=fam, seed=s, estimator=name,
                    cpc_cell_inter=cpc(X * inter[:, :, None], truth * inter[:, :, None]),
                    cpc_pair_inter=cpc((X * inter[:, :, None]).sum(2), (truth * inter[:, :, None]).sum(2)),
                    cpc_cell_intra=cpc(X * ~inter[:, :, None], truth * ~inter[:, :, None]),
                    cpc_cell_all=cpc(X, truth),
                    L_calib=best[1] if name == "D2_grav_calib" else None,
                    max_rel_err_T=rel_T, max_rel_err_D=rel_D,
                ))
            print(f"{fam:7s} seed {s}  {time.perf_counter() - t0:5.1f}s  " +
                  "  ".join(f"{r['estimator']}={r['cpc_cell_all']:.3f}" for r in rows[-5:]), flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"synth_road_recovery{tag}.csv", index=False)
    summ = df.groupby(["estimator", "family"])[["cpc_cell_all", "cpc_cell_inter", "cpc_pair_inter", "cpc_cell_intra"]].mean().round(3)
    overall = df.groupby("estimator")[["cpc_cell_all", "cpc_cell_inter", "cpc_pair_inter", "cpc_cell_intra"]].agg(["mean", "min"]).round(3)
    print(summ.to_string())
    print(overall.to_string())
    json.dump(dict(
        note=f"v0 synthetic known-truth test; one mode, synthetic masses, covariate noise sd {cov_noise} (log), margin noise sd 0.05",
        districts=int(len(z)), states=nS, commodities=K, seeds_per_family=n_seeds,
        by_family=json.loads(summ.reset_index().to_json(orient="records")),
    ), open(OUT / f"synth_road_recovery{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    cn = float(a[1]) if len(a) > 1 else 0.6
    main(int(a[0]) if a else 3, cov_noise=cn, tag="" if cn == 0.6 else f"_cov{cn}")
