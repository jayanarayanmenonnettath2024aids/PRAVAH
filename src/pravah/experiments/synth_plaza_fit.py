"""D5: fit district masses to toll-plaza counts through the exact state reconciliation.

Mac-sized version of E6 (ADR-0015/0016). Per world, gradient descent in JAX on
    u_i (origin log-mass adjustment), v_j (destination log-mass adjustment)
in   X = IPF_state_tables( base * exp(u_i + v_j) * exp(-d / L) )
to minimise the log error of predicted vs observed plaza truck counts on TRAIN plazas
(scale fitted in closed form, ridge on u, v). The state tables are reproduced exactly
by construction; plaza counts only decide how state totals split across districts.

Honesty devices
  - truth counts use a tighter crossing rule (1% detour + 3 km) than the estimator
    (2% + 5 km): route model misspecified on purpose;
  - plaza counts carry log-normal noise (sd 0.15) and an unknown payload scale;
  - 30% of plazas are held out; we report held-out plaza error AND district CPC, to
    learn whether held-out plaza error (all we can see on real data) tracks district
    accuracy (what we care about).

Run: uv run python -m pravah.experiments.synth_plaza_fit [seeds_per_family] [steps]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from pravah.models.district_ipf import cpc
from pravah.synth import generator as G
from pravah.synth.plazas import incidence, load_plazas
from pravah.synth.zones import load

OUT = Path(__file__).resolve().parents[3] / "outputs"
EPS = 1e-30


def make_fit(sidx, nS, pi, q, n_plz, iters=30):
    S = jnp.asarray(np.eye(nS, dtype=np.float32)[sidx])
    si = jnp.asarray(sidx)
    inter = jnp.asarray(sidx[:, None] != sidx[None, :])[:, :, None]
    pi_j, q_j = jnp.asarray(pi), jnp.asarray(q)

    def ipf(X0, T, O, I, D):
        Xi, Xa = X0 * inter, X0 * (~inter)

        @jax.checkpoint
        def step(Xi, _):
            Th = S.T @ Xi.sum(2) @ S
            Xi = Xi * (T / jnp.maximum(Th, EPS))[si][:, si][:, :, None]
            Oh = jnp.einsum("is,ijk->sk", S, Xi)
            Xi = Xi * (O / jnp.maximum(Oh, EPS))[si][:, None, :]
            Ih = jnp.einsum("js,ijk->sk", S, Xi)
            Xi = Xi * (I / jnp.maximum(Ih, EPS))[si][None, :, :]
            return Xi, None

        Xi, _ = jax.lax.scan(step, Xi, None, length=iters)
        Dh = jnp.einsum("is,ik->sk", S, Xa.sum(1))
        return Xi + Xa * (D / jnp.maximum(Dh, EPS))[si][:, None, :]

    def counts(X):
        flat = X.sum(2).ravel()
        return jax.ops.segment_sum(flat[q_j], pi_j, num_segments=n_plz)

    knots = jnp.log(jnp.array([10.0, 60.0, 200.0, 500.0, 1200.0, 3500.0]))

    def predict(theta, base, obs):
        """theta = (u [n], v [n], logL [K], spline [6]); base carries masses and d."""
        u, v, logL, spl = theta
        mass, dd = base
        logf = -dd[:, :, None] / (450.0 * jnp.exp(logL))[None, None, :] + \
            jnp.interp(jnp.log(jnp.clip(dd, 10.0, 3500.0)), knots, spl)[:, :, None]
        X = ipf(mass * jnp.exp(u[:, None, None] + v[None, :, None] + logf), *obs)
        return X, counts(X)

    def loss(theta, base, obs, logc, w, lam):
        _, ch = predict(theta, base, obs)
        r = jnp.log(ch + 1.0) - logc
        s = (r * w).sum() / w.sum()                     # closed-form log scale
        e = ((r - s) ** 2 * w).sum() / w.sum()
        return e + lam * (jnp.mean(theta[0] ** 2) + jnp.mean(theta[1] ** 2)) + \
            0.01 * (jnp.mean(theta[2] ** 2) + jnp.mean(jnp.diff(theta[3], 2) ** 2))

    vg = jax.jit(jax.value_and_grad(loss))
    pred = jax.jit(predict)
    return vg, pred


def plaza_scores(ch, c, mask):
    """Held-out plaza error after fitting the scale on train plazas only."""
    lr = np.log(c + 1) - np.log(ch + 1)
    s = lr[~mask].mean()
    r = lr[mask] - s
    ch_s = ch[mask] * np.exp(s)
    return float(np.sqrt(np.mean(r ** 2))), cpc(ch_s, c[mask])


def main(n_seeds=2, steps=120, lam=0.05, lr=0.05, K=20, est_route=(0.02, 5.0), families=None, tag="", fit_mass=True):
    z, plz = load(), load_plazas()
    states = sorted(z.state.unique())
    sidx = z.state.map({s: i for i, s in enumerate(states)}).values
    nS, n, P = len(states), len(z), len(plz)
    d = G.road_distance(z)
    dj = jnp.asarray(d)[:, :, None]
    pi_t, q_t = incidence(z, plz, 0.01, 3.0)            # truth routes
    pi_e, q_e = incidence(z, plz, *est_route)           # estimator routes
    vg, pred = make_fit(sidx, nS, pi_e, q_e, P)
    inter = sidx[:, None] != sidx[None, :]
    rows = []
    for fam in (families or G.FAMILIES):
        for s in range(n_seeds):
            t0 = time.perf_counter()
            seed = 1000 * (G.FAMILIES.index(fam) + 1) + s
            w = G.draw_world(seed, fam, d, sidx, nS, K=K)
            rng = np.random.default_rng(seed + 99)
            c_true = np.bincount(pi_t, weights=w.X.sum(2).ravel()[q_t], minlength=P)
            c = c_true / 12.0 * rng.lognormal(0, 0.15, P)          # unknown payload scale + noise
            test = rng.random(P) < 0.3
            obs = tuple(jnp.asarray(w.obs[k], jnp.float32) for k in ("T", "O", "I", "D"))
            mass = jnp.asarray(w.P_hat[:, None, :] * w.A_hat[None, :, :], jnp.float32)
            base = (mass / mass.mean(), jnp.asarray(d))            # starts at D2: exp(-d/450 km)
            logc = jnp.asarray(np.log(c + 1), jnp.float32)
            wtr = jnp.asarray(~test, jnp.float32)
            theta = (jnp.zeros(n), jnp.zeros(n), jnp.zeros(K), jnp.zeros(6))
            m = jax.tree.map(jnp.zeros_like, theta); v2 = jax.tree.map(jnp.zeros_like, theta)
            X0, ch0 = pred(theta, base, obs)
            hist = []
            for t in range(1, steps + 1):                           # Adam
                L, g = vg(theta, base, obs, logc, wtr, lam)
                m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
                v2 = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v2, g)
                theta = jax.tree.map(lambda th, a, b: th - lr * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8), theta, m, v2)
                if not fit_mass:
                    theta = (theta[0] * 0, theta[1] * 0, theta[2], theta[3])
                if t % 20 == 0 or t == steps:
                    X, ch = pred(theta, base, obs)
                    X = np.asarray(X, np.float64)
                    rm, pc = plaza_scores(np.asarray(ch, np.float64), c, test)
                    hist.append(dict(step=t, train_loss=float(L), cpc_all=cpc(X, w.X),
                                     test_plaza_logrmse=rm, test_plaza_cpc=pc))
            X0 = np.asarray(X0, np.float64)
            rm0, pc0 = plaza_scores(np.asarray(ch0, np.float64), c, test)
            X = np.asarray(X, np.float64)
            rmF, pcF = plaza_scores(np.asarray(ch, np.float64), c, test)
            I3 = inter[:, :, None]
            for name, Xe, rm, pc in (("D2_baseline", X0, rm0, pc0), ("D5_plaza_fit" if fit_mass else "D5d_deterrence_only", X, rmF, pcF)):
                rows.append(dict(family=fam, seed=s, estimator=name, cpc_cell_all=cpc(Xe, w.X),
                                 cpc_cell_inter=cpc(Xe * I3, w.X * I3), cpc_pair_all=cpc(Xe.sum(2), w.X.sum(2)),
                                 cpc_cell_intra=cpc(Xe * ~I3, w.X * ~I3),
                                 test_plaza_logrmse=rm, test_plaza_cpc=pc))
            print(f"{fam:7s} s{s} {time.perf_counter() - t0:6.0f}s  cpc {rows[-2]['cpc_cell_all']:.3f} -> "
                  f"{rows[-1]['cpc_cell_all']:.3f}  held-out plaza logRMSE {rm0:.3f} -> {rmF:.3f}  "
                  f"path " + " ".join(f"{h['step']}:{h['cpc_all']:.3f}/{h['test_plaza_logrmse']:.3f}" for h in hist), flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"synth_plaza_fit{tag}.csv", index=False)
    summ = df.groupby("estimator")[["cpc_cell_all", "cpc_cell_inter", "cpc_pair_all", "cpc_cell_intra",
                                    "test_plaza_logrmse", "test_plaza_cpc"]].agg(["mean", "min"]).round(3)
    print(summ.to_string())
    json.dump(dict(note="D5 v0: per-world JAX fit of district mass adjustments to 70% of plazas; "
                        "truth routes 1%+3km, estimator routes 2%+5km; plaza noise sd 0.15; covariate sd 0.6",
                   steps=steps, lam=lam, lr=lr, plazas=P, summary=json.loads(df.groupby("estimator").mean(numeric_only=True).round(4).to_json())),
              open(OUT / f"synth_plaza_fit{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 2, int(a[1]) if len(a) > 1 else 120)
