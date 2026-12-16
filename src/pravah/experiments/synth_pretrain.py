"""E22: does pretraining on SYNTHETIC worlds improve the REAL district rail test (E17)? (Jee, 12 Dec)

ADR-0015: synthetic data may train a model; only real held-out data may score it.

Model. A small neural share model: score(d) = MLP(log covariate shares of district d, commodity group,
side), share = softmax of the scores within each state. Origins and destinations of all 8 commodity
groups share one network (16 tasks).
Synthetic worlds (no real district truth used). Built on the REAL district covariates: each world
picks 2 to 5 covariates, Dirichlet weights, exponents 0.5 to 1.5, lognormal(0, 0.5) district noise and
a few boosted hub districts; district totals = normalised mixture x random state totals.
Arms, all fitted per fold on training states only, scored on held-out states (same 5-fold
state split and disaggregation as E17; gamma picked on training states):
  scratch      MLP trained on the real training states only
  pretrained   MLP pretrained on synthetic worlds, then fine-tuned on the real training states
               (L2 pull toward the pretrained weights)
  mixture      the E17 reported method (reference)
Kept only if `pretrained` beats `mixture` on all paired fold splits (`--seeds`).

Run: uv run python -m pravah.experiments.synth_pretrain [--seeds]
"""
from __future__ import annotations

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from ..paths import OUTPUTS
from . import rail_district_test as R

H = 32


def init(key, F, T):
    k = jax.random.split(key, 4)
    return {"W": jax.random.normal(k[0], (F, H)) / np.sqrt(F), "U": jax.random.normal(k[1], (T, H)) * 0.1,
            "b": jnp.zeros(H), "w": jax.random.normal(k[2], (H,)) / np.sqrt(H), "c": jnp.zeros(T)}


def log_shares(p, x, t, sid, S):
    s = jnp.tanh(x @ p["W"] + p["U"][t] + p["b"]) @ p["w"] + p["c"][t]
    m = jax.ops.segment_max(s, sid, S)
    e = jnp.exp(s - m[sid])
    return s - m[sid] - jnp.log(jax.ops.segment_sum(e, sid, S)[sid])


def make_loss(x, sid, S):
    def loss(p, ts, Y, M, p0, lam):
        # ts: task ids (B,), Y: targets (B, N), M: masks (B, N)
        lp = jax.vmap(lambda t: log_shares(p, x, t, sid, S))(ts)
        ym = Y * M
        ce = -(ym * lp).sum(1) / jnp.maximum(ym.sum(1), 1e-9)
        reg = sum(((p[k] - p0[k]) ** 2).sum() for k in p)
        return ce.mean() + lam * reg
    return jax.jit(jax.value_and_grad(loss))


def adam(vg, p, args, steps, lr=0.01):
    m = jax.tree_util.tree_map(jnp.zeros_like, p)
    v = jax.tree_util.tree_map(jnp.zeros_like, p)
    for i in range(1, steps + 1):
        _, g = vg(p, *args)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree_util.tree_map(lambda a, mm, vv: a - lr * (mm / (1 - 0.9 ** i)) / (jnp.sqrt(vv / (1 - 0.999 ** i)) + 1e-8), p, m, v)
    return p


def synthetic_worlds(comps, sid, S, n, rng):
    N, F = comps.shape
    Y = np.zeros((n, N))
    for i in range(n):
        k = rng.integers(2, 6)
        js = rng.choice(F, k, replace=False)
        w = sum(a * comps[:, j] ** e for a, j, e in zip(rng.dirichlet(np.ones(k)), js, rng.uniform(0.5, 1.5, k)))
        w = w * rng.lognormal(0, 0.5, N)
        w[rng.choice(N, 10, replace=False)] *= 5.0
        st = rng.gamma(0.7, 1.0, S)
        Y[i] = R.shares(w + 1e-9, sid, S) * st[sid]
    return Y


def run(seed=0, n_worlds=1500, pre_steps=1500, ft_steps=600):
    z, T, P, sid, D, X, cov, gl, info = R.load()
    S = P.shape[1]
    G = len(gl)
    raw = cov[info["features"]].values.astype(float)
    comps = np.column_stack([R.shares(raw[:, j] + 1e-6, sid, S) for j in range(raw.shape[1])])
    x = np.log(comps + 1e-6)
    x = jnp.asarray((x - x.mean(0)) / (x.std(0) + 1e-9))
    sid_j = jnp.asarray(sid)
    vg = make_loss(x, sid_j, S)
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(S) % 5)[sid]
    gammas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    tasks = np.arange(2 * G)                                       # task 2g = origin of g, 2g+1 = destination
    Yreal = np.stack([T[g].sum(1) if s == 0 else T[g].sum(0) for g in range(G) for s in (0, 1)])
    # pretraining does not depend on the fold: no real district truth goes in
    Ys = synthetic_worlds(comps, sid, S, n_worlds, rng)
    ts = rng.integers(0, 2 * G, n_worlds)
    p0 = init(jax.random.PRNGKey(seed), x.shape[1], 2 * G)
    zero = jax.tree_util.tree_map(jnp.zeros_like, p0)
    p_pre = adam(vg, p0, (jnp.asarray(ts), jnp.asarray(Ys), jnp.ones_like(jnp.asarray(Ys)), zero, 1e-5), pre_steps)
    pred = {k: np.zeros_like(T) for k in ("scratch", "pretrained", "mixture")}
    comps_u = np.column_stack([comps, R.shares(np.ones(len(z)), sid, S)])
    for f in range(5):
        tr, te = fold != f, fold == f
        Mk = jnp.asarray(np.tile(tr.astype(float), (2 * G, 1)))
        args = lambda ref, lam: (jnp.asarray(tasks), jnp.asarray(Yreal), Mk, ref, lam)
        fits = {"scratch": adam(vg, p0, args(zero, 1e-3), ft_steps),
                "pretrained": adam(vg, p_pre, args(p_pre, 1e-3), ft_steps)}
        for g in range(G):
            Tg = T[g]
            if Tg.sum() == 0:
                continue
            for name, p in fits.items():
                a = np.exp(np.asarray(log_shares(p, x, 2 * g, sid_j, S)))
                b = np.exp(np.asarray(log_shares(p, x, 2 * g + 1, sid_j, S)))
                pred[name][g][te] = max((R.disaggregate(Tg, a, b, P, D, gm) for gm in gammas), key=lambda M: R.cpc(M[tr], Tg[tr]))[te]
            rows = np.flatnonzero(tr)
            a, b = comps_u @ R.fit_mixture(Tg.sum(1), comps_u, rows), comps_u @ R.fit_mixture(Tg.sum(0), comps_u, rows)
            pred["mixture"][g][te] = max((R.disaggregate(Tg, a, b, P, D, gm) for gm in gammas), key=lambda M: R.cpc(M[tr], Tg[tr]))[te]
    return {k: {"cpc_district_od": round(R.cpc(v, T), 4), "coal": round(R.cpc(v[gl.index("fuels_coal")], T[gl.index("fuels_coal")]), 4)}
            for k, v in pred.items()}


def main(seeds=1):
    res = [run(seed=s) for s in range(seeds)]
    for r in res:
        print(r)
    out = {"per_seed": res, "note": "synthetic worlds train only; every score is on real held-out states (ADR-0015)"}
    if seeds > 1:
        d = np.array([r["pretrained"]["cpc_district_od"] - r["mixture"]["cpc_district_od"] for r in res])
        out["pretrained_minus_mixture"] = d.round(4).tolist()
        out["pretrained_minus_scratch"] = [round(r["pretrained"]["cpc_district_od"] - r["scratch"]["cpc_district_od"], 4) for r in res]
        print("pretrained - mixture", out["pretrained_minus_mixture"], "pretrained - scratch", out["pretrained_minus_scratch"])
    (OUTPUTS / "synth_pretrain.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(5 if "--seeds" in sys.argv else 1)
