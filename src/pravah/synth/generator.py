"""Synthetic freight worlds v0 (JAX). ADR-0015.

A world is a full district x district x commodity flow cube X[i, j, k] drawn from:
  - spatially correlated district masses (production P, attraction A per commodity),
  - a handful of "hub" districts with boosted attraction (ports, metros),
  - a deterrence function from one of four families (exp, power, tanner, spline),
    with commodity-specific parameters,
  - a doubly constrained distribution step per commodity.

The world is then *observed* the way India publishes freight: state-level tables
only (inter-state pair totals, inter-state outward/inward by commodity, intra-state
by commodity), with multiplicative noise, plus noisy district covariates
(stand-ins for population/ASI/GDP proxies).

v0 limits (stated in outputs): one mode, no chain choice, no payload/empty running,
masses are synthetic rather than drawn from real district covariates.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

FAMILIES = ("exp", "power", "tanner", "spline")


def haversine_km(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    dlon = lon[:, None] - lon[None, :]
    dlat = lat[:, None] - lat[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def road_distance(zones) -> np.ndarray:
    """Great-circle x 1.25 circuity; intra-district distance from area."""
    d = haversine_km(zones.lon.values, zones.lat.values) * 1.25
    intra = 0.5 * np.sqrt(zones.area_km2.values)
    d[np.diag_indices_from(d)] = np.maximum(intra, 10.0)
    return np.maximum(d, 10.0).astype(np.float32)


def deterrence(family: str, d: jnp.ndarray, key, K: int) -> jnp.ndarray:
    """Return f[i, j, k] for one family with random commodity-specific parameters."""
    k1, k2, k3 = jax.random.split(key, 3)
    dk = d[:, :, None]
    if family == "exp":
        L = jax.random.uniform(k1, (K,), minval=150.0, maxval=900.0)
        return jnp.exp(-dk / L)
    if family == "power":
        g = jax.random.uniform(k1, (K,), minval=1.0, maxval=2.6)
        return (dk / 10.0) ** (-g)
    if family == "tanner":
        a = jax.random.uniform(k1, (K,), minval=0.3, maxval=1.5)
        L = jax.random.uniform(k2, (K,), minval=120.0, maxval=600.0)
        return (dk / 10.0) ** a * jnp.exp(-dk / L)
    if family == "spline":
        # monotone decreasing piecewise-linear log f on log-distance knots
        knots = jnp.log(jnp.array([10.0, 50.0, 150.0, 400.0, 1000.0, 3500.0]))
        drops = jax.random.uniform(k1, (K, 5), minval=0.05, maxval=2.5)
        logf = jnp.concatenate([jnp.zeros((K, 1)), -jnp.cumsum(drops, axis=1)], axis=1)
        ld = jnp.log(jnp.clip(d, 10.0, 3500.0))
        return jnp.stack([jnp.exp(jnp.interp(ld, knots, logf[k])) for k in range(K)], axis=-1)
    raise ValueError(family)


def furness_2d(P, A, f, iters: int = 60):
    """Doubly constrained distribution per commodity. P, A: [n, K]; f: [n, n, K]."""
    A = A * (P.sum(0) / A.sum(0))[None, :]

    def step(c, _):
        a, b = c
        a = P / jnp.maximum(jnp.einsum("ijk,jk->ik", f, b), 1e-30)
        b = A / jnp.maximum(jnp.einsum("ijk,ik->jk", f, a), 1e-30)
        return (a, b), None

    (a, b), _ = jax.lax.scan(step, (jnp.ones_like(P), jnp.ones_like(A)), None, length=iters)
    return a[:, None, :] * f * b[None, :, :]


@dataclass
class World:
    X: np.ndarray          # truth [n, n, K]
    family: str
    obs: dict              # state tables + covariates
    P_hat: np.ndarray      # noisy district production covariate [n, K]
    A_hat: np.ndarray      # noisy district attraction covariate [n, K]
    P: np.ndarray = None   # true production (for oracle bounds only)
    A: np.ndarray = None


def draw_world(seed: int, family: str, d: np.ndarray, state_idx: np.ndarray, n_states: int,
               K: int = 20, cov_noise: float = 0.6, margin_noise: float = 0.05) -> World:
    key = jax.random.PRNGKey(seed)
    ks = jax.random.split(key, 10)
    n = d.shape[0]
    dj = jnp.asarray(d)
    # spatially correlated log-mass (Gaussian kernel, 150 km)
    W = jnp.exp(-(dj / 150.0) ** 2)
    W = W / W.sum(1, keepdims=True)
    z = W @ jax.random.normal(ks[0], (n,)) * 4.0 + 0.6 * jax.random.normal(ks[1], (n,))
    share = jax.random.dirichlet(ks[2], jnp.full((K,), 0.8))
    expo = jax.random.uniform(ks[3], (K,), minval=0.6, maxval=1.4)
    P = jnp.exp(z[:, None] * expo[None, :] + 0.8 * jax.random.normal(ks[4], (n, K))) * share
    A = jnp.exp(z[:, None] * 1.0 + 0.6 * jax.random.normal(ks[5], (n, K))) * share
    hubs = jax.random.choice(ks[6], n, (15,), replace=False)
    A = A.at[hubs].multiply(5.0)
    f = deterrence(family, dj, ks[7], K)
    X = np.asarray(furness_2d(P, A, f), dtype=np.float64)

    # --- observation: state tables, as India publishes them ---
    S = np.eye(n_states)[state_idx]                     # [n, S]
    inter = state_idx[:, None] != state_idx[None, :]
    Xi = X * inter[:, :, None]
    Xa = X * (~inter)[:, :, None]
    rng = np.random.default_rng(seed + 7)
    nz = lambda a: a * rng.lognormal(0, margin_noise, a.shape)
    # noise one state x state x commodity cube, then publish its margins (consistent)
    C = nz(np.einsum("is,ijk,jt->stk", S, Xi, S))
    T = C.sum(2)
    np.fill_diagonal(T, 0.0)
    O = C.sum(1)                                          # inter-state outward by commodity
    I = C.sum(0)                                          # inter-state inward by commodity
    D = nz(np.einsum("is,js,ijk->sk", S, S, Xa))          # intra-state by commodity
    P_hat = np.asarray(P) * rng.lognormal(0, cov_noise, P.shape)
    A_hat = np.asarray(A) * rng.lognormal(0, cov_noise, A.shape)
    return World(X=X, family=family, obs=dict(T=T, O=O, I=I, D=D), P_hat=P_hat, A_hat=A_hat,
                 P=np.asarray(P), A=np.asarray(A))
