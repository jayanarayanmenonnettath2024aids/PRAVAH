"""District-level reconciliation to state-published tables (JAX). The Lens core.

Given any district seed X0[i, j, k] >= 0, scale it so that its state aggregates
reproduce exactly what is published:
  inter-state: pair totals T[s, t] (all commodities), outward O[s, k], inward I[t, k]
  intra-state: D[s, k]
This is grouped IPF / maximum entropy relative to the seed: the seed decides how a
published state total splits across district pairs, the tables decide the totals.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

EPS = 1e-30


def make_ipf(state_idx: np.ndarray, n_states: int, iters: int = 60, use_T: bool = True):
    """use_T=False reconciles to O, I, D only (used to calibrate a seed against T)."""
    S = jnp.asarray(np.eye(n_states, dtype=np.float32)[state_idx])   # [n, S]
    sidx = jnp.asarray(state_idx)
    inter = jnp.asarray(state_idx[:, None] != state_idx[None, :])[:, :, None]

    @jax.jit
    def ipf(X0, T, O, I, D):
        Xi = X0 * inter
        Xa = X0 * (~inter)

        def step(Xi, _):
            if use_T:
                Th = S.T @ Xi.sum(2) @ S
                Xi = Xi * (T / jnp.maximum(Th, EPS))[sidx][:, sidx][:, :, None]
            Oh = jnp.einsum("is,ijk->sk", S, Xi)
            Xi = Xi * (O / jnp.maximum(Oh, EPS))[sidx][:, None, :]
            Ih = jnp.einsum("js,ijk->sk", S, Xi)
            Xi = Xi * (I / jnp.maximum(Ih, EPS))[sidx][None, :, :]
            return Xi, None

        Xi, _ = jax.lax.scan(step, Xi, None, length=iters)
        Dh = jnp.einsum("is,ik->sk", S, Xa.sum(1))
        Xa = Xa * (D / jnp.maximum(Dh, EPS))[sidx][:, None, :]
        return Xi + Xa

    return ipf


def cpc(a: np.ndarray, b: np.ndarray) -> float:
    """Common part of commuters / Sorensen index: 2*sum(min)/(sum a + sum b)."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(2 * np.minimum(a, b).sum() / max(a.sum() + b.sum(), 1e-300))
