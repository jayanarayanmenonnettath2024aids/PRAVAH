"""Distribution estimators for an origin x destination x commodity cube.

Conventions: X[i, j, k] >= 0, i = origin, j = destination, k = commodity.
Inter-state (off-diagonal) and intra-state (diagonal) parts are handled
separately because DGCI&S publishes them separately.

Estimators
----------
gravity_2d      : per commodity doubly-constrained gravity, exp(-beta_k d)
                  (World Bank India FDM style; info = O_k, I_k, d, beta).
fit_beta_mean_tl: choose beta so the modelled mean trip length matches a target.
furness_3d      : 3-D Furness / IPF matching three 2-D margins
                  (state-pair totals, outward by commodity, inward by commodity)
                  from any seed; max-entropy relative to the seed.

All are deterministic numpy; the differentiable PyTorch version lives in
pravah.models.calibrate.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def offdiag_mask(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)


def gravity_2d(O: np.ndarray, I: np.ndarray, d: np.ndarray, beta: np.ndarray | float,
               iters: int = 500, tol: float = 1e-9, offdiag: bool = True) -> np.ndarray:
    """Doubly-constrained gravity per commodity.

    O, I: [n, K] origin outflows / destination inflows (inter-state if offdiag).
    beta: scalar or [K] decay (per km).
    Returns X [n, n, K].
    """
    n, K = O.shape
    beta = np.broadcast_to(np.asarray(beta, dtype=float), (K,))
    m = offdiag_mask(n) if offdiag else np.ones((n, n), bool)
    X = np.zeros((n, n, K))
    for k in range(K):
        f = np.exp(-beta[k] * d) * m
        a = np.ones(n)
        b = np.ones(n)
        for _ in range(iters):
            a_new = 1.0 / np.maximum(f @ (b * I[:, k]), EPS)
            b_new = 1.0 / np.maximum(f.T @ (a_new * O[:, k]), EPS)
            done = np.allclose(a_new, a, rtol=tol) and np.allclose(b_new, b, rtol=tol)
            a, b = a_new, b_new
            if done:
                break
        X[:, :, k] = (a * O[:, k])[:, None] * f * (b * I[:, k])[None, :]
    return X


def mean_trip_length(X: np.ndarray, d: np.ndarray) -> float:
    w = X.sum(axis=2) if X.ndim == 3 else X
    return float((w * d).sum() / max(w.sum(), EPS))


def fit_beta_mean_tl(O, I, d, target_km: float, lo=1e-6, hi=0.02, iters=60) -> float:
    """Bisection on a single beta so mean trip length matches target (inter-state)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        tl = mean_trip_length(gravity_2d(O, I, d, mid, iters=200), d)
        if tl > target_km:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_beta_per_commodity(O, I, d, target_km: np.ndarray) -> np.ndarray:
    K = O.shape[1]
    out = np.zeros(K)
    for k in range(K):
        if O[:, k].sum() <= 0:
            out[k] = 1e-3
            continue
        out[k] = fit_beta_mean_tl(O[:, k:k + 1], I[:, k:k + 1], d, float(target_km[k]))
    return out


def furness_3d(seed: np.ndarray, T: np.ndarray, O: np.ndarray, I: np.ndarray,
               iters: int = 2000, tol: float = 1e-7) -> tuple[np.ndarray, dict]:
    """Iterative proportional fitting of an [n, n, K] seed to three margins.

    T: [n, n] state-pair totals (sum over k), O: [n, K] = sum_j X, I: [n, K] = sum_i X.
    Margins must be mutually consistent (same grand total); cells outside the
    seed's support stay zero.
    """
    X = seed.astype(float).copy()
    hist = []
    for it in range(iters):
        s = X.sum(axis=2)
        X *= np.where(s > EPS, T / np.maximum(s, EPS), 0.0)[:, :, None]
        s = X.sum(axis=1)
        X *= np.where(s > EPS, O / np.maximum(s, EPS), 0.0)[:, None, :]
        s = X.sum(axis=0)
        X *= np.where(s > EPS, I / np.maximum(s, EPS), 0.0)[None, :, :]
        err = (np.abs(X.sum(axis=2) - T).sum() + np.abs(X.sum(axis=1) - O).sum()) / max(T.sum(), EPS)
        hist.append(err)
        if err < tol:
            break
    return X, {"iterations": it + 1, "margin_error": hist[-1]}


# ---------------------------------------------------------------- metrics

def cpc(est: np.ndarray, obs: np.ndarray) -> float:
    """Common Part of Commuters (Lenormand et al.): 2*sum(min)/(sum est + sum obs)."""
    return float(2 * np.minimum(est, obs).sum() / max(est.sum() + obs.sum(), EPS))


def misallocated_share(est: np.ndarray, obs: np.ndarray) -> float:
    """Share of observed tonnes placed in the wrong cells: 0.5*sum|e-o|/sum o."""
    return float(0.5 * np.abs(est - obs).sum() / max(obs.sum(), EPS))


def srmse(est: np.ndarray, obs: np.ndarray) -> float:
    """Standardised RMSE over all cells (Knudsen & Fotheringham)."""
    n = obs.size
    return float(np.sqrt(((est - obs) ** 2).sum() / n) / max(obs.sum() / n, EPS))


def log_r2_nonzero(est: np.ndarray, obs: np.ndarray, floor: float = 1.0) -> float:
    m = obs > floor
    if m.sum() < 3:
        return float("nan")
    a, b = np.log(np.maximum(est[m], floor)), np.log(obs[m])
    return float(1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum())


def scores(est: np.ndarray, obs: np.ndarray) -> dict:
    return {
        "CPC": round(cpc(est, obs), 4),
        "misallocated_%": round(100 * misallocated_share(est, obs), 2),
        "SRMSE": round(srmse(est, obs), 3),
        "logR2_nonzero": round(log_r2_nonzero(est, obs), 3),
    }
