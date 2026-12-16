"""Toll-plaza crossing model v0: which district pairs' traffic passes each plaza.

A pair (i, j) is counted at plaza p when the detour via p is small:
    g(i, p) + g(p, j) <= (1 + DETOUR) * g(i, j) + SLACK_KM   (2%, 5 km)
with g = great-circle km. No road network yet (AequilibraE paths replace this in v1).
Intra-district pairs (i == j) are never counted.

Uses the real located plazas (data/derived/ihmcl_plaza_geocoded.csv, 882 rows), so the
synthetic test has India's real plaza geometry.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pravah.synth.generator import haversine_km

ROOT = Path(__file__).resolve().parents[4]
PLAZAS = ROOT / "data/derived/ihmcl_plaza_geocoded.csv"
DETOUR, SLACK_KM = 0.02, 5.0


def load_plazas() -> pd.DataFrame:
    p = pd.read_csv(PLAZAS)
    return p.dropna(subset=["lat", "lon"]).drop_duplicates("plaza_name").reset_index(drop=True)


def incidence(zones: pd.DataFrame, plazas: pd.DataFrame, detour: float = DETOUR, slack_km: float = SLACK_KM):
    """Return (plaza_idx, pair_idx) arrays (COO) with pair_idx = i * n + j."""
    zl, za = zones.lon.values, zones.lat.values
    n = len(zl)
    g = haversine_km(zl, za)
    lon = np.concatenate([zl, plazas.lon.values])
    lat = np.concatenate([za, plazas.lat.values])
    gzp = haversine_km(lon, lat)[:n, n:]                   # [n, P]
    lim = (1 + detour) * g + slack_km
    np.fill_diagonal(lim, -1.0)
    pi, q = [], []
    for p in range(gzp.shape[1]):
        ok = (gzp[:, p][:, None] + gzp[:, p][None, :]) <= lim
        idx = np.flatnonzero(ok)
        pi.append(np.full(idx.size, p, np.int32))
        q.append(idx.astype(np.int32))
    return np.concatenate(pi), np.concatenate(q)


if __name__ == "__main__":
    from pravah.synth.zones import load
    z, p = load(), load_plazas()
    pi, q = incidence(z, p)
    per = np.bincount(pi, minlength=len(p))
    n = len(z)
    print(f"{len(p)} plazas, {pi.size:,} plaza-pair links; pairs per plaza median {np.median(per):.0f}, "
          f"zero-link plazas {int((per == 0).sum())}; pairs seen by >=1 plaza "
          f"{np.unique(q).size / (n * n - n):.1%}")
