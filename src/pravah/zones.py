"""State zoning (DGCI&S 33-zone convention) and inter-zone distances.

DGCI&S tables label states in upper case. geoBoundaries ADM1 (ODbL) gives
geometry for centroids. NOTE: geoBoundaries' external boundary is not the
Survey of India boundary; use it only for centroids/distances, never for
display (display must use SoI data, see ADR-0007).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from .paths import RAW

# DGCI&S name -> geoBoundaries ADM1 shapeName
DGCIS_TO_GB = {
    "ANDHRA PRADESH": "Andhra Pradesh",
    "ARUNACHAL PRADESH": "Arunachal Pradesh",
    "ASSAM": "Assam",
    "BIHAR": "Bihar",
    "CHANDIGARH": "Chandigarh",
    "CHHATTISGARH": "Chhattisgarh",
    "DELHI": "Delhi",
    "GOA": "Goa",
    "GUJARAT": "Gujarat",
    "HARYANA": "Haryana",
    "HIMACHAL PRADESH": "Himachal Pradesh",
    "JAMMU AND KASHMIR": "Jammu & Kashmir",
    "JHARKHAND": "Jharkhand",
    "KARNATAKA": "Karnataka",
    "KERALA": "Kerala",
    "MADHYA PRADESH": "Madhya Pradesh",
    "MAHARASHTRA": "Maharashtra",
    "MANIPUR": "Manipur",
    "MEGHALAYA": "Meghalaya",
    "MIZORAM": "Mizoram",
    "NAGALAND": "Nagaland",
    "ODISHA": "Odisha",
    "PUDUCHERRY": "Puducherry",
    "PUNJAB": "Punjab",
    "RAJASTHAN": "Rajasthan",
    "SIKKIM": "Sikkim",
    "TAMIL NADU": "Tamil Nadu",
    "TELANGANA": "Telangana",
    "TRIPURA": "Tripura",
    "UTTAR PRADESH": "Uttar Pradesh",
    "UTTARAKHAND": "Uttarakhand",
    "WEST BENGAL": "West Bengal",
    "LADAKH": "Ladakh",
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": "Dadra and Nagar Haveli and Daman and Diu",
    "ANDAMAN AND NICOBAR ISLANDS": "Andaman & Nicobar",
    "LAKSHADWEEP": "Lakshadweep",
}

ALIASES = {
    "JAMMU & KASHMIR": "JAMMU AND KASHMIR",
    "CHATTISGARH": "CHHATTISGARH",
    "ORISSA": "ODISHA",
    "PONDICHERRY": "PUDUCHERRY",
    "UTTARANCHAL": "UTTARAKHAND",
    "NCT OF DELHI": "DELHI",
    "ANDAMAN & NICOBAR ISLANDS": "ANDAMAN AND NICOBAR ISLANDS",
}


def norm_state(name: str) -> str:
    s = " ".join(str(name).replace("\n", " ").split()).upper()
    return ALIASES.get(s, s)


def _ring_centroid(coords) -> tuple[float, float, float]:
    """Area-weighted centroid of a lon/lat ring (planar approx, fine at state scale)."""
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    if abs(a) < 1e-12:
        xs, ys = zip(*coords)
        return float(np.mean(xs)), float(np.mean(ys)), 0.0
    return cx / (3 * a), cy / (3 * a), abs(a) / 2


@lru_cache(maxsize=1)
def state_centroids() -> dict[str, tuple[float, float]]:
    """lon, lat centroid per geoBoundaries ADM1 shapeName (largest-area weighted)."""
    gj = json.loads((RAW / "geoboundaries" / "geoBoundaries-IND-ADM1_simplified.geojson").read_text())
    out: dict[str, tuple[float, float]] = {}
    for f in gj["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        tot = sx = sy = 0.0
        for poly in polys:
            x, y, a = _ring_centroid(poly[0])
            tot += a
            sx += x * a
            sy += y * a
        out[f["properties"]["shapeName"]] = (sx / tot, sy / tot) if tot else (x, y)
    return out


def haversine_km(lon1, lat1, lon2, lat2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def distance_matrix(states: list[str], circuity: float = 1.3, intra_km: float | None = None) -> np.ndarray:
    """Great-circle x circuity between state centroids (km).

    Intra-state distance defaults to 0.5 * sqrt(area-equivalent) proxy: here a
    simple fraction of the median inter-state distance to the nearest neighbour.
    Replace with network skims (AequilibraE) in the district model.
    """
    cents = state_centroids()
    n = len(states)
    d = np.zeros((n, n))
    pts = [cents[DGCIS_TO_GB[s]] for s in states]
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j] = circuity * haversine_km(*pts[i], *pts[j])
    for i in range(n):
        nn = np.min(d[i][np.arange(n) != i])
        d[i, i] = intra_km if intra_km is not None else max(40.0, 0.5 * nn)
    return d
