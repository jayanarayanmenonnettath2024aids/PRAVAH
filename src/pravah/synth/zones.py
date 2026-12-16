"""District zones v0 from geoBoundaries ADM2 (735 districts): centroid, area proxy, state.

Display boundaries remain Survey of India only (ADR-0007); these polygons are used
for centroids and state membership in synthetic tests, never drawn in the UI.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "data/raw/geoboundaries"
OUT = ROOT / "data/derived/district_zones_v0.csv"


def _rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [np.asarray(p[0]) for p in polys]


def _centroid_area(rings):
    tot_a, cx, cy = 0.0, 0.0, 0.0
    for r in rings:
        x, y = r[:, 0], r[:, 1]
        cr = x[:-1] * y[1:] - x[1:] * y[:-1]
        a = cr.sum() / 2
        if abs(a) < 1e-12:
            continue
        cx += ((x[:-1] + x[1:]) * cr).sum() / 6
        cy += ((y[:-1] + y[1:]) * cr).sum() / 6
        tot_a += a
    lon, lat = cx / tot_a, cy / tot_a
    km2 = abs(tot_a) * 111.32**2 * np.cos(np.radians(lat))
    return lon, lat, km2


def build() -> pd.DataFrame:
    d2 = json.load(open(RAW / "geoBoundaries-IND-ADM2_simplified.geojson"))["features"]
    d1 = json.load(open(RAW / "geoBoundaries-IND-ADM1_simplified.geojson"))["features"]
    states = [(f["properties"]["shapeName"], [MPath(r) for r in _rings(f["geometry"])]) for f in d1]
    rows = []
    for f in d2:
        lon, lat, km2 = _centroid_area(_rings(f["geometry"]))
        st = next((n for n, ps in states if any(p.contains_point((lon, lat)) for p in ps)), None)
        if st is None:  # centroid outside every state polygon: nearest state vertex
            best = min(states, key=lambda s: min(np.min(np.hypot(*(p.vertices - [lon, lat]).T)) for p in s[1]))
            st = best[0]
        rows.append((f["properties"]["shapeName"], lon, lat, km2, st))
    df = pd.DataFrame(rows, columns=["district", "lon", "lat", "area_km2", "state"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


def load() -> pd.DataFrame:
    return pd.read_csv(OUT) if OUT.exists() else build()


if __name__ == "__main__":
    df = build()
    print(len(df), "districts,", df.state.nunique(), "states")
    print(df.groupby("state").size().sort_values().head(8).to_dict())
