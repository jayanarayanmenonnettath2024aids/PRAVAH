"""Mine and quarry footprint area (km2) per district, by resource, from OpenStreetMap polygons.

Why: the district covariates count OSM mines (`osm_coal_mines` ...). A count treats a 20 km2
opencast coal mine and a small pit alike; footprint area should track output better.

Source: Geofabrik India extract (OSM, ODbL), data/raw/osm/india-*.osm.pbf. Kept: areas
(closed ways and multipolygons) tagged landuse=quarry or landuse=mine (assembled by pyosmium).
Resource from the `resource` tag (same rule as district_covariates), with a name fallback
for coal ("coal", "colliery", "OCP", "UGP"). Area = outer minus inner rings, local
equirectangular projection. Each area goes to the district of its first-ring centroid.

Also coal power plants (power=plant, plant:source~coal, MW from plant:output:electricity): fresher than
GPPD (2019), which misses plants built since.
Output: data/derived/osm_mine_areas.csv (did, quarry_km2, coal_km2, iron_ore_km2, limestone_km2,
osm_coal_plant_mw), data/derived/osm_coal_plants.csv
Run: uv run python -m pravah.data.osm_mine_areas
"""
from __future__ import annotations

import re
import time

import numpy as np
import osmium
import pandas as pd

from ..paths import DERIVED, RAW
from .district_covariates import assign, district_index

COAL_NAME = re.compile(r"\bcoal|collier|\bocp\b|\bugp\b|open ?cast", re.I)


def ring_xy(ring):
    pts = [(n.lon, n.lat) for n in ring if n.location.valid()]
    return np.array(pts) if len(pts) >= 3 else None


def ring_km2(xy, lat0):
    x = xy[:, 0] * 111.32 * np.cos(np.radians(lat0))
    y = xy[:, 1] * 110.57
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def read_areas(pbf):
    rows = []
    fp = (osmium.FileProcessor(str(pbf)).with_areas(osmium.filter.TagFilter(("landuse", "quarry"), ("landuse", "mine")))
          .with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)))
    for a in fp:
        lu = a.tags.get("landuse")
        if lu not in ("quarry", "mine"):
            continue
        tot, cx, cy = 0.0, None, None
        for outer in a.outer_rings():
            xy = ring_xy(outer)
            if xy is None:
                continue
            lat0 = xy[:, 1].mean()
            km2 = ring_km2(xy, lat0)
            for inner in a.inner_rings(outer):
                ixy = ring_xy(inner)
                if ixy is not None:
                    km2 -= ring_km2(ixy, lat0)
            tot += max(km2, 0.0)
            if cx is None:
                cx, cy = xy[:, 0].mean(), lat0
        if cx is None:
            continue
        res = str(a.tags.get("resource", "")).lower()
        name = " ".join(str(a.tags.get(k, "")) for k in ("name", "operator"))
        if not res and COAL_NAME.search(name):
            res = "coal"
        rows.append((cx, cy, tot, res))
    return pd.DataFrame(rows, columns=["lon", "lat", "km2", "res"])


MW = re.compile(r"([\d.]+)\s*(gw|mw|kw)?", re.I)


def mw_of(v):
    m = MW.match(str(v).strip().replace(",", ""))
    if not m:
        return np.nan
    x = float(m.group(1))
    return x * {"gw": 1000.0, "kw": 0.001}.get((m.group(2) or "mw").lower(), 1.0)


def read_coal_plants(pbf):
    """OSM power=plant with plant:source containing coal: (lon, lat, MW from plant:output:electricity)."""
    rows = []
    fp = (osmium.FileProcessor(str(pbf)).with_areas(osmium.filter.TagFilter(("power", "plant")))
          .with_filter(osmium.filter.TagFilter(("power", "plant"))))
    for o in fp:
        if o.is_way() or o.is_relation() or "coal" not in str(o.tags.get("plant:source", "")).lower():
            continue          # ways/relations arrive again as areas; keep nodes and areas only
        if o.is_node():
            lon, lat = o.location.lon, o.location.lat
        else:
            xy = next((ring_xy(r) for r in o.outer_rings()), None)
            if xy is None:
                continue
            lon, lat = xy[:, 0].mean(), xy[:, 1].mean()
        rows.append((lon, lat, mw_of(o.tags.get("plant:output:electricity", "")), o.tags.get("name", "")))
    return pd.DataFrame(rows, columns=["lon", "lat", "mw", "name"])


WORKS = {"steel": re.compile(r"steel|ispat|iron and steel|iron & steel|blast furnace", re.I),
         "cement": re.compile(r"cement", re.I)}


def read_works(pbf):
    """Industrial areas / works whose name, operator or product says steel or cement: centroid + km2."""
    rows = []
    fp = (osmium.FileProcessor(str(pbf)).with_areas(osmium.filter.TagFilter(("landuse", "industrial"), ("man_made", "works")))
          .with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)))
    for a in fp:
        if a.tags.get("landuse") != "industrial" and a.tags.get("man_made") != "works":
            continue
        txt = " ".join(str(a.tags.get(k, "")) for k in ("name", "operator", "product", "industrial"))
        kind = next((k for k, rx in WORKS.items() if rx.search(txt)), None)
        if kind is None:
            continue
        tot, cx, cy = 0.0, None, None
        for outer in a.outer_rings():
            xy = ring_xy(outer)
            if xy is None:
                continue
            lat0 = xy[:, 1].mean()
            tot += ring_km2(xy, lat0)
            if cx is None:
                cx, cy = xy[:, 0].mean(), lat0
        if cx is not None:
            rows.append((cx, cy, tot, kind, a.tags.get("name", "")))
    return pd.DataFrame(rows, columns=["lon", "lat", "km2", "kind", "name"])


def main():
    t = time.time()
    pbf = sorted((RAW / "osm").glob("india-*.osm.pbf"))[-1]
    df = read_areas(pbf)
    didx = district_index()
    df["district"] = assign(df.lon.values, df.lat.values, didx)
    out = pd.DataFrame({"quarry_km2": df.groupby("district").km2.sum()})
    for res in ("coal", "iron_ore", "limestone"):
        out[f"{res}_km2"] = df[df.res.str.contains(res)].groupby("district").km2.sum()
    cp = read_coal_plants(pbf)
    cp["district"] = assign(cp.lon.values, cp.lat.values, didx)
    cp["mw"] = cp.mw.fillna(cp.mw.median())             # untagged plants: median tagged capacity [A]
    cp.to_csv(DERIVED / "osm_coal_plants.csv", index=False)
    out = out.join(cp.groupby("district").mw.sum().rename("osm_coal_plant_mw"), how="outer")
    wk = read_works(pbf)
    wk["district"] = assign(wk.lon.values, wk.lat.values, didx)
    wk.to_csv(DERIVED / "osm_steel_cement_works.csv", index=False)
    for kind in ("steel", "cement"):
        out = out.join(wk[wk.kind == kind].groupby("district").km2.sum().rename(f"{kind}_works_km2"), how="outer")
    out = out.fillna(0.0).rename_axis("did").reset_index()
    out.to_csv(DERIVED / "osm_mine_areas.csv", index=False)
    print(f"{len(df)} areas, {out.quarry_km2.sum():.0f} km2 total, coal {out.coal_km2.sum():.0f} km2 in "
          f"{(out.coal_km2 > 0).sum()} districts; {time.time() - t:.0f} s")
    print(wk.groupby("kind").km2.agg(["size", "sum"]).round(1).to_string())
    print(wk[wk.kind == "steel"].nlargest(12, "km2")[["name", "km2", "district"]].to_string(index=False))
    print(f"OSM coal plants {len(cp)}, with MW {cp.mw.notna().sum()}, {cp.mw.sum():.0f} MW")
    print(out.sort_values("coal_km2", ascending=False).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
