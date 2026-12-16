"""Freight sites found by name in OpenStreetMap: container depots, FCI godowns, fertilizer plants.

Why: in E17 the weakest groups are containers (rail between ports and inland container depots),
cereals (FCI procurement centres to consuming states) and fertilizers (plants and import ports to
farm districts). None of these sites was a district covariate.

Source: Geofabrik India extract (OSM, ODbL). Every node or way with a name/operator matching:
  container   ICD, inland container depot, container freight station, CFS, container terminal/depot,
              CONCOR, logistics park/MMLP
  fci         Food Corporation of India, FCI (godown, depot, warehouse)
  fertilizer  fertili[sz]er, urea, IFFCO, KRIBHCO, NFL, RCF, Chambal, GSFC, GNFC, Coromandel, SPIC,
              Zuari, Paradeep Phosphates, MCFL
Ways are placed at the mean of their nodes. Counted per district (duplicates of one site mapped as
both a node and a way count twice [A]).

Output: data/derived/osm_named_sites.csv (did, container_sites, fci_sites, fertilizer_plants)
Run: uv run python -m pravah.data.osm_named_sites
"""
from __future__ import annotations

import re
import time

import numpy as np
import osmium
import pandas as pd

from ..paths import DERIVED, RAW
from .district_covariates import assign, district_index

KINDS = {
    "container": re.compile(r"\bicd\b|inland container|container freight|\bcfs\b|container (terminal|depot|yard)|\bconcor\b|"
                            r"multi.?modal logistics|logistics park", re.I),
    "fci": re.compile(r"food corporation of india|\bfci\b", re.I),
    "fertilizer": re.compile(r"fertili[sz]er|\burea\b|iffco|kribhco|\bnfl\b|\brcf\b|chambal fert|gsfc|gnfc|coromandel|"
                             r"\bspic\b|zuari|paradeep phosphates|mcfl", re.I),
}


def read(pbf):
    rows = []
    fp = (osmium.FileProcessor(str(pbf)).with_locations()
          .with_filter(osmium.filter.EntityFilter(osmium.osm.NODE | osmium.osm.WAY))
          .with_filter(osmium.filter.KeyFilter("name")))
    for o in fp:
        txt = " ".join(str(o.tags.get(k, "")) for k in ("name", "operator", "name:en"))
        kind = next((k for k, rx in KINDS.items() if rx.search(txt)), None)
        if kind is None or any(o.tags.get(k) for k in ("highway", "bus", "shop", "office", "amenity", "tourism", "leisure")):
            continue
        if o.tags.get("building") in ("residential", "apartments", "house") or o.tags.get("landuse") == "residential" \
                or re.search(r"holiday|college|school|hospital|colony|nagar$|apartment|quarters|township", txt, re.I):
            continue
        if o.is_node():
            lon, lat = o.location.lon, o.location.lat
        else:
            xy = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
            if not xy:
                continue
            lon, lat = np.mean(xy, axis=0)
        rows.append((lon, lat, kind, o.tags.get("name", "")))
    return pd.DataFrame(rows, columns=["lon", "lat", "kind", "name"])


def main():
    t = time.time()
    pbf = sorted((RAW / "osm").glob("india-*.osm.pbf"))[-1]
    df = read(pbf)
    df["district"] = assign(df.lon.values, df.lat.values, district_index())
    df.to_csv(DERIVED / "osm_named_sites_points.csv", index=False)
    out = df.pivot_table(index="district", columns="kind", values="name", aggfunc="size", fill_value=0)
    out = out.rename(columns={"container": "container_sites", "fci": "fci_sites", "fertilizer": "fertilizer_plants"})
    out.rename_axis("did").reset_index().to_csv(DERIVED / "osm_named_sites.csv", index=False)
    print(df.kind.value_counts().to_string(), f"\n{time.time() - t:.0f} s")
    for k in KINDS:
        print(k, df[df.kind == k].district.value_counts().head(8).to_dict())
        print("  e.g.", df[df.kind == k].name.sample(min(6, (df.kind == k).sum()), random_state=0).tolist())


if __name__ == "__main__":
    main()
