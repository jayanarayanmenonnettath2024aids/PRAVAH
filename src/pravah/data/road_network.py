"""National freight road graph from OpenStreetMap, and district-to-district road distances.

Source: Geofabrik India extract (OSM, ODbL), data/raw/osm/india-*.osm.pbf.
Kept: highway = motorway, trunk, primary (+ their _link roads), the network trucks use
between districts. Ways are split at junctions; each edge keeps its length (km) and class.
Only the largest connected component is used. Each district centroid snaps to its
nearest graph vertex.

Truck speeds for travel time are assumptions [A]: motorway 60, trunk 50, primary 40 km/h.
Outputs (data/derived):
  road_nodes.parquet  (vid, lon, lat)
  road_edges.parquet  (u, v, km, cls)
  district_road_km.npy, district_road_hr.npy  735 x 735, rows/cols in district_zones_v0 order
  district_snap.csv   (did, vid, snap_km)

Run: uv run python -m pravah.data.road_network
"""
from __future__ import annotations

import json
import time

import numpy as np
import osmium
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from ..paths import DERIVED, OUTPUTS, RAW

KEEP = {"motorway": 0, "motorway_link": 0, "trunk": 1, "trunk_link": 1, "primary": 2, "primary_link": 2}
SPEED = np.array([60.0, 50.0, 40.0])


def hav(lon1, lat1, lon2, lat2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def read_ways(pbf):
    ways = []
    fp = (osmium.FileProcessor(str(pbf)).with_locations()
          .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
          .with_filter(osmium.filter.KeyFilter("highway")))
    for w in fp:
        c = KEEP.get(w.tags.get("highway"))
        if c is None:
            continue
        ids, xy = [], []
        for n in w.nodes:
            if n.location.valid():
                ids.append(n.ref)
                xy.append((n.location.lon, n.location.lat))
        if len(ids) >= 2:
            ways.append((c, np.array(ids, dtype=np.int64), np.array(xy)))
    return ways


def build_graph(ways):
    allids = np.concatenate([w[1] for w in ways])
    uniq, cnt = np.unique(allids, return_counts=True)
    ends = np.concatenate([[w[1][0], w[1][-1]] for w in ways])
    keep = set(uniq[cnt > 1].tolist()) | set(ends.tolist())   # junctions and way ends
    vid, coords, eu, ev, ekm, ecls = {}, [], [], [], [], []

    def v(i, xy):
        if i not in vid:
            vid[i] = len(coords)
            coords.append(xy)
        return vid[i]
    for c, ids, xy in ways:
        seg = hav(xy[:-1, 0], xy[:-1, 1], xy[1:, 0], xy[1:, 1])
        start, acc = 0, 0.0
        for k in range(1, len(ids)):
            acc += seg[k - 1]
            if ids[k] in keep:
                a, b = v(ids[start], xy[start]), v(ids[k], xy[k])
                if a != b:
                    eu.append(a); ev.append(b); ekm.append(acc); ecls.append(c)
                start, acc = k, 0.0
    nodes = pd.DataFrame(np.array(coords), columns=["lon", "lat"])
    edges = pd.DataFrame({"u": eu, "v": ev, "km": ekm, "cls": ecls})
    return nodes, edges


def largest_component(nodes, edges):
    n = len(nodes)
    A = coo_matrix((np.ones(len(edges)), (edges.u, edges.v)), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax()
    keepv = np.flatnonzero(lab == big)
    remap = -np.ones(n, dtype=np.int64)
    remap[keepv] = np.arange(len(keepv))
    e = edges[(lab[edges.u] == big) & (lab[edges.v] == big)].copy()
    e["u"], e["v"] = remap[e.u], remap[e.v]
    return nodes.iloc[keepv].reset_index(drop=True), e.reset_index(drop=True)


def adjacency(nodes, edges, weight):
    n = len(nodes)
    # COO sums duplicate edges, which inflates distances on parallel segments.
    a,b = np.minimum(edges.u,edges.v),np.maximum(edges.u,edges.v)
    best = edges.assign(a=a,b=b).groupby(["a","b"],as_index=False)[weight].min()
    w = best[weight].values
    return coo_matrix((np.r_[w,w], (np.r_[best.a,best.b],np.r_[best.b,best.a])), shape=(n,n)).tocsr()


def main():
    t0 = time.time()
    pbf = sorted((RAW / "osm").glob("india-*.osm.pbf"))[-1]
    ways = read_ways(pbf)
    t1 = time.time()
    nodes, edges = build_graph(ways)
    nodes, edges = largest_component(nodes, edges)
    edges["hr"] = edges.km / SPEED[edges.cls.values]
    nodes.reset_index().rename(columns={"index": "vid"}).to_parquet(DERIVED / "road_nodes.parquet", index=False)
    edges.to_parquet(DERIVED / "road_edges.parquet", index=False)
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")
    z["did"] = z.district + "|" + z.state
    lat0 = np.cos(np.radians(22))
    tree = cKDTree(np.c_[nodes.lon * lat0, nodes.lat])
    dd, snap = tree.query(np.c_[z.lon * lat0, z.lat])
    snap_km = dd * 111.2
    pd.DataFrame({"did": z.did, "vid": snap, "snap_km": snap_km}).to_csv(DERIVED / "district_snap.csv", index=False)
    out = {}
    for w in ("km", "hr"):
        M = dijkstra(adjacency(nodes, edges, w), indices=snap)[:, snap]
        # add the access leg from the centroid to the snapped vertex (km, and hr at 30 km/h)
        acc = snap_km if w == "km" else snap_km / 30.0
        M = M + acc[:, None] + acc[None, :]
        np.fill_diagonal(M, 0.0)
        np.save(DERIVED / f"district_road_{w}.npy", M)
        out[w] = M
    gc = hav(z.lon.values[:, None], z.lat.values[:, None], z.lon.values[None, :], z.lat.values[None, :])
    off = ~np.eye(len(z), dtype=bool) & np.isfinite(out["km"])
    circ = out["km"][off] / np.maximum(gc[off], 1)
    rep = {"pbf": pbf.name, "ways_kept": len(ways), "vertices": len(nodes), "edges": len(edges),
           "network_km": round(float(edges.km.sum())), "km_by_class": {k: round(float(v)) for k, v in zip(["motorway", "trunk", "primary"], edges.groupby("cls").km.sum())},
           "snap_km_median": round(float(np.median(snap_km)), 2), "snap_km_max": round(float(snap_km.max()), 1),
           "circuity_median": round(float(np.median(circ[gc[off] > 50])), 3), "unreachable_pairs": int((~np.isfinite(out["km"])).sum()),
           "read_s": round(t1 - t0), "total_s": round(time.time() - t0)}
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "road_network.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
