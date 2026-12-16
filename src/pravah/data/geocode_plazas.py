"""Geocode IHMCL plaza-month panel plazas: NETC Plaza Master (Oct 2026) first, OSM named toll booths as fallback.

Matching is fuzzy on a normalised name (drop 'toll plaza', 'fee plaza', punctuation). Keys drop spaces (the PDF text splits words). Scores >= 94 are accepted;
90-93 only when unique and the key has 8+ letters. Everything else stays ungeocoded.
"""
from __future__ import annotations

import json
import re

import pandas as pd
from rapidfuzz import fuzz, process

from ..paths import RAW, DERIVED

STOP = r"\b(toll|plaza|fee|tollway|tp|t\.p|check ?post|naka|nh[- ]?\d+[a-z]?|km|at|of|the|new|old)\b"


def norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(STOP, " ", s)
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(STOP, " ", s)
    return re.sub(r"\s+", "", s)


def osm_booths() -> pd.DataFrame:
    d = json.load(open(RAW / "osm" / "toll_booths_india.json"))
    rows = []
    for e in d["elements"]:
        name = e.get("tags", {}).get("name")
        lat = e.get("lat") or e.get("center", {}).get("lat")
        lon = e.get("lon") or e.get("center", {}).get("lon")
        if name and lat:
            rows.append({"name": name, "lat": lat, "lon": lon})
    return pd.DataFrame(rows)


def match(names, ref: pd.DataFrame, source: str) -> pd.DataFrame:
    keys = ref["key"].tolist()
    out = []
    for n in names:
        k = norm(n)
        if not k:
            continue
        hits = process.extract(k, keys, scorer=fuzz.ratio, limit=3)
        if not hits:
            continue
        best, score, idx = hits[0]
        unique = len(hits) < 2 or hits[1][1] < score or ref.iloc[hits[1][2]].key != best
        if score >= 94 or (score >= 90 and unique and len(k) >= 8):
            r = ref.iloc[idx]
            out.append({"plaza_name": n, "match": r["name"], "score": score, "lat": r.lat, "lon": r.lon,
                        "state": r.get("state"), "source": source})
    return pd.DataFrame(out)


def run():
    panel = pd.read_csv(DERIVED / "ihmcl_plaza_month_panel_raw_parse.csv")
    ym = panel.year * 100 + panel.month
    ok = panel.groupby(ym).plaza_name.nunique()
    panel = panel[ym.isin(ok[ok >= 100].index)]  # the Nov-2026 file parses with the month label as the plaza name
    netc = pd.read_csv(DERIVED / "netc_plaza_master_oct26.csv")
    netc = netc[netc.geo_ok].copy()
    netc["key"] = netc["name"].map(norm)
    netc = netc[netc.key.str.len() > 2].drop_duplicates("key")
    osm = osm_booths()
    osm["key"] = osm["name"].map(norm)
    osm = osm[osm.key.str.len() > 2].drop_duplicates("key")

    names = panel.plaza_name.dropna().unique()
    m1 = match(names, netc, "netc")
    rest = sorted(set(names) - set(m1.plaza_name))
    m2 = match(rest, osm, "osm")
    geo = pd.concat([m1, m2], ignore_index=True)
    geo.to_csv(DERIVED / "ihmcl_plaza_geocoded.csv", index=False)

    truck = panel.bus_truck2_cnt.fillna(0) + panel.axle3_cnt.fillna(0) + panel.axle4_6_cnt.fillna(0) + panel.osv_cnt.fillna(0)
    panel["truck"] = truck
    g = panel.plaza_name.isin(geo.plaza_name)
    summary = {
        "plazas_in_panel": int(len(names)),
        "netc_master_plazas": int(len(pd.read_csv(DERIVED / "netc_plaza_master_oct26.csv"))),
        "netc_master_with_coords": int(len(netc)),
        "osm_named_booths": int(len(osm)),
        "geocoded_netc": int(len(m1)),
        "geocoded_osm": int(len(m2)),
        "plaza_share_geocoded": round(len(geo) / len(names), 3),
        "truck_txn_share_geocoded": round(float(panel.loc[g, "truck"].sum() / panel.truck.sum()), 3),
        "toll_amount_share_geocoded": round(float(panel.loc[g, "total_amt"].sum() / panel.total_amt.sum()), 3),
    }
    json.dump(summary, open(DERIVED.parent.parent / "pravah" / "outputs" / "plaza_geocoding_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(geo[geo.score < 95].sample(min(12, (geo.score < 95).sum()), random_state=0)[["plaza_name", "match", "score", "source"]].to_string())


if __name__ == "__main__":
    run()
