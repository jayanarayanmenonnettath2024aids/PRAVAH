"""Locate DGCI&S rail stations and sidings, then assign each to a district.

Coordinates, in order of trust:
  1. OSM railway station/halt/yard nodes with ref = station code (ODbL, Overpass 11 Dec 2026)
  2. datameet/railways stations.json (CC0, 2016) by code
  3. sidings: the "SERVED BY <CODE> RLY STN" / "SERVED BY <CODE>" station named in the siding name
  4. sidings and unmatched codes: place names inside the station/siding name, looked up in
     OSM/datameet station names, OSM named sidings and the GeoNames India gazetteer (CC-BY 4.0), same state only
Each located point is put in a geoBoundaries ADM2 district (point in polygon).
A station whose located state disagrees with the DGCI&S state is dropped (bad match).
Output: data/derived/rail_station_geo.csv and a coverage report (tonnes located).

Run: uv run python -m pravah.data.rail_geo
"""
from __future__ import annotations

import difflib
import json
import re

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

from ..paths import DERIVED, OUTPUTS, RAW
from ..zones import DGCIS_TO_GB
from .siding_review import apply_review

ST = RAW / "stations"


def norm_state(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


def osm_points():
    e = json.load(open(ST / "osm_rail_stations.json"))["elements"]
    rows = []
    for x in e:
        t = x.get("tags", {})
        lat = x.get("lat", x.get("center", {}).get("lat"))
        lon = x.get("lon", x.get("center", {}).get("lon"))
        for k in ("ref", "railway:ref"):
            if t.get(k) and lat is not None:
                for code in re.split(r"[;,/ ]+", t[k].upper()):
                    if re.fullmatch(r"[A-Z0-9]{1,6}", code):
                        rows.append((code, lon, lat, "osm"))
    return pd.DataFrame(rows, columns=["code", "lon", "lat", "src"]).drop_duplicates("code")


def osm_names():
    e = json.load(open(ST / "osm_rail_stations.json"))["elements"]
    rows = []
    for x in e:
        t = x.get("tags", {})
        lat = x.get("lat", x.get("center", {}).get("lat")); lon = x.get("lon", x.get("center", {}).get("lon"))
        for k in ("name:en", "name"):
            if t.get(k) and lat is not None:
                key = re.sub(r"[^A-Z]", "", re.sub(r"\b(JUNCTION|JN|ROAD|RAILWAY STATION|STATION|HALT|CANTT)\b", "", t[k].upper()))
                rows.append((key, lon, lat, t.get("addr:state")))
    sd = RAW / "covariates/osm_rail_sidings.json"   # named sidings, e.g. "Bandag Railway Siding"
    if sd.exists():
        for x in json.load(open(sd))["elements"]:
            nm = x.get("tags", {}).get("name")
            if nm and "center" in x:
                for w in re.sub(r"[^A-Z ]", " ", nm.upper()).split():
                    if len(w) >= 4 and w not in STOP:
                        rows.append((w, x["center"]["lon"], x["center"]["lat"], None))
    return pd.DataFrame(rows, columns=["key", "lon", "lat", "state"]).assign(pop=0)


def dm_names():
    f = json.load(open(ST / "datameet_stations.json"))["features"]
    rows = []
    for x in f:
        if x["geometry"]:
            key = re.sub(r"[^A-Z]", "", re.sub(r"\b(JUNCTION|JN|ROAD|HALT|CANTT)\b", "", x["properties"]["name"].upper()))
            rows.append((key, *x["geometry"]["coordinates"], x["properties"].get("state")))
    return pd.DataFrame(rows, columns=["key", "lon", "lat", "state"]).assign(pop=0)


def datameet_points():
    f = json.load(open(ST / "datameet_stations.json"))["features"]
    rows = [(x["properties"]["code"].upper(), *x["geometry"]["coordinates"], "datameet") for x in f if x["geometry"]]
    return pd.DataFrame(rows, columns=["code", "lon", "lat", "src"]).drop_duplicates("code")


STOP = set("""M/S MS M S LTD LIMITED PVT PRIVATE SIDING SDG SIDINGS PLANT PLANTS STEEL POWER THERMAL TPP STPP
WORKS SITE COMPANY CO CORPORATION CORP INDIA INDIAN NATIONAL GOODS SHED YARD JN JUNCTION ROAD RLY RAILWAY STATION
STN SERVED BY OF AT THE AND FOR NEW OLD PORT PORTS TRUST TERMINAL TERMINALS COAL CEMENT CEMENTS INDUSTRIES
INDUSTRY ENERGY PROJECT PROJECTS COMPLEX CARGO HANDLING CONTAINER DEPOT INLAND ICD CFS LOGISTICS PARK MINES MINE
COLLIERY COLLIERIES FERTILIZER FERTILISERS FERTILIZERS CHEMICALS UNIT NTPC SAIL TATA ADANI JSW RELIANCE BHARAT
HINDUSTAN ULTRATECH ACC AMBUJA GAIL IOCL HPCL BPCL OIL REFINERY DEPOT FCI GODOWN WAREHOUSE CWC CONCOR LOADING
UNLOADING POINT CHP BOX STATE ELECTRICITY BOARD GENERATION NORTH SOUTH EAST WEST CENTRAL DIST DISTT VIA NEAR
AREA OWNED GOVT LTD. PVT. COALFIELD COALFIELDS MAHANADI CENTRAL EASTERN WESTERN NORTHERN SOUTHERN""".split())
GN_FEAT = {"RSTN": 0, "PRT": 1, "MN": 1, "MNC": 1, "INDS": 1, "PS": 1, "PPLA": 2, "PPLA2": 2, "PPLA3": 2, "PPL": 3, "PPLX": 4}


def tokens(name):
    s = re.sub(r"[^A-Z ,]", " ", str(name).upper())
    parts = [p for p in re.split(r",|\bAT\b", s) if p.strip()]
    order = list(reversed(parts[1:])) + parts[:1]   # text after a comma or "AT" is usually the place
    out = []
    for p in order:
        for w in p.split():
            if len(w) >= 4 and w not in STOP and w not in out:
                out.append(w)
    return out


def gazetteer(state_of_point):
    adm1 = {r[0].split(".")[1]: r[1] for r in (l.rstrip("\n").split("\t") for l in open(ST / "geonames_admin1.txt")) if r[0].startswith("IN.")}
    g = pd.read_csv(ST / "geonames_IN/IN.txt", sep="\t", header=None, quoting=3, low_memory=False,
                    usecols=[1, 2, 4, 5, 6, 7, 10, 14], names=["name", "ascii", "lat", "lon", "fcl", "fcode", "adm1", "pop"])
    g = g[g.fcode.isin(GN_FEAT)].copy()
    g["state"] = g.adm1.astype(str).str.zfill(2).map(adm1)
    g["prio"] = g.fcode.map(GN_FEAT)
    g["key"] = g.ascii.str.upper().str.replace(r"[^A-Z]", "", regex=True)
    return g[["key", "lon", "lat", "state", "prio", "pop"]]


def candidates():
    """Named points (stations, named sidings, gazetteer places) grouped by state and name key."""
    named = pd.concat([osm_names(), dm_names()])
    named["prio"] = -1
    cand = pd.concat([named, gazetteer(None)], ignore_index=True)
    cand["state"] = point_states(cand.lon.values, cand.lat.values)   # one state rule for every source
    cand = cand[cand.state.notna() & (cand.key.str.len() >= 4)]
    cand["ns"] = cand.state.map(norm_state)
    cand = cand.sort_values(["prio", "pop"], ascending=[True, False])
    by_state = {ns: {k: v for k, v in g.groupby("key")} for ns, g in cand.groupby("ns")}
    return by_state, {norm_state(k): norm_state(v) for k, v in DGCIS_TO_GB.items()}


def match(name, state, by_state, gb_ns):
    """(lon, lat, token) for the first place word in `name` found in `state`; "ambiguous"; or None."""
    g = by_state.get(gb_ns.get(norm_state(state), ""))
    if g is None:
        return None
    amb = False
    for w in tokens(name):
        hit = w if w in g else None
        if hit is None and len(w) >= 6:   # spelling variants: TORNAGALLU / TORANAGALLU
            close = difflib.get_close_matches(w, list(g), n=1, cutoff=0.86)
            hit = close[0] if close else None
        if hit is None:
            continue
        c = g[hit]
        if 111 * max(np.ptp(c.lat.values), np.ptp(c.lon.values)) > 50 and not (c.prio < 0).any():
            amb = True   # same name, far apart, none a rail station
            continue
        r = c.iloc[0]
        return r.lon, r.lat, f"{w}->{hit}"
    return "ambiguous" if amb else None


def districts():
    def rings(g):
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        return [MPath(np.asarray(p[0])) for p in polys]
    f = json.load(open(RAW / "geoboundaries/geoBoundaries-IND-ADM2_simplified.geojson"))["features"]
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")   # same order as the geojson (zones.build)
    z["did"] = z.district + "|" + z.state
    return [(did, rings(x["geometry"])) for x, did in zip(f, z.did)], z


def point_states(lon, lat):
    f = json.load(open(RAW / "geoboundaries/geoBoundaries-IND-ADM1_simplified.geojson"))["features"]
    out = np.full(len(lon), None, dtype=object)
    xy = np.c_[lon, lat]
    for x in f:
        g = x["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        inside = np.zeros(len(xy), bool)
        for p in polys:
            ring = np.asarray(p[0])
            a, b = ring.min(0), ring.max(0)
            eligible = (lon >= a[0]) & (lon <= b[0]) & (lat >= a[1]) & (lat <= b[1])
            inside[eligible] |= MPath(ring).contains_points(xy[eligible])
        out[inside & (out == None)] = x["properties"]["shapeName"]  # noqa: E711
    return out


def locate(pts, dist):
    out = []
    for lon, lat in pts:
        hit = next((n for n, ps in dist if any(p.contains_point((lon, lat)) for p in ps)), None)
        out.append(hit)
    return out


def main():
    st = pd.read_csv(DERIVED / "rail_stations_fy2425.csv")
    st["tonnes"] = st.t_out + st.t_in
    pts = pd.concat([osm_points(), datameet_points()]).drop_duplicates("code")
    m = st.merge(pts, on="code", how="left")
    # sidings: use the serving station named inside the siding name
    miss = m.lon.isna()
    served = m.loc[miss, "name"].str.upper().str.extract(r"SERVED\s+BY\s+([A-Z]{2,5})\b")[0]
    sv = served.dropna().to_frame("scode").join(m[["code"]]).merge(pts.rename(columns={"code": "scode"}), on="scode")
    for _, r in sv.iterrows():
        k = m.index[(m.code == r.code) & m.lon.isna()]
        m.loc[k, ["lon", "lat", "src"]] = [r.lon, r.lat, "served_by"]
    # 4. place names inside the name, same state
    by_state, gb_ns = candidates()
    n_amb = 0
    for k in m.index[m.lon.isna()]:
        r = match(m.at[k, "name"], m.at[k, "state"], by_state, gb_ns)
        if r == "ambiguous":
            n_amb += 1
        elif r is not None:
            m.loc[k, ["lon", "lat", "src", "match_token"]] = [r[0], r[1], "name_gazetteer", r[2]]
    dist, z = districts()
    ok = m.lon.notna()
    m.loc[ok, "district"] = locate(m.loc[ok, ["lon", "lat"]].values, dist)
    m["gb_state"] = m.district.str.split("|").str[1]
    # consistency: DGCI&S state must equal the district's state
    dg = {norm_state(k): v for k, v in DGCIS_TO_GB.items()}
    m["dg_gb"] = m.state.map(lambda s: dg.get(norm_state(s)))
    bad = m.district.notna() & m.dg_gb.notna() & (m.dg_gb != m.gb_state)
    m["state_conflict"] = bad
    m.loc[bad, "district"] = np.nan
    m = apply_review(m, z)
    m.to_csv(DERIVED / "rail_station_geo.csv", index=False)
    T = m.tonnes.sum()
    rep = {
        "reviewed_districts": int((m.src == "facility_review").sum()),
        "stations": len(m), "located": int(m.lon.notna().sum()), "in_district": int(m.district.notna().sum()),
        "state_conflicts_dropped": int(bad.sum()), "ambiguous_names_skipped": n_amb,
        "tonnes_share_in_district": round(float(m.loc[m.district.notna(), "tonnes"].sum() / T), 4),
        "by_source_tonnes_share": {k: round(float(v / T), 4) for k, v in m[m.district.notna()].groupby("src").tonnes.sum().items()},
        "districts_with_station": int(m.district.nunique()),
        "top_unlocated": m[m.district.isna()].nlargest(15, "tonnes")[["code", "name", "state", "tonnes"]].round(0).values.tolist(),
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "rail_geo_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
