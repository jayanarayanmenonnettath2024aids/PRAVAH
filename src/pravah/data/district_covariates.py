"""District covariates for PRAVAH (735 geoBoundaries ADM2 districts), from open data only.

  pop            Kontur Population 2023 (CC-BY 4.0), H3 hexagons summed to districts
  rail_stations  OSM (ODbL) + datameet (CC0) stations, deduplicated by code
  goods_yards    OSM railway=yard|goods_yard
  osm_sidings, osm_spurs, osm_yards   OSM railway=rail service=siding|spur|yard (way centres)
  osm_quarries, osm_works, osm_industrial_areas   OSM industry layers, when fetched
  osm_coal_mines, osm_iron_ore_mines, osm_limestone_mines   OSM mines split by resource tag
  coal_mw, gas_mw, thermal_mw   WRI Global Power Plant Database v1.3 (CC-BY 4.0)
  mines, industry, ports        GeoNames India features MN/MNC, INDS, PRT (CC-BY 4.0)
  port_*_kt                     port tonnes FY 2024-25, MoPSW Basic Port Statistics (pravah.data.ports)
  town_pop       GeoNames populated-place populations (urban proxy)
  area_km2       polygon area
Districts are keyed "name|state" (7 names repeat across states, e.g. Raigarh).
Output: data/derived/district_covariates.csv

Run: uv run python -m pravah.data.district_covariates
"""
from __future__ import annotations

import json
import sqlite3

import h3
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

from ..paths import DERIVED, RAW

COV = RAW / "covariates"
ST = RAW / "stations"


def district_index():
    f = json.load(open(RAW / "geoboundaries/geoBoundaries-IND-ADM2_simplified.geojson"))["features"]
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")   # same order as the geojson (zones.build)
    assert len(z) == len(f)
    out = []
    for x, did in zip(f, z.district + "|" + z.state):
        g = x["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        paths = [MPath(np.asarray(p[0])) for p in polys]
        allv = np.vstack([p.vertices for p in paths])
        out.append((did, paths, allv.min(0), allv.max(0)))
    return out


def assign(lon, lat, didx):
    xy = np.c_[lon, lat]
    res = np.full(len(xy), None, dtype=object)
    for name, paths, lo, hi in didx:
        box = np.all((xy >= lo) & (xy <= hi), axis=1) & (res == None)  # noqa: E711
        if not box.any():
            continue
        ins = np.zeros(box.sum(), bool)
        for p in paths:
            ins |= p.contains_points(xy[box])
        ii = np.flatnonzero(box)[ins]
        res[ii] = name
    return res


def kontur(didx):
    con = sqlite3.connect(COV / "kontur_population_IN_20231101.gpkg")
    df = pd.read_sql("select h3, population from population", con)
    df["p6"] = [h3.cell_to_parent(c, 6) for c in df.h3]
    g = df.groupby("p6").population.sum().reset_index()
    ll = np.array([h3.cell_to_latlng(c) for c in g.p6])
    g["district"] = assign(ll[:, 1], ll[:, 0], didx)
    return g.groupby("district").population.sum(), float(g.population.sum()), float(g.loc[g.district.notna(), "population"].sum())


def main():
    didx = district_index()
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")
    z.index = z.district + "|" + z.state
    cov = pd.DataFrame(index=z.index)
    cov["area_km2"] = z.area_km2
    pop, tot, inside = kontur(didx)
    cov["pop"] = pop
    # rail network supply
    e = json.load(open(ST / "osm_rail_stations.json"))["elements"]
    pts = [(x.get("lon", x.get("center", {}).get("lon")), x.get("lat", x.get("center", {}).get("lat")),
            x.get("tags", {}).get("railway"), x.get("tags", {}).get("ref")) for x in e]
    o = pd.DataFrame(pts, columns=["lon", "lat", "kind", "ref"]).dropna(subset=["lon"])
    dm = pd.DataFrame([(*f["geometry"]["coordinates"], "station", f["properties"]["code"]) for f in
                       json.load(open(ST / "datameet_stations.json"))["features"] if f["geometry"]], columns=["lon", "lat", "kind", "ref"])
    stn = pd.concat([o[o.kind.isin(["station", "halt"])], dm]).drop_duplicates("ref")
    stn["district"] = assign(stn.lon.values, stn.lat.values, didx)
    cov["rail_stations"] = stn.groupby("district").size()
    yd = o[o.kind.isin(["yard", "goods_yard"])].copy()
    yd["district"] = assign(yd.lon.values, yd.lat.values, didx)
    cov["goods_yards"] = yd.groupby("district").size()
    # OSM sidings / spurs / yards (way centres): the private sidings that carry most rail freight
    sd = pd.DataFrame([(x["center"]["lon"], x["center"]["lat"], x["tags"].get("service")) for x in
                       json.load(open(COV / "osm_rail_sidings.json"))["elements"] if "center" in x], columns=["lon", "lat", "svc"])
    sd["district"] = assign(sd.lon.values, sd.lat.values, didx)
    for svc in ("siding", "spur", "yard"):
        cov[f"osm_{svc}s"] = sd[sd.svc == svc].groupby("district").size()
    # extra OSM industry layers when present (fetched politely, may be missing)
    for fn, col in [("osm_quarry_mines.json", "osm_quarries"), ("osm_works.json", "osm_works"), ("osm_landuse_industrial.json", "osm_industrial_areas")]:
        if (COV / fn).exists():
            e = [x for x in json.load(open(COV / fn))["elements"] if "center" in x or "lon" in x]
            q = pd.DataFrame([(x.get("lon", x.get("center", {}).get("lon")), x.get("lat", x.get("center", {}).get("lat"))) for x in e], columns=["lon", "lat"])
            q["district"] = assign(q.lon.values, q.lat.values, didx)
            cov[col] = q.groupby("district").size()
            if fn == "osm_quarry_mines.json":   # split mines by OSM resource tag (coal, iron ore, limestone)
                q["res"] = [str(x.get("tags", {}).get("resource", "")).lower() for x in e]
                for res, c2 in [("coal", "osm_coal_mines"), ("iron_ore", "osm_iron_ore_mines"), ("limestone", "osm_limestone_mines")]:
                    cov[c2] = q[q.res.str.contains(res)].groupby("district").size()
            if fn in ("osm_works.json", "osm_landuse_industrial.json"):   # named heavy-industry sites
                q["txt"] = [" ".join(str(x.get("tags", {}).get(k, "")) for k in ("name", "operator", "product", "industrial")).lower() for x in e]
                for rx, c2 in [(r"cement", "osm_cement_sites"), (r"steel|ispat|iron", "osm_steel_sites"),
                               (r"fertili[sz]|urea", "osm_fertilizer_sites"), (r"alumin|smelter", "osm_aluminium_sites")]:
                    n = q[q.txt.str.contains(rx)].groupby("district").size()
                    cov[c2] = cov[c2].add(n, fill_value=0) if c2 in cov else n
    # power plants
    pp = pd.read_csv(COV / "gppd.csv", low_memory=False)
    pp = pp[pp.country == "IND"].copy()
    pp["district"] = assign(pp.longitude.values, pp.latitude.values, didx)
    for fuel, col in [("Coal", "coal_mw"), ("Gas", "gas_mw")]:
        cov[col] = pp[pp.primary_fuel == fuel].groupby("district").capacity_mw.sum()
    cov["thermal_mw"] = cov[["coal_mw", "gas_mw"]].fillna(0).sum(axis=1)
    # coal burnt proxy: GPPD reported generation 2018 (CEA), else capacity x median load factor of reporting plants
    c = pp[pp.primary_fuel == "Coal"].copy()
    cf = (c.generation_gwh_2018 / (c.capacity_mw * 8.76)).median()
    c["gwh"] = c.generation_gwh_2018.fillna(c.capacity_mw * 8.76 * cf)
    cov["coal_gwh"] = c.groupby("district").gwh.sum()
    # GeoNames features
    g = pd.read_csv(ST / "geonames_IN/IN.txt", sep="\t", header=None, quoting=3, low_memory=False,
                    usecols=[4, 5, 7, 14], names=["lat", "lon", "fcode", "pop"])
    g = g[g.fcode.isin(["MN", "MNC", "MNCR", "MNFE", "INDS", "PRT", "PPL", "PPLA", "PPLA2", "PPLA3", "PPLC"])].copy()
    g["district"] = assign(g.lon.values, g.lat.values, didx)
    cov["mines"] = g[g.fcode.str.startswith("MN")].groupby("district").size()
    cov["industry"] = g[g.fcode == "INDS"].groupby("district").size()
    cov["ports"] = g[g.fcode == "PRT"].groupby("district").size()
    cov["town_pop"] = g[g.fcode.str.startswith("PPL")].groupby("district")["pop"].sum()
    # port tonnes FY 2024-25, MoPSW Basic Port Statistics (pravah.data.ports), '000 t
    pt = DERIVED / "port_traffic_fy2425.csv"
    if pt.exists():
        pt = pd.read_csv(pt).dropna(subset=["district"]).groupby("district").sum(numeric_only=True)
        cov["port_coal_in_kt"] = pt.get("coal_unloaded")
        cov["port_ore_out_kt"] = pt.get("ore_loaded")
        cov["port_coal_out_kt"] = pt.get("coal_loaded")
        cov["port_cargo_kt"] = pt["total"]
    # mine footprint km2 by resource from OSM polygons (pravah.data.osm_mine_areas)
    ma = DERIVED / "osm_mine_areas.csv"
    if ma.exists():
        ma = pd.read_csv(ma).set_index("did")
        for c in ("quarry_km2", "coal_km2", "iron_ore_km2", "limestone_km2"):
            cov[f"osm_{c}"] = ma[c]
        cov["osm_coal_plant_mw"] = ma["osm_coal_plant_mw"]
        for c in ("steel_works_km2", "cement_works_km2"):
            if c in ma:
                cov[f"osm_{c}"] = ma[c]
    # coal arriving at power plants, CEA daily coal stock reports (pravah.data.cea_coal), '000 t per day
    cr = DERIVED / "cea_coal_receipts_district.csv"
    if cr.exists():
        cr = pd.read_csv(cr).set_index("did")
        cov["cea_rail_coal_in"] = cr["cea_rail_receipt_kt_per_day"]
        cov["cea_coal_in"] = cr["cea_receipt_kt_per_day"]
    ri = DERIVED / "rail_icds.csv"                       # rail ICDs from the JNPA list (pravah.data.rail_icds)
    if ri.exists():
        ri = pd.read_csv(ri).set_index("did")
        cov["icd_sites"], cov["icd_operators"] = ri["icd_sites"], ri["icd_operators"]
    ns = DERIVED / "osm_named_sites.csv"                 # container depots, FCI, fertilizer plants (pravah.data.osm_named_sites)
    if ns.exists():
        ns = pd.read_csv(ns).set_index("did")
        for c in ("container_sites", "fci_sites", "fertilizer_plants"):
            if c in ns:
                cov[f"osm_{c}"] = ns[c]
    cov = cov.fillna(0)
    cov.index.name = "did"
    cov.reset_index().to_csv(DERIVED / "district_covariates.csv", index=False)
    print(f"Kontur total {tot/1e6:.0f} M, inside districts {inside/1e6:.0f} M")
    print(cov.describe().T[["mean", "max"]].round(1).to_string())
    print("coal MW located", round(cov.coal_mw.sum()), "of", round(pp[pp.primary_fuel == "Coal"].capacity_mw.sum()))


if __name__ == "__main__":
    main()
