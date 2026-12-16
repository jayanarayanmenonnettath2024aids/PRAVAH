"""How often does name matching put a station in the right district?

Stations whose code has an OSM location are the reference. The name matcher used for sidings
(pravah.data.rail_geo.match) is run on their names alone and its district compared.
Stations are easier to name-match than private sidings, so this is an optimistic estimate [I].

Run: uv run python -m pravah.experiments.rail_geo_check
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..data import rail_geo as R
from ..paths import DERIVED, OUTPUTS


def main():
    geo = pd.read_csv(DERIVED / "rail_station_geo.csv")
    truth = geo[(geo.src == "osm") & geo.district.notna()]
    by_state, gb_ns = R.candidates()
    dist, _ = R.districts()
    res = []
    for _, t in truth.iterrows():
        r = R.match(t["name"], t.state, by_state, gb_ns)
        if isinstance(r, tuple):
            d = R.locate([(r[0], r[1])], dist)[0]
            km = 111 * np.hypot((r[0] - t.lon) * np.cos(np.radians(t.lat)), r[1] - t.lat)
            res.append((t.tonnes, d == t.district, km))
    r = pd.DataFrame(res, columns=["t", "same", "km"])
    out = {"reference_stations": len(truth), "matched": len(r),
           "same_district_share": round(float(r.same.mean()), 4),
           "same_district_share_tonnes": round(float((r.t * r.same).sum() / r.t.sum()), 4),
           "median_km": round(float(r.km.median()), 2), "p90_km": round(float(r.km.quantile(0.9)), 2)}
    (OUTPUTS / "rail_geo_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
