"""Observed district rail freight atlas, FY 2024-25 (no model: DGCI&S Table VII summed to districts).

Every station-to-station flow whose two ends are placed in districts (pravah.data.rail_geo)
is summed to district x district x commodity group. Unplaced tonnes are reported per state,
so totals reconcile with the published state table. This is observed data, not an estimate,
and the first open district-level rail freight table we know of [I].
Output: data/derived/rail_district_od_fy2425.csv, outputs/rail_district_atlas.json

Run: uv run python -m pravah.data.rail_district_atlas
"""
from __future__ import annotations

import json

import pandas as pd

from ..experiments.rail_district_test import group_of
from ..paths import DERIVED, OUTPUTS
from .siding_review import mapping


def main():
    geo = mapping()
    od = pd.read_parquet(DERIVED / "rail_station_od_fy2425.parquet")
    od["o"] = geo.reindex(list(zip(od.from_code, od.from_state))).values
    od["d"] = geo.reindex(list(zip(od.to_code, od.to_state))).values
    od["group"] = od.chapter.map(group_of)
    ok = od.o.notna() & od.d.notna()
    t = od[ok].groupby(["o", "d", "group"]).tonnes.sum().reset_index()
    t.columns = ["origin_district", "dest_district", "group", "tonnes"]
    t.to_csv(DERIVED / "rail_district_od_fy2425.csv", index=False)
    tot = od.tonnes.sum()
    top = t[t.origin_district != t.dest_district].groupby(["origin_district", "dest_district"]).tonnes.sum().nlargest(10)
    gen = od[od.o.notna()].groupby("o").tonnes.sum().nlargest(10)
    original = mapping(original=True)
    previous = (pd.MultiIndex.from_frame(od[["from_code","from_state"]]).isin(original.index)
                & pd.MultiIndex.from_frame(od[["to_code","to_state"]]).isin(original.index))
    by_state = od.assign(mapped_tonnes=od.tonnes.where(ok,0)).groupby("from_state")[["tonnes","mapped_tonnes"]].sum()
    by_state["unmapped_tonnes"] = by_state.tonnes - by_state.mapped_tonnes
    by_state.to_csv(OUTPUTS / "rail_coverage_by_state.csv")
    rep = {"original_pair_coverage": float(od[previous].tonnes.sum()/tot),
           "additional_mapped_Mt": float(od[ok & ~previous].tonnes.sum()/1e6),"tonnes_total": round(tot), "placed_both_ends_share": round(float(od[ok].tonnes.sum() / tot), 4),
           "placed_origin_share": round(float(od[od.o.notna()].tonnes.sum() / tot), 4),
           "district_pairs": int(len(t.groupby(["origin_district", "dest_district"]))),
           "origin_districts": int(t.origin_district.nunique()), "dest_districts": int(t.dest_district.nunique()),
           "top_inter_district_pairs_Mt": {f"{a} -> {b}": round(v / 1e6, 2) for (a, b), v in top.items()},
           "top_origin_districts_Mt": {k: round(v / 1e6, 2) for k, v in gen.items()}}
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "rail_district_atlas.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
