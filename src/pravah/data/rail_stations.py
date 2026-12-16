"""Parse DGCI&S Table VII (FY 2024-25): station-to-station rail tonnes by ITC-HS chapter.

Layout: rows = (to state, to station code, to station name, chapter); columns = from
station (code in row 4, name in row 6, from-state in row 3, forward-filled).
Output: data/derived/rail_station_od_fy2425.parquet with
from_state, from_code, from_name, to_state, to_code, to_name, chapter, tonnes (> 0 only),
and data/derived/rail_stations_fy2425.csv (every station code seen, name, state, tonnes out/in).

Run: uv run python -m pravah.data.rail_stations
"""
from __future__ import annotations

import json

import numpy as np
import openpyxl
import pandas as pd

from ..paths import DERIVED, RAW

SRC = RAW / "dgcis_rail_river_air/rail_2024_25/7_Station-wise_Inter-Intra-State_Movements_of_Goods_on_ITCHS_Chapter_By_Rail_During_2024_-_25-Quantity_in_Tonnes-.xlsx"


def clean(v):
    return None if v is None else " ".join(str(v).split())


def main():
    ws = openpyxl.load_workbook(SRC, read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    hdr = [next(rows) for _ in range(6)]
    ncol = len(hdr[3])
    fst, cur = [], None
    for j in range(ncol):
        cur = clean(hdr[2][j]) or cur
        fst.append(cur)
    fcode = [clean(v) for v in hdr[3]]
    fname = [clean(v) for v in hdr[5]]
    cols = [j for j in range(5, ncol) if fcode[j]]
    out, to_state, to_code, to_name = [], None, None, None
    for r in rows:
        if r is None or len(r) < 5:
            continue
        to_state = clean(r[1]) or to_state
        if r[2] is not None:
            to_code, to_name = clean(r[2]), clean(r[3])
        chap = clean(r[4])
        if not chap or not to_code:
            continue
        for j in cols:
            v = r[j] if j < len(r) else None
            if isinstance(v, (int, float)) and v > 0:
                out.append((fst[j], fcode[j], fname[j], to_state, to_code, to_name, chap, float(v)))
    od = pd.DataFrame(out, columns=["from_state", "from_code", "from_name", "to_state", "to_code", "to_name", "chapter", "tonnes"])
    od.to_parquet(DERIVED / "rail_station_od_fy2425.parquet", index=False)
    o = od.groupby(["from_code", "from_name", "from_state"]).tonnes.sum().rename("t_out")
    i = od.groupby(["to_code", "to_name", "to_state"]).tonnes.sum().rename("t_in")
    o.index.names = i.index.names = ["code", "name", "state"]
    st = pd.concat([o, i], axis=1).fillna(0).reset_index()
    st.to_csv(DERIVED / "rail_stations_fy2425.csv", index=False)
    rep = {"rows": len(od), "tonnes_total": round(od.tonnes.sum()), "from_stations": od.from_code.nunique(),
           "to_stations": od.to_code.nunique(), "all_stations": int(st.code.nunique()), "chapters": od.chapter.nunique(),
           "inter_state_tonnes": round(od.loc[od.from_state != od.to_state, "tonnes"].sum())}
    print(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    main()
