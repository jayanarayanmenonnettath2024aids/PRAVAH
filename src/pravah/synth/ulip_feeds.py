"""SYNTHETIC stand-ins for the feeds PRAVAH cannot get today (ADR-0015 item 2c; Jee, 12 Dec 2026).

ULIP exposes FOIS (rail consignments), FASTag and Vahan through APIs that need registration, a
use-case review and an NDA; district e-way bill OD is not public. Until the team has access,
these generators produce feeds with the shape such data would have, ANCHORED to real published
totals, so the refresh pipeline, parsers, UI and value-of-data tests can be built now.

Every row carries synthetic=True, every file sits in data/synthetic/ and the README there says so.
No accuracy claim may use them (ADR-0015 item 4). Each feed checks it reproduces its real anchor.

  fois_rakes        daily rake-level rail records (date, origin/dest district, commodity group, tonnes)
                    anchor: observed DGCI&S Table VII district rail atlas FY 2024-25 (annual tonnes per
                    district pair x group); rake size 3,800 t coal/ore, 2,600 t others [A]; days drawn with a
                    weekly cycle and month weights from CEA daily coal receipts [V] (flat if absent)
  fastag_directional plaza x day x direction x vehicle class counts
                    anchor: IHMCL clean plaza panel, last 3 months (real monthly counts by class);
                    direction split ~ Beta(20, 20), days ~ Dirichlet(50) [A]
  ewb_district_od   district x district annual e-way bill value (Rs crore), all goods
                    anchor: DGCI&S road (e-way bill) state x state FY 2023-24 cube (IPF-repaired);
                    split to districts by population x OSM industrial areas, lognormal(0, 0.5) noise [A]

Run: uv run python -m pravah.synth.ulip_feeds   (seed 0; about a minute)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..experiments.ledger_audit import norm
from ..paths import DATA, DERIVED, OUTPUTS

OUT = DATA / "synthetic" / "ulip"
RAKE_T = {"fuels_coal": 3800.0, "ores": 3800.0}


def month_weights(year_months):
    """Share of the year's rail coal arriving in each month, from real CEA receipts when present."""
    f = DERIVED / "cea_coal_daily.parquet"
    w = pd.Series(1.0, index=year_months)
    if f.exists():
        c = pd.read_parquet(f)
        c = c[c["mode"].str.startswith("RAIL")]
        m = c.assign(ym=pd.to_datetime(c.date).dt.to_period("M")).groupby("ym").receipt_kt.mean()
        w = pd.Series([m.get(p, np.nan) for p in year_months], index=year_months).fillna(m.mean() if len(m) else 1.0)
    return (w / w.sum()).values


def fois_rakes(rng):
    od = pd.read_csv(DERIVED / "rail_district_od_fy2425.csv")
    days = pd.date_range("2024-04-01", "2025-03-31", freq="D")
    months = pd.period_range("2024-04", "2025-03", freq="M")
    mw = month_weights(months)
    dw = np.array([mw[months.get_loc(d.to_period("M"))] / ((days.to_period("M") == d.to_period("M")).sum()) for d in days])
    dw = dw * np.where(days.day_of_week == 6, 0.85, 1.03)          # lighter Sundays [A]
    dw = dw / dw.sum()
    rows = []
    for r in od.itertuples(index=False):
        size = RAKE_T.get(r.group, 2600.0)
        n = max(1, int(round(r.tonnes / size)))
        when = rng.choice(len(days), n, p=dw)
        t = rng.dirichlet(np.full(n, 30.0)) * r.tonnes                # rake loads vary, sum to the real annual tonnes
        rows.append(pd.DataFrame({"date": days[when], "origin_district": r.origin_district, "dest_district": r.dest_district,
                                  "group": r.group, "tonnes": t}))
    df = pd.concat(rows, ignore_index=True).sort_values("date")
    df.insert(0, "rake_id", np.arange(len(df)))
    df["synthetic"] = True
    check = abs(df.tonnes.sum() - od.tonnes.sum()) / od.tonnes.sum()
    return df, {"rakes": len(df), "tonnes_mt": round(df.tonnes.sum() / 1e6, 1), "anchor_rel_error": float(check)}


def fastag_directional(rng):
    p = pd.read_csv(DERIVED / "ihmcl_plaza_month_panel_clean.csv")
    p["ym"] = pd.PeriodIndex.from_fields(year=p.year, month=p.month, freq="M")
    p = p[p.ym.isin(sorted(p.ym.unique())[-3:])]
    classes = ["lcv_cnt", "bus_truck2_cnt", "axle3_cnt", "axle4_6_cnt", "osv_cnt"]
    out = []
    for r in p.itertuples(index=False):
        days = pd.date_range(r.ym.start_time, r.ym.end_time.normalize(), freq="D")
        for c in classes:
            n = int(getattr(r, c) or 0)
            if n <= 0:
                continue
            per_day = rng.multinomial(n, rng.dirichlet(np.full(len(days), 50.0)))
            share_a = rng.beta(20, 20)
            a = rng.binomial(per_day, share_a)
            out.append(pd.DataFrame({"date": days, "plaza_name": r.plaza_name, "vehicle_class": c[:-4],
                                     "dir_a": a, "dir_b": per_day - a}))
    df = pd.concat(out, ignore_index=True)
    df["synthetic"] = True
    real = p[classes].clip(lower=0).sum().sum()
    return df, {"rows": len(df), "plazas": int(df.plaza_name.nunique()),
                "anchor_rel_error": float(abs(df[["dir_a", "dir_b"]].sum().sum() - real) / real)}


def ewb_district_od(rng):
    cube = pd.read_parquet(OUTPUTS / "road_cube_fy2324.parquet")
    st = cube.groupby(["orig", "dest"]).point_cr.sum()
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")
    z["did"] = z.district + "|" + z.state
    z["S"] = z.state.map(norm)
    cov = pd.read_csv(DERIVED / "district_covariates.csv").set_index("did").reindex(z.did)
    w = (cov["pop"].values + 1) * (cov["osm_industrial_areas"].values + 1) * rng.lognormal(0, 0.5, len(z))
    z["w"] = w
    rows = []
    for (o, d), v in st.items():
        zo, zd = z[z.S == o], z[z.S == d]
        if zo.empty or zd.empty:
            continue                                             # e.g. OTHER TERRITORY: no districts
        so, sd = zo.w / zo.w.sum(), zd.w / zd.w.sum()
        m = np.outer(so, sd) * v * rng.lognormal(0, 0.3, (len(zo), len(zd)))
        m = m / m.sum() * v                                       # keep the real state-pair total exactly
        ii, jj = np.nonzero(m > 0.5)
        rows.append(pd.DataFrame({"origin_district": zo.did.values[ii], "dest_district": zd.did.values[jj], "value_cr": m[ii, jj]}))
    df = pd.concat(rows, ignore_index=True)
    df["synthetic"] = True
    mapped = sum(v for (o, d), v in st.items() if (z.S == o).any() and (z.S == d).any())
    return df, {"pairs": len(df), "value_lakh_cr": round(df.value_cr.sum() / 1e5, 2),
                "anchor_rel_error_after_0.5cr_cut": float(abs(df.value_cr.sum() - mapped) / mapped)}


def main(seed=0):
    rng = np.random.default_rng(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    for name, fn in [("fois_rakes", fois_rakes), ("fastag_directional", fastag_directional), ("ewb_district_od", ewb_district_od)]:
        df, info = fn(rng)
        df.to_parquet(OUT / f"{name}_synthetic.parquet", index=False)
        rep[name] = info
        print(name, info)
    rep.update({"seed": seed, "label": "SYNTHETIC, anchored to real totals; not observed data; no accuracy claims (ADR-0015)"})
    (OUT / "manifest.json").write_text(json.dumps(rep, indent=1, default=str))
    (OUT / "README.md").write_text(
        "# SYNTHETIC ULIP-style feeds (not observed data)\n\n"
        "Stand-ins for FOIS rail consignments, directional FASTag counts and district e-way bill OD, which PRAVAH "
        "cannot access yet. Generated by `pravah.synth.ulip_feeds` (seed in manifest.json), anchored to real published "
        "totals (see the module docstring). Every row has synthetic=True. Use for pipeline, UI and known-truth tests only; "
        "never for accuracy claims (ADR-0015). Replace with the real feeds when access is granted; the schemas match what "
        "the pipeline expects.\n")


if __name__ == "__main__":
    main()
