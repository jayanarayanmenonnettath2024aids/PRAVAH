"""One command rebuilds PRAVAH's evidence from public releases and declared derived inputs (E13).

    uv run python -m pravah.evidence            # real-data results (E1-E5, E9-E12)
    uv run python -m pravah.evidence --all      # + synthetic known-truth tests (E6)

Each step runs in its own process, from the raw files in data/raw and the derived
plaza geocodes in data/derived. The runner records wall time, hashes every raw input
(SHA-256), and checks each headline number against the value in the Final Report.
A number that moves past its tolerance fails the run: the report and the code
cannot drift apart silently. Writes outputs/EVIDENCE.md and outputs/evidence.json.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime

from .paths import OUTPUTS, RAW, DERIVED


def _j(name):
    return json.load(open(OUTPUTS / name))


def _row(rows, **kw):
    return next(r for r in rows if all(r[k] == v for k, v in kw.items()))


# (id, label, module, args, [(claim, getter, expected, tolerance)])
STEPS = [
    ("E2", "Ledger audit: DGCI&S vs GSTN", "pravah.experiments.ledger_audit", [], [
        ("FY23 clean-state log correlation (outgoing)", lambda: _j("ledger_audit.json")["2022-23"]["corr_log_unflagged"]["out"], 0.9996, 0.002)]),
    ("E1/E9", "Road back-test FY23 -> FY24", "pravah.experiments.road_backtest", [], [
        ("CPC, last year fixed, published totals", lambda: _row(_j("road_backtest.json")["results"], margins="oracle_margins", estimator="P3_last_year_fixed")["cpc_inter"], 0.944, 0.005),
        ("CPC, gravity, published totals", lambda: _row(_j("road_backtest.json")["results"], margins="oracle_margins", estimator="P1_gravity")["cpc_inter"], 0.870, 0.005),
        ("CPC, last year fixed, GSTN shares", lambda: _row(_j("road_backtest.json")["results"], margins="gstn_shares_known_total", estimator="P3_last_year_fixed")["cpc_inter"], 0.862, 0.005),
        ("flagged interstate cells", lambda: _j("road_backtest.json")["flagged_inter_count"], 2, 0),
        ("flagged share of matched FY23 interstate value", lambda: _j("road_backtest.json")["flagged_share_matched_fy23_inter_value"], 0.76877, .0001),
        ("flagged share of full FY23 interstate value", lambda: _j("road_backtest.json")["flagged_share_full_fy23_inter_value"], 0.57002, .0001),
        ("GSTN current-year totals with previous scaling", lambda: _row(_j("road_backtest.json")["results"], margins="gstn_forecast_margins", estimator="P3_last_year_fixed")["cpc_inter"], .773, .001)]),
    ("E3", "Rail commodity-cube recovery", "pravah.experiments.rail_recovery", ["rail"], [
        ("CPC, target-derived commodity trip length", lambda: _j("rail_recovery.json")["results"]["E5 3-D Furness, gravity seed (commodity TLD)"]["CPC"], 0.847, 0.005),
        ("CPC, World Bank-style gravity", lambda: _j("rail_recovery.json")["results"]["E1 gravity (O_k,I_k) + aggregate TLD"]["CPC"], 0.678, 0.005)]),
    ("E23", "Annual rail reconstruction with prior history", "pravah.experiments.rail_history", [], [
        (f"{fy} {key} CPC",lambda i=i,key=key: _j("rail_history.json")["results"][i][key],value,.0002)
        for i,(fy,values) in enumerate([("2022-23",(.8748,.82585,.94723)),("2023-24",(.889,.82609,.95517)),("2024-25",(.90031,.83261,.95091))])
        for key,value in zip(("persistence","margins_only","historical_ipf"),values)]),
    ("E4", "River repeat", "pravah.experiments.rail_recovery", ["river"], []),
    ("cube", "National road commodity cube FY24", "pravah.experiments.road_cube", [], [
        ("interstate value in Other Territory", lambda: _j("road_cube_summary.json")["other_territory_share_of_interstate"], .295, .001)]),
    ("ihmcl", "Clean FASTag plaza panel", "pravah.data.ihmcl_clean", [], []),
    ("E10a", "FASTag PDF parse vs IHMCL Excel (Apr-Nov 2026)", "pravah.experiments.ihmcl_parse_check", [], [
        ("matched plaza-months",lambda: _j("ihmcl_parse_check.json")["cleaned_parse_vs_xlsx"]["matched_by_name"],8522,0),
        ("exact plaza-row match, cleaned parse", lambda: _j("ihmcl_parse_check.json")["cleaned_parse_vs_xlsx"]["exact_row_match_share"], 0.9998, 0.001)]),
    ("E10", "E-way bills vs FASTag heavy trucks", "pravah.experiments.monthly_fusion", [], [
        ("YoY corr heavy trucks vs e-way bill count", lambda: _j("monthly_fusion.json")["corr_yoy"]["heavy_vs_ewb_n"], 0.534, 0.01)]),
    ("E10b", "Plaza cross-check", "pravah.experiments.plaza_crosscheck", [], []),
    ("rail", "Parse DGCI&S station table (Table VII)", "pravah.data.rail_stations", [], []),
    ("geo", "Place stations and sidings in districts", "pravah.data.rail_geo", [], [
        ("endpoint tonne share placed", lambda: _j("rail_geo_report.json")["tonnes_share_in_district"], 0.766, .001)]),
    ("geochk", "Station placement check on known stations", "pravah.experiments.rail_geo_check", [], [
        ("same district, known-location stations", lambda: _j("rail_geo_check.json")["same_district_share"], 0.9451, 0.01)]),
    ("atlas", "Rail atlas with reviewed district matches", "pravah.data.rail_district_atlas", [], [
        ("tonnes mapped at both ends",lambda: _j("rail_district_atlas.json")["placed_both_ends_share"], .5933,.0001),
        ("original mapped share",lambda: _j("rail_district_atlas.json")["original_pair_coverage"],.48997,.0001)]),
    ("cov", "District covariates (Kontur, OSM, WRI, GeoNames)", "pravah.data.district_covariates", [], []),
    ("E17", "REAL district test: rail, held-out states", "pravah.experiments.rail_district_test", [], [
        ("district OD CPC, mixture of proxies", lambda: _j("rail_district_test.json")["results"]["mixture"]["cpc_district_od"], .2078,.0002),
        ("district OD CPC, population shares", lambda: _j("rail_district_test.json")["results"]["population"]["cpc_district_od"], .049,.0002),
        ("diagnostic CPC, true district totals", lambda: _j("rail_district_test.json")["results"]["oracle_district_totals"]["cpc_district_od"], .4677,.0002)]),
    ("E19", "Coal: DGCI&S rail vs Ministry of Coal despatch", "pravah.experiments.coal_crosscheck", [], [
        ("rail share of inter-state coal despatch", lambda: _j("coal_crosscheck.json")["inter_state_rail_share"], 0.869, 0.01),
        ("pair-share overlap (CPC)", lambda: _j("coal_crosscheck.json")["cpc_pair_shares"], 0.7577, 0.01)]),
    ("E11", "Monthly roll-forward of state totals", "pravah.experiments.monthly_rollforward", [], [
        (f"{series} h={h} {metric}", lambda series=series,h=h,metric=metric: _row(
            _j("monthly_rollforward.json")["summary"], series=series,h=h,method="SNg_seasonal_x_recent_growth")[metric],
         value,.0002)
        for series,values in {"outgoing":[(.0303,.09883,.12524),(.0331,.06954,.1243),(.0348,.07128,.13901)],
                              "incoming":[(.0329,.09047,.17481),(.0403,.08176,.14874),(.0421,.10096,.15476)],
                              "within":[(.0398,.10695,.14505),(.044,.09478,.15556),(.0512,.10667,.17604)]}.items()
        for h,row in enumerate(values,1) for metric,value in zip(("wape","p90_wape","max_wape"),row)]),
    ("issued", "Check local forecast hashes and available actuals", "pravah.experiments.preregistered", ["score"], [ 
        ("forecast bodies present",lambda: int(len(_j("preregistered/scores.json"))>=2),1,0),
        ("pooled within-state mean WAPE h=1",lambda: _row(_j("monthly_rollforward.json")["summary"],series="within",h=1,method="pooled_25")["mean_wape"],.054327,.0001)]),
    ("planner", "Offline corridor planner", "pravah.planner", [], [
        ("embedded model data",lambda: int("const data=[" in (OUTPUTS/"PRAVAH_Planner.html").read_text()),1,0)]),
    ("E12", "Western DFC scenario vs reference", "pravah.experiments.scenario_wdfc", [], [
        ("base rail Mt in FY2023-24",lambda: _j("scenario_wdfc.json")["base_rail_Mt"],69.66565,.001),
        ("median illustrative Mt diverted per year", lambda: _j("scenario_wdfc.json")["diverted_Mt_per_yr"][1], 6.39406, .001)]),
]
SYNTH = [
    ("road", "OSM national road graph, district road km and hours", "pravah.data.road_network", [], [
        ("network km, motorway+trunk+primary", lambda: _j("road_network.json")["network_km"], 368800, 2000)]),
    ("E18", "Route assignment vs FASTag heavy trucks", "pravah.experiments.road_assignment", [], [
        ("positive-load test sites", lambda: _row(_j("road_assignment.json")["results"],flows="published_DGCIS")["positive_load_test"],93,0),
        ("all test sites", lambda: _row(_j("road_assignment.json")["results"],flows="published_DGCIS")["test_plazas"],142,0),
        ("held-out plaza log corr, positive loads only", lambda: _row(_j("road_assignment.json")["results"], flows="published_DGCIS")["logcorr_test"], 0.2924, 0.002)]),
    ("E24", "Grouped plaza validation", "pravah.experiments.plaza_validation", [], [
        ("held-out state median CPC, local peak and class",lambda: _j("plaza_validation.json")["results"]["nearby_class"]["cpc"],.666,.005),
        ("state holdout median WAPE",lambda: _j("plaza_validation.json")["results"]["nearby_class"]["wape"],.69451,.001),
        ("mean baseline",lambda: _j("plaza_validation.json")["results"]["mean"]["cpc"],.6191,.001)]),
    ("E6", "Synthetic district recovery (12 worlds)", "pravah.experiments.synth_road_recovery", ["3", "0.6"], []),
]


def sha(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(n):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    steps = STEPS + (SYNTH if "--all" in argv else [])
    OUTPUTS.mkdir(parents=True,exist_ok=True)
    t_all = time.time()
    inputs = ["district_zones_v0.csv","ihmcl_plaza_geocoded.csv","ihmcl_plaza_month_panel_raw_parse.csv",
              "osm_mine_areas.csv","cea_coal_receipts_district.csv","rail_icds.csv"]
    prebuilt = {f:sha(DERIVED/f) for f in inputs}
    root = OUTPUTS.parent
    code = list((root/"src").rglob("*.py"))+[root/"src/pravah/planner.html",root/"uv.lock",root/"pyproject.toml"]
    source = {str(f.relative_to(root)):sha(f) for f in code}
    log, ok_all = [], True
    for sid, label, mod, args, checks in steps:
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", mod, *args], capture_output=True, text=True)
        dt = time.time() - t0
        res = dict(id=sid, label=label, cmd=f"python -m {mod} {' '.join(args)}".strip(), seconds=round(dt, 1),
                   exit=p.returncode, checks=[])
        if p.returncode != 0:
            res["stderr_tail"] = p.stderr[-800:]
            ok_all = False
        for claim, get, exp, tol in checks if p.returncode == 0 else []:
            try:
                got = float(get())
                good = abs(got - exp) <= tol
            except Exception as e:  # noqa: BLE001
                got, good = repr(e), False
            ok_all &= good
            res["checks"].append(dict(claim=claim, expected=exp, got=got, tol=tol, pass_=good))
        log.append(res)
        if p.returncode:
            print(f"FAILED {sid}: {res['stderr_tail']}",flush=True)
            break
        passed = all(c["pass_"] for c in res["checks"])
        print(f"[{'ok' if passed else 'FAIL'}] {sid:6s} {label:42s} {dt:7.1f}s",
              *[f"\n         {'PASS' if c['pass_'] else 'FAIL'} {c['claim']}: {c['got']:.4g} (report {c['expected']})"
                if isinstance(c["got"], float) else f"\n         FAIL {c['claim']}: {c['got']}" for c in res["checks"]])
    total = time.time() - t_all
    raw = sorted(p for p in RAW.rglob("*") if p.is_file() and not p.name.startswith("."))
    hashes = {str(p.relative_to(RAW)): sha(p) for p in raw}
    meta = dict(when=datetime.now().isoformat(timespec="seconds"), machine=platform.platform(),
                processor=platform.processor() or platform.machine(), python=platform.python_version(),
                total_seconds=round(total, 1), all_pass=bool(ok_all), raw_files=len(hashes))
    json.dump(dict(meta=meta, steps=log, raw_sha256=hashes, derived_inputs=prebuilt, code_sha256=source), open(OUTPUTS / "evidence.json", "w"), indent=1)
    md = [f"# PRAVAH evidence run\n\n{meta['when']} on {meta['machine']} ({meta['processor']}), Python {meta['python']}. "
          f"Total {total:.0f} s. Raw input files hashed: {len(hashes)}. Result: {'ALL PASS' if ok_all else 'FAILURES'}.\n",
          "| Step | What | Seconds | Headline checks |", "|---|---|---|---|"]
    for r in log:
        cs = "<br>".join(f"{c['claim']}: {c['got']:.6g} ({'pass' if c['pass_'] else 'FAIL'})" if isinstance(c["got"], float)
                       else f"{c['claim']}: error" for c in r["checks"]) or ("ran" if r["exit"] == 0 else "FAILED")
        md.append(f"| {r['id']} | {r['label']} | {r['seconds']} | {cs} |")
    if "--all" in argv:
        (OUTPUTS/"evidence_full.json").write_bytes((OUTPUTS/"evidence.json").read_bytes())
        (OUTPUTS/"EVIDENCE_FULL.md").write_text("\n".join(md)+"\n")
    (OUTPUTS / "EVIDENCE.md").write_text("\n".join(md) + "\n")
    print(f"\ntotal {total:.1f}s  all_pass={ok_all}  -> outputs/EVIDENCE.md")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
