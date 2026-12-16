"""CEA Daily Coal Stock Report -> plant x day table (receipts and consumption of coal).

Source: Central Electricity Authority, Fuel Management Division, one PDF per day at
https://npp.gov.in/public-reports/cea/daily/fuel/DD-MM-YYYY/dailyCoal1-YYYY-MM-DD.pdf
(files from at least Jul 2024; about 1 to 2 days after the date). Raw files: data/raw/cea_coal_daily.

Each plant row: state, mode of transport (RAIL, RAIL-SEA, ...), capacity MW, PLF, normative
stock, daily requirement, actual stock (indigenous, import, total), % of normative,
critical flag, RECEIPT of the day and CONSUMPTION of the day ('000 t). Two layouts: the
plant name on the line above the numbers (2024) or between mode and capacity (2026).
Utility total rows ("...-Total") are skipped; their sums are used as a check.

Output: data/derived/cea_coal_daily.parquet (date, state, mode, plant, mw, receipt_kt, consumption_kt)
Run: uv run python -I -m pravah.data.cea_coal   (PDFs are untrusted input)
"""
from __future__ import annotations

import re
import subprocess

import pandas as pd

from ..paths import DERIVED, RAW

SRC = RAW / "cea_coal_daily"
NUM = re.compile(r"^-?\d+(\.\d+)?%?$")
ROW = re.compile(r"^\s*(\d{1,3})\s+(?:(\S.*?)\s{2,})?([A-Z][A-Z\-/& ]*?)\s{2,}(.*)$")
MODES = ("RAIL", "ROAD", "SEA", "BELT", "MGR", "CONVEYOR", "PIT", "ROPE", "RAIL-SEA", "RAIL-ROAD")


def states_list():
    a = pd.read_csv(RAW / "stations/geonames_admin1.txt", sep="\t", header=None)
    a = a[a[0].str.startswith("IN.")]
    return {str(s).strip().lower() for s in pd.concat([a[1], a[2]])}


def parse_text(txt: str, day: str, known_states: set[str]):
    rows, state, pending = [], None, None
    for ln in txt.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.lower() in known_states or s.lower().replace("&", "and") in known_states:
            state = s
            continue
        toks = s.split()
        mode_i = next((i for i, t in enumerate(toks[:6]) if any(t.upper().startswith(m) for m in MODES)), None)
        if toks and toks[0].isdigit() and mode_i is not None:
            nums_start = next((i for i in range(mode_i + 1, len(toks)) if NUM.match(toks[i])), None)
            if nums_start is None:
                continue
            name = " ".join(toks[mode_i + 1:nums_start]) or pending
            pre = " ".join(toks[1:mode_i])            # 2026 layout: state / GENCO before the mode
            nums = []
            for t in toks[nums_start:]:
                if t == "*":                          # critical-stock flag sits between % and receipt
                    continue
                if not NUM.match(t):
                    break
                nums.append(t)
            pct = [i for i, t in enumerate(nums) if t.endswith("%")]
            if len(pct) < 2 or len(nums) < pct[1] + 3 or nums[0].endswith("%"):
                continue
            tail = [float(x) for x in nums[pct[1] + 1:]]
            rec, con = tail[-2], tail[-1]
            rows.append({"date": day, "state": state, "genco_hint": pre, "mode": toks[mode_i].upper(), "plant": name,
                         "mw": float(nums[0]), "stock_kt": float(nums[pct[1] - 1]), "receipt_kt": rec, "consumption_kt": con})
            pending = None
        elif "-total" in s.lower().replace(" ", ""):
            state = None                              # central-sector blocks (NTPC, DVC...) carry no state
        elif not any(NUM.match(t) for t in toks) and "total" not in s.lower() and len(s) < 60:
            pending = s
    return rows


GENERIC = {"TPS", "STPS", "TPP", "STPP", "TPP", "TPSS", "EXT", "EXP", "PH", "STAGE", "PROJECT", "POWER", "THERMAL", "STATION",
           "PLANT", "UNIT", "LIMITED", "LTD", "PVT", "PRIVATE", "I", "II", "III", "IV", "V", "A", "B", "C", "D", "NEW",
           "SUPER", "PROJ", "STP", "TS", "CO", "THE", "OF", "AND", "ADANI", "COMPANY", "ENERGY", "PP", "UMPP", "CEMENT", "LIG"}


def name_key(n: str) -> frozenset:
    n = re.sub(r"[^A-Z0-9 ]", " ", str(n).upper().replace("(", " ").replace(")", " "))
    return frozenset(t for t in n.split() if t not in GENERIC and not t.isdigit() and len(t) > 1)


def candidates():
    """Coal plants with coordinates: WRI GPPD (CEA-derived names) and OSM coal plants."""
    g = pd.read_csv(RAW / "covariates/gppd.csv", low_memory=False)
    g = g[(g.country == "IND") & (g.primary_fuel == "Coal")]
    c = pd.DataFrame({"name": g.name, "lon": g.longitude, "lat": g.latitude, "mw": g.capacity_mw, "src": "gppd"})
    o = pd.read_csv(DERIVED / "osm_coal_plants.csv").dropna(subset=["name"])
    c = pd.concat([c, pd.DataFrame({"name": o.name, "lon": o.lon, "lat": o.lat, "mw": o.mw, "src": "osm"})], ignore_index=True)
    c["key"] = c.name.map(name_key)
    return c[c.key.map(len) > 0].reset_index(drop=True)


def match_plants(plants: pd.DataFrame, cand: pd.DataFrame):
    """Best candidate by token overlap (Jaccard >= 0.5, at least one shared token), ties by capacity."""
    out = []
    for _, r in plants.iterrows():
        k = name_key(r.plant)
        best, bs = None, 0.0
        for _, c in cand.iterrows():
            inter = len(k & c.key)
            if not inter:
                continue
            sc = inter / len(k | c.key) - 0.001 * abs(r.mw - c.mw) / max(r.mw, 1)
            if sc > bs:
                best, bs = c, sc
        ok = best is not None and bs >= 0.5
        out.append({"plant": r.plant, "mw": r.mw, "match": best["name"] if ok else None, "src": best["src"] if ok else None,
                    "score": round(bs, 3), "lon": best["lon"] if ok else None, "lat": best["lat"] if ok else None})
    return pd.DataFrame(out)


# Large plants whose CEA name matches no GPPD/OSM name; district from the plant's known site (manual, 12 Dec).
ALIAS = {"RAMAGUNDEM STPS": "Peddapalli|Telangana", "ADANI POWER LIMITED RAIPUR": "Raipur|Chhattisgarh",
         "SGPL TPP": "Sri Potti Sriramulu Nellore|Andhra Pradesh", "HARDUAGANJ": "Aligarh|Uttar Pradesh",
         "KODARMA": "Kodarma|Jharkhand", "OP JINDAL": "Raigarh|Chhattisgarh", "VEDANTA TPP": "Jharsuguda|Odisha",
         "YAMUNA NAGAR": "Yamunanagar|Haryana", "D.P.L.": "Paschim Barddhaman|West Bengal", "TUTICORIN": "Thoothukkudi|Tamil Nadu",
         "DSPM": "Korba|Chhattisgarh", "SABARMATI": "Ahmadabad|Gujarat", "HIRANMAYE": "Purba Medinipur|West Bengal",
         "TORANGALLU": "Bellary|Karnataka", "OPG POWER": "Thiruvallur|Tamil Nadu", "SHIRPUR": "Dhule|Maharashtra"}


def main():
    known = states_list() | {"jammu and kashmir", "delhi", "odisha", "chhattisgarh", "telangana", "uttarakhand"}
    out = []
    files = sorted(SRC.glob("dailyCoal1-*.pdf"))
    for f in files:
        day = f.stem.split("-", 1)[1]
        txt = subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, text=True).stdout
        out += parse_text(txt, day, known)
    df = pd.DataFrame(out)
    df.to_parquet(DERIVED / "cea_coal_daily.parquet", index=False)
    d = df.groupby("date").agg(plants=("plant", "size"), receipt_mt=("receipt_kt", lambda x: x.sum() / 1000),
                               consumption_mt=("consumption_kt", lambda x: x.sum() / 1000))
    print(f"{len(files)} files, {len(df)} plant-days, {df.plant.nunique()} plants")
    print(d.describe().round(2).to_string())
    print(df.groupby("mode").receipt_kt.sum().div(1000).round(1).sort_values(ascending=False).to_string())
    # plants -> coordinates -> districts; rail receipts per district (coal arriving by rail)
    from .district_covariates import assign, district_index
    pl = df.dropna(subset=["plant"]).groupby("plant").agg(mw=("mw", "max"), receipt_kt=("receipt_kt", "sum")).reset_index()
    m = match_plants(pl, candidates())
    m["district"] = assign(m.lon.fillna(0).values, m.lat.fillna(0).values, district_index())
    for k, did in ALIAS.items():
        hit = m.district.isna() & m.plant.str.upper().str.startswith(k)
        m.loc[hit, ["district", "src"]] = [did, "alias"]
    # site known, coordinates on the wrong side of a district line
    for k, did in {"DADRI (NCTPP)": "Gautam Buddha Nagar|Uttar Pradesh"}.items():
        m.loc[m.plant.str.upper().str.startswith(k), ["district", "src"]] = [did, "override"]
    m.to_csv(DERIVED / "cea_plant_match.csv", index=False)
    pl = pl.merge(m[["plant", "district"]], on="plant")
    print(f"plants matched to a district: {pl.district.notna().sum()}/{len(pl)}, receipts covered "
          f"{pl[pl.district.notna()].receipt_kt.sum() / pl.receipt_kt.sum():.1%}")
    fy = df[(df.date >= "2024-04-01") & (df.date <= "2025-03-31")]          # E17 truth year (DGCI&S FY 2024-25)
    rail = fy[fy["mode"].str.startswith("RAIL")].merge(m[["plant", "district"]], on="plant")
    days = fy.date.nunique()
    agg = pd.DataFrame({"cea_rail_receipt_kt_per_day": rail.groupby("district").receipt_kt.sum() / days,
                        "cea_receipt_kt_per_day": fy.merge(m[["plant", "district"]], on="plant").groupby("district").receipt_kt.sum() / days})
    agg.rename_axis("did").reset_index().to_csv(DERIVED / "cea_coal_receipts_district.csv", index=False)
    print(f"{days} days; {len(agg)} districts; rail receipts {agg.cea_rail_receipt_kt_per_day.sum() / 1000:.2f} Mt/day")


if __name__ == "__main__":
    main()
