"""Port traffic by port and commodity, FY 2024-25, placed in districts.

Source: Ministry of Ports, Shipping and Waterways, Basic Port Statistics of India 2024-25
(data/raw/mopsw/BPS_2024-25.pdf, text PDF):
  Table 2.1.3  major ports, port x principal commodity, overseas + coastal, unloaded/loaded ('000 t)
  Table 2.2.3  select non-major ports, overseas, port x commodity
  Table 2.2.4  select non-major ports, coastal, port x commodity
Ports are placed with the GeoNames gazetteer within their state. Company names are mapped to the
port town they operate [I]: GAPL = Mundra (Adani), GPPL = Pipavav, Kamarajar = Ennore,
V.O. Chidambaranar = Tuticorin, Deendayal = Kandla, JNPA = Nhava Sheva, SMPA = Kolkata/Haldia.
Output: data/derived/port_traffic_fy2425.csv (port, state, district, lon, lat, and '000 t of
coal_unloaded, coal_loaded, ore_unloaded, ore_loaded, total).

Run: uv run python -m pravah.data.ports
"""
from __future__ import annotations

import json
import re
import subprocess

import numpy as np
import pandas as pd

from ..paths import DERIVED, OUTPUTS, RAW
from .rail_geo import ST, districts, locate

PDF = RAW / "mopsw" / "BPS_2024-25.pdf"
# port label in the book -> (place to look up, state)  [I] for company names
MAJOR = [("SMPA Kolkata Dock System", "Kolkata", "WEST BENGAL"), ("SMPA Haldia Dock Complex", "Haldia", "WEST BENGAL"),
         ("Paradip Port Authority", "Paradip", "ODISHA"), ("Visakhapatnam Port Authority", "Visakhapatnam", "ANDHRA PRADESH"),
         ("Kamarajar Port Limited", "Ennur", "TAMIL NADU"), ("Chennai Port Authority", "Chennai", "TAMIL NADU"),
         ("V.O. Chidambaranar Port Authority", "Tuticorin", "TAMIL NADU"), ("Cochin Port Authority", "Kochi", "KERALA"),
         ("New Mangalore Port Authority", "Mangalore", "KARNATAKA"), ("Mormugao Port Authority", "Mormugao", "GOA"),
         ("Jawahar Lal Nehru Port Authority", "Nhava", "MAHARASHTRA"), ("Mumbai Port Authority", "Mumbai", "MAHARASHTRA"),
         ("Deendayal Port Authority", "Kandla", "GUJARAT")]
ALIAS = {"GAPL": "Mundra", "GPPL": "Pipavav", "MULDWARKA": "Mul Dwarka", "KRISHNAPATINAM": "Krishnapatnam",
         "KOZIKODEBEYPORE": "Beypore", "KOZIKODABEYPORE": "Beypore", "KOVALAMVIZHINJAM": "Vizhinjam",
         "KAKINADAANCHORAGEPORT": "Kakinada", "KAKINADADEEPWATERPORT": "Kakinada", "KAKINADAANCHORAGE": "Kakinada",
         "KAKINADADEEPWATER": "Kakinada", "ULWABELAPUR": "Belapur", "THIRUKKADAIYUR": "Tharangambadi", "RAWAPORT": "Rawa",
         "OLDMANGALORE": "Mangalore", "ENNORE": "Ennur", "NHAVASHEVA": "Nhava", "MAGDALLA": "Magdalla", "NAVLAKHI": "Navlakhi", "NAVALAKHI": "Navlakhi"}
NUM = r"-?\d+"
# GeoNames hit a same-named village for these; the port's district from the port authority's address [I]
DISTRICT_FIX = {"Nhava": "Raigarh|Maharashtra", "Gangavaram": "Visakhapatnam|Andhra Pradesh",
                "Belapur": "Thane|Maharashtra", "Rawa": "East Godavari|Andhra Pradesh", "Mumbai": "Mumbai|Maharashtra"}


def _lines():
    return subprocess.run(["pdftotext", "-layout", str(PDF), "-"], capture_output=True, text=True, check=True).stdout.splitlines()


def _kind(label):
    l = label.lower()
    if "coal" in l:
        return "coal"
    if "iron ore" in l or l.strip().startswith("ore") or "ore/pellet" in l:
        return "ore"
    return None


def major(L):
    i0 = next(i for i, l in enumerate(L) if "Table 2.1.3" in l)
    rows, port = [], None
    for l in L[i0:i0 + 520]:
        hit = next((m for m in MAJOR if m[0] in l), None)
        if "Jawahar Lal Nehru" in l:
            hit = MAJOR[10]
        if "All Ports" in l and "Tonnes" in l:
            port = None
            continue
        if hit:
            port = hit
            continue
        m = re.match(r"^\s*([A-Za-z][A-Za-z &/\.\-]+?)\s{2,}(.*)$", l)
        if not m or port is None:
            continue
        nums = [int(x) for x in re.findall(NUM, m.group(2))]
        if len(nums) < 17:
            continue
        lab = m.group(1).strip()
        u = nums[12] + nums[15]
        ld = nums[13] + (nums[16] if len(nums) > 16 else 0)
        rows.append((port[1], port[2], lab, u, ld))
    return pd.DataFrame(rows, columns=["place", "state", "label", "unloaded", "loaded"])


def non_major(L, title):
    i0 = next(i for i, l in enumerate(L) if title in l)
    i1 = next(i for i in range(i0 + 5, len(L)) if re.search(r"Table 2\.2\.\d", L[i]) and title not in L[i])
    rows, state, port = [], None, None
    for l in L[i0:i1]:
        s = l.strip()
        if re.fullmatch(r"[A-Z][A-Z ]{2,}", s):
            state = "TAMIL NADU" if s.replace(" ", "") == "TAMILNADU" else s
            continue
        mp = re.match(r"^\s*(?:\d+\s*[\.\)]\s*)?([A-Z][A-Za-z\-/ ]*?)\s+(" + NUM + r"[\s\d\-]*)$", l)
        if mp and (_kind(mp.group(1)) or mp.group(1).upper().startswith(("TOTAL", "OTHER", "POL", "CONTAINER", "FERTI", "FOOD", "IRON", "EDIBLE", "SALT", "ORE"))):
            mp = None
        if mp:
            port = mp.group(1).strip()
            nums = [int(x) for x in re.findall(NUM, mp.group(2))]
            if len(nums) >= 3:
                rows.append((port, state, "Total", nums[-3], nums[-2]))
            continue
        mc = re.match(r"^\s*[a-z]\s*\)\s*([A-Za-z][A-Za-z &/\.\-]*?)\s+(" + NUM + r"[\s\d\-]*)$", l)
        if mc and port:
            nums = [int(x) for x in re.findall(NUM, mc.group(2))]
            if len(nums) >= 3:
                rows.append((port, state, mc.group(1).strip(), nums[-3], nums[-2]))
    df = pd.DataFrame(rows, columns=["place", "state", "label", "unloaded", "loaded"])
    key = df.place.str.upper().str.replace(r"[^A-Z]", "", regex=True)
    df["place"] = [ALIAS.get(k, p) for k, p in zip(key, df.place)]
    return df


def geonames():
    adm1 = {r[0].split(".")[1]: r[1] for r in (l.rstrip("\n").split("\t") for l in open(ST / "geonames_admin1.txt")) if r[0].startswith("IN.")}
    g = pd.read_csv(ST / "geonames_IN/IN.txt", sep="\t", header=None, quoting=3, low_memory=False,
                    usecols=[2, 3, 4, 5, 7, 10, 14], names=["ascii", "alt", "lat", "lon", "fcode", "adm1", "pop"])
    g = g[g.fcode.astype(str).str.match(r"PRT|PPL|HBR|PPLA|PPLC")].copy()
    g["state"] = g.adm1.astype("Int64").astype(str).str.zfill(2).map(adm1).fillna("").str.upper().str.replace("ORISSA", "ODISHA")
    g["key"] = g.ascii.str.upper().str.replace(r"[^A-Z]", "", regex=True)
    g["prio"] = np.where(g.fcode.astype(str).str.startswith(("PRT", "HBR")), 0, 1)
    return g


def place(df):
    g = geonames()
    out = []
    for p, s in df[["place", "state"]].drop_duplicates().itertuples(index=False):
        k = re.sub(r"[^A-Z]", "", p.upper())
        c = g[(g.key == k) & (g.state == str(s).upper())]
        if c.empty:
            c = g[(g.key.str.startswith(k)) & (g.state == str(s).upper())]
        if c.empty and str(s).upper() == "GOA" and k == "CUDDALORE":
            continue
        if c.empty:
            alt = g[g.state == str(s).upper()]
            c = alt[alt.alt.fillna("").str.upper().str.contains(rf"(?:^|,){re.escape(p.upper())}(?:,|$)")]
        c = c.sort_values(["prio", "pop"], ascending=[True, False])
        out.append((p, s, *(c.iloc[0][["lon", "lat"]].tolist() if len(c) else [np.nan, np.nan])))
    return pd.DataFrame(out, columns=["place", "state", "lon", "lat"])


def main():
    L = _lines()
    parts = [major(L), non_major(L, "Table 2.2.3"), non_major(L, "Table 2.2.4")]
    df = pd.concat(parts, ignore_index=True)
    df["kind"] = df.label.map(_kind)
    tot = df[df.label.str.lower().str.startswith("total")].groupby(["place", "state"])[["unloaded", "loaded"]].sum().sum(axis=1).rename("total")
    k = df[df.kind.notna()].pivot_table(index=["place", "state"], columns="kind", values=["unloaded", "loaded"], aggfunc="sum").fillna(0)
    k.columns = [f"{b}_{a}" for a, b in k.columns]
    t = k.join(tot, how="outer").fillna(0).reset_index()
    pl = place(t)
    t = t.merge(pl, on=["place", "state"], how="left")
    dist, _ = districts()
    ok = t.lon.notna()
    t.loc[ok, "district"] = locate(t.loc[ok, ["lon", "lat"]].values, dist)
    t["district"] = [DISTRICT_FIX.get(p, d) for p, d in zip(t.place, t.district)]
    t = t[(t.total > 0) & ~t.place.str.contains("/|^[A-Z ]+$", regex=True)].reset_index(drop=True)
    for c in ("coal_unloaded", "coal_loaded", "ore_loaded", "ore_unloaded"):
        bad = t[t[c] > t.total * 1.001]
        assert bad.empty, (c, bad[["place", c, "total"]].values.tolist())
    t.to_csv(DERIVED / "port_traffic_fy2425.csv", index=False)
    chk = {"major_total_mt": round(t[t.place.isin([m[1] for m in MAJOR])].total.sum() / 1e3, 2), "book_major_total_mt": 854.86}
    rep = {**chk, "ports": len(t), "placed_in_district": int(t.district.notna().sum()),
           "total_mt": round(t.total.sum() / 1e3, 1), "coal_unloaded_mt": round(t.get("coal_unloaded", pd.Series([0])).sum() / 1e3, 1),
           "coal_loaded_mt": round(t.get("coal_loaded", pd.Series([0])).sum() / 1e3, 1),
           "ore_loaded_mt": round(t.get("ore_loaded", pd.Series([0])).sum() / 1e3, 1),
           "unplaced": t[t.district.isna()].place.tolist(),
           "top_coal_unloading": t.nlargest(8, "coal_unloaded")[["place", "district", "coal_unloaded"]].values.tolist()}
    (OUTPUTS / "ports_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
