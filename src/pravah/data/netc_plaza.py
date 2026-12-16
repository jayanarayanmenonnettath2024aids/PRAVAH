"""Parse the NETC Plaza Master (netc.org.in, Oct 2026) into a plaza table with coordinates.

Input: data/raw/npci/netc_plaza_master_oct26_lines.tsv: one text run per line,
`page \t x \t y \t text`, extracted from the PDF content streams (Excel export).
Each record's Plaza Code sits at x~76; wrapped cells sit on the code's baseline or up to ~22 pt above it.
"""
from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd

from ..paths import RAW, DERIVED

COLS = [(60, "code"), (100, "name"), (160, "ctype"), (210, "subtype"), (255, "ptype"),
        (310, "state"), (360, "city"), (410, "operator"), (460, "geo")]


def _col(x: float):
    c = None
    for x0, n in COLS:
        if x >= x0 - 6:
            c = n
    return c


def parse(path=RAW / "npci" / "netc_plaza_master_oct26_lines.tsv") -> pd.DataFrame:
    pages = defaultdict(list)
    for line in open(path, encoding="latin-1"):
        p, x, y, t = line.rstrip("\n").split("\t", 3)
        pages[int(p)].append((float(x), float(y), t))
    recs = []
    for p, L in pages.items():
        anchors = [{"code": t.strip(), "y": y, "f": defaultdict(list)} for x, y, t in L
                   if _col(x) == "code" and re.fullmatch(r"\s*\d{3,7}\s*", t)]
        for x, y, t in L:
            c = _col(x)
            if c in (None, "code") or y > 700:
                continue
            cand = [(y - a["y"], a) for a in anchors if -2 <= y - a["y"] <= 22]
            if not cand:
                cand = [(a["y"] - y, a) for a in anchors if 0 < a["y"] - y <= 16]
            if cand:
                min(cand, key=lambda z: z[0])[1]["f"][c].append((y, t))
        for a in anchors:
            r = {"code": a["code"], "page": p}
            for k, v in a["f"].items():
                parts = [t for _, t in sorted(v, key=lambda z: -z[0])]
                r[k] = ("".join(parts) if k in ("geo", "state", "city") else " ".join(parts))
                r[k] = re.sub(r"\s+", " ", r[k]).strip()
            recs.append(r)
    df = pd.DataFrame(recs)
    nums = df["geo"].fillna("").str.findall(r"-?\d{1,3}\.\d+")
    df["lat"] = nums.map(lambda n: float(n[0]) if len(n) >= 2 else None)
    df["lon"] = nums.map(lambda n: float(n[1]) if len(n) >= 2 else None)
    bad = ~df.lat.between(6, 37.5) | ~df.lon.between(68, 98)
    swap = bad & df.lon.between(6, 37.5) & df.lat.between(68, 98)
    df.loc[swap, ["lat", "lon"]] = df.loc[swap, ["lon", "lat"]].values
    df["geo_ok"] = df.lat.between(6, 37.5) & df.lon.between(68, 98)
    df["state"] = df["state"].str.replace(" ", "", regex=False)
    return df


if __name__ == "__main__":
    df = parse()
    DERIVED.mkdir(parents=True, exist_ok=True)
    df.to_csv(DERIVED / "netc_plaza_master_oct26.csv", index=False)
    print(len(df), "plazas;", int(df.geo_ok.sum()), "with valid coordinates")
    print(df.ptype.value_counts().head(), df.state.value_counts().head(8), sep="\n")
    print(df.sample(5, random_state=1)[["code", "name", "state", "city", "lat", "lon"]])
