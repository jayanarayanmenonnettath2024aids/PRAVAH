"""Place more rail sidings in districts: a small LLM reads the name, an embedding model matches it.

Why. After `rail_geo`, 30% of rail tonnes sit at stations we cannot place. Most are private
sidings named after a company or plant ("PRIVATE SIDING OF M/S TATA STEEL LIMITED", "SHRI
SINGAJI THERMAL POWER PLANT SIDING"), not a place.

How. Two small open models, run locally with Ollama:
  1. Qwen3.5-4B (Apache-2.0) READS each name and returns JSON: kind of site, company, plant or
     mine name, and place words. Place words must appear in the name (checked), so the model
     cannot invent a location. It never gives coordinates.
  2. Qwen3-Embedding-0.6B (Apache-2.0) MATCHES that reading against named real sites in the
     same state: WRI power plants, OSM works, industrial areas, quarries and mines.
  A match is kept only when the best score clears a threshold and every candidate close to it
  lies in the same district. The threshold is chosen on half of the stations whose location
  is already known (from OSM/datameet codes) and its accuracy is reported on the other half.

Cache. Model replies go to data/derived/llm_station_reading.jsonl and embeddings to
data/derived/embed_cache.npz, so reruns (and the evidence runner) need no model.
Output: data/derived/rail_siding_matches.csv (code, state, lon, lat, score, cand_name),
outputs/rail_siding_reader.json. `rail_geo` uses the matches as its last placement step.

Run (needs `ollama serve`): uv run python -m pravah.data.rail_siding_reader
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request

import numpy as np
import pandas as pd

from ..paths import DERIVED, OUTPUTS, RAW
from ..zones import DGCIS_TO_GB
from .rail_geo import districts, locate, norm_state, point_states

LLM = "qwen3.5:4b"
EMB = "qwen3-embedding:0.6b"
HOST = "http://127.0.0.1:11434"
SCHEMA = {"type": "object", "properties": {
    "site_name": {"type": "string"},
    "company": {"type": "string"},
    "place_words": {"type": "array", "items": {"type": "string"}}},
    "required": ["site_name", "company", "place_words"]}
# site type by keyword rule (transparent; the 4B model labelled types poorly in tests)
KIND_RULES = [
    ("coal mine colliery", r"COLLIER|COALFIELD|\bOCP\b|\bSILO\b|\b(MCL|SECL|CCL|BCCL|ECL|NCL|WCL|SCCL)\b|COAL MINE|MINES?\b.*COAL"),
    ("thermal power plant", r"THERMAL|\bT\.?P\.?S\b|\bSTPP\b|\bTPP\b|POWER|\bNTPC\b|GENCO|\bSEB\b|\bMSEB\b|\bRSEB\b|VIDYUT|\bMGR\b"),
    ("steel plant", r"STEEL|ISPAT|\bIRON\b|\bSAIL\b|\bJSW\b|\bJSPL\b|METALIKS"),
    ("cement plant", r"CEMENT|NUVOCO|ULTRA ?TECH|ACC\b|AMBUJA|SHREE|DALMIA|RAMCO"),
    ("aluminium or metal plant", r"ALUMIN|VEDANTA|HINDALCO|NALCO|SMELTER|ZINC|COPPER"),
    ("iron ore mine", r"\bORE\b|MINES?\b"),
    ("port", r"HARBOUR|\bPORT\b|JETTY|DOCK"),
    ("fertilizer or chemical plant", r"FERTILI[SZ]|CHEMICAL|\bIFFCO\b|\bKRIBHCO\b|UREA"),
    ("refinery or oil depot", r"REFINER|\bIOC|\bBPCL\b|\bHPCL\b|PETROL|OIL\b|\bPOL\b"),
    ("container depot", r"\bICD\b|CONTAINER|\bCFS\b|CONCOR|LOGISTIC"),
    ("food grain depot", r"\bFCI\b|FOOD|GRAIN"),
]


def kind_of(name):
    up = name.upper()
    return next((k for k, rx in KIND_RULES if re.search(rx, up)), "")


PROMPT = """You read names of Indian railway freight stations and private sidings from an official table.
Return JSON only. Fields:
- company: the operating company, expanded if it is a well-known abbreviation (MCL = Mahanadi Coalfields Ltd,
  SECL = South Eastern Coalfields Ltd, NTPC, SAIL, MSEB = Maharashtra State Electricity Board), else "".
- site_name: the plant, mine, colliery or project name as written (e.g. "Shri Singaji Thermal Power Plant",
  "Lingaraj silo"), else "".
- place_words: town, village or area names that appear in the text. Copy them exactly. Do not add places
  that are not written in the text. Empty list if none.
Name: {name}
State: {state}"""


def _post(path, body, timeout=300):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def read_name(name, state):
    r = _post("/api/chat", {"model": LLM, "stream": False, "think": False, "format": SCHEMA,
                            "options": {"temperature": 0, "seed": 0, "num_ctx": 2048},
                            "messages": [{"role": "user", "content": PROMPT.format(name=name, state=state)}]})
    out = json.loads(r["message"]["content"])
    up = name.upper()
    out["place_words"] = [p for p in out.get("place_words", []) if p and p.upper() in up]   # extractive only
    return out


def readings(st):
    path = DERIVED / "llm_station_reading.jsonl"
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            d = json.loads(line)
            cache[(d["name"], d["state"])] = d
    todo = [(n, s) for n, s in zip(st.name, st.state) if (n, s) not in cache]
    t0 = time.time()
    with open(path, "a") as f:
        for i, (n, s) in enumerate(todo):
            d = {"name": n, "state": s, "model": LLM, **read_name(n, s)}
            cache[(n, s)] = d
            f.write(json.dumps(d) + "\n")
            if i % 100 == 0:
                print(f"read {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    return cache


def candidates():
    rows = []
    g = pd.read_csv(RAW / "covariates/gppd.csv")
    g = g[g.country == "IND"]
    for r in g.itertuples():
        rows.append(("gppd", f"{r.primary_fuel} power plant: {r.name}. Owner: {r.owner if isinstance(r.owner, str) else ''}",
                     r.name, r.longitude, r.latitude))
    for f, kind in [("osm_works.json", "works"), ("osm_landuse_industrial.json", "industrial area"),
                    ("osm_quarry_mines.json", "mine or quarry")]:
        for e in json.load(open(RAW / "covariates" / f))["elements"]:
            t = e.get("tags", {})
            if not t.get("name"):
                continue
            lon, lat = (e["lon"], e["lat"]) if "lon" in e else (e.get("center", {}).get("lon"), e.get("center", {}).get("lat"))
            if lon is None:
                continue
            extra = " ".join(x for x in [t.get("operator"), t.get("product"), t.get("industrial"), t.get("resource")] if x)
            rows.append(("osm", f"{kind}: {t['name']}. {extra}".strip(), t["name"], lon, lat))
    c = pd.DataFrame(rows, columns=["src", "text", "cname", "lon", "lat"]).drop_duplicates(["text", "lon", "lat"])
    c["gb_state"] = point_states(c.lon.values, c.lat.values)
    dist, _ = districts()
    c["district"] = locate(c[["lon", "lat"]].values, dist)
    return c.dropna(subset=["gb_state", "district"]).reset_index(drop=True)


def embed(texts, prefix=""):
    path = DERIVED / "embed_cache.npz"
    cache = dict(np.load(path, allow_pickle=True)) if path.exists() else {}
    keys = [hashlib.sha1((EMB + prefix + t).encode()).hexdigest() for t in texts]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    for b in range(0, len(todo), 64):
        idx = todo[b:b + 64]
        v = _post("/api/embed", {"model": EMB, "input": [prefix + texts[i] for i in idx]})["embeddings"]
        for i, e in zip(idx, v):
            cache[keys[i]] = np.asarray(e, dtype=np.float32)
    if todo:
        np.savez(path, **cache)
    M = np.stack([cache[k] for k in keys])
    return M / np.linalg.norm(M, axis=1, keepdims=True)


QUERY = "Instruct: Find the industrial site, power plant or mine this railway siding serves.\nQuery: "


def query_text(d):
    parts = [kind_of(d["name"]), d["site_name"], d["company"], " ".join(d["place_words"])]
    return " | ".join(p for p in parts if p)


def best_match(qv, cand_v, c, state_gb, margin=0.02, k=5):
    m = np.flatnonzero(c.gb_state.values == state_gb)
    if len(m) == 0:
        return None
    s = cand_v[m] @ qv
    o = np.argsort(-s)[:k]
    top = s[o[0]]
    close = m[o[s[o] >= top - margin]]
    if c.district.values[close].tolist().count(c.district.values[m[o[0]]]) != len(close):
        return ("ambiguous", float(top))
    j = m[o[0]]
    return (j, float(top))


def main(seed=0, target_precision=0.90):
    t0 = time.time()
    st = pd.read_csv(DERIVED / "rail_station_geo.csv")
    dg = {norm_state(k): v for k, v in DGCIS_TO_GB.items()}
    st["dg_gb"] = st.state.map(lambda s: dg.get(norm_state(s)))
    # calibration: plant-like names already placed (by code, or by the gazetteer step, itself 95% right on
    # known stations): agreement with these "silver" labels, not true accuracy
    sid_like = st.name.str.upper().str.contains(r"SIDING|SDG|M/S|LTD|LIMITED|PLANT|COLLIERY|MINE|POWER|STEEL|CEMENT|PORT|HARBOUR")
    known = st[st.district.notna() & sid_like].copy()
    todo = st[st.district.isna() & st.dg_gb.notna()].copy()
    rd = readings(pd.concat([known, todo]))
    c = candidates()
    cv = embed(c.text.tolist())
    print(f"candidates {len(c)}  {time.time() - t0:.0f}s", flush=True)

    def run(df):
        q = [query_text(rd[(n, s)]) for n, s in zip(df.name, df.state)]
        qv = embed(q, QUERY)
        res = [best_match(qv[i], cv, c, g) for i, g in enumerate(df.dg_gb)]
        df = df.assign(query=q, hit=[None if r is None or r[0] == "ambiguous" else r[0] for r in res],
                       score=[np.nan if r is None else r[1] for r in res],
                       ambiguous=[r is not None and r[0] == "ambiguous" for r in res])
        df["pred_district"] = [c.district.values[int(h)] if pd.notna(h) else None for h in df.hit]
        return df

    kn = run(known)
    rng = np.random.default_rng(seed)
    half = rng.random(len(kn)) < 0.5
    A, B = kn[half & kn.hit.notna()], kn[~half & kn.hit.notna()]
    grid = np.round(np.arange(0.30, 0.95, 0.01), 2)

    def prec(df, tau):
        s = df[df.score >= tau]
        return (s.pred_district == s.district).mean() if len(s) else np.nan, len(s)
    ok = [t for t in grid if prec(A, t)[1] >= 10 and prec(A, t)[0] >= target_precision]
    tau = float(min(ok)) if ok else float("inf")
    pB, nB = prec(B, tau)
    un = run(todo)
    acc = un[(un.score >= tau) & un.hit.notna()].copy()
    acc["lon"] = [c.lon.values[int(h)] for h in acc.hit]
    acc["lat"] = [c.lat.values[int(h)] for h in acc.hit]
    acc["cand_name"] = [c.cname.values[int(h)] for h in acc.hit]
    acc[["code", "name", "state", "query", "cand_name", "score", "lon", "lat", "tonnes"]].to_csv(DERIVED / "rail_siding_matches.csv", index=False)
    T = st.tonnes.sum()
    rep = {"llm": LLM, "embedding": EMB, "candidates": len(c), "calibration_stations": len(kn),
           "threshold": tau, "target_precision": target_precision,
           "holdout_agreement_with_placed": round(float(pB), 4) if nB else None, "holdout_n": int(nB),
           "unplaced_stations": len(todo), "newly_placed": len(acc), "ambiguous_skipped": int(un.ambiguous.sum()),
           "tonnes_share_newly_placed": round(float(acc.tonnes.sum() / T), 4),
           "examples": acc.nlargest(15, "tonnes")[["name", "state", "cand_name", "score"]].round(3).values.tolist(),
           "seconds": round(time.time() - t0)}
    (OUTPUTS / "rail_siding_reader.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    main()
