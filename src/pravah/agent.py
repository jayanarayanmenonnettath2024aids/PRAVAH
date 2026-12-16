"""PRAVAH analyst: a local small LLM that answers freight questions only through PRAVAH's own functions.

The model (Qwen3.5-4B via Ollama, Apache-2.0, runs offline on a laptop) never answers numbers from
memory: it must call a tool, and the system prompt tells it to say "not in PRAVAH data" otherwise.
Every tool returns rows from PRAVAH outputs with their source, period and uncertainty band.

Tools
  find_name           resolve a state, district or commodity name to PRAVAH's spelling
  road_flow           inter-state road value (Rs crore, FY 2023-24 e-way bill cube) with 5-95% band
  top_commodities     a state's largest outgoing or incoming road commodities
  top_partners        a state's largest road trading partners
  district_rail       observed rail tonnes leaving or arriving at a district (FY 2024-25, DGCI&S stations)
  road_distance       truck road km and hours between two districts (OSM graph)
  evidence            the gated headline results and what they mean

Use:  uv run python -m pravah.agent "How much cement moves by road from Andhra Pradesh to Tamil Nadu?"
Eval: uv run python -m pravah.agent --eval      (questions with answers computed by code)
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import time
import urllib.request
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import dgcis
from .paths import DERIVED, OUTPUTS

MODEL = "qwen3.5:4b"
HOST = "http://127.0.0.1:11434"
SYSTEM = """You are PRAVAH's freight analyst for India. Answer ONLY with numbers returned by the tools in this
conversation. Never use outside knowledge for numbers. First resolve names with find_name when unsure.
State the period and unit (e.g. "Rs crore, FY 2023-24, road" or "tonnes, FY 2024-25, rail") and the
5-95% band when the tool gives one. If the tools cannot answer, reply exactly: "Not in PRAVAH data."
Keep answers to 1-3 sentences."""


# ---------- data ----------
@lru_cache(None)
def cube():
    return pd.read_parquet(OUTPUTS / "road_cube_fy2324.parquet")


@lru_cache(None)
def chapter_names():
    df = pd.read_excel(dgcis.ROAD_XLSX, sheet_name=2, header=None)
    out = {}
    for r in range(len(df)):
        ch = pd.to_numeric(df.iloc[r, 1], errors="coerce")
        if pd.notna(ch) and isinstance(df.iloc[r, 2], str):
            out[int(ch)] = df.iloc[r, 2].strip()
    return out


@lru_cache(None)
def atlas():
    return pd.read_csv(DERIVED / "rail_district_od_fy2425.csv")


@lru_cache(None)
def zones():
    z = pd.read_csv(DERIVED / "district_zones_v0.csv")
    z["did"] = z.district + "|" + z.state
    return z


def _best(q, options):
    up = {o.upper(): o for o in options}
    if q.upper() in up:
        return up[q.upper()]
    sub = [o for o in options if q.upper() in o.upper()]
    if len(sub) == 1:
        return sub[0]
    m = difflib.get_close_matches(q.upper(), list(up), n=1, cutoff=0.6)
    return up[m[0]] if m else None


def _state(q):
    return _best(q, sorted(set(cube().orig) | set(cube().dest)))


def _district(q):
    """'Korba', 'Raigarh, Chhattisgarh' or 'Raigarh|Chhattisgarh'. None if not found or ambiguous."""
    q = q.replace(",", "|").strip()
    dids = zones().did.tolist()
    if "|" in q:
        n, s = [x.strip() for x in q.split("|", 1)]
        st = _best(s, sorted(zones().state.unique()))
        return _best(f"{n}|{st}", dids) if st else None
    same = [d for d in dids if d.split("|")[0].upper() == q.upper()]
    if len(same) > 1:
        return None
    return _best(q, [d.split("|")[0] for d in dids]) and next(
        d for d in dids if d.split("|")[0] == _best(q, [d.split("|")[0] for d in dids]))


def _district_options(q):
    return [d for d in zones().did if d.split("|")[0].upper() == q.split(",")[0].split("|")[0].strip().upper()]


def _chapter(q):
    if q is None or str(q).strip() == "":
        return None
    if str(q).strip().isdigit():
        return int(q)
    names = chapter_names()
    hit = _best(q, list(names.values()))
    if hit is None:   # word match, e.g. "cement" -> chapter 25
        hit = next((v for v in names.values() if re.search(rf"\b{re.escape(q.upper())}", v.upper())), None)
    return next((k for k, v in names.items() if v == hit), None)


# ---------- tools ----------
def find_name(name: str, kind: str = "any") -> dict:
    out = {}
    if kind in ("any", "state"):
        out["state"] = _state(name)
    if kind in ("any", "district"):
        out["district"] = _district(name)
        if out["district"] is None and _district_options(name):
            out["district_options"] = _district_options(name)
            out["hint"] = "name is in several states; pass 'name|state' to the next tool"
    if kind in ("any", "commodity"):
        ch = _chapter(name)
        out["commodity"] = {"chapter": ch, "name": chapter_names().get(ch)} if ch else None
    return out


def road_flow(origin_state: str, dest_state: str, commodity: str = "") -> dict:
    o, d, ch = _state(origin_state), _state(dest_state), _chapter(commodity)
    if not o or not d:
        return {"error": "state not found", "origin": o, "dest": d}
    c = cube()
    s = c[(c.orig == o) & (c.dest == d)]
    if ch:
        s = s[s.chapter == ch]
    return {"origin": o, "dest": d, "commodity": chapter_names().get(ch, "all commodities"),
            "value_rs_crore": round(float(s.point_cr.sum()), 1),
            "band_5_95_rs_crore": [round(float(s.p05_cr.sum()), 1), round(float(s.p95_cr.sum()), 1)] if ch else None,
            "period": "FY 2023-24", "mode": "road (e-way bills)", "source": "PRAVAH Ledger cube from DGCI&S tables"}


def top_commodities(state: str, direction: str = "out", n: int = 5) -> dict:
    s = _state(state)
    if not s:
        return {"error": "state not found"}
    c = cube()
    g = c[c.orig == s] if direction == "out" else c[c.dest == s]
    t = g.groupby("chapter").point_cr.sum().nlargest(int(n))
    return {"state": s, "direction": "outgoing" if direction == "out" else "incoming", "period": "FY 2023-24", "mode": "road",
            "rows": [{"commodity": chapter_names().get(k, str(k)), "value_rs_crore": round(float(v), 1)} for k, v in t.items()]}


def top_partners(state: str, direction: str = "out", n: int = 5) -> dict:
    s = _state(state)
    if not s:
        return {"error": "state not found"}
    c = cube()
    g = c[c.orig == s].groupby("dest") if direction == "out" else c[c.dest == s].groupby("orig")
    t = g.point_cr.sum().nlargest(int(n))
    return {"state": s, "direction": "to" if direction == "out" else "from", "period": "FY 2023-24", "mode": "road",
            "rows": [{"partner": k, "value_rs_crore": round(float(v), 1)} for k, v in t.items()]}


def district_rail(district: str, direction: str = "out", n: int = 5) -> dict:
    d = _district(district)
    if not d:
        return {"error": "district not found or ambiguous", "options": _district_options(district)}
    a = atlas()
    g = a[a.origin_district == d] if direction == "out" else a[a.dest_district == d]
    other = "dest_district" if direction == "out" else "origin_district"
    top = g.groupby(other).tonnes.sum().nlargest(int(n))
    return {"district": d, "direction": "leaving" if direction == "out" else "arriving", "period": "FY 2024-25", "mode": "rail",
            "total_tonnes": round(float(g.tonnes.sum())), "by_group": {k: round(float(v)) for k, v in g.groupby("group").tonnes.sum().nlargest(4).items()},
            "top_partners": [{"district": k, "tonnes": round(float(v))} for k, v in top.items()],
            "note": "observed: only stations placed in districts (70% of rail tonnes)", "source": "DGCI&S Table VII via PRAVAH atlas"}


def road_distance(district_a: str, district_b: str) -> dict:
    a, b = _district(district_a), _district(district_b)
    if not a or not b:
        return {"error": "district not found or ambiguous; give 'name, state'",
                "options": _district_options(district_a if not a else district_b)}
    z = zones().did.tolist()
    i, j = z.index(a), z.index(b)
    km, hr = np.load(DERIVED / "district_road_km.npy"), np.load(DERIVED / "district_road_hr.npy")
    return {"from": a, "to": b, "road_km": round(float(km[i, j])), "truck_hours": round(float(hr[i, j]), 1),
            "source": "OSM motorway/trunk/primary graph, Dec 2026; speeds 60/50/40 km/h are assumptions"}


def evidence(topic: str = "") -> dict:
    e = json.load(open(OUTPUTS / "evidence.json"))
    rows = []
    for st in e.get("steps", []):
        for c in st.get("checks", []):
            rows.append({"id": st.get("id"), "claim": c.get("claim"), "value": round(float(c.get("got")), 4), "passed": c.get("pass_")})
    if topic:
        rows = [r for r in rows if topic.lower() in (str(r["claim"]) + str(r["id"])).lower()] or rows
    return {"checked_results": rows[:20], "source": "outputs/evidence.json (pravah.evidence)"}


TOOLS = {f.__name__: f for f in [find_name, road_flow, top_commodities, top_partners, district_rail, road_distance, evidence]}
SPECS = [
    {"name": "find_name", "description": "Resolve a state, district or commodity to PRAVAH's spelling.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "kind": {"type": "string", "enum": ["any", "state", "district", "commodity"]}}, "required": ["name"]}},
    {"name": "road_flow", "description": "Road freight value between two states (Rs crore, FY 2023-24), optionally for one commodity.",
     "parameters": {"type": "object", "properties": {"origin_state": {"type": "string"}, "dest_state": {"type": "string"}, "commodity": {"type": "string"}}, "required": ["origin_state", "dest_state"]}},
    {"name": "top_commodities", "description": "Largest road commodities leaving (out) or entering (in) a state, FY 2023-24.",
     "parameters": {"type": "object", "properties": {"state": {"type": "string"}, "direction": {"type": "string", "enum": ["out", "in"]}, "n": {"type": "integer"}}, "required": ["state"]}},
    {"name": "top_partners", "description": "Largest road trading partner states of a state, FY 2023-24.",
     "parameters": {"type": "object", "properties": {"state": {"type": "string"}, "direction": {"type": "string", "enum": ["out", "in"]}, "n": {"type": "integer"}}, "required": ["state"]}},
    {"name": "district_rail", "description": "Observed rail tonnes leaving (out) or arriving (in) at a district, FY 2024-25, with top partner districts.",
     "parameters": {"type": "object", "properties": {"district": {"type": "string"}, "direction": {"type": "string", "enum": ["out", "in"]}, "n": {"type": "integer"}}, "required": ["district"]}},
    {"name": "road_distance", "description": "Truck road distance (km) and time (hours) between two districts.",
     "parameters": {"type": "object", "properties": {"district_a": {"type": "string"}, "district_b": {"type": "string"}}, "required": ["district_a", "district_b"]}},
    {"name": "evidence", "description": "PRAVAH's checked accuracy results (back-tests, district test, routing).",
     "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}}},
]


def _chat(messages):
    body = {"model": MODEL, "stream": False, "think": False, "messages": messages,
            "tools": [{"type": "function", "function": s} for s in SPECS], "options": {"temperature": 0, "seed": 0, "num_ctx": 8192}}
    req = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["message"]


def ask(question: str, max_steps: int = 6, trace: list | None = None) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for _ in range(max_steps):
        m = _chat(msgs)
        msgs.append(m)
        calls = m.get("tool_calls") or []
        if not calls:
            return m.get("content", "").strip()
        for c in calls:
            fn, args = c["function"]["name"], c["function"].get("arguments") or {}
            try:
                res = TOOLS[fn](**args) if fn in TOOLS else {"error": f"unknown tool {fn}"}
            except TypeError as ex:
                res = {"error": str(ex)}
            if trace is not None:
                trace.append({"tool": fn, "args": args})
            msgs.append({"role": "tool", "tool_name": fn, "content": json.dumps(res, default=str)})
    return "Not in PRAVAH data."


# ---------- evaluation: answers computed by code ----------
def eval_set():
    c = cube()
    rng = np.random.default_rng(0)
    pairs = c.groupby(["orig", "dest"]).point_cr.sum().nlargest(60).index.tolist()
    qs = []
    for o, d in [pairs[i] for i in rng.choice(len(pairs), 6, replace=False)]:
        qs.append((f"What was the total road freight value from {o.title()} to {d.title()}?", road_flow(o, d)["value_rs_crore"]))
    for o, d, ch in c.nlargest(200, "point_cr").sample(5, random_state=1)[["orig", "dest", "chapter"]].values:
        nm = chapter_names()[ch].split(";")[0].split(",")[0].title()
        qs.append((f"How much {nm} moved by road from {o.title()} to {d.title()}?", road_flow(o, d, str(ch))["value_rs_crore"]))
    for s in ["GUJARAT", "MAHARASHTRA", "TAMIL NADU", "KARNATAKA"]:
        r = top_commodities(s, "out", 1)["rows"][0]
        qs.append((f"What is the biggest commodity leaving {s.title()} by road, and its value?", r["value_rs_crore"]))
    for s in ["UTTAR PRADESH", "HARYANA"]:
        r = top_partners(s, "in", 1)["rows"][0]
        qs.append((f"Which state sends the most road freight to {s.title()}, and how much?", r["value_rs_crore"]))
    for d in ["Korba", "Jharsuguda", "Dhanbad"]:
        qs.append((f"How many tonnes of rail freight left {d} district?", district_rail(d, "out")["total_tonnes"]))
    for a, b in [("Pune", "Nagpur"), ("Korba", "Raigarh, Chhattisgarh"), ("Lucknow", "Patna")]:
        qs.append((f"What is the road distance in km from {a} to {b}?", road_distance(a, b)["road_km"]))
    refuse = ["What will the diesel price be in March 2027?", "How many trucks are registered in Bihar?",
              "What is the GDP of Kerala?"]
    return qs, refuse


def eval_set_fresh():
    """Written after the fixes above, never used for tuning: new pairs, phrasings, commodity words, traps."""
    c = cube()
    pairs = c.groupby(["orig", "dest"]).point_cr.sum()
    pairs = pairs[pairs > 5000].index.tolist()
    rng = np.random.default_rng(7)
    qs = []
    for o, d in [pairs[i] for i in rng.choice(len(pairs), 4, replace=False)]:
        qs.append((f"Give me the value of goods trucked from {o.title()} into {d.title()} in 2023-24.", road_flow(o, d)["value_rs_crore"]))
    for o, d, word, ch in [("GUJARAT", "MAHARASHTRA", "cement", 25), ("ODISHA", "WEST BENGAL", "iron and steel", 72),
                           ("PUNJAB", "HARYANA", "cereals", 10), ("MAHARASHTRA", "KARNATAKA", "pharmaceutical products", 30)]:
        qs.append((f"How much {word} went by road from {o.title()} to {d.title()}?", road_flow(o, d, str(ch))["value_rs_crore"]))
    for st in ["KERALA", "BIHAR"]:
        r = top_commodities(st, "in", 1)["rows"][0]
        qs.append((f"What does {st.title()} bring in most by road, and worth how much?", r["value_rs_crore"]))
    r = top_partners("WEST BENGAL", "out", 1)["rows"][0]
    qs.append(("Where does West Bengal send most of its road freight, and how much?", r["value_rs_crore"]))
    for d in ["Visakhapatnam", "Bellary"]:
        qs.append((f"How much rail freight arrived in {d} district, in tonnes?", district_rail(d, "in")["total_tonnes"]))
    for a, b in [("Jaipur", "Ahmedabad"), ("Bilaspur, Chhattisgarh", "Nagpur")]:
        qs.append((f"How far is it by road from {a} to {b}?", road_distance(a, b)["road_km"]))
    refuse = ["What was the road freight value from Gujarat to Nepal?", "How many tonnes of rail freight left Mumbai airport?",
              "Which company owns the most trucks in India?"]
    return qs, refuse


def _nums(text):
    """Numbers in an answer, with 'million', 'lakh', 'crore' (when not a Rs unit) applied."""
    mult = {"million": 1e6, "lakh": 1e5, "billion": 1e9}
    out = []
    for m in re.finditer(r"(\d[\d,]*\.?\d*)\s*(million|lakh|billion)?", text, flags=re.I):
        v = float(m.group(1).replace(",", ""))
        out.append(v * mult.get((m.group(2) or "").lower(), 1.0))
    return out


def run_eval(fresh=False):
    qs, refuse = eval_set_fresh() if fresh else eval_set()
    rows, t0 = [], time.time()
    for q, truth in qs:
        tr = []
        a = ask(q, trace=tr)
        ok = any(abs(x - truth) <= max(0.01 * abs(truth), 1.0) for x in _nums(a))
        rows.append({"q": q, "truth": truth, "answer": a, "correct": ok, "tools": [t["tool"] for t in tr]})
        print(("OK  " if ok else "MISS"), q, "|", a[:140], flush=True)
    for q in refuse:
        a = ask(q)
        ok = "not in pravah data" in a.lower()
        rows.append({"q": q, "truth": "refuse", "answer": a, "correct": ok, "tools": []})
        print(("OK  " if ok else "MISS"), q, "|", a[:140], flush=True)
    n_num = len(qs)
    rep = {"model": MODEL, "questions": len(rows),
           "numeric_correct": sum(r["correct"] for r in rows[:n_num]), "numeric_total": n_num,
           "refusals_correct": sum(r["correct"] for r in rows[n_num:]), "refusals_total": len(refuse),
           "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
           "seconds": round(time.time() - t0), "rows": rows}
    (OUTPUTS / ("agent_eval_fresh.json" if fresh else "agent_eval.json")).write_text(json.dumps(rep, indent=1, default=str))
    print({k: v for k, v in rep.items() if k != "rows"})
    return rep


if __name__ == "__main__":
    if sys.argv[1:2] == ["--eval"]:
        run_eval(fresh="--fresh" in sys.argv)
    else:
        print(ask(" ".join(sys.argv[1:])))
