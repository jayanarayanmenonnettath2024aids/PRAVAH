"""E19, independent check of the rail coal table against the Ministry of Coal's own despatch table.

Coal Directory of India 2024-25 (Coal Controller's Organisation, Ministry of Coal), Table 4.21:
raw coal despatch from source state to destination state, FY 2024-25, all modes, million tonnes.
DGCI&S rail Table V (same year): rail tonnes by state pair, chapter 27 (mineral fuels).
Two agencies, two collection systems. If PRAVAH's rail inputs are sound, rail coal should be
a large and structurally similar part of all coal despatch for each state pair.

Run: uv run python -m pravah.experiments.coal_crosscheck
"""
from __future__ import annotations

import json
import re
import subprocess

import numpy as np
import pandas as pd

from ..data import dgcis
from ..paths import OUTPUTS, RAW
from .ledger_audit import norm

SRC = ["ASSAM", "CHHATTISGARH", "JAMMU & KASHMIR", "JHARKHAND", "MADHYA PRADESH", "MAHARASHTRA", "ODISHA",
       "TELANGANA", "UTTAR PRADESH", "WEST BENGAL"]
NUM = re.compile(r"\d+\.\d{3}")


def table_421():
    pdf = RAW / "coal" / "coal_directory_2024-25.pdf"
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout.splitlines()
    i0 = next(i for i, l in enumerate(txt) if "Table 4.21 : Raw Coal Despatch Source State" in l)
    allrow = next(l for l in txt[i0:i0 + 60] if l.strip().startswith("All India"))
    centers = [m.start() + len(m.group()) for m in NUM.finditer(allrow)][:11]     # right edges: 10 sources + total
    rows = []
    for l in txt[i0:i0 + 60]:
        m = re.match(r"^([A-Za-z][A-Za-z &]+?)\s{2,}", l)
        if not m or m.group(1).strip() in ("Destination", "State", "All India", "Share"):
            continue
        dest = m.group(1).strip()
        for n in NUM.finditer(l):
            k = int(np.argmin([abs(n.start() + len(n.group()) - c) for c in centers]))
            if k < 10:
                rows.append((SRC[k], dest.upper(), float(n.group())))
    df = pd.DataFrame(rows, columns=["orig", "dest", "mt"])
    df["dest"] = df.dest.replace({"TAMILNADU": "TAMIL NADU"})
    total = float(NUM.findall(allrow)[10])
    return df, total


def main():
    coal, total = table_421()
    assert abs(coal.mt.sum() - total) < 0.05, (coal.mt.sum(), total)
    r = dgcis.rail_state_chapter_cube()
    r = r[r.chapter == 27].groupby(["orig", "dest"]).tonnes.sum().reset_index()
    r["orig"], r["dest"] = r.orig.map(norm), r.dest.map(norm)
    coal["orig"], coal["dest"] = coal.orig.map(norm), coal.dest.map(norm)
    m = coal.merge(r.groupby(["orig", "dest"]).tonnes.sum().reset_index(), on=["orig", "dest"], how="left").fillna(0)
    m["rail_mt"] = m.tonnes / 1e6
    big = m[m.mt >= 1.0]
    lc = float(np.corrcoef(np.log1p(big.mt), np.log1p(big.rail_mt))[0, 1])
    share = float(m.rail_mt.sum() / m.mt.sum())
    a, b = m.mt / m.mt.sum(), m.rail_mt / m.rail_mt.sum()
    cpc = float(np.minimum(a, b).sum())                      # shares already sum to 1
    x = m[m.orig != m.dest]
    inter_share = float(x.rail_mt.sum() / x.mt.sum())
    xb = x[x.mt >= 1.0]
    inter_lc = float(np.corrcoef(np.log1p(xb.mt), np.log1p(xb.rail_mt))[0, 1])
    out = {"coal_despatch_total_mt": round(total, 3), "pairs": len(m), "pairs_ge_1mt": len(big),
           "rail_chapter27_on_these_pairs_mt": round(float(m.rail_mt.sum()), 1),
           "rail_share_of_coal_despatch": round(share, 4), "log_corr_pairs_ge_1mt": round(lc, 4),
           "cpc_pair_shares": round(cpc, 4),
           "inter_state_rail_share": round(inter_share, 4), "inter_state_log_corr_ge_1mt": round(inter_lc, 4),
           "intra_state_rail_share": round(float(m[m.orig == m.dest].rail_mt.sum() / m[m.orig == m.dest].mt.sum()), 4),
           "largest_gaps": m.assign(gap=m.mt - m.rail_mt).nlargest(6, "gap")[["orig", "dest", "mt", "rail_mt"]].round(2).values.tolist(),
           "note": "chapter 27 also holds coke, lignite and petroleum by rail; coal despatch includes road, MGR conveyor and sea"}
    (OUTPUTS / "coal_crosscheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
