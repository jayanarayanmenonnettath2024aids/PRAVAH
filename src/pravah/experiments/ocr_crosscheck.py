"""E20: a vision OCR model as an independent second reader of a parsed table.

GLM-OCR (0.9B, MIT, via Ollama) reads rendered page images of Basic Port Statistics 2024-25
Table 2.1.3 (major ports x commodity, 18 numbers per row). Its numbers are compared, cell by
cell, with the text-layer parse (pdftotext -layout) that pravah.data.ports uses.
Agreement means two independent readers (text layer, pixels) give the same table.
Disagreements are listed for a person to check against the printed page.

Run (Ollama server up, `ollama pull glm-ocr`): uv run python -m pravah.experiments.ocr_crosscheck
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import requests

from ..data.ports import MAJOR, PDF
from ..paths import OUTPUTS

HOST = "http://127.0.0.1:11434"
MODEL = "glm-ocr"


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def pages():
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(PDF)], capture_output=True, text=True).stdout).group(1))
    out = []
    for p in range(1, n + 1):
        t = subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(PDF), "-"], capture_output=True, text=True).stdout
        if "Table 2.1.3" in t and any(m[0] in t for m in MAJOR) or ("Table 2.1.3" in t and "Jawahar Lal Nehru" in t):
            if text_rows(t):
                out.append((p, t))
    return out


def text_rows(t):
    rows = {}
    for l in t.splitlines():
        m = re.match(r"^\s*([A-Za-z][A-Za-z &/\.\-]+?)\s{2,}([\d\s\-]+)$", l)
        if m:
            nums = [int(x) for x in re.findall(r"\d+", m.group(2))]
            if len(nums) == 18:
                rows[norm(m.group(1))] = nums
    return rows


def ocr(png):
    r = requests.post(f"{HOST}/api/generate", json={
        "model": MODEL, "prompt": "Table Recognition:", "stream": False,
        "images": [base64.b64encode(Path(png).read_bytes()).decode()], "options": {"temperature": 0, "num_predict": 8192, "num_ctx": 16384}}, timeout=900)
    r.raise_for_status()
    return r.json()["response"]


def ocr_rows(text):
    """Rows of an HTML table from GLM-OCR. Empty cells stay as None so columns do not shift."""
    import html
    rows = {}
    for tr in re.findall(r"<tr>(.*?)</tr>", text, flags=re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)]
        if len(cells) < 2 or not re.match(r"[A-Za-z]", cells[0]) or cells[0].lower() in ("commodity", "unloaded"):
            continue
        vals = [int(c.replace(",", "")) if re.fullmatch(r"-?[\d,]+", c) else None for c in cells[1:]]
        rows[norm(cells[0])] = vals
    return rows


def main(limit=None):
    t0 = time.time()
    res, diffs = [], []
    pg = pages()[:limit] if limit else pages()
    with tempfile.TemporaryDirectory() as d:
        for p, t in pg:
            port = next((m[1] for m in MAJOR if m[0] in t), "JNPA")
            subprocess.run(["pdftoppm", "-r", "150", "-png", "-f", str(p), "-l", str(p), "-singlefile", str(PDF), f"{d}/p"], check=True)
            raw = ocr(f"{d}/p.png")
            a, b = text_rows(t), ocr_rows(raw)
            cells = same = rows_full = 0
            for k, v in a.items():
                w = b.get(k)
                cells += len(v)
                if w is None:
                    diffs.append(dict(page=p, port=port, row=k, problem="row missing in OCR"))
                    continue
                ok = sum(x == y for x, y in zip(v, w)) if len(w) == len(v) else 0
                same += ok
                rows_full += ok == len(v)
                if ok < len(v):
                    diffs.append(dict(page=p, port=port, row=k, text=v, ocr=w))
            res.append(dict(page=p, port=port, rows=len(a), rows_ocr=len(b), rows_identical=rows_full, cells=cells, cells_same=same,
                            seconds=round(time.time() - t0)))
            print(res[-1], flush=True)
    C = sum(r["cells"] for r in res)
    S = sum(r["cells_same"] for r in res)
    out = dict(model=MODEL, source=str(PDF.name), pages=len(res), rows=sum(r["rows"] for r in res),
               rows_identical=sum(r["rows_identical"] for r in res), cells=C, cells_same=S,
               cell_agreement=round(S / max(C, 1), 4), seconds=round(time.time() - t0), per_page=res, disagreements=diffs[:60])
    (OUTPUTS / "ocr_crosscheck.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("per_page", "disagreements")})


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
