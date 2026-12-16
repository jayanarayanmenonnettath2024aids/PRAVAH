"""X2: pre-registered forecasts of state e-way bill value, written BEFORE GSTN publishes them.

A back-test can be tuned after the fact; a forecast written down before the data exists cannot.
`issue` uses the E11 rule that won the back-test (SNg: same month last year x recent 3-month
growth) on the GSTN panel as it stands, forecasts the next two unpublished months for every
state and flow (within, outgoing, incoming value, Rs crore), and writes
outputs/preregistered/ewb_<target months>_<version>_issued_<date>.json with a SHA-256 of the forecast body.
Send that hash to someone outside the team (or the team mail) to timestamp it.
`score` reruns the panel; for every issued file whose target months are now published it
writes WAPE and share CPC next to the E11 back-test range (3.0 to 4.0% WAPE at h = 1).

Run: uv run python -m pravah.experiments.preregistered issue | challenger | score
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys

import numpy as np
from ..models.seasonal import predict, RULE

from ..models.district_ipf import cpc
from ..paths import OUTPUTS
from .monthly_rollforward import COLS, panel

DIR = OUTPUTS / "preregistered"


def body_hash(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def issue(horizon=2, *, challenger=False):
    p = panel()
    months = sorted(p.index.get_level_values(0).unique())
    last = months[-1]
    states = sorted(p.index.get_level_values(1).unique())
    fc, fallbacks = {}, {}
    for col, name in COLS.items():
        A = p[col].unstack().reindex(index=months, columns=states).values
        for h in range(1, horizon + 1):
            tgt = last + h
            values, mask = predict(A, h, pooled_weight=.25 if challenger else 0.)
            fallbacks[name] = [s for s, skip in zip(states, mask) if skip]
            fc.setdefault(str(tgt), {})[name] = {s: round(float(v), 2) for s, v in zip(states, values)}
    body = {"version": RULE, "fallback_states": fallbacks, "rule": "Seasonal fallback below 0.0001 crore. SNg: x[t+h] = x[t+h-12] * sum(x[t-2..t]) / sum(x[t-14..t-12])", "last_published_month": str(last),
            "unit": "assessable value, Rs crore", "source": "GSTN e-way bill statistics, state x month", "forecasts": fc}
    if challenger:
        body.update(version="pooled-growth-25",rule="75% state growth + 25% national growth on the same three-month window, applied to the value 12 months before the target. Sparse series use seasonal fallback.")
    out = {"issued_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "sha256": body_hash(body), "body": body}
    DIR.mkdir(parents=True, exist_ok=True)
    f = DIR / f"ewb_{'_'.join(fc)}_{body['version']}_issued_{dt.date.today()}.json"
    with f.open("x") as handle:
        json.dump(out, handle, indent=1)
    print(f"wrote {f.name}  sha256 {out['sha256']}  last published {last}, targets {list(fc)}")


def score():
    p = panel()
    res = {}
    DIR.mkdir(parents=True,exist_ok=True)
    for f in sorted(DIR.glob("ewb_*_issued_*.json")):
        d = json.loads(f.read_text())
        if body_hash(d["body"]) != d["sha256"]:
            raise ValueError(f"{f.name} was edited after issue")
        for tgt, flows in d["body"]["forecasts"].items():
            if tgt not in {str(m) for m in p.index.get_level_values(0)}:
                res.setdefault(f.name, {})[tgt] = "absent from local GSTN panel"
                continue
            sc = {}
            for col, name in COLS.items():
                act = p.loc[tgt][col]
                if set(act.index) != set(flows[name]) or act.isna().any() or act.sum() <= 0:
                    raise ValueError(f"Incomplete or changed geography for {tgt}")
                pr = np.array([flows[name][s] for s in act.index])
                a = act.values
                sc[name] = {"wape": round(float(np.abs(pr - a).sum() / a.sum()), 4), "share_cpc": round(float(cpc(pr / pr.sum(), a / a.sum())), 4)}
            res.setdefault(f.name, {})[tgt] = sc
    (DIR / "scores.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"issue": issue, "challenger": lambda: issue(challenger=True), "score": score}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
