"""X5: data refresh runner. Knows every source's clock, says what is stale, fetches what it can.

`status`  For each source: data as of, cadence, usual publication lag, the newest period that
          should already be out, and a status (ok / new release likely / stale). Writes
          outputs/freshness.json and outputs/FRESHNESS.md (the freshness panel).
`fetch`   Sources with a fixed public URL pattern only: CEA daily coal reports (missing days
          since the last file, 1 request/s, dated files + checksum + PROVENANCE line) and a
          Geofabrik md5 check (reports a newer OSM extract; the 1.7 GB download stays manual).
          Monthly PDFs whose URLs change each month (GSTN, IHMCL, MoPSW, coal) are listed with
          their pages for a person to fetch. Nothing here scrapes dashboards or logs in.
After a fetch, rerun the parsers and `pravah.evidence`; a release is promoted only if all
gates pass (research/Data_Refresh_Plan_2026-12-12.md).

Run: uv run python -m pravah.refresh status | fetch
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from .paths import DERIVED, OUTPUTS, RAW

TODAY = dt.date.today()
UA = "Mozilla/5.0 (PRAVAH research; public statistics)"


@dataclass
class Source:
    name: str
    cadence: str            # daily | monthly | annual
    lag_days: int           # usual delay from end of period to publication
    as_of: Callable[[], dt.date | None]
    page: str


def _month_end(y, m):
    return (pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)).date()


def _files_max(glob, rx, fmt):
    ds = []
    for f in RAW.glob(glob):
        m = re.search(rx, f.name)
        if m:
            ds.append(dt.datetime.strptime(m.group(1), fmt).date())
    return max(ds) if ds else None


def gstn_as_of():
    from .experiments.monthly_rollforward import panel
    t = panel().index.get_level_values(0).max()
    return _month_end(t.year, t.month)


def ihmcl_as_of():
    d = _files_max("team_2026-12/A5_ihmcl_fastag/IHMCL_*_20*.xlsx", r"(20\d\d-\d\d)", "%Y-%m")
    return _month_end(d.year, d.month) if d else None


def mopsw_as_of():
    d = _files_max("team_2026-12/A7_ports_ipa_mopsw/MoPSW_Major_Ports_*.pdf", r"_([A-Z][a-z]{2}_20\d\d)", "%b_%Y")
    return _month_end(d.year, d.month) if d else None


def osm_as_of():
    return _files_max("osm/india-*.osm.pbf", r"india-(\d{6})", "%y%m%d")


def annual_date(pattern):
    # Date from the named release on disk, independent of the wall clock.
    years = []
    for file in RAW.glob(pattern):
        match = re.search(r"(20[0-9]{2})[-_]+([0-9]{2})",file.name)
        if match and file.stat().st_size and (int(match[1])+1)%100 == int(match[2]):
            years.append(int(match[1])+1)
    return dt.date(max(years),3,31) if years else None


SOURCES = [
    Source("CEA daily coal stock (plant receipts)", "daily", 2,
           lambda: _files_max("cea_coal_daily/dailyCoal1-*.pdf", r"(\d{4}-\d\d-\d\d)", "%Y-%m-%d"),
           "https://npp.gov.in/public-reports/cea/daily/fuel/"),
    Source("OpenStreetMap India (Geofabrik)", "weekly", 1, osm_as_of, "https://download.geofabrik.de/asia/india.html"),
    Source("GSTN e-way bills, state x month", "monthly", 45, gstn_as_of, "https://www.gst.gov.in/download/gststatistics"),
    Source("IHMCL FASTag, plaza x vehicle class", "monthly", 25, ihmcl_as_of, "https://ihmcl.co.in/"),
    Source("MoPSW ports, monthly", "monthly", 35, mopsw_as_of, "https://shipmin.gov.in/"),
    Source("Indian Railways freight loading (PIB)", "monthly", 7, lambda: None, "https://pib.gov.in/ (Ministry of Railways)"),
    Source("Ministry of Coal monthly statistics", "monthly", 35, lambda: None, "https://coal.nic.in/"),
    Source("DGCI&S road values", "annual", 270, lambda: annual_date("dgcis_eway/eway_*.xlsx"), "https://old.dgciskol.gov.in/pub_inland.aspx"),
    Source("DGCI&S rail", "annual", 270, lambda: annual_date("dgcis_rail_river_air/rail_*/5_*.xlsx") or annual_date("dgcis_rail_river_air/rail_*/DGCIS_rail_Table_V_*.xlsx"), "https://dgciskol.gov.in/"),
    Source("MoPSW Basic Port Statistics", "annual", 270, lambda: annual_date("mopsw/BPS_*.pdf"), "https://shipmin.gov.in/"),
    Source("Coal Directory of India", "annual", 270, lambda: annual_date("coal/coal_directory_*.pdf"), "https://coal.nic.in/"),
]


def expected_latest(s: Source) -> dt.date:
    """End of the newest period that should be published by today."""
    cut = TODAY - dt.timedelta(days=s.lag_days)
    if s.cadence in ("daily", "weekly"):
        return cut
    if s.cadence == "monthly":
        last = cut if (cut + dt.timedelta(days=1)).day == 1 else cut.replace(day=1) - dt.timedelta(days=1)
        return last
    fy_end = dt.date(cut.year if (cut.month,cut.day) >= (3,31) else cut.year - 1, 3, 31)
    return fy_end


def cea_dates():
    return {dt.date.fromisoformat(f.stem[-10:]) for f in (RAW/"cea_coal_daily").glob("dailyCoal1-*.pdf")}


def status():
    rows = []
    for s in SOURCES:
        try:
            a = s.as_of()
        except Exception as e:           # a broken parser must show up, not hide the source
            a, err = None, str(e)[:80]
        else:
            err = ""
        exp = expected_latest(s)
        slack = {"daily": 2, "weekly": 7, "monthly": 0, "annual": 0}[s.cadence]
        st = "unknown (not tracked yet)" if a is None else ("ok" if a >= exp - dt.timedelta(days=slack) else
                                                            "new release likely" if (exp - a).days <= 62 + slack else "stale")
        if err:
            st = "parser error"
        rows.append({"source": s.name, "cadence": s.cadence, "data_as_of": str(a) if a else None, "expected_latest": str(exp),
                     "status": st + (f" ({err})" if err else ""), "page": s.page})
    days = cea_dates()
    if days:
        missing = [str(d.date()) for d in pd.date_range(min(days),max(days)) if d.date() not in days]
        rows[0].update(files=len(days),missing_dates=missing)
        if missing:
            rows[0]["status"] += f", {len(missing)} historical gaps"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "freshness.json").write_text(json.dumps({"checked": str(TODAY), "sources": rows}, indent=1))
    md = [f"# PRAVAH data freshness, checked {TODAY}", "", "| Source | Cadence | Data as of | Should have | Status |", "|---|---|---|---|---|"]
    md += [f"| {r['source']} | {r['cadence']} | {r['data_as_of'] or '-'} | {r['expected_latest']} | {r['status']} |" for r in rows]
    (OUTPUTS / "FRESHNESS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def fetch_cea(max_days=60, backfill=False):
    out = RAW / "cea_coal_daily"
    out.mkdir(parents=True, exist_ok=True)
    start = TODAY - dt.timedelta(days=14)
    if backfill:
        start = min(cea_dates(),default=start)
    got, day = [], start
    while day <= TODAY and len(got) < max_days:
        f = out / f"dailyCoal1-{day:%Y-%m-%d}.pdf"
        url = f"https://npp.gov.in/public-reports/cea/daily/fuel/{day:%d-%m-%Y}/{f.name}"
        if f.exists():
            day += dt.timedelta(days=1)
            continue
        temp = f.with_suffix(".pdf.part")
        r = subprocess.run(["curl", "-s", "-A", UA, "--max-time", "60", "-w", "%{http_code}", "-o", str(temp), url], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout == "200" and temp.is_file() and temp.stat().st_size > 1000 and temp.read_bytes().startswith(b"%PDF") and b"%%EOF" in temp.read_bytes()[-1024:]:
            temp.replace(f)
            got.append(f)
            with open(out / "checksums.sha256", "a") as fh:
                fh.write(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n")
        else:
            temp.unlink(missing_ok=True)
        time.sleep(1)
        day += dt.timedelta(days=1)
    if got:
        with open(out / "PROVENANCE.md", "a") as fh:
            fh.write(f"- {TODAY}: refresh fetched {len(got)} files, {got[0].stem[-10:]} to {got[-1].stem[-10:]}\n")
    print(f"CEA daily coal: fetched {len(got)} new file(s)")
    return got


def check_osm():
    r = subprocess.run(["curl", "-s", "-A", UA, "--max-time", "30", "https://download.geofabrik.de/asia/india-latest.osm.pbf.md5"],
                       capture_output=True, text=True)
    local = sorted((RAW / "osm").glob("india-*.osm.pbf.md5"))
    have = local[-1].read_text().split()[0] if local else ""
    new = r.stdout.split()[0] if r.stdout else ""
    print("OSM: " + ("up to date" if new and new == have else f"newer extract available (md5 {new[:12]})" if new else "check failed"))


def fetch():
    fetch_cea()
    check_osm()
    print("Manual (URLs change monthly): " + "; ".join(f"{s.name}: {s.page}" for s in SOURCES if s.cadence == "monthly"))
    status()


if __name__ == "__main__":
    {"status": status, "fetch": fetch, "backfill-cea": lambda: fetch_cea(backfill=True)}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
