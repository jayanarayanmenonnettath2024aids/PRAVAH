# Reproducing PRAVAH

> **Status.** Fresh clone tested on a clean Linux machine (Python 3.12, uv) on 16 Dec 2026: `uv sync --locked --inexact` took about 30 s, and `pytest tests/test_smoke.py tests/test_road_assignment.py tests/test_upgrades.py` passes, with the raw-data tests skipped and a message saying why. The full evidence run needs the raw snapshot from step 3. If a step fails, please open an issue with the output.

## 1. Layout

PRAVAH expects the data folder **next to** the repository (or set `PRAVAH_DATA`):

```
workspace/
  pravah/            <- this repository
  data/
    raw/             <- public files, listed in pravah/data/MANIFEST.csv
    derived/         <- seed CSVs (see step 3)
    synthetic/ulip/  <- labelled synthetic ULIP-style feeds
```

## 2. Environment

```sh
cd pravah
uv sync --locked --inexact          # Python 3.12, exact versions from uv.lock
uv run --locked python -m pytest -q tests/test_smoke.py tests/test_road_assignment.py
```

## 3. Data

```sh
python scripts/fetch_data.py         # downloads the 873 files with a direct URL, verifies all 1,069 hashes
python scripts/fetch_data.py --check # verify only
```

196 files are marked `manual` in `data/MANIFEST.csv` (publisher portals without stable links, Excel releases behind forms, team-collected PDFs). Download them from the publisher named in the row and place them at the listed path. The script reports every missing or changed file and exits non-zero until all hashes match.

`data/derived/` needs six seed CSVs: `district_zones_v0.csv`, `ihmcl_plaza_geocoded.csv`, `ihmcl_plaza_month_panel_raw_parse.csv`, `osm_mine_areas.csv`, `cea_coal_receipts_district.csv`, `rail_icds.csv`. Their hashes are recorded in `outputs/evidence_full.json` under `derived_inputs`. Steps in the evidence run that rebuild derived tables:

| Derived output | Command |
|---|---|
| Clean FASTag plaza panel | `python -m pravah.data.ihmcl_clean` |
| Rail station table (DGCI&S Table VII) | `python -m pravah.data.rail_stations` |
| Stations and sidings placed in districts | `python -m pravah.data.rail_geo` |
| Rail district atlas | `python -m pravah.data.rail_district_atlas` |
| District covariates | `python -m pravah.data.district_covariates` |
| National road graph | `python -m pravah.data.road_network` |

## 4. Evidence

```sh
uv run --locked python -m pravah.evidence          # gated core steps
uv run --locked python -m pravah.evidence --all    # everything, 434.9 s on an arm64 laptop
```

Both write `outputs/EVIDENCE*.md` and `outputs/evidence*.json`. Each step lists its checks with expected value, tolerance and result. The run fails if any check fails.

## 5. Do not touch

- `outputs/preregistered/` holds forecasts issued before the actuals existed. Score them with `python -m pravah.experiments.preregistered score`; never regenerate them.
- Regression tolerances in `pravah.evidence` are part of the evidence. Change them only with a written reason in `docs/research/DECISIONS.md`.
