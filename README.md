# PRAVAH: India's Real-Time Freight Flow Model

<!-- After pushing, replace jayanarayanmenonnettath2024aids/PRAVAH with the GitHub path to turn on the badge -->
[![ci](https://github.com/jayanarayanmenonnettath2024aids/PRAVAH/actions/workflows/ci.yml/badge.svg)](https://github.com/jayanarayanmenonnettath2024aids/PRAVAH/actions/workflows/ci.yml)
[![licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

**NLDSL DigiTwin Grand Challenge 2026 · Freight Transport Model, Sector A (Transport Modelling, Demand Forecasting & Network Optimisation) · Team NOVACORE, Sri Eshwar College of Engineering**

India measures freight in three different ways: e-way bills record value in rupees, FASTag records vehicles at toll plazas, and rail, port and coal data record tonnes. None of these alone says what moves from where to where. PRAVAH audits each source and reconciles them into a single **state × state × commodity × mode** flow table. It then rolls that flow table forward month by month, downscales it to districts as ranges, assigns road flows to the toll-plaza network and compares a Western DFC scenario against a reference case.

Today it runs on public releases. The institutions that would deploy it (GSTN, NPCI/IHMCL, CRIS FOIS through ULIP, and the National Transport Data Repository under ITLA) already hold the same streams in real time, and PRAVAH's inputs are designed to take those feeds once connected. Until then the real-time path is shown only on **labelled synthetic** ULIP-style feeds.

**Why PRAVAH.** PRAVAH is a national freight model: it estimates what moves between places, by which mode and route, and tests projects against a baseline. What sets it apart is the foundation. It audits India's official freight releases against each other and reconciles them before modelling, so its flows stay consistent with published totals (every adjustment logged), and every headline number ships with a gated check. Its reconciled totals can also anchor other freight models.

Each result below carries one of three labels: **REAL** (public data, held out), **SYNTHETIC** (known-truth test) or **SCENARIO** (assumed parameters).

## Results

Every number comes from a file in `outputs/` written by the gated evidence run on 12 Dec 2026 (`outputs/evidence_full.json`, all checks pass). The full audit, including claims we dropped, is in [docs/CLAIMS_AUDIT.md](docs/CLAIMS_AUDIT.md).

| Claim | Value | Label | File | Re-run |
|---|---|---|---|---|
| Rail commodity detail of every state pair, FY2024-25 inter-state table (1,049.5 Mt), rebuilt from published pair and state totals: PRAVAH 3-D Furness (uniform seed) vs proportional split vs World Bank-style gravity. Reconstruction comparison; the methods receive different totals. E5 (0.8468) uses target-derived trip lengths and is a reference only | CPC **0.8326** vs 0.6977 vs 0.6783 | REAL | `outputs/rail_recovery.json` | `python -m pravah.experiments.rail_recovery rail` |
| Road state-pair table FY2023-24 rebuilt from FY2022-23 structure and FY2023-24 published state totals, vs gravity with the same totals | CPC **0.9437** vs 0.8703 | REAL | `outputs/evidence_full.json` (E1/E9) | `python -m pravah.experiments.road_backtest` |
| Cross-source audit: DGCI&S vs GSTN, clean states, FY23 outgoing | log correlation **0.9996**; 2 flagged inter-state cells hold 76.9% of matched value | REAL | `outputs/ledger_audit.json`, `outputs/road_backtest.json` | `python -m pravah.experiments.ledger_audit` |
| FY2023-24 road cube: inter-state value booked to "Other Territory" | **29.5%**; pair matrix ₹103.53 vs state totals ₹104.29 lakh crore | REAL | `outputs/road_cube_summary.json` | `python -m pravah.experiments.road_cube` |
| Monthly roll-forward of state e-way bill value, 1 month ahead (outgoing), median over 43 monthly backtests | WAPE **0.0303** vs 0.0898 same-month-last-year | REAL | `outputs/monthly_rollforward.json` | `python -m pravah.experiments.monthly_rollforward` |
| Coal cross-check: DGCI&S rail vs Ministry of Coal despatch | pair-share CPC **0.7577** | REAL | `outputs/evidence_full.json` (E19) | `python -m pravah.experiments.coal_crosscheck` |
| District rail OD, held-out states | CPC **0.2078** (population-share baseline 0.049; ceiling with true district totals 0.4677) | REAL | `outputs/evidence_full.json` (E17) | `python -m pravah.experiments.rail_district_test` |
| Route assignment vs FASTag heavy trucks, held-out plazas | log correlation **0.2924** (93 of 142 sites with positive load) | REAL | `outputs/evidence_full.json` (E18) | `python -m pravah.experiments.road_assignment` |
| Route assignment with route spread (E18b, new experiment), mean of 5 held-out splits | log correlation **0.3366** vs 0.2674 baseline; 0.3118 vs 0.2725 with whole regions held out | REAL | `outputs/plaza_improvement.json` | `python -m pravah.experiments.plaza_improvement` |
| Toll plazas located | 882 of 1,360 (64.9%), carrying 71.6% of truck transactions | REAL | `outputs/plaza_geocoding_summary.json` | `python -m pravah.data.ihmcl_clean` |
| Western DFC vs reference, 4,000 draws | **6.39** Mt/yr diverted (P5 2.65, P95 14.75); corridor CO₂ −3.87% (P5 −8.36%, P95 −1.59%) | SCENARIO | `outputs/scenario_wdfc.json` | `python -m pravah.experiments.scenario_wdfc` |

<p>
<img src="docs/figures/rail_cpc_by_method.png" width="49%" alt="Rail CPC by method">
<img src="docs/figures/monthly_wape_by_method.png" width="49%" alt="Monthly WAPE by method">
</p>
<img src="docs/figures/wdfc_scenario_range.png" width="98%" alt="Western DFC scenario range">

Figures are drawn from the files above by `scripts/make_figures.py`, without running any model.

## Quick start

```sh
uv sync --locked --inexact                                  # Python 3.12, locked environment
uv run --locked python -m pytest -q tests/test_smoke.py     # needs no data
python scripts/fetch_data.py --check                        # is ../data/raw complete and unmodified?
uv run --locked python -m pravah.evidence --all             # every gated result (434.9 s on our laptop)
```

The full evidence run took **434.9 s** on an Apple arm64 laptop CPU (Python 3.12.13, 1,069 raw files hashed). Open `outputs/PRAVAH_Planner.html` in any browser for the offline corridor planner. [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the step-by-step version.

## Data and licences

The code is Apache-2.0. Raw data is **not** in this repository. `data/MANIFEST.csv` lists all 1,069 raw files with their SHA-256 hash, publisher and terms; 873 have a direct URL and `scripts/fetch_data.py` downloads and verifies them. The other 196 must be downloaded from the publisher. See [NOTICE](NOTICE) and [docs/DATA_CARD.md](docs/DATA_CARD.md).

## What we do not claim

- **Real-time accuracy.** The real-time path runs only on synthetic feeds (`synthetic=True` on every row). Accuracy figures are all from public releases.
- **Calibrated uncertainty coverage.** The scenario and district outputs report ranges, but we have not measured how often those ranges contain the truth.
- **District or plaza precision.** District OD (CPC 0.21) and plaza assignment are early. Spreading flow over near-equal routes lifts held-out plaza log correlation from 0.27 to 0.34 (0.31 with whole regions held out); a regional calibration that looked better on random splits did not survive the regional test and is not used. The district gap is mostly a data gap: with true district totals the same method reaches CPC 0.47, and e-way bills already record origin and destination PIN codes, which GSTN holds. See [CLAIMS_AUDIT.md](docs/CLAIMS_AUDIT.md).
- **The Western DFC result is not a forecast.** It assumes 100% eligibility and no capacity constraint, as `scenario_wdfc.json` states.

## Limitations

- Road flows are in ₹ (e-way bill value), rail and river in tonnes, plazas in vehicles. Converting between them needs value-per-tonne and load assumptions, which are kept explicit and never mixed silently.
- 29.5% of FY2023-24 inter-state e-way bill value is booked to "Other Territory" at origin or destination. The cube carries it as a separate zone rather than spreading it.
- 35% of plazas (by count) are not yet located.
- A fresh clone was tested on a clean Linux machine on 16 Dec 2026: `uv sync --locked` takes about 30 s and the data-free tests pass; tests that read the raw snapshot skip with a message until `../data/raw` is in place. The full evidence run on a fresh machine still needs the raw data.

## Team

Jayanarayan Menon Nettath (lead), Rahul R, Naren Krishna Perumal A, Jeyandan A, Jeevanandh B, Sri Eshwar College of Engineering, Coimbatore.

## Cite

See [CITATION.cff](CITATION.cff).

## More

[Model card](docs/MODEL_CARD.md) · [Data card](docs/DATA_CARD.md) · [Architecture](docs/ARCHITECTURE.md) · [Demo script](docs/DEMO_SCRIPT.md) · [Design decisions (ADRs)](docs/adr/) · [Blueprint](docs/blueprint.md)

---

## Run notes (original)

India freight reconstruction, validation and Western corridor scenarios. Start with [the offline planner](outputs/PRAVAH_Planner.html). Download or open the HTML locally. The CSV records the scenario settings and results. The estimates depend on assumed road value per tonne, mode response, eligibility and capacity.

[Handoff](docs/research/HANDOFF.md) · [Experiments and decisions](docs/research/DECISIONS.md) · [Full evidence](outputs/EVIDENCE_FULL.md) · [Source dates](outputs/FRESHNESS.md)

## Run from this directory

Use the locked Python environment and keep the sibling data directory in place. The checked release requires Python 3.12 or newer, uv, the local raw snapshot, six seed CSVs and both issued forecast JSON files. The raw files are separate from the code archive.

```sh
uv sync --locked --inexact
uv run --locked python -m pytest -q
uv run --locked python -m pravah.evidence --all
```

Pytest runs the standard pipeline. To run fast tests only, use `uv run --locked python -m pytest -q tests/test_smoke.py tests/test_upgrades.py tests/test_road_assignment.py`. The full evidence command adds national road graph construction, assignment, grouped validation and synthetic trials. Run sequentially because these commands regenerate shared files. The full run writes EVIDENCE_FULL.md and evidence_full.json. The most recent pipeline also writes EVIDENCE.md and evidence.json. Check the exit code and the per-step checks. Rows marked “ran” have execution checks only.

Required files relative to the workspace root:

- `data/raw/` as inventoried in `outputs/evidence_full.json` under raw_sha256. Keep the original directory layout for the synthetic tests.
- `data/derived/` with district_zones_v0.csv, ihmcl_plaza_geocoded.csv, ihmcl_plaza_month_panel_raw_parse.csv, osm_mine_areas.csv, cea_coal_receipts_district.csv and rail_icds.csv.
- `pravah/outputs/preregistered/ewb_*_issued_*.json` preserved as issued. Use the score command to check against new observations. Do not recreate historical issues.

## Additional comparisons

```sh
uv run --locked python -m pravah.experiments.rail_district_test --seeds
uv run --locked python -m pravah.experiments.district_ablation
uv run --locked python docs/research/rail_memory.py
uv run --locked python -m pravah.experiments.preregistered score
uv run --locked python -m pravah.refresh status
uv run --locked python -m pravah.planner
```

Annual rail reconstruction uses known target-year controls. Only past-only trials test prediction without those totals. Monthly e-way bill estimates concern values in crore rupees. Plaza counts, district estimates and rail tonnes answer different questions. Keep these units separate. See the handoff before refreshing the frozen data or changing regression tolerances.
