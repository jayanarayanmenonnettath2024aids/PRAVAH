# Architecture

![PRAVAH architecture](diagrams/architecture.png)

Interactive version: [diagrams/architecture.html](diagrams/architecture.html). Design decisions are recorded as ADRs in [adr/](adr/).

## Layers

| Layer | Code | What it does |
|---|---|---|
| Sources | `pravah.data.*`, `pravah.refresh` | Parse each public release, hash every raw file, track each source's freshness |
| Audit | `pravah.experiments.ledger_audit`, `coal_crosscheck`, `plaza_crosscheck` | Compare sources that measure the same thing; flag cells instead of silently trusting either |
| Flow table | `pravah.models.distribution` (`furness_3d`), `pravah.experiments.road_cube`, `rail_recovery` | Margins-first reconstruction of state × state × commodity × mode cubes |
| Time | `pravah.models.seasonal`, `pravah.experiments.monthly_rollforward`, `preregistered` | Monthly roll-forward; forecasts issued before actuals and scored later |
| Space | `pravah.models.district_ipf`, `pravah.zones`, `pravah.experiments.rail_district_test` | District downscaling as ranges from proxy mixtures |
| Network | `pravah.data.road_network`, `pravah.experiments.road_assignment`, `plaza_validation` | OSM road graph, shortest-path assignment, check against FASTag plaza counts |
| Scenario | `pravah.experiments.scenario_wdfc`, `pravah.planner` | Western DFC vs reference, 4,000 draws; offline HTML planner |
| Real-time path | `pravah.synth.ulip_feeds` | ULIP-style event feeds, **synthetic only** (`synthetic=True`), to exercise ingestion until live access exists |
| Analyst | `pravah.agent` (optional) | Local small LLM (Qwen via Ollama) that may answer only through PRAVAH's own functions, with source and band |
| Evidence | `pravah.evidence` | Runs every step, checks each headline number against a stated tolerance, writes `outputs/EVIDENCE_FULL.md` |

## Units are never mixed

Road flows are ₹ (e-way bill value), rail and river are tonnes, plazas are vehicles. Each table keeps its own unit. Conversions happen only inside the scenario, with the assumption written into its output.

## How live feeds would plug in

Each source module reads a dated file and records its period. A connected feed (GSTN e-way bill events, NETC plaza transactions, FOIS rakes via ULIP, NTDR) would write the same tables at a shorter period. The ledger, audit and evidence code do not change. Only the synthetic stand-in in `pravah.synth.ulip_feeds` exercises this today.
